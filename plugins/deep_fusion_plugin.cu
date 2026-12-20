#include "deep_fusion_plugin.h"
#include <cuda_fp16.h>
#include <mma.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <climits>
#include <new>
using namespace nvinfer1;
using namespace nvcuda;

namespace deepfusion {
#ifdef DEEP_TILE_ROWS
constexpr int convTileRows=DEEP_TILE_ROWS,deconvTileRows=DEEP_TILE_ROWS;
#else
constexpr int convTileRows=8,deconvTileRows=16;
#endif
static_assert(convTileRows>=8 && convTileRows<=32 && convTileRows%8==0,"supported conv tile rows");
static_assert(deconvTileRows>=8 && deconvTileRows<=32 && deconvTileRows%8==0,"supported deconv tile rows");
#ifndef DEEP_NARROW_OUTPUT
#define DEEP_NARROW_OUTPUT 1
#endif
// 32x8x16 WMMA avoids computing eight unused output channels for the 3x3.
constexpr int tileCols=DEEP_NARROW_OUTPUT?32:16;
constexpr int convCols=DEEP_NARROW_OUTPUT?8:16;
#ifndef DEEP_RESIDUAL_ROWS
#define DEEP_RESIDUAL_ROWS 8
#endif
constexpr int residualRows=DEEP_RESIDUAL_ROWS;
static_assert(residualRows>=4 && residualRows<=12 && residualRows%4==0,
              "supported residual tile rows");
#ifndef DEEP_RESIDUAL_COLS
#define DEEP_RESIDUAL_COLS 32
#endif
constexpr int residualCols=DEEP_RESIDUAL_COLS;
static_assert(residualCols==30 || residualCols==32,"supported residual tile columns");
__device__ __forceinline__ float silu(float x) {
    float t; float a=0.5f*x;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(a));
    return x*(0.5f*t+0.5f);
}
union Half2Bits { __half2 h; unsigned int u; };
__device__ __forceinline__ unsigned int packHalf2(float x,float y) {
    Half2Bits value;
    value.h=__floats2half2_rn(x,y);
    return value.u;
}
using AFrag=wmma::fragment<wmma::matrix_a,16,16,16,__half,wmma::row_major>;
using BFrag=wmma::fragment<wmma::matrix_b,16,16,16,__half,wmma::col_major>;
using CFrag=wmma::fragment<wmma::accumulator,16,16,16,float>;
using ConvAFrag=wmma::fragment<wmma::matrix_a,tileCols,convCols,16,__half,wmma::row_major>;
using ConvBFrag=wmma::fragment<wmma::matrix_b,tileCols,convCols,16,__half,wmma::col_major>;
using ConvCFrag=wmma::fragment<wmma::accumulator,tileCols,convCols,16,float>;

// Four independent warps; no divergent participation in WMMA operations.
__global__ void concatConv(const __half* a,const __half* b,const __half* c,__half* out,
                           const __half* weights,const float* data,int area) {
    __shared__ __align__(32) __half tile[4][512];
    __shared__ __align__(32) float acc[4][256];
    __shared__ __align__(32) __half weightTile[512];
    int warp=threadIdx.x/32,lane=threadIdx.x%32;
    int first=(blockIdx.x*4+warp)*16;
    size_t batch=blockIdx.y;
    if(threadIdx.x<64) reinterpret_cast<uint4*>(weightTile)[threadIdx.x]=
        reinterpret_cast<const uint4*>(weights)[threadIdx.x];
    for(int j=lane;j<64;j+=32) {
        int p=first+j/4,ch=(j%4)*8;
        uint4 v=make_uint4(0,0,0,0);
        if(p<area) {
            const __half* src=ch<16?a+(batch*area+p)*16+ch:
                ch<24?b+(batch*area+p)*8:c+(batch*area+p)*8;
            v=*reinterpret_cast<const uint4*>(src);
        }
        reinterpret_cast<uint4*>(tile[warp])[j]=v;
    }
    __syncthreads();
    CFrag cf; wmma::fill_fragment(cf,0.f);
    #pragma unroll
    for(int k=0;k<32;k+=16) {
        AFrag af; BFrag bf;
        wmma::load_matrix_sync(af,tile[warp]+k,32);
        wmma::load_matrix_sync(bf,weightTile+k,32);
        wmma::mma_sync(cf,af,bf,cf);
    }
    wmma::store_matrix_sync(acc[warp],cf,16,wmma::mem_row_major);
    __syncwarp();
    for(int j=lane*2;j<256;j+=64) {
        int p=first+j/16,ch=j%16;
        if(p<area) *reinterpret_cast<__half2*>(out+(batch*area+p)*16+ch)=__floats2half2_rn(
            silu(acc[warp][j]+data[512+ch]),silu(acc[warp][j+1]+data[513+ch]));
    }
}

// Stage a spatial patch once per CTA. Re-reading nine overlapping windows from
// global memory was substantially slower than TRT on Orin; the default 8x32
// output tile reuses a 10x34 input patch across four warps.
__global__ void convProjection(const __half* input,float* out,const __half* weights,
                              const float* data,int h,int w) {
    constexpr int tileRows=convTileRows;
    __shared__ __align__(32) __half tile[4][256];
    __shared__ __align__(32) float acc[4][256];
    constexpr int patchCols=tileCols+2;
    __shared__ __align__(32) __half patch[(tileRows+2)*patchCols*16];
    __shared__ __align__(32) __half weightTile[2304];
    int warp=threadIdx.x/32,lane=threadIdx.x%32,area=h*w;
    int tilesX=(w+tileCols-1)/tileCols;
    int y0=(blockIdx.x/tilesX)*tileRows,x0=(blockIdx.x%tilesX)*tileCols;
    size_t batch=blockIdx.y;
    for(int j=threadIdx.x;j<288;j+=blockDim.x)
        reinterpret_cast<uint4*>(weightTile)[j]=reinterpret_cast<const uint4*>(weights)[j];
    for(int j=threadIdx.x;j<(tileRows+2)*patchCols*2;j+=blockDim.x) {
        int p=j/2,y=y0+p/patchCols-1,x=x0+p%patchCols-1;
        uint4 v=make_uint4(0,0,0,0);
        if(y>=0 && y<h && x>=0 && x<w)
            v=*reinterpret_cast<const uint4*>(input+((batch*h+y)*w+x)*16+(j%2)*8);
        reinterpret_cast<uint4*>(patch)[j]=v;
    }
    __syncthreads();
    for(int part=0;part<tileRows/4;++part) {
        int first=(warp+part*4)*tileCols;
        ConvCFrag cf; wmma::fill_fragment(cf,0.f);
        #pragma unroll
        for(int ky=0;ky<3;++ky) {
            #pragma unroll
            for(int kx=0;kx<3;++kx) {
                ConvAFrag af; ConvBFrag bf;
                // Each warp owns exactly one contiguous output row. Its
                // im2col matrix is already a view into the shared patch:
                // do not copy it again for every kernel tap.
                wmma::load_matrix_sync(af,patch+((first/tileCols+ky)*patchCols+kx)*16,16);
                wmma::load_matrix_sync(bf,weightTile+(ky*3+kx)*256,16);
                wmma::mma_sync(cf,af,bf,cf);
            }
        }
        wmma::store_matrix_sync(acc[warp],cf,convCols,wmma::mem_row_major);
        __syncwarp();
        // Preserve HALF rounding between the two convolutions and original
        // FP32 parameters for the already-validated final projection.
        for(int j=lane;j<tileCols*8;j+=32) {
            int r=j/8,ch=j%8;
            tile[warp][j]=__float2half_rn(silu(acc[warp][r*convCols+ch]+data[1152+ch]));
        }
        __syncwarp();
        if(lane<tileCols) {
            int p=first+lane,y=y0+p/tileCols,x=x0+p%tileCols;
            if(y<h && x<w) {
                float a=data[1176],b=data[1177];
                #pragma unroll
                for(int ch=0;ch<8;++ch) {
                    float v=__half2float(tile[warp][lane*8+ch]);
                    a=fmaf(v,data[1160+ch],a); b=fmaf(v,data[1168+ch],b);
                }
                out[(batch*2)*area+y*w+x]=silu(a);
                out[(batch*2+1)*area+y*w+x]=silu(b);
            }
        }
        __syncwarp();
    }
}

// Default output tile is 16 high x 32 wide. A 10x18 low-resolution patch
// produces a 20x36 high-resolution patch including the full 3x3 halo.
// Out-of-image deconvolution values are zero (not bias); even-grid phase and
// the boundary are deliberately explicit and independently CPU tested.
template<bool project>
__global__ void deconvConv(const __half* input,void* output,const __half* weights,
                          const float* data,int h,int w) {
    constexpr int tileRows=deconvTileRows;
    __shared__ __align__(32) __half tile[4][512];
    __shared__ __align__(32) float acc[4][256];
    constexpr int lowCols=tileCols/2+2,highCols=lowCols*2;
    __shared__ __align__(32) __half high[(tileRows+4)*highCols*16];
    __shared__ __align__(32) __half weightTile[4352];
    int warp=threadIdx.x/32,lane=threadIdx.x%32;
    int oh=h*2,ow=w*2;
    int tilesX=(ow+tileCols-1)/tileCols;
    int y0=(blockIdx.x/tilesX)*tileRows,x0=(blockIdx.x%tilesX)*tileCols;
    int lowY=y0/2-1,lowX=x0/2-1;
    size_t batch=blockIdx.y;
    for(int j=threadIdx.x;j<544;j+=blockDim.x)
        reinterpret_cast<uint4*>(weightTile)[j]=reinterpret_cast<const uint4*>(weights)[j];
    __syncthreads();
    constexpr int lowPixels=(tileRows/2+2)*lowCols;
    for(int lowFirst=0;lowFirst<lowPixels;lowFirst+=64) {
    for(int j=lane;j<64;j+=32) {
        int p=lowFirst+warp*16+j/4,ch=(j%4)*8;
        int y=lowY+p/lowCols,x=lowX+p%lowCols;
        uint4 v=make_uint4(0,0,0,0);
        if(p<lowPixels && y>=0 && y<h && x>=0 && x<w)
            v=*reinterpret_cast<const uint4*>(input+((batch*h+y)*w+x)*32+ch);
        reinterpret_cast<uint4*>(tile[warp])[j]=v;
    }
    __syncwarp();
    #pragma unroll
    for(int phase=0;phase<4;++phase) {
        CFrag cf; wmma::fill_fragment(cf,0.f);
        #pragma unroll
        for(int k=0;k<32;k+=16) {
            AFrag af; BFrag bf;
            wmma::load_matrix_sync(af,tile[warp]+k,32);
            wmma::load_matrix_sync(bf,weightTile+phase*512+k,32);
            wmma::mma_sync(cf,af,bf,cf);
        }
        wmma::store_matrix_sync(acc[warp],cf,16,wmma::mem_row_major);
        __syncwarp();
        // One lane writes eight adjacent HALF channels. The previous scalar
        // loop issued eight stores and repeated the same address arithmetic.
        int pixel=lane/2,ch0=(lane%2)*8;
        int p=lowFirst+warp*16+pixel;
        if(p<lowPixels) {
            int y=lowY+p/lowCols,x=lowX+p%lowCols;
            int yy=(p/lowCols)*2+phase/2,xx=(p%lowCols)*2+phase%2;
            uint4 value=make_uint4(0,0,0,0);
            if(y>=0 && y<h && x>=0 && x<w) {
                const float* a=acc[warp]+pixel*16+ch0;
                const float* bias=data+2048+ch0;
                value=make_uint4(packHalf2(a[0]+bias[0],a[1]+bias[1]),
                                 packHalf2(a[2]+bias[2],a[3]+bias[3]),
                                 packHalf2(a[4]+bias[4],a[5]+bias[5]),
                                 packHalf2(a[6]+bias[6],a[7]+bias[7]));
            }
            *reinterpret_cast<uint4*>(high+(yy*highCols+xx)*16+ch0)=value;
        }
        __syncwarp();
    }
    }
    __syncthreads();
    #pragma unroll
    for(int part=0;part<tileRows/4;++part) {
        ConvCFrag cf; wmma::fill_fragment(cf,0.f);
        int first=(warp+part*4)*tileCols;
        #pragma unroll
        for(int ky=0;ky<3;++ky) {
            #pragma unroll
            for(int kx=0;kx<3;++kx) {
                ConvAFrag af; ConvBFrag bf;
                wmma::load_matrix_sync(af,high+((first/tileCols+1+ky)*highCols+1+kx)*16,16);
                wmma::load_matrix_sync(bf,weightTile+2048+(ky*3+kx)*256,16);
                wmma::mma_sync(cf,af,bf,cf);
            }
        }
        wmma::store_matrix_sync(acc[warp],cf,convCols,wmma::mem_row_major);
        __syncwarp();
        if(lane<tileCols) {
            int p=first+lane,y=y0+p/tileCols,x=x0+p%tileCols;
            if(y<oh && x<ow) {
                const float* a=acc[warp]+lane*convCols;
                const float* bias=data+3216;
                Half2Bits h01,h23,h45,h67;
                h01.h=__floats2half2_rn(silu(a[0]+bias[0]),silu(a[1]+bias[1]));
                h23.h=__floats2half2_rn(silu(a[2]+bias[2]),silu(a[3]+bias[3]));
                h45.h=__floats2half2_rn(silu(a[4]+bias[4]),silu(a[5]+bias[5]));
                h67.h=__floats2half2_rn(silu(a[6]+bias[6]),silu(a[7]+bias[7]));
                if(project) {
                    float v[8]={__low2float(h01.h),__high2float(h01.h),
                                __low2float(h23.h),__high2float(h23.h),
                                __low2float(h45.h),__high2float(h45.h),
                                __low2float(h67.h),__high2float(h67.h)};
                    float q0=data[3240],q1=data[3241];
                    #pragma unroll
                    for(int ch=0;ch<8;++ch) {
                        q0=fmaf(v[ch],data[3224+ch],q0);
                        q1=fmaf(v[ch],data[3232+ch],q1);
                    }
                    float* out=static_cast<float*>(output);
                    int area=oh*ow,index=y*ow+x;
                    out[(batch*2)*area+index]=silu(q0);
                    out[(batch*2+1)*area+index]=silu(q1);
                } else {
                    uint4 value=make_uint4(h01.u,h23.u,h45.u,h67.u);
                    __half* out=static_cast<__half*>(output);
                    *reinterpret_cast<uint4*>(out+((batch*oh+y)*ow+x)*8)=value;
                }
            }
        }
        __syncwarp();
    }
}

// model.37 low-channel residual bottleneck:
//   Conv8x4 3x3 -> SiLU -> HALF -> Conv4x8 3x3 -> HALF
//   -> SiLU + residual -> HALF.
// The 8x32 output tile keeps the first convolution's 10x34 result on chip,
// eliminating its padded HWC8 write/read and the separate residual pointwise
// pass. Four unused K lanes and four unused first-convolution outputs are zero
// padded for the 32x8x16 Tensor Core instruction.
__global__ void residualBottleneck(const __half* input,__half* output,
                                  const __half* weights,const float* data,
                                  int h,int w) {
    constexpr int outRows=residualRows,outCols=residualCols;
    constexpr int inputRows=outRows+4,inputCols=outCols+4;
    constexpr int middleRows=outRows+2,middleCols=outCols+2;
    __shared__ __align__(32) __half inputPatch[inputRows*inputCols*16];
    __shared__ __align__(32) __half middle[middleRows*middleCols*16];
    __shared__ __align__(32) __half weightTile[4608];
    __shared__ __align__(32) float acc[4][256];
    int warp=threadIdx.x/32,lane=threadIdx.x%32;
    int tilesX=(w+outCols-1)/outCols;
    int y0=(blockIdx.x/tilesX)*outRows,x0=(blockIdx.x%tilesX)*outCols;
    size_t batch=blockIdx.y;
    for(int j=threadIdx.x;j<576;j+=blockDim.x)
        reinterpret_cast<uint4*>(weightTile)[j]=reinterpret_cast<const uint4*>(weights)[j];
    for(int j=threadIdx.x;j<inputRows*inputCols*2;j+=blockDim.x) {
        int p=j/2,y=y0+p/inputCols-2,x=x0+p%inputCols-2;
        uint4 value=make_uint4(0,0,0,0);
        if((j&1)==0 && y>=0 && y<h && x>=0 && x<w)
            value=*reinterpret_cast<const uint4*>(input+((batch*h+y)*w+x)*8);
        reinterpret_cast<uint4*>(inputPatch)[j]=value;
    }
    __syncthreads();
    #pragma unroll
    for(int part=0;part<(middleRows+3)/4;++part) {
        int row=part*4+warp;
        if(row<middleRows) {
            ConvCFrag cf; wmma::fill_fragment(cf,0.f);
            #pragma unroll
            for(int ky=0;ky<3;++ky) {
                #pragma unroll
                for(int kx=0;kx<3;++kx) {
                    ConvAFrag af; ConvBFrag bf;
                    wmma::load_matrix_sync(af,inputPatch+((row+ky)*inputCols+kx)*16,16);
                    wmma::load_matrix_sync(bf,weightTile+(ky*3+kx)*256,16);
                    wmma::mma_sync(cf,af,bf,cf);
                }
            }
            wmma::store_matrix_sync(acc[warp],cf,convCols,wmma::mem_row_major);
            __syncwarp();
            if(lane<(middleCols<tileCols?middleCols:tileCols)) {
                int gy=y0+row-1,gx=x0+lane-1;
                uint4 value=make_uint4(0,0,0,0);
                if(gy>=0 && gy<h && gx>=0 && gx<w) {
                    const float* a=acc[warp]+lane*convCols;
                    value=make_uint4(packHalf2(silu(a[0]+data[288]),silu(a[1]+data[289])),
                                     packHalf2(silu(a[2]+data[290]),silu(a[3]+data[291])),0,0);
                }
                __half* dst=middle+(row*middleCols+lane)*16;
                *reinterpret_cast<uint4*>(dst)=value;
                *reinterpret_cast<uint4*>(dst+8)=make_uint4(0,0,0,0);
            }
            // Only two right-halo columns remain after the 32-column WMMA tile.
            // Computing them directly avoids a second mostly-empty WMMA tile.
            if(lane<middleCols-tileCols) {
                int col=tileCols+lane,gy=y0+row-1,gx=x0+col-1;
                uint4 value=make_uint4(0,0,0,0);
                if(gy>=0 && gy<h && gx>=0 && gx<w) {
                    float a[4]={data[288],data[289],data[290],data[291]};
                    #pragma unroll
                    for(int ky=0;ky<3;++ky) {
                        #pragma unroll
                        for(int kx=0;kx<3;++kx) {
                            const __half* v=inputPatch+((row+ky)*inputCols+col+kx)*16;
                            #pragma unroll
                            for(int o=0;o<4;++o) {
                                #pragma unroll
                                for(int c=0;c<8;++c)
                                    a[o]=fmaf(__half2float(v[c]),__half2float(weightTile[(ky*3+kx)*256+o*16+c]),a[o]);
                            }
                        }
                    }
                    value=make_uint4(packHalf2(silu(a[0]),silu(a[1])),
                                     packHalf2(silu(a[2]),silu(a[3])),0,0);
                }
                __half* dst=middle+(row*middleCols+col)*16;
                *reinterpret_cast<uint4*>(dst)=value;
                *reinterpret_cast<uint4*>(dst+8)=make_uint4(0,0,0,0);
            }
            __syncwarp();
        }
    }
    __syncthreads();
    #pragma unroll
    for(int part=0;part<outRows/4;++part) {
        int row=part*4+warp;
        ConvCFrag cf; wmma::fill_fragment(cf,0.f);
        #pragma unroll
        for(int ky=0;ky<3;++ky) {
            #pragma unroll
            for(int kx=0;kx<3;++kx) {
                ConvAFrag af; ConvBFrag bf;
                wmma::load_matrix_sync(af,middle+((row+ky)*middleCols+kx)*16,16);
                wmma::load_matrix_sync(bf,weightTile+2304+(ky*3+kx)*256,16);
                wmma::mma_sync(cf,af,bf,cf);
            }
        }
        wmma::store_matrix_sync(acc[warp],cf,convCols,wmma::mem_row_major);
        __syncwarp();
        if(lane<outCols) {
            int y=y0+row,x=x0+lane;
            if(y<h && x<w) {
                const float* a=acc[warp]+lane*convCols;
                const __half* residual=inputPatch+((row+2)*inputCols+lane+2)*16;
                float v[8];
                #pragma unroll
                for(int c=0;c<8;++c)
                    v[c]=silu(__half2float(__float2half_rn(a[c]+data[580+c])))+__half2float(residual[c]);
                uint4 value=make_uint4(packHalf2(v[0],v[1]),packHalf2(v[2],v[3]),
                                       packHalf2(v[4],v[5]),packHalf2(v[6],v[7]));
                *reinterpret_cast<uint4*>(output+((batch*h+y)*w+x)*8)=value;
            }
        }
        __syncwarp();
    }
}
}

int DeepFusionPlugin::initialize() noexcept {
    if(mDevice && mPacked) return 0;
    if(!parameterCount(mKind) || int(mData.size())!=parameterCount(mKind)) return 1;
    try {
        // LayerInfo reports HALF bias for these TRT convolutions/deconvolution.
        // Keep serialization original, but reproduce their execution rounding.
        std::vector<float> executionData=mData;
        if(mKind==0) for(int i=512;i<528;++i) executionData[i]=__half2float(__float2half_rn(mData[i]));
        if(mKind==1) for(int i=1152;i<1160;++i) executionData[i]=__half2float(__float2half_rn(mData[i]));
        if(mKind==2 || mKind==3) {
            for(int i=2048;i<2064;++i) executionData[i]=__half2float(__float2half_rn(mData[i]));
            for(int i=3216;i<3224;++i) executionData[i]=__half2float(__float2half_rn(mData[i]));
        }
        if(mKind==4) {
            for(int i=288;i<292;++i) executionData[i]=__half2float(__float2half_rn(mData[i]));
            for(int i=580;i<588;++i) executionData[i]=__half2float(__float2half_rn(mData[i]));
        }
        std::vector<__half> packed(mKind==0?512:mKind==1?2304:mKind==4?4608:4352,__float2half(0));
        if(mKind==0) for(int i=0;i<512;++i) packed[i]=__float2half_rn(mData[i]);
        if(mKind==2 || mKind==3) for(int p=0;p<4;++p) for(int o=0;o<16;++o) for(int i=0;i<32;++i)
            packed[p*512+o*32+i]=__float2half_rn(mData[(i*16+o)*4+p]);
        if(mKind==1 || mKind==2 || mKind==3) {
            int off=mKind==1?0:2064,poff=mKind==1?0:2048;
            for(int k=0;k<9;++k) for(int o=0;o<8;++o) for(int i=0;i<16;++i)
                packed[poff+k*256+o*16+i]=__float2half_rn(mData[off+(o*16+i)*9+k]);
        }
        if(mKind==4) {
            for(int k=0;k<9;++k) for(int o=0;o<4;++o) for(int i=0;i<8;++i)
                packed[k*256+o*16+i]=__float2half_rn(mData[(o*8+i)*9+k]);
            for(int k=0;k<9;++k) for(int o=0;o<8;++o) for(int i=0;i<4;++i)
                packed[2304+k*256+o*16+i]=__float2half_rn(mData[292+(o*4+i)*9+k]);
        }
        if(cudaMalloc(&mPacked,packed.size()*sizeof(__half))!=cudaSuccess ||
           cudaMalloc(&mDevice,mData.size()*sizeof(float))!=cudaSuccess ||
           cudaMemcpy(mPacked,packed.data(),packed.size()*sizeof(__half),cudaMemcpyHostToDevice)!=cudaSuccess ||
           cudaMemcpy(mDevice,executionData.data(),mData.size()*sizeof(float),cudaMemcpyHostToDevice)!=cudaSuccess) {
            terminate(); return 1;
        }
        return 0;
    } catch(...) { terminate(); return 1; }
}
void DeepFusionPlugin::terminate() noexcept {
    if(mPacked) cudaFree(mPacked);
    if(mDevice) cudaFree(mDevice);
    mPacked=nullptr; mDevice=nullptr;
}
IPluginV2DynamicExt* DeepFusionPlugin::clone() const noexcept {
    try {
        auto* p=new DeepFusionPlugin(mKind,mData);
        p->mValid=mValid; p->setPluginNamespace(mNamespace.c_str());
        // TRT may clone an initialized engine plugin for an execution context
        // without calling initialize again on the clone. Own independent device
        // parameters; never borrow pointers which another clone could free.
        if(mDevice && p->initialize()) { delete p; return nullptr; }
        return p;
    }
    catch(...) { return nullptr; }
}
void DeepFusionPlugin::attachToContext(cudnnContext*,cublasContext*,IGpuAllocator*) noexcept {
    if(initialize()) std::fprintf(stderr,"DeepFusionPlugin: context initialization failed (kind=%d)\n",mKind);
}
DimsExprs DeepFusionPlugin::getOutputDimensions(int,const DimsExprs* in,int n,IExprBuilder& e) noexcept {
    if(n!=(mKind==0?3:1) || in[0].nbDims!=4) return {};
    auto d=in[0]; d.d[1]=e.constant(mKind==0?16:(mKind==1 || mKind==3)?2:8);
    if(mKind==2 || mKind==3) for(int j : {2,3}) d.d[j]=e.operation(DimensionOperation::kPROD,*d.d[j],*e.constant(2));
    return d;
}
bool DeepFusionPlugin::supportsFormatCombination(int p,const PluginTensorDesc* d,int ni,int no) noexcept {
    if(ni!=(mKind==0?3:1) || no!=1 || p<0 || p>ni) return false;
    if(p==ni && (mKind==1 || mKind==3)) return d[p].type==DataType::kFLOAT && d[p].format==TensorFormat::kLINEAR;
    return d[p].type==DataType::kHALF && d[p].format==TensorFormat::kHWC8;
}
void DeepFusionPlugin::configurePlugin(const DynamicPluginTensorDesc* in,int ni,const DynamicPluginTensorDesc*,int no) noexcept {
    mValid=ni==(mKind==0?3:1) && no==1;
    for(int i=0;mValid && i<ni;++i)
        mValid=in[i].desc.dims.nbDims==4 && in[i].desc.dims.d[1]==
            (mKind==0?(i?8:16):mKind==1?16:(mKind==2 || mKind==3)?32:8);
}
int DeepFusionPlugin::enqueue(const PluginTensorDesc* in,const PluginTensorDesc* out,const void* const* src,void* const* dst,void*,cudaStream_t stream) noexcept {
    if(!mValid || !mPacked || !mDevice) {
        std::fprintf(stderr,"DeepFusionPlugin: invalid or uninitialized context (kind=%d, valid=%d)\n",mKind,int(mValid));
        return 1;
    }
    int ni=mKind==0?3:1;
    PluginTensorDesc desc[4]; for(int i=0;i<ni;++i) desc[i]=in[i]; desc[ni]=out[0];
    for(int i=0;i<=ni;++i) if(!supportsFormatCombination(i,desc,ni,1)) return 1;
    auto d=in[0].dims,o=out[0].dims;
    if(d.nbDims!=4 || o.nbDims!=4 || d.d[0]<=0 || d.d[0]>65535 ||
       d.d[2]<=0 || d.d[3]<=0 || int64_t(d.d[2])*d.d[3] > INT_MAX/128) return 1;
    for(int i=0;i<ni;++i) {
        if(in[i].dims.nbDims!=4 || in[i].dims.d[1]!=(mKind==0?(i?8:16):mKind==1?16:(mKind==2 || mKind==3)?32:8)) return 1;
        for(int j : {0,2,3}) if(in[i].dims.d[j]!=d.d[j]) return 1;
    }
    if(o.d[0]!=d.d[0] || o.d[1]!=(mKind==0?16:(mKind==1 || mKind==3)?2:8) ||
       o.d[2]!=d.d[2]*((mKind==2 || mKind==3)?2:1) ||
       o.d[3]!=d.d[3]*((mKind==2 || mKind==3)?2:1)) return 1;
    const __half* packed=static_cast<const __half*>(mPacked);
    int h=d.d[2],w=d.d[3],area=h*w;
    if(mKind==0) deepfusion::concatConv<<<dim3((area+63)/64,d.d[0]),128,0,stream>>>(
        static_cast<const __half*>(src[0]),static_cast<const __half*>(src[1]),static_cast<const __half*>(src[2]),
        static_cast<__half*>(dst[0]),packed,mDevice,area);
    else if(mKind==1) deepfusion::convProjection<<<dim3(((w+deepfusion::tileCols-1)/deepfusion::tileCols)*((h+deepfusion::convTileRows-1)/deepfusion::convTileRows),d.d[0]),128,0,stream>>>(
        static_cast<const __half*>(src[0]),static_cast<float*>(dst[0]),packed,mDevice,h,w);
    else if(mKind==2) deepfusion::deconvConv<false><<<dim3(((w*2+deepfusion::tileCols-1)/deepfusion::tileCols)*((h*2+deepfusion::deconvTileRows-1)/deepfusion::deconvTileRows),d.d[0]),128,0,stream>>>(
        static_cast<const __half*>(src[0]),dst[0],packed,mDevice,h,w);
    else if(mKind==3) deepfusion::deconvConv<true><<<dim3(((w*2+deepfusion::tileCols-1)/deepfusion::tileCols)*((h*2+deepfusion::deconvTileRows-1)/deepfusion::deconvTileRows),d.d[0]),128,0,stream>>>(
        static_cast<const __half*>(src[0]),dst[0],packed,mDevice,h,w);
    else deepfusion::residualBottleneck<<<dim3(((w+deepfusion::residualCols-1)/deepfusion::residualCols)*((h+deepfusion::residualRows-1)/deepfusion::residualRows),d.d[0]),128,0,stream>>>(
        static_cast<const __half*>(src[0]),static_cast<__half*>(dst[0]),packed,mDevice,h,w);
    return cudaGetLastError()==cudaSuccess?0:1;
}
void DeepFusionPlugin::serialize(void* data) const noexcept {
    int head[2]={mKind,int(mData.size())}; std::memcpy(data,head,sizeof(head));
    std::memcpy(static_cast<char*>(data)+sizeof(head),mData.data(),mData.size()*sizeof(float));
}
DeepFusionPluginCreator::DeepFusionPluginCreator() {
    mAttributes[0]=PluginField{"kind",nullptr,PluginFieldType::kINT32,1};
    mAttributes[1]=PluginField{"parameters",nullptr,PluginFieldType::kFLOAT32,0};
    mFields.nbFields=2; mFields.fields=mAttributes;
}
IPluginV2* DeepFusionPluginCreator::createPlugin(const char*,const PluginFieldCollection* fc) noexcept {
    if(!fc || !fc->fields) return nullptr;
    int kind=-1,count=0; const float* data=nullptr;
    for(int i=0;i<fc->nbFields;++i) {
        const auto& f=fc->fields[i]; if(!f.name || !f.data) continue;
        if(!std::strcmp(f.name,"kind") && f.type==PluginFieldType::kINT32 && f.length==1) std::memcpy(&kind,f.data,sizeof(kind));
        if(!std::strcmp(f.name,"parameters") && f.type==PluginFieldType::kFLOAT32) { data=static_cast<const float*>(f.data); count=f.length; }
    }
    if(!data || !DeepFusionPlugin::parameterCount(kind) || count!=DeepFusionPlugin::parameterCount(kind)) return nullptr;
    try {
        for(int i=0;i<count;++i) if(!std::isfinite(data[i])) return nullptr;
        auto* p=new DeepFusionPlugin(kind,std::vector<float>(data,data+count));
        p->setPluginNamespace(mNamespace.c_str()); return p;
    } catch(...) { return nullptr; }
}
IPluginV2* DeepFusionPluginCreator::deserializePlugin(const char*,const void* data,size_t size) noexcept {
    if(!data || size<2*sizeof(int)) return nullptr;
    int head[2]; std::memcpy(head,data,sizeof(head));
    if(!DeepFusionPlugin::parameterCount(head[0]) || head[1]!=DeepFusionPlugin::parameterCount(head[0]) ||
       size!=sizeof(head)+size_t(head[1])*sizeof(float)) return nullptr;
    try {
        std::vector<float> v(head[1]); std::memcpy(v.data(),static_cast<const char*>(data)+sizeof(head),v.size()*sizeof(float));
        for(float x:v) if(!std::isfinite(x)) return nullptr;
        auto* p=new DeepFusionPlugin(head[0],v); p->setPluginNamespace(mNamespace.c_str()); return p;
    } catch(...) { return nullptr; }
}
REGISTER_TENSORRT_PLUGIN(DeepFusionPluginCreator);
