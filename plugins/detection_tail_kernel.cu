#include "detection_tail_plugin.h"
#include <cuda_fp16.h>

template<class T> __device__ float readValue(T x) { return static_cast<float>(x); }
template<> __device__ float readValue<__half>(__half x) { return __half2float(x); }

template<class T>
__global__ void detectionTailKernel(const T* __restrict__ reg, const T* __restrict__ cls,
    float* __restrict__ out, int classes, int h, int w, int total, int offset,
    float strideY, float strideX) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int area = h*w;
    if (i >= area) return;
    const int batch = blockIdx.y;
    reg += static_cast<size_t>(batch) * 64 * area;
    cls += static_cast<size_t>(batch) * classes * area;
    out += static_cast<size_t>(batch) * (classes + 4) * total + offset + i;
    float dist[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float v[16], maxv = -3.402823466e+38F;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            v[k] = readValue(reg[(p*16+k)*area+i]);
            maxv = fmaxf(maxv, v[k]);
        }
        float den = 0.f, num = 0.f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float e = __expf(v[k] - maxv);
            den += e; num += k*e;
        }
        dist[p] = num / den;
    }
    float x = i % w + 0.5f, y = i / w + 0.5f;
    float x0 = x-dist[0], y0 = y-dist[1];
    float x1 = x+dist[2], y1 = y+dist[3];
    out[0*total] = (x0+x1)*0.5f*strideX;
    out[1*total] = (y0+y1)*0.5f*strideY;
    out[2*total] = (x1-x0)*strideX;
    out[3*total] = (y1-y0)*strideY;
    for (int c = 0; c < classes; ++c) {
        float value = readValue(cls[c*area+i]);
        out[(4+c)*total] = 1.f / (1.f + __expf(-value));
    }
}

cudaError_t launchDetectionTail(const void* reg, const void* cls, float* out,
    bool halfInput, int batch, int classes, int h, int w, int total, int offset,
    float strideY, float strideX, cudaStream_t stream) {
    dim3 grid((h*w + 255)/256, batch);
    if (halfInput) {
        detectionTailKernel<<<grid, 256, 0, stream>>>(static_cast<const __half*>(reg),
            static_cast<const __half*>(cls), out, classes, h, w, total, offset, strideY, strideX);
    } else {
        detectionTailKernel<<<grid, 256, 0, stream>>>(static_cast<const float*>(reg),
            static_cast<const float*>(cls), out, classes, h, w, total, offset, strideY, strideX);
    }
    return cudaGetLastError();
}
