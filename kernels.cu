#include "kernels.h"

// 保留 90cd65d 的半像素采样、运算顺序及 BGR 截断；不是 letterbox。
__global__ void preprocess_kernel(
    const unsigned char* src,
    float* dst,
    unsigned char* dst_vis,
    int src_w, int src_h,
    int dst_w, int dst_h
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= dst_w || y >= dst_h) return;

    // Scale factors
    float scale_x = (float)src_w / dst_w;
    float scale_y = (float)src_h / dst_h;

    float src_x = (x + 0.5f) * scale_x - 0.5f;
    float src_y = (y + 0.5f) * scale_y - 0.5f;

    int x1 = floorf(src_x);
    int y1 = floorf(src_y);
    int x2 = x1 + 1;
    int y2 = y1 + 1;

    x1 = max(0, min(x1, src_w - 1));
    y1 = max(0, min(y1, src_h - 1));
    x2 = max(0, min(x2, src_w - 1));
    y2 = max(0, min(y2, src_h - 1));

    float dx = src_x - x1;
    float dy = src_y - y1;
    float w1 = (1.0f - dx) * (1.0f - dy);
    float w2 = dx * (1.0f - dy);
    float w3 = (1.0f - dx) * dy;
    float w4 = dx * dy;

    int src_step = src_w * 3;

    int idx1 = y1 * src_step + x1 * 3;
    float b1 = src[idx1 + 0]; float g1 = src[idx1 + 1]; float r1 = src[idx1 + 2];

    int idx2 = y1 * src_step + x2 * 3;
    float b2 = src[idx2 + 0]; float g2 = src[idx2 + 1]; float r2 = src[idx2 + 2];

    int idx3 = y2 * src_step + x1 * 3;
    float b3 = src[idx3 + 0]; float g3 = src[idx3 + 1]; float r3 = src[idx3 + 2];

    int idx4 = y2 * src_step + x2 * 3;
    float b4 = src[idx4 + 0]; float g4 = src[idx4 + 1]; float r4 = src[idx4 + 2];

    float b = w1 * b1 + w2 * b2 + w3 * b3 + w4 * b4;
    float g = w1 * g1 + w2 * g2 + w3 * g3 + w4 * g4;
    float r = w1 * r1 + w2 * r2 + w3 * r3 + w4 * r4;

    // Write Float Buffer (Model Input)
    int area = dst_w * dst_h;
    int dst_idx = y * dst_w + x;

    // Normalized, CHW, RGB
    dst[dst_idx]            = r / 255.0f;
    dst[dst_idx + area]     = g / 255.0f;
    dst[dst_idx + area * 2] = b / 255.0f;

    // Write Vis Buffer (Uint8, HWC, BGR)
    if (dst_vis) {
        int vis_idx = y * dst_w * 3 + x * 3;
        dst_vis[vis_idx + 0] = (unsigned char)b;
        dst_vis[vis_idx + 1] = (unsigned char)g;
        dst_vis[vis_idx + 2] = (unsigned char)r;
    }
}

// DetectionTailPlugin 已做 DFL 解码和 sigmoid，按通道读取 [7, 134400]。
__global__ void decode(const float* det, Box* boxes, int* count, int limit) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Anchors) return;
    int label = 0;
    float score = det[4 * Anchors + i];
    for (int c = 1; c < Classes; ++c) {
        float value = det[(4 + c) * Anchors + i];
        if (value > score) {
            score = value;
            label = c;
        }
    }
    if (score > Confidence) {
        int k = atomicAdd(count, 1);
        if (k < limit)
            boxes[k] = {label, det[i], det[Anchors + i], det[2 * Anchors + i],
                        det[3 * Anchors + i], score};
    }
}

// 二分类 argmax，平局归背景。一次访问同时写掩膜和 40% 红色叠图。
__global__ void segment(const float* seg, unsigned char* bgr, unsigned char* mask) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= Side || y >= Side) return;
    int i = y * Side + x;
    bool foreground = seg[i + Area] > seg[i];
    mask[i] = foreground ? 255 : 0;
    if (!foreground) return;
    bgr[3 * i]     = static_cast<unsigned char>(bgr[3 * i] * 0.6f);
    bgr[3 * i + 1] = static_cast<unsigned char>(bgr[3 * i + 1] * 0.6f);
    bgr[3 * i + 2] = static_cast<unsigned char>(bgr[3 * i + 2] * 0.6f + 255 * 0.4f);
}

void preprocess(const unsigned char* bgr, int w, int h, float* input,
                unsigned char* overlay, cudaStream_t stream) {
    const dim3 block(32, 32), grid((Side + 31) / 32, (Side + 31) / 32);
    preprocess_kernel<<<grid, block, 0, stream>>>(bgr, input, overlay, w, h, Side, Side);
}

void decodeBoxes(const float* detection, Box* boxes, int* count, int limit, cudaStream_t stream) {
    decode<<<(Anchors + 255) / 256, 256, 0, stream>>>(detection, boxes, count, limit);
}

void postprocess(const float* detection, const float* segmentation,
                 Box* boxes, int* count, unsigned char* overlay,
                 unsigned char* mask, cudaStream_t stream) {
    decodeBoxes(detection, boxes, count, Capacity, stream);
    const dim3 block(32, 8), grid((Side + 31) / 32, (Side + 7) / 8);
    segment<<<grid, block, 0, stream>>>(segmentation, overlay, mask);
}
