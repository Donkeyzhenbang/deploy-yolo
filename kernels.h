#pragma once
#include <cuda_runtime.h>

constexpr int Side = 1280, Area = Side * Side;
constexpr int Classes = 3, Anchors = 134400, Capacity = 1000;
constexpr float Confidence = 0.25f, NmsIou = 0.45f;

struct Box {
    int label;
    float cx, cy, w, h, score;
};

void preprocess(const unsigned char* bgr, int w, int h, float* input,
                unsigned char* overlay, cudaStream_t stream);
void decodeBoxes(const float* detection, Box* boxes, int* count, int limit, cudaStream_t stream);
void postprocess(const float* detection, const float* segmentation,
                 Box* boxes, int* count, unsigned char* overlay,
                 unsigned char* mask, cudaStream_t stream);
