#pragma once
#include "kernels.h"
#include <opencv2/core.hpp>
#include <memory>
#include <string>
#include <vector>

struct Frame {
    cv::Mat overlay, mask;
    std::vector<Box> candidates;
};

class Inference {
public:
    explicit Inference(const std::string& plan);
    ~Inference();
    Frame run(const cv::Mat& bgr);
private:
    struct State;
    std::unique_ptr<State> state;
};
