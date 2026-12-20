#include "inference.h"
#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <algorithm>
#include <climits>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <utility>

using namespace nvinfer1;
using Byte = unsigned char;

namespace {
struct Logger final : ILogger {
    void log(Severity s, const char* msg) noexcept override {
        if (s <= Severity::kWARNING) std::cerr << "[TRT] " << msg << '\n';
    }
};

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T>
struct Buffer {
    T* gpu = nullptr;
    T* host = nullptr;
    size_t bytes = 0;

    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { clear(); }
    void clear() {
        if (gpu) cudaFree(gpu);
        if (host) cudaFreeHost(host);
        gpu = host = nullptr;
    }
    void allocate(size_t n, bool pinned = true) {
        Buffer next;
        next.bytes = n * sizeof(T);
        check(cudaMalloc(&next.gpu, next.bytes));
        if (pinned) check(cudaMallocHost(&next.host, next.bytes));
        std::swap(gpu, next.gpu);
        std::swap(host, next.host);
        std::swap(bytes, next.bytes);
    }
    void download(cudaStream_t stream) {
        check(cudaMemcpyAsync(host, gpu, bytes, cudaMemcpyDeviceToHost, stream));
    }
};
}

struct Inference::State {
    Logger logger;
    std::unique_ptr<IRuntime> runtime;
    std::unique_ptr<ICudaEngine> engine;
    std::unique_ptr<IExecutionContext> context;
    Buffer<float> input, det, seg;
    Buffer<Byte> raw, overlay, mask;
    Buffer<Box> boxes;
    Buffer<int> count;
    cudaStream_t stream = nullptr;
    cudaEvent_t start = nullptr, end = nullptr;
    struct Graph { cudaGraphExec_t exec = nullptr; int attempts = 0; };
    std::map<std::pair<int, int>, Graph> graphs;
    bool warm = false;

    void evictGraph() {
        auto it = graphs.begin();
        if (it->second.exec) cudaGraphExecDestroy(it->second.exec);
        graphs.erase(it);
    }
    void clearGraphs() {
        while (!graphs.empty()) evictGraph();
    }
    ~State() {
        if (stream) cudaStreamSynchronize(stream);
        clearGraphs();
        context.reset();
        if (start) cudaEventDestroy(start);
        if (end) cudaEventDestroy(end);
        if (stream) cudaStreamDestroy(stream);
    }

    void bind(const char* name, TensorIOMode mode, std::initializer_list<int> dims,
              Buffer<float>& buffer) {
        const auto actual = engine->getTensorShape(name);
        if (engine->getTensorIOMode(name) != mode ||
            engine->getTensorDataType(name) != DataType::kFLOAT ||
            engine->getTensorFormat(name) != TensorFormat::kLINEAR ||
            actual.nbDims != int(dims.size()) ||
            !std::equal(dims.begin(), dims.end(), actual.d))
            throw std::runtime_error(std::string("Unexpected tensor: ") + name);
        size_t n = 1;
        for (int d : dims) n *= d;
        buffer.allocate(n, false);
        if (!context->setTensorAddress(name, buffer.gpu))
            throw std::runtime_error(std::string("Cannot bind: ") + name);
    }

    void enqueue(int w, int h);
    cudaGraphExec_t capture(int w, int h);
};

Inference::~Inference() = default;

Inference::Inference(const std::string& plan) : state(new State) {
    auto& s = *state;
    std::ifstream file(plan, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() <= 0) throw std::runtime_error("No engine: " + plan);
    std::vector<char> data(file.tellg());
    file.seekg(0);
    if (!file.read(data.data(), data.size())) throw std::runtime_error("Engine read failed");
    if (!initLibNvInferPlugins(&s.logger, "")) throw std::runtime_error("Plugin init failed");
    s.runtime.reset(createInferRuntime(s.logger));
    if (!s.runtime) throw std::runtime_error("No TensorRT runtime");
    s.engine.reset(s.runtime->deserializeCudaEngine(data.data(), data.size()));
    if (!s.engine || s.engine->getNbIOTensors() != 3)
        throw std::runtime_error("Expected the v11 detection + segmentation engine");
    s.context.reset(s.engine->createExecutionContext());
    if (!s.context) throw std::runtime_error("Cannot create TensorRT context");

    int device;
    cudaDeviceProp prop{};
    check(cudaGetDevice(&device));
    check(cudaGetDeviceProperties(&prop, device));
    s.context->setPersistentCacheLimit(prop.persistingL2CacheMaxSize);
    s.bind("images", TensorIOMode::kINPUT, {1, 3, Side, Side}, s.input);
    s.bind("output0", TensorIOMode::kOUTPUT, {1, 4 + Classes, Anchors}, s.det);
    s.bind("1035", TensorIOMode::kOUTPUT, {1, 2, Side, Side}, s.seg);
    s.overlay.allocate(3 * Area);
    s.mask.allocate(Area);
    s.boxes.allocate(Capacity);
    s.count.allocate(1);
    check(cudaStreamCreate(&s.stream));
    check(cudaEventCreate(&s.start));
    check(cudaEventCreate(&s.end));
}

// 首帧、Graph 捕获和回退共用一条流水线，所有地址在捕获前固定。
void Inference::State::enqueue(int w, int h) {
    check(cudaMemcpyAsync(raw.gpu, raw.host, size_t(w) * h * 3, cudaMemcpyHostToDevice, stream));
    preprocess(raw.gpu, w, h, input.gpu, overlay.gpu, stream);
    check(cudaPeekAtLastError());
    if (!context->enqueueV3(stream)) throw std::runtime_error("TensorRT enqueueV3 failed");
    check(cudaMemsetAsync(count.gpu, 0, count.bytes, stream));
    postprocess(det.gpu, seg.gpu, boxes.gpu, count.gpu, overlay.gpu, mask.gpu, stream);
    check(cudaPeekAtLastError());
    count.download(stream);
    boxes.download(stream);
    overlay.download(stream);
    mask.download(stream);
}

cudaGraphExec_t Inference::State::capture(int w, int h) {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    auto status = cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    if (status == cudaSuccess) {
        try {
            enqueue(w, h);
        } catch (...) {
            auto endCapture = cudaStreamEndCapture(stream, &graph);
            if (graph) cudaGraphDestroy(graph);
            if (endCapture != cudaErrorStreamCaptureInvalidated) throw;
            std::cerr << "Graph capture invalidated; falling back to stream\n";
            cudaGetLastError();
            return nullptr;
        }
        status = cudaStreamEndCapture(stream, &graph);
        if (status == cudaSuccess)
            status = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
        if (graph) cudaGraphDestroy(graph);
    }
    if (status != cudaSuccess) {
        if (status != cudaErrorStreamCaptureUnsupported && status != cudaErrorStreamCaptureInvalidated &&
            status != cudaErrorNotSupported && status != cudaErrorMemoryAllocation) check(status);
        std::cerr << "Graph disabled: " << cudaGetErrorString(status) << '\n';
        cudaGetLastError();
        return nullptr;
    }
    return exec;
}

Frame Inference::run(const cv::Mat& bgr) {
    auto& s = *state;
    const size_t bytes = bgr.total() * 3;
    if (bgr.empty() || bgr.type() != CV_8UC3 || !bgr.isContinuous() || bytes > INT_MAX)
        throw std::runtime_error("Expected a contiguous 8-bit BGR image");
    if (bytes > s.raw.bytes) {
        // 输入扩容会改变指针，所有已捕获的拷贝节点都必须失效。
        s.clearGraphs();
        s.raw.allocate(std::max(bytes, size_t(3840 * 2160 * 3)));
    }
    std::memcpy(s.raw.host, bgr.data, bytes);
    cudaGraphExec_t exec = nullptr;
    if (s.warm) {
        auto key = std::make_pair(bgr.cols, bgr.rows);
        if (s.graphs.size() == 8 && !s.graphs.count(key)) s.evictGraph();
        auto& graph = s.graphs[key];
        if (!graph.exec && graph.attempts < 2) {
            ++graph.attempts;
            graph.exec = s.capture(bgr.cols, bgr.rows);
        }
        exec = graph.exec;
    }
    check(cudaEventRecord(s.start, s.stream));
    if (exec) check(cudaGraphLaunch(exec, s.stream));
    else s.enqueue(bgr.cols, bgr.rows);
    check(cudaEventRecord(s.end, s.stream));
    check(cudaStreamSynchronize(s.stream));
    float ms;
    check(cudaEventElapsedTime(&ms, s.start, s.end));
    std::cout << (exec ? "Graph" : (s.warm ? "Stream" : "Cold")) << "  GPU "
              << std::fixed << std::setprecision(2) << ms << " ms" << std::endl;
    s.warm = true;
    const int n = *s.count.host;
    if (n < 0 || n > Anchors) throw std::runtime_error("Invalid detection count");
    std::vector<Box> candidates;
    if (n <= Capacity) {
        candidates.assign(s.boxes.host, s.boxes.host + n);
    } else {
        // 密集帧仅重解码已得到的检测张量，不重跑网络或改动 Graph 绑定。
        Buffer<Box> all;
        all.allocate(n, false);
        candidates.resize(n);
        check(cudaMemsetAsync(s.count.gpu, 0, sizeof(int), s.stream));
        decodeBoxes(s.det.gpu, all.gpu, s.count.gpu, n, s.stream);
        check(cudaPeekAtLastError());
        s.count.download(s.stream);
        check(cudaStreamSynchronize(s.stream));
        if (*s.count.host != n) throw std::runtime_error("Detection count changed");
        check(cudaMemcpy(candidates.data(), all.gpu, all.bytes, cudaMemcpyDeviceToHost));
    }
    // 写图线程拥有独立副本，下一帧可以立即复用锁页内存。
    return {cv::Mat(Side, Side, CV_8UC3, s.overlay.host).clone(),
            cv::Mat(Side, Side, CV_8UC1, s.mask.host).clone(),
            std::move(candidates)};
}
