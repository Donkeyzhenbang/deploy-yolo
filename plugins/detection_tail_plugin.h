#pragma once

#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_runtime_api.h>
#include <string>

// Six NCHW tensors: reg0, cls0, reg1, cls1, reg2, cls2.
// Reg tensors have 4*16 channels. Output is FP32 [B,4+C,sum(Hs*Ws)].
// Only the decoder is replaced; all trained convolution weights are unchanged.
class DetectionTailPlugin final : public nvinfer1::IPluginV2DynamicExt {
public:
    DetectionTailPlugin(int classes, int inputH, int inputW);
    explicit DetectionTailPlugin(const void* data);
    nvinfer1::IPluginV2DynamicExt* clone() const noexcept override;
    nvinfer1::DimsExprs getOutputDimensions(int, const nvinfer1::DimsExprs*, int,
                                           nvinfer1::IExprBuilder&) noexcept override;
    bool supportsFormatCombination(int, const nvinfer1::PluginTensorDesc*, int, int) noexcept override;
    void configurePlugin(const nvinfer1::DynamicPluginTensorDesc*, int,
                         const nvinfer1::DynamicPluginTensorDesc*, int) noexcept override;
    size_t getWorkspaceSize(const nvinfer1::PluginTensorDesc*, int,
                            const nvinfer1::PluginTensorDesc*, int) const noexcept override { return 0; }
    int enqueue(const nvinfer1::PluginTensorDesc*, const nvinfer1::PluginTensorDesc*,
                const void* const*, void* const*, void*, cudaStream_t) noexcept override;
    nvinfer1::DataType getOutputDataType(int, const nvinfer1::DataType*, int) const noexcept override {
        return nvinfer1::DataType::kFLOAT;
    }
    const char* getPluginType() const noexcept override { return "DetectionTailPlugin"; }
    const char* getPluginVersion() const noexcept override { return "1"; }
    int getNbOutputs() const noexcept override { return 1; }
    int initialize() noexcept override { return 0; }
    void terminate() noexcept override {}
    void destroy() noexcept override { delete this; }
    size_t getSerializationSize() const noexcept override { return 3 * sizeof(int); }
    void serialize(void*) const noexcept override;
    void setPluginNamespace(const char* ns) noexcept override { mNamespace = ns ? ns : ""; }
    const char* getPluginNamespace() const noexcept override { return mNamespace.c_str(); }
private:
    int mClasses, mInputH, mInputW;
    bool mValid = true;
    std::string mNamespace;
};

class DetectionTailPluginCreator final : public nvinfer1::IPluginCreator {
public:
    DetectionTailPluginCreator();
    const char* getPluginName() const noexcept override { return "DetectionTailPlugin"; }
    const char* getPluginVersion() const noexcept override { return "1"; }
    const nvinfer1::PluginFieldCollection* getFieldNames() noexcept override { return &mFields; }
    nvinfer1::IPluginV2* createPlugin(const char*, const nvinfer1::PluginFieldCollection*) noexcept override;
    nvinfer1::IPluginV2* deserializePlugin(const char*, const void*, size_t) noexcept override;
    void setPluginNamespace(const char* ns) noexcept override { mNamespace = ns ? ns : ""; }
    const char* getPluginNamespace() const noexcept override { return mNamespace.c_str(); }
private:
    nvinfer1::PluginField mAttributes[3];
    nvinfer1::PluginFieldCollection mFields{};
    std::string mNamespace;
};

cudaError_t launchDetectionTail(const void* reg, const void* cls, float* out,
    bool halfInput, int batch, int classes, int h, int w, int total, int offset,
    float strideY, float strideX, cudaStream_t stream);
