#pragma once
#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_runtime_api.h>
#include <string>
#include <vector>

// Fixed-shape channel contracts; spatial size and batch remain runtime dimensions.
// kind 0: concat(16,8,8) -> Conv32x16 1x1 -> SiLU -> HALF HWC8.
// kind 1: Conv16x8 3x3 -> SiLU -> HALF rounding -> Conv8x2 1x1 -> SiLU -> FLOAT NCHW.
// kind 2: Deconv32x16 k=s=2 -> HALF rounding -> Conv16x8 3x3 -> SiLU -> HALF HWC8.
// kind 3: kind 2 -> HALF rounding -> Conv8x2 1x1 -> SiLU -> FLOAT NCHW.
// kind 4: Conv8x4 3x3 -> SiLU -> HALF -> Conv4x8 3x3 -> HALF -> SiLU + residual.
// Original FP32 parameters are serialized. Only convolution operands are converted
// to HALF at initialization; projection operands preserve the prior plugin ABI.
class DeepFusionPlugin final : public nvinfer1::IPluginV2DynamicExt {
public:
    DeepFusionPlugin(int kind, const std::vector<float>& data) : mKind(kind), mData(data) {}
    ~DeepFusionPlugin() override { terminate(); }
    static int parameterCount(int kind) { return kind==0?528:kind==1?1178:kind==2?3224:kind==3?3242:kind==4?588:0; }
    nvinfer1::IPluginV2DynamicExt* clone() const noexcept override;
    nvinfer1::DimsExprs getOutputDimensions(int,const nvinfer1::DimsExprs*,int,nvinfer1::IExprBuilder&) noexcept override;
    bool supportsFormatCombination(int,const nvinfer1::PluginTensorDesc*,int,int) noexcept override;
    void configurePlugin(const nvinfer1::DynamicPluginTensorDesc*,int,const nvinfer1::DynamicPluginTensorDesc*,int) noexcept override;
    size_t getWorkspaceSize(const nvinfer1::PluginTensorDesc*,int,const nvinfer1::PluginTensorDesc*,int) const noexcept override { return 0; }
    int enqueue(const nvinfer1::PluginTensorDesc*,const nvinfer1::PluginTensorDesc*,const void* const*,void* const*,void*,cudaStream_t) noexcept override;
    nvinfer1::DataType getOutputDataType(int,const nvinfer1::DataType*,int) const noexcept override {
        return (mKind==1 || mKind==3)?nvinfer1::DataType::kFLOAT:nvinfer1::DataType::kHALF;
    }
    const char* getPluginType() const noexcept override { return "DeepFusionPlugin"; }
    const char* getPluginVersion() const noexcept override { return "1"; }
    int getNbOutputs() const noexcept override { return 1; }
    int initialize() noexcept override;
    void attachToContext(cudnnContext*,cublasContext*,nvinfer1::IGpuAllocator*) noexcept override;
    void detachFromContext() noexcept override { terminate(); }
    void terminate() noexcept override;
    void destroy() noexcept override { delete this; }
    size_t getSerializationSize() const noexcept override { return 2*sizeof(int)+mData.size()*sizeof(float); }
    void serialize(void*) const noexcept override;
    void setPluginNamespace(const char* ns) noexcept override { mNamespace=ns?ns:""; }
    const char* getPluginNamespace() const noexcept override { return mNamespace.c_str(); }
private:
    int mKind;
    std::vector<float> mData;
    void* mPacked=nullptr;
    float* mDevice=nullptr;
    bool mValid=true;
    std::string mNamespace;
};
class DeepFusionPluginCreator final : public nvinfer1::IPluginCreator {
public:
    DeepFusionPluginCreator();
    const char* getPluginName() const noexcept override { return "DeepFusionPlugin"; }
    const char* getPluginVersion() const noexcept override { return "1"; }
    const nvinfer1::PluginFieldCollection* getFieldNames() noexcept override { return &mFields; }
    nvinfer1::IPluginV2* createPlugin(const char*,const nvinfer1::PluginFieldCollection*) noexcept override;
    nvinfer1::IPluginV2* deserializePlugin(const char*,const void*,size_t) noexcept override;
    void setPluginNamespace(const char* ns) noexcept override { mNamespace=ns?ns:""; }
    const char* getPluginNamespace() const noexcept override { return mNamespace.c_str(); }
private:
    nvinfer1::PluginField mAttributes[2];
    nvinfer1::PluginFieldCollection mFields{};
    std::string mNamespace;
};
