#include "detection_tail_plugin.h"
#include <cstring>
#include <new>

using namespace nvinfer1;

DetectionTailPlugin::DetectionTailPlugin(int c, int h, int w)
    : mClasses(c), mInputH(h), mInputW(w) {}

DetectionTailPlugin::DetectionTailPlugin(const void* data) {
    int values[3];
    std::memcpy(values, data, sizeof(values));
    mClasses = values[0]; mInputH = values[1]; mInputW = values[2];
}

IPluginV2DynamicExt* DetectionTailPlugin::clone() const noexcept {
    auto* p = new (std::nothrow) DetectionTailPlugin(mClasses, mInputH, mInputW);
    if (p) p->setPluginNamespace(mNamespace.c_str());
    return p;
}

DimsExprs DetectionTailPlugin::getOutputDimensions(int, const DimsExprs* in,
    int n, IExprBuilder& e) noexcept {
    DimsExprs out{};
    if (n != 6) return out;
    const IDimensionExpr* count = e.constant(0);
    for (int s = 0; s < 3; ++s) {
        if (in[2*s].nbDims != 4) return out;
        auto* area = e.operation(DimensionOperation::kPROD, *in[2*s].d[2], *in[2*s].d[3]);
        count = e.operation(DimensionOperation::kSUM, *count, *area);
    }
    out.nbDims = 3;
    out.d[0] = in[0].d[0]; out.d[1] = e.constant(4 + mClasses); out.d[2] = count;
    return out;
}

bool DetectionTailPlugin::supportsFormatCombination(int pos, const PluginTensorDesc* d,
    int nIn, int nOut) noexcept {
    if (nIn != 6 || nOut != 1 || pos < 0 || pos > 6) return false;
    if (d[pos].format != TensorFormat::kLINEAR) return false;
    if (pos == 6) return d[pos].type == DataType::kFLOAT;
    if (pos == 0) return d[0].type == DataType::kFLOAT || d[0].type == DataType::kHALF;
    return d[pos].type == d[0].type;
}

void DetectionTailPlugin::configurePlugin(const DynamicPluginTensorDesc* in, int nIn,
    const DynamicPluginTensorDesc*, int nOut) noexcept {
    mValid = nIn == 6 && nOut == 1 && mClasses > 0 && mInputH > 0 && mInputW > 0;
    if (!mValid) return;
    for (int s = 0; s < 3; ++s) {
        const auto& r = in[2*s].desc.dims;
        const auto& c = in[2*s+1].desc.dims;
        mValid = mValid && r.nbDims == 4 && c.nbDims == 4;
        if (!mValid) return;
        mValid = r.d[1] == 64 && c.d[1] == mClasses;
        for (int j : {0, 2, 3}) {
            if (r.d[j] > 0 && c.d[j] > 0 && r.d[j] != c.d[j]) mValid = false;
        }
        if (!mValid) return;
    }
}

int DetectionTailPlugin::enqueue(const PluginTensorDesc* in, const PluginTensorDesc* out,
    const void* const* inputs, void* const* outputs, void*, cudaStream_t stream) noexcept {
    if (!mValid) return 1;
    const int batch = in[0].dims.d[0];
    if (batch <= 0) return 1;
    int total = 0;
    for (int s = 0; s < 3; ++s) {
        const auto& r = in[2*s].dims;
        const auto& c = in[2*s+1].dims;
        if (r.nbDims != 4 || c.nbDims != 4 || r.d[0] != batch || c.d[0] != batch ||
            r.d[1] != 64 || c.d[1] != mClasses || r.d[2] <= 0 || r.d[3] <= 0 ||
            r.d[2] != c.d[2] || r.d[3] != c.d[3] ||
            mInputH % r.d[2] || mInputW % r.d[3]) return 1;
        total += r.d[2] * r.d[3];
    }
    if (out[0].dims.nbDims != 3 || out[0].dims.d[0] != batch ||
        out[0].dims.d[1] != 4 + mClasses || out[0].dims.d[2] != total) return 1;
    int offset = 0;
    for (int s = 0; s < 3; ++s) {
        int h = in[2*s].dims.d[2], w = in[2*s].dims.d[3];
        auto err = launchDetectionTail(inputs[2*s], inputs[2*s+1],
            static_cast<float*>(outputs[0]), in[0].type == DataType::kHALF,
            batch, mClasses, h, w, total, offset,
            static_cast<float>(mInputH) / h, static_cast<float>(mInputW) / w, stream);
        if (err != cudaSuccess) return 1;
        offset += h*w;
    }
    return 0;
}

void DetectionTailPlugin::serialize(void* data) const noexcept {
    int values[] = {mClasses, mInputH, mInputW};
    std::memcpy(data, values, sizeof(values));
}

DetectionTailPluginCreator::DetectionTailPluginCreator() {
    mAttributes[0] = PluginField{"classes", nullptr, PluginFieldType::kINT32, 1};
    mAttributes[1] = PluginField{"input_h", nullptr, PluginFieldType::kINT32, 1};
    mAttributes[2] = PluginField{"input_w", nullptr, PluginFieldType::kINT32, 1};
    mFields.nbFields = 3; mFields.fields = mAttributes;
}

IPluginV2* DetectionTailPluginCreator::createPlugin(const char*, const PluginFieldCollection* fc) noexcept {
    int values[] = {0, 0, 0};
    if (!fc) return nullptr;
    for (int i = 0; i < fc->nbFields; ++i) {
        const auto& f = fc->fields[i];
        if (!f.name || !f.data || f.type != PluginFieldType::kINT32 || f.length != 1) continue;
        for (int j = 0; j < 3; ++j) if (!std::strcmp(f.name, mAttributes[j].name))
            std::memcpy(&values[j], f.data, sizeof(int));
    }
    if (values[0] <= 0 || values[1] <= 0 || values[2] <= 0) return nullptr;
    auto* p = new (std::nothrow) DetectionTailPlugin(values[0], values[1], values[2]);
    if (p) p->setPluginNamespace(mNamespace.c_str());
    return p;
}

IPluginV2* DetectionTailPluginCreator::deserializePlugin(const char*, const void* data, size_t len) noexcept {
    if (!data || len != 3*sizeof(int)) return nullptr;
    int v[3]; std::memcpy(v, data, sizeof(v));
    if (v[0] <= 0 || v[1] <= 0 || v[2] <= 0) return nullptr;
    auto* p = new (std::nothrow) DetectionTailPlugin(data);
    if (p) p->setPluginNamespace(mNamespace.c_str());
    return p;
}

REGISTER_TENSORRT_PLUGIN(DetectionTailPluginCreator);
