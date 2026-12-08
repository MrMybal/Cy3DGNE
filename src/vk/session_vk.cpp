// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT

#include "cy3dgne/vk/session_vk.hpp"
#include "cy3dgne/core/pyramid.hpp"
#include "cy3dgne/core/residual.hpp"

#include "cynnl/vk/compute_kernel.hpp"
#include "cynnl/vk/inline_eval.hpp"
#include "cynnl/vk/retire.hpp"

#include "cy3dgne/vk/shader_programs.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <memory>
#include <array>
#include <string>
#include <vector>

namespace cy3dgne::vk {

namespace {

using cynnl::vk::ComputeKernel;
using cynnl::vk::InlinePath;

struct PyramidPC {
    uint32_t srcW;
    uint32_t srcH;
    uint32_t dstW;
    uint32_t dstH;
    float depthToMeters; // VkGbufferViews::depthToMeters (levels 0 and 1 read the depth)
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};
static_assert(sizeof(PyramidPC) == 32);

struct PredictPC {
    uint32_t width;
    uint32_t height;
    uint32_t w1;
    uint32_t h1;
    uint32_t w2;
    uint32_t h2;
    uint32_t w3;
    uint32_t h3;
    uint32_t numLayers;
    uint32_t hiddenWidth;
    uint32_t useOptimalLayout;
    float blendAlpha;
    float leakyAlpha;
    float cAoMin;
    float cAoMax;
    float maxStructDelta;
    float maxBounceDelta;
    float maxSssDelta;
    float gToneMin;
    float gToneMax;
    float depthToMeters; // VkGbufferViews::depthToMeters
};
static_assert(sizeof(PredictPC) == 84);

struct TemporalPC {
    uint32_t width;
    uint32_t height;
    uint32_t useHistory;
    float historyAlpha;
    float depthRejectThreshold;
    float normalRejectThreshold;
    float varianceClampGamma;
    float depthToMeters; // VkGbufferViews::depthToMeters
};
static_assert(sizeof(TemporalPC) == 32);

struct CompositePC {
    uint32_t width;
    uint32_t height;
    float structureIntensity;
    float toneIntensity;
};
static_assert(sizeof(CompositePC) == 16);

struct PseudoTargetPC {
    uint32_t width;
    uint32_t height;
    float cAoMin;
    float cAoMax;
    float maxStructDelta;
    float maxBounceDelta;
    float maxSssDelta;
    float gToneMin;
    float gToneMax;
    float relEpsilon;
    float charbEpsilon;
    float gradWeight;
    float gradEpsilon;
    float sssBoostWeight;
    float contactBoostWeight;
    float regAo;
    float regStruct;
    float regBounce;
    float regSss;
    float regTone;
    float regRawZ;
    float gradClip;
    uint32_t outputMode; // TrainSignal
};
static_assert(sizeof(PseudoTargetPC) == 92);

// Storage buffers per kernel (bindings 0..N-1 of set 0).
constexpr uint32_t kGbufPyrBindings = 9u;                       // G-buffer (5) + pyramid (4)
constexpr uint32_t kPredictFp16Buffers = kGbufPyrBindings + 2u + 5u;    // + out + desc + forPath(Fp16)
constexpr uint32_t kPredictDp4aBuffers = kGbufPyrBindings + 2u + 7u;    // + out + desc + forPath(Dp4a)
constexpr uint32_t kPredictCoopVecBuffers = kGbufPyrBindings + 2u + 6u; // + out + desc + forPath(CoopVec)
constexpr uint32_t kPredictCoopMatBuffers = kGbufPyrBindings + 1u + 3u; // + out + layers/weights/biases
constexpr uint32_t kMaxKernelBuffers = kPredictDp4aBuffers;

constexpr uint32_t kLinearGroupSize = 64u;  // [numthreads(64,1,1)] 1D kernels
constexpr uint32_t kCoopMatGroupSize = 32u; // [numthreads(32,1,1)] CoopMat kernel

struct PyramidDims {
    uint32_t w0, h0, w1, h1, w2, h2, w3, h3;
};

PyramidDims pyramidDims(uint32_t w, uint32_t h) noexcept {
    PyramidDims d{};
    d.w0 = w;
    d.h0 = h;
    d.w1 = std::max(1u, (w + 1u) / 2u);
    d.h1 = std::max(1u, (h + 1u) / 2u);
    d.w2 = std::max(1u, (d.w1 + 1u) / 2u);
    d.h2 = std::max(1u, (d.h1 + 1u) / 2u);
    d.w3 = std::max(1u, (d.w2 + 1u) / 2u);
    d.h3 = std::max(1u, (d.h2 + 1u) / 2u);
    return d;
}

uint64_t groupsFor(uint64_t items, uint32_t groupSize) noexcept {
    return (items + groupSize - 1u) / groupSize;
}

// Pack padded row-major FP16 weights for CoopMat ONLY when CyNNL converted its own CoopVec buffer
// to InferencingOptimal layout (e.g., forcing GpuCoopMat on RTX 3090).
std::vector<uint16_t> buildPaddedRowMajorHalfWeights(const cynnl::CpuNetwork& cpuNet, bool useEma) {
    const auto& src = useEma ? cpuNet.mlpEmaParams() : cpuNet.mlpMasterParams();
    const auto layers = cpuNet.mlp().layers();
    uint32_t totalHalves = 0u;
    for (const auto& lay : layers) {
        totalHalves += cynnl::alignUp16(lay.outDim) * cynnl::alignUp16(lay.inDim);
    }
    std::vector<uint16_t> out(std::max(totalHalves, 32u), 0u);
    uint32_t dstOff = 0u;
    for (const auto& lay : layers) {
        const uint32_t padIn = cynnl::alignUp16(lay.inDim);
        const uint32_t padOut = cynnl::alignUp16(lay.outDim);
        for (uint32_t o = 0u; o < lay.outDim; ++o) {
            for (uint32_t i = 0u; i < lay.inDim; ++i) {
                out[dstOff + o * padIn + i] = cynnl::floatToHalfBits(src[lay.weightOffset + o * lay.inDim + i]);
            }
        }
        dstOff += padOut * padIn;
    }
    return out;
}

// One loaded model: an inference-only VkNetwork whose weight buffers Cy3DGNE's kernels read through
// the CyNNL 0.3 inline contract (descriptor + InlineInferBindings), for master and EMA weights.
struct ModelSlotGpu {
    cynnl::vk::VkNetwork net;
    ResidualBounds bounds{};
    ModelPreset preset = ModelPreset::Balanced;
    uint32_t numLayers = 0u;
    uint32_t hiddenWidth = 32u;
    float leakyAlpha = 0.01f;
    cynnl::vk::InlineEvalDescBuffer descMaster;
    cynnl::vk::InlineEvalDescBuffer descEma;
    cynnl::vk::InlineInferBindings bindMaster;
    cynnl::vk::InlineInferBindings bindEma;
    cynnl::vk::InlineCompatibility compat;
    // Identity(48) -> MLP (>= 2 layers, hidden in {16, 32, 64}) -> 13 outputs: required by the
    // compile-time specialised Cy3DGNE CoopVec and DP4a kernels.
    bool identity48 = false;
    // Cy3DGNE CoopMat kernel: identity 48-D encoding, hidden width <= 64, <= 16 outputs.
    bool coopMatOk = false;
    // Populated ONLY if net.isCoopVecOptimalLayoutActive() && coopMatOk
    cynnl::vk::GpuBuffer coopMatRowMajorMaster;
    cynnl::vk::GpuBuffer coopMatRowMajorEma;

    // Upload staging layout (prepareModel / recordLoadModel): the VkNetwork upload image at 0
    // (VkNetwork::uploadStagingBytes), then the CoopMat row-major copies, 16-byte aligned.
    VkDeviceSize stagingNetBytes = 0u;
    VkDeviceSize stagingRowMajorMasterOffset = 0u;
    VkDeviceSize stagingRowMajorEmaOffset = 0u;
    VkDeviceSize stagingBytes = 0u;
    std::vector<uint16_t> rowMajorMaster; // released once the upload is recorded
    std::vector<uint16_t> rowMajorEma;

    [[nodiscard]] const cynnl::vk::InlineEvalDescBuffer& desc(bool useEma) const noexcept {
        return useEma ? descEma : descMaster;
    }
    [[nodiscard]] const cynnl::vk::InlineInferBindings& bindings(bool useEma) const noexcept {
        return useEma ? bindEma : bindMaster;
    }
};

Status checkSlice(const cynnl::vk::VkContext& ctx, BufferSlice s, VkDeviceSize needBytes, const char* name) {
    if (!s.valid()) {
        return Status::error(StatusCode::InvalidArgument, std::string(name) + ": empty buffer slice");
    }
    if (s.size < needBytes) {
        return Status::error(StatusCode::InvalidArgument,
                             std::string(name) + ": slice of " + std::to_string(s.size) + " bytes, " +
                                 std::to_string(needBytes) + " required");
    }
    const VkDeviceSize align = std::max<VkDeviceSize>(ctx.limits().minStorageBufferOffsetAlignment, 1u);
    if (s.offset % align != 0u) {
        return Status::error(StatusCode::InvalidArgument,
                             std::string(name) + ": offset not aligned to minStorageBufferOffsetAlignment");
    }
    if (s.size > ctx.limits().maxStorageBufferRange) {
        return Status::error(StatusCode::OutOfRange,
                             std::string(name) + ": slice exceeds maxStorageBufferRange (pass the exact range)");
    }
    return Status::success();
}

} // namespace

struct VkEnhancerSession::Impl {
    cynnl::vk::VkContext ctx; // shared handle (CyNNL 0.3): never dangles
    uint32_t maxWidth = 0u;
    uint32_t maxHeight = 0u;
    EnhancerBackend defaultBackend = EnhancerBackend::Auto;
    uint32_t maxFramesInFlight = 0u;

    // Descriptor sets for kernels that cannot use VK_KHR_push_descriptor.
    cynnl::vk::DescriptorArena arena;
    bool useArena = false;

    ComputeKernel kPyr0;
    ComputeKernel kPyr1;
    ComputeKernel kPyrDown;
    ComputeKernel kPredictFp16;
    ComputeKernel kPredictDp4a;
    // Identity(48) models, hidden width 16 / 32 / 64: fully specialised DP4a variants.
    ComputeKernel kPredictDp4a48[3];
    ComputeKernel kPredictCoopMat;
    ComputeKernel kPredictCoopVec;
    ComputeKernel kPredictAnalytical;
    ComputeKernel kExtractFeatures;
    ComputeKernel kBlendResiduals;
    ComputeKernel kTemporal;
    ComputeKernel kComposite;
    ComputeKernel kPseudoTargets;

    // 4-Level 3D-aware spatial pyramid buffers
    cynnl::vk::GpuBuffer pyr0Buf;
    cynnl::vk::GpuBuffer pyr1Buf;
    cynnl::vk::GpuBuffer pyr2Buf;
    cynnl::vk::GpuBuffer pyr3Buf;

    // Residual scratch & ping-pong history buffers
    cynnl::vk::GpuBuffer rawResABuf;
    cynnl::vk::GpuBuffer rawResBBuf;
    cynnl::vk::GpuBuffer histResBuf[2];
    uint32_t histReadIdx = 0u;
    bool lastUsedTemporal = false;
    bool hasHistory = false;
    uint32_t lastHistW = 0u;
    uint32_t lastHistH = 0u;

    // Previous geometry for temporal disocclusion rejection, written by the temporal kernel itself
    // (ping-pong with histResBuf): float4(normal.xyz, depth) + material class.
    cynnl::vk::GpuBuffer prevGeomBuf[2];
    cynnl::vk::GpuBuffer prevMatBuf[2];

    std::array<std::unique_ptr<ModelSlotGpu>, kMaxModelSlots> models{};
    ResidualBounds analyticalBounds{};
    uint64_t allocatedBytes = 0ull;

    // Models made by prepareModel(), installed by recordLoadModel() (one per slot).
    std::array<std::unique_ptr<ModelSlotGpu>, kMaxModelSlots> pending{};

    Result<std::unique_ptr<ModelSlotGpu>> createModelSlot(const Cy3dgneModel& model) const;
    Status recordModelUpload(VkCommandBuffer cmd, ModelSlotGpu& m, const Cy3dgneModel& model,
                             const cynnl::vk::StagingRange& staging) const;

    // Models replaced while frames may still be in flight (CyNNL RetireQueue, frame-index tokens).
    cynnl::vk::RetireQueue retired;
    uint64_t currentFrame = 0u;
    bool frameTracking = false;

    Status bind(ComputeKernel& k, VkCommandBuffer cmd, std::span<const BufferSlice> buffers,
                const void* pc, uint32_t pcBytes) {
        return k.bind(cmd, buffers, pc, pcBytes, useArena ? &arena : nullptr, cynnl::vk::BindingHint::Transient);
    }

    [[nodiscard]] const ModelSlotGpu* model(uint32_t slot) const noexcept {
        return slot < kMaxModelSlots ? models[slot].get() : nullptr;
    }

    // Backend chosen from the kernels this session could create on the device.
    EnhancerBackend resolveBackend(EnhancerBackend req) const noexcept {
        if (req == EnhancerBackend::Analytical) return EnhancerBackend::Analytical;
        const EnhancerBackend eff = (req == EnhancerBackend::Auto) ? defaultBackend : req;
        if (eff == EnhancerBackend::Analytical) return EnhancerBackend::Analytical;
        if (eff == EnhancerBackend::GpuCoopVec) {
            if (kPredictCoopVec.valid()) return EnhancerBackend::GpuCoopVec;
            if (kPredictCoopMat.valid()) return EnhancerBackend::GpuCoopMat;
            return EnhancerBackend::GpuFp16;
        }
        if (eff == EnhancerBackend::GpuCoopMat) {
            return kPredictCoopMat.valid() ? EnhancerBackend::GpuCoopMat : EnhancerBackend::GpuFp16;
        }
        if (eff == EnhancerBackend::GpuDp4a) {
            return kPredictDp4a.valid() ? EnhancerBackend::GpuDp4a : EnhancerBackend::GpuFp16;
        }
        if (eff == EnhancerBackend::GpuFp16 || eff == EnhancerBackend::CpuRef) {
            return EnhancerBackend::GpuFp16;
        }
        // Auto: CoopVec > CoopMat > DP4a (INT8) > FP16
        if (kPredictCoopVec.valid()) return EnhancerBackend::GpuCoopVec;
        if (kPredictCoopMat.valid()) return EnhancerBackend::GpuCoopMat;
        if (kPredictDp4a.valid()) return EnhancerBackend::GpuDp4a;
        return EnhancerBackend::GpuFp16;
    }

    // True when the backend is chosen by the Auto chain (request and session default both Auto):
    // a model that cannot use the chosen backend then falls back along the same chain (DP4a before
    // FP16), while an explicit request never silently switches to INT8.
    bool isAutoChain(EnhancerBackend req) const noexcept {
        return req == EnhancerBackend::Auto && defaultBackend == EnhancerBackend::Auto;
    }

    // Specialised DP4a kernel for an identity48 model, or nullptr (generic cynnlEvalInlineDp4a).
    ComputeKernel* dp4a48Kernel(const ModelSlotGpu& m) noexcept {
        if (!m.identity48) return nullptr;
        const int i = (m.hiddenWidth == 16u) ? 0 : (m.hiddenWidth == 32u) ? 1 : (m.hiddenWidth == 64u) ? 2 : -1;
        return (i >= 0 && kPredictDp4a48[i].valid()) ? &kPredictDp4a48[i] : nullptr;
    }

    // Lowers a session-level backend to what one model supports (queryInlineCompatibility).
    // autoChain: see isAutoChain (CoopVec/CoopMat fall back to DP4a before FP16).
    static EnhancerBackend backendForModel(EnhancerBackend be, const ModelSlotGpu& m, bool coopMatKernel,
                                           bool dp4aKernel, bool autoChain) noexcept {
        const EnhancerBackend nonCoop = (autoChain && dp4aKernel && m.compat.dp4a.supported)
                                            ? EnhancerBackend::GpuDp4a : EnhancerBackend::GpuFp16;
        if (be == EnhancerBackend::GpuCoopVec && !(m.compat.coopVec.supported && m.identity48)) {
            be = (coopMatKernel && m.coopMatOk) ? EnhancerBackend::GpuCoopMat : nonCoop;
        }
        if (be == EnhancerBackend::GpuCoopMat && !m.coopMatOk) be = nonCoop;
        if (be == EnhancerBackend::GpuDp4a && !m.compat.dp4a.supported) be = EnhancerBackend::GpuFp16;
        return be;
    }

    Status validateGbuffer(const VkGbufferViews& gbuf) const {
        if (gbuf.width == 0u || gbuf.height == 0u) {
            return Status::error(StatusCode::InvalidArgument, "VkGbufferViews: width/height must be > 0");
        }
        if (gbuf.width > maxWidth || gbuf.height > maxHeight) {
            return Status::error(StatusCode::OutOfRange, "Frame dimensions exceed session maxWidth/maxHeight");
        }
        const VkDeviceSize pix = static_cast<VkDeviceSize>(gbuf.width) * gbuf.height;
        if (auto st = checkSlice(ctx, gbuf.baseColorHDR, pix * sizeof(Float4), "baseColorHDR"); !st.ok()) return st;
        if (auto st = checkSlice(ctx, gbuf.albedoRoughness, pix * sizeof(Float4), "albedoRoughness"); !st.ok()) return st;
        if (auto st = checkSlice(ctx, gbuf.normalMetallic, pix * sizeof(Float4), "normalMetallic"); !st.ok()) return st;
        if (auto st = checkSlice(ctx, gbuf.depth, pix * sizeof(float), "depth"); !st.ok()) return st;
        if (auto st = checkSlice(ctx, gbuf.motionVectors, pix * sizeof(Float2), "motionVectors"); !st.ok()) return st;
        if (auto st = checkSlice(ctx, gbuf.materialClassId, pix * sizeof(uint32_t), "materialClassId"); !st.ok()) return st;
        if (!(std::isfinite(gbuf.depthToMeters) && gbuf.depthToMeters > 0.0f)) {
            return Status::error(StatusCode::InvalidArgument, "VkGbufferViews: depthToMeters must be finite and > 0");
        }
        return Status::success();
    }

    Status validatePredict(const EnhanceParams& params) const {
        if (resolveBackend(params.backend) == EnhancerBackend::Analytical) {
            return Status::success();
        }
        const float blendAlpha = std::clamp(params.modelBlendAlpha, 0.0f, 1.0f);
        const bool evalA = (blendAlpha < 1.0f) || (params.modelA == params.modelB);
        const bool evalB = (blendAlpha > 0.0f) && (params.modelA != params.modelB);
        if (evalA && !model(params.modelA)) {
            return Status::error(StatusCode::InvalidArgument, "Model A slot not loaded");
        }
        if (evalB && !model(params.modelB)) {
            return Status::error(StatusCode::InvalidArgument, "Model B slot not loaded");
        }
        return Status::success();
    }

    Status recordPredictSingleModel(
        VkCommandBuffer cmd,
        const VkGbufferViews& gbuf,
        const ModelSlotGpu& slot,
        EnhancerBackend sessionBackend,
        bool autoChain,
        bool useEma,
        BufferSlice dstResiduals) {
        const PyramidDims d = pyramidDims(gbuf.width, gbuf.height);
        const uint64_t totalPixels = static_cast<uint64_t>(gbuf.width) * gbuf.height;
        const EnhancerBackend backend = backendForModel(sessionBackend, slot, kPredictCoopMat.valid(),
                                                         kPredictDp4a.valid(), autoChain);

        PredictPC pc{};
        pc.width = gbuf.width;
        pc.height = gbuf.height;
        pc.w1 = d.w1; pc.h1 = d.h1;
        pc.w2 = d.w2; pc.h2 = d.h2;
        pc.w3 = d.w3; pc.h3 = d.h3;
        pc.numLayers = slot.numLayers;
        pc.hiddenWidth = slot.hiddenWidth;
        pc.useOptimalLayout = slot.net.isCoopVecOptimalLayoutActive() ? 1u : 0u;
        pc.blendAlpha = 0.0f;
        pc.leakyAlpha = slot.leakyAlpha;
        pc.cAoMin = slot.bounds.cAoMin;
        pc.cAoMax = slot.bounds.cAoMax;
        pc.maxStructDelta = slot.bounds.maxStructDelta;
        pc.maxBounceDelta = slot.bounds.maxBounceDelta;
        pc.maxSssDelta = slot.bounds.maxSssDelta;
        pc.gToneMin = slot.bounds.gToneMin;
        pc.gToneMax = slot.bounds.gToneMax;
        pc.depthToMeters = gbuf.depthToMeters;

        std::vector<BufferSlice> bufs = {
            gbuf.baseColorHDR, gbuf.albedoRoughness, gbuf.normalMetallic, gbuf.depth, gbuf.materialClassId,
            pyr0Buf.slice(), pyr1Buf.slice(), pyr2Buf.slice(), pyr3Buf.slice(),
            dstResiduals
        };

        if (backend == EnhancerBackend::GpuCoopMat && kPredictCoopMat.valid()) {
            const BufferSlice cmWeights = slot.net.isCoopVecOptimalLayoutActive()
                ? ((useEma && slot.net.config().ema.enabled) ? slot.coopMatRowMajorEma.slice()
                                                             : slot.coopMatRowMajorMaster.slice())
                : slot.net.mlpCoopVecWeightsBuffer(useEma);
            bufs.push_back(slot.net.mlpCoopVecLayerDescsBuffer());
            bufs.push_back(cmWeights);
            bufs.push_back(slot.net.mlpCoopVecBiasesBuffer(useEma));
            if (auto st = bind(kPredictCoopMat, cmd, bufs, &pc, sizeof(pc)); !st.ok()) return st;
            kPredictCoopMat.dispatchLinear(cmd, groupsFor(totalPixels, kCoopMatGroupSize));
            return Status::success();
        }

        // Inline contract: descriptor, then the evaluator's buffers in InlineInferBindings order.
        InlinePath path = InlinePath::Fp16;
        ComputeKernel* kernel = &kPredictFp16;
        if (backend == EnhancerBackend::GpuCoopVec && kPredictCoopVec.valid()) {
            path = InlinePath::CoopVec;
            kernel = &kPredictCoopVec;
        } else if (backend == EnhancerBackend::GpuDp4a && kPredictDp4a.valid()) {
            path = InlinePath::Dp4a;
            kernel = &kPredictDp4a;
            if (ComputeKernel* spec = dp4a48Kernel(slot)) {
                kernel = spec; // same bindings, compile-time specialised network shape
            }
        }
        bufs.push_back(slot.desc(useEma).slice());
        for (const BufferSlice& s : slot.bindings(useEma).forPath(path)) {
            bufs.push_back(s);
        }
        if (auto st = bind(*kernel, cmd, bufs, &pc, sizeof(pc)); !st.ok()) return st;
        kernel->dispatchLinear(cmd, groupsFor(totalPixels, kLinearGroupSize));
        return Status::success();
    }
};

VkEnhancerSession::VkEnhancerSession() = default;
VkEnhancerSession::~VkEnhancerSession() = default;
VkEnhancerSession::VkEnhancerSession(VkEnhancerSession&&) noexcept = default;
VkEnhancerSession& VkEnhancerSession::operator=(VkEnhancerSession&&) noexcept = default;

Result<VkEnhancerSession> VkEnhancerSession::create(
    const cynnl::vk::VkContext& ctx,
    const VkEnhancerCreateInfo& info) {
    if (!ctx.valid()) {
        return Status::error(StatusCode::InvalidArgument, "VkEnhancerSession::create: invalid VkContext");
    }
    if (info.maxWidth == 0u || info.maxHeight == 0u) {
        return Status::error(StatusCode::InvalidArgument, "VkEnhancerCreateInfo maxWidth/maxHeight must be > 0");
    }

    auto impl = std::make_unique<Impl>();
    impl->ctx = ctx;
    impl->maxWidth = info.maxWidth;
    impl->maxHeight = info.maxHeight;
    impl->defaultBackend = info.defaultBackend;
    impl->maxFramesInFlight = info.maxFramesInFlight;

    const auto& caps = ctx.capabilities();
    const uint32_t maxStageBuffers = ctx.limits().maxPerStageDescriptorStorageBuffers;

    // SPIR-V of a Cy3DGNE program: VkEnhancerCreateInfo::shaderSource, then the context's
    // ExternalVkContext::shaderSource, then the embedded copy (cy3dgne/vk/shader_programs.hpp).
    const cynnl::vk::IShaderBinarySource* ctxSource = ctx.shaderSource();
    auto programSpirv = [&](std::string_view name) -> std::span<const uint32_t> {
        std::span<const uint32_t> words;
        if (info.shaderSource != nullptr) words = info.shaderSource->spirv(name);
        if (words.empty() && ctxSource != nullptr) words = ctxSource->spirv(name);
        if (words.empty()) words = embeddedSpirv(name);
        return words;
    };

    auto makeKernel = [&](const char* program, uint32_t buffers, uint32_t pcBytes, ComputeKernel& out,
                          bool subgroup32 = false) -> Status {
        const cynnl::vk::SpirvProgramInfo* prog = findSpirvProgram(program);
        if (prog == nullptr) {
            return Status::error(StatusCode::InvalidArgument, std::string("unknown Cy3DGNE program ") + program);
        }
        const std::span<const uint32_t> spv = programSpirv(program);
        if (spv.empty()) {
            return Status::error(StatusCode::Unsupported,
                                 std::string("Cy3DGNE program ") + program +
                                     " has no SPIR-V (give it through VkEnhancerCreateInfo::shaderSource or "
                                     "ExternalVkContext::shaderSource, or build with CY3DGNE_EMBED_SPIRV=ON)");
        }
        if (auto st = cynnl::vk::validateSpirv(spv, program); !st.ok()) return st;
        const char* entry = prog->entryPoint;
        if (buffers > maxStageBuffers) {
            return Status::error(StatusCode::Unsupported,
                                 std::string(entry) + " needs " + std::to_string(buffers) +
                                     " storage buffers, maxPerStageDescriptorStorageBuffers is " +
                                     std::to_string(maxStageBuffers));
        }
        cynnl::vk::ComputeKernelDesc kd{};
        kd.spirv = spv;
        kd.entryPoint = entry;
        kd.storageBufferCount = buffers;
        kd.pushConstantBytes = pcBytes;
        if (subgroup32) {
            kd.requiredSubgroupSize = 32u;  // honoured only with subgroupSizeControl
            kd.requireFullSubgroups = true; // honoured only with computeFullSubgroups
        }
        auto r = ComputeKernel::create(ctx, kd);
        if (!r.ok()) return r.status();
        out = std::move(r.value());
        return Status::success();
    };

    // Required kernels: any failure fails the session.
    struct Required {
        const char* program;
        uint32_t buffers;
        uint32_t pcBytes;
        ComputeKernel* out;
    };
    const Required required[] = {
        {"cy3dgne_pyramid_level0", 6u, sizeof(PyramidPC), &impl->kPyr0},
        {"cy3dgne_pyramid_level1", 6u, sizeof(PyramidPC), &impl->kPyr1},
        {"cy3dgne_pyramid_downsample", 2u, sizeof(PyramidPC), &impl->kPyrDown},
        {"cy3dgne_predict_fp16", kPredictFp16Buffers, sizeof(PredictPC), &impl->kPredictFp16},
        {"cy3dgne_predict_analytical", kGbufPyrBindings + 1u, sizeof(PredictPC), &impl->kPredictAnalytical},
        {"cy3dgne_extract_features", kGbufPyrBindings + 1u, sizeof(PredictPC), &impl->kExtractFeatures},
        {"cy3dgne_blend_residuals", 3u, sizeof(PredictPC), &impl->kBlendResiduals},
        {"cy3dgne_temporal_stabilize", 11u, sizeof(TemporalPC), &impl->kTemporal},
        {"cy3dgne_composite_enhanced", 4u, sizeof(CompositePC), &impl->kComposite},
        {"cy3dgne_train_pseudo_targets", 8u, sizeof(PseudoTargetPC), &impl->kPseudoTargets},
    };
    for (const Required& k : required) {
        if (auto st = makeKernel(k.program, k.buffers, k.pcBytes, *k.out); !st.ok()) {
            return st;
        }
    }

    // Optional kernels: only when the features are enabled on the device (CyNNL 0.3 capabilities
    // are the intersection of supported and enabled); a failure disables that backend only.
    if (caps.supportsDp4a) {
        (void)makeKernel("cy3dgne_predict_dp4a", kPredictDp4aBuffers, sizeof(PredictPC), impl->kPredictDp4a);
        const char* dp4a48[3] = {"cy3dgne_predict_dp4a48_w16", "cy3dgne_predict_dp4a48_w32",
                                 "cy3dgne_predict_dp4a48_w64"};
        for (int i = 0; i < 3; ++i) {
            (void)makeKernel(dp4a48[i], kPredictDp4aBuffers, sizeof(PredictPC), impl->kPredictDp4a48[i]);
        }
    }
    // The Cy3DGNE CoopMat kernel accumulates in FP16.
    if (caps.canUseCoopMat16x16x16 && caps.coopMatSupportsFp16Accum) {
        (void)makeKernel("cy3dgne_predict_coopmat", kPredictCoopMatBuffers, sizeof(PredictPC), impl->kPredictCoopMat,
                         true);
    }
    if (caps.supportsCoopVec) {
        (void)makeKernel("cy3dgne_predict_coopvec", kPredictCoopVecBuffers, sizeof(PredictPC), impl->kPredictCoopVec);
    }

    // Descriptor arena only for kernels bound without VK_KHR_push_descriptor.
    const ComputeKernel* all[] = {
        &impl->kPyr0, &impl->kPyr1, &impl->kPyrDown, &impl->kPredictFp16, &impl->kPredictDp4a,
        &impl->kPredictCoopMat, &impl->kPredictCoopVec, &impl->kPredictAnalytical, &impl->kExtractFeatures,
        &impl->kBlendResiduals, &impl->kTemporal, &impl->kComposite, &impl->kPseudoTargets,
        &impl->kPredictDp4a48[0], &impl->kPredictDp4a48[1], &impl->kPredictDp4a48[2]};
    for (const ComputeKernel* k : all) {
        if (k->valid() && !k->usesPushDescriptors()) {
            impl->useArena = true;
        }
    }
    if (impl->useArena) {
        cynnl::vk::DescriptorArenaDesc ad{};
        ad.frameSlots = std::max(info.maxFramesInFlight, 1u);
        ad.maxBuffersPerSet = kMaxKernelBuffers;
        auto arenaRes = cynnl::vk::DescriptorArena::create(ctx, ad);
        if (!arenaRes.ok()) return arenaRes.status();
        impl->arena = std::move(arenaRes.value());
    }

    // Allocate GPU working buffers sized for maxWidth x maxHeight
    const uint64_t maxPix = static_cast<uint64_t>(info.maxWidth) * info.maxHeight;
    const PyramidDims d = pyramidDims(info.maxWidth, info.maxHeight);

    auto allocBuf = [&](cynnl::vk::GpuBuffer& dst, VkDeviceSize bytes) -> Status {
        auto r = cynnl::vk::GpuBuffer::create(
            ctx, std::max<VkDeviceSize>(bytes, 64),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!r.ok()) return r.status();
        impl->allocatedBytes += r.value().size();
        dst = std::move(r.value());
        return Status::success();
    };

    if (auto st = allocBuf(impl->pyr0Buf, maxPix * sizeof(Float4)); !st.ok()) return st;
    if (auto st = allocBuf(impl->pyr1Buf, static_cast<uint64_t>(d.w1) * d.h1 * sizeof(PyramidTexel)); !st.ok()) return st;
    if (auto st = allocBuf(impl->pyr2Buf, static_cast<uint64_t>(d.w2) * d.h2 * sizeof(PyramidTexel)); !st.ok()) return st;
    if (auto st = allocBuf(impl->pyr3Buf, static_cast<uint64_t>(d.w3) * d.h3 * sizeof(PyramidTexel)); !st.ok()) return st;

    if (auto st = allocBuf(impl->rawResABuf, maxPix * sizeof(ResidualPacket)); !st.ok()) return st;
    if (auto st = allocBuf(impl->rawResBBuf, maxPix * sizeof(ResidualPacket)); !st.ok()) return st;
    if (auto st = allocBuf(impl->histResBuf[0], maxPix * sizeof(ResidualPacket)); !st.ok()) return st;
    if (auto st = allocBuf(impl->histResBuf[1], maxPix * sizeof(ResidualPacket)); !st.ok()) return st;

    for (uint32_t i = 0u; i < 2u; ++i) {
        if (auto st = allocBuf(impl->prevGeomBuf[i], maxPix * sizeof(Float4)); !st.ok()) return st;
        if (auto st = allocBuf(impl->prevMatBuf[i], maxPix * sizeof(uint32_t)); !st.ok()) return st;
    }

    VkEnhancerSession sess;
    sess.impl_ = std::move(impl);
    return sess;
}

namespace {

Status checkModel(const Cy3dgneModel& model) {
    if (model.network.inputDim() != kFeatureDim || model.network.outputDim() != kResidualDim) {
        return Status::error(StatusCode::InvalidArgument, "Model dimensions must be 48 -> 13");
    }
    return validateResidualBounds(model.bounds);
}

VkDeviceSize alignUp16(VkDeviceSize v) noexcept {
    return (v + 15u) & ~static_cast<VkDeviceSize>(15u);
}

} // namespace

// Everything a model needs on the GPU, nothing uploaded yet: no command recorded or submitted.
Result<std::unique_ptr<ModelSlotGpu>> VkEnhancerSession::Impl::createModelSlot(const Cy3dgneModel& model) const {
    if (auto st = checkModel(model); !st.ok()) return st;
    const cynnl::NetworkConfig& cfg = model.network.config();

    // The inline FP16 evaluator is the universal path: a model it cannot run is refused up front.
    const cynnl::vk::InlineCompatibility compat = cynnl::vk::queryInlineCompatibility(cfg, ctx.capabilities());
    if (!compat.fp16.supported) {
        return Status::error(StatusCode::Unsupported, "Model cannot be evaluated inline: " + compat.fp16.reason);
    }

    // Inference-only VkNetwork: Cy3DGNE never records CyNNL inference, it reads the weights inline
    // CyNNL 0.4 still creates the network's own pipelines during preparation.
    cynnl::vk::VkNetworkCreateInfo nci{};
    nci.config = cfg;
    nci.enableTraining = false;
    nci.enableFusedInference = true;
    nci.maxInferBatchSize = 64u;
    nci.maxTrainBatchSize = 0u;
    nci.inferBackend = cynnl::ExecutionBackend::Auto;

    auto netRes = cynnl::vk::VkNetwork::create(ctx, nci); // validateNetworkConfig()
    if (!netRes.ok()) return netRes.status();

    auto m = std::make_unique<ModelSlotGpu>();
    m->net = std::move(netRes.value());
    m->bounds = model.bounds;
    m->preset = model.preset;
    m->numLayers = static_cast<uint32_t>(model.network.mlp().layers().size());
    m->hiddenWidth = cfg.mlp.hiddenWidth;
    m->leakyAlpha = cfg.mlp.leakyReluAlpha;
    m->compat = compat;

    auto descMaster = cynnl::vk::InlineEvalDescBuffer::create(ctx, m->net, false);
    if (!descMaster.ok()) return descMaster.status();
    auto descEma = cynnl::vk::InlineEvalDescBuffer::create(ctx, m->net, true);
    if (!descEma.ok()) return descEma.status();
    m->descMaster = std::move(descMaster.value());
    m->descEma = std::move(descEma.value());
    m->bindMaster = cynnl::vk::inlineInferBindings(m->net, false);
    m->bindEma = cynnl::vk::inlineInferBindings(m->net, true);

    {
        const uint32_t hw = cfg.mlp.hiddenWidth;
        m->identity48 = cfg.encoding.type == cynnl::EncodingType::Identity &&
                        cfg.encoding.inputDim == kFeatureDim && kResidualDim <= 16u &&
                        m->numLayers >= 2u &&
                        (hw == 16u || hw == 32u || hw == 64u);
    }

    // The Cy3DGNE CoopMat kernel feeds the 48 raw features to a <= 64-wide MLP with <= 16 outputs.
    m->coopMatOk = kPredictCoopMat.valid() &&
                   cfg.encoding.type == cynnl::EncodingType::Identity &&
                   cfg.encoding.inputDim == kFeatureDim &&
                   cfg.mlp.hiddenWidth <= 64u && kResidualDim <= 16u && m->numLayers >= 2u;

    m->stagingNetBytes = m->net.uploadStagingBytes();
    m->stagingBytes = m->stagingNetBytes;

    // If CoopVec optimal layout is active, keep a tiny (~16 KB) padded row-major copy for CoopMat.
    if (m->coopMatOk && m->net.isCoopVecOptimalLayoutActive()) {
        m->rowMajorMaster = buildPaddedRowMajorHalfWeights(model.network, false);
        m->rowMajorEma = buildPaddedRowMajorHalfWeights(model.network, true);
        auto makeDst = [&](size_t halfs, cynnl::vk::GpuBuffer& dst) -> Status {
            auto devRes = cynnl::vk::GpuBuffer::create(
                ctx, static_cast<VkDeviceSize>(halfs) * sizeof(uint16_t),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            if (!devRes.ok()) return devRes.status();
            dst = std::move(devRes.value());
            return Status::success();
        };
        if (auto st = makeDst(m->rowMajorMaster.size(), m->coopMatRowMajorMaster); !st.ok()) return st;
        if (auto st = makeDst(m->rowMajorEma.size(), m->coopMatRowMajorEma); !st.ok()) return st;
        m->stagingRowMajorMasterOffset = alignUp16(m->stagingBytes);
        m->stagingBytes = m->stagingRowMajorMasterOffset + m->rowMajorMaster.size() * sizeof(uint16_t);
        m->stagingRowMajorEmaOffset = alignUp16(m->stagingBytes);
        m->stagingBytes = m->stagingRowMajorEmaOffset + m->rowMajorEma.size() * sizeof(uint16_t);
    }
    return m;
}

// Writes the staging bytes and records the copies, then the barrier that makes them visible to
// Cy3DGNE's compute kernels. Validates everything before recording: on failure nothing is recorded.
Status VkEnhancerSession::Impl::recordModelUpload(VkCommandBuffer cmd, ModelSlotGpu& m, const Cy3dgneModel& model,
                                                  const cynnl::vk::StagingRange& staging) const {
    if (cmd == VK_NULL_HANDLE) {
        return Status::error(StatusCode::InvalidArgument, "recordLoadModel: null command buffer");
    }
    if (!staging.buffer.valid() || staging.buffer.size < m.stagingBytes) {
        return Status::error(StatusCode::InvalidArgument, "recordLoadModel: staging range smaller than " +
                                                          std::to_string(m.stagingBytes) + " bytes");
    }
    if (staging.mapped == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "recordLoadModel: staging range is not mapped");
    }
    if (model.network.config().mlp.hiddenWidth != m.hiddenWidth ||
        static_cast<uint32_t>(model.network.mlp().layers().size()) != m.numLayers) {
        return Status::error(StatusCode::InvalidArgument,
                             "recordLoadModel: the model differs from the one given to prepareModel");
    }

    const cynnl::vk::StagingRange netRange{
        cynnl::vk::BufferSlice{staging.buffer.buffer, staging.buffer.offset, m.stagingNetBytes, 0u}, staging.mapped};
    // CyNNL records its own entry barrier first; it records no exit barrier (ours is below).
    if (auto st = m.net.recordUploadFromCpu(cmd, model.network, netRange); !st.ok()) return st;

    auto copyHalfs = [&](std::vector<uint16_t>& halfs, VkDeviceSize off, const cynnl::vk::GpuBuffer& dst) {
        if (halfs.empty()) return;
        const VkDeviceSize bytes = halfs.size() * sizeof(uint16_t);
        std::memcpy(static_cast<std::byte*>(staging.mapped) + off, halfs.data(), static_cast<size_t>(bytes));
        const VkBufferCopy cp{staging.buffer.offset + off, 0u, bytes};
        ctx.table().vkCmdCopyBuffer(cmd, staging.buffer.buffer, dst.handle(), 1u, &cp);
        halfs.clear();
        halfs.shrink_to_fit();
    };
    copyHalfs(m.rowMajorMaster, m.stagingRowMajorMasterOffset, m.coopMatRowMajorMaster);
    copyHalfs(m.rowMajorEma, m.stagingRowMajorEmaOffset, m.coopMatRowMajorEma);

    // Transfers and CyNNL's layout conversion (CoopVec) -> every Cy3DGNE kernel that reads weights.
    ctx.memoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT);
    return Status::success();
}

Result<uint64_t> VkEnhancerSession::prepareModel(uint32_t slot, const Cy3dgneModel& model) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "Session not initialized");
    if (slot >= kMaxModelSlots) return Status::error(StatusCode::OutOfRange, "Model slot out of range");
    if (impl_->models[slot] && impl_->maxFramesInFlight == 0u) {
        return Status::error(StatusCode::InvalidArgument,
                             "prepareModel: replacing a loaded slot needs frame tracking "
                             "(VkEnhancerCreateInfo::maxFramesInFlight > 0); use loadModel() otherwise");
    }
    auto m = impl_->createModelSlot(model);
    if (!m.ok()) return m.status();
    const uint64_t bytes = static_cast<uint64_t>(m.value()->stagingBytes);
    impl_->pending[slot] = std::move(m.value()); // an earlier, unrecorded preparation is dropped
    return bytes;
}

Status VkEnhancerSession::recordLoadModel(VkCommandBuffer cmd, uint32_t slot, const Cy3dgneModel& model,
                                          const cynnl::vk::StagingRange& staging) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "Session not initialized");
    if (slot >= kMaxModelSlots) return Status::error(StatusCode::OutOfRange, "Model slot out of range");
    if (!impl_->pending[slot]) {
        return Status::error(StatusCode::InvalidArgument, "recordLoadModel: call prepareModel for this slot first");
    }
    if (auto st = checkModel(model); !st.ok()) return st;
    if (impl_->models[slot] && impl_->maxFramesInFlight == 0u) {
        return Status::error(StatusCode::InvalidArgument,
                             "recordLoadModel: replacing a loaded slot needs frame tracking "
                             "(VkEnhancerCreateInfo::maxFramesInFlight > 0); use loadModel() otherwise");
    }
    if (auto st = impl_->recordModelUpload(cmd, *impl_->pending[slot], model, staging); !st.ok()) return st;

    // The slot now serves every command recorded after this one (same or later submission).
    std::unique_ptr<ModelSlotGpu> previous = std::move(impl_->models[slot]);
    impl_->models[slot] = std::move(impl_->pending[slot]);
    if (previous) {
        // Read by frames still in flight: released maxFramesInFlight frames after the current one.
        impl_->retired.retire(std::move(previous), impl_->currentFrame);
    }
    return Status::success();
}

Status VkEnhancerSession::loadModel(
    uint32_t slot,
    VkQueue queue,
    VkCommandPool cmdPool,
    const Cy3dgneModel& model) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "Session not initialized");
    if (slot >= kMaxModelSlots) return Status::error(StatusCode::OutOfRange, "Model slot out of range");
    const cynnl::vk::VkContext& ctx = impl_->ctx;

    auto created = impl_->createModelSlot(model);
    if (!created.ok()) return created.status();
    std::unique_ptr<ModelSlotGpu> gpuSlot = std::move(created.value());

    // Same commands as recordLoadModel, in a one-shot submission with its own staging buffer.
    auto stgRes = cynnl::vk::GpuBuffer::create(
        ctx, gpuSlot->stagingBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!stgRes.ok()) return stgRes.status();
    cynnl::vk::GpuBuffer& stg = stgRes.value();
    void* mapped = nullptr;
    if (const VkResult res = ctx.table().vkMapMemory(ctx.device(), stg.memory(), stg.memoryOffset(),
                                                     gpuSlot->stagingBytes, 0u, &mapped);
        res != VK_SUCCESS) {
        return Status::deviceError(static_cast<int32_t>(res), "loadModel: vkMapMemory failed");
    }
    Status recorded = Status::success();
    Status submitted = cynnl::vk::submitOneShot(ctx, queue, cmdPool, [&](VkCommandBuffer cmd) {
        recorded = impl_->recordModelUpload(cmd, *gpuSlot, model, cynnl::vk::StagingRange{stg.slice(), mapped});
    });
    ctx.table().vkUnmapMemory(ctx.device(), stg.memory());
    if (!recorded.ok()) return recorded;
    if (!submitted.ok()) return submitted;

    // Hot swap: the previous network may still be read by command buffers in flight.
    std::unique_ptr<ModelSlotGpu> previous = std::move(impl_->models[slot]);
    impl_->models[slot] = std::move(gpuSlot);
    impl_->pending[slot].reset();
    if (previous) {
        if (impl_->frameTracking) {
            impl_->retired.retire(std::move(previous), impl_->currentFrame);
        } else {
            const VkResult res = ctx.table().vkQueueWaitIdle(queue);
            previous.reset();
            if (res != VK_SUCCESS) {
                return Status::deviceError(static_cast<int32_t>(res), "vkQueueWaitIdle failed while replacing a model");
            }
        }
    }
    return Status::success();
}

bool VkEnhancerSession::hasModel(uint32_t slot) const noexcept {
    return impl_ && impl_->model(slot) != nullptr;
}

EnhancerBackend VkEnhancerSession::resolveBackend(EnhancerBackend requested) const noexcept {
    return impl_ ? impl_->resolveBackend(requested) : EnhancerBackend::GpuFp16;
}

EnhancerBackend VkEnhancerSession::resolveBackend(EnhancerBackend requested, uint32_t slot) const noexcept {
    if (!impl_) return EnhancerBackend::GpuFp16;
    const EnhancerBackend be = impl_->resolveBackend(requested);
    const ModelSlotGpu* m = impl_->model(slot);
    if (be == EnhancerBackend::Analytical || !m) return be;
    return Impl::backendForModel(be, *m, impl_->kPredictCoopMat.valid(), impl_->kPredictDp4a.valid(),
                                 impl_->isAutoChain(requested));
}

void VkEnhancerSession::beginFrame(uint64_t frameIndex) noexcept {
    if (!impl_ || impl_->maxFramesInFlight == 0u) return;
    const uint32_t n = impl_->maxFramesInFlight;
    impl_->frameTracking = true;
    impl_->currentFrame = frameIndex;
    if (impl_->useArena) {
        impl_->arena.beginFrame(static_cast<uint32_t>(frameIndex % n));
    }
    if (frameIndex >= n) {
        impl_->retired.collectGarbage(frameIndex - n);
    }
}

void VkEnhancerSession::resetHistory() noexcept {
    if (impl_) {
        impl_->hasHistory = false;
    }
}

Status VkEnhancerSession::recordBuildGbufferPyramid(VkCommandBuffer cmd, const VkGbufferViews& gbuf) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "Session not initialized");
    if (auto st = impl_->validateGbuffer(gbuf); !st.ok()) return st;
    const PyramidDims d = pyramidDims(gbuf.width, gbuf.height);
    const cynnl::vk::VkContext& ctx = impl_->ctx;

    const std::array<BufferSlice, 6> gbufPyrBufs = {
        gbuf.baseColorHDR, gbuf.normalMetallic, gbuf.depth, gbuf.materialClassId,
        impl_->pyr0Buf.slice(), impl_->pyr1Buf.slice()
    };

    // Level 0 (1x) & Level 1 (2x) can execute concurrently from the same G-Buffer!
    const PyramidPC pc0{d.w0, d.h0, d.w0, d.h0, gbuf.depthToMeters, 0u, 0u, 0u};
    if (auto st = impl_->bind(impl_->kPyr0, cmd, gbufPyrBufs, &pc0, sizeof(pc0)); !st.ok()) return st;
    impl_->kPyr0.dispatch(cmd, (d.w0 + 7u) / 8u, (d.h0 + 7u) / 8u);

    const PyramidPC pc1{d.w0, d.h0, d.w1, d.h1, gbuf.depthToMeters, 0u, 0u, 0u};
    if (auto st = impl_->bind(impl_->kPyr1, cmd, gbufPyrBufs, &pc1, sizeof(pc1)); !st.ok()) return st;
    impl_->kPyr1.dispatch(cmd, (d.w1 + 7u) / 8u, (d.h1 + 7u) / 8u);
    ctx.barrierComputeToCompute(cmd);

    // Level 2 (4x) from Level 1
    const std::array<BufferSlice, 2> d2 = {impl_->pyr1Buf.slice(), impl_->pyr2Buf.slice()};
    const PyramidPC pc2{d.w1, d.h1, d.w2, d.h2, 1.0f, 0u, 0u, 0u};
    if (auto st = impl_->bind(impl_->kPyrDown, cmd, d2, &pc2, sizeof(pc2)); !st.ok()) return st;
    impl_->kPyrDown.dispatch(cmd, (d.w2 + 7u) / 8u, (d.h2 + 7u) / 8u);
    ctx.barrierComputeToCompute(cmd);

    // Level 3 (8x) from Level 2
    const std::array<BufferSlice, 2> d3 = {impl_->pyr2Buf.slice(), impl_->pyr3Buf.slice()};
    const PyramidPC pc3{d.w2, d.h2, d.w3, d.h3, 1.0f, 0u, 0u, 0u};
    if (auto st = impl_->bind(impl_->kPyrDown, cmd, d3, &pc3, sizeof(pc3)); !st.ok()) return st;
    impl_->kPyrDown.dispatch(cmd, (d.w3 + 7u) / 8u, (d.h3 + 7u) / 8u);
    ctx.barrierComputeToCompute(cmd);
    return Status::success();
}

Status VkEnhancerSession::recordPredictResiduals(
    VkCommandBuffer cmd,
    const VkGbufferViews& gbuf,
    const EnhanceParams& params) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "Session not initialized");
    if (auto st = impl_->validateGbuffer(gbuf); !st.ok()) return st;
    if (auto st = impl_->validatePredict(params); !st.ok()) return st;

    const cynnl::vk::VkContext& ctx = impl_->ctx;
    const EnhancerBackend backend = impl_->resolveBackend(params.backend);
    const bool autoChain = impl_->isAutoChain(params.backend);
    const uint64_t totalPixels = static_cast<uint64_t>(gbuf.width) * gbuf.height;

    if (backend == EnhancerBackend::Analytical) {
        const PyramidDims d = pyramidDims(gbuf.width, gbuf.height);
        PredictPC pc{};
        pc.width = gbuf.width; pc.height = gbuf.height;
        pc.w1 = d.w1; pc.h1 = d.h1; pc.w2 = d.w2; pc.h2 = d.h2; pc.w3 = d.w3; pc.h3 = d.h3;
        pc.depthToMeters = gbuf.depthToMeters;
        pc.cAoMin = impl_->analyticalBounds.cAoMin;
        pc.cAoMax = impl_->analyticalBounds.cAoMax;
        pc.maxStructDelta = impl_->analyticalBounds.maxStructDelta;
        pc.maxBounceDelta = impl_->analyticalBounds.maxBounceDelta;
        pc.maxSssDelta = impl_->analyticalBounds.maxSssDelta;
        pc.gToneMin = impl_->analyticalBounds.gToneMin;
        pc.gToneMax = impl_->analyticalBounds.gToneMax;

        const std::array<BufferSlice, 10> bufs = {
            gbuf.baseColorHDR, gbuf.albedoRoughness, gbuf.normalMetallic, gbuf.depth, gbuf.materialClassId,
            impl_->pyr0Buf.slice(), impl_->pyr1Buf.slice(), impl_->pyr2Buf.slice(), impl_->pyr3Buf.slice(),
            impl_->rawResABuf.slice()
        };
        if (auto st = impl_->bind(impl_->kPredictAnalytical, cmd, bufs, &pc, sizeof(pc)); !st.ok()) return st;
        impl_->kPredictAnalytical.dispatchLinear(cmd, groupsFor(totalPixels, kLinearGroupSize));
        ctx.barrierComputeToCompute(cmd);
        return Status::success();
    }

    const float blendAlpha = std::clamp(params.modelBlendAlpha, 0.0f, 1.0f);
    const bool evalA = (blendAlpha < 1.0f) || (params.modelA == params.modelB);
    const bool evalB = (blendAlpha > 0.0f) && (params.modelA != params.modelB);

    if (evalA && evalB) {
        if (auto st = impl_->recordPredictSingleModel(cmd, gbuf, *impl_->model(params.modelA), backend, autoChain,
                                                      params.useEmaWeights, impl_->rawResABuf.slice()); !st.ok()) return st;
        if (auto st = impl_->recordPredictSingleModel(cmd, gbuf, *impl_->model(params.modelB), backend, autoChain,
                                                      params.useEmaWeights, impl_->rawResBBuf.slice()); !st.ok()) return st;
        ctx.barrierComputeToCompute(cmd);

        // Blend Model A & Model B residuals into rawResABuf in-place (reading A & B, writing A safely per-thread)
        const std::array<BufferSlice, 3> bBufs = {
            impl_->rawResABuf.slice(), impl_->rawResBBuf.slice(), impl_->rawResABuf.slice()
        };
        PredictPC bpc{};
        bpc.width = gbuf.width;
        bpc.height = gbuf.height;
        bpc.blendAlpha = blendAlpha;
        if (auto st = impl_->bind(impl_->kBlendResiduals, cmd, bBufs, &bpc, sizeof(bpc)); !st.ok()) return st;
        impl_->kBlendResiduals.dispatchLinear(cmd, groupsFor(totalPixels, kLinearGroupSize));
    } else {
        const uint32_t slot = evalA ? params.modelA : params.modelB;
        if (auto st = impl_->recordPredictSingleModel(cmd, gbuf, *impl_->model(slot), backend, autoChain,
                                                      params.useEmaWeights, impl_->rawResABuf.slice()); !st.ok()) return st;
    }
    ctx.barrierComputeToCompute(cmd);
    return Status::success();
}

Status VkEnhancerSession::recordTemporalStabilizeResiduals(
    VkCommandBuffer cmd,
    const VkGbufferViews& gbuf,
    const TemporalConfig& temporal) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "Session not initialized");
    if (auto st = impl_->validateGbuffer(gbuf); !st.ok()) return st;
    if (!temporal.enabled) {
        // No history is written while the pass is off: drop it, so that re-enabling it does not
        // reproject residuals that are several frames old with a single-frame motion vector.
        impl_->lastUsedTemporal = false;
        impl_->hasHistory = false;
        return Status::success();
    }

    const uint32_t readIdx = impl_->histReadIdx;
    const uint32_t writeIdx = 1u - readIdx;

    const bool useHist = !temporal.resetHistory && impl_->hasHistory &&
                         impl_->lastHistW == gbuf.width && impl_->lastHistH == gbuf.height;

    const std::array<BufferSlice, 11> bufs = {
        impl_->rawResABuf.slice(),
        impl_->histResBuf[readIdx].slice(),
        gbuf.motionVectors,
        gbuf.depth,
        impl_->prevGeomBuf[readIdx].slice(),
        gbuf.normalMetallic,
        impl_->prevGeomBuf[writeIdx].slice(),
        gbuf.materialClassId,
        impl_->prevMatBuf[readIdx].slice(),
        impl_->histResBuf[writeIdx].slice(),
        impl_->prevMatBuf[writeIdx].slice()
    };

    TemporalPC pc{};
    pc.width = gbuf.width;
    pc.height = gbuf.height;
    pc.useHistory = useHist ? 1u : 0u;
    pc.historyAlpha = temporal.historyAlpha;
    pc.depthRejectThreshold = temporal.depthRejectThreshold;
    pc.normalRejectThreshold = temporal.normalRejectThreshold;
    pc.varianceClampGamma = temporal.varianceClampGamma;
    pc.depthToMeters = gbuf.depthToMeters;

    if (auto st = impl_->bind(impl_->kTemporal, cmd, bufs, &pc, sizeof(pc)); !st.ok()) return st;
    impl_->kTemporal.dispatch(cmd, (gbuf.width + 7u) / 8u, (gbuf.height + 7u) / 8u);
    impl_->ctx.barrierComputeToCompute(cmd); // stabilized residuals -> composite

    // The kernel also wrote this frame's geometry into prevGeomBuf/prevMatBuf[writeIdx] (no copies).
    impl_->hasHistory = true;
    impl_->lastHistW = gbuf.width;
    impl_->lastHistH = gbuf.height;

    // Flip ping-pong so histResBuf[histReadIdx] now holds the latest stabilized residuals
    impl_->histReadIdx = writeIdx;
    impl_->lastUsedTemporal = true;
    return Status::success();
}

Status VkEnhancerSession::recordCompositeEnhanced(
    VkCommandBuffer cmd,
    const VkGbufferViews& gbuf,
    BufferSlice outputHDR,
    float structureIntensity,
    float toneIntensity) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "Session not initialized");
    if (auto st = impl_->validateGbuffer(gbuf); !st.ok()) return st;
    const VkDeviceSize pix = static_cast<VkDeviceSize>(gbuf.width) * gbuf.height;
    if (auto st = checkSlice(impl_->ctx, outputHDR, pix * sizeof(Float4), "outputHDR"); !st.ok()) return st;

    const BufferSlice activeRes = impl_->lastUsedTemporal
        ? impl_->histResBuf[impl_->histReadIdx].slice()
        : impl_->rawResABuf.slice();
    const std::array<BufferSlice, 4> bufs = {
        gbuf.baseColorHDR,
        gbuf.albedoRoughness,
        activeRes,
        outputHDR
    };

    const CompositePC pc{gbuf.width, gbuf.height, structureIntensity, toneIntensity};
    if (auto st = impl_->bind(impl_->kComposite, cmd, bufs, &pc, sizeof(pc)); !st.ok()) return st;
    impl_->kComposite.dispatch(cmd, (gbuf.width + 7u) / 8u, (gbuf.height + 7u) / 8u);
    return Status::success();
}

Status VkEnhancerSession::recordEnhance(
    VkCommandBuffer cmd,
    const VkGbufferViews& gbuf,
    BufferSlice outputHDR,
    const EnhanceParams& params,
    const VkEnhanceTimestamps* timestamps) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "Session not initialized");
    // Validate everything first: nothing is recorded when the call is invalid.
    if (auto st = impl_->validateGbuffer(gbuf); !st.ok()) return st;
    const VkDeviceSize pix = static_cast<VkDeviceSize>(gbuf.width) * gbuf.height;
    if (auto st = checkSlice(impl_->ctx, outputHDR, pix * sizeof(Float4), "outputHDR"); !st.ok()) return st;
    // s == tau == 0 is an exact passthrough (cy3dgneComposeEnhancedPixel returns baseColorHDR):
    // the pyramid, prediction and temporal passes are skipped and no model is required.
    const bool passthrough = params.structureIntensity == 0.0f && params.toneIntensity == 0.0f;
    if (!passthrough) {
        if (auto st = impl_->validatePredict(params); !st.ok()) return st;
    }

    auto markTs = [&](uint32_t offset) {
        if (timestamps && timestamps->profiler) {
            timestamps->profiler->writeTimestamp(cmd, timestamps->baseQuery + offset);
        }
    };

    markTs(0u);
    if (passthrough) {
        // Same behaviour as the CPU session: the history is not updated, so it is dropped.
        impl_->hasHistory = false;
        impl_->lastUsedTemporal = false;
        markTs(1u);
        markTs(2u);
        markTs(3u);
        if (auto st = recordCompositeEnhanced(cmd, gbuf, outputHDR, 0.0f, 0.0f); !st.ok()) return st;
        markTs(4u);
        return Status::success();
    }
    if (auto st = recordBuildGbufferPyramid(cmd, gbuf); !st.ok()) return st;
    markTs(1u);
    if (auto st = recordPredictResiduals(cmd, gbuf, params); !st.ok()) return st;
    markTs(2u);
    if (auto st = recordTemporalStabilizeResiduals(cmd, gbuf, params.temporal); !st.ok()) return st;
    markTs(3u);
    if (auto st = recordCompositeEnhanced(cmd, gbuf, outputHDR, params.structureIntensity, params.toneIntensity); !st.ok()) return st;
    markTs(4u);
    return Status::success();
}

Status VkEnhancerSession::recordExtractFeatures(
    VkCommandBuffer cmd,
    const VkGbufferViews& gbuf,
    BufferSlice outFeatures) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "Session not initialized");
    if (auto st = impl_->validateGbuffer(gbuf); !st.ok()) return st;
    const uint64_t totalPixels = static_cast<uint64_t>(gbuf.width) * gbuf.height;
    if (auto st = checkSlice(impl_->ctx, outFeatures, totalPixels * kFeatureDim * sizeof(float), "outFeatures"); !st.ok()) {
        return st;
    }

    const PyramidDims d = pyramidDims(gbuf.width, gbuf.height);
    PredictPC pc{};
    pc.width = gbuf.width; pc.height = gbuf.height;
    pc.w1 = d.w1; pc.h1 = d.h1; pc.w2 = d.w2; pc.h2 = d.h2; pc.w3 = d.w3; pc.h3 = d.h3;
    pc.depthToMeters = gbuf.depthToMeters;

    const std::array<BufferSlice, 10> bufs = {
        gbuf.baseColorHDR, gbuf.albedoRoughness, gbuf.normalMetallic, gbuf.depth, gbuf.materialClassId,
        impl_->pyr0Buf.slice(), impl_->pyr1Buf.slice(), impl_->pyr2Buf.slice(), impl_->pyr3Buf.slice(),
        outFeatures
    };
    if (auto st = impl_->bind(impl_->kExtractFeatures, cmd, bufs, &pc, sizeof(pc)); !st.ok()) return st;
    impl_->kExtractFeatures.dispatchLinear(cmd, groupsFor(totalPixels, kLinearGroupSize));
    impl_->ctx.barrierComputeToCompute(cmd);
    return Status::success();
}

Status VkEnhancerSession::recordComputePseudoTargets(
    VkCommandBuffer cmd,
    const VkGbufferViews& gbuf,
    BufferSlice teacherHDR,
    BufferSlice predRawZ,
    BufferSlice outSignal,
    BufferSlice lossAccumU32Buf,
    const ResidualBounds& bounds,
    const EnhancementLossConfig& lossCfg,
    TrainSignal signal) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "Session not initialized");
    if (auto st = impl_->validateGbuffer(gbuf); !st.ok()) return st;
    if (auto st = validateResidualBounds(bounds); !st.ok()) return st;
    if (auto st = validateEnhancementLossConfig(lossCfg); !st.ok()) return st;
    const cynnl::vk::VkContext& ctx = impl_->ctx;
    const VkDeviceSize pix = static_cast<VkDeviceSize>(gbuf.width) * gbuf.height;
    const VkDeviceSize zBytes = pix * kResidualDim * sizeof(float);
    if (auto st = checkSlice(ctx, teacherHDR, pix * sizeof(Float4), "teacherHDR"); !st.ok()) return st;
    if (auto st = checkSlice(ctx, predRawZ, zBytes, "predRawZ"); !st.ok()) return st;
    if (auto st = checkSlice(ctx, outSignal, zBytes, "outSignal"); !st.ok()) return st;
    if (auto st = checkSlice(ctx, lossAccumU32Buf, sizeof(uint32_t), "lossAccumU32Buf"); !st.ok()) return st;
    if (signal != TrainSignal::L2PseudoTargets && signal != TrainSignal::OutputGradient) {
        return Status::error(StatusCode::InvalidArgument, "recordComputePseudoTargets: invalid TrainSignal");
    }

    // Clear the 4-byte loss accumulator: wait for every earlier access to it (atomics of the previous
    // step, host readback copies) before the fill, then make the fill visible to the kernel.
    ctx.barrierAllComputeTransfer(cmd);
    ctx.table().vkCmdFillBuffer(cmd, lossAccumU32Buf.buffer, lossAccumU32Buf.offset, sizeof(uint32_t), 0u);
    ctx.barrierTransferToCompute(cmd);

    const std::array<BufferSlice, 8> bufs = {
        gbuf.baseColorHDR,
        gbuf.albedoRoughness,
        gbuf.materialClassId,
        impl_->pyr0Buf.slice(),
        teacherHDR,
        predRawZ,
        outSignal,
        lossAccumU32Buf
    };

    PseudoTargetPC pc{};
    pc.width = gbuf.width;
    pc.height = gbuf.height;
    pc.cAoMin = bounds.cAoMin;
    pc.cAoMax = bounds.cAoMax;
    pc.maxStructDelta = bounds.maxStructDelta;
    pc.maxBounceDelta = bounds.maxBounceDelta;
    pc.maxSssDelta = bounds.maxSssDelta;
    pc.gToneMin = bounds.gToneMin;
    pc.gToneMax = bounds.gToneMax;
    pc.relEpsilon = lossCfg.relEpsilon;
    pc.charbEpsilon = lossCfg.charbEpsilon;
    pc.gradWeight = lossCfg.gradWeight;
    pc.gradEpsilon = lossCfg.gradEpsilon;
    pc.sssBoostWeight = lossCfg.sssBoostWeight;
    pc.contactBoostWeight = lossCfg.contactBoostWeight;
    pc.regAo = lossCfg.regAo;
    pc.regStruct = lossCfg.regStruct;
    pc.regBounce = lossCfg.regBounce;
    pc.regSss = lossCfg.regSss;
    pc.regTone = lossCfg.regTone;
    pc.regRawZ = lossCfg.regRawZ;
    pc.gradClip = lossCfg.gradClip;
    pc.outputMode = static_cast<uint32_t>(signal);

    if (auto st = impl_->bind(impl_->kPseudoTargets, cmd, bufs, &pc, sizeof(pc)); !st.ok()) return st;
    impl_->kPseudoTargets.dispatch(cmd, (gbuf.width + 7u) / 8u, (gbuf.height + 7u) / 8u);
    ctx.barrierComputeToCompute(cmd);
    return Status::success();
}

BufferSlice VkEnhancerSession::pyramidLevel0Buffer() const noexcept { return impl_->pyr0Buf.slice(); }
BufferSlice VkEnhancerSession::pyramidLevel1Buffer() const noexcept { return impl_->pyr1Buf.slice(); }
BufferSlice VkEnhancerSession::pyramidLevel2Buffer() const noexcept { return impl_->pyr2Buf.slice(); }
BufferSlice VkEnhancerSession::pyramidLevel3Buffer() const noexcept { return impl_->pyr3Buf.slice(); }
BufferSlice VkEnhancerSession::rawResidualsBuffer() const noexcept { return impl_->rawResABuf.slice(); }
BufferSlice VkEnhancerSession::stabilizedResidualsBuffer() const noexcept {
    return impl_->lastUsedTemporal ? impl_->histResBuf[impl_->histReadIdx].slice()
                                   : impl_->rawResABuf.slice();
}
uint64_t VkEnhancerSession::allocatedDeviceMemoryBytes() const noexcept {
    return impl_ ? impl_->allocatedBytes : 0ull;
}

} // namespace cy3dgne::vk
