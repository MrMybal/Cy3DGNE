// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cy3dgne/core/loss.hpp"
#include "cy3dgne/core/model.hpp"
#include "cy3dgne/core/types.hpp"
#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/context.hpp"
#include "cynnl/vk/network.hpp"
#include "cynnl/vk/profiler.hpp"

#include <cstdint>
#include <memory>

namespace cy3dgne::vk {

using BufferSlice = cynnl::vk::BufferSlice;

// Non-owning Vulkan G-Buffer buffer views supplied by host application/engine
struct VkGbufferViews {
    uint32_t width = 0u;
    uint32_t height = 0u;
    BufferSlice baseColorHDR;    // Float4[W*H]
    BufferSlice albedoRoughness; // Float4[W*H]
    BufferSlice normalMetallic;  // Float4[W*H]
    BufferSlice depth;           // float[W*H]
    BufferSlice motionVectors;   // Float2[W*H]
    BufferSlice materialClassId; // uint32_t[W*H]

    [[nodiscard]] bool valid() const noexcept {
        return width > 0u && height > 0u &&
               baseColorHDR.valid() && albedoRoughness.valid() &&
               normalMetallic.valid() && depth.valid() &&
               motionVectors.valid() && materialClassId.valid();
    }
};

struct VkEnhancerCreateInfo {
    uint32_t maxWidth = 1920u;
    uint32_t maxHeight = 1080u;
    EnhancerBackend defaultBackend = EnhancerBackend::Auto;
    // Frames the host keeps in flight (CyNNL 0.3 frame contract). With N > 0 the host calls
    // beginFrame(frameIndex) once per frame; descriptor sets (when VK_KHR_push_descriptor is not
    // enabled) and models replaced by loadModel() are then recycled N frames later.
    // 0 = no frame tracking: descriptor sets rotate implicitly (CyNNL DescriptorArena) and loadModel()
    // waits for its queue to be idle before releasing a replaced model.
    uint32_t maxFramesInFlight = 0u;
};

// How recordComputePseudoTargets() writes its per-pixel training signal.
enum class TrainSignal : uint32_t {
    // CyNNL LossType::L2 pseudo-targets t = z - (D/2) * d(N*L)/dz, for VkNetwork::recordTrainStep.
    L2PseudoTargets = 0u,
    // Output gradient g = d(N*L)/dz (unnormalised), for CyNNL 0.3 split training:
    // VkNetwork::recordTrainBackward(cmd, in, g, N, networkId, 1.0f / N).
    OutputGradient = 1u
};

// Optional timestamp query slots written inside recordEnhance():
//   [base+0] Start
//   [base+1] After BuildGbufferPyramid
//   [base+2] After PredictResiduals (and optional Multi-Model Blend)
//   [base+3] After TemporalStabilizeResiduals
//   [base+4] After CompositeEnhanced
struct VkEnhanceTimestamps {
    const cynnl::vk::VkTimestampProfiler* profiler = nullptr;
    uint32_t baseQuery = 0u;
};

// Engine-agnostic Vulkan 1.3 + Slang real-time 3D-Guided Neural Enhancer.
// NEVER owns VkInstance, VkDevice, or VkQueue: records all passes into the caller's VkCommandBuffer.
// The networks are evaluated inside Cy3DGNE's own kernels with the CyNNL 0.3 inline contract.
//
// Recording contract (mirrors CyNNL 0.3): every record* call validates its arguments and returns a
// Status; when it fails NOTHING is recorded. The G-buffer and output slices must be large enough
// for width * height pixels and their offsets aligned to minStorageBufferOffsetAlignment. The host
// makes its own writes to the G-buffer visible to compute shaders before recordEnhance(), and
// records a barrier from COMPUTE_SHADER / SHADER_WRITE before reading outputHDR.
class VkEnhancerSession {
public:
    VkEnhancerSession();
    ~VkEnhancerSession();

    VkEnhancerSession(const VkEnhancerSession&) = delete;
    VkEnhancerSession& operator=(const VkEnhancerSession&) = delete;
    VkEnhancerSession(VkEnhancerSession&&) noexcept;
    VkEnhancerSession& operator=(VkEnhancerSession&&) noexcept;

    // Optional kernels (DP4a, CoopMat, CoopVec) are only created when the device features are
    // enabled (ExternalVkContext::enabledFeatureChain); a failure disables that backend instead of
    // failing the session.
    [[nodiscard]] static Result<VkEnhancerSession> create(
        const cynnl::vk::VkContext& ctx,
        const VkEnhancerCreateInfo& info);

    // Upload a .cy3dgne model into slot [0..kMaxModelSlots-1] (inference-only VkNetwork read inline).
    // Fails when the network cannot run the inline FP16 path (cynnl::vk::queryInlineCompatibility).
    // Replacing a loaded slot is safe while earlier frames are in flight: the old network is retired
    // with the current frame index (see beginFrame), or, without frame tracking, released after
    // vkQueueWaitIdle(queue).
    [[nodiscard]] Status loadModel(
        uint32_t slot,
        VkQueue queue,
        VkCommandPool cmdPool,
        const Cy3dgneModel& model);

    [[nodiscard]] bool hasModel(uint32_t slot) const noexcept;
    // Backend used for `requested` with the loaded kernels (per-model limits may lower it further).
    [[nodiscard]] EnhancerBackend resolveBackend(EnhancerBackend requested) const noexcept;
    // Backend actually used for `requested` with the model in `slot`.
    [[nodiscard]] EnhancerBackend resolveBackend(EnhancerBackend requested, uint32_t slot) const noexcept;

    // Frame contract (only with maxFramesInFlight > 0): call once per frame before recording, after
    // the host waited for the command buffers of frame (frameIndex - maxFramesInFlight).
    // frameIndex must increase monotonically.
    void beginFrame(uint64_t frameIndex) noexcept;

    void resetHistory() noexcept;

    // -----------------------------------------------------------------------
    // Command-buffer recording API (zero VkDevice ownership, vkCmdPipelineBarrier2)
    // -----------------------------------------------------------------------
    [[nodiscard]] Status recordBuildGbufferPyramid(VkCommandBuffer cmd, const VkGbufferViews& gbuf);

    [[nodiscard]] Status recordPredictResiduals(
        VkCommandBuffer cmd,
        const VkGbufferViews& gbuf,
        const EnhanceParams& params);

    [[nodiscard]] Status recordTemporalStabilizeResiduals(
        VkCommandBuffer cmd,
        const VkGbufferViews& gbuf,
        const TemporalConfig& temporal);

    [[nodiscard]] Status recordCompositeEnhanced(
        VkCommandBuffer cmd,
        const VkGbufferViews& gbuf,
        BufferSlice outputHDR,
        float structureIntensity,
        float toneIntensity);

    // Full 4-pass pipeline with optional per-pass GPU timestamp profiling
    [[nodiscard]] Status recordEnhance(
        VkCommandBuffer cmd,
        const VkGbufferViews& gbuf,
        BufferSlice outputHDR,
        const EnhanceParams& params,
        const VkEnhanceTimestamps* timestamps = nullptr);

    // -----------------------------------------------------------------------
    // GPU Distillation helpers (used by cy3dgne::train GPU distiller & parity tests)
    // -----------------------------------------------------------------------
    // Requires recordBuildGbufferPyramid() for the same G-buffer earlier in the command buffer.
    [[nodiscard]] Status recordExtractFeatures(
        VkCommandBuffer cmd,
        const VkGbufferViews& gbuf,
        BufferSlice outFeatures);

    // Requires the level-0 pyramid of `gbuf` (recordBuildGbufferPyramid). predRawZ holds the raw
    // network outputs [W*H][13]; outSignal receives [W*H][13] floats (see TrainSignal) and
    // lossAccumU32Buf (4 bytes) the mean loss of the frame (cleared by this call).
    [[nodiscard]] Status recordComputePseudoTargets(
        VkCommandBuffer cmd,
        const VkGbufferViews& gbuf,
        BufferSlice teacherHDR,
        BufferSlice predRawZ,
        BufferSlice outSignal,
        BufferSlice lossAccumU32Buf,
        const ResidualBounds& bounds,
        const EnhancementLossConfig& lossCfg,
        TrainSignal signal = TrainSignal::L2PseudoTargets);

    // Read-only accessors for parity tests & visualization
    [[nodiscard]] BufferSlice pyramidLevel0Buffer() const noexcept;
    [[nodiscard]] BufferSlice pyramidLevel1Buffer() const noexcept;
    [[nodiscard]] BufferSlice pyramidLevel2Buffer() const noexcept;
    [[nodiscard]] BufferSlice pyramidLevel3Buffer() const noexcept;
    [[nodiscard]] BufferSlice rawResidualsBuffer() const noexcept;
    [[nodiscard]] BufferSlice stabilizedResidualsBuffer() const noexcept;
    [[nodiscard]] uint64_t allocatedDeviceMemoryBytes() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cy3dgne::vk
