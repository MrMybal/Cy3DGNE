// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/core/config.hpp"
#include "cynnl/core/types.hpp"
#include "cynnl/version.hpp"

#include <array>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <vector>

static_assert(CYNNL_VERSION >= 400,
              "Cy3DGNE requires CyNNL 0.4.0 or newer (record* transfers, StagingRange, IShaderBinarySource)");

namespace cy3dgne {

using Status = cynnl::Status;
using StatusCode = cynnl::StatusCode;
template <typename T>
using Result = cynnl::Result<T>;

// ---------------------------------------------------------------------------
// Core dimensions (16-aligned feature dim for CyNNL CoopVec/CoopMat)
// ---------------------------------------------------------------------------
inline constexpr uint32_t kFeatureDim = 48u;
inline constexpr uint32_t kResidualDim = 13u;
inline constexpr uint32_t kMaterialClassCount = 5u;
inline constexpr uint32_t kPyramidLevels = 4u; // 1x, 2x, 4x, 8x
inline constexpr uint32_t kMaxModelSlots = 8u;

// ---------------------------------------------------------------------------
// Compact vector math structs (exact layout parity with Slang float2/float4)
// ---------------------------------------------------------------------------
struct alignas(8) Float2 {
    float x = 0.0f;
    float y = 0.0f;
};
static_assert(sizeof(Float2) == 8);

struct Float3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};
static_assert(sizeof(Float3) == 12);

struct alignas(16) Float4 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 0.0f;
};
static_assert(sizeof(Float4) == 16);

// ---------------------------------------------------------------------------
// Material semantics (compact integer ID encoded as 5-class one-hot)
// ---------------------------------------------------------------------------
enum class MaterialClass : uint32_t {
    Dielectric = 0u, // Default dielectric / matte / wall / floor
    Metal      = 1u, // Conductors / specular highlights / micro-edge contrast
    Skin       = 2u, // Organic Subsurface Scattering (SSS)
    Foliage    = 3u, // Thin translucent foliage SSS
    Fabric     = 4u  // Velvet / cloth grazing sheen
};

[[nodiscard]] constexpr bool isSssMaterial(uint32_t matId) noexcept {
    return matId == static_cast<uint32_t>(MaterialClass::Skin) ||
           matId == static_cast<uint32_t>(MaterialClass::Foliage);
}

// ---------------------------------------------------------------------------
// Tiny MLP Presets (CyNNL 0.3 valid widths: multiples of 16 in [16, 128])
// Note: the presets keep widths in {16, 32, 64, 128} so every CyNNL inference backend applies (16x16x16
// CoopMat/CoopVec alignment); Ultra uses 3x64 (CoopVec has no 48-wide path).
// ---------------------------------------------------------------------------
enum class ModelPreset : uint8_t {
    Tiny     = 0u, // 2 x 16
    Balanced = 1u, // 2 x 32
    Ultra    = 2u  // 3 x 64
};

enum class LookStyle : uint8_t {
    PhotorealPT   = 0u, // Pure physical Offline PT + SSS + GI
    CinematicWarm = 1u, // Warm golden cinematic harmony & richer contrast
    MoodyNoir     = 2u  // Cool shadow depth & crisp specular rim contrast
};

enum class EnhancerBackend : uint8_t {
    Auto       = 0u, // Best available neural backend on GPU (CoopVec > CoopMat > Dp4a > Fp16), CpuRef on CPU
    GpuCoopVec = 1u, // Inline zero-copy VK_NV_cooperative_vector
    GpuCoopMat = 2u, // Inline VK_KHR_cooperative_matrix (16x16x16)
    GpuDp4a    = 3u, // Inline zero-copy INT8 DP4a
    GpuFp16    = 4u, // Inline zero-copy FP16 universal
    CpuRef     = 5u, // CPU FP32 reference neural evaluation
    Analytical = 6u  // Zero-MLP analytical Contact AO + SSS + tonal polish (ARM64 Low / baseline)
};

[[nodiscard]] inline const char* presetName(ModelPreset p) noexcept {
    switch (p) {
    case ModelPreset::Tiny:     return "tiny";
    case ModelPreset::Balanced: return "balanced";
    case ModelPreset::Ultra:    return "ultra";
    }
    return "unknown";
}

[[nodiscard]] inline const char* lookName(LookStyle l) noexcept {
    switch (l) {
    case LookStyle::PhotorealPT:   return "photoreal";
    case LookStyle::CinematicWarm: return "cinematic";
    case LookStyle::MoodyNoir:     return "noir";
    }
    return "unknown";
}

[[nodiscard]] inline const char* backendName(EnhancerBackend b) noexcept {
    switch (b) {
    case EnhancerBackend::Auto:       return "Auto";
    case EnhancerBackend::GpuCoopVec: return "GpuCoopVec";
    case EnhancerBackend::GpuCoopMat: return "GpuCoopMat";
    case EnhancerBackend::GpuDp4a:    return "GpuDp4a";
    case EnhancerBackend::GpuFp16:    return "GpuFp16";
    case EnhancerBackend::CpuRef:     return "CpuRef";
    case EnhancerBackend::Analytical: return "Analytical";
    }
    return "Unknown";
}

// Build canonical CyNNL 0.3 NetworkConfig for a Cy3DGNE preset
[[nodiscard]] cynnl::NetworkConfig makeEnhancerNetworkConfig(
    ModelPreset preset,
    float learningRate = 3e-3f,
    uint64_t seed = 42ull) noexcept;

// ---------------------------------------------------------------------------
// Bounded residual configuration (strict physical bounds; zero HDR blow-up)
// ---------------------------------------------------------------------------
struct ResidualBounds {
    float cAoMin         = 0.25f;
    float cAoMax         = 1.25f;
    float maxStructDelta = 0.50f;
    float maxBounceDelta = 1.50f;
    float maxSssDelta    = 1.50f;
    float gToneMin       = 0.80f;
    float gToneMax       = 1.20f;
    float pad0           = 0.0f;
};
static_assert(sizeof(ResidualBounds) == 32);

// ---------------------------------------------------------------------------
// Packed 13-channel bounded residuals (4 x Float4 = 64 bytes, exact CPU/GPU layout)
//   r0 = (cAo, dStruct.r, dStruct.g, dStruct.b)
//   r1 = (dBounce.r, dBounce.g, dBounce.b, gTone.r)
//   r2 = (dSss.r, dSss.g, dSss.b, gTone.g)
//   r3 = (gTone.b, validMask, 0, 0)
// ---------------------------------------------------------------------------
struct alignas(16) ResidualPacket {
    Float4 r0{1.0f, 0.0f, 0.0f, 0.0f};
    Float4 r1{0.0f, 0.0f, 0.0f, 1.0f};
    Float4 r2{0.0f, 0.0f, 0.0f, 1.0f};
    Float4 r3{1.0f, 1.0f, 0.0f, 0.0f};

    [[nodiscard]] static ResidualPacket identity(float validMask = 1.0f) noexcept {
        ResidualPacket p;
        p.r0 = {1.0f, 0.0f, 0.0f, 0.0f};
        p.r1 = {0.0f, 0.0f, 0.0f, 1.0f};
        p.r2 = {0.0f, 0.0f, 0.0f, 1.0f};
        p.r3 = {1.0f, validMask, 0.0f, 0.0f};
        return p;
    }
};
static_assert(sizeof(ResidualPacket) == 64);

// ---------------------------------------------------------------------------
// Temporal stabilization parameters (residuals only, zero blur on baseColorHDR)
// ---------------------------------------------------------------------------
struct TemporalConfig {
    bool enabled = true;
    float historyAlpha = 0.85f;          // Max blend weight for valid reprojected history
    float depthRejectThreshold = 0.10f;  // Relative depth disocclusion threshold
    float normalRejectThreshold = 0.85f; // Dot-product normal disocclusion threshold
    float varianceClampGamma = 1.50f;    // Soft 3x3 mean +/- gamma*sigma neighborhood clamp
    bool resetHistory = false;
};

// ---------------------------------------------------------------------------
// Artist & runtime enhancement controls
// ---------------------------------------------------------------------------
struct EnhanceParams {
    EnhancerBackend backend = EnhancerBackend::Auto;
    float structureIntensity = 1.0f; // s in [0, 1]
    float toneIntensity = 1.0f;      // tau in [0, 1]
    uint32_t modelA = 0u;            // Primary model slot
    uint32_t modelB = 0u;            // Secondary model slot (for live blend)
    float modelBlendAlpha = 0.0f;    // [0, 1]: 0 => pure Model A, 1 => pure Model B
    bool useEmaWeights = true;
    TemporalConfig temporal{};
};

// ---------------------------------------------------------------------------
// Distillation quality metrics stored inside .cy3dgne
// ---------------------------------------------------------------------------
struct DistillationMetrics {
    uint32_t trainSteps = 0u;
    float finalLoss = 0.0f;
    float psnrGlobalDb = 0.0f;
    float ssimGlobal = 0.0f;
    float psnrSssDb = 0.0f;
    float psnrContactDb = 0.0f;
    float checkerSharpnessRatio = 1.0f;
    float reserved = 0.0f;
};
static_assert(sizeof(DistillationMetrics) == 32);

// ---------------------------------------------------------------------------
// Non-owning CPU G-Buffer frame view (width * height row-major pixels)
// ---------------------------------------------------------------------------
struct GbufferView {
    uint32_t width = 0u;
    uint32_t height = 0u;
    std::span<const Float4> baseColorHDR;    // .rgb = linear HDR fast raster, .w = validMask (1=geo, 0=sky)
    std::span<const Float4> albedoRoughness; // .rgb = linear albedo [0,1], .w = roughness [0,1]
    std::span<const Float4> normalMetallic;  // .xyz = unit normal, .w = metallic [0,1]
    std::span<const float>  depth;           // linear view-space depth in host units (see depthToMeters)
    std::span<const Float2> motionVectors;   // prevUV - currUV in normalized [0,1] UV space
    std::span<const uint32_t> materialClassId; // MaterialClass in [0..4]
    // Meters per depth unit: the models are trained on depth in meters. 1 for meters, 0.01 for
    // centimetres (Cyngine). Must be finite and > 0.
    float depthToMeters = 1.0f;

    [[nodiscard]] size_t pixelCount() const noexcept {
        return static_cast<size_t>(width) * static_cast<size_t>(height);
    }

    [[nodiscard]] bool valid() const noexcept {
        const size_t n = pixelCount();
        return width > 0u && height > 0u &&
               baseColorHDR.size() == n &&
               albedoRoughness.size() == n &&
               normalMetallic.size() == n &&
               depth.size() == n &&
               motionVectors.size() == n &&
               materialClassId.size() == n &&
               depthToMeters > 0.0f && depthToMeters < std::numeric_limits<float>::infinity();
    }
};

// Owning CPU G-Buffer container (convenience for scenes, training, and tests)
struct GbufferStorage {
    uint32_t width = 0u;
    uint32_t height = 0u;
    std::vector<Float4> baseColorHDR;
    std::vector<Float4> albedoRoughness;
    std::vector<Float4> normalMetallic;
    std::vector<float>  depth;
    std::vector<Float2> motionVectors;
    std::vector<uint32_t> materialClassId;

    void resize(uint32_t w, uint32_t h) {
        width = w;
        height = h;
        const size_t n = static_cast<size_t>(w) * h;
        baseColorHDR.assign(n, Float4{0.0f, 0.0f, 0.0f, 1.0f});
        albedoRoughness.assign(n, Float4{0.5f, 0.5f, 0.5f, 0.5f});
        normalMetallic.assign(n, Float4{0.0f, 1.0f, 0.0f, 0.0f});
        depth.assign(n, 10.0f);
        motionVectors.assign(n, Float2{0.0f, 0.0f});
        materialClassId.assign(n, 0u);
    }

    [[nodiscard]] GbufferView view() const noexcept {
        return GbufferView{
            width, height,
            baseColorHDR, albedoRoughness, normalMetallic,
            depth, motionVectors, materialClassId
        };
    }
};

} // namespace cy3dgne
