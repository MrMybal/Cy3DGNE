// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cy3dgne/core/types.hpp"

#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace cy3dgne {

struct SceneCamera {
    Float3 position{0.0f, 1.35f, 3.15f};
    Float3 target{0.0f, 0.72f, -0.35f};
    Float3 up{0.0f, 1.0f, 0.0f};
    float fovYDeg = 46.0f;
};

struct SceneRenderConfig {
    uint32_t width = 128u;
    uint32_t height = 96u;
    uint32_t teacherSpp = 64u;
    uint32_t maxBounces = 4u;
    LookStyle lookStyle = LookStyle::PhotorealPT;
    uint64_t seed = 1337ull;
    float timeSec = 0.0f;
    float prevTimeSec = 0.0f;
    bool renderTeacher = true;
};

// Paired frame from the autonomous 3D analytical showcase scene:
//   - Tight floor/corner contact boxes (contact shadows / micro-AO)
//   - Translucent Skin/Organic sphere (true Monte Carlo SSS in Teacher)
//   - Foliage sphere (translucent backlit SSS in Teacher)
//   - Colored red/green walls (strong indirect GI color bleeding)
//   - Metallic gold sphere + Fabric velvet block (specular edge & grazing sheen)
//   - High-frequency checkerboard back wall (zero texture blur check)
struct SceneFrame {
    uint32_t width = 0u;
    uint32_t height = 0u;
    GbufferStorage gbuffer;
    std::vector<Float4> teacherHDR;     // Offline Path Tracing + SSS + GI target
    std::vector<uint8_t> contactMask;   // 1 on tight contact shadow floor/corner regions
    std::vector<uint8_t> checkerMask;   // 1 on high-frequency checkerboard wall
    std::vector<uint8_t> sssMask;       // 1 on Skin/Foliage SSS objects
};

// Compute animated orbiting camera at timeSec
[[nodiscard]] SceneCamera makeAnimatedCamera(float timeSec) noexcept;

// Render paired Student (Fast Raster) + Teacher (Offline PT + SSS + GI) frame on CPU (multi-threaded, deterministic)
SceneFrame renderShowcaseScene(const SceneRenderConfig& cfg);

// Apply stylized look grading to a physical PT+SSS teacher image (deterministic)
void applyLookStyleToTeacher(
    std::span<Float4> teacherHDR,
    const GbufferView& gbuf,
    LookStyle style) noexcept;

// ---------------------------------------------------------------------------
// Image Quality & Diagnostics Metrics + PPM Export (zero external deps)
// ---------------------------------------------------------------------------
struct QualityMetrics {
    double mseGlobal = 0.0;
    double relMseGlobal = 0.0;
    double psnrGlobalDb = 0.0;
    double ssimGlobal = 0.0;
    double psnrSssDb = 0.0;
    double psnrContactDb = 0.0;
    double checkerSharpnessPred = 0.0;
    double checkerSharpnessTeacher = 0.0;
    double checkerSharpnessRatio = 1.0; // Pred / Teacher high-freq gradient energy ratio
};

[[nodiscard]] QualityMetrics evaluateQualityMetrics(
    std::span<const Float4> predHDR,
    std::span<const Float4> teacherHDR,
    uint32_t width,
    uint32_t height,
    std::span<const uint8_t> sssMask = {},
    std::span<const uint8_t> contactMask = {},
    std::span<const uint8_t> checkerMask = {});

// ACES filmic tone-map + sRGB gamma and write binary PPM (P6)
[[nodiscard]] Status writeHdrPpm(
    const std::filesystem::path& path,
    std::span<const Float4> hdrImage,
    uint32_t width,
    uint32_t height,
    float exposure = 1.0f);

// Visualize bounded residuals (R = contact AO darkening, G = bounce+SSS energy, B = structure/sheen)
[[nodiscard]] Status writeResidualVizPpm(
    const std::filesystem::path& path,
    std::span<const ResidualPacket> residuals,
    uint32_t width,
    uint32_t height);

} // namespace cy3dgne
