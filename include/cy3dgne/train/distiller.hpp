// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cy3dgne/core/loss.hpp"
#include "cy3dgne/core/model.hpp"
#include "cy3dgne/core/scene.hpp"
#include "cy3dgne/core/types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace cy3dgne {

enum class DistillBackend : uint8_t {
    Auto = 0u,
    Gpu  = 1u,
    Cpu  = 2u
};

struct DistillConfig {
    DistillBackend backend = DistillBackend::Auto;
    ModelPreset preset = ModelPreset::Balanced;
    LookStyle lookStyle = LookStyle::PhotorealPT;
    std::string lookNameOverride;

    uint32_t width = 128u;
    uint32_t height = 96u;
    uint32_t teacherSpp = 128u;
    uint32_t viewCount = 3u;     // Multi-view camera angles for generalization
    uint32_t trainSteps = 250u;
    float learningRate = 4e-3f;
    uint64_t seed = 42ull;
    int32_t gpuDeviceIndex = -1; // -1 = auto discrete GPU
    // GPU distillation: folder of Cy3DGNE's SPIR-V (<name>.spv, cy3dgne::vk::SpirvLibrary). Empty =
    // the SPIR-V embedded in cy3dgne_vk (required when it is built with CY3DGNE_EMBED_SPIRV=OFF).
    std::string spirvDirectory;

    ResidualBounds bounds{};
    EnhancementLossConfig loss{};
    bool verbose = false;
};

struct DistillReport {
    Cy3dgneModel model;
    QualityMetrics baselineRaster{};
    QualityMetrics analyticalBaseline{};
    QualityMetrics neuralEnhanced{};
    double initialLoss = 0.0;
    double finalLoss = 0.0;
    double elapsedSec = 0.0;
    std::string activeBackendName;
};

// Pure C++20 CPU distillation (always available, zero Vulkan)
// Argument checks shared by both distillers (called by them before any work):
//   config: valid enums, 1 <= width/height <= 16384, trainSteps >= 1, finite learningRate > 0,
//           validateResidualBounds(bounds), validateEnhancementLossConfig(loss);
//   frames: non-empty, each G-buffer valid and the teacher image of the same size.
[[nodiscard]] Status validateDistillConfig(const DistillConfig& cfg);
[[nodiscard]] Status validateTrainingFrames(const std::vector<SceneFrame>& frames);

[[nodiscard]] Result<DistillReport> distillOnCpu(
    const DistillConfig& cfg,
    const std::vector<SceneFrame>* precomputedFrames = nullptr);

// GPU Vulkan Compute distillation (available when CY3DGNE_HAS_VULKAN == 1)
[[nodiscard]] Result<DistillReport> distillOnGpu(
    const DistillConfig& cfg,
    const std::vector<SceneFrame>* precomputedFrames = nullptr);

// Auto-dispatch (GPU if available & requested, otherwise CPU)
[[nodiscard]] Result<DistillReport> distillModel(
    const DistillConfig& cfg,
    const std::vector<SceneFrame>* precomputedFrames = nullptr);

} // namespace cy3dgne
