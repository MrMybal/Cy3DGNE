// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cy3dgne/core/pyramid.hpp"
#include "cy3dgne/core/types.hpp"

#include <span>

namespace cy3dgne {

// Perceptual HDR + Spatial Gradient + SSS/Contact Weighting + Residual Regularization Loss
struct EnhancementLossConfig {
    float relEpsilon     = 0.05f;   // Denominator floor in HDR relative Charbonnier
    float charbEpsilon   = 1e-3f;   // Charbonnier smoothness epsilon
    float gradWeight     = 0.25f;   // Coupled spatial finite-difference gradient loss weight
    float gradEpsilon    = 1e-3f;   // Spatial gradient Charbonnier epsilon
    float sssBoostWeight = 1.50f;   // Extra color weight on Skin / Foliage SSS pixels
    float contactBoostWeight = 1.25f; // Extra color weight on concave contact-shadow pixels
    float regAo          = 2e-3f;   // Soft regularization on (c_ao - 1)^2
    float regStruct      = 8e-3f;   // Soft regularization on ||dS_struct||^2 (favors albedo-demod bounce for smooth light)
    float regBounce      = 1e-3f;   // Soft regularization on ||dL_bounce||^2
    float regSss         = 1e-3f;   // Soft regularization on ||dL_sss||^2
    float regTone        = 3e-3f;   // Soft regularization on ||g_tone - 1||^2
    float regRawZ        = 1e-4f;   // Gentle pre-activation regularization to prevent tanh/sigmoid saturation
    float gradClip       = 0.0f;    // Optional per-component gradient clip (0 = disabled, exact unclipped gradient)
};

// Checks a loss configuration before training: every field finite, relEpsilon / charbEpsilon /
// gradEpsilon > 0 (they are denominators: 0 gives 0/0 on exact predictions), weights and
// regularisers >= 0, gradClip >= 0.
[[nodiscard]] Status validateEnhancementLossConfig(const EnhancementLossConfig& cfg) noexcept;

struct PseudoTargetResult {
    double totalLoss = 0.0;
    double colorLoss = 0.0;
    double gradLoss  = 0.0;
    double regLoss   = 0.0;
};

// Evaluate scalar total enhancement loss (used by finite-difference gradient checker)
[[nodiscard]] PseudoTargetResult evaluateEnhancementLossCpu(
    const GbufferView& gbuf,
    const PyramidCpu& pyr,
    std::span<const Float4> teacherHDR,
    std::span<const float> predRawZ,
    const ResidualBounds& bounds,
    const EnhancementLossConfig& lossCfg);

// Compute exact analytic gradient dL/dz and inject CyNNL L2 pseudo-targets:
//   t_{i,k} = z_{i,k} - (kResidualDim / 2) * d(N * L) / dz_{i,k}
// So CyNNL's LossType::L2 backward pass computes the EXACT gradient dL/dz without modifying CyNNL!
PseudoTargetResult computeEnhancementPseudoTargetsCpu(
    const GbufferView& gbuf,
    const PyramidCpu& pyr,
    std::span<const Float4> teacherHDR,
    std::span<const float> predRawZ,
    std::span<float> outPseudoTargets,
    std::span<float> outAnalyticGrad, // Optional: writes exact dL/dz (divided by N) if non-empty
    const ResidualBounds& bounds,
    const EnhancementLossConfig& lossCfg);

// Finite-difference gradient verification report
struct GradCheckReport {
    double maxAbsError = 0.0;
    double maxRelError = 0.0;
    double meanRelError = 0.0;
    uint32_t checkedComponents = 0u;
    bool passed = false;
};

// Central finite-difference check on computeEnhancementPseudoTargetsCpu
[[nodiscard]] GradCheckReport runEnhancementGradCheck(
    const GbufferView& gbuf,
    const PyramidCpu& pyr,
    std::span<const Float4> teacherHDR,
    std::span<const float> predRawZ,
    const ResidualBounds& bounds,
    const EnhancementLossConfig& lossCfg,
    double eps = 1e-4,
    double relTolerance = 5e-3);

} // namespace cy3dgne
