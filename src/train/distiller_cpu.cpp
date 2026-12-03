// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT

#include "cy3dgne/train/distiller.hpp"
#include "cy3dgne/core/pyramid.hpp"
#include "cy3dgne/core/residual.hpp"
#include "cy3dgne/core/session_cpu.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>

namespace cy3dgne {

namespace {

std::vector<SceneFrame> generateTrainingFrames(const DistillConfig& cfg) {
    const uint32_t views = std::max(cfg.viewCount, 1u);
    std::vector<SceneFrame> frames;
    frames.reserve(views);
    for (uint32_t v = 0u; v < views; ++v) {
        SceneRenderConfig sc{};
        sc.width = cfg.width;
        sc.height = cfg.height;
        sc.teacherSpp = cfg.teacherSpp;
        sc.maxBounces = 4u;
        sc.lookStyle = cfg.lookStyle;
        sc.seed = cfg.seed + static_cast<uint64_t>(v) * 10007ull;
        sc.timeSec = (views == 1u) ? 0.0f : (static_cast<float>(v) * 0.85f);
        sc.prevTimeSec = std::max(0.0f, sc.timeSec - 0.05f);
        sc.renderTeacher = true;
        frames.push_back(renderShowcaseScene(sc));
    }
    return frames;
}

} // namespace

Status validateDistillConfig(const DistillConfig& cfg) {
    if (static_cast<uint32_t>(cfg.preset) > static_cast<uint32_t>(ModelPreset::Ultra)) {
        return Status::error(StatusCode::InvalidArgument, "DistillConfig: invalid preset");
    }
    if (static_cast<uint32_t>(cfg.lookStyle) > static_cast<uint32_t>(LookStyle::MoodyNoir)) {
        return Status::error(StatusCode::InvalidArgument, "DistillConfig: invalid lookStyle");
    }
    constexpr uint32_t kMaxDim = 16384u;
    if (cfg.width == 0u || cfg.height == 0u || cfg.width > kMaxDim || cfg.height > kMaxDim) {
        return Status::error(StatusCode::InvalidArgument, "DistillConfig: width/height must be in [1, 16384]");
    }
    if (cfg.trainSteps == 0u) {
        return Status::error(StatusCode::InvalidArgument, "DistillConfig: trainSteps must be >= 1");
    }
    if (!std::isfinite(cfg.learningRate) || !(cfg.learningRate > 0.0f)) {
        return Status::error(StatusCode::InvalidArgument, "DistillConfig: learningRate must be finite and > 0");
    }
    if (auto st = validateResidualBounds(cfg.bounds); !st.ok()) return st;
    return validateEnhancementLossConfig(cfg.loss);
}

Status validateTrainingFrames(const std::vector<SceneFrame>& frames) {
    if (frames.empty()) {
        return Status::error(StatusCode::InvalidArgument, "No training frames available");
    }
    for (const SceneFrame& f : frames) {
        const auto v = f.gbuffer.view();
        if (!v.valid() || v.width != f.width || v.height != f.height ||
            f.teacherHDR.size() != v.pixelCount()) {
            return Status::error(StatusCode::InvalidArgument,
                                 "Training frame: G-buffer / teacher sizes do not match width x height");
        }
    }
    return Status::success();
}

Result<DistillReport> distillOnCpu(
    const DistillConfig& cfg,
    const std::vector<SceneFrame>* precomputedFrames) {
    const auto tStart = std::chrono::steady_clock::now();
    if (auto st = validateDistillConfig(cfg); !st.ok()) return st;

    std::vector<SceneFrame> ownedFrames;
    const std::vector<SceneFrame>& frames = precomputedFrames
        ? *precomputedFrames
        : (ownedFrames = generateTrainingFrames(cfg));
    if (auto st = validateTrainingFrames(frames); !st.ok()) return st;

    const std::string resolvedLook = cfg.lookNameOverride.empty()
        ? std::string(lookName(cfg.lookStyle))
        : cfg.lookNameOverride;

    auto modelRes = Cy3dgneModel::createEmpty(
        cfg.preset, cfg.lookStyle, resolvedLook, cfg.learningRate, cfg.seed);
    if (!modelRes.ok()) {
        return modelRes.status();
    }
    Cy3dgneModel model = std::move(modelRes.value());
    model.bounds = cfg.bounds;

    // Precompute 4-level 3D-aware pyramids and 48-D feature buffers for all training views
    const size_t numViews = frames.size();
    std::vector<PyramidCpu> pyramids(numViews);
    std::vector<std::vector<float>> viewFeatures(numViews);
    for (size_t v = 0; v < numViews; ++v) {
        const auto gview = frames[v].gbuffer.view();
        buildGbufferPyramidCpu(gview, pyramids[v]);
        viewFeatures[v].resize(gview.pixelCount() * kFeatureDim);
        extractImageFeaturesCpu(gview, pyramids[v], viewFeatures[v]);
    }

    const size_t maxPixels = frames[0].gbuffer.view().pixelCount();
    std::vector<float> predRawZ(maxPixels * kResidualDim, 0.0f);
    std::vector<float> pseudoTargets(maxPixels * kResidualDim, 0.0f); // scratch (L2 view, unused)
    std::vector<float> outputGrad(maxPixels * kResidualDim, 0.0f);    // exact dL/dz, already / N
    uint32_t appliedSteps = 0u;
    uint32_t skippedSteps = 0u;

    double initialLoss = 0.0;
    double finalLoss = 0.0;

    for (uint32_t step = 0u; step < cfg.trainSteps; ++step) {
        const size_t vIdx = step % numViews;
        const auto gview = frames[vIdx].gbuffer.view();
        const uint32_t nPixels = static_cast<uint32_t>(gview.pixelCount());

        predRawZ.resize(static_cast<size_t>(nPixels) * kResidualDim);
        pseudoTargets.resize(static_cast<size_t>(nPixels) * kResidualDim);
        outputGrad.resize(static_cast<size_t>(nPixels) * kResidualDim);

        // 1. Forward pass with master weights (no EMA) to get current raw z
        model.network.infer(viewFeatures[vIdx], predRawZ, nPixels, false, cynnl::CpuPrecisionMode::Fp32, 0u);

        // 2. Exact analytic gradient dL/dz (divided by N)
        const PseudoTargetResult pt = computeEnhancementPseudoTargetsCpu(
            gview,
            pyramids[vIdx],
            frames[vIdx].teacherHDR,
            predRawZ,
            pseudoTargets,
            outputGrad,
            model.bounds,
            cfg.loss);

        if (step == 0u) {
            initialLoss = pt.totalLoss;
        }
        finalLoss = pt.totalLoss;

        // 3. CyNNL 0.3 output-gradient step (Adam + EMA): the gradient is applied as-is (gradScale 1,
        //    the 1/N is already in outputGrad). Non-finite gradients skip the step (OutOfRange).
        auto stepRes = model.network.trainStepFromOutputGrad(
            viewFeatures[vIdx], outputGrad, nPixels, 0u, 1.0f, static_cast<float>(pt.totalLoss));
        if (stepRes.ok()) {
            ++appliedSteps;
        } else if (stepRes.status().code == cynnl::StatusCode::OutOfRange) {
            ++skippedSteps;
        } else {
            return stepRes.status();
        }

        if (cfg.verbose && (step == 0u || (step + 1u) % 50u == 0u || step + 1u == cfg.trainSteps)) {
            std::printf("[cy3dgne-train CPU] step %4u/%u | loss=%.5f (color=%.5f grad=%.5f reg=%.5f)\n",
                        step + 1u, cfg.trainSteps, pt.totalLoss, pt.colorLoss, pt.gradLoss, pt.regLoss);
        }
    }

    if (cfg.verbose && skippedSteps > 0u) {
        std::printf("[cy3dgne-train CPU] %u step(s) skipped (non-finite gradients)\n", skippedSteps);
    }
    model.network.syncDerivedWeights();

    // Evaluate baseline Fast Raster, Analytical Fallback, and Neural Enhanced on primary frame[0]
    const SceneFrame& evalFrame = frames[0];
    const auto evalView = evalFrame.gbuffer.view();
    const size_t evalN = evalView.pixelCount();

    DistillReport report{};
    report.baselineRaster = evaluateQualityMetrics(
        evalView.baseColorHDR, evalFrame.teacherHDR, evalFrame.width, evalFrame.height,
        evalFrame.sssMask, evalFrame.contactMask, evalFrame.checkerMask);

    CpuEnhancerSession evalSess;
    if (auto st = evalSess.setModel(0u, std::move(model)); !st.ok()) {
        return st;
    }

    std::vector<Float4> analyticalOut(evalN);
    EnhanceParams epAnalytic{};
    epAnalytic.backend = EnhancerBackend::Analytical;
    epAnalytic.temporal.enabled = false;
    if (auto st = evalSess.enhance(evalView, analyticalOut, epAnalytic); !st.ok()) {
        return st;
    }
    report.analyticalBaseline = evaluateQualityMetrics(
        analyticalOut, evalFrame.teacherHDR, evalFrame.width, evalFrame.height,
        evalFrame.sssMask, evalFrame.contactMask, evalFrame.checkerMask);

    std::vector<Float4> neuralOut(evalN);
    EnhanceParams epNeural{};
    epNeural.backend = EnhancerBackend::CpuRef;
    epNeural.modelA = 0u;
    epNeural.useEmaWeights = true;
    epNeural.temporal.enabled = false;
    if (auto st = evalSess.enhance(evalView, neuralOut, epNeural); !st.ok()) {
        return st;
    }
    report.neuralEnhanced = evaluateQualityMetrics(
        neuralOut, evalFrame.teacherHDR, evalFrame.width, evalFrame.height,
        evalFrame.sssMask, evalFrame.contactMask, evalFrame.checkerMask);

    model = std::move(*evalSess.takeModel(0u));

    model.metrics.trainSteps = appliedSteps;
    model.metrics.finalLoss = static_cast<float>(finalLoss);
    model.metrics.psnrGlobalDb = static_cast<float>(report.neuralEnhanced.psnrGlobalDb);
    model.metrics.ssimGlobal = static_cast<float>(report.neuralEnhanced.ssimGlobal);
    model.metrics.psnrSssDb = static_cast<float>(report.neuralEnhanced.psnrSssDb);
    model.metrics.psnrContactDb = static_cast<float>(report.neuralEnhanced.psnrContactDb);
    model.metrics.checkerSharpnessRatio = static_cast<float>(report.neuralEnhanced.checkerSharpnessRatio);

    report.model = std::move(model);
    report.initialLoss = initialLoss;
    report.finalLoss = finalLoss;
    report.elapsedSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
    report.activeBackendName = "CPU (C++20)";
    return report;
}

#if !CY3DGNE_HAS_VULKAN
Result<DistillReport> distillOnGpu(
    const DistillConfig&,
    const std::vector<SceneFrame>*) {
    return Status::error(StatusCode::Unsupported, "Cy3DGNE was built with CY3DGNE_ENABLE_VULKAN=OFF");
}
#endif

Result<DistillReport> distillModel(
    const DistillConfig& cfg,
    const std::vector<SceneFrame>* precomputedFrames) {
    if (cfg.backend == DistillBackend::Cpu) {
        return distillOnCpu(cfg, precomputedFrames);
    }
#if CY3DGNE_HAS_VULKAN
    if (cfg.backend == DistillBackend::Gpu) {
        return distillOnGpu(cfg, precomputedFrames);
    }
    auto gpuRes = distillOnGpu(cfg, precomputedFrames);
    if (gpuRes.ok()) {
        return gpuRes;
    }
    if (cfg.verbose) {
        std::printf("[cy3dgne-train] GPU backend unavailable (%s); falling back to CPU.\n",
                    gpuRes.status().message.c_str());
    }
    return distillOnCpu(cfg, precomputedFrames);
#else
    if (cfg.backend == DistillBackend::Gpu) {
        return Status::error(StatusCode::Unsupported, "GPU distillation requested but Vulkan is disabled");
    }
    return distillOnCpu(cfg, precomputedFrames);
#endif
}

} // namespace cy3dgne
