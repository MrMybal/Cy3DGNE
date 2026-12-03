// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT

#include "cy3dgne/train/distiller.hpp"

#include <doctest/doctest.h>

TEST_CASE("CPU Distillation converges: Fast Raster -> Cy3DGNE significantly reduces MSE/RelMSE vs Offline PT+SSS") {
    cy3dgne::DistillConfig cfg{};
    cfg.backend = cy3dgne::DistillBackend::Cpu;
    cfg.preset = cy3dgne::ModelPreset::Tiny;
    cfg.lookStyle = cy3dgne::LookStyle::PhotorealPT;
    cfg.width = 48u;
    cfg.height = 36u;
    cfg.teacherSpp = 32u;
    cfg.viewCount = 1u;
    cfg.trainSteps = 120u;
    cfg.learningRate = 6e-3f;
    cfg.seed = 42ull;
    cfg.verbose = false;

    auto res = cy3dgne::distillOnCpu(cfg);
    REQUIRE(res.ok());
    const auto& rep = res.value();

    MESSAGE("CPU Distill loss: ", rep.initialLoss, " -> ", rep.finalLoss);
    MESSAGE("Fast Raster MSE=", rep.baselineRaster.mseGlobal,
            " RelMSE=", rep.baselineRaster.relMseGlobal,
            " PSNR=", rep.baselineRaster.psnrGlobalDb, " dB");
    MESSAGE("Cy3DGNE     MSE=", rep.neuralEnhanced.mseGlobal,
            " RelMSE=", rep.neuralEnhanced.relMseGlobal,
            " PSNR=", rep.neuralEnhanced.psnrGlobalDb, " dB",
            " SSS=", rep.neuralEnhanced.psnrSssDb, " dB",
            " Contact=", rep.neuralEnhanced.psnrContactDb, " dB",
            " CheckerSharpness=", rep.neuralEnhanced.checkerSharpnessRatio);

    CHECK(rep.finalLoss < rep.initialLoss * 0.65);
    CHECK(rep.neuralEnhanced.mseGlobal < rep.baselineRaster.mseGlobal * 0.65);
    CHECK(rep.neuralEnhanced.relMseGlobal < rep.baselineRaster.relMseGlobal * 0.65);
    CHECK(rep.neuralEnhanced.psnrGlobalDb > rep.baselineRaster.psnrGlobalDb + 2.0);
    CHECK(rep.neuralEnhanced.checkerSharpnessRatio > 0.80);
}
