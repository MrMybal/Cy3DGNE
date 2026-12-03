// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT

#include "cy3dgne/core/loss.hpp"
#include "cy3dgne/core/model.hpp"
#include "cy3dgne/core/residual.hpp"
#include "cy3dgne/core/session_cpu.hpp"
#include "cy3dgne/train/distiller.hpp"

#include <doctest/doctest.h>

#include <cmath>
#include <filesystem>

TEST_CASE("Cy3DGNE .cy3dgne format round-trip and CRC32 corruption checks") {
    auto mRes = cy3dgne::Cy3dgneModel::createEmpty(
        cy3dgne::ModelPreset::Balanced,
        cy3dgne::LookStyle::CinematicWarm,
        "CinematicWarm",
        3e-3f,
        99ull);
    REQUIRE(mRes.ok());
    auto model = std::move(mRes.value());
    model.bounds.cAoMin = 0.30f;
    model.bounds.cAoMax = 1.20f;
    model.metrics.trainSteps = 150u;
    model.metrics.psnrGlobalDb = 31.5f;
    model.metrics.ssimGlobal = 0.94f;
    model.metrics.psnrSssDb = 29.8f;
    model.metrics.psnrContactDb = 30.2f;
    model.metrics.checkerSharpnessRatio = 0.99f;

    auto bytesRes = cy3dgne::serializeModel(model);
    REQUIRE(bytesRes.ok());
    const auto& bytes = bytesRes.value();
    CHECK(bytes.size() > sizeof(cy3dgne::Cy3dgneFileHeader));

    // Round-trip deserialize
    auto loadedRes = cy3dgne::deserializeModel(bytes);
    REQUIRE(loadedRes.ok());
    const auto& loaded = loadedRes.value();
    CHECK(loaded.preset == cy3dgne::ModelPreset::Balanced);
    CHECK(loaded.lookStyle == cy3dgne::LookStyle::CinematicWarm);
    CHECK(loaded.lookName == "CinematicWarm");
    CHECK(loaded.bounds.cAoMin == doctest::Approx(0.30f));
    CHECK(loaded.bounds.cAoMax == doctest::Approx(1.20f));
    CHECK(loaded.metrics.trainSteps == 150u);
    CHECK(loaded.metrics.psnrGlobalDb == doctest::Approx(31.5f));
    CHECK(loaded.network.inputDim() == cy3dgne::kFeatureDim);
    CHECK(loaded.network.outputDim() == cy3dgne::kResidualDim);
    REQUIRE(loaded.network.mlpMasterParams().size() == model.network.mlpMasterParams().size());
    for (size_t i = 0; i < loaded.network.mlpMasterParams().size(); ++i) {
        CHECK(loaded.network.mlpMasterParams()[i] == model.network.mlpMasterParams()[i]);
    }

    // Header corruption detected via CRC32
    auto corruptHdr = bytes;
    corruptHdr[12] ^= 0xFFu;
    auto errHdr = cy3dgne::deserializeModel(corruptHdr);
    CHECK_FALSE(errHdr.ok());
    CHECK(errHdr.status().code == cy3dgne::StatusCode::ChecksumMismatch);

    // Payload corruption detected via CRC32
    auto corruptPay = bytes;
    corruptPay[bytes.size() - 17u] ^= 0x5Au;
    auto errPay = cy3dgne::deserializeModel(corruptPay);
    CHECK_FALSE(errPay.ok());
    CHECK(errPay.status().code == cy3dgne::StatusCode::ChecksumMismatch);

    // Truncated file rejected
    auto truncated = std::span<const uint8_t>(bytes.data(), bytes.size() / 2u);
    auto errTrunc = cy3dgne::deserializeModel(truncated);
    CHECK_FALSE(errTrunc.ok());

    // File I/O round-trip
    const auto tmpPath = std::filesystem::temp_directory_path() / "cy3dgne_test_roundtrip.cy3dgne";
    REQUIRE(model.save(tmpPath).ok());
    auto fileRes = cy3dgne::Cy3dgneModel::load(tmpPath);
    REQUIRE(fileRes.ok());
    CHECK(fileRes.value().lookName == "CinematicWarm");
    std::error_code ec;
    std::filesystem::remove(tmpPath, ec);
}

TEST_CASE("Cy3DGNE .cy3dgne rejects unknown presets/looks and invalid bounds") {
    auto makeModel = [] {
        auto mRes = cy3dgne::Cy3dgneModel::createEmpty(cy3dgne::ModelPreset::Tiny, cy3dgne::LookStyle::PhotorealPT);
        REQUIRE(mRes.ok());
        return std::move(mRes.value());
    };

    auto badPreset = makeModel();
    badPreset.preset = static_cast<cy3dgne::ModelPreset>(17);
    auto bytesPreset = cy3dgne::serializeModel(badPreset);
    REQUIRE(bytesPreset.ok());
    auto resPreset = cy3dgne::deserializeModel(bytesPreset.value());
    CHECK_FALSE(resPreset.ok());
    CHECK(resPreset.status().code == cy3dgne::StatusCode::InvalidFormat);

    auto badLook = makeModel();
    badLook.lookStyle = static_cast<cy3dgne::LookStyle>(250);
    auto bytesLook = cy3dgne::serializeModel(badLook);
    REQUIRE(bytesLook.ok());
    CHECK_FALSE(cy3dgne::deserializeModel(bytesLook.value()).ok());

    auto badBounds = makeModel();
    badBounds.bounds.cAoMin = 1.5f; // cAoMin must stay below 1 (identity AO)
    auto bytesBounds = cy3dgne::serializeModel(badBounds);
    REQUIRE(bytesBounds.ok());
    CHECK_FALSE(cy3dgne::deserializeModel(bytesBounds.value()).ok());

    cy3dgne::CpuEnhancerSession sess;
    CHECK_FALSE(sess.setModel(0u, std::move(badBounds)).ok());
}

TEST_CASE("Residual bounds and loss config validation") {
    cy3dgne::ResidualBounds b{};
    CHECK(cy3dgne::validateResidualBounds(b).ok());
    auto nanB = b;
    nanB.maxStructDelta = std::nanf("");
    CHECK_FALSE(cy3dgne::validateResidualBounds(nanB).ok());
    auto toneB = b;
    toneB.gToneMax = 0.9f; // identity tone gain (1) must lie inside [gToneMin, gToneMax]
    CHECK_FALSE(cy3dgne::validateResidualBounds(toneB).ok());
    auto negB = b;
    negB.maxBounceDelta = -0.1f;
    CHECK_FALSE(cy3dgne::validateResidualBounds(negB).ok());

    cy3dgne::EnhancementLossConfig l{};
    CHECK(cy3dgne::validateEnhancementLossConfig(l).ok());
    auto zeroRel = l;
    zeroRel.relEpsilon = 0.0f;
    CHECK_FALSE(cy3dgne::validateEnhancementLossConfig(zeroRel).ok());
    auto zeroGrad = l;
    zeroGrad.gradEpsilon = 0.0f;
    CHECK_FALSE(cy3dgne::validateEnhancementLossConfig(zeroGrad).ok());
    auto negW = l;
    negW.sssBoostWeight = -1.0f;
    CHECK_FALSE(cy3dgne::validateEnhancementLossConfig(negW).ok());
}

TEST_CASE("Distill config and training frames validation") {
    cy3dgne::DistillConfig cfg{};
    CHECK(cy3dgne::validateDistillConfig(cfg).ok());
    auto zeroW = cfg;
    zeroW.width = 0u;
    CHECK_FALSE(cy3dgne::validateDistillConfig(zeroW).ok());
    auto zeroSteps = cfg;
    zeroSteps.trainSteps = 0u;
    CHECK_FALSE(cy3dgne::validateDistillConfig(zeroSteps).ok());
    auto badLr = cfg;
    badLr.learningRate = std::nanf("");
    CHECK_FALSE(cy3dgne::validateDistillConfig(badLr).ok());
    auto badPreset = cfg;
    badPreset.preset = static_cast<cy3dgne::ModelPreset>(42);
    CHECK_FALSE(cy3dgne::validateDistillConfig(badPreset).ok());

    CHECK_FALSE(cy3dgne::validateTrainingFrames({}).ok());
}

TEST_CASE("Atomic save leaves no temporary file and replaces the destination") {
    auto mRes = cy3dgne::Cy3dgneModel::createEmpty(cy3dgne::ModelPreset::Tiny, cy3dgne::LookStyle::PhotorealPT, "A");
    REQUIRE(mRes.ok());
    auto model = std::move(mRes.value());
    const auto path = std::filesystem::temp_directory_path() / "cy3dgne_test_atomic.cy3dgne";
    auto tmp = path;
    tmp += ".tmp";
    std::error_code ec;
    std::filesystem::remove(path, ec);

    REQUIRE(model.save(path).ok());
    CHECK(std::filesystem::exists(path));
    CHECK_FALSE(std::filesystem::exists(tmp));

    model.lookName = "B"; // overwrite an existing file
    REQUIRE(model.save(path).ok());
    CHECK_FALSE(std::filesystem::exists(tmp));
    auto loaded = cy3dgne::Cy3dgneModel::load(path);
    REQUIRE(loaded.ok());
    CHECK(loaded.value().lookName == "B");
    std::filesystem::remove(path, ec);
}
