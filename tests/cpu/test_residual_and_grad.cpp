// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT

#include "cy3dgne/core/loss.hpp"
#include "cy3dgne/core/pyramid.hpp"
#include "cy3dgne/core/residual.hpp"
#include "cy3dgne/core/scene.hpp"
#include "cy3dgne/core/session_cpu.hpp"

#include <doctest/doctest.h>

#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

TEST_CASE("Guaranteed Property #1: Bit-exact passthrough at (structure=0, tone=0)") {
    cy3dgne::SceneRenderConfig sc{};
    sc.width = 32u;
    sc.height = 24u;
    sc.renderTeacher = false;
    auto frame = cy3dgne::renderShowcaseScene(sc);

    auto mRes = cy3dgne::Cy3dgneModel::createEmpty(cy3dgne::ModelPreset::Tiny);
    REQUIRE(mRes.ok());
    cy3dgne::CpuEnhancerSession sess;
    REQUIRE(sess.setModel(0u, std::move(mRes.value())).ok());

    std::vector<cy3dgne::Float4> out(frame.gbuffer.view().pixelCount());
    cy3dgne::EnhanceParams ep{};
    ep.backend = cy3dgne::EnhancerBackend::CpuRef;
    ep.structureIntensity = 0.0f;
    ep.toneIntensity = 0.0f;
    REQUIRE(sess.enhance(frame.gbuffer.view(), out, ep).ok());

    for (size_t i = 0; i < out.size(); ++i) {
        CHECK(std::memcmp(&out[i], &frame.gbuffer.baseColorHDR[i], sizeof(cy3dgne::Float4)) == 0);
    }
}

TEST_CASE("Guaranteed Property #2 & Strict Bounding: Determinism and zero NaN/Inf under extreme logits") {
    cy3dgne::ResidualBounds bounds{};
    const float extremePos[cy3dgne::kResidualDim] = {
        1e6f, 1e6f, -1e6f, 1e6f, -1e6f, 1e6f, 1e6f, -1e6f, 1e6f, 1e6f, -1e6f, 1e6f, 1e6f
    };
    const float nanInf[cy3dgne::kResidualDim] = {
        std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f
    };

    for (uint32_t matId = 0u; matId < cy3dgne::kMaterialClassCount; ++matId) {
        const auto p1 = cy3dgne::decodeBoundedResiduals(extremePos, matId, 1.0f, bounds);
        CHECK(std::isfinite(p1.r0.x));
        CHECK(p1.r0.x >= bounds.cAoMin);
        CHECK(p1.r0.x <= bounds.cAoMax);
        CHECK(std::fabs(p1.r0.y) <= bounds.maxStructDelta + 1e-6f);
        CHECK(std::fabs(p1.r1.x) <= bounds.maxBounceDelta + 1e-6f);
        CHECK(p1.r1.w >= bounds.gToneMin - 1e-6f);
        CHECK(p1.r1.w <= bounds.gToneMax + 1e-6f);
        if (!cy3dgne::isSssMaterial(matId)) {
            CHECK(p1.r2.x == 0.0f);
            CHECK(p1.r2.y == 0.0f);
            CHECK(p1.r2.z == 0.0f);
        } else {
            CHECK(std::fabs(p1.r2.x) <= bounds.maxSssDelta + 1e-6f);
        }

        const auto p2 = cy3dgne::decodeBoundedResiduals(nanInf, matId, 1.0f, bounds);
        CHECK(std::isfinite(p2.r0.x));
        CHECK(std::isfinite(p2.r0.y));
        CHECK(std::isfinite(p2.r0.z));
        CHECK(p2.r0.x == doctest::Approx(1.0f).epsilon(1e-5f));
    }

    // Strict determinism: 2 independent runs produce error == 0.0
    cy3dgne::SceneRenderConfig sc{};
    sc.width = 40u;
    sc.height = 30u;
    sc.renderTeacher = false;
    auto frame = cy3dgne::renderShowcaseScene(sc);

    auto m1 = cy3dgne::Cy3dgneModel::createEmpty(cy3dgne::ModelPreset::Tiny, cy3dgne::LookStyle::PhotorealPT, "A", 3e-3f, 77ull);
    auto m2 = cy3dgne::Cy3dgneModel::createEmpty(cy3dgne::ModelPreset::Tiny, cy3dgne::LookStyle::PhotorealPT, "A", 3e-3f, 77ull);
    REQUIRE(m1.ok());
    REQUIRE(m2.ok());

    cy3dgne::CpuEnhancerSession s1, s2;
    REQUIRE(s1.setModel(0u, std::move(m1.value())).ok());
    REQUIRE(s2.setModel(0u, std::move(m2.value())).ok());

    std::vector<cy3dgne::Float4> out1(frame.gbuffer.view().pixelCount());
    std::vector<cy3dgne::Float4> out2(frame.gbuffer.view().pixelCount());
    cy3dgne::EnhanceParams ep{};
    ep.backend = cy3dgne::EnhancerBackend::CpuRef;
    ep.structureIntensity = 0.75f;
    ep.toneIntensity = 0.85f;
    REQUIRE(s1.enhance(frame.gbuffer.view(), out1, ep).ok());
    REQUIRE(s2.enhance(frame.gbuffer.view(), out2, ep).ok());

    float maxDiff = 0.0f;
    for (size_t i = 0; i < out1.size(); ++i) {
        maxDiff = std::max(maxDiff, std::fabs(out1[i].x - out2[i].x));
        maxDiff = std::max(maxDiff, std::fabs(out1[i].y - out2[i].y));
        maxDiff = std::max(maxDiff, std::fabs(out1[i].z - out2[i].z));
        maxDiff = std::max(maxDiff, std::fabs(out1[i].w - out2[i].w));
    }
    CHECK(maxDiff == 0.0f);
}

TEST_CASE("Mandatory Finite-Difference Gradient Check on ComputeEnhancementPseudoTargets") {
    // Small rich grid covering all 5 material classes, depth edges, and coupled spatial gradient terms
    cy3dgne::GbufferStorage gbuf;
    constexpr uint32_t W = 6u;
    constexpr uint32_t H = 5u;
    gbuf.resize(W, H);
    std::vector<cy3dgne::Float4> teacher(W * H);

    cynnl::Rng rng(2026ull);
    for (uint32_t y = 0u; y < H; ++y) {
        for (uint32_t x = 0u; x < W; ++x) {
            const size_t i = static_cast<size_t>(y) * W + x;
            gbuf.baseColorHDR[i] = {
                rng.nextUniform(0.08f, 1.4f),
                rng.nextUniform(0.08f, 1.4f),
                rng.nextUniform(0.08f, 1.4f),
                1.0f
            };
            gbuf.albedoRoughness[i] = {
                rng.nextUniform(0.15f, 0.90f),
                rng.nextUniform(0.15f, 0.90f),
                rng.nextUniform(0.15f, 0.90f),
                rng.nextUniform(0.10f, 0.90f)
            };
            float nx = rng.nextUniform(-1.0f, 1.0f);
            float ny = rng.nextUniform(-1.0f, 1.0f);
            float nz = rng.nextUniform(0.2f, 1.0f);
            float invL = 1.0f / std::sqrt(nx * nx + ny * ny + nz * nz);
            gbuf.normalMetallic[i] = {nx * invL, ny * invL, nz * invL, rng.nextUniform(0.0f, 1.0f)};
            gbuf.depth[i] = rng.nextUniform(0.5f, 5.0f);
            gbuf.materialClassId[i] = static_cast<uint32_t>(i % cy3dgne::kMaterialClassCount);
            teacher[i] = {
                rng.nextUniform(0.05f, 1.8f),
                rng.nextUniform(0.05f, 1.8f),
                rng.nextUniform(0.05f, 1.8f),
                1.0f
            };
        }
    }

    cy3dgne::PyramidCpu pyr;
    cy3dgne::buildGbufferPyramidCpu(gbuf.view(), pyr);

    std::vector<float> rawZ(W * H * cy3dgne::kResidualDim);
    for (float& v : rawZ) {
        v = rng.nextUniform(-1.2f, 1.2f);
    }

    cy3dgne::ResidualBounds bounds{};
    cy3dgne::EnhancementLossConfig lossCfg{};
    lossCfg.gradWeight = 0.30f;
    lossCfg.gradClip = 0.0f;

    const auto report = cy3dgne::runEnhancementGradCheck(
        gbuf.view(), pyr, teacher, rawZ, bounds, lossCfg, 1e-4, 5e-3);

    MESSAGE("GradCheck: checked=", report.checkedComponents,
            " maxAbsErr=", report.maxAbsError,
            " maxRelErr=", report.maxRelError,
            " meanRelErr=", report.meanRelError);
    CHECK(report.checkedComponents == W * H * cy3dgne::kResidualDim);
    CHECK(report.passed);
    CHECK(report.maxRelError < 5e-3);
    CHECK(report.meanRelError < 1e-3);
}
