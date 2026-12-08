// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT

#include "cy3dgne/core/scene.hpp"
#include "cy3dgne/core/session_cpu.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

TEST_CASE("Temporal residual stabilization reduces reprojected residual jitter without blurring baseColorHDR") {
    // Moving camera + injected low-budget lighting flicker (alternating +-8% with +-5% per-pixel noise).
    // Jitter is measured like the Vulkan test: |residual(t) - residual(t-1) reprojected| on pixels
    // whose motion vector stays on screen and on the same material.
    cy3dgne::EnhanceParams ep{};
    ep.backend = cy3dgne::EnhancerBackend::Analytical;
    ep.structureIntensity = 1.0f;
    ep.toneIntensity = 1.0f;
    ep.temporal.enabled = true;
    ep.temporal.historyAlpha = 0.85f;

    cy3dgne::CpuEnhancerSession sess;
    double sumRaw = 0.0, sumStab = 0.0;
    std::vector<cy3dgne::ResidualPacket> prevRaw, prevStab;
    cy3dgne::SceneFrame f1{};
    std::vector<cy3dgne::Float4> out1;
    for (int f = 0; f < 5; ++f) {
        cy3dgne::SceneRenderConfig sc{};
        sc.width = 64u;
        sc.height = 48u;
        sc.renderTeacher = false;
        sc.prevTimeSec = std::max(0.0f, static_cast<float>(f - 1) * 0.03f);
        sc.timeSec = static_cast<float>(f) * 0.03f;
        auto frame = cy3dgne::renderShowcaseScene(sc);

        uint32_t lcg = 9001u + static_cast<uint32_t>(f) * 131u;
        const float pulse = (f & 1) ? 1.08f : 0.92f;
        for (auto& c : frame.gbuffer.baseColorHDR) {
            lcg = lcg * 1664525u + 1013904223u;
            if (c.w <= 0.0f) continue;
            const float n = pulse * (0.95f + 0.10f * static_cast<float>(lcg >> 8) / 16777216.0f);
            c.x *= n;
            c.y *= n;
            c.z *= n;
        }

        std::vector<cy3dgne::Float4> out(frame.gbuffer.view().pixelCount());
        REQUIRE(sess.enhance(frame.gbuffer.view(), out, ep).ok());
        const auto& curRaw = sess.lastRawResiduals();
        const auto& curStab = sess.lastStabilizedResiduals();
        REQUIRE(curRaw.size() == out.size());
        REQUIRE(curStab.size() == out.size());

        if (f > 0) {
            double dRaw = 0.0, dStab = 0.0;
            size_t cnt = 0;
            for (uint32_t y = 2u; y + 2u < frame.height; ++y) {
                for (uint32_t x = 2u; x + 2u < frame.width; ++x) {
                    const size_t idx = static_cast<size_t>(y) * frame.width + x;
                    if (frame.gbuffer.baseColorHDR[idx].w <= 0.0f) continue;
                    const float pu = (float(x) + 0.5f) / frame.width + frame.gbuffer.motionVectors[idx].x;
                    const float pv = (float(y) + 0.5f) / frame.height + frame.gbuffer.motionVectors[idx].y;
                    if (!(pu >= 0.02f && pu <= 0.98f && pv >= 0.02f && pv <= 0.98f)) continue;
                    const size_t pidx = static_cast<size_t>(pv * frame.height) * frame.width +
                                        static_cast<size_t>(pu * frame.width);
                    if (frame.gbuffer.materialClassId[idx] != frame.gbuffer.materialClassId[pidx]) continue;
                    dRaw += std::fabs(curRaw[idx].r0.x - prevRaw[pidx].r0.x) +
                            std::fabs(curRaw[idx].r1.x - prevRaw[pidx].r1.x);
                    dStab += std::fabs(curStab[idx].r0.x - prevStab[pidx].r0.x) +
                             std::fabs(curStab[idx].r1.x - prevStab[pidx].r1.x);
                    ++cnt;
                }
            }
            REQUIRE(cnt > 0u);
            sumRaw += dRaw / double(cnt);
            sumStab += dStab / double(cnt);
        }
        prevRaw = curRaw;
        prevStab = curStab;
        if (f == 4) {
            f1 = std::move(frame);
            out1 = std::move(out);
        }
    }

    for (const auto& px : out1) {
        CHECK(std::isfinite(px.x));
        CHECK(std::isfinite(px.y));
        CHECK(std::isfinite(px.z));
    }

    INFO("reprojected residual jitter raw=" << sumRaw << " stabilized=" << sumStab);
    CHECK(sumRaw > 0.0);
    CHECK(sumStab < sumRaw * 0.92);

    // Verify sharp checkerboard high-frequency energy is preserved (baseColorHDR is NEVER blurred)
    const auto m = cy3dgne::evaluateQualityMetrics(
        out1, f1.gbuffer.baseColorHDR, f1.width, f1.height,
        f1.sssMask, f1.contactMask, f1.checkerMask);
    CHECK(m.checkerSharpnessRatio > 0.85);
}

TEST_CASE("Multi-Model A/B blending smoothly interpolates residuals between models") {
    cy3dgne::SceneRenderConfig sc{};
    sc.width = 32u;
    sc.height = 24u;
    sc.renderTeacher = false;
    auto frame = cy3dgne::renderShowcaseScene(sc);
    const size_t n = frame.gbuffer.view().pixelCount();

    auto mA = cy3dgne::Cy3dgneModel::createEmpty(cy3dgne::ModelPreset::Tiny, cy3dgne::LookStyle::PhotorealPT, "ModelA", 3e-3f, 11ull);
    auto mB = cy3dgne::Cy3dgneModel::createEmpty(cy3dgne::ModelPreset::Balanced, cy3dgne::LookStyle::CinematicWarm, "ModelB", 3e-3f, 22ull);
    REQUIRE(mA.ok());
    REQUIRE(mB.ok());

    cy3dgne::CpuEnhancerSession sess;
    REQUIRE(sess.setModel(0u, std::move(mA.value())).ok());
    REQUIRE(sess.setModel(1u, std::move(mB.value())).ok());

    std::vector<cy3dgne::Float4> outA(n), outB(n), outMid(n);
    cy3dgne::EnhanceParams ep{};
    ep.backend = cy3dgne::EnhancerBackend::CpuRef;
    ep.modelA = 0u;
    ep.modelB = 1u;
    ep.temporal.enabled = false;

    ep.modelBlendAlpha = 0.0f;
    REQUIRE(sess.enhance(frame.gbuffer.view(), outA, ep).ok());

    ep.modelBlendAlpha = 1.0f;
    REQUIRE(sess.enhance(frame.gbuffer.view(), outB, ep).ok());

    ep.modelBlendAlpha = 0.5f;
    REQUIRE(sess.enhance(frame.gbuffer.view(), outMid, ep).ok());

    // Check outMid differs from pure A & pure B and lies between them per pixel (up to tiny product term)
    double diffAB = 0.0, diffMidA = 0.0, diffMidB = 0.0;
    for (size_t i = 0; i < n; ++i) {
        diffAB += std::fabs(outA[i].x - outB[i].x) + std::fabs(outA[i].y - outB[i].y);
        diffMidA += std::fabs(outMid[i].x - outA[i].x) + std::fabs(outMid[i].y - outA[i].y);
        diffMidB += std::fabs(outMid[i].x - outB[i].x) + std::fabs(outMid[i].y - outB[i].y);
    }
    CHECK(diffAB > 1e-2);
    CHECK(diffMidA > 1e-3);
    CHECK(diffMidB > 1e-3);
    CHECK(diffMidA < diffAB * 0.85);
    CHECK(diffMidB < diffAB * 0.85);
}

TEST_CASE("CPU: depth in centimetres with depthToMeters = 0.01 matches depth in meters") {
    cy3dgne::SceneRenderConfig sc{};
    sc.width = 64u;
    sc.height = 48u;
    sc.renderTeacher = false;
    auto frame = cy3dgne::renderShowcaseScene(sc);
    cy3dgne::GbufferStorage cm = frame.gbuffer;
    for (float& d : cm.depth) d *= 100.0f;
    cy3dgne::GbufferView viewM = frame.gbuffer.view();
    cy3dgne::GbufferView viewCm = cm.view();
    viewCm.depthToMeters = 0.01f;
    const size_t n = viewM.pixelCount();

    auto model = cy3dgne::Cy3dgneModel::createEmpty(cy3dgne::ModelPreset::Balanced, cy3dgne::LookStyle::PhotorealPT,
                                                    "Units", 3e-3f, 123ull);
    REQUIRE(model.ok());
    auto bytes = cy3dgne::serializeModel(model.value()).value();
    cy3dgne::CpuEnhancerSession sM;
    cy3dgne::CpuEnhancerSession sCm;
    REQUIRE(sM.setModel(0u, cy3dgne::deserializeModel(bytes).value()).ok());
    REQUIRE(sCm.setModel(0u, cy3dgne::deserializeModel(bytes).value()).ok());

    cy3dgne::EnhanceParams ep{};
    ep.temporal.enabled = true;
    for (cy3dgne::EnhancerBackend be : {cy3dgne::EnhancerBackend::Analytical, cy3dgne::EnhancerBackend::CpuRef}) {
        ep.backend = be;
        std::vector<cy3dgne::Float4> a(n);
        std::vector<cy3dgne::Float4> b(n);
        for (int f = 0; f < 2; ++f) { // second frame: history and depth-based rejection
            REQUIRE(sM.enhance(viewM, a, ep).ok());
            REQUIRE(sCm.enhance(viewCm, b, ep).ok());
        }
        float md = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            md = std::max({md, std::fabs(a[i].x - b[i].x), std::fabs(a[i].y - b[i].y), std::fabs(a[i].z - b[i].z)});
        }
        MESSAGE("CPU depthToMeters [", std::string(cy3dgne::backendName(be)), "]: maxDiff=", md);
        CHECK(md < 1e-3f);
    }

    viewCm.depthToMeters = 0.0f;
    std::vector<cy3dgne::Float4> out(n);
    CHECK_FALSE(sCm.enhance(viewCm, out, ep).ok());
}
