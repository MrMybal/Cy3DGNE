// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT

#include "vk_test_harness.hpp"
#include "cy3dgne/core/loss.hpp"
#include "cy3dgne/core/pyramid.hpp"
#include "cy3dgne/core/residual.hpp"
#include "cy3dgne/core/scene.hpp"
#include "cy3dgne/core/session_cpu.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace {

float maxDiffFloat4(std::span<const cy3dgne::Float4> a, std::span<const cy3dgne::Float4> b) {
    float md = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        md = std::max(md, std::fabs(a[i].x - b[i].x));
        md = std::max(md, std::fabs(a[i].y - b[i].y));
        md = std::max(md, std::fabs(a[i].z - b[i].z));
        md = std::max(md, std::fabs(a[i].w - b[i].w));
    }
    return md;
}

float maxDiffPackets(std::span<const cy3dgne::ResidualPacket> a, std::span<const cy3dgne::ResidualPacket> b) {
    float md = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        auto d4 = [&](const cy3dgne::Float4& u, const cy3dgne::Float4& v) {
            md = std::max(md, std::fabs(u.x - v.x));
            md = std::max(md, std::fabs(u.y - v.y));
            md = std::max(md, std::fabs(u.z - v.z));
            md = std::max(md, std::fabs(u.w - v.w));
        };
        d4(a[i].r0, b[i].r0);
        d4(a[i].r1, b[i].r1);
        d4(a[i].r2, b[i].r2);
        d4(a[i].r3, b[i].r3);
    }
    return md;
}

} // namespace

TEST_CASE("Vulkan CPU vs GPU Parity: BuildGbufferPyramid (1x, 2x, 4x, 8x)") {
    const auto& env = cy3dgne::test::VkTestEnv::shared();
    REQUIRE(env.ok);

    cy3dgne::SceneRenderConfig sc{};
    sc.width = 64u;
    sc.height = 48u;
    sc.renderTeacher = false;
    auto frame = cy3dgne::renderShowcaseScene(sc);

    cy3dgne::PyramidCpu cpuPyr;
    cy3dgne::buildGbufferPyramidCpu(frame.gbuffer.view(), cpuPyr);

    auto upG = cy3dgne::test::UploadedGbuffer::upload(env, frame.gbuffer);
    auto sessRes = cy3dgne::vk::VkEnhancerSession::create(env.ctx, {sc.width, sc.height, cy3dgne::EnhancerBackend::Auto});
    REQUIRE(sessRes.ok());
    auto vkSess = std::move(sessRes.value());

    cynnl::Status recSt = cynnl::Status::success();
    REQUIRE(cynnl::vk::submitOneShot(env.ctx, env.queue, env.cmdPool, [&](VkCommandBuffer cmd) {
        recSt = vkSess.recordBuildGbufferPyramid(cmd, upG.views());
    }).ok());
    REQUIRE(recSt.ok());

    auto gpuL0 = env.downloadBuf<cy3dgne::Float4>(vkSess.pyramidLevel0Buffer(), cpuPyr.level0.size());
    auto gpuL1 = env.downloadBuf<cy3dgne::PyramidTexel>(vkSess.pyramidLevel1Buffer(), cpuPyr.level1.size());
    auto gpuL2 = env.downloadBuf<cy3dgne::PyramidTexel>(vkSess.pyramidLevel2Buffer(), cpuPyr.level2.size());
    auto gpuL3 = env.downloadBuf<cy3dgne::PyramidTexel>(vkSess.pyramidLevel3Buffer(), cpuPyr.level3.size());

    CHECK(maxDiffFloat4(cpuPyr.level0, gpuL0) < 1e-4f);

    auto checkTexelLevel = [](std::span<const cy3dgne::PyramidTexel> a, std::span<const cy3dgne::PyramidTexel> b) {
        float md = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) {
            auto d4 = [&](const cy3dgne::Float4& u, const cy3dgne::Float4& v) {
                md = std::max(md, std::fabs(u.x - v.x));
                md = std::max(md, std::fabs(u.y - v.y));
                md = std::max(md, std::fabs(u.z - v.z));
                md = std::max(md, std::fabs(u.w - v.w));
            };
            d4(a[i].meanColorDepth, b[i].meanColorDepth);
            d4(a[i].sssColorWeight, b[i].sssColorWeight);
            d4(a[i].meanNormalGrad, b[i].meanNormalGrad);
        }
        return md;
    };
    CHECK(checkTexelLevel(cpuPyr.level1, gpuL1) < 1e-4f);
    CHECK(checkTexelLevel(cpuPyr.level2, gpuL2) < 1e-4f);
    CHECK(checkTexelLevel(cpuPyr.level3, gpuL3) < 1e-4f);
}

TEST_CASE("Vulkan CPU vs GPU Parity: PredictResiduals (FP16, DP4a, CoopMat, CoopVec, Analytical) & Composite") {
    const auto& env = cy3dgne::test::VkTestEnv::shared();
    REQUIRE(env.ok);
    const auto& caps = env.ctx.capabilities();

    cy3dgne::SceneRenderConfig sc{};
    sc.width = 64u;
    sc.height = 48u;
    sc.renderTeacher = false;
    auto frame = cy3dgne::renderShowcaseScene(sc);
    const size_t nPix = frame.gbuffer.view().pixelCount();

    auto mRes = cy3dgne::Cy3dgneModel::createEmpty(cy3dgne::ModelPreset::Balanced, cy3dgne::LookStyle::PhotorealPT, "Parity", 3e-3f, 123ull);
    REQUIRE(mRes.ok());
    // Serialize/deserialize to duplicate model for CPU vs GPU sessions
    auto bytes = cy3dgne::serializeModel(mRes.value()).value();
    auto cpuModel = cy3dgne::deserializeModel(bytes).value();
    auto gpuModel = cy3dgne::deserializeModel(bytes).value();

    cy3dgne::CpuEnhancerSession cpuSess;
    REQUIRE(cpuSess.setModel(0u, std::move(cpuModel)).ok());

    auto vkSessRes = cy3dgne::vk::VkEnhancerSession::create(env.ctx, {sc.width, sc.height, cy3dgne::EnhancerBackend::Auto});
    REQUIRE(vkSessRes.ok());
    auto vkSess = std::move(vkSessRes.value());
    REQUIRE(vkSess.loadModel(0u, env.queue, env.cmdPool, gpuModel).ok());

    auto upG = cy3dgne::test::UploadedGbuffer::upload(env, frame.gbuffer);
    auto outBuf = cynnl::vk::GpuBuffer::create(
        env.ctx, nPix * sizeof(cy3dgne::Float4),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT).value();

    auto testBackend = [&](cy3dgne::EnhancerBackend gpuBe, cynnl::CpuPrecisionMode cpuMode, float tolRes, float tolOut, const char* label) {
        std::vector<cy3dgne::Float4> cpuOut(nPix);
        cy3dgne::EnhanceParams ep{};
        ep.backend = (gpuBe == cy3dgne::EnhancerBackend::Analytical) ? cy3dgne::EnhancerBackend::Analytical : cy3dgne::EnhancerBackend::CpuRef;
        ep.temporal.enabled = false;
        ep.structureIntensity = 0.85f;
        ep.toneIntensity = 0.90f;
        REQUIRE(cpuSess.enhance(frame.gbuffer.view(), cpuOut, ep, cpuMode).ok());

        cy3dgne::EnhanceParams epGpu = ep;
        epGpu.backend = gpuBe;
        REQUIRE(cynnl::vk::submitOneShot(env.ctx, env.queue, env.cmdPool, [&](VkCommandBuffer cmd) {
            REQUIRE(vkSess.recordEnhance(cmd, upG.views(), outBuf.slice(), epGpu).ok());
        }).ok());

        auto gpuRes = env.downloadBuf<cy3dgne::ResidualPacket>(vkSess.rawResidualsBuffer(), nPix);
        auto gpuOut = env.downloadBuf<cy3dgne::Float4>(outBuf.slice(), nPix);

        const float dRes = maxDiffPackets(cpuSess.lastRawResiduals(), gpuRes);
        const float dOut = maxDiffFloat4(cpuOut, gpuOut);
        MESSAGE("Parity [", std::string(label), "]: maxResidualDiff=", dRes, " maxOutputDiff=", dOut);
        CHECK(dRes < tolRes);
        CHECK(dOut < tolOut);
    };

    testBackend(cy3dgne::EnhancerBackend::Analytical, cynnl::CpuPrecisionMode::Fp32, 1e-4f, 1e-4f, "Analytical");
    testBackend(cy3dgne::EnhancerBackend::GpuFp16, cynnl::CpuPrecisionMode::Fp16Emulated, 2e-3f, 2e-3f, "GpuFp16");
    if (caps.supportsDp4a) {
        testBackend(cy3dgne::EnhancerBackend::GpuDp4a, cynnl::CpuPrecisionMode::Int8Dp4aEmulated, 1.5e-2f, 2e-2f, "GpuDp4a");
    }
    if (caps.canUseCoopMat16x16x16) {
        testBackend(cy3dgne::EnhancerBackend::GpuCoopMat, cynnl::CpuPrecisionMode::Fp16Emulated, 5e-3f, 5e-3f, "GpuCoopMat");
    }
    if (caps.supportsCoopVec) {
        testBackend(cy3dgne::EnhancerBackend::GpuCoopVec, cynnl::CpuPrecisionMode::Fp16Emulated, 5e-3f, 5e-3f, "GpuCoopVec");
    }

    // Auto chain: CoopVec > CoopMat > DP4a > FP16; an explicit cooperative request never falls back to INT8.
    {
        const auto autoBe = vkSess.resolveBackend(cy3dgne::EnhancerBackend::Auto, 0u);
        MESSAGE("Auto backend resolves to ", std::string(cy3dgne::backendName(autoBe)));
        const bool coop = caps.supportsCoopVec || (caps.canUseCoopMat16x16x16 && caps.coopMatSupportsFp16Accum);
        if (!coop && caps.supportsDp4a) {
            CHECK(autoBe == cy3dgne::EnhancerBackend::GpuDp4a);
        }
        if (caps.supportsDp4a) {
            CHECK(autoBe != cy3dgne::EnhancerBackend::GpuFp16);
        }
        const auto explicitCoopMat = vkSess.resolveBackend(cy3dgne::EnhancerBackend::GpuCoopMat, 0u);
        CHECK(explicitCoopMat != cy3dgne::EnhancerBackend::GpuDp4a);
    }

    // Bit-exact GPU passthrough at (structure=0, tone=0)
    cy3dgne::EnhanceParams epZero{};
    epZero.backend = cy3dgne::EnhancerBackend::Auto;
    epZero.structureIntensity = 0.0f;
    epZero.toneIntensity = 0.0f;
    epZero.temporal.enabled = false;
    REQUIRE(cynnl::vk::submitOneShot(env.ctx, env.queue, env.cmdPool, [&](VkCommandBuffer cmd) {
        REQUIRE(vkSess.recordEnhance(cmd, upG.views(), outBuf.slice(), epZero).ok());
    }).ok());
    auto gpuZero = env.downloadBuf<cy3dgne::Float4>(outBuf.slice(), nPix);
    for (size_t i = 0; i < nPix; ++i) {
        CHECK(std::memcmp(&gpuZero[i], &frame.gbuffer.baseColorHDR[i], sizeof(cy3dgne::Float4)) == 0);
    }
}

TEST_CASE("Vulkan CPU vs GPU Parity: TemporalStabilizeResiduals & ComputeEnhancementPseudoTargets") {
    const auto& env = cy3dgne::test::VkTestEnv::shared();
    REQUIRE(env.ok);

    cy3dgne::SceneRenderConfig sc{};
    sc.width = 48u;
    sc.height = 36u;
    sc.teacherSpp = 16u;
    sc.renderTeacher = true;
    sc.timeSec = 0.0f;
    sc.prevTimeSec = 0.0f;
    auto f0 = cy3dgne::renderShowcaseScene(sc);

    sc.prevTimeSec = 0.0f;
    sc.timeSec = 0.06f;
    auto f1 = cy3dgne::renderShowcaseScene(sc);
    const size_t nPix = f0.gbuffer.view().pixelCount();

    cy3dgne::CpuEnhancerSession cpuSess;
    auto vkSess = cy3dgne::vk::VkEnhancerSession::create(env.ctx, {sc.width, sc.height, cy3dgne::EnhancerBackend::Analytical}).value();

    auto up0 = cy3dgne::test::UploadedGbuffer::upload(env, f0.gbuffer);
    auto up1 = cy3dgne::test::UploadedGbuffer::upload(env, f1.gbuffer);
    auto outBuf = cynnl::vk::GpuBuffer::create(
        env.ctx, nPix * sizeof(cy3dgne::Float4),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT).value();

    cy3dgne::EnhanceParams ep{};
    ep.backend = cy3dgne::EnhancerBackend::Analytical;
    ep.temporal.enabled = true;
    ep.temporal.historyAlpha = 0.85f;

    std::vector<cy3dgne::Float4> cpuOut0(nPix), cpuOut1(nPix);
    REQUIRE(cpuSess.enhance(f0.gbuffer.view(), cpuOut0, ep).ok());
    REQUIRE(cpuSess.enhance(f1.gbuffer.view(), cpuOut1, ep).ok());

    REQUIRE(cynnl::vk::submitOneShot(env.ctx, env.queue, env.cmdPool, [&](VkCommandBuffer cmd) {
        REQUIRE(vkSess.recordEnhance(cmd, up0.views(), outBuf.slice(), ep).ok());
    }).ok());
    REQUIRE(cynnl::vk::submitOneShot(env.ctx, env.queue, env.cmdPool, [&](VkCommandBuffer cmd) {
        REQUIRE(vkSess.recordEnhance(cmd, up1.views(), outBuf.slice(), ep).ok());
    }).ok());

    auto gpuStab1 = env.downloadBuf<cy3dgne::ResidualPacket>(vkSess.stabilizedResidualsBuffer(), nPix);
    auto gpuOut1 = env.downloadBuf<cy3dgne::Float4>(outBuf.slice(), nPix);
    const float stabDiff = maxDiffPackets(cpuSess.lastStabilizedResiduals(), gpuStab1);
    const float outDiff = maxDiffFloat4(cpuOut1, gpuOut1);
    MESSAGE("TemporalStabilize Parity: maxResidualDiff=", stabDiff, " maxOutputDiff=", outDiff);
    CHECK(stabDiff < 5e-4f);
    CHECK(outDiff < 5e-4f);

    // ComputeEnhancementPseudoTargets CPU vs GPU parity
    cynnl::Rng rng(777ull);
    std::vector<float> rawZ(nPix * cy3dgne::kResidualDim);
    for (float& v : rawZ) v = rng.nextUniform(-1.0f, 1.0f);

    cy3dgne::PyramidCpu cpuPyr;
    cy3dgne::buildGbufferPyramidCpu(f0.gbuffer.view(), cpuPyr);
    std::vector<float> cpuPseudo(rawZ.size());
    std::vector<float> cpuGrad(rawZ.size());
    cy3dgne::ResidualBounds bounds{};
    cy3dgne::EnhancementLossConfig lossCfg{};
    const auto cpuLossRes = cy3dgne::computeEnhancementPseudoTargetsCpu(
        f0.gbuffer.view(), cpuPyr, f0.teacherHDR, rawZ, cpuPseudo, cpuGrad, bounds, lossCfg);

    auto teacherBuf = env.uploadVec(f0.teacherHDR);
    auto rawZBuf = env.uploadVec(rawZ);
    auto gpuPseudoBuf = cynnl::vk::GpuBuffer::create(
        env.ctx, rawZ.size() * sizeof(float),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT).value();
    auto lossAccumBuf = cynnl::vk::GpuBuffer::create(
        env.ctx, 16,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT).value();

    auto gpuGradBuf = cynnl::vk::GpuBuffer::create(
        env.ctx, rawZ.size() * sizeof(float),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT).value();

    cynnl::Status recSt = cynnl::Status::success();
    REQUIRE(cynnl::vk::submitOneShot(env.ctx, env.queue, env.cmdPool, [&](VkCommandBuffer cmd) {
        recSt = vkSess.recordBuildGbufferPyramid(cmd, up0.views());
        if (recSt.ok()) {
            recSt = vkSess.recordComputePseudoTargets(
                cmd, up0.views(), teacherBuf.slice(), rawZBuf.slice(),
                gpuPseudoBuf.slice(), lossAccumBuf.slice(), bounds, lossCfg);
        }
        if (recSt.ok()) {
            // Split-training signal: d(N*L)/dz (CyNNL recordTrainBackward then uses gradScale = 1/N)
            recSt = vkSess.recordComputePseudoTargets(
                cmd, up0.views(), teacherBuf.slice(), rawZBuf.slice(),
                gpuGradBuf.slice(), lossAccumBuf.slice(), bounds, lossCfg,
                cy3dgne::vk::TrainSignal::OutputGradient);
        }
    }).ok());
    REQUIRE(recSt.ok());

    auto gpuPseudo = env.downloadBuf<float>(gpuPseudoBuf.slice(), rawZ.size());
    auto gpuGrad = env.downloadBuf<float>(gpuGradBuf.slice(), rawZ.size());
    auto gpuLossVec = env.downloadBuf<float>(lossAccumBuf.slice(), 1u);

    // Output-gradient mode: GPU writes gk, CPU writes gk / N.
    float maxGradRel = 0.0f;
    float maxGradAbs = 0.0f;
    for (size_t i = 0; i < rawZ.size(); ++i) {
        const float cpuG = cpuGrad[i] * static_cast<float>(nPix);
        const float d = std::fabs(cpuG - gpuGrad[i]);
        maxGradAbs = std::max(maxGradAbs, std::fabs(cpuG));
        maxGradRel = std::max(maxGradRel, d / std::max({std::fabs(cpuG), std::fabs(gpuGrad[i]), 1.0f}));
    }
    MESSAGE("OutputGradient Parity: maxRelDiff=", maxGradRel, " max|g|=", maxGradAbs);
    CHECK(maxGradAbs > 0.0f);
    CHECK(maxGradRel < 1e-2f);

    float maxPseudoDiff = 0.0f;
    float maxRelDiff = 0.0f;
    double sumAbsDiff = 0.0;
    for (size_t i = 0; i < rawZ.size(); ++i) {
        const float d = std::fabs(cpuPseudo[i] - gpuPseudo[i]);
        const float denom = std::max({std::fabs(cpuPseudo[i]), std::fabs(gpuPseudo[i]), 1.0f});
        maxPseudoDiff = std::max(maxPseudoDiff, d);
        maxRelDiff = std::max(maxRelDiff, d / denom);
        sumAbsDiff += d;
    }
    const double meanAbsDiff = sumAbsDiff / static_cast<double>(rawZ.size());
    const double lossDiff = std::fabs(cpuLossRes.totalLoss - static_cast<double>(gpuLossVec[0]));
    MESSAGE("PseudoTargets Parity: maxPseudoDiff=", maxPseudoDiff,
            " meanAbsDiff=", meanAbsDiff,
            " maxRelDiff=", maxRelDiff,
            " cpuLoss=", cpuLossRes.totalLoss, " gpuLoss=", gpuLossVec[0]);
    CHECK(meanAbsDiff < 5e-4);
    CHECK(maxRelDiff < 1e-2f);
    CHECK(lossDiff < 5e-4);
}
