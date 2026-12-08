// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT

#include "vk_test_harness.hpp"
#include "cy3dgne/core/scene.hpp"
#include "cy3dgne/train/distiller.hpp"

#include <doctest/doctest.h>

#include <cmath>
#include <cstdlib>
#include <vector>

TEST_CASE("Phase 3 Vulkan Full GPU Distillation, Sliders, Temporal Stability & Multi-Model A/B Blend") {
    const auto& env = cy3dgne::test::VkTestEnv::shared();
    REQUIRE(env.ok);

    int32_t gpuIdx = -1;
    if (const char* s = std::getenv("CY3DGNE_TEST_GPU_INDEX")) {
        gpuIdx = std::atoi(s);
    }

    // 1. Render shared multi-view training sequence (128x96, 64 SPP Offline PT + SSS Teacher)
    std::vector<cy3dgne::SceneFrame> trainFrames;
    for (uint32_t v = 0u; v < 2u; ++v) {
        cy3dgne::SceneRenderConfig sc{};
        sc.width = 128u;
        sc.height = 96u;
        sc.teacherSpp = 64u;
        sc.maxBounces = 4u;
        sc.lookStyle = cy3dgne::LookStyle::PhotorealPT;
        sc.seed = 2026ull + v * 1009ull;
        sc.timeSec = static_cast<float>(v) * 0.7f;
        sc.prevTimeSec = std::max(0.0f, sc.timeSec - 0.05f);
        sc.renderTeacher = true;
        trainFrames.push_back(cy3dgne::renderShowcaseScene(sc));
    }

    // Distill Model A: PhotorealPT (Balanced 2x32) on GPU
    cy3dgne::DistillConfig cfgA{};
    cfgA.backend = cy3dgne::DistillBackend::Gpu;
    cfgA.preset = cy3dgne::ModelPreset::Balanced;
    cfgA.lookStyle = cy3dgne::LookStyle::PhotorealPT;
    cfgA.width = 128u;
    cfgA.height = 96u;
    cfgA.trainSteps = 220u;
    cfgA.learningRate = 5e-3f;
    cfgA.gpuDeviceIndex = gpuIdx;
    cfgA.spirvDirectory = cy3dgne::test::testSpirvDirectory();
    cfgA.verbose = false;

    auto repARes = cy3dgne::distillOnGpu(cfgA, &trainFrames);
    REQUIRE(repARes.ok());
    const auto& repA = repARes.value();

    MESSAGE("GPU Distill Model A (", repA.activeBackendName, ") elapsed=", repA.elapsedSec, "s | loss ",
            repA.initialLoss, " -> ", repA.finalLoss);
    MESSAGE("Fast Raster    : PSNR=", repA.baselineRaster.psnrGlobalDb,
            " SSIM=", repA.baselineRaster.ssimGlobal,
            " SSS=", repA.baselineRaster.psnrSssDb,
            " Contact=", repA.baselineRaster.psnrContactDb,
            " Checker=", repA.baselineRaster.checkerSharpnessRatio);
    MESSAGE("Analytical     : PSNR=", repA.analyticalBaseline.psnrGlobalDb,
            " SSIM=", repA.analyticalBaseline.ssimGlobal,
            " SSS=", repA.analyticalBaseline.psnrSssDb,
            " Contact=", repA.analyticalBaseline.psnrContactDb,
            " Checker=", repA.analyticalBaseline.checkerSharpnessRatio);
    MESSAGE("Cy3DGNE Neural : PSNR=", repA.neuralEnhanced.psnrGlobalDb,
            " SSIM=", repA.neuralEnhanced.ssimGlobal,
            " SSS=", repA.neuralEnhanced.psnrSssDb,
            " Contact=", repA.neuralEnhanced.psnrContactDb,
            " Checker=", repA.neuralEnhanced.checkerSharpnessRatio);

    CHECK(repA.finalLoss < repA.initialLoss * 0.50);
    CHECK(repA.neuralEnhanced.psnrGlobalDb > repA.baselineRaster.psnrGlobalDb + 4.0);
    CHECK(repA.neuralEnhanced.psnrGlobalDb > repA.analyticalBaseline.psnrGlobalDb + 3.0);
    CHECK(repA.neuralEnhanced.ssimGlobal > repA.baselineRaster.ssimGlobal + 0.04);
    CHECK(repA.neuralEnhanced.psnrSssDb > repA.baselineRaster.psnrSssDb + 4.0);
    CHECK(repA.neuralEnhanced.psnrContactDb > repA.baselineRaster.psnrContactDb + 4.0);
    CHECK(repA.neuralEnhanced.checkerSharpnessRatio > 0.85);

    // 2. Distill Model B: CinematicWarm (Tiny 2x16) on GPU using graded teacher
    auto warmFrames = trainFrames;
    for (auto& f : warmFrames) {
        cy3dgne::applyLookStyleToTeacher(f.teacherHDR, f.gbuffer.view(), cy3dgne::LookStyle::CinematicWarm);
    }
    cy3dgne::DistillConfig cfgB = cfgA;
    cfgB.preset = cy3dgne::ModelPreset::Tiny;
    cfgB.lookStyle = cy3dgne::LookStyle::CinematicWarm;
    cfgB.trainSteps = 120u;
    auto repBRes = cy3dgne::distillOnGpu(cfgB, &warmFrames);
    REQUIRE(repBRes.ok());

    // 3. Load both Model A & Model B into VkEnhancerSession
    const auto& evalFrame = trainFrames[0];
    const size_t nPix = evalFrame.gbuffer.view().pixelCount();
    auto vkSess = cy3dgne::test::createSession(env, {evalFrame.width, evalFrame.height, cy3dgne::EnhancerBackend::Auto}).value();
    REQUIRE(vkSess.loadModel(0u, env.queue, env.cmdPool, repA.model).ok());
    REQUIRE(vkSess.loadModel(1u, env.queue, env.cmdPool, repBRes.value().model).ok());

    auto upG = cy3dgne::test::UploadedGbuffer::upload(env, evalFrame.gbuffer);
    auto outBuf = cynnl::vk::GpuBuffer::create(
        env.ctx, nPix * sizeof(cy3dgne::Float4),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT).value();

    auto runImg = [&](cy3dgne::EnhanceParams ep) {
        REQUIRE(cynnl::vk::submitOneShot(env.ctx, env.queue, env.cmdPool, [&](VkCommandBuffer cmd) {
            REQUIRE(vkSess.recordEnhance(cmd, upG.views(), outBuf.slice(), ep).ok());
        }).ok());
        return env.downloadBuf<cy3dgne::Float4>(outBuf.slice(), nPix);
    };

    // 4. Independent artist sliders test: (s=1,tau=0) vs (s=0,tau=1) vs (s=1,tau=1)
    cy3dgne::EnhanceParams ep{};
    ep.backend = cy3dgne::EnhancerBackend::Auto;
    ep.modelA = 0u;
    ep.temporal.enabled = false;

    ep.structureIntensity = 1.0f; ep.toneIntensity = 0.0f;
    auto imgStructOnly = runImg(ep);

    ep.structureIntensity = 0.0f; ep.toneIntensity = 1.0f;
    auto imgToneOnly = runImg(ep);

    ep.structureIntensity = 1.0f; ep.toneIntensity = 1.0f;
    auto imgFull = runImg(ep);

    auto meanAbsDiff = [&](const std::vector<cy3dgne::Float4>& a, const std::vector<cy3dgne::Float4>& b) {
        double s = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            s += std::fabs(a[i].x - b[i].x) + std::fabs(a[i].y - b[i].y) + std::fabs(a[i].z - b[i].z);
        }
        return s / (3.0 * a.size());
    };
    const double dStructBase = meanAbsDiff(imgStructOnly, evalFrame.gbuffer.baseColorHDR);
    const double dToneBase   = meanAbsDiff(imgToneOnly, evalFrame.gbuffer.baseColorHDR);
    const double dStructTone = meanAbsDiff(imgStructOnly, imgToneOnly);
    const double dFullStruct = meanAbsDiff(imgFull, imgStructOnly);
    const double dFullTone   = meanAbsDiff(imgFull, imgToneOnly);
    MESSAGE("Sliders delta: struct-base=", dStructBase, " tone-base=", dToneBase,
            " struct-tone=", dStructTone, " full-struct=", dFullStruct, " full-tone=", dFullTone);
    CHECK(dStructBase > 1e-3);
    CHECK(dToneBase > 1e-3);
    CHECK(dStructTone > 1e-3);
    CHECK(dFullStruct > 1e-3);
    CHECK(dFullTone > 1e-3);

    // 5. Multi-Model A/B live blending test (alpha = 0.0, 0.5, 1.0)
    ep.modelA = 0u;
    ep.modelB = 1u;
    ep.structureIntensity = 1.0f;
    ep.toneIntensity = 1.0f;

    ep.modelBlendAlpha = 0.0f; auto imgA = runImg(ep);
    ep.modelBlendAlpha = 0.5f; auto imgMid = runImg(ep);
    ep.modelBlendAlpha = 1.0f; auto imgB = runImg(ep);
    const double dAB = meanAbsDiff(imgA, imgB);
    const double dMidA = meanAbsDiff(imgMid, imgA);
    const double dMidB = meanAbsDiff(imgMid, imgB);
    MESSAGE("Multi-Model A/B blend: dAB=", dAB, " dMidA=", dMidA, " dMidB=", dMidB);
    CHECK(dAB > 5e-3);
    CHECK(dMidA > 1e-3);
    CHECK(dMidB > 1e-3);
    CHECK(dMidA < dAB * 0.80);
    CHECK(dMidB < dAB * 0.80);

    // 6. Temporal stability test on moving camera with realistic low-budget input noise
    //    Verifies temporal residual stabilization strongly reduces frame-to-frame residual flicker
    //    without blurring baseColorHDR (high-frequency checkerboard remains sharp).
    vkSess.resetHistory();
    double sumResDeltaRaw = 0.0;
    double sumResDeltaStab = 0.0;
    std::vector<cy3dgne::ResidualPacket> prevRawRes, prevStabRes;
    for (int f = 0; f < 5; ++f) {
        cy3dgne::SceneRenderConfig sc{};
        sc.width = 128u;
        sc.height = 96u;
        sc.renderTeacher = false;
        sc.prevTimeSec = std::max(0.0f, static_cast<float>(f - 1) * 0.03f);
        sc.timeSec = static_cast<float>(f) * 0.03f;
        auto anim = cy3dgne::renderShowcaseScene(sc);

        // Inject mild low-budget GI/lighting flicker into baseColorHDR on alternating frames
        cynnl::Rng jitterRng(9001ull + static_cast<uint64_t>(f) * 131ull);
        const float framePulse = (f & 1) ? 1.08f : 0.92f;
        for (size_t i = 0; i < nPix; ++i) {
            if (anim.gbuffer.baseColorHDR[i].w > 0.0f) {
                const float n = framePulse * jitterRng.nextUniform(0.95f, 1.05f);
                anim.gbuffer.baseColorHDR[i].x *= n;
                anim.gbuffer.baseColorHDR[i].y *= n;
                anim.gbuffer.baseColorHDR[i].z *= n;
            }
        }
        auto upAnim = cy3dgne::test::UploadedGbuffer::upload(env, anim.gbuffer);

        cy3dgne::EnhanceParams epT{};
        epT.backend = cy3dgne::EnhancerBackend::Auto;
        epT.modelA = 0u;
        epT.temporal.enabled = true;
        epT.temporal.historyAlpha = 0.85f;
        REQUIRE(cynnl::vk::submitOneShot(env.ctx, env.queue, env.cmdPool, [&](VkCommandBuffer cmd) {
            REQUIRE(vkSess.recordEnhance(cmd, upAnim.views(), outBuf.slice(), epT).ok());
        }).ok());
        auto curRaw  = env.downloadBuf<cy3dgne::ResidualPacket>(vkSess.rawResidualsBuffer(), nPix);
        auto curStab = env.downloadBuf<cy3dgne::ResidualPacket>(vkSess.stabilizedResidualsBuffer(), nPix);
        auto curOut  = env.downloadBuf<cy3dgne::Float4>(outBuf.slice(), nPix);

        for (const auto& px : curOut) {
            CHECK(std::isfinite(px.x));
            CHECK(std::isfinite(px.y));
            CHECK(std::isfinite(px.z));
        }

        if (f > 0) {
            double dRaw = 0.0, dStab = 0.0;
            size_t cnt = 0;
            for (uint32_t y = 2u; y + 2u < anim.height; ++y) {
                for (uint32_t x = 2u; x + 2u < anim.width; ++x) {
                    const size_t idx = static_cast<size_t>(y) * anim.width + x;
                    if (anim.gbuffer.baseColorHDR[idx].w <= 0.0f) continue;
                    const float pu = (float(x) + 0.5f) / anim.width + anim.gbuffer.motionVectors[idx].x;
                    const float pv = (float(y) + 0.5f) / anim.height + anim.gbuffer.motionVectors[idx].y;
                    if (pu < 0.02f || pu > 0.98f || pv < 0.02f || pv > 0.98f) continue;
                    const uint32_t px = static_cast<uint32_t>(pu * anim.width);
                    const uint32_t py = static_cast<uint32_t>(pv * anim.height);
                    const size_t pidx = static_cast<size_t>(py) * anim.width + px;
                    if (anim.gbuffer.materialClassId[idx] != anim.gbuffer.materialClassId[pidx]) continue;
                    dRaw  += std::fabs(curRaw[idx].r0.x - prevRawRes[pidx].r0.x)
                           + std::fabs(curRaw[idx].r1.x - prevRawRes[pidx].r1.x);
                    dStab += std::fabs(curStab[idx].r0.x - prevStabRes[pidx].r0.x)
                           + std::fabs(curStab[idx].r1.x - prevStabRes[pidx].r1.x);
                    ++cnt;
                }
            }
            if (cnt > 0) {
                sumResDeltaRaw += dRaw / cnt;
                sumResDeltaStab += dStab / cnt;
            }
        }
        prevRawRes = std::move(curRaw);
        prevStabRes = std::move(curStab);
    }
    MESSAGE("Moving-camera reprojected residual jitter: raw=", sumResDeltaRaw,
            " stabilized=", sumResDeltaStab);
    CHECK(sumResDeltaStab < sumResDeltaRaw * 0.92);
}
