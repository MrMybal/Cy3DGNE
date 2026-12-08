// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT

#include "cy3dgne/core/scene.hpp"
#include "cy3dgne/train/distiller.hpp"
#include "cy3dgne/vk/session_vk.hpp"
#include "cy3dgne/vk/shader_programs.hpp"

#include "cynnl/vk/headless_host.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace {

// SPIR-V source of the benchmark: the embedded copy, or (CY3DGNE_EMBED_SPIRV=OFF) the build's files.
std::string benchSpirvDirectory() {
    return cy3dgne::vk::hasEmbeddedSpirv() ? std::string() : std::string(CY3DGNE_BENCH_SPIRV_DIR);
}

cy3dgne::Result<cy3dgne::vk::VkEnhancerSession> benchSession(const cynnl::vk::VkContext& ctx,
                                                             cy3dgne::vk::VkEnhancerCreateInfo info) {
    cy3dgne::vk::SpirvLibrary lib; // only read by create()
    if (!cy3dgne::vk::hasEmbeddedSpirv()) {
        if (auto n = lib.loadDirectory(benchSpirvDirectory(), /*requireAll=*/true); !n.ok()) return n.status();
        info.shaderSource = &lib;
    }
    return cy3dgne::vk::VkEnhancerSession::create(ctx, info);
}

// Benchmark device: CyNNL 0.3 HeadlessHost (cynnl::vk_headless) creates the instance, device,
// queue and command pool from queryDeviceRequirements() and passes the enabled feature chain to the
// VkContext. CYNNL_VK_VALIDATION / CYNNL_VK_DEVICE / CYNNL_VK_DISABLE are honoured.
struct BenchVkEnv {
    std::unique_ptr<cynnl::vk::HeadlessHost> host;
    cynnl::vk::VkContext ctx{};
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool cmdPool = VK_NULL_HANDLE;

    ~BenchVkEnv() {
        if (host && ctx.table().vkDeviceWaitIdle) ctx.table().vkDeviceWaitIdle(host->device());
    }

    // Enumerates the physical devices; `nameOut` receives the name of device `wanted` (if any).
    static bool listDevices(int32_t wanted = -1, std::string* nameOut = nullptr, bool print = true) {
        if (volkInitialize() != VK_SUCCESS) return false;
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "Cy3DGNE-Bench";
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        VkInstance inst = VK_NULL_HANDLE;
        if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) return false;
        volkLoadInstance(inst);
        uint32_t count = 0u;
        vkEnumeratePhysicalDevices(inst, &count, nullptr);
        std::vector<VkPhysicalDevice> pds(count);
        vkEnumeratePhysicalDevices(inst, &count, pds.data());
        bool found = false;
        for (uint32_t i = 0u; i < count; ++i) {
            VkPhysicalDeviceProperties p{};
            vkGetPhysicalDeviceProperties(pds[i], &p);
            if (print) {
                std::printf("  [%u] %s (API %u.%u.%u)\n", i, p.deviceName,
                            VK_API_VERSION_MAJOR(p.apiVersion),
                            VK_API_VERSION_MINOR(p.apiVersion),
                            VK_API_VERSION_PATCH(p.apiVersion));
            }
            if (wanted >= 0 && static_cast<uint32_t>(wanted) == i && nameOut != nullptr) {
                *nameOut = p.deviceName;
                found = true;
            }
        }
        vkDestroyInstance(inst, nullptr);
        return wanted < 0 || found;
    }

    bool init(int32_t deviceIndex) {
        cynnl::vk::HeadlessHostOptions opt{};
        opt.readEnvironment = true;
        if (deviceIndex >= 0) {
            // HeadlessHost selects by name: map the --device index to its name.
            if (!listDevices(deviceIndex, &opt.deviceNameFilter, false)) {
                std::fprintf(stderr, "Unknown Vulkan device index %d\n", deviceIndex);
                return false;
            }
        }
        auto hostRes = cynnl::vk::HeadlessHost::create(opt);
        if (!hostRes.ok()) {
            std::fprintf(stderr, "HeadlessHost::create failed: %s\n", hostRes.status().message.c_str());
            return false;
        }
        host = std::move(hostRes.value());
        ctx = host->ctx();
        queue = host->queue();
        cmdPool = host->commandPool();
        return true;
    }

    template <typename T>
    cynnl::vk::GpuBuffer uploadVec(const std::vector<T>& data) const {
        const VkDeviceSize bytes = std::max<VkDeviceSize>(data.size() * sizeof(T), 16);
        auto dev = cynnl::vk::GpuBuffer::create(
            ctx, bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT).value();
        auto stg = cynnl::vk::GpuBuffer::create(
            ctx, bytes,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT).value();
        (void)stg.uploadHost(data.data(), data.size() * sizeof(T));
        (void)cynnl::vk::submitOneShot(ctx, queue, cmdPool, [&](VkCommandBuffer cmd) {
            VkBufferCopy cp{0, 0, data.size() * sizeof(T)};
            ctx.table().vkCmdCopyBuffer(cmd, stg.handle(), dev.handle(), 1u, &cp);
        });
        return dev;
    }

    template <typename T>
    std::vector<T> downloadBuf(cynnl::vk::BufferSlice src, size_t count) const {
        std::vector<T> out(count);
        const VkDeviceSize bytes = count * sizeof(T);
        auto stg = cynnl::vk::GpuBuffer::create(
            ctx, bytes,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT).value();
        (void)cynnl::vk::submitOneShot(ctx, queue, cmdPool, [&](VkCommandBuffer cmd) {
            VkBufferCopy cp{src.offset, 0, bytes};
            ctx.table().vkCmdCopyBuffer(cmd, src.buffer, stg.handle(), 1u, &cp);
        });
        (void)stg.downloadHost(out.data(), bytes);
        return out;
    }
};

struct TimingBreakdown {
    double pyrMs = 0.0;
    double predMs = 0.0;
    double tempMs = 0.0;
    double compMs = 0.0;
    double totalMs = 0.0;
    bool ok = true;
};

TimingBreakdown benchmarkConfig(
    const BenchVkEnv& env,
    cy3dgne::vk::VkEnhancerSession& sess,
    const cy3dgne::vk::VkGbufferViews& gbuf,
    cynnl::vk::BufferSlice outBuf,
    const cy3dgne::EnhanceParams& ep,
    uint32_t warmupIters,
    uint32_t timedIters) {
    auto profRes = cynnl::vk::VkTimestampProfiler::create(env.ctx, 16u);
    if (!profRes.ok()) return {0, 0, 0, 0, 0, false};
    auto prof = std::move(profRes.value());
    sess.resetHistory();

    // Probe 1 warmup frame with timing to avoid Windows WDDM TDR on ultra-heavy FP16 configs on small iGPUs
    {
        cy3dgne::vk::VkEnhanceTimestamps ts{&prof, 0u};
        cynnl::Status recSt = cynnl::Status::success();
        auto st = cynnl::vk::submitOneShot(env.ctx, env.queue, env.cmdPool, [&](VkCommandBuffer cmd) {
            prof.reset(cmd, 8u);
            recSt = sess.recordEnhance(cmd, gbuf, outBuf, ep, &ts);
        });
        if (!st.ok() || !recSt.ok()) {
            if (!recSt.ok()) std::fprintf(stderr, "recordEnhance: %s\n", recSt.message.c_str());
            return {0, 0, 0, 0, 0, false};
        }
        auto probeTicks = prof.readResults(5u);
        if (!probeTicks.ok()) return {0, 0, 0, 0, 0, false};
        const double probeMs = prof.ticksToMs(probeTicks.value()[0], probeTicks.value()[4]);
        if (probeMs > 400.0) {
            return {
                prof.ticksToMs(probeTicks.value()[0], probeTicks.value()[1]),
                prof.ticksToMs(probeTicks.value()[1], probeTicks.value()[2]),
                prof.ticksToMs(probeTicks.value()[2], probeTicks.value()[3]),
                prof.ticksToMs(probeTicks.value()[3], probeTicks.value()[4]),
                probeMs, true
            };
        }
    }

    for (uint32_t i = 1u; i < warmupIters; ++i) {
        cynnl::Status recSt = cynnl::Status::success();
        if (!cynnl::vk::submitOneShot(env.ctx, env.queue, env.cmdPool, [&](VkCommandBuffer cmd) {
            recSt = sess.recordEnhance(cmd, gbuf, outBuf, ep);
        }).ok() || !recSt.ok()) return {0, 0, 0, 0, 0, false};
    }

    std::vector<double> tPyr, tPred, tTemp, tComp, tTot;
    tPyr.reserve(timedIters);
    tPred.reserve(timedIters);
    tTemp.reserve(timedIters);
    tComp.reserve(timedIters);
    tTot.reserve(timedIters);

    for (uint32_t i = 0u; i < timedIters; ++i) {
        cy3dgne::vk::VkEnhanceTimestamps ts{&prof, 0u};
        cynnl::Status recSt = cynnl::Status::success();
        if (!cynnl::vk::submitOneShot(env.ctx, env.queue, env.cmdPool, [&](VkCommandBuffer cmd) {
            prof.reset(cmd, 8u);
            recSt = sess.recordEnhance(cmd, gbuf, outBuf, ep, &ts);
        }).ok() || !recSt.ok()) return {0, 0, 0, 0, 0, false};
        auto ticksRes = prof.readResults(5u);
        if (!ticksRes.ok()) return {0, 0, 0, 0, 0, false};
        const auto& ticks = ticksRes.value();
        tPyr.push_back(prof.ticksToMs(ticks[0], ticks[1]));
        tPred.push_back(prof.ticksToMs(ticks[1], ticks[2]));
        tTemp.push_back(prof.ticksToMs(ticks[2], ticks[3]));
        tComp.push_back(prof.ticksToMs(ticks[3], ticks[4]));
        tTot.push_back(prof.ticksToMs(ticks[0], ticks[4]));
    }

    auto median = [](std::vector<double>& v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2u];
    };
    return {median(tPyr), median(tPred), median(tTemp), median(tComp), median(tTot), true};
}

void dumpVisualComparisons(const BenchVkEnv& env, int32_t gpuIdx, const std::filesystem::path& outDir) {
    std::printf("\n=== Generating Comparative Visual PPMs -> %s ===\n", outDir.string().c_str());

    // Render crisp 320x240, 256 SPP Teacher showcase frame
    cy3dgne::SceneRenderConfig sc{};
    sc.width = 320u;
    sc.height = 240u;
    sc.teacherSpp = 256u;
    sc.maxBounces = 4u;
    sc.lookStyle = cy3dgne::LookStyle::PhotorealPT;
    sc.seed = 4242ull;
    auto frame = cy3dgne::renderShowcaseScene(sc);
    std::vector<cy3dgne::SceneFrame> framesA;
    framesA.push_back(frame);

    cy3dgne::DistillConfig cfgA{};
    cfgA.backend = cy3dgne::DistillBackend::Gpu;
    cfgA.preset = cy3dgne::ModelPreset::Balanced;
    cfgA.lookStyle = cy3dgne::LookStyle::PhotorealPT;
    cfgA.width = sc.width;
    cfgA.height = sc.height;
    cfgA.trainSteps = 300u;
    cfgA.learningRate = 5e-3f;
    cfgA.gpuDeviceIndex = gpuIdx;
    cfgA.spirvDirectory = benchSpirvDirectory();
    cfgA.verbose = false;

    auto repA = cy3dgne::distillOnGpu(cfgA, &framesA).value();

    // Distill Model B: CinematicWarm
    auto framesB = framesA;
    cy3dgne::applyLookStyleToTeacher(framesB[0].teacherHDR, framesB[0].gbuffer.view(), cy3dgne::LookStyle::CinematicWarm);
    cy3dgne::DistillConfig cfgB = cfgA;
    cfgB.lookStyle = cy3dgne::LookStyle::CinematicWarm;
    cfgB.trainSteps = 220u;
    auto repB = cy3dgne::distillOnGpu(cfgB, &framesB).value();

    std::printf("  320x240 (256 SPP Teacher) Distillation Results:\n");
    std::printf("    Fast Raster    : PSNR=%5.2f dB | SSIM=%.4f | SSS=%5.2f dB | Contact=%5.2f dB | Checker=%.3f\n",
                repA.baselineRaster.psnrGlobalDb, repA.baselineRaster.ssimGlobal,
                repA.baselineRaster.psnrSssDb, repA.baselineRaster.psnrContactDb, repA.baselineRaster.checkerSharpnessRatio);
    std::printf("    Analytical     : PSNR=%5.2f dB | SSIM=%.4f | SSS=%5.2f dB | Contact=%5.2f dB | Checker=%.3f\n",
                repA.analyticalBaseline.psnrGlobalDb, repA.analyticalBaseline.ssimGlobal,
                repA.analyticalBaseline.psnrSssDb, repA.analyticalBaseline.psnrContactDb, repA.analyticalBaseline.checkerSharpnessRatio);
    std::printf("    Cy3DGNE (2x32) : PSNR=%5.2f dB | SSIM=%.4f | SSS=%5.2f dB | Contact=%5.2f dB | Checker=%.3f\n",
                repA.neuralEnhanced.psnrGlobalDb, repA.neuralEnhanced.ssimGlobal,
                repA.neuralEnhanced.psnrSssDb, repA.neuralEnhanced.psnrContactDb, repA.neuralEnhanced.checkerSharpnessRatio);

    const size_t nPix = static_cast<size_t>(sc.width) * sc.height;
    auto bCol = env.uploadVec(frame.gbuffer.baseColorHDR);
    auto bAlb = env.uploadVec(frame.gbuffer.albedoRoughness);
    auto bNrm = env.uploadVec(frame.gbuffer.normalMetallic);
    auto bDep = env.uploadVec(frame.gbuffer.depth);
    auto bMov = env.uploadVec(frame.gbuffer.motionVectors);
    auto bMat = env.uploadVec(frame.gbuffer.materialClassId);
    cy3dgne::vk::VkGbufferViews gviews{sc.width, sc.height, bCol.slice(), bAlb.slice(), bNrm.slice(), bDep.slice(), bMov.slice(), bMat.slice()};

    auto outBuf = cynnl::vk::GpuBuffer::create(
        env.ctx, nPix * sizeof(cy3dgne::Float4),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT).value();

    auto sess = benchSession(env.ctx, {sc.width, sc.height, cy3dgne::EnhancerBackend::Auto}).value();
    if (auto st = sess.loadModel(0u, env.queue, env.cmdPool, repA.model); !st.ok()) {
        std::fprintf(stderr, "loadModel(0u) failed: %s\n", st.message.c_str());
    }
    if (auto st = sess.loadModel(1u, env.queue, env.cmdPool, repB.model); !st.ok()) {
        std::fprintf(stderr, "loadModel(1u) failed: %s\n", st.message.c_str());
    }

    auto runSave = [&](const std::string& filename, const cy3dgne::EnhanceParams& ep, bool saveResViz = false) {
        cynnl::Status recSt = cynnl::Status::success();
        (void)cynnl::vk::submitOneShot(env.ctx, env.queue, env.cmdPool, [&](VkCommandBuffer cmd) {
            recSt = sess.recordEnhance(cmd, gviews, outBuf.slice(), ep);
        });
        if (!recSt.ok()) {
            std::fprintf(stderr, "  %s: recordEnhance failed: %s\n", filename.c_str(), recSt.message.c_str());
            return;
        }
        auto img = env.downloadBuf<cy3dgne::Float4>(outBuf.slice(), nPix);
        (void)cy3dgne::writeHdrPpm(outDir / filename, img, sc.width, sc.height, 1.0f);
        if (saveResViz) {
            auto res = env.downloadBuf<cy3dgne::ResidualPacket>(sess.stabilizedResidualsBuffer(), nPix);
            (void)cy3dgne::writeResidualVizPpm(outDir / "residual_viz.ppm", res, sc.width, sc.height);
        }
    };

    (void)cy3dgne::writeHdrPpm(outDir / "raster_input.ppm", frame.gbuffer.baseColorHDR, sc.width, sc.height, 1.0f);
    (void)cy3dgne::writeHdrPpm(outDir / "teacher_pt_sss.ppm", frame.teacherHDR, sc.width, sc.height, 1.0f);

    cy3dgne::EnhanceParams ep{};
    ep.temporal.enabled = false;

    ep.backend = cy3dgne::EnhancerBackend::Analytical;
    runSave("analytical.ppm", ep);

    ep.backend = cy3dgne::EnhancerBackend::Auto;
    ep.modelA = 0u; ep.modelB = 0u; ep.modelBlendAlpha = 0.0f;
    ep.structureIntensity = 1.0f; ep.toneIntensity = 1.0f;
    runSave("cy3dgne_full.ppm", ep, true);

    ep.structureIntensity = 1.0f; ep.toneIntensity = 0.0f;
    runSave("cy3dgne_structure_only.ppm", ep);

    ep.structureIntensity = 0.0f; ep.toneIntensity = 1.0f;
    runSave("cy3dgne_tone_only.ppm", ep);

    ep.structureIntensity = 1.0f; ep.toneIntensity = 1.0f;
    ep.modelA = 1u; ep.modelB = 1u;
    runSave("cy3dgne_model_b.ppm", ep);

    std::printf("  Exported 8 comparative .ppm files to %s\n", outDir.string().c_str());
}

} // namespace

int main(int argc, char** argv) {
    int32_t deviceIdx = -1;
    std::string dumpDir;
    uint32_t iters = 15u;
    bool listOnly = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--list-devices") {
            listOnly = true;
        } else if (arg == "--device" && i + 1 < argc) {
            deviceIdx = std::atoi(argv[++i]);
        } else if (arg == "--dump-images" && i + 1 < argc) {
            dumpDir = argv[++i];
        } else if (arg == "--iters" && i + 1 < argc) {
            iters = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--help" || arg == "-h") {
            std::printf("Usage: cy3dgne-bench [--list-devices] [--device <idx>] [--iters <N>] [--dump-images <dir>]\n"
                        "Env  : CYNNL_VK_VALIDATION=1, CYNNL_VK_DEVICE=<name>, CYNNL_VK_DISABLE=coopvec,coopmat,...\n");
            return 0;
        }
    }

    if (listOnly) {
        std::printf("Available Vulkan Devices:\n");
        BenchVkEnv::listDevices();
        return 0;
    }

    BenchVkEnv env{};
    if (!env.init(deviceIdx)) {
        std::fprintf(stderr, "Failed to initialize Vulkan benchmark device\n");
        return 1;
    }

    const auto& caps = env.ctx.capabilities();
    std::printf("==================================================================================\n");
    std::printf("Cy3DGNE Benchmark | GPU: %s\n", caps.deviceName.c_str());
    std::printf("Capabilities      | FP16=%d  DP4a=%d  CoopMat16=%d  CoopVec=%d (optLayout=%d)\n",
                caps.supportsFp16 ? 1 : 0, caps.supportsDp4a ? 1 : 0,
                caps.canUseCoopMat16x16x16 ? 1 : 0, caps.supportsCoopVec ? 1 : 0,
                caps.coopVecSupportsOptimalLayout ? 1 : 0);
    std::printf("==================================================================================\n");

    // Prepare 3 preset models (Tiny 2x16, Balanced 2x32, Ultra 3x64)
    auto mTiny = cy3dgne::Cy3dgneModel::createEmpty(cy3dgne::ModelPreset::Tiny, cy3dgne::LookStyle::PhotorealPT, "Tiny", 3e-3f, 1ull).value();
    auto mBal  = cy3dgne::Cy3dgneModel::createEmpty(cy3dgne::ModelPreset::Balanced, cy3dgne::LookStyle::PhotorealPT, "Balanced", 3e-3f, 2ull).value();
    auto mUlt  = cy3dgne::Cy3dgneModel::createEmpty(cy3dgne::ModelPreset::Ultra, cy3dgne::LookStyle::PhotorealPT, "Ultra", 3e-3f, 3ull).value();

    // Benchmark 1080p & 1440p
    struct ResSpec { const char* name; uint32_t w; uint32_t h; };
    const ResSpec resolutions[2] = {
        {"1080p (1920x1080)", 1920u, 1080u},
        {"1440p (2560x1440)", 2560u, 1440u}
    };

    auto sess = benchSession(env.ctx, {2560u, 1440u, cy3dgne::EnhancerBackend::Auto}).value();
    if (auto st = sess.loadModel(0u, env.queue, env.cmdPool, mTiny); !st.ok()) {
        std::fprintf(stderr, "loadModel(0u) failed: %s\n", st.message.c_str());
    }
    if (auto st = sess.loadModel(1u, env.queue, env.cmdPool, mBal); !st.ok()) {
        std::fprintf(stderr, "loadModel(1u) failed: %s\n", st.message.c_str());
    }
    if (auto st = sess.loadModel(2u, env.queue, env.cmdPool, mUlt); !st.ok()) {
        std::fprintf(stderr, "loadModel(2u) failed: %s\n", st.message.c_str());
    }

    // Synthesize a realistic 1440p G-Buffer once (reused for 1080p slice & 1440p full)
    constexpr size_t kMaxPix = 2560ull * 1440ull;
    std::vector<cy3dgne::Float4> baseC(kMaxPix, {0.35f, 0.32f, 0.28f, 1.0f});
    std::vector<cy3dgne::Float4> albR(kMaxPix, {0.72f, 0.65f, 0.58f, 0.5f});
    std::vector<cy3dgne::Float4> normM(kMaxPix, {0.0f, 0.6f, 0.8f, 0.0f});
    std::vector<float> dep(kMaxPix, 2.5f);
    std::vector<cy3dgne::Float2> mov(kMaxPix, {0.001f, -0.0005f});
    std::vector<uint32_t> mat(kMaxPix, 0u);
    for (size_t i = 0; i < kMaxPix; ++i) {
        mat[i] = static_cast<uint32_t>(i % 5u);
        dep[i] = 1.2f + 0.01f * static_cast<float>(i & 255u);
    }

    auto bCol = env.uploadVec(baseC);
    auto bAlb = env.uploadVec(albR);
    auto bNrm = env.uploadVec(normM);
    auto bDep = env.uploadVec(dep);
    auto bMov = env.uploadVec(mov);
    auto bMat = env.uploadVec(mat);
    auto outBuf = cynnl::vk::GpuBuffer::create(
        env.ctx, kMaxPix * sizeof(cy3dgne::Float4),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT).value();

    std::vector<cy3dgne::EnhancerBackend> backends;
    if (caps.supportsCoopVec) backends.push_back(cy3dgne::EnhancerBackend::GpuCoopVec);
    if (caps.canUseCoopMat16x16x16) backends.push_back(cy3dgne::EnhancerBackend::GpuCoopMat);
    if (caps.supportsDp4a) backends.push_back(cy3dgne::EnhancerBackend::GpuDp4a);
    backends.push_back(cy3dgne::EnhancerBackend::GpuFp16);

    struct PresetSpec { const char* label; uint32_t slot; };
    const PresetSpec presets[3] = {
        {"Tiny (2x16)",     0u},
        {"Balanced (2x32)", 1u},
        {"Ultra (3x64)",    2u}
    };

    for (const auto& res : resolutions) {
        const size_t pix = static_cast<size_t>(res.w) * res.h;
        cy3dgne::vk::VkGbufferViews gv{
            res.w, res.h,
            bCol.slice(0, pix * sizeof(cy3dgne::Float4)),
            bAlb.slice(0, pix * sizeof(cy3dgne::Float4)),
            bNrm.slice(0, pix * sizeof(cy3dgne::Float4)),
            bDep.slice(0, pix * sizeof(float)),
            bMov.slice(0, pix * sizeof(cy3dgne::Float2)),
            bMat.slice(0, pix * sizeof(uint32_t))
        };

        std::printf("\n--- %s (median of %u frames, ms/frame) ---\n", res.name, iters);
        std::printf("%-18s | %-11s | %7s | %8s | %8s | %7s | %8s\n",
                    "Preset", "Backend", "Pyramid", "Predict", "Temporal", "Compos", "TOTAL ms");
        std::printf("-------------------+-------------+---------+----------+----------+---------+---------\n");

        // Analytical fallback
        {
            cy3dgne::EnhanceParams ep{};
            ep.backend = cy3dgne::EnhancerBackend::Analytical;
            ep.temporal.enabled = true;
            const auto t = benchmarkConfig(env, sess, gv, outBuf.slice(0, pix * sizeof(cy3dgne::Float4)), ep, 3u, iters);
            std::printf("%-18s | %-11s | %7.3f | %8.3f | %8.3f | %7.3f | %8.3f\n",
                        "Analytical", "Analytical", t.pyrMs, t.predMs, t.tempMs, t.compMs, t.totalMs);
        }

        // Neural presets x supported backends
        double lastFp16Ms = 0.0;
        for (const auto& ps : presets) {
            for (const auto be : backends) {
                if (be == cy3dgne::EnhancerBackend::GpuFp16 && lastFp16Ms > 250.0) {
                    std::printf("%-18s | %-11s |  SKIPPED (>TDR budget on iGPU)\n",
                                ps.label, cy3dgne::backendName(be));
                    std::fflush(stdout);
                    continue;
                }
                cy3dgne::EnhanceParams ep{};
                ep.backend = be;
                ep.modelA = ps.slot;
                ep.modelB = ps.slot;
                ep.temporal.enabled = true;
                const auto t = benchmarkConfig(env, sess, gv, outBuf.slice(0, pix * sizeof(cy3dgne::Float4)), ep, 3u, iters);
                if (t.ok) {
                    if (be == cy3dgne::EnhancerBackend::GpuFp16) lastFp16Ms = t.totalMs;
                    std::printf("%-18s | %-11s | %7.3f | %8.3f | %8.3f | %7.3f | %8.3f\n",
                                ps.label, cy3dgne::backendName(be), t.pyrMs, t.predMs, t.tempMs, t.compMs, t.totalMs);
                } else {
                    std::printf("%-18s | %-11s |     ERR |      ERR |      ERR |     ERR |      ERR\n",
                                ps.label, cy3dgne::backendName(be));
                }
                std::fflush(stdout);
            }
        }
    }

    if (!dumpDir.empty()) {
        dumpVisualComparisons(env, deviceIdx, dumpDir);
    }

    if (env.host->validationEnabled()) {
        std::printf("\nVulkan validation: %u error(s), %u warning(s)\n",
                    env.host->validationErrorCount(), env.host->validationWarningCount());
        if (env.host->validationErrorCount() > 0u) return 2;
    }
    return 0;
}
