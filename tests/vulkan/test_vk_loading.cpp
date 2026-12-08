// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT
//
// CyNNL 0.4 integration: two-step model loading (prepareModel / recordLoadModel), SPIR-V supplied by
// the host (SpirvLibrary, IShaderBinarySource) and depth in host units (VkGbufferViews::depthToMeters).

#include "vk_test_harness.hpp"
#include "cy3dgne/core/scene.hpp"
#include "cy3dgne/core/session_cpu.hpp"
#include "cy3dgne/vk/shader_programs.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <vector>

#ifndef CY3DGNE_TEST_SPIRV_DIR
#error "CY3DGNE_TEST_SPIRV_DIR must name the build's SPIR-V directory (tests/vulkan/CMakeLists.txt)"
#endif

namespace {

using cy3dgne::Float4;

cy3dgne::Cy3dgneModel makeModel(uint64_t seed) {
    auto m = cy3dgne::Cy3dgneModel::createEmpty(cy3dgne::ModelPreset::Balanced, cy3dgne::LookStyle::PhotorealPT,
                                                "Loading", 3e-3f, seed);
    REQUIRE(m.ok());
    return std::move(m.value());
}

// Host-visible, mapped staging buffer as an engine's upload heap would give it.
struct HostStaging {
    cynnl::vk::GpuBuffer buf;
    void* mapped = nullptr;
    const cynnl::vk::VkContext* ctx = nullptr;

    HostStaging(const cy3dgne::test::VkTestEnv& env, uint64_t bytes) : ctx(&env.ctx) {
        buf = cynnl::vk::GpuBuffer::create(env.ctx, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                  .value();
        REQUIRE(env.ctx.table().vkMapMemory(env.ctx.device(), buf.memory(), buf.memoryOffset(), bytes, 0u, &mapped) ==
                VK_SUCCESS);
    }
    ~HostStaging() {
        if (mapped) ctx->table().vkUnmapMemory(ctx->device(), buf.memory());
    }
    HostStaging(const HostStaging&) = delete;
    HostStaging& operator=(const HostStaging&) = delete;

    [[nodiscard]] cynnl::vk::StagingRange range() const { return {buf.slice(), mapped}; }
};

std::vector<Float4> enhanceOnce(const cy3dgne::test::VkTestEnv& env, cy3dgne::vk::VkEnhancerSession& sess,
                                const cy3dgne::vk::VkGbufferViews& views, const cynnl::vk::GpuBuffer& out,
                                const cy3dgne::EnhanceParams& ep, size_t nPix) {
    cynnl::Status st = cynnl::Status::success();
    REQUIRE(cynnl::vk::submitOneShot(env.ctx, env.queue, env.cmdPool, [&](VkCommandBuffer cmd) {
        st = sess.recordEnhance(cmd, views, out.slice(), ep);
    }).ok());
    REQUIRE(st.ok());
    return env.downloadBuf<Float4>(out.slice(), nPix);
}

bool sameBits(const std::vector<Float4>& a, const std::vector<Float4>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(Float4)) == 0;
}

float maxDiff(const std::vector<Float4>& a, const std::vector<Float4>& b) {
    float md = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        md = std::max({md, std::fabs(a[i].x - b[i].x), std::fabs(a[i].y - b[i].y), std::fabs(a[i].z - b[i].z),
                       std::fabs(a[i].w - b[i].w)});
    }
    return md;
}

} // namespace

TEST_CASE("Vulkan: recordLoadModel (two steps, host staging, no submission) matches loadModel") {
    const auto& env = cy3dgne::test::VkTestEnv::shared();
    REQUIRE(env.ok);

    cy3dgne::SceneRenderConfig sc{};
    sc.width = 64u;
    sc.height = 48u;
    sc.renderTeacher = false;
    auto frame = cy3dgne::renderShowcaseScene(sc);
    const size_t nPix = frame.gbuffer.view().pixelCount();
    auto upG = cy3dgne::test::UploadedGbuffer::upload(env, frame.gbuffer);
    auto out = cynnl::vk::GpuBuffer::create(env.ctx, nPix * sizeof(Float4),
                                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT).value();
    const cy3dgne::Cy3dgneModel modelA = makeModel(123ull);
    const cy3dgne::Cy3dgneModel modelB = makeModel(456ull);

    cy3dgne::vk::VkEnhancerCreateInfo ci{sc.width, sc.height, cy3dgne::EnhancerBackend::Auto};
    auto syncSess = cy3dgne::test::createSession(env, ci).value();
    REQUIRE(syncSess.loadModel(0u, env.queue, env.cmdPool, modelA).ok());

    ci.maxFramesInFlight = 2u; // frame tracking: recordLoadModel may replace a loaded slot
    auto recSess = cy3dgne::test::createSession(env, ci).value();
    recSess.beginFrame(0u);

    // Errors record nothing and keep the session usable.
    CHECK_FALSE(recSess.recordLoadModel(VK_NULL_HANDLE, 0u, modelA, {}).ok()); // not prepared
    auto bytes = recSess.prepareModel(0u, modelA);
    REQUIRE(bytes.ok());
    CHECK(bytes.value() > 0u);
    CHECK_FALSE(recSess.hasModel(0u)); // installed by recordLoadModel only
    {
        HostStaging small(env, 16u);
        cynnl::Status st = cynnl::Status::success();
        REQUIRE(cynnl::vk::submitOneShot(env.ctx, env.queue, env.cmdPool, [&](VkCommandBuffer cmd) {
            st = recSess.recordLoadModel(cmd, 0u, modelA, small.range());
        }).ok());
        CHECK_FALSE(st.ok()); // staging too small
        CHECK_FALSE(recSess.hasModel(0u));
    }

    HostStaging staging(env, bytes.value());
    {
        cynnl::Status st = cynnl::Status::success();
        REQUIRE(cynnl::vk::submitOneShot(env.ctx, env.queue, env.cmdPool, [&](VkCommandBuffer cmd) {
            st = recSess.recordLoadModel(cmd, 0u, modelA, staging.range());
        }).ok());
        REQUIRE(st.ok());
    }
    CHECK(recSess.hasModel(0u));

    cy3dgne::EnhanceParams ep{};
    ep.temporal.enabled = false;
    ep.structureIntensity = 0.85f;
    ep.toneIntensity = 0.90f;
    for (cy3dgne::EnhancerBackend be : {cy3dgne::EnhancerBackend::GpuFp16, cy3dgne::EnhancerBackend::Auto}) {
        ep.backend = be;
        const auto a = enhanceOnce(env, syncSess, upG.views(), out, ep, nPix);
        const auto b = enhanceOnce(env, recSess, upG.views(), out, ep, nPix);
        MESSAGE("recordLoadModel vs loadModel [", std::string(cy3dgne::backendName(recSess.resolveBackend(be, 0u))),
                "]: maxDiff=", maxDiff(a, b));
        CHECK(sameBits(a, b)); // same weights, same kernels
    }

    // Hot replacement in a later frame, recorded in the same command buffer as the frame that uses it.
    ep.backend = cy3dgne::EnhancerBackend::Auto;
    const auto beforeSwap = enhanceOnce(env, recSess, upG.views(), out, ep, nPix);
    recSess.beginFrame(1u);
    auto bytesB = recSess.prepareModel(0u, modelB);
    REQUIRE(bytesB.ok());
    HostStaging stagingB(env, bytesB.value());
    {
        cynnl::Status stLoad = cynnl::Status::success();
        cynnl::Status stEnh = cynnl::Status::success();
        REQUIRE(cynnl::vk::submitOneShot(env.ctx, env.queue, env.cmdPool, [&](VkCommandBuffer cmd) {
            stLoad = recSess.recordLoadModel(cmd, 0u, modelB, stagingB.range());
            if (stLoad.ok()) stEnh = recSess.recordEnhance(cmd, upG.views(), out.slice(), ep);
        }).ok());
        REQUIRE(stLoad.ok());
        REQUIRE(stEnh.ok());
    }
    const auto afterSwap = env.downloadBuf<Float4>(out.slice(), nPix);
    REQUIRE(syncSess.loadModel(0u, env.queue, env.cmdPool, modelB).ok()); // synchronous replacement
    const auto syncB = enhanceOnce(env, syncSess, upG.views(), out, ep, nPix);
    CHECK_FALSE(sameBits(beforeSwap, afterSwap));
    CHECK(sameBits(afterSwap, syncB));
    for (uint64_t f = 2u; f < 5u; ++f) {
        recSess.beginFrame(f); // releases the retired model after maxFramesInFlight frames
    }

    // Without frame tracking a loaded slot cannot be replaced without waiting: refused up front.
    auto noTrack = cy3dgne::test::createSession(env, {sc.width, sc.height}).value();
    REQUIRE(noTrack.loadModel(0u, env.queue, env.cmdPool, modelA).ok());
    CHECK_FALSE(noTrack.prepareModel(0u, modelB).ok());
    CHECK(noTrack.prepareModel(1u, modelB).ok()); // an empty slot is fine
}

TEST_CASE("Vulkan: programs from a SPIR-V directory (SpirvLibrary as IShaderBinarySource)") {
    const auto& env = cy3dgne::test::VkTestEnv::shared();
    REQUIRE(env.ok);

    const auto programs = cy3dgne::vk::spirvPrograms();
    CHECK(programs.size() == 16u);
    for (const auto& p : programs) {
        CHECK(std::string_view(p.name).starts_with("cy3dgne_"));
        CHECK(cy3dgne::vk::findSpirvProgram(p.name) == &p);
    }

    cy3dgne::vk::SpirvLibrary lib;
    auto n = lib.loadDirectory(CY3DGNE_TEST_SPIRV_DIR, /*requireAll=*/true);
    REQUIRE_MESSAGE(n.ok(), n.status().message);
    CHECK(n.value() == programs.size());
    CHECK(lib.size() == programs.size());
    CHECK_FALSE(lib.spirv("cy3dgne_composite_enhanced").empty());
    CHECK(lib.spirv("cynnl_mlp_infer").empty()); // CyNNL's programs come from CyNNL's own source
    const uint32_t notSpirv[] = {0xdeadbeefu, 0u, 0u, 0u, 0u};
    CHECK_FALSE(lib.add("cy3dgne_composite_enhanced", notSpirv).ok());
    CHECK_FALSE(lib.add("not_a_program", lib.spirv("cy3dgne_composite_enhanced")).ok());

    cy3dgne::SceneRenderConfig sc{};
    sc.width = 64u;
    sc.height = 48u;
    sc.renderTeacher = false;
    auto frame = cy3dgne::renderShowcaseScene(sc);
    const size_t nPix = frame.gbuffer.view().pixelCount();
    auto upG = cy3dgne::test::UploadedGbuffer::upload(env, frame.gbuffer);
    auto out = cynnl::vk::GpuBuffer::create(env.ctx, nPix * sizeof(Float4),
                                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT).value();
    const cy3dgne::Cy3dgneModel model = makeModel(123ull);

    cy3dgne::vk::VkEnhancerCreateInfo ci{sc.width, sc.height, cy3dgne::EnhancerBackend::Auto};
    ci.shaderSource = &lib;
    auto fromFiles = cy3dgne::vk::VkEnhancerSession::create(env.ctx, ci);
    REQUIRE_MESSAGE(fromFiles.ok(), fromFiles.status().message);
    auto sessFiles = std::move(fromFiles.value());
    lib.clear(); // only read by create(): the pipelines hold their own copy
    REQUIRE(sessFiles.loadModel(0u, env.queue, env.cmdPool, model).ok());

    cy3dgne::EnhanceParams ep{};
    ep.temporal.enabled = false;
    ep.structureIntensity = 0.85f;
    ep.toneIntensity = 0.90f;
    ep.backend = cy3dgne::EnhancerBackend::Auto;
    const auto filesOut = enhanceOnce(env, sessFiles, upG.views(), out, ep, nPix);

    if (cy3dgne::vk::hasEmbeddedSpirv()) {
        auto sessEmb = cy3dgne::vk::VkEnhancerSession::create(env.ctx, {sc.width, sc.height}).value();
        REQUIRE(sessEmb.loadModel(0u, env.queue, env.cmdPool, model).ok());
        CHECK(sessEmb.resolveBackend(ep.backend, 0u) == sessFiles.resolveBackend(ep.backend, 0u));
        CHECK(sameBits(filesOut, enhanceOnce(env, sessEmb, upG.views(), out, ep, nPix)));
        CHECK(cy3dgne::vk::embeddedSpirv("cy3dgne_composite_enhanced").size() > 5u);
    } else {
        // Built with CY3DGNE_EMBED_SPIRV=OFF: without a source, create() names the missing program.
        auto none = cy3dgne::vk::VkEnhancerSession::create(env.ctx, {sc.width, sc.height});
        CHECK_FALSE(none.ok());
        CHECK(cy3dgne::vk::embeddedSpirv("cy3dgne_composite_enhanced").empty());
    }

    // An empty source falls through to the context's source, then to the embedded copy.
    cy3dgne::vk::SpirvLibrary empty;
    ci.shaderSource = &empty;
    CHECK(cy3dgne::vk::VkEnhancerSession::create(env.ctx, ci).ok() == cy3dgne::vk::hasEmbeddedSpirv());
}

TEST_CASE("Vulkan: depth in centimetres with depthToMeters = 0.01 matches depth in meters") {
    const auto& env = cy3dgne::test::VkTestEnv::shared();
    REQUIRE(env.ok);

    cy3dgne::SceneRenderConfig sc{};
    sc.width = 64u;
    sc.height = 48u;
    sc.renderTeacher = false;
    auto frame = cy3dgne::renderShowcaseScene(sc);
    const size_t nPix = frame.gbuffer.view().pixelCount();

    cy3dgne::GbufferStorage cm = frame.gbuffer;
    for (float& d : cm.depth) d *= 100.0f;

    auto upM = cy3dgne::test::UploadedGbuffer::upload(env, frame.gbuffer);
    auto upCm = cy3dgne::test::UploadedGbuffer::upload(env, cm);
    cy3dgne::vk::VkGbufferViews viewsCm = upCm.views();
    viewsCm.depthToMeters = 0.01f;

    auto out = cynnl::vk::GpuBuffer::create(env.ctx, nPix * sizeof(Float4),
                                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT).value();
    const cy3dgne::Cy3dgneModel model = makeModel(123ull);
    auto sM = cy3dgne::test::createSession(env, {sc.width, sc.height}).value();
    auto sCm = cy3dgne::test::createSession(env, {sc.width, sc.height}).value();
    REQUIRE(sM.loadModel(0u, env.queue, env.cmdPool, model).ok());
    REQUIRE(sCm.loadModel(0u, env.queue, env.cmdPool, model).ok());

    cy3dgne::EnhanceParams ep{};
    ep.structureIntensity = 0.85f;
    ep.toneIntensity = 0.90f;
    ep.temporal.enabled = true; // second frame: history, disocclusion test on depth
    for (cy3dgne::EnhancerBackend be : {cy3dgne::EnhancerBackend::Analytical, cy3dgne::EnhancerBackend::Auto}) {
        ep.backend = be;
        sM.resetHistory();
        sCm.resetHistory();
        std::vector<Float4> a;
        std::vector<Float4> b;
        for (int f = 0; f < 2; ++f) {
            a = enhanceOnce(env, sM, upM.views(), out, ep, nPix);
            b = enhanceOnce(env, sCm, viewsCm, out, ep, nPix);
        }
        const float d = maxDiff(a, b);
        MESSAGE("depthToMeters [", std::string(cy3dgne::backendName(sM.resolveBackend(be, 0u))), "]: maxDiff=", d);
        CHECK(d < 1e-3f); // d * 100 * 0.01 differs from d by about one ulp
    }

    // Invalid factors are refused (nothing recorded).
    viewsCm.depthToMeters = 0.0f;
    cynnl::Status st = cynnl::Status::success();
    REQUIRE(cynnl::vk::submitOneShot(env.ctx, env.queue, env.cmdPool, [&](VkCommandBuffer cmd) {
        st = sCm.recordEnhance(cmd, viewsCm, out.slice(), ep);
    }).ok());
    CHECK_FALSE(st.ok());
}
