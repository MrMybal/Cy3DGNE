// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cy3dgne/core/types.hpp"
#include "cy3dgne/vk/session_vk.hpp"
#include "cy3dgne/vk/shader_programs.hpp"

#include "cynnl/vk/headless_host.hpp"

#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace cy3dgne::test {

// Shared Vulkan environment of the tests: CyNNL 0.3 HeadlessHost (cynnl::vk_headless) owns the
// instance, device, compute queue and command pool, enables what queryDeviceRequirements() reports
// and passes the enabled feature chain to the VkContext.
// Environment: CYNNL_VK_DEVICE=<name substring>, CYNNL_VK_VALIDATION=1, CYNNL_VK_DISABLE=coopvec,...
struct VkTestEnv {
    std::unique_ptr<cynnl::vk::HeadlessHost> host;
    cynnl::vk::VkContext ctx{};
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool cmdPool = VK_NULL_HANDLE;
    bool ok = false;
    std::string errorMsg;

    VkTestEnv() = default;
    ~VkTestEnv() {
        if (host && host->device() != VK_NULL_HANDLE && ctx.table().vkDeviceWaitIdle) {
            ctx.table().vkDeviceWaitIdle(host->device());
        }
    }

    VkTestEnv(const VkTestEnv&) = delete;
    VkTestEnv& operator=(const VkTestEnv&) = delete;

    static VkTestEnv& shared() {
        static VkTestEnv env;
        static bool initialized = false;
        if (!initialized) {
            env.initDefault();
            initialized = true;
        }
        return env;
    }

    void initDefault() {
        cynnl::vk::HeadlessHostOptions opt{};
        opt.readEnvironment = true;
        auto hostRes = cynnl::vk::HeadlessHost::create(opt);
        if (!hostRes.ok()) {
            errorMsg = hostRes.status().message;
            return;
        }
        host = std::move(hostRes.value());
        ctx = host->ctx();
        queue = host->queue();
        cmdPool = host->commandPool();
        ok = true;
    }

    [[nodiscard]] uint32_t validationErrors() const noexcept {
        return host ? host->validationErrorCount() : 0u;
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
        if (!data.empty()) {
            (void)stg.uploadHost(data.data(), data.size() * sizeof(T));
            (void)cynnl::vk::submitOneShot(ctx, queue, cmdPool, [&](VkCommandBuffer cmd) {
                VkBufferCopy cp{0, 0, data.size() * sizeof(T)};
                ctx.table().vkCmdCopyBuffer(cmd, stg.handle(), dev.handle(), 1u, &cp);
            });
        }
        return dev;
    }

    template <typename T>
    std::vector<T> downloadBuf(cynnl::vk::BufferSlice src, size_t count) const {
        std::vector<T> out(count);
        const VkDeviceSize bytes = count * sizeof(T);
        if (bytes == 0) return out;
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

struct UploadedGbuffer {
    uint32_t width = 0u;
    uint32_t height = 0u;
    cynnl::vk::GpuBuffer baseColor;
    cynnl::vk::GpuBuffer albedoRough;
    cynnl::vk::GpuBuffer normalMetal;
    cynnl::vk::GpuBuffer depth;
    cynnl::vk::GpuBuffer motion;
    cynnl::vk::GpuBuffer matId;

    static UploadedGbuffer upload(const VkTestEnv& env, const GbufferStorage& g) {
        UploadedGbuffer u{};
        u.width = g.width;
        u.height = g.height;
        u.baseColor = env.uploadVec(g.baseColorHDR);
        u.albedoRough = env.uploadVec(g.albedoRoughness);
        u.normalMetal = env.uploadVec(g.normalMetallic);
        u.depth = env.uploadVec(g.depth);
        u.motion = env.uploadVec(g.motionVectors);
        u.matId = env.uploadVec(g.materialClassId);
        return u;
    }

    [[nodiscard]] vk::VkGbufferViews views() const noexcept {
        return vk::VkGbufferViews{
            width, height,
            baseColor.slice(), albedoRough.slice(), normalMetal.slice(),
            depth.slice(), motion.slice(), matId.slice()
        };
    }
};

// Where the tests take Cy3DGNE's SPIR-V: the embedded copy, or (CY3DGNE_EMBED_SPIRV=OFF) the
// files the build wrote in CY3DGNE_TEST_SPIRV_DIR, loaded once.
inline const cynnl::vk::IShaderBinarySource* testShaderSource() {
    if (vk::hasEmbeddedSpirv()) return nullptr;
    static vk::SpirvLibrary lib;
    static const bool loaded = lib.loadDirectory(CY3DGNE_TEST_SPIRV_DIR, /*requireAll=*/true).ok();
    return loaded ? &lib : nullptr;
}

// The SPIR-V folder for DistillConfig::spirvDirectory (empty with embedded SPIR-V).
inline std::string testSpirvDirectory() {
    return vk::hasEmbeddedSpirv() ? std::string() : std::string(CY3DGNE_TEST_SPIRV_DIR);
}

inline Result<vk::VkEnhancerSession> createSession(const VkTestEnv& env, vk::VkEnhancerCreateInfo info) {
    if (info.shaderSource == nullptr) info.shaderSource = testShaderSource();
    return vk::VkEnhancerSession::create(env.ctx, info);
}

} // namespace cy3dgne::test
