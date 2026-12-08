// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT

// Where cy3dgne_vk's compute programs come from (same scheme as CyNNL 0.4, cynnl/vk/shader_source.hpp).
//
// Every program is compiled to SPIR-V at build time (slangc, src/vk/programs.inc); nothing is compiled
// at run time. By default the SPIR-V is embedded in the library (CY3DGNE_EMBED_SPIRV=ON). A host that
// compiles the programs itself (an engine with its own shader build) or ships them as files gives them
// through an IShaderBinarySource, looked up in this order when the session is created:
//   1. VkEnhancerCreateInfo::shaderSource,
//   2. the context's ExternalVkContext::shaderSource (one host source can serve CyNNL's programs and
//      Cy3DGNE's: every Cy3DGNE name starts with "cy3dgne_"),
//   3. the embedded SPIR-V.
// A missing required program makes VkEnhancerSession::create fail; a missing optional one (DP4a,
// CoopMat, CoopVec kernels) disables that backend.
//
//     cy3dgne::vk::SpirvLibrary spirv;
//     if (auto n = spirv.loadDirectory("Shaders/Cy3DGNE", /*requireAll=*/true); !n.ok()) { ... }
//     cy3dgne::vk::VkEnhancerCreateInfo info{};
//     info.shaderSource = &spirv;   // must outlive VkEnhancerSession::create (programs are copied
//                                   // into pipelines there)

#pragma once

#include "cy3dgne/core/types.hpp"
#include "cynnl/vk/shader_source.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string_view>

namespace cy3dgne::vk {

// Every program cy3dgne_vk may load, in the order of src/vk/programs.inc (CyNNL's record type:
// name, source in shaders/kernels/, entry point, profile, capabilities, defines).
[[nodiscard]] std::span<const cynnl::vk::SpirvProgramInfo> spirvPrograms() noexcept;
[[nodiscard]] const cynnl::vk::SpirvProgramInfo* findSpirvProgram(std::string_view name) noexcept;

// True when this build of cy3dgne_vk embeds the SPIR-V of every program.
[[nodiscard]] bool hasEmbeddedSpirv() noexcept;
// The embedded SPIR-V of a program; empty when it is unknown or nothing is embedded.
[[nodiscard]] std::span<const uint32_t> embeddedSpirv(std::string_view name) noexcept;

// An IShaderBinarySource that owns copies of Cy3DGNE's programs (memory or files).
class SpirvLibrary final : public cynnl::vk::IShaderBinarySource {
public:
    SpirvLibrary();
    ~SpirvLibrary() override;
    SpirvLibrary(SpirvLibrary&&) noexcept;
    SpirvLibrary& operator=(SpirvLibrary&&) noexcept;
    SpirvLibrary(const SpirvLibrary&) = delete;
    SpirvLibrary& operator=(const SpirvLibrary&) = delete;

    // Copies a program (replaces one of the same name). The name must be one of spirvPrograms().
    Status add(std::string_view name, std::span<const uint32_t> words);
    // Same, from the bytes of a .spv file (size a multiple of 4, host byte order).
    Status addBytes(std::string_view name, std::span<const std::byte> bytes);
    // Reads <directory>/<name>.spv for every program of spirvPrograms(); returns how many were read.
    // requireAll: a missing file is an error (nothing is kept from this call then).
    Result<uint32_t> loadDirectory(const std::filesystem::path& directory, bool requireAll = false);

    [[nodiscard]] std::span<const uint32_t> spirv(std::string_view name) const override;
    [[nodiscard]] uint32_t size() const noexcept;
    void clear() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cy3dgne::vk
