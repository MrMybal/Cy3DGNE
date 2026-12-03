// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cy3dgne/core/types.hpp"
#include "cynnl/core/network.hpp"

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace cy3dgne {

inline constexpr uint32_t kCy3dgneFormatVersion = 1u;
inline constexpr uint64_t kCy3dgneSectionAlignment = 64ull;

struct Cy3dgneFileHeader {
    char magic[8];           // "CY3DGNE\0"
    uint32_t formatVersion;  // 1
    uint32_t flags;          // Reserved bitmask
    uint32_t sectionCount;
    uint32_t headerSize;     // 64
    uint64_t totalFileSize;
    uint32_t payloadCrc32;   // CRC32 over bytes [headerSize .. totalFileSize)
    uint32_t headerCrc32;    // CRC32 over bytes [0 .. 36)
    uint8_t reserved[24];
};
static_assert(sizeof(Cy3dgneFileHeader) == 64, "Cy3dgneFileHeader must be 64 bytes");

struct Cy3dgneSectionEntry {
    char tag[4];             // FourCC: META, BNDS, METR, CNNL
    uint32_t flags;
    uint64_t offset;         // 64-byte aligned offset from start of file
    uint64_t byteSize;
    uint32_t crc32;
    uint32_t reserved;
};
static_assert(sizeof(Cy3dgneSectionEntry) == 32, "Cy3dgneSectionEntry must be 32 bytes");

// In-memory Cy3DGNE model (zero Vulkan dependency)
struct Cy3dgneModel {
    ModelPreset preset = ModelPreset::Balanced;
    LookStyle lookStyle = LookStyle::PhotorealPT;
    std::string lookName = "PhotorealPT";
    ResidualBounds bounds{};
    DistillationMetrics metrics{};
    cynnl::CpuNetwork network;

    [[nodiscard]] static Result<Cy3dgneModel> createEmpty(
        ModelPreset preset,
        LookStyle lookStyle = LookStyle::PhotorealPT,
        std::string lookNameStr = "PhotorealPT",
        float learningRate = 3e-3f,
        uint64_t seed = 42ull);

    [[nodiscard]] Status save(const std::filesystem::path& path,
                              cynnl::SaveFlags netFlags = cynnl::SaveFlags::Default) const;
    [[nodiscard]] static Result<Cy3dgneModel> load(const std::filesystem::path& path);
};

[[nodiscard]] Result<std::vector<uint8_t>> serializeModel(
    const Cy3dgneModel& model,
    cynnl::SaveFlags netFlags = cynnl::SaveFlags::Default);

[[nodiscard]] Result<Cy3dgneModel> deserializeModel(std::span<const uint8_t> bytes);

[[nodiscard]] Status saveModelToFile(
    const Cy3dgneModel& model,
    const std::filesystem::path& path,
    cynnl::SaveFlags netFlags = cynnl::SaveFlags::Default);

[[nodiscard]] Result<Cy3dgneModel> loadModelFromFile(const std::filesystem::path& path);

} // namespace cy3dgne
