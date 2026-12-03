// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT

#include "cy3dgne/core/model.hpp"
#include "cy3dgne/core/residual.hpp"
#include "cynnl/core/serializer.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <fstream>
#include <system_error>

namespace cy3dgne {

// The .cy3dgne format stores its header, section table and META/BNDS/METR payloads as raw
// little-endian structs (as CyNNL's own format). Refuse to build on a big-endian target rather
// than reading or writing byte-swapped models.
static_assert(std::endian::native == std::endian::little,
              ".cy3dgne serialization requires a little-endian target");

namespace {

constexpr char kMagic[8] = {'C', 'Y', '3', 'D', 'G', 'N', 'E', '\0'};

struct MetaPayload {
    uint32_t preset = 1u;
    uint32_t lookStyle = 0u;
    uint32_t featureDim = kFeatureDim;
    uint32_t residualDim = kResidualDim;
    char lookName[64]{};
};
static_assert(sizeof(MetaPayload) == 80);

void appendAligned(std::vector<uint8_t>& buf, std::span<const uint8_t> data,
                   uint64_t& outOffset, uint64_t& outSize, uint32_t& outCrc) {
    const uint64_t aligned = cynnl::alignUp64(buf.size(), kCy3dgneSectionAlignment);
    buf.resize(static_cast<size_t>(aligned), 0u);
    outOffset = aligned;
    outSize = data.size();
    outCrc = cynnl::crc32(data);
    buf.insert(buf.end(), data.begin(), data.end());
}

} // namespace

Result<Cy3dgneModel> Cy3dgneModel::createEmpty(
    ModelPreset preset,
    LookStyle lookStyle,
    std::string lookNameStr,
    float learningRate,
    uint64_t seed) {
    const cynnl::NetworkConfig netCfg = makeEnhancerNetworkConfig(preset, learningRate, seed);
    auto netRes = cynnl::CpuNetwork::create(netCfg);
    if (!netRes.ok()) {
        return netRes.status();
    }

    Cy3dgneModel m{};
    m.preset = preset;
    m.lookStyle = lookStyle;
    m.lookName = std::move(lookNameStr);
    m.bounds = ResidualBounds{};
    m.metrics = DistillationMetrics{};
    m.network = std::move(netRes.value());
    return m;
}

Status Cy3dgneModel::save(const std::filesystem::path& path, cynnl::SaveFlags netFlags) const {
    return saveModelToFile(*this, path, netFlags);
}

Result<Cy3dgneModel> Cy3dgneModel::load(const std::filesystem::path& path) {
    return loadModelFromFile(path);
}

Result<std::vector<uint8_t>> serializeModel(const Cy3dgneModel& model, cynnl::SaveFlags netFlags) {
    auto netBytesRes = cynnl::serializeNetwork(model.network, netFlags);
    if (!netBytesRes.ok()) {
        return netBytesRes.status();
    }
    const auto& netBytes = netBytesRes.value();

    MetaPayload meta{};
    meta.preset = static_cast<uint32_t>(model.preset);
    meta.lookStyle = static_cast<uint32_t>(model.lookStyle);
    meta.featureDim = kFeatureDim;
    meta.residualDim = kResidualDim;
    const size_t copyLen = std::min(model.lookName.size(), sizeof(meta.lookName) - 1u);
    std::memcpy(meta.lookName, model.lookName.data(), copyLen);
    meta.lookName[copyLen] = '\0';

    constexpr uint32_t kSectionCount = 4u;
    std::vector<uint8_t> out;
    out.resize(sizeof(Cy3dgneFileHeader) + kSectionCount * sizeof(Cy3dgneSectionEntry), 0u);

    std::array<Cy3dgneSectionEntry, kSectionCount> sections{};
    auto writeSec = [&](uint32_t idx, const char tag[4], const void* ptr, size_t len) {
        std::memcpy(sections[idx].tag, tag, 4);
        sections[idx].flags = 0u;
        sections[idx].reserved = 0u;
        appendAligned(out, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(ptr), len),
                      sections[idx].offset, sections[idx].byteSize, sections[idx].crc32);
    };

    writeSec(0u, "META", &meta, sizeof(meta));
    writeSec(1u, "BNDS", &model.bounds, sizeof(model.bounds));
    writeSec(2u, "METR", &model.metrics, sizeof(model.metrics));
    writeSec(3u, "CNNL", netBytes.data(), netBytes.size());

    // Write section table right after header
    std::memcpy(out.data() + sizeof(Cy3dgneFileHeader), sections.data(),
                sections.size() * sizeof(Cy3dgneSectionEntry));

    Cy3dgneFileHeader hdr{};
    std::memcpy(hdr.magic, kMagic, 8);
    hdr.formatVersion = kCy3dgneFormatVersion;
    hdr.flags = static_cast<uint32_t>(netFlags);
    hdr.sectionCount = kSectionCount;
    hdr.headerSize = sizeof(Cy3dgneFileHeader);
    hdr.totalFileSize = out.size();
    hdr.payloadCrc32 = cynnl::crc32(std::span<const uint8_t>(
        out.data() + sizeof(Cy3dgneFileHeader), out.size() - sizeof(Cy3dgneFileHeader)));
    hdr.headerCrc32 = cynnl::crc32(std::span<const uint8_t>(
        reinterpret_cast<const uint8_t*>(&hdr), 36u));

    std::memcpy(out.data(), &hdr, sizeof(hdr));
    return out;
}

Result<Cy3dgneModel> deserializeModel(std::span<const uint8_t> bytes) {
    if (bytes.size() < sizeof(Cy3dgneFileHeader)) {
        return Status::error(StatusCode::InvalidFormat, "Cy3DGNE file too small for header");
    }

    Cy3dgneFileHeader hdr{};
    std::memcpy(&hdr, bytes.data(), sizeof(hdr));
    if (std::memcmp(hdr.magic, kMagic, 8) != 0) {
        return Status::error(StatusCode::InvalidFormat, "Invalid Cy3DGNE file magic");
    }
    if (hdr.formatVersion != kCy3dgneFormatVersion) {
        return Status::error(StatusCode::Unsupported, "Unsupported Cy3DGNE format version");
    }
    if (hdr.headerSize != sizeof(Cy3dgneFileHeader)) {
        return Status::error(StatusCode::InvalidFormat, "Unexpected Cy3DGNE headerSize");
    }
    if (hdr.totalFileSize != bytes.size()) {
        return Status::error(StatusCode::InvalidFormat, "Cy3DGNE file size mismatch");
    }

    const uint32_t expectedHdrCrc = cynnl::crc32(std::span<const uint8_t>(bytes.data(), 36u));
    if (hdr.headerCrc32 != expectedHdrCrc) {
        return Status::error(StatusCode::ChecksumMismatch, "Cy3DGNE header CRC32 mismatch");
    }

    const uint32_t expectedPayloadCrc = cynnl::crc32(bytes.subspan(hdr.headerSize));
    if (hdr.payloadCrc32 != expectedPayloadCrc) {
        return Status::error(StatusCode::ChecksumMismatch, "Cy3DGNE payload CRC32 mismatch");
    }

    const uint64_t tableBytes = static_cast<uint64_t>(hdr.sectionCount) * sizeof(Cy3dgneSectionEntry);
    if (hdr.headerSize + tableBytes > bytes.size()) {
        return Status::error(StatusCode::InvalidFormat, "Cy3DGNE section table out of bounds");
    }

    bool hasMeta = false, hasBnds = false, hasMetr = false, hasCnnl = false;
    MetaPayload meta{};
    ResidualBounds bounds{};
    DistillationMetrics metrics{};
    std::span<const uint8_t> cnnlSpan{};

    for (uint32_t i = 0u; i < hdr.sectionCount; ++i) {
        Cy3dgneSectionEntry sec{};
        std::memcpy(&sec, bytes.data() + hdr.headerSize + static_cast<size_t>(i) * sizeof(sec), sizeof(sec));
        if (sec.offset > bytes.size() || sec.byteSize > bytes.size() - sec.offset) {
            return Status::error(StatusCode::InvalidFormat, "Cy3DGNE section payload out of bounds");
        }
        const auto payload = bytes.subspan(static_cast<size_t>(sec.offset), static_cast<size_t>(sec.byteSize));
        if (cynnl::crc32(payload) != sec.crc32) {
            return Status::error(StatusCode::ChecksumMismatch, "Cy3DGNE section CRC32 mismatch");
        }

        if (std::memcmp(sec.tag, "META", 4) == 0 && sec.byteSize == sizeof(MetaPayload)) {
            std::memcpy(&meta, payload.data(), sizeof(meta));
            hasMeta = true;
        } else if (std::memcmp(sec.tag, "BNDS", 4) == 0 && sec.byteSize == sizeof(ResidualBounds)) {
            std::memcpy(&bounds, payload.data(), sizeof(bounds));
            hasBnds = true;
        } else if (std::memcmp(sec.tag, "METR", 4) == 0 && sec.byteSize == sizeof(DistillationMetrics)) {
            std::memcpy(&metrics, payload.data(), sizeof(metrics));
            hasMetr = true;
        } else if (std::memcmp(sec.tag, "CNNL", 4) == 0) {
            cnnlSpan = payload;
            hasCnnl = true;
        }
    }

    if (!hasMeta || !hasBnds || !hasMetr || !hasCnnl) {
        return Status::error(StatusCode::InvalidFormat, "Cy3DGNE file missing required sections");
    }
    if (meta.featureDim != kFeatureDim || meta.residualDim != kResidualDim) {
        return Status::error(StatusCode::InvalidFormat, "Cy3DGNE feature/residual dimension mismatch");
    }
    if (meta.preset > static_cast<uint32_t>(ModelPreset::Ultra)) {
        return Status::error(StatusCode::InvalidFormat, "Cy3DGNE file: unknown model preset");
    }
    if (meta.lookStyle > static_cast<uint32_t>(LookStyle::MoodyNoir)) {
        return Status::error(StatusCode::InvalidFormat, "Cy3DGNE file: unknown look style");
    }
    if (auto st = validateResidualBounds(bounds); !st.ok()) {
        return Status::error(StatusCode::InvalidFormat, "Cy3DGNE file: " + st.message);
    }

    auto netRes = cynnl::deserializeNetwork(cnnlSpan);
    if (!netRes.ok()) {
        return netRes.status();
    }
    if (netRes.value().inputDim() != kFeatureDim || netRes.value().outputDim() != kResidualDim) {
        return Status::error(StatusCode::InvalidFormat, "Cy3DGNE file: CyNNL network is not 48 -> 13");
    }

    Cy3dgneModel model{};
    model.preset = static_cast<ModelPreset>(meta.preset);
    model.lookStyle = static_cast<LookStyle>(meta.lookStyle);
    meta.lookName[sizeof(meta.lookName) - 1u] = '\0';
    model.lookName = meta.lookName;
    model.bounds = bounds;
    model.metrics = metrics;
    model.network = std::move(netRes.value());
    return model;
}

Status saveModelToFile(const Cy3dgneModel& model, const std::filesystem::path& path, cynnl::SaveFlags netFlags) {
    auto bytesRes = serializeModel(model, netFlags);
    if (!bytesRes.ok()) {
        return bytesRes.status();
    }
    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    // Atomic save: write a sibling temporary file, then rename it over the destination, so that a
    // crash or a full disk never leaves a truncated model behind.
    std::filesystem::path tmp = path;
    tmp += ".tmp";
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            return Status::error(StatusCode::IoError, "Failed to open Cy3DGNE temporary file: " + tmp.string());
        }
        const auto& data = bytesRes.value();
        ofs.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
        ofs.flush();
        if (!ofs) {
            ofs.close();
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
            return Status::error(StatusCode::IoError, "Failed to write Cy3DGNE temporary file: " + tmp.string());
        }
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec); // replaces an existing destination (MoveFileEx / rename(2))
    if (ec) {
        std::error_code ec2;
        std::filesystem::remove(tmp, ec2);
        return Status::error(StatusCode::IoError,
                             "Failed to move Cy3DGNE file into place: " + path.string() + " (" + ec.message() + ")");
    }
    return Status::success();
}

Result<Cy3dgneModel> loadModelFromFile(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        return Status::error(StatusCode::IoError, "Failed to open Cy3DGNE file: " + path.string());
    }
    const auto sz = ifs.tellg();
    if (sz <= 0) {
        return Status::error(StatusCode::InvalidFormat, "Empty Cy3DGNE file: " + path.string());
    }
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    ifs.read(reinterpret_cast<char*>(buf.data()), sz);
    if (!ifs) {
        return Status::error(StatusCode::IoError, "Failed to read Cy3DGNE file: " + path.string());
    }
    return deserializeModel(buf);
}

} // namespace cy3dgne
