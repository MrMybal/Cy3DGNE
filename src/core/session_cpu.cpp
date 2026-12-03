// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT

#include "cy3dgne/core/session_cpu.hpp"
#include "cy3dgne/core/residual.hpp"

#include <algorithm>

namespace cy3dgne {

Status CpuEnhancerSession::setModel(uint32_t slot, Cy3dgneModel model) {
    if (slot >= kMaxModelSlots) {
        return Status::error(StatusCode::OutOfRange, "Model slot exceeds kMaxModelSlots");
    }
    if (model.network.inputDim() != kFeatureDim || model.network.outputDim() != kResidualDim) {
        return Status::error(StatusCode::InvalidArgument,
                             "Model CyNNL dimensions do not match Cy3DGNE (48 -> 13)");
    }
    if (auto st = validateResidualBounds(model.bounds); !st.ok()) return st;
    models_[slot] = std::move(model);
    return Status::success();
}

std::optional<Cy3dgneModel> CpuEnhancerSession::takeModel(uint32_t slot) {
    if (slot >= kMaxModelSlots || !models_[slot].has_value()) {
        return std::nullopt;
    }
    std::optional<Cy3dgneModel> out = std::move(models_[slot]);
    models_[slot].reset();
    return out;
}

bool CpuEnhancerSession::hasModel(uint32_t slot) const noexcept {
    return slot < kMaxModelSlots && models_[slot].has_value();
}

const Cy3dgneModel* CpuEnhancerSession::model(uint32_t slot) const noexcept {
    return hasModel(slot) ? &(*models_[slot]) : nullptr;
}

Status CpuEnhancerSession::enhance(
    const GbufferView& gbuf,
    std::span<Float4> outputHDR,
    const EnhanceParams& params,
    cynnl::CpuPrecisionMode cpuPrecision) {
    if (!gbuf.valid()) {
        return Status::error(StatusCode::InvalidArgument, "Invalid GbufferView");
    }
    const size_t pixelCount = gbuf.pixelCount();
    if (outputHDR.size() != pixelCount) {
        return Status::error(StatusCode::InvalidArgument, "outputHDR size mismatch");
    }

    // Fast guaranteed exact bit-for-bit passthrough when both artist intensities are 0
    if (params.structureIntensity == 0.0f && params.toneIntensity == 0.0f) {
        std::copy(gbuf.baseColorHDR.begin(), gbuf.baseColorHDR.end(), outputHDR.begin());
        // The history is not updated by this shortcut: drop it, so that re-enabling the effect does
        // not reproject residuals that are several frames old with a single-frame motion vector.
        history_.reset();
        return Status::success();
    }

    // 1. Build 4-level 3D-aware spatial pyramid (1x, 2x, 4x, 8x)
    buildGbufferPyramidCpu(gbuf, pyramid_);

    rawResiduals_.resize(pixelCount);
    stabResiduals_.resize(pixelCount);
    const uint32_t w = gbuf.width;
    const uint32_t nPixels = static_cast<uint32_t>(pixelCount);

    // 2 + 3. 48-D features and bounded residuals. Features are never materialised for the whole
    // image (~400 MB at 1080p): the analytical path extracts them per pixel, the neural path per
    // chunk of kFeatureChunk pixels (~6 MB of features).
    if (params.backend == EnhancerBackend::Analytical) {
        cynnl::parallelFor(nPixels, [&](uint32_t begin, uint32_t end, uint32_t) {
            float feat[kFeatureDim];
            for (uint32_t i = begin; i < end; ++i) {
                extractPixelFeaturesCpu(gbuf, pyramid_, i % w, i / w, feat);
                rawResiduals_[i] = computeAnalyticalResiduals(
                    feat,
                    gbuf.baseColorHDR[i],
                    gbuf.albedoRoughness[i],
                    gbuf.normalMetallic[i],
                    gbuf.materialClassId[i],
                    analyticalBounds_);
            }
        }, 1024u);
    } else {
        const float blendAlpha = std::clamp(params.modelBlendAlpha, 0.0f, 1.0f);
        const bool evalA = (blendAlpha < 1.0f) || (params.modelA == params.modelB);
        const bool evalB = (blendAlpha > 0.0f) && (params.modelA != params.modelB);

        const Cy3dgneModel* mA = evalA ? model(params.modelA) : nullptr;
        const Cy3dgneModel* mB = evalB ? model(params.modelB) : nullptr;
        if (evalA && !mA) {
            return Status::error(StatusCode::InvalidArgument, "Model A slot is not loaded");
        }
        if (evalB && !mB) {
            return Status::error(StatusCode::InvalidArgument, "Model B slot is not loaded");
        }

        constexpr uint32_t kFeatureChunk = 32768u;
        const uint32_t chunkCap = std::min(nPixels, kFeatureChunk);
        features_.resize(static_cast<size_t>(chunkCap) * kFeatureDim);
        if (evalA) rawOutA_.resize(static_cast<size_t>(chunkCap) * kResidualDim);
        if (evalB) rawOutB_.resize(static_cast<size_t>(chunkCap) * kResidualDim);

        for (uint32_t c0 = 0u; c0 < nPixels; c0 += kFeatureChunk) {
            const uint32_t cn = std::min(kFeatureChunk, nPixels - c0);
            const std::span<float> feats(features_.data(), static_cast<size_t>(cn) * kFeatureDim);
            cynnl::parallelFor(cn, [&](uint32_t begin, uint32_t end, uint32_t) {
                for (uint32_t j = begin; j < end; ++j) {
                    const uint32_t i = c0 + j;
                    extractPixelFeaturesCpu(gbuf, pyramid_, i % w, i / w,
                                            feats.data() + static_cast<size_t>(j) * kFeatureDim);
                }
            }, 1024u);

            const std::span<float> outA(rawOutA_.data(), evalA ? static_cast<size_t>(cn) * kResidualDim : 0u);
            const std::span<float> outB(rawOutB_.data(), evalB ? static_cast<size_t>(cn) * kResidualDim : 0u);
            if (evalA) mA->network.infer(feats, outA, cn, params.useEmaWeights, cpuPrecision, 0u);
            if (evalB) mB->network.infer(feats, outB, cn, params.useEmaWeights, cpuPrecision, 0u);

            cynnl::parallelFor(cn, [&](uint32_t begin, uint32_t end, uint32_t) {
                for (uint32_t j = begin; j < end; ++j) {
                    const uint32_t i = c0 + j;
                    const uint32_t matId = gbuf.materialClassId[i];
                    const float validM = gbuf.baseColorHDR[i].w;
                    const size_t o = static_cast<size_t>(j) * kResidualDim;
                    if (evalA && evalB) {
                        const ResidualPacket pA = decodeBoundedResiduals(outA.data() + o, matId, validM, mA->bounds);
                        const ResidualPacket pB = decodeBoundedResiduals(outB.data() + o, matId, validM, mB->bounds);
                        rawResiduals_[i] = blendResiduals(pA, pB, blendAlpha);
                    } else if (evalA) {
                        rawResiduals_[i] = decodeBoundedResiduals(outA.data() + o, matId, validM, mA->bounds);
                    } else {
                        rawResiduals_[i] = decodeBoundedResiduals(outB.data() + o, matId, validM, mB->bounds);
                    }
                }
            }, 1024u);
        }
    }

    // 4. Temporal stabilization of residuals ONLY (never blurs baseColorHDR)
    temporalStabilizeResidualsCpu(gbuf, rawResiduals_, history_, stabResiduals_, params.temporal);
    updateTemporalHistoryCpu(gbuf, stabResiduals_, history_);

    // 5. Exact deterministic composition
    composeEnhancedImage(gbuf, stabResiduals_, outputHDR, params.structureIntensity, params.toneIntensity);
    return Status::success();
}

} // namespace cy3dgne
