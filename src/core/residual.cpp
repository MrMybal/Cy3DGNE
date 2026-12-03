// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT

#include "cy3dgne/core/residual.hpp"

#include <algorithm>
#include <cmath>

namespace cy3dgne {

Status validateResidualBounds(const ResidualBounds& b) noexcept {
    const float v[] = {b.cAoMin, b.cAoMax, b.maxStructDelta, b.maxBounceDelta, b.maxSssDelta, b.gToneMin, b.gToneMax};
    for (float x : v) {
        if (!std::isfinite(x)) {
            return Status::error(StatusCode::InvalidArgument, "ResidualBounds: non-finite value");
        }
    }
    if (!(b.cAoMin < 1.0f && 1.0f < b.cAoMax)) {
        return Status::error(StatusCode::InvalidArgument, "ResidualBounds: requires cAoMin < 1 < cAoMax");
    }
    if (!(b.gToneMin < 1.0f && 1.0f < b.gToneMax)) {
        return Status::error(StatusCode::InvalidArgument, "ResidualBounds: requires gToneMin < 1 < gToneMax");
    }
    if (b.maxStructDelta < 0.0f || b.maxBounceDelta < 0.0f || b.maxSssDelta < 0.0f) {
        return Status::error(StatusCode::InvalidArgument, "ResidualBounds: deltas must be >= 0");
    }
    return Status::success();
}

namespace {

[[nodiscard]] inline float safeSigmoid(float x) noexcept {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

[[nodiscard]] inline float computeAoBias(const ResidualBounds& b) noexcept {
    const float span = std::max(b.cAoMax - b.cAoMin, 1e-5f);
    const float p = std::clamp((1.0f - b.cAoMin) / span, 1e-4f, 1.0f - 1e-4f);
    return std::log(p / (1.0f - p));
}

} // namespace

cynnl::NetworkConfig makeEnhancerNetworkConfig(ModelPreset preset, float learningRate, uint64_t seed) noexcept {
    cynnl::NetworkConfig cfg{};
    cfg.encoding = cynnl::EncodingConfig::makeIdentity(kFeatureDim);

    switch (preset) {
    case ModelPreset::Tiny:
        cfg.mlp.hiddenLayers = 2u;
        cfg.mlp.hiddenWidth = 16u;
        break;
    case ModelPreset::Balanced:
        cfg.mlp.hiddenLayers = 2u;
        cfg.mlp.hiddenWidth = 32u;
        break;
    case ModelPreset::Ultra:
        cfg.mlp.hiddenLayers = 3u;
        cfg.mlp.hiddenWidth = 64u;
        break;
    }

    cfg.mlp.outputDim = kResidualDim;
    cfg.mlp.hiddenActivation = cynnl::Activation::LeakyReLU;
    cfg.mlp.leakyReluAlpha = 0.01f;
    cfg.mlp.outputActivation = cynnl::Activation::None; // Mandatory for exact pseudo-target differentiation
    cfg.mlp.useBias = true;

    cfg.loss = cynnl::LossType::L2; // Mandatory for exact pseudo-target injection t = z - (D/2)*d(NL)/dz
    cfg.optimizer.type = cynnl::OptimizerType::Adam;
    cfg.optimizer.learningRate = learningRate;
    cfg.optimizer.encodingLearningRate = learningRate;
    cfg.optimizer.beta1 = 0.9f;
    cfg.optimizer.beta2 = 0.99f;
    cfg.optimizer.epsilon = 1e-8f;
    cfg.optimizer.weightDecay = 1e-5f;
    cfg.optimizer.lossScale = 128.0f;

    cfg.ema.enabled = true;
    cfg.ema.decay = 0.985f;
    cfg.ema.biasCorrectedWarmup = true;

    cfg.qat.enabled = false;
    cfg.networkCount = 1u;
    cfg.seed = seed;
    return cfg;
}

float hdrLogCompress(float x) noexcept {
    constexpr float kInvLog17 = 1.0f / 2.833213344f; // 1 / ln(1 + 16)
    const float v = std::isfinite(x) ? std::max(x, 0.0f) : 0.0f;
    return std::log(1.0f + v) * kInvLog17;
}

float rgbLuma(float r, float g, float b) noexcept {
    return 0.2126f * r + 0.7152f * g + 0.0722f * b;
}

ResidualPacket decodeBoundedResiduals(
    const float rawZ[kResidualDim],
    uint32_t materialClassId,
    float validMask,
    const ResidualBounds& bounds) noexcept {
    if (validMask <= 0.0f) {
        return ResidualPacket::identity(0.0f);
    }

    auto finiteZ = [&](uint32_t idx) noexcept -> float {
        const float v = rawZ[idx];
        return std::isfinite(v) ? v : 0.0f;
    };

    const float aoBias = computeAoBias(bounds);
    const float cAo = bounds.cAoMin + (bounds.cAoMax - bounds.cAoMin) * safeSigmoid(finiteZ(0u) + aoBias);

    const float dSr = bounds.maxStructDelta * std::tanh(finiteZ(1u));
    const float dSg = bounds.maxStructDelta * std::tanh(finiteZ(2u));
    const float dSb = bounds.maxStructDelta * std::tanh(finiteZ(3u));

    const float dBr = bounds.maxBounceDelta * std::tanh(finiteZ(4u));
    const float dBg = bounds.maxBounceDelta * std::tanh(finiteZ(5u));
    const float dBb = bounds.maxBounceDelta * std::tanh(finiteZ(6u));

    const float sssScale = isSssMaterial(materialClassId) ? bounds.maxSssDelta : 0.0f;
    const float dSssR = sssScale * std::tanh(finiteZ(7u));
    const float dSssG = sssScale * std::tanh(finiteZ(8u));
    const float dSssB = sssScale * std::tanh(finiteZ(9u));

    const float gMid = 0.5f * (bounds.gToneMin + bounds.gToneMax);
    const float gHalf = 0.5f * (bounds.gToneMax - bounds.gToneMin);
    const float gR = gMid + gHalf * std::tanh(finiteZ(10u));
    const float gG = gMid + gHalf * std::tanh(finiteZ(11u));
    const float gB = gMid + gHalf * std::tanh(finiteZ(12u));

    ResidualPacket p{};
    p.r0 = {cAo, dSr, dSg, dSb};
    p.r1 = {dBr, dBg, dBb, gR};
    p.r2 = {dSssR, dSssG, dSssB, gG};
    p.r3 = {gB, 1.0f, 0.0f, 0.0f};
    return p;
}

ResidualPacket blendResiduals(
    const ResidualPacket& a,
    const ResidualPacket& b,
    float alpha) noexcept {
    const float t = std::clamp(alpha, 0.0f, 1.0f);
    const float omt = 1.0f - t;
    auto mix4 = [&](const Float4& u, const Float4& v) noexcept -> Float4 {
        return {
            u.x * omt + v.x * t,
            u.y * omt + v.y * t,
            u.z * omt + v.z * t,
            u.w * omt + v.w * t
        };
    };
    ResidualPacket out{};
    out.r0 = mix4(a.r0, b.r0);
    out.r1 = mix4(a.r1, b.r1);
    out.r2 = mix4(a.r2, b.r2);
    out.r3 = mix4(a.r3, b.r3);
    out.r3.y = a.r3.y; // Preserve geometry valid mask
    return out;
}

Float4 composeEnhancedPixel(
    const Float4& baseColorHDR,
    const Float4& albedoRoughness,
    const ResidualPacket& res,
    float structureIntensity,
    float toneIntensity) noexcept {
    // Guaranteed Property #1: exact bit-for-bit passthrough at (s == 0, tau == 0)
    if (structureIntensity == 0.0f && toneIntensity == 0.0f) {
        return baseColorHDR;
    }

    if (res.r3.y <= 0.0f || baseColorHDR.w <= 0.0f) {
        return baseColorHDR;
    }

    const float s = std::clamp(structureIntensity, 0.0f, 1.0f);
    const float tau = std::clamp(toneIntensity, 0.0f, 1.0f);

    const float aoMul = 1.0f + (res.r0.x - 1.0f) * s;
    const float gtR = 1.0f + (res.r1.w - 1.0f) * tau;
    const float gtG = 1.0f + (res.r2.w - 1.0f) * tau;
    const float gtB = 1.0f + (res.r3.x - 1.0f) * tau;

    const float outR = baseColorHDR.x * aoMul * gtR + s * res.r0.y +
                       tau * (albedoRoughness.x * res.r1.x + res.r2.x);
    const float outG = baseColorHDR.y * aoMul * gtG + s * res.r0.z +
                       tau * (albedoRoughness.y * res.r1.y + res.r2.y);
    const float outB = baseColorHDR.z * aoMul * gtB + s * res.r0.w +
                       tau * (albedoRoughness.z * res.r1.z + res.r2.z);

    return {outR, outG, outB, baseColorHDR.w};
}

void composeEnhancedImage(
    const GbufferView& gbuf,
    std::span<const ResidualPacket> residuals,
    std::span<Float4> outputHDR,
    float structureIntensity,
    float toneIntensity) {
    const uint32_t count = static_cast<uint32_t>(gbuf.pixelCount());
    cynnl::parallelFor(count, [&](uint32_t begin, uint32_t end, uint32_t) {
        for (uint32_t i = begin; i < end; ++i) {
            outputHDR[i] = composeEnhancedPixel(
                gbuf.baseColorHDR[i],
                gbuf.albedoRoughness[i],
                residuals[i],
                structureIntensity,
                toneIntensity);
        }
    }, 2048u);
}

ResidualPacket computeAnalyticalResiduals(
    const float features[kFeatureDim],
    const Float4& baseColorHDR,
    const Float4& albedoRoughness,
    const Float4& normalMetallic,
    uint32_t materialClassId,
    const ResidualBounds& bounds) noexcept {
    if (baseColorHDR.w <= 0.0f) {
        return ResidualPacket::identity(0.0f);
    }

    // 1. Contact Shadows / Micro-AO from multi-scale positive cavity & normal crease variance
    const float cav0 = std::max(features[20], 0.0f);
    const float cav1 = std::max(features[24], 0.0f);
    const float cav2 = std::max(features[33], 0.0f);
    const float nvar0 = features[19];
    const float nvar1 = features[26];
    const float nvar2 = features[35];

    const float occ = std::clamp(
        0.50f * cav0 + 0.45f * cav1 + 0.35f * cav2 +
        0.30f * nvar0 + 0.25f * nvar1 + 0.20f * nvar2,
        0.0f, 0.75f);
    const float cAo = std::clamp(1.0f - 0.65f * occ, bounds.cAoMin, bounds.cAoMax);

    // 2. Micro-contrast & grazing sheen (Fabric sheen / Metal edge glint)
    float dSr = 0.0f, dSg = 0.0f, dSb = 0.0f;
    const float nz = std::clamp(std::fabs(normalMetallic.z), 0.0f, 1.0f);
    const float fresnel = (1.0f - nz) * (1.0f - nz) * (1.0f - nz);
    const float lum = rgbLuma(baseColorHDR.x, baseColorHDR.y, baseColorHDR.z);

    if (materialClassId == static_cast<uint32_t>(MaterialClass::Fabric)) {
        const float sheen = 0.14f * fresnel * (0.25f + lum);
        dSr = sheen * (0.5f + 0.5f * albedoRoughness.x);
        dSg = sheen * (0.5f + 0.5f * albedoRoughness.y);
        dSb = sheen * (0.5f + 0.5f * albedoRoughness.z);
    } else if (materialClassId == static_cast<uint32_t>(MaterialClass::Metal)) {
        const float specBoost = 0.12f * (1.0f - albedoRoughness.w) * (0.3f * fresnel + 0.5f * nvar0);
        dSr = specBoost * albedoRoughness.x;
        dSg = specBoost * albedoRoughness.y;
        dSb = specBoost * albedoRoughness.z;
    }
    dSr = std::clamp(dSr, -bounds.maxStructDelta, bounds.maxStructDelta);
    dSg = std::clamp(dSg, -bounds.maxStructDelta, bounds.maxStructDelta);
    dSb = std::clamp(dSb, -bounds.maxStructDelta, bounds.maxStructDelta);

    // 3. Indirect Bounce approximation from normal-biased 8x & 4x pyramid mean color
    constexpr float kLog17 = 2.833213344f;
    auto expDecode = [](float v) noexcept -> float {
        return std::max(std::exp(std::clamp(v, 0.0f, 2.0f) * kLog17) - 1.0f, 0.0f);
    };
    const float p2r = expDecode(features[30]), p2g = expDecode(features[31]), p2b = expDecode(features[32]);
    const float p3r = expDecode(features[39]), p3g = expDecode(features[40]), p3b = expDecode(features[41]);
    const float diffuseScale = (1.0f - normalMetallic.w) * 0.20f;
    const float dBr = std::clamp((0.35f * p2r + 0.65f * p3r) * diffuseScale, -bounds.maxBounceDelta, bounds.maxBounceDelta);
    const float dBg = std::clamp((0.35f * p2g + 0.65f * p3g) * diffuseScale, -bounds.maxBounceDelta, bounds.maxBounceDelta);
    const float dBb = std::clamp((0.35f * p2b + 0.65f * p3b) * diffuseScale, -bounds.maxBounceDelta, bounds.maxBounceDelta);

    // 4. Analytical Subsurface Scattering (active ONLY on Skin / Foliage)
    float dSssR = 0.0f, dSssG = 0.0f, dSssB = 0.0f;
    if (isSssMaterial(materialClassId)) {
        const float s2r = expDecode(features[36]), s2g = expDecode(features[37]), s2b = expDecode(features[38]);
        const float s3r = expDecode(features[45]), s3g = expDecode(features[46]), s3b = expDecode(features[47]);
        const float sssR = 0.45f * s2r + 0.55f * s3r;
        const float sssG = 0.45f * s2g + 0.55f * s3g;
        const float sssB = 0.45f * s2b + 0.55f * s3b;
        const float wrap = std::clamp(0.45f + 0.55f * (1.0f - nz), 0.0f, 1.0f);
        if (materialClassId == static_cast<uint32_t>(MaterialClass::Skin)) {
            dSssR = 0.34f * wrap * std::max(sssR - 0.35f * baseColorHDR.x, 0.0f);
            dSssG = 0.14f * wrap * std::max(sssG - 0.35f * baseColorHDR.y, 0.0f);
            dSssB = 0.07f * wrap * std::max(sssB - 0.35f * baseColorHDR.z, 0.0f);
        } else {
            dSssR = 0.18f * wrap * std::max(sssR - 0.30f * baseColorHDR.x, 0.0f);
            dSssG = 0.32f * wrap * std::max(sssG - 0.30f * baseColorHDR.y, 0.0f);
            dSssB = 0.08f * wrap * std::max(sssB - 0.30f * baseColorHDR.z, 0.0f);
        }
        dSssR = std::clamp(dSssR, -bounds.maxSssDelta, bounds.maxSssDelta);
        dSssG = std::clamp(dSssG, -bounds.maxSssDelta, bounds.maxSssDelta);
        dSssB = std::clamp(dSssB, -bounds.maxSssDelta, bounds.maxSssDelta);
    }

    // 5. Gentle contextual tonal harmony
    const float lumDelta = std::tanh((features[3] - 0.35f) * 1.5f);
    const float gTone = std::clamp(1.0f + 0.05f * lumDelta, bounds.gToneMin, bounds.gToneMax);

    ResidualPacket p{};
    p.r0 = {cAo, dSr, dSg, dSb};
    p.r1 = {dBr, dBg, dBb, gTone};
    p.r2 = {dSssR, dSssG, dSssB, gTone};
    p.r3 = {gTone, 1.0f, 0.0f, 0.0f};
    return p;
}

} // namespace cy3dgne
