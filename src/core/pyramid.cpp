// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT

#include "cy3dgne/core/pyramid.hpp"
#include "cy3dgne/core/residual.hpp"

#include <algorithm>
#include <cmath>

namespace cy3dgne {

namespace {

[[nodiscard]] inline uint32_t clampCoord(int32_t v, uint32_t maxDim) noexcept {
    return static_cast<uint32_t>(std::clamp(v, 0, static_cast<int32_t>(maxDim) - 1));
}

[[nodiscard]] inline PyramidTexel lerpTexel(const PyramidTexel& a, const PyramidTexel& b, float t) noexcept {
    const float omt = 1.0f - t;
    auto m4 = [&](const Float4& u, const Float4& v) noexcept -> Float4 {
        return {u.x * omt + v.x * t, u.y * omt + v.y * t, u.z * omt + v.z * t, u.w * omt + v.w * t};
    };
    return {
        m4(a.meanColorDepth, b.meanColorDepth),
        m4(a.sssColorWeight, b.sssColorWeight),
        m4(a.meanNormalGrad, b.meanNormalGrad)
    };
}

// Deterministic manual bilinear fetch (matches GPU Slang shader identically)
[[nodiscard]] PyramidTexel samplePyramidBilinear(
    std::span<const PyramidTexel> level,
    uint32_t w,
    uint32_t h,
    float u,
    float v) noexcept {
    const float fx = std::clamp(u, 0.0f, 1.0f) * static_cast<float>(w) - 0.5f;
    const float fy = std::clamp(v, 0.0f, 1.0f) * static_cast<float>(h) - 0.5f;
    const int32_t x0 = static_cast<int32_t>(std::floor(fx));
    const int32_t y0 = static_cast<int32_t>(std::floor(fy));
    const float tx = fx - static_cast<float>(x0);
    const float ty = fy - static_cast<float>(y0);

    const uint32_t cx0 = clampCoord(x0, w);
    const uint32_t cx1 = clampCoord(x0 + 1, w);
    const uint32_t cy0 = clampCoord(y0, h);
    const uint32_t cy1 = clampCoord(y0 + 1, h);

    const PyramidTexel& t00 = level[static_cast<size_t>(cy0) * w + cx0];
    const PyramidTexel& t10 = level[static_cast<size_t>(cy0) * w + cx1];
    const PyramidTexel& t01 = level[static_cast<size_t>(cy1) * w + cx0];
    const PyramidTexel& t11 = level[static_cast<size_t>(cy1) * w + cx1];

    return lerpTexel(lerpTexel(t00, t10, tx), lerpTexel(t01, t11, tx), ty);
}

void downsamplePyramidLevelCpu(
    std::span<const PyramidTexel> src,
    uint32_t srcW,
    uint32_t srcH,
    std::span<PyramidTexel> dst,
    uint32_t dstW,
    uint32_t dstH) {
    cynnl::parallelFor(dstH, [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
        for (uint32_t y = yBegin; y < yEnd; ++y) {
            const uint32_t sy0 = std::min(y * 2u, srcH - 1u);
            const uint32_t sy1 = std::min(y * 2u + 1u, srcH - 1u);
            for (uint32_t x = 0u; x < dstW; ++x) {
                const uint32_t sx0 = std::min(x * 2u, srcW - 1u);
                const uint32_t sx1 = std::min(x * 2u + 1u, srcW - 1u);

                const PyramidTexel& a = src[static_cast<size_t>(sy0) * srcW + sx0];
                const PyramidTexel& b = src[static_cast<size_t>(sy0) * srcW + sx1];
                const PyramidTexel& c = src[static_cast<size_t>(sy1) * srcW + sx0];
                const PyramidTexel& d = src[static_cast<size_t>(sy1) * srcW + sx1];

                PyramidTexel out{};
                out.meanColorDepth.x = 0.25f * (a.meanColorDepth.x + b.meanColorDepth.x + c.meanColorDepth.x + d.meanColorDepth.x);
                out.meanColorDepth.y = 0.25f * (a.meanColorDepth.y + b.meanColorDepth.y + c.meanColorDepth.y + d.meanColorDepth.y);
                out.meanColorDepth.z = 0.25f * (a.meanColorDepth.z + b.meanColorDepth.z + c.meanColorDepth.z + d.meanColorDepth.z);
                const float meanD = 0.25f * (a.meanColorDepth.w + b.meanColorDepth.w + c.meanColorDepth.w + d.meanColorDepth.w);
                out.meanColorDepth.w = meanD;

                // Associative sum of SSS color & weight across the 2x2 block
                out.sssColorWeight.x = a.sssColorWeight.x + b.sssColorWeight.x + c.sssColorWeight.x + d.sssColorWeight.x;
                out.sssColorWeight.y = a.sssColorWeight.y + b.sssColorWeight.y + c.sssColorWeight.y + d.sssColorWeight.y;
                out.sssColorWeight.z = a.sssColorWeight.z + b.sssColorWeight.z + c.sssColorWeight.z + d.sssColorWeight.z;
                out.sssColorWeight.w = a.sssColorWeight.w + b.sssColorWeight.w + c.sssColorWeight.w + d.sssColorWeight.w;

                out.meanNormalGrad.x = 0.25f * (a.meanNormalGrad.x + b.meanNormalGrad.x + c.meanNormalGrad.x + d.meanNormalGrad.x);
                out.meanNormalGrad.y = 0.25f * (a.meanNormalGrad.y + b.meanNormalGrad.y + c.meanNormalGrad.y + d.meanNormalGrad.y);
                out.meanNormalGrad.z = 0.25f * (a.meanNormalGrad.z + b.meanNormalGrad.z + c.meanNormalGrad.z + d.meanNormalGrad.z);

                const float minD = std::min(std::min(a.meanColorDepth.w, b.meanColorDepth.w),
                                            std::min(c.meanColorDepth.w, d.meanColorDepth.w));
                const float maxD = std::max(std::max(a.meanColorDepth.w, b.meanColorDepth.w),
                                            std::max(c.meanColorDepth.w, d.meanColorDepth.w));
                const float childGrad = 0.25f * (a.meanNormalGrad.w + b.meanNormalGrad.w + c.meanNormalGrad.w + d.meanNormalGrad.w);
                const float spanGrad = std::tanh((maxD - minD) / std::max(meanD, 0.05f));
                out.meanNormalGrad.w = 0.5f * childGrad + 0.5f * spanGrad;

                dst[static_cast<size_t>(y) * dstW + x] = out;
            }
        }
    }, 16u);
}

} // namespace

void PyramidCpu::resize(uint32_t w, uint32_t h) {
    width0 = w;
    height0 = h;
    width1 = std::max(1u, (w + 1u) / 2u);
    height1 = std::max(1u, (h + 1u) / 2u);
    width2 = std::max(1u, (width1 + 1u) / 2u);
    height2 = std::max(1u, (height1 + 1u) / 2u);
    width3 = std::max(1u, (width2 + 1u) / 2u);
    height3 = std::max(1u, (height2 + 1u) / 2u);

    level0.resize(static_cast<size_t>(width0) * height0);
    level1.resize(static_cast<size_t>(width1) * height1);
    level2.resize(static_cast<size_t>(width2) * height2);
    level3.resize(static_cast<size_t>(width3) * height3);
}

void buildGbufferPyramidCpu(const GbufferView& gbuf, PyramidCpu& dst) {
    dst.resize(gbuf.width, gbuf.height);
    const uint32_t w = gbuf.width;
    const uint32_t h = gbuf.height;

    // Level 0 (1x): local 4-neighbor depth gradient, normal variance, signed cavity, log-luma
    cynnl::parallelFor(h, [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
        for (uint32_t y = yBegin; y < yEnd; ++y) {
            const uint32_t ym = (y > 0u) ? (y - 1u) : 0u;
            const uint32_t yp = (y + 1u < h) ? (y + 1u) : (h - 1u);
            for (uint32_t x = 0u; x < w; ++x) {
                const uint32_t xm = (x > 0u) ? (x - 1u) : 0u;
                const uint32_t xp = (x + 1u < w) ? (x + 1u) : (w - 1u);

                const size_t iC = static_cast<size_t>(y) * w + x;
                const size_t iL = static_cast<size_t>(y) * w + xm;
                const size_t iR = static_cast<size_t>(y) * w + xp;
                const size_t iU = static_cast<size_t>(ym) * w + x;
                const size_t iD = static_cast<size_t>(yp) * w + x;

                const float dC = gbuf.depth[iC] * gbuf.depthToMeters;
                const float dL = gbuf.depth[iL] * gbuf.depthToMeters;
                const float dR = gbuf.depth[iR] * gbuf.depthToMeters;
                const float dU = gbuf.depth[iU] * gbuf.depthToMeters;
                const float dD = gbuf.depth[iD] * gbuf.depthToMeters;

                const float avgD = 0.25f * (dL + dR + dU + dD);
                const float minD = std::min(std::min(dL, dR), std::min(dU, dD));
                const float maxD = std::max(std::max(dL, dR), std::max(dU, dD));
                const float denomD = std::max(dC, 0.05f);

                const float depthGrad0 = std::tanh((maxD - minD) / denomD);
                const float cavity0 = std::clamp(((dC - avgD) / denomD) * 4.0f, -1.0f, 1.0f);

                const Float4& nC = gbuf.normalMetallic[iC];
                const Float4& nL = gbuf.normalMetallic[iL];
                const Float4& nR = gbuf.normalMetallic[iR];
                const Float4& nU = gbuf.normalMetallic[iU];
                const Float4& nD = gbuf.normalMetallic[iD];
                const float ax = 0.2f * (nC.x + nL.x + nR.x + nU.x + nD.x);
                const float ay = 0.2f * (nC.y + nL.y + nR.y + nU.y + nD.y);
                const float az = 0.2f * (nC.z + nL.z + nR.z + nU.z + nD.z);
                const float nLen = std::sqrt(ax * ax + ay * ay + az * az);
                const float normalVar0 = std::clamp(1.0f - nLen, 0.0f, 1.0f);

                const Float4& col = gbuf.baseColorHDR[iC];
                const float localLuma0 = hdrLogCompress(rgbLuma(col.x, col.y, col.z));

                dst.level0[iC] = {depthGrad0, normalVar0, cavity0, localLuma0};
            }
        }
    }, 32u);

    // Level 1 (2x) directly from full-res G-Buffer
    cynnl::parallelFor(dst.height1, [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
        for (uint32_t y = yBegin; y < yEnd; ++y) {
            const uint32_t sy0 = std::min(y * 2u, h - 1u);
            const uint32_t sy1 = std::min(y * 2u + 1u, h - 1u);
            for (uint32_t x = 0u; x < dst.width1; ++x) {
                const uint32_t sx0 = std::min(x * 2u, w - 1u);
                const uint32_t sx1 = std::min(x * 2u + 1u, w - 1u);

                const size_t idx[4] = {
                    static_cast<size_t>(sy0) * w + sx0,
                    static_cast<size_t>(sy0) * w + sx1,
                    static_cast<size_t>(sy1) * w + sx0,
                    static_cast<size_t>(sy1) * w + sx1
                };

                float sumR = 0.0f, sumG = 0.0f, sumB = 0.0f, sumD = 0.0f;
                float sssR = 0.0f, sssG = 0.0f, sssB = 0.0f, sssW = 0.0f;
                float sumNx = 0.0f, sumNy = 0.0f, sumNz = 0.0f;
                float minD = 1e30f, maxD = -1e30f;

                for (int k = 0; k < 4; ++k) {
                    const size_t p = idx[k];
                    const Float4& c = gbuf.baseColorHDR[p];
                    const float cr = std::clamp(c.x, 0.0f, 64.0f);
                    const float cg = std::clamp(c.y, 0.0f, 64.0f);
                    const float cb = std::clamp(c.z, 0.0f, 64.0f);
                    sumR += cr;
                    sumG += cg;
                    sumB += cb;

                    const float d = gbuf.depth[p] * gbuf.depthToMeters;
                    sumD += d;
                    minD = std::min(minD, d);
                    maxD = std::max(maxD, d);

                    if (isSssMaterial(gbuf.materialClassId[p])) {
                        sssR += cr;
                        sssG += cg;
                        sssB += cb;
                        sssW += 1.0f;
                    }

                    const Float4& n = gbuf.normalMetallic[p];
                    sumNx += n.x;
                    sumNy += n.y;
                    sumNz += n.z;
                }

                const float meanD = 0.25f * sumD;
                PyramidTexel out{};
                out.meanColorDepth = {0.25f * sumR, 0.25f * sumG, 0.25f * sumB, meanD};
                out.sssColorWeight = {sssR, sssG, sssB, sssW};
                out.meanNormalGrad = {
                    0.25f * sumNx,
                    0.25f * sumNy,
                    0.25f * sumNz,
                    std::tanh((maxD - minD) / std::max(meanD, 0.05f))
                };
                dst.level1[static_cast<size_t>(y) * dst.width1 + x] = out;
            }
        }
    }, 16u);

    // Level 2 (4x) and Level 3 (8x)
    downsamplePyramidLevelCpu(dst.level1, dst.width1, dst.height1, dst.level2, dst.width2, dst.height2);
    downsamplePyramidLevelCpu(dst.level2, dst.width2, dst.height2, dst.level3, dst.width3, dst.height3);
}

void extractPixelFeaturesCpu(
    const GbufferView& gbuf,
    const PyramidCpu& pyr,
    uint32_t x,
    uint32_t y,
    float outFeatures[kFeatureDim]) noexcept {
    const size_t idx = static_cast<size_t>(y) * gbuf.width + x;
    const Float4& col = gbuf.baseColorHDR[idx];
    const Float4& albR = gbuf.albedoRoughness[idx];
    const Float4& normM = gbuf.normalMetallic[idx];
    const float d = gbuf.depth[idx] * gbuf.depthToMeters;
    const uint32_t matId = gbuf.materialClassId[idx];
    const bool isSss = isSssMaterial(matId);

    // [0..3] local HDR radiance + luma (log-compressed)
    outFeatures[0] = hdrLogCompress(col.x);
    outFeatures[1] = hdrLogCompress(col.y);
    outFeatures[2] = hdrLogCompress(col.z);
    outFeatures[3] = hdrLogCompress(rgbLuma(col.x, col.y, col.z));

    // [4..8] albedo, roughness, metallic
    outFeatures[4] = std::clamp(albR.x, 0.0f, 1.0f);
    outFeatures[5] = std::clamp(albR.y, 0.0f, 1.0f);
    outFeatures[6] = std::clamp(albR.z, 0.0f, 1.0f);
    outFeatures[7] = std::clamp(albR.w, 0.0f, 1.0f);
    outFeatures[8] = std::clamp(normM.w, 0.0f, 1.0f);

    // [9..12] normal + bounded inverse depth
    outFeatures[9]  = std::clamp(normM.x, -1.0f, 1.0f);
    outFeatures[10] = std::clamp(normM.y, -1.0f, 1.0f);
    outFeatures[11] = std::clamp(normM.z, -1.0f, 1.0f);
    outFeatures[12] = 1.0f / (1.0f + std::max(d, 0.0f));

    // [13..17] 5-class material one-hot
    for (uint32_t m = 0u; m < kMaterialClassCount; ++m) {
        outFeatures[13u + m] = (matId == m) ? 1.0f : 0.0f;
    }

    // [18..20] Level 0 (1x) local geometric stats
    const Float4& l0 = pyr.level0[idx];
    outFeatures[18] = l0.x; // depthGrad0
    outFeatures[19] = l0.y; // normalVar0
    outFeatures[20] = l0.z; // cavity0

    const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(gbuf.width);
    const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(gbuf.height);
    const float denomD = std::max(d, 0.05f);

    auto packLevel = [&](uint32_t baseOff, const PyramidTexel& t, const PyramidTexel* dirColorTexel) noexcept {
        const PyramidTexel& colT = dirColorTexel ? *dirColorTexel : t;
        outFeatures[baseOff + 0u] = hdrLogCompress(colT.meanColorDepth.x);
        outFeatures[baseOff + 1u] = hdrLogCompress(colT.meanColorDepth.y);
        outFeatures[baseOff + 2u] = hdrLogCompress(colT.meanColorDepth.z);

        outFeatures[baseOff + 3u] = std::clamp(((d - t.meanColorDepth.w) / denomD) * 2.5f, -1.0f, 1.0f);
        outFeatures[baseOff + 4u] = t.meanNormalGrad.w;

        const float nLen = std::sqrt(t.meanNormalGrad.x * t.meanNormalGrad.x +
                                     t.meanNormalGrad.y * t.meanNormalGrad.y +
                                     t.meanNormalGrad.z * t.meanNormalGrad.z);
        outFeatures[baseOff + 5u] = std::clamp(1.0f - nLen, 0.0f, 1.0f);

        if (isSss && t.sssColorWeight.w > 1e-4f) {
            const float invW = 1.0f / t.sssColorWeight.w;
            outFeatures[baseOff + 6u] = hdrLogCompress(t.sssColorWeight.x * invW);
            outFeatures[baseOff + 7u] = hdrLogCompress(t.sssColorWeight.y * invW);
            outFeatures[baseOff + 8u] = hdrLogCompress(t.sssColorWeight.z * invW);
        } else {
            outFeatures[baseOff + 6u] = 0.0f;
            outFeatures[baseOff + 7u] = 0.0f;
            outFeatures[baseOff + 8u] = 0.0f;
        }
    };

    // [21..29] Level 1 (2x)
    const PyramidTexel p1 = samplePyramidBilinear(pyr.level1, pyr.width1, pyr.height1, u, v);
    packLevel(21u, p1, nullptr);

    // [30..38] Level 2 (4x)
    const PyramidTexel p2 = samplePyramidBilinear(pyr.level2, pyr.width2, pyr.height2, u, v);
    packLevel(30u, p2, nullptr);

    // [39..47] Level 3 (8x) with normal-biased directional bounce fetch for real color bleeding
    const PyramidTexel p3 = samplePyramidBilinear(pyr.level3, pyr.width3, pyr.height3, u, v);
    const float dirU = std::clamp(u + normM.x * (2.5f / static_cast<float>(pyr.width3)), 0.0f, 1.0f);
    const float dirV = std::clamp(v - normM.y * (2.5f / static_cast<float>(pyr.height3)), 0.0f, 1.0f);
    const PyramidTexel p3Dir = samplePyramidBilinear(pyr.level3, pyr.width3, pyr.height3, dirU, dirV);
    packLevel(39u, p3, &p3Dir);
}

void extractImageFeaturesCpu(
    const GbufferView& gbuf,
    const PyramidCpu& pyr,
    std::span<float> outFeatures) {
    const uint32_t w = gbuf.width;
    const uint32_t h = gbuf.height;
    cynnl::parallelFor(h, [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
        for (uint32_t y = yBegin; y < yEnd; ++y) {
            for (uint32_t x = 0u; x < w; ++x) {
                const size_t idx = static_cast<size_t>(y) * w + x;
                extractPixelFeaturesCpu(gbuf, pyr, x, y, outFeatures.data() + idx * kFeatureDim);
            }
        }
    }, 16u);
}

} // namespace cy3dgne
