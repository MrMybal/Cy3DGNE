// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT

#include "cy3dgne/core/temporal.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace cy3dgne {

namespace {

inline void unpackPacket(const ResidualPacket& p, float out[kResidualDim]) noexcept {
    out[0]  = p.r0.x; out[1]  = p.r0.y; out[2]  = p.r0.z; out[3]  = p.r0.w;
    out[4]  = p.r1.x; out[5]  = p.r1.y; out[6]  = p.r1.z; out[7]  = p.r1.w;
    out[8]  = p.r2.x; out[9]  = p.r2.y; out[10] = p.r2.z; out[11] = p.r2.w;
    out[12] = p.r3.x;
}

inline ResidualPacket packPacket(const float v[kResidualDim], float validMask) noexcept {
    ResidualPacket p{};
    p.r0 = {v[0], v[1], v[2], v[3]};
    p.r1 = {v[4], v[5], v[6], v[7]};
    p.r2 = {v[8], v[9], v[10], v[11]};
    p.r3 = {v[12], validMask, 0.0f, 0.0f};
    return p;
}

inline uint32_t clampIdx(int32_t c, uint32_t dim) noexcept {
    return static_cast<uint32_t>(std::clamp(c, 0, static_cast<int32_t>(dim) - 1));
}

// 5-tap Jimenez Catmull-Rom bicubic reprojection of 13-channel residual packet
void sampleCatmullRom5Tap(
    std::span<const ResidualPacket> prevRes,
    uint32_t w,
    uint32_t h,
    float u,
    float v,
    float out[kResidualDim]) noexcept {
    const float sx = u * static_cast<float>(w);
    const float sy = v * static_cast<float>(h);
    const float tcX = std::floor(sx - 0.5f) + 0.5f;
    const float tcY = std::floor(sy - 0.5f) + 0.5f;
    const float fx = sx - tcX;
    const float fy = sy - tcY;
    const float fx2 = fx * fx, fx3 = fx2 * fx;
    const float fy2 = fy * fy, fy3 = fy2 * fy;

    const float w0x = -0.5f * fx3 + fx2 - 0.5f * fx;
    const float w1x =  1.5f * fx3 - 2.5f * fx2 + 1.0f;
    const float w2x = -1.5f * fx3 + 2.0f * fx2 + 0.5f * fx;
    const float w3x =  0.5f * fx3 - 0.5f * fx2;

    const float w0y = -0.5f * fy3 + fy2 - 0.5f * fy;
    const float w1y =  1.5f * fy3 - 2.5f * fy2 + 1.0f;
    const float w2y = -1.5f * fy3 + 2.0f * fy2 + 0.5f * fy;
    const float w3y =  0.5f * fy3 - 0.5f * fy2;

    const float w12x = w1x + w2x;
    const float w12y = w1y + w2y;
    const float off12x = (w12x > 1e-6f) ? (w2x / w12x) : 0.0f;
    const float off12y = (w12y > 1e-6f) ? (w2y / w12y) : 0.0f;

    auto sampleBilinear = [&](float px, float py, float dst[kResidualDim]) noexcept {
        const float gx = px - 0.5f;
        const float gy = py - 0.5f;
        const int32_t x0 = static_cast<int32_t>(std::floor(gx));
        const int32_t y0 = static_cast<int32_t>(std::floor(gy));
        const float tx = gx - static_cast<float>(x0);
        const float ty = gy - static_cast<float>(y0);

        const uint32_t cx0 = clampIdx(x0, w);
        const uint32_t cx1 = clampIdx(x0 + 1, w);
        const uint32_t cy0 = clampIdx(y0, h);
        const uint32_t cy1 = clampIdx(y0 + 1, h);

        float v00[kResidualDim], v10[kResidualDim], v01[kResidualDim], v11[kResidualDim];
        unpackPacket(prevRes[static_cast<size_t>(cy0) * w + cx0], v00);
        unpackPacket(prevRes[static_cast<size_t>(cy0) * w + cx1], v10);
        unpackPacket(prevRes[static_cast<size_t>(cy1) * w + cx0], v01);
        unpackPacket(prevRes[static_cast<size_t>(cy1) * w + cx1], v11);

        const float ox = 1.0f - tx;
        const float oy = 1.0f - ty;
        for (uint32_t k = 0u; k < kResidualDim; ++k) {
            const float top = v00[k] * ox + v10[k] * tx;
            const float bot = v01[k] * ox + v11[k] * tx;
            dst[k] = top * oy + bot * ty;
        }
    };

    const float t0x = tcX - 1.0f;
    const float t3x = tcX + 2.0f;
    const float t12x = tcX + off12x;

    const float t0y = tcY - 1.0f;
    const float t3y = tcY + 2.0f;
    const float t12y = tcY + off12y;

    float sC[kResidualDim], sU[kResidualDim], sD[kResidualDim], sL[kResidualDim], sR[kResidualDim];
    sampleBilinear(t12x, t12y, sC);
    sampleBilinear(t12x, t0y,  sU);
    sampleBilinear(t12x, t3y,  sD);
    sampleBilinear(t0x,  t12y, sL);
    sampleBilinear(t3x,  t12y, sR);

    const float wC = w12x * w12y;
    const float wU = w12x * w0y;
    const float wD = w12x * w3y;
    const float wL = w0x  * w12y;
    const float wR = w3x  * w12y;
    const float invSum = 1.0f / std::max(wC + wU + wD + wL + wR, 1e-6f);

    for (uint32_t k = 0u; k < kResidualDim; ++k) {
        out[k] = (sC[k] * wC + sU[k] * wU + sD[k] * wD + sL[k] * wL + sR[k] * wR) * invSum;
    }
}

} // namespace

void temporalStabilizeResidualsCpu(
    const GbufferView& gbuf,
    std::span<const ResidualPacket> rawResiduals,
    const TemporalHistoryCpu& history,
    std::span<ResidualPacket> stabilizedOut,
    const TemporalConfig& cfg) {
    const uint32_t w = gbuf.width;
    const uint32_t h = gbuf.height;
    const size_t n = gbuf.pixelCount();

    const bool useHistory = cfg.enabled && !cfg.resetHistory && history.hasHistory &&
                            history.width == w && history.height == h &&
                            history.prevResiduals.size() == n;

    if (!useHistory) {
        std::copy(rawResiduals.begin(), rawResiduals.end(), stabilizedOut.begin());
        return;
    }

    cynnl::parallelFor(h, [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
        for (uint32_t y = yBegin; y < yEnd; ++y) {
            for (uint32_t x = 0u; x < w; ++x) {
                const size_t idx = static_cast<size_t>(y) * w + x;
                const ResidualPacket& curPkt = rawResiduals[idx];
                if (curPkt.r3.y <= 0.0f) {
                    stabilizedOut[idx] = curPkt;
                    continue;
                }

                const float currU = (static_cast<float>(x) + 0.5f) / static_cast<float>(w);
                const float currV = (static_cast<float>(y) + 0.5f) / static_cast<float>(h);
                const Float2& mv = gbuf.motionVectors[idx];
                const float prevU = currU + mv.x;
                const float prevV = currV + mv.y;

                // Out-of-screen rejection (written so that NaN / Inf motion vectors are rejected too)
                if (!(prevU >= 0.0f && prevU <= 1.0f && prevV >= 0.0f && prevV <= 1.0f)) {
                    stabilizedOut[idx] = curPkt;
                    continue;
                }

                // Nearest previous pixel for geometric disocclusion checks
                const uint32_t px = clampIdx(static_cast<int32_t>(std::floor(prevU * static_cast<float>(w))), w);
                const uint32_t py = clampIdx(static_cast<int32_t>(std::floor(prevV * static_cast<float>(h))), h);
                const size_t prevIdx = static_cast<size_t>(py) * w + px;

                // Material class mismatch => hard reject
                if (history.prevMaterialClassId[prevIdx] != gbuf.materialClassId[idx]) {
                    stabilizedOut[idx] = curPkt;
                    continue;
                }

                // Depth disocclusion weight
                const float currD = gbuf.depth[idx] * gbuf.depthToMeters;
                const float prevD = history.prevDepth[prevIdx];
                const float relDepthDiff = std::fabs(currD - prevD) / std::max(currD, 0.05f);
                float depthW = 1.0f - std::clamp(relDepthDiff / std::max(cfg.depthRejectThreshold, 1e-4f), 0.0f, 1.0f);

                // Normal disocclusion weight
                const Float4& cn = gbuf.normalMetallic[idx];
                const Float4& pn = history.prevNormalMetallic[prevIdx];
                const float ndot = cn.x * pn.x + cn.y * pn.y + cn.z * pn.z;
                const float normRange = std::max(1.0f - cfg.normalRejectThreshold, 1e-4f);
                float normW = std::clamp((ndot - cfg.normalRejectThreshold) / normRange, 0.0f, 1.0f);

                const float alpha = std::clamp(cfg.historyAlpha, 0.0f, 0.98f) * depthW * normW;
                if (alpha <= 1e-4f) {
                    stabilizedOut[idx] = curPkt;
                    continue;
                }

                // 3x3 local neighborhood statistics on rawResiduals (for soft variance clamp)
                float mean[kResidualDim] = {};
                float m2[kResidualDim] = {};
                float nbMin[kResidualDim];
                float nbMax[kResidualDim];
                for (uint32_t k = 0u; k < kResidualDim; ++k) {
                    nbMin[k] = 1e30f;
                    nbMax[k] = -1e30f;
                }

                for (int32_t dy = -1; dy <= 1; ++dy) {
                    const uint32_t ny = clampIdx(static_cast<int32_t>(y) + dy, h);
                    for (int32_t dx = -1; dx <= 1; ++dx) {
                        const uint32_t nx = clampIdx(static_cast<int32_t>(x) + dx, w);
                        float nv[kResidualDim];
                        unpackPacket(rawResiduals[static_cast<size_t>(ny) * w + nx], nv);
                        for (uint32_t k = 0u; k < kResidualDim; ++k) {
                            mean[k] += nv[k];
                            m2[k] += nv[k] * nv[k];
                            nbMin[k] = std::min(nbMin[k], nv[k]);
                            nbMax[k] = std::max(nbMax[k], nv[k]);
                        }
                    }
                }

                float histV[kResidualDim];
                sampleCatmullRom5Tap(history.prevResiduals, w, h, prevU, prevV, histV);

                float curV[kResidualDim];
                unpackPacket(curPkt, curV);

                float outV[kResidualDim];
                constexpr float kInv9 = 1.0f / 9.0f;
                for (uint32_t k = 0u; k < kResidualDim; ++k) {
                    const float mu = mean[k] * kInv9;
                    const float var = std::max(m2[k] * kInv9 - mu * mu, 0.0f);
                    const float sigma = std::sqrt(var);
                    const float lo = std::max(nbMin[k], mu - cfg.varianceClampGamma * sigma);
                    // mu can exceed nbMax (or fall below nbMin) by one rounding step on flat
                    // neighbourhoods, and gamma < 0 inverts the window: keep lo <= hi (std::clamp UB).
                    const float hi = std::max(lo, std::min(nbMax[k], mu + cfg.varianceClampGamma * sigma));
                    const float clampedHist = std::clamp(histV[k], lo, hi);
                    outV[k] = curV[k] * (1.0f - alpha) + clampedHist * alpha;
                }

                stabilizedOut[idx] = packPacket(outV, curPkt.r3.y);
            }
        }
    }, 16u);
}

void updateTemporalHistoryCpu(
    const GbufferView& gbuf,
    std::span<const ResidualPacket> stabilizedResiduals,
    TemporalHistoryCpu& history) {
    if (history.width != gbuf.width || history.height != gbuf.height) {
        history.resize(gbuf.width, gbuf.height);
    }
    std::copy(stabilizedResiduals.begin(), stabilizedResiduals.end(), history.prevResiduals.begin());
    std::transform(gbuf.depth.begin(), gbuf.depth.end(), history.prevDepth.begin(),
                   [s = gbuf.depthToMeters](float d) noexcept { return d * s; }); // meters
    std::copy(gbuf.normalMetallic.begin(), gbuf.normalMetallic.end(), history.prevNormalMetallic.begin());
    std::copy(gbuf.materialClassId.begin(), gbuf.materialClassId.end(), history.prevMaterialClassId.begin());
    history.hasHistory = true;
}

} // namespace cy3dgne
