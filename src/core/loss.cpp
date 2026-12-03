// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT

#include "cy3dgne/core/loss.hpp"
#include "cy3dgne/core/residual.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace cy3dgne {

Status validateEnhancementLossConfig(const EnhancementLossConfig& c) noexcept {
    const float all[] = {c.relEpsilon, c.charbEpsilon, c.gradWeight, c.gradEpsilon, c.sssBoostWeight,
                         c.contactBoostWeight, c.regAo, c.regStruct, c.regBounce, c.regSss, c.regTone,
                         c.regRawZ, c.gradClip};
    for (float x : all) {
        if (!std::isfinite(x)) {
            return Status::error(StatusCode::InvalidArgument, "EnhancementLossConfig: non-finite value");
        }
    }
    if (!(c.relEpsilon > 0.0f) || !(c.charbEpsilon > 0.0f) || !(c.gradEpsilon > 0.0f)) {
        return Status::error(StatusCode::InvalidArgument,
                             "EnhancementLossConfig: relEpsilon, charbEpsilon and gradEpsilon must be > 0");
    }
    for (float x : all) {
        if (x < 0.0f) {
            return Status::error(StatusCode::InvalidArgument,
                                 "EnhancementLossConfig: weights, regularisers and gradClip must be >= 0");
        }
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

// Per-pixel importance weight (boosts SSS zones and contact-shadow cavities)
[[nodiscard]] inline float computePixelWeight(
    const GbufferView& gbuf,
    const PyramidCpu& pyr,
    std::span<const Float4> teacherHDR,
    size_t idx,
    const EnhancementLossConfig& cfg) noexcept {
    if (gbuf.baseColorHDR[idx].w <= 0.0f) {
        return 0.0f;
    }
    float w = 1.0f;
    if (isSssMaterial(gbuf.materialClassId[idx])) {
        w += cfg.sssBoostWeight;
    }
    const float cav0 = pyr.level0[idx].z;
    const float baseLum = rgbLuma(gbuf.baseColorHDR[idx].x, gbuf.baseColorHDR[idx].y, gbuf.baseColorHDR[idx].z);
    const float gtLum = rgbLuma(teacherHDR[idx].x, teacherHDR[idx].y, teacherHDR[idx].z);
    if (cav0 > 0.05f || (baseLum > 0.05f && gtLum < baseLum * 0.80f)) {
        w += cfg.contactBoostWeight;
    }
    return w;
}

[[nodiscard]] inline float computeRelDenom(const Float4& gt, const EnhancementLossConfig& cfg) noexcept {
    return std::max(rgbLuma(gt.x, gt.y, gt.z), 0.0f) + cfg.relEpsilon;
}

[[nodiscard]] inline Float4 evalPredColor(
    const GbufferView& gbuf,
    std::span<const float> predRawZ,
    size_t idx,
    const ResidualBounds& bounds,
    ResidualPacket* outRes = nullptr) noexcept {
    const ResidualPacket res = decodeBoundedResiduals(
        predRawZ.data() + idx * kResidualDim,
        gbuf.materialClassId[idx],
        gbuf.baseColorHDR[idx].w,
        bounds);
    if (outRes) {
        *outRes = res;
    }
    return composeEnhancedPixel(gbuf.baseColorHDR[idx], gbuf.albedoRoughness[idx], res, 1.0f, 1.0f);
}

[[nodiscard]] inline double charbVal(double r, double eps) noexcept {
    return std::sqrt(r * r + eps * eps) - eps;
}

[[nodiscard]] inline double charbGrad(double r, double eps) noexcept {
    return r / std::sqrt(r * r + eps * eps);
}

} // namespace

PseudoTargetResult evaluateEnhancementLossCpu(
    const GbufferView& gbuf,
    const PyramidCpu& pyr,
    std::span<const Float4> teacherHDR,
    std::span<const float> predRawZ,
    const ResidualBounds& bounds,
    const EnhancementLossConfig& lossCfg) {
    const uint32_t w = gbuf.width;
    const uint32_t h = gbuf.height;
    const size_t n = gbuf.pixelCount();
    if (n == 0u) {
        return {};
    }

    std::vector<Float4> predImg(n);
    std::vector<ResidualPacket> resImg(n);
    for (size_t i = 0; i < n; ++i) {
        predImg[i] = evalPredColor(gbuf, predRawZ, i, bounds, &resImg[i]);
    }

    double sumColor = 0.0;
    double sumGrad = 0.0;
    double sumReg = 0.0;

    for (uint32_t y = 0u; y < h; ++y) {
        for (uint32_t x = 0u; x < w; ++x) {
            const size_t i = static_cast<size_t>(y) * w + x;
            const float pixW = computePixelWeight(gbuf, pyr, teacherHDR, i, lossCfg);
            if (pixW <= 0.0f) {
                continue;
            }

            const float denom = computeRelDenom(teacherHDR[i], lossCfg);
            const Float4& p = predImg[i];
            const Float4& gt = teacherHDR[i];

            // 1. HDR Relative Charbonnier color loss
            const double r0 = (static_cast<double>(p.x) - gt.x) / denom;
            const double r1 = (static_cast<double>(p.y) - gt.y) / denom;
            const double r2 = (static_cast<double>(p.z) - gt.z) / denom;
            sumColor += static_cast<double>(pixW) * (1.0 / 3.0) * (
                charbVal(r0, lossCfg.charbEpsilon) +
                charbVal(r1, lossCfg.charbEpsilon) +
                charbVal(r2, lossCfg.charbEpsilon));

            // 2. Coupled spatial finite-difference gradient loss (right & bottom edges)
            if (lossCfg.gradWeight > 0.0f) {
                if (x + 1u < w) {
                    const size_t ir = i + 1u;
                    if (gbuf.baseColorHDR[ir].w > 0.0f) {
                        const Float4& pr = predImg[ir];
                        const Float4& gtr = teacherHDR[ir];
                        const double dx0 = ((static_cast<double>(pr.x) - p.x) - (static_cast<double>(gtr.x) - gt.x)) / denom;
                        const double dx1 = ((static_cast<double>(pr.y) - p.y) - (static_cast<double>(gtr.y) - gt.y)) / denom;
                        const double dx2 = ((static_cast<double>(pr.z) - p.z) - (static_cast<double>(gtr.z) - gt.z)) / denom;
                        sumGrad += static_cast<double>(lossCfg.gradWeight) * (1.0 / 3.0) * (
                            charbVal(dx0, lossCfg.gradEpsilon) +
                            charbVal(dx1, lossCfg.gradEpsilon) +
                            charbVal(dx2, lossCfg.gradEpsilon));
                    }
                }
                if (y + 1u < h) {
                    const size_t id = i + w;
                    if (gbuf.baseColorHDR[id].w > 0.0f) {
                        const Float4& pd = predImg[id];
                        const Float4& gtd = teacherHDR[id];
                        const double dy0 = ((static_cast<double>(pd.x) - p.x) - (static_cast<double>(gtd.x) - gt.x)) / denom;
                        const double dy1 = ((static_cast<double>(pd.y) - p.y) - (static_cast<double>(gtd.y) - gt.y)) / denom;
                        const double dy2 = ((static_cast<double>(pd.z) - p.z) - (static_cast<double>(gtd.z) - gt.z)) / denom;
                        sumGrad += static_cast<double>(lossCfg.gradWeight) * (1.0 / 3.0) * (
                            charbVal(dy0, lossCfg.gradEpsilon) +
                            charbVal(dy1, lossCfg.gradEpsilon) +
                            charbVal(dy2, lossCfg.gradEpsilon));
                    }
                }
            }

            // 3. Soft residual regularization
            const ResidualPacket& r = resImg[i];
            const double aoDiff = static_cast<double>(r.r0.x) - 1.0;
            const double regAo = lossCfg.regAo * aoDiff * aoDiff;
            const double regSt = lossCfg.regStruct * (
                double(r.r0.y) * r.r0.y + double(r.r0.z) * r.r0.z + double(r.r0.w) * r.r0.w);
            const double regBn = lossCfg.regBounce * (
                double(r.r1.x) * r.r1.x + double(r.r1.y) * r.r1.y + double(r.r1.z) * r.r1.z);
            const double regSs = lossCfg.regSss * (
                double(r.r2.x) * r.r2.x + double(r.r2.y) * r.r2.y + double(r.r2.z) * r.r2.z);
            const double gtR = double(r.r1.w) - 1.0;
            const double gtG = double(r.r2.w) - 1.0;
            const double gtB = double(r.r3.x) - 1.0;
            const double regTn = lossCfg.regTone * (gtR * gtR + gtG * gtG + gtB * gtB);

            double regZ = 0.0;
            const float* z = predRawZ.data() + i * kResidualDim;
            for (uint32_t k = 0u; k < kResidualDim; ++k) {
                regZ += double(z[k]) * z[k];
            }
            regZ *= lossCfg.regRawZ;

            sumReg += regAo + regSt + regBn + regSs + regTn + regZ;
        }
    }

    const double invN = 1.0 / static_cast<double>(n);
    PseudoTargetResult out{};
    out.colorLoss = sumColor * invN;
    out.gradLoss = sumGrad * invN;
    out.regLoss = sumReg * invN;
    out.totalLoss = out.colorLoss + out.gradLoss + out.regLoss;
    return out;
}

PseudoTargetResult computeEnhancementPseudoTargetsCpu(
    const GbufferView& gbuf,
    const PyramidCpu& pyr,
    std::span<const Float4> teacherHDR,
    std::span<const float> predRawZ,
    std::span<float> outPseudoTargets,
    std::span<float> outAnalyticGrad,
    const ResidualBounds& bounds,
    const EnhancementLossConfig& lossCfg) {
    const uint32_t w = gbuf.width;
    const uint32_t h = gbuf.height;
    const size_t n = gbuf.pixelCount();
    if (n == 0u) {
        return {};
    }

    const float aoBias = computeAoBias(bounds);
    const float aoSpan = bounds.cAoMax - bounds.cAoMin;
    const float gHalf = 0.5f * (bounds.gToneMax - bounds.gToneMin);
    const double invN = 1.0 / static_cast<double>(n);
    const bool writeGrad = !outAnalyticGrad.empty();

    std::vector<Float4> predImg(n);
    std::vector<ResidualPacket> resImg(n);

    cynnl::parallelFor(static_cast<uint32_t>(n), [&](uint32_t begin, uint32_t end, uint32_t) {
        for (uint32_t i = begin; i < end; ++i) {
            predImg[i] = evalPredColor(gbuf, predRawZ, i, bounds, &resImg[i]);
        }
    }, 2048u);

    std::vector<double> rowColor(h, 0.0);
    std::vector<double> rowGrad(h, 0.0);
    std::vector<double> rowReg(h, 0.0);

    cynnl::parallelFor(h, [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
        for (uint32_t y = yBegin; y < yEnd; ++y) {
            double rCol = 0.0, rGrd = 0.0, rReg = 0.0;
            for (uint32_t x = 0u; x < w; ++x) {
                const size_t i = static_cast<size_t>(y) * w + x;
                const float* z = predRawZ.data() + i * kResidualDim;
                float* tgt = outPseudoTargets.data() + i * kResidualDim;
                float* gOut = writeGrad ? (outAnalyticGrad.data() + i * kResidualDim) : nullptr;

                const float pixW = computePixelWeight(gbuf, pyr, teacherHDR, i, lossCfg);
                if (pixW <= 0.0f) {
                    for (uint32_t k = 0u; k < kResidualDim; ++k) {
                        tgt[k] = z[k];
                        if (gOut) gOut[k] = 0.0f;
                    }
                    continue;
                }

                const Float4& p = predImg[i];
                const Float4& gt = teacherHDR[i];
                const float denom = computeRelDenom(gt, lossCfg);

                // 1. Color loss + derivative w.r.t. I_hat(x, y)
                double dI[3] = {0.0, 0.0, 0.0};
                const double r[3] = {
                    (double(p.x) - gt.x) / denom,
                    (double(p.y) - gt.y) / denom,
                    (double(p.z) - gt.z) / denom
                };
                for (int c = 0; c < 3; ++c) {
                    rCol += double(pixW) * (1.0 / 3.0) * charbVal(r[c], lossCfg.charbEpsilon);
                    dI[c] += (double(pixW) / (3.0 * denom)) * charbGrad(r[c], lossCfg.charbEpsilon);
                }

                // 2. Exact coupled spatial gradient loss adjoint (pure gather from 4 incident edges!)
                if (lossCfg.gradWeight > 0.0f) {
                    const double gw = double(lossCfg.gradWeight) / 3.0;
                    auto pCh = [](const Float4& v, int c) noexcept -> double {
                        return (c == 0) ? double(v.x) : ((c == 1) ? double(v.y) : double(v.z));
                    };

                    // Outgoing right edge: (x, y) -> (x+1, y) [sign -1 on I(x,y), denom = denom(x,y)]
                    if (x + 1u < w && gbuf.baseColorHDR[i + 1u].w > 0.0f) {
                        const Float4& pr = predImg[i + 1u];
                        const Float4& gtr = teacherHDR[i + 1u];
                        for (int c = 0; c < 3; ++c) {
                            const double u = ((pCh(pr, c) - pCh(p, c)) - (pCh(gtr, c) - pCh(gt, c))) / denom;
                            rGrd += gw * charbVal(u, lossCfg.gradEpsilon);
                            dI[c] -= (gw / denom) * charbGrad(u, lossCfg.gradEpsilon);
                        }
                    }
                    // Incoming left edge: (x-1, y) -> (x, y) [sign +1 on I(x,y), denom = denom(x-1,y)]
                    if (x > 0u && gbuf.baseColorHDR[i - 1u].w > 0.0f) {
                        const Float4& pl = predImg[i - 1u];
                        const Float4& gtl = teacherHDR[i - 1u];
                        const float denomL = computeRelDenom(gtl, lossCfg);
                        for (int c = 0; c < 3; ++c) {
                            const double u = ((pCh(p, c) - pCh(pl, c)) - (pCh(gt, c) - pCh(gtl, c))) / denomL;
                            dI[c] += (gw / denomL) * charbGrad(u, lossCfg.gradEpsilon);
                        }
                    }
                    // Outgoing bottom edge: (x, y) -> (x, y+1) [sign -1 on I(x,y), denom = denom(x,y)]
                    if (y + 1u < h && gbuf.baseColorHDR[i + w].w > 0.0f) {
                        const Float4& pd = predImg[i + w];
                        const Float4& gtd = teacherHDR[i + w];
                        for (int c = 0; c < 3; ++c) {
                            const double u = ((pCh(pd, c) - pCh(p, c)) - (pCh(gtd, c) - pCh(gt, c))) / denom;
                            rGrd += gw * charbVal(u, lossCfg.gradEpsilon);
                            dI[c] -= (gw / denom) * charbGrad(u, lossCfg.gradEpsilon);
                        }
                    }
                    // Incoming top edge: (x, y-1) -> (x, y) [sign +1 on I(x,y), denom = denom(x,y-1)]
                    if (y > 0u && gbuf.baseColorHDR[i - w].w > 0.0f) {
                        const Float4& pu = predImg[i - w];
                        const Float4& gtu = teacherHDR[i - w];
                        const float denomU = computeRelDenom(gtu, lossCfg);
                        for (int c = 0; c < 3; ++c) {
                            const double u = ((pCh(p, c) - pCh(pu, c)) - (pCh(gt, c) - pCh(gtu, c))) / denomU;
                            dI[c] += (gw / denomU) * charbGrad(u, lossCfg.gradEpsilon);
                        }
                    }
                }

                // 3. Chain rule through bounded residual composition + soft regularization
                const Float4& base = gbuf.baseColorHDR[i];
                const Float4& alb = gbuf.albedoRoughness[i];
                const ResidualPacket& rp = resImg[i];
                const float sssScale = isSssMaterial(gbuf.materialClassId[i]) ? bounds.maxSssDelta : 0.0f;

                double gZ[kResidualDim] = {};

                // z[0] -> c_ao
                {
                    const double sig = safeSigmoid(z[0] + aoBias);
                    const double dcAo_dz = double(aoSpan) * sig * (1.0 - sig);
                    const double aoDiff = double(rp.r0.x) - 1.0;
                    rReg += lossCfg.regAo * aoDiff * aoDiff;
                    const double dL_dcAo =
                        dI[0] * double(base.x) * rp.r1.w +
                        dI[1] * double(base.y) * rp.r2.w +
                        dI[2] * double(base.z) * rp.r3.x +
                        2.0 * lossCfg.regAo * aoDiff;
                    gZ[0] = dL_dcAo * dcAo_dz + 2.0 * lossCfg.regRawZ * z[0];
                }

                // z[1..3] -> dS_struct
                const double dS[3] = {rp.r0.y, rp.r0.z, rp.r0.w};
                for (int c = 0; c < 3; ++c) {
                    const double th = std::tanh(double(z[1 + c]));
                    const double ddS_dz = double(bounds.maxStructDelta) * (1.0 - th * th);
                    rReg += lossCfg.regStruct * dS[c] * dS[c];
                    const double dL_ddS = dI[c] + 2.0 * lossCfg.regStruct * dS[c];
                    gZ[1 + c] = dL_ddS * ddS_dz + 2.0 * lossCfg.regRawZ * z[1 + c];
                }

                // z[4..6] -> dL_bounce (demodulated by albedo)
                const double dB[3] = {rp.r1.x, rp.r1.y, rp.r1.z};
                const double albC[3] = {alb.x, alb.y, alb.z};
                for (int c = 0; c < 3; ++c) {
                    const double th = std::tanh(double(z[4 + c]));
                    const double ddB_dz = double(bounds.maxBounceDelta) * (1.0 - th * th);
                    rReg += lossCfg.regBounce * dB[c] * dB[c];
                    const double dL_ddB = dI[c] * albC[c] + 2.0 * lossCfg.regBounce * dB[c];
                    gZ[4 + c] = dL_ddB * ddB_dz + 2.0 * lossCfg.regRawZ * z[4 + c];
                }

                // z[7..9] -> dL_sss (gated by materialClassId)
                const double dSss[3] = {rp.r2.x, rp.r2.y, rp.r2.z};
                for (int c = 0; c < 3; ++c) {
                    const double th = std::tanh(double(z[7 + c]));
                    const double ddSss_dz = double(sssScale) * (1.0 - th * th);
                    rReg += lossCfg.regSss * dSss[c] * dSss[c];
                    const double dL_ddSss = dI[c] + 2.0 * lossCfg.regSss * dSss[c];
                    gZ[7 + c] = dL_ddSss * ddSss_dz + 2.0 * lossCfg.regRawZ * z[7 + c];
                }

                // z[10..12] -> g_tone
                const double gTone[3] = {rp.r1.w, rp.r2.w, rp.r3.x};
                const double baseC[3] = {base.x, base.y, base.z};
                for (int c = 0; c < 3; ++c) {
                    const double th = std::tanh(double(z[10 + c]));
                    const double dgT_dz = double(gHalf) * (1.0 - th * th);
                    const double gtDiff = gTone[c] - 1.0;
                    rReg += lossCfg.regTone * gtDiff * gtDiff;
                    const double dL_dgT = dI[c] * baseC[c] * double(rp.r0.x) + 2.0 * lossCfg.regTone * gtDiff;
                    gZ[10 + c] = dL_dgT * dgT_dz + 2.0 * lossCfg.regRawZ * z[10 + c];
                }

                for (uint32_t k = 0u; k < kResidualDim; ++k) {
                    rReg += lossCfg.regRawZ * double(z[k]) * z[k];
                    double gk = gZ[k];
                    if (lossCfg.gradClip > 0.0f) {
                        gk = std::clamp(gk, -double(lossCfg.gradClip), double(lossCfg.gradClip));
                    }
                    // Exact pseudo-target for CyNNL LossType::L2:
                    //   d/dz [ (1/(N*D)) * (z - t)^2 ] = (2/(N*D)) * (z - t) == (1/N) * gZ
                    //   => t = z - (D/2) * gZ
                    const double step = 0.5 * static_cast<double>(kResidualDim) * gk;
                    tgt[k] = static_cast<float>(double(z[k]) - step);
                    if (gOut) {
                        gOut[k] = static_cast<float>(gk * invN);
                    }
                }
            }
            rowColor[y] = rCol;
            rowGrad[y] = rGrd;
            rowReg[y] = rReg;
        }
    }, 16u);

    double sumColor = 0.0, sumGrad = 0.0, sumReg = 0.0;
    for (uint32_t y = 0u; y < h; ++y) {
        sumColor += rowColor[y];
        sumGrad += rowGrad[y];
        sumReg += rowReg[y];
    }

    PseudoTargetResult out{};
    out.colorLoss = sumColor * invN;
    out.gradLoss = sumGrad * invN;
    out.regLoss = sumReg * invN;
    out.totalLoss = out.colorLoss + out.gradLoss + out.regLoss;
    return out;
}

namespace {

// Exact double-precision scalar loss evaluation for clean finite-difference verification
// (avoids FP32 cancellation when dividing by 2*eps)
[[nodiscard]] double evaluateEnhancementLossDouble(
    const GbufferView& gbuf,
    const PyramidCpu& pyr,
    std::span<const Float4> teacherHDR,
    std::span<const double> predRawZ,
    const ResidualBounds& bounds,
    const EnhancementLossConfig& lossCfg) {
    const uint32_t w = gbuf.width;
    const uint32_t h = gbuf.height;
    const size_t n = gbuf.pixelCount();
    if (n == 0u) return 0.0;

    const double aoBias = computeAoBias(bounds);
    const double aoSpan = double(bounds.cAoMax) - double(bounds.cAoMin);
    const double gMid = 0.5 * (double(bounds.gToneMin) + double(bounds.gToneMax));
    const double gHalf = 0.5 * (double(bounds.gToneMax) - double(bounds.gToneMin));

    struct PixEval {
        double i[3];
        double cAo, dS[3], dB[3], dSss[3], gT[3];
    };
    std::vector<PixEval> ev(n);
    for (size_t idx = 0; idx < n; ++idx) {
        const double* z = predRawZ.data() + idx * kResidualDim;
        const Float4& base = gbuf.baseColorHDR[idx];
        const Float4& alb = gbuf.albedoRoughness[idx];
        PixEval pe{};
        if (base.w <= 0.0f) {
            pe.i[0] = base.x; pe.i[1] = base.y; pe.i[2] = base.z;
            pe.cAo = 1.0; pe.gT[0] = pe.gT[1] = pe.gT[2] = 1.0;
        } else {
            const double sig = 1.0 / (1.0 + std::exp(-(z[0] + aoBias)));
            pe.cAo = double(bounds.cAoMin) + aoSpan * sig;
            const double sssScale = isSssMaterial(gbuf.materialClassId[idx]) ? double(bounds.maxSssDelta) : 0.0;
            const double bC[3] = {base.x, base.y, base.z};
            const double aC[3] = {alb.x, alb.y, alb.z};
            for (int c = 0; c < 3; ++c) {
                pe.dS[c] = double(bounds.maxStructDelta) * std::tanh(z[1 + c]);
                pe.dB[c] = double(bounds.maxBounceDelta) * std::tanh(z[4 + c]);
                pe.dSss[c] = sssScale * std::tanh(z[7 + c]);
                pe.gT[c] = gMid + gHalf * std::tanh(z[10 + c]);
                pe.i[c] = bC[c] * pe.cAo * pe.gT[c] + pe.dS[c] + aC[c] * pe.dB[c] + pe.dSss[c];
            }
        }
        ev[idx] = pe;
    }

    double sumTotal = 0.0;
    for (uint32_t y = 0u; y < h; ++y) {
        for (uint32_t x = 0u; x < w; ++x) {
            const size_t i = static_cast<size_t>(y) * w + x;
            const double pixW = computePixelWeight(gbuf, pyr, teacherHDR, i, lossCfg);
            if (pixW <= 0.0) continue;

            const double denom = computeRelDenom(teacherHDR[i], lossCfg);
            const double gt[3] = {teacherHDR[i].x, teacherHDR[i].y, teacherHDR[i].z};
            for (int c = 0; c < 3; ++c) {
                const double r = (ev[i].i[c] - gt[c]) / denom;
                sumTotal += (pixW / 3.0) * charbVal(r, lossCfg.charbEpsilon);
            }

            if (lossCfg.gradWeight > 0.0f) {
                const double gw = double(lossCfg.gradWeight) / 3.0;
                if (x + 1u < w && gbuf.baseColorHDR[i + 1u].w > 0.0f) {
                    const double gtr[3] = {teacherHDR[i + 1u].x, teacherHDR[i + 1u].y, teacherHDR[i + 1u].z};
                    for (int c = 0; c < 3; ++c) {
                        const double u = ((ev[i + 1u].i[c] - ev[i].i[c]) - (gtr[c] - gt[c])) / denom;
                        sumTotal += gw * charbVal(u, lossCfg.gradEpsilon);
                    }
                }
                if (y + 1u < h && gbuf.baseColorHDR[i + w].w > 0.0f) {
                    const double gtd[3] = {teacherHDR[i + w].x, teacherHDR[i + w].y, teacherHDR[i + w].z};
                    for (int c = 0; c < 3; ++c) {
                        const double u = ((ev[i + w].i[c] - ev[i].i[c]) - (gtd[c] - gt[c])) / denom;
                        sumTotal += gw * charbVal(u, lossCfg.gradEpsilon);
                    }
                }
            }

            const PixEval& pe = ev[i];
            sumTotal += lossCfg.regAo * (pe.cAo - 1.0) * (pe.cAo - 1.0);
            for (int c = 0; c < 3; ++c) {
                sumTotal += lossCfg.regStruct * pe.dS[c] * pe.dS[c];
                sumTotal += lossCfg.regBounce * pe.dB[c] * pe.dB[c];
                sumTotal += lossCfg.regSss    * pe.dSss[c] * pe.dSss[c];
                sumTotal += lossCfg.regTone   * (pe.gT[c] - 1.0) * (pe.gT[c] - 1.0);
            }
            const double* z = predRawZ.data() + i * kResidualDim;
            for (uint32_t k = 0u; k < kResidualDim; ++k) {
                sumTotal += lossCfg.regRawZ * z[k] * z[k];
            }
        }
    }
    return sumTotal / static_cast<double>(n);
}

} // namespace

GradCheckReport runEnhancementGradCheck(
    const GbufferView& gbuf,
    const PyramidCpu& pyr,
    std::span<const Float4> teacherHDR,
    std::span<const float> predRawZ,
    const ResidualBounds& bounds,
    const EnhancementLossConfig& lossCfg,
    double eps,
    double relTolerance) {
    const size_t total = predRawZ.size();
    std::vector<float> pseudoTargets(total, 0.0f);
    std::vector<float> analyticGrad(total, 0.0f);

    EnhancementLossConfig unclipped = lossCfg;
    unclipped.gradClip = 0.0f;

    computeEnhancementPseudoTargetsCpu(
        gbuf, pyr, teacherHDR, predRawZ, pseudoTargets, analyticGrad, bounds, unclipped);

    std::vector<double> perturbed(total);
    for (size_t i = 0; i < total; ++i) {
        perturbed[i] = static_cast<double>(predRawZ[i]);
    }
    GradCheckReport rep{};
    double sumRel = 0.0;

    for (size_t idx = 0; idx < total; ++idx) {
        const double orig = perturbed[idx];

        perturbed[idx] = orig + eps;
        const double lPlus = evaluateEnhancementLossDouble(gbuf, pyr, teacherHDR, perturbed, bounds, unclipped);

        perturbed[idx] = orig - eps;
        const double lMinus = evaluateEnhancementLossDouble(gbuf, pyr, teacherHDR, perturbed, bounds, unclipped);

        perturbed[idx] = orig;

        const double numGrad = (lPlus - lMinus) / (2.0 * eps);
        const double anaGrad = static_cast<double>(analyticGrad[idx]);
        const double absErr = std::fabs(numGrad - anaGrad);
        const double scale = std::max({std::fabs(numGrad), std::fabs(anaGrad), 1e-4});
        const double relErr = absErr / scale;

        rep.maxAbsError = std::max(rep.maxAbsError, absErr);
        rep.maxRelError = std::max(rep.maxRelError, relErr);
        sumRel += relErr;
        ++rep.checkedComponents;
    }

    rep.meanRelError = (rep.checkedComponents > 0u) ? (sumRel / rep.checkedComponents) : 0.0;
    rep.passed = (rep.checkedComponents > 0u) && (rep.maxRelError <= relTolerance);
    return rep;
}

} // namespace cy3dgne
