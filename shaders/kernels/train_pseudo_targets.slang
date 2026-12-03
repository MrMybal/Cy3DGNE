// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT
//
// GPU ComputeEnhancementPseudoTargets:
//   Exact HDR perceptual Relative Charbonnier + coupled 4-edge spatial gradient loss +
//   SSS/contact weighting + soft residual regularization. Output (pc.outputMode):
//     0: CyNNL L2 pseudo-targets t = z - (D/2) * d(N * L) / dz   (VkNetwork::recordTrainStep)
//     1: per-pixel output gradient g = d(N * L) / dz             (CyNNL 0.3 split training:
//        VkNetwork::recordTrainBackward(..., gradScale = 1 / N))

module train_pseudo_targets;

import cynnl;
import cy3dgne;

struct PseudoTargetPC {
    uint width;
    uint height;
    float cAoMin;
    float cAoMax;
    float maxStructDelta;
    float maxBounceDelta;
    float maxSssDelta;
    float gToneMin;
    float gToneMax;
    float relEpsilon;
    float charbEpsilon;
    float gradWeight;
    float gradEpsilon;
    float sssBoostWeight;
    float contactBoostWeight;
    float regAo;
    float regStruct;
    float regBounce;
    float regSss;
    float regTone;
    float regRawZ;
    float gradClip;
    uint outputMode;
};

[[vk::push_constant]]
ConstantBuffer<PseudoTargetPC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<float4> gBaseColorHDR;
[[vk::binding(1, 0)]] StructuredBuffer<float4> gAlbedoRoughness;
[[vk::binding(2, 0)]] StructuredBuffer<uint>   gMaterialClassId;
[[vk::binding(3, 0)]] StructuredBuffer<float4> gPyr0;
[[vk::binding(4, 0)]] StructuredBuffer<float4> gTeacherHDR;
[[vk::binding(5, 0)]] StructuredBuffer<float>  gPredRawZ;
[[vk::binding(6, 0)]] RWStructuredBuffer<float> gOutPseudoTargets;
[[vk::binding(7, 0)]] RWStructuredBuffer<uint>  gLossAccumBits;

Cy3dgneResidualBounds loadBounds() {
    Cy3dgneResidualBounds b;
    b.cAoMin = pc.cAoMin;
    b.cAoMax = pc.cAoMax;
    b.maxStructDelta = pc.maxStructDelta;
    b.maxBounceDelta = pc.maxBounceDelta;
    b.maxSssDelta = pc.maxSssDelta;
    b.gToneMin = pc.gToneMin;
    b.gToneMax = pc.gToneMax;
    b.pad0 = 0.0;
    return b;
}

float4 evalPredColorAt(uint idx, Cy3dgneResidualBounds b, out Cy3dgneResidualPacket outRes) {
    float z[CY3DGNE_RESIDUAL_DIM];
    uint base = idx * CY3DGNE_RESIDUAL_DIM;
    [ForceUnroll]
    for (uint k = 0u; k < CY3DGNE_RESIDUAL_DIM; ++k) z[k] = gPredRawZ[base + k];
    outRes = cy3dgneDecodeBoundedResiduals(z, gMaterialClassId[idx], gBaseColorHDR[idx].w, b);
    return cy3dgneComposeEnhancedPixel(gBaseColorHDR[idx], gAlbedoRoughness[idx], outRes, 1.0, 1.0);
}

float computePixWeight(uint idx) {
    float4 base = gBaseColorHDR[idx];
    if (base.w <= 0.0) return 0.0;
    float w = 1.0;
    if (cy3dgneIsSssMaterial(gMaterialClassId[idx])) {
        w += pc.sssBoostWeight;
    }
    float cav0 = gPyr0[idx].z;
    float baseLum = cy3dgneRgbLuma(base.rgb);
    float gtLum = cy3dgneRgbLuma(gTeacherHDR[idx].rgb);
    if (cav0 > 0.05 || (baseLum > 0.05 && gtLum < baseLum * 0.80)) {
        w += pc.contactBoostWeight;
    }
    return w;
}

float relDenom(float4 gt) {
    return max(cy3dgneRgbLuma(gt.rgb), 0.0) + pc.relEpsilon;
}

float charbVal(float r, float eps) {
    return sqrt(r * r + eps * eps) - eps;
}

float charbGrad(float r, float eps) {
    return r / sqrt(r * r + eps * eps);
}

groupshared float sLossGroup[64];

// Predicted colour (rgb, valid) and teacher colour of the 8x8 group plus a 1-pixel border: every
// neighbour of the 4-edge gradient loss is decoded once per group instead of once per edge.
static const uint kTile = 10u;
groupshared float4 sPred[kTile * kTile];
groupshared float3 sTeacher[kTile * kTile];

uint tileIndex(uint3 ltid, int dx, int dy) {
    return uint(int(ltid.y) + 1 + dy) * kTile + uint(int(ltid.x) + 1 + dx);
}

[shader("compute")]
[numthreads(8, 8, 1)]
public void mainComputePseudoTargets(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID,
                                     uint3 ltid : SV_GroupThreadID, uint lidx : SV_GroupIndex) {
    uint x = tid.x;
    uint y = tid.y;
    float pixLoss = 0.0;

    if (pc.gradWeight > 0.0) { // dynamically uniform
        Cy3dgneResidualBounds bt = loadBounds();
        for (uint i = lidx; i < kTile * kTile; i += 64u) {
            int gx = int(gid.x * 8u + (i % kTile)) - 1;
            int gy = int(gid.y * 8u + (i / kTile)) - 1;
            float4 pred = float4(0.0, 0.0, 0.0, 0.0);
            float3 teacher = float3(0.0, 0.0, 0.0);
            if (gx >= 0 && gy >= 0 && gx < int(pc.width) && gy < int(pc.height)) {
                uint n = uint(gy) * pc.width + uint(gx);
                if (gBaseColorHDR[n].w > 0.0) {
                    Cy3dgneResidualPacket unused;
                    pred = float4(evalPredColorAt(n, bt, unused).rgb, 1.0);
                    teacher = gTeacherHDR[n].rgb;
                }
            }
            sPred[i] = pred;
            sTeacher[i] = teacher;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (x < pc.width && y < pc.height) {
        uint idx = y * pc.width + x;
        uint zBase = idx * CY3DGNE_RESIDUAL_DIM;
        float pixW = computePixWeight(idx);

        if (pixW <= 0.0) {
            [ForceUnroll]
            for (uint k = 0u; k < CY3DGNE_RESIDUAL_DIM; ++k) {
                gOutPseudoTargets[zBase + k] = (pc.outputMode != 0u) ? 0.0 : gPredRawZ[zBase + k];
            }
        } else {
            Cy3dgneResidualBounds b = loadBounds();
            Cy3dgneResidualPacket rp;
            float4 p = evalPredColorAt(idx, b, rp);
            float4 gt = gTeacherHDR[idx];
            float denom = relDenom(gt);

            // 1. HDR Relative Charbonnier color loss
            float3 r = (p.rgb - gt.rgb) / denom;
            float3 dI = float3(0.0, 0.0, 0.0);
            pixLoss += pixW * (1.0 / 3.0) * (charbVal(r.x, pc.charbEpsilon) +
                                             charbVal(r.y, pc.charbEpsilon) +
                                             charbVal(r.z, pc.charbEpsilon));
            dI.x += (pixW / (3.0 * denom)) * charbGrad(r.x, pc.charbEpsilon);
            dI.y += (pixW / (3.0 * denom)) * charbGrad(r.y, pc.charbEpsilon);
            dI.z += (pixW / (3.0 * denom)) * charbGrad(r.z, pc.charbEpsilon);

            // 2. Exact coupled 4-edge spatial gradient loss adjoint (pure gather, zero atomics)
            if (pc.gradWeight > 0.0) {
                float gw = pc.gradWeight / 3.0;

                uint tR = tileIndex(ltid, 1, 0);
                if (x + 1u < pc.width && sPred[tR].w > 0.0) {
                    float3 pr = sPred[tR].rgb;
                    float3 gtr = sTeacher[tR];
                    float3 u = ((pr - p.rgb) - (gtr - gt.rgb)) / denom;
                    pixLoss += gw * (charbVal(u.x, pc.gradEpsilon) +
                                     charbVal(u.y, pc.gradEpsilon) +
                                     charbVal(u.z, pc.gradEpsilon));
                    dI.x -= (gw / denom) * charbGrad(u.x, pc.gradEpsilon);
                    dI.y -= (gw / denom) * charbGrad(u.y, pc.gradEpsilon);
                    dI.z -= (gw / denom) * charbGrad(u.z, pc.gradEpsilon);
                }
                uint tL = tileIndex(ltid, -1, 0);
                if (x > 0u && sPred[tL].w > 0.0) {
                    float3 pl = sPred[tL].rgb;
                    float3 gtl = sTeacher[tL];
                    float denomL = max(cy3dgneRgbLuma(gtl), 0.0) + pc.relEpsilon;
                    float3 u = ((p.rgb - pl) - (gt.rgb - gtl)) / denomL;
                    dI.x += (gw / denomL) * charbGrad(u.x, pc.gradEpsilon);
                    dI.y += (gw / denomL) * charbGrad(u.y, pc.gradEpsilon);
                    dI.z += (gw / denomL) * charbGrad(u.z, pc.gradEpsilon);
                }
                uint tD = tileIndex(ltid, 0, 1);
                if (y + 1u < pc.height && sPred[tD].w > 0.0) {
                    float3 pd = sPred[tD].rgb;
                    float3 gtd = sTeacher[tD];
                    float3 u = ((pd - p.rgb) - (gtd - gt.rgb)) / denom;
                    pixLoss += gw * (charbVal(u.x, pc.gradEpsilon) +
                                     charbVal(u.y, pc.gradEpsilon) +
                                     charbVal(u.z, pc.gradEpsilon));
                    dI.x -= (gw / denom) * charbGrad(u.x, pc.gradEpsilon);
                    dI.y -= (gw / denom) * charbGrad(u.y, pc.gradEpsilon);
                    dI.z -= (gw / denom) * charbGrad(u.z, pc.gradEpsilon);
                }
                uint tU = tileIndex(ltid, 0, -1);
                if (y > 0u && sPred[tU].w > 0.0) {
                    float3 pu = sPred[tU].rgb;
                    float3 gtu = sTeacher[tU];
                    float denomU = max(cy3dgneRgbLuma(gtu), 0.0) + pc.relEpsilon;
                    float3 u = ((p.rgb - pu) - (gt.rgb - gtu)) / denomU;
                    dI.x += (gw / denomU) * charbGrad(u.x, pc.gradEpsilon);
                    dI.y += (gw / denomU) * charbGrad(u.y, pc.gradEpsilon);
                    dI.z += (gw / denomU) * charbGrad(u.z, pc.gradEpsilon);
                }
            }

            // 3. Exact chain rule through bounded residual composition + soft regularization
            float4 base = gBaseColorHDR[idx];
            float4 alb = gAlbedoRoughness[idx];
            float aoBias = cy3dgneComputeAoBias(b);
            float aoSpan = b.cAoMax - b.cAoMin;
            float gHalf = 0.5 * (b.gToneMax - b.gToneMin);
            float sssScale = cy3dgneIsSssMaterial(gMaterialClassId[idx]) ? b.maxSssDelta : 0.0;

            float z[CY3DGNE_RESIDUAL_DIM];
            [ForceUnroll]
            for (uint k = 0u; k < CY3DGNE_RESIDUAL_DIM; ++k) z[k] = gPredRawZ[zBase + k];

            float gZ[CY3DGNE_RESIDUAL_DIM];
            float3 gTone = float3(rp.r1.w, rp.r2.w, rp.r3.x);

            // z[0] -> c_ao
            {
                float sig = cy3dgneSafeSigmoid(z[0] + aoBias);
                float dcAo_dz = aoSpan * sig * (1.0 - sig);
                float aoDiff = rp.r0.x - 1.0;
                pixLoss += pc.regAo * aoDiff * aoDiff;
                float dL_dcAo = dot(dI, base.rgb * gTone) + 2.0 * pc.regAo * aoDiff;
                gZ[0] = dL_dcAo * dcAo_dz + 2.0 * pc.regRawZ * z[0];
            }

            // z[1..3] -> dS_struct
            float3 dS = rp.r0.yzw;
            float3 thS = tanh(float3(z[1], z[2], z[3]));
            float3 ddS_dz = b.maxStructDelta * (1.0 - thS * thS);
            pixLoss += pc.regStruct * dot(dS, dS);
            float3 gS = (dI + 2.0 * pc.regStruct * dS) * ddS_dz + 2.0 * pc.regRawZ * float3(z[1], z[2], z[3]);
            gZ[1] = gS.x; gZ[2] = gS.y; gZ[3] = gS.z;

            // z[4..6] -> dL_bounce
            float3 dB = rp.r1.xyz;
            float3 thB = tanh(float3(z[4], z[5], z[6]));
            float3 ddB_dz = b.maxBounceDelta * (1.0 - thB * thB);
            pixLoss += pc.regBounce * dot(dB, dB);
            float3 gB = (dI * alb.rgb + 2.0 * pc.regBounce * dB) * ddB_dz + 2.0 * pc.regRawZ * float3(z[4], z[5], z[6]);
            gZ[4] = gB.x; gZ[5] = gB.y; gZ[6] = gB.z;

            // z[7..9] -> dL_sss
            float3 dSss = rp.r2.xyz;
            float3 thSss = tanh(float3(z[7], z[8], z[9]));
            float3 ddSss_dz = sssScale * (1.0 - thSss * thSss);
            pixLoss += pc.regSss * dot(dSss, dSss);
            float3 gSss = (dI + 2.0 * pc.regSss * dSss) * ddSss_dz + 2.0 * pc.regRawZ * float3(z[7], z[8], z[9]);
            gZ[7] = gSss.x; gZ[8] = gSss.y; gZ[9] = gSss.z;

            // z[10..12] -> g_tone
            float3 thT = tanh(float3(z[10], z[11], z[12]));
            float3 dgT_dz = gHalf * (1.0 - thT * thT);
            float3 gtDiff = gTone - 1.0;
            pixLoss += pc.regTone * dot(gtDiff, gtDiff);
            float3 gT = (dI * base.rgb * rp.r0.x + 2.0 * pc.regTone * gtDiff) * dgT_dz +
                        2.0 * pc.regRawZ * float3(z[10], z[11], z[12]);
            gZ[10] = gT.x; gZ[11] = gT.y; gZ[12] = gT.z;

            [ForceUnroll]
            for (uint k = 0u; k < CY3DGNE_RESIDUAL_DIM; ++k) {
                pixLoss += pc.regRawZ * z[k] * z[k];
                float gk = gZ[k];
                if (pc.gradClip > 0.0) {
                    gk = clamp(gk, -pc.gradClip, pc.gradClip);
                }
                gOutPseudoTargets[zBase + k] = (pc.outputMode != 0u)
                    ? gk
                    : z[k] - (0.5 * float(CY3DGNE_RESIDUAL_DIM)) * gk;
            }
        }
    }

    sLossGroup[lidx] = pixLoss;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = 32u; stride > 0u; stride >>= 1u) {
        if (lidx < stride) {
            sLossGroup[lidx] += sLossGroup[lidx + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lidx == 0u) {
        float invN = 1.0 / float(max(pc.width * pc.height, 1u));
        cynnlAtomicAddFloat(gLossAccumBits, 0u, sLossGroup[0] * invN);
    }
}
