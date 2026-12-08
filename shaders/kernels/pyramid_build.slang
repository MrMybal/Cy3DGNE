// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT
//
// 4-Level 3D-Aware Spatial Pyramid Compute Kernels (1x, 2x, 4x, 8x)

module pyramid_build;

import cy3dgne;

struct PyramidPC {
    uint srcW;
    uint srcH;
    uint dstW;
    uint dstH;
    float depthToMeters; // host depth unit -> meters (levels 0 and 1)
    uint pad0;
    uint pad1;
    uint pad2;
};

[[vk::push_constant]]
ConstantBuffer<PyramidPC> pc;

#if !defined(CY3DGNE_PYR_DOWNSAMPLE)
// Level 0 (1x) & Level 1 (2x) bindings from G-Buffer
[[vk::binding(0, 0)]] StructuredBuffer<float4> gBaseColorHDR;
[[vk::binding(1, 0)]] StructuredBuffer<float4> gNormalMetallic;
[[vk::binding(2, 0)]] StructuredBuffer<float>  gDepth;
[[vk::binding(3, 0)]] StructuredBuffer<uint>   gMaterialClassId;
[[vk::binding(4, 0)]] RWStructuredBuffer<float4> gOutLevel0;
[[vk::binding(5, 0)]] RWStructuredBuffer<Cy3dgnePyramidTexel> gOutLevel1;
#else
// Downsample bindings (Level 1 -> Level 2, Level 2 -> Level 3)
[[vk::binding(0, 0)]] StructuredBuffer<Cy3dgnePyramidTexel> gSrcLevel;
[[vk::binding(1, 0)]] RWStructuredBuffer<Cy3dgnePyramidTexel> gDstLevel;
#endif

#if !defined(CY3DGNE_PYR_DOWNSAMPLE)
[shader("compute")]
[numthreads(8, 8, 1)]
public void mainPyramidLevel0(uint3 tid : SV_DispatchThreadID) {
    uint x = tid.x;
    uint y = tid.y;
    if (x >= pc.srcW || y >= pc.srcH) {
        return;
    }

    uint w = pc.srcW;
    uint h = pc.srcH;
    uint xm = (x > 0u) ? (x - 1u) : 0u;
    uint xp = (x + 1u < w) ? (x + 1u) : (w - 1u);
    uint ym = (y > 0u) ? (y - 1u) : 0u;
    uint yp = (y + 1u < h) ? (y + 1u) : (h - 1u);

    uint iC = y * w + x;
    uint iL = y * w + xm;
    uint iR = y * w + xp;
    uint iU = ym * w + x;
    uint iD = yp * w + x;

    float dC = gDepth[iC] * pc.depthToMeters;
    float dL = gDepth[iL] * pc.depthToMeters;
    float dR = gDepth[iR] * pc.depthToMeters;
    float dU = gDepth[iU] * pc.depthToMeters;
    float dD = gDepth[iD] * pc.depthToMeters;

    float avgD = 0.25 * (dL + dR + dU + dD);
    float minD = min(min(dL, dR), min(dU, dD));
    float maxD = max(max(dL, dR), max(dU, dD));
    float denomD = max(dC, 0.05);

    float depthGrad0 = tanh((maxD - minD) / denomD);
    float cavity0 = clamp(((dC - avgD) / denomD) * 4.0, -1.0, 1.0);

    float3 avgN = 0.2 * (gNormalMetallic[iC].xyz + gNormalMetallic[iL].xyz +
                         gNormalMetallic[iR].xyz + gNormalMetallic[iU].xyz +
                         gNormalMetallic[iD].xyz);
    float normalVar0 = clamp(1.0 - length(avgN), 0.0, 1.0);

    float localLuma0 = cy3dgneHdrLogCompress(cy3dgneRgbLuma(gBaseColorHDR[iC].rgb));
    gOutLevel0[iC] = float4(depthGrad0, normalVar0, cavity0, localLuma0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
public void mainPyramidLevel1(uint3 tid : SV_DispatchThreadID) {
    uint x = tid.x;
    uint y = tid.y;
    if (x >= pc.dstW || y >= pc.dstH) {
        return;
    }

    uint w = pc.srcW;
    uint h = pc.srcH;
    uint sx0 = min(x * 2u, w - 1u);
    uint sx1 = min(x * 2u + 1u, w - 1u);
    uint sy0 = min(y * 2u, h - 1u);
    uint sy1 = min(y * 2u + 1u, h - 1u);

    uint idx[4] = {
        sy0 * w + sx0,
        sy0 * w + sx1,
        sy1 * w + sx0,
        sy1 * w + sx1
    };

    float3 sumC = float3(0.0, 0.0, 0.0);
    float sumD = 0.0;
    float3 sssC = float3(0.0, 0.0, 0.0);
    float sssW = 0.0;
    float3 sumN = float3(0.0, 0.0, 0.0);
    float minD = 1e30;
    float maxD = -1e30;

    [ForceUnroll]
    for (int k = 0; k < 4; ++k) {
        uint p = idx[k];
        float3 c = clamp(gBaseColorHDR[p].rgb, 0.0, 64.0);
        sumC += c;
        float d = gDepth[p] * pc.depthToMeters;
        sumD += d;
        minD = min(minD, d);
        maxD = max(maxD, d);
        if (cy3dgneIsSssMaterial(gMaterialClassId[p])) {
            sssC += c;
            sssW += 1.0;
        }
        sumN += gNormalMetallic[p].xyz;
    }

    float meanD = 0.25 * sumD;
    Cy3dgnePyramidTexel o;
    o.meanColorDepth = float4(0.25 * sumC, meanD);
    o.sssColorWeight = float4(sssC, sssW);
    o.meanNormalGrad = float4(0.25 * sumN, tanh((maxD - minD) / max(meanD, 0.05)));
    gOutLevel1[y * pc.dstW + x] = o;
}
#else

[shader("compute")]
[numthreads(8, 8, 1)]
public void mainPyramidDownsample(uint3 tid : SV_DispatchThreadID) {
    uint x = tid.x;
    uint y = tid.y;
    if (x >= pc.dstW || y >= pc.dstH) {
        return;
    }

    uint sx0 = min(x * 2u, pc.srcW - 1u);
    uint sx1 = min(x * 2u + 1u, pc.srcW - 1u);
    uint sy0 = min(y * 2u, pc.srcH - 1u);
    uint sy1 = min(y * 2u + 1u, pc.srcH - 1u);

    Cy3dgnePyramidTexel a = gSrcLevel[sy0 * pc.srcW + sx0];
    Cy3dgnePyramidTexel b = gSrcLevel[sy0 * pc.srcW + sx1];
    Cy3dgnePyramidTexel c = gSrcLevel[sy1 * pc.srcW + sx0];
    Cy3dgnePyramidTexel d = gSrcLevel[sy1 * pc.srcW + sx1];

    Cy3dgnePyramidTexel o;
    o.meanColorDepth = 0.25 * (a.meanColorDepth + b.meanColorDepth + c.meanColorDepth + d.meanColorDepth);
    o.sssColorWeight = a.sssColorWeight + b.sssColorWeight + c.sssColorWeight + d.sssColorWeight;
    float3 meanN = 0.25 * (a.meanNormalGrad.xyz + b.meanNormalGrad.xyz + c.meanNormalGrad.xyz + d.meanNormalGrad.xyz);
    float minD = min(min(a.meanColorDepth.w, b.meanColorDepth.w), min(c.meanColorDepth.w, d.meanColorDepth.w));
    float maxD = max(max(a.meanColorDepth.w, b.meanColorDepth.w), max(c.meanColorDepth.w, d.meanColorDepth.w));
    float childGrad = 0.25 * (a.meanNormalGrad.w + b.meanNormalGrad.w + c.meanNormalGrad.w + d.meanNormalGrad.w);
    float spanGrad = tanh((maxD - minD) / max(o.meanColorDepth.w, 0.05));
    o.meanNormalGrad = float4(meanN, 0.5 * childGrad + 0.5 * spanGrad);
    gDstLevel[y * pc.dstW + x] = o;
}
#endif
