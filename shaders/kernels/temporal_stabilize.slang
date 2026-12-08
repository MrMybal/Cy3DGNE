// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT
//
// Temporal Stabilization of Residuals ONLY (Catmull-Rom 5-tap + Disocclusion Rejection + 3x3 Variance Clamp)
// Never touches or blurs baseColorHDR!

module temporal_stabilize;

import cy3dgne;

struct TemporalPC {
    uint width;
    uint height;
    uint useHistory;
    float historyAlpha;
    float depthRejectThreshold;
    float normalRejectThreshold;
    float varianceClampGamma;
    float depthToMeters; // host depth unit -> meters
};

[[vk::push_constant]]
ConstantBuffer<TemporalPC> pc;

[[vk::binding(0, 0)]]  StructuredBuffer<Cy3dgneResidualPacket>   gRawResiduals;
[[vk::binding(1, 0)]]  StructuredBuffer<Cy3dgneResidualPacket>   gPrevResiduals;
[[vk::binding(2, 0)]]  StructuredBuffer<float2>                  gMotionVectors;
[[vk::binding(3, 0)]]  StructuredBuffer<float>                   gDepth;
[[vk::binding(4, 0)]]  StructuredBuffer<float4>                  gPrevGeom;      // (normal.xyz, depth) of frame N-1
[[vk::binding(5, 0)]]  StructuredBuffer<float4>                  gNormalMetallic;
[[vk::binding(6, 0)]]  RWStructuredBuffer<float4>                gOutGeom;       // (normal.xyz, depth) of frame N
[[vk::binding(7, 0)]]  StructuredBuffer<uint>                    gMaterialClassId;
[[vk::binding(8, 0)]]  StructuredBuffer<uint>                    gPrevMaterialClassId;
[[vk::binding(9, 0)]]  RWStructuredBuffer<Cy3dgneResidualPacket> gOutStabilized;
[[vk::binding(10, 0)]] RWStructuredBuffer<uint>                  gOutMaterialClassId;

// 3x3 neighbourhood of an 8x8 group: 10x10 tile of raw residuals (clamp-to-edge, as the CPU path)
static const uint kTile = 10u;
groupshared float sTile[kTile * kTile * CY3DGNE_RESIDUAL_DIM];

void unpackPacket(Cy3dgneResidualPacket p, out float v[CY3DGNE_RESIDUAL_DIM]) {
    v[0]  = p.r0.x; v[1]  = p.r0.y; v[2]  = p.r0.z; v[3]  = p.r0.w;
    v[4]  = p.r1.x; v[5]  = p.r1.y; v[6]  = p.r1.z; v[7]  = p.r1.w;
    v[8]  = p.r2.x; v[9]  = p.r2.y; v[10] = p.r2.z; v[11] = p.r2.w;
    v[12] = p.r3.x;
}

Cy3dgneResidualPacket packPacket(float v[CY3DGNE_RESIDUAL_DIM], float validMask) {
    Cy3dgneResidualPacket p;
    p.r0 = float4(v[0], v[1], v[2], v[3]);
    p.r1 = float4(v[4], v[5], v[6], v[7]);
    p.r2 = float4(v[8], v[9], v[10], v[11]);
    p.r3 = float4(v[12], validMask, 0.0, 0.0);
    return p;
}

void samplePrevBilinear(float px, float py, uint w, uint h, out float dst[CY3DGNE_RESIDUAL_DIM]) {
    float gx = px - 0.5;
    float gy = py - 0.5;
    int x0 = int(floor(gx));
    int y0 = int(floor(gy));
    float tx = gx - float(x0);
    float ty = gy - float(y0);

    uint cx0 = uint(clamp(x0, 0, int(w) - 1));
    uint cx1 = uint(clamp(x0 + 1, 0, int(w) - 1));
    uint cy0 = uint(clamp(y0, 0, int(h) - 1));
    uint cy1 = uint(clamp(y0 + 1, 0, int(h) - 1));

    float v00[CY3DGNE_RESIDUAL_DIM], v10[CY3DGNE_RESIDUAL_DIM];
    float v01[CY3DGNE_RESIDUAL_DIM], v11[CY3DGNE_RESIDUAL_DIM];
    unpackPacket(gPrevResiduals[cy0 * w + cx0], v00);
    unpackPacket(gPrevResiduals[cy0 * w + cx1], v10);
    unpackPacket(gPrevResiduals[cy1 * w + cx0], v01);
    unpackPacket(gPrevResiduals[cy1 * w + cx1], v11);

    float ox = 1.0 - tx;
    float oy = 1.0 - ty;
    [ForceUnroll]
    for (uint k = 0u; k < CY3DGNE_RESIDUAL_DIM; ++k) {
        float top = v00[k] * ox + v10[k] * tx;
        float bot = v01[k] * ox + v11[k] * tx;
        dst[k] = top * oy + bot * ty;
    }
}

void sampleCatmullRom5Tap(float u, float v, uint w, uint h, out float outV[CY3DGNE_RESIDUAL_DIM]) {
    float sx = u * float(w);
    float sy = v * float(h);
    float tcX = floor(sx - 0.5) + 0.5;
    float tcY = floor(sy - 0.5) + 0.5;
    float fx = sx - tcX;
    float fy = sy - tcY;
    float fx2 = fx * fx, fx3 = fx2 * fx;
    float fy2 = fy * fy, fy3 = fy2 * fy;

    float w0x = -0.5 * fx3 + fx2 - 0.5 * fx;
    float w1x =  1.5 * fx3 - 2.5 * fx2 + 1.0;
    float w2x = -1.5 * fx3 + 2.0 * fx2 + 0.5 * fx;
    float w3x =  0.5 * fx3 - 0.5 * fx2;

    float w0y = -0.5 * fy3 + fy2 - 0.5 * fy;
    float w1y =  1.5 * fy3 - 2.5 * fy2 + 1.0;
    float w2y = -1.5 * fy3 + 2.0 * fy2 + 0.5 * fy;
    float w3y =  0.5 * fy3 - 0.5 * fy2;

    float w12x = w1x + w2x;
    float w12y = w1y + w2y;
    float off12x = (w12x > 1e-6) ? (w2x / w12x) : 0.0;
    float off12y = (w12y > 1e-6) ? (w2y / w12y) : 0.0;

    float t0x = tcX - 1.0, t3x = tcX + 2.0, t12x = tcX + off12x;
    float t0y = tcY - 1.0, t3y = tcY + 2.0, t12y = tcY + off12y;

    float sC[CY3DGNE_RESIDUAL_DIM], sU[CY3DGNE_RESIDUAL_DIM], sD[CY3DGNE_RESIDUAL_DIM];
    float sL[CY3DGNE_RESIDUAL_DIM], sR[CY3DGNE_RESIDUAL_DIM];
    samplePrevBilinear(t12x, t12y, w, h, sC);
    samplePrevBilinear(t12x, t0y,  w, h, sU);
    samplePrevBilinear(t12x, t3y,  w, h, sD);
    samplePrevBilinear(t0x,  t12y, w, h, sL);
    samplePrevBilinear(t3x,  t12y, w, h, sR);

    float wC = w12x * w12y;
    float wU = w12x * w0y;
    float wD = w12x * w3y;
    float wL = w0x  * w12y;
    float wR = w3x  * w12y;
    float invSum = 1.0 / max(wC + wU + wD + wL + wR, 1e-6);

    [ForceUnroll]
    for (uint k = 0u; k < CY3DGNE_RESIDUAL_DIM; ++k) {
        outV[k] = (sC[k] * wC + sU[k] * wU + sD[k] * wD + sL[k] * wL + sR[k] * wR) * invSum;
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
public void mainTemporalStabilize(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID,
                                  uint3 ltid : SV_GroupThreadID, uint lidx : SV_GroupIndex) {
    uint x = tid.x;
    uint y = tid.y;
    bool inRange = (x < pc.width && y < pc.height);
    uint idx = y * pc.width + x;

    // This frame's geometry becomes the next frame's disocclusion reference (replaces 3 buffer copies).
    if (inRange) {
        gOutGeom[idx] = float4(gNormalMetallic[idx].xyz, gDepth[idx] * pc.depthToMeters);
        gOutMaterialClassId[idx] = gMaterialClassId[idx];
    }

    if (pc.useHistory == 0u) { // dynamically uniform
        if (inRange) gOutStabilized[idx] = gRawResiduals[idx];
        return;
    }

    // Cooperative load of the 10x10 raw-residual tile (each texel read once instead of 9 times)
    for (uint i = lidx; i < kTile * kTile; i += 64u) {
        uint tx = i % kTile;
        uint ty = i / kTile;
        uint gx = uint(clamp(int(gid.x * 8u + tx) - 1, 0, int(pc.width) - 1));
        uint gy = uint(clamp(int(gid.y * 8u + ty) - 1, 0, int(pc.height) - 1));
        float v[CY3DGNE_RESIDUAL_DIM];
        unpackPacket(gRawResiduals[gy * pc.width + gx], v);
        [ForceUnroll]
        for (uint k = 0u; k < CY3DGNE_RESIDUAL_DIM; ++k) sTile[i * CY3DGNE_RESIDUAL_DIM + k] = v[k];
    }
    GroupMemoryBarrierWithGroupSync();
    if (!inRange) return;

    Cy3dgneResidualPacket curPkt = gRawResiduals[idx];
    if (curPkt.r3.y <= 0.0) {
        gOutStabilized[idx] = curPkt;
        return;
    }

    float currU = (float(x) + 0.5) / float(pc.width);
    float currV = (float(y) + 0.5) / float(pc.height);
    float2 mv = gMotionVectors[idx];
    float prevU = currU + mv.x;
    float prevV = currV + mv.y;

    // Out-of-screen rejection, written so that NaN / Inf motion vectors are rejected too
    if (!(prevU >= 0.0 && prevU <= 1.0 && prevV >= 0.0 && prevV <= 1.0)) {
        gOutStabilized[idx] = curPkt;
        return;
    }

    uint px = uint(clamp(int(floor(prevU * float(pc.width))), 0, int(pc.width) - 1));
    uint py = uint(clamp(int(floor(prevV * float(pc.height))), 0, int(pc.height) - 1));
    uint prevIdx = py * pc.width + px;

    if (gPrevMaterialClassId[prevIdx] != gMaterialClassId[idx]) {
        gOutStabilized[idx] = curPkt;
        return;
    }

    float4 prevGeom = gPrevGeom[prevIdx];
    float currD = gDepth[idx] * pc.depthToMeters;
    float prevD = prevGeom.w;
    float relDepthDiff = abs(currD - prevD) / max(currD, 0.05);
    float depthW = 1.0 - clamp(relDepthDiff / max(pc.depthRejectThreshold, 1e-4), 0.0, 1.0);

    float3 cn = gNormalMetallic[idx].xyz;
    float3 pn = prevGeom.xyz;
    float ndot = cn.x * pn.x + cn.y * pn.y + cn.z * pn.z;
    float normRange = max(1.0 - pc.normalRejectThreshold, 1e-4);
    float normW = clamp((ndot - pc.normalRejectThreshold) / normRange, 0.0, 1.0);

    float alpha = clamp(pc.historyAlpha, 0.0, 0.98) * depthW * normW;
    if (alpha <= 1e-4) {
        gOutStabilized[idx] = curPkt;
        return;
    }

    float mean[CY3DGNE_RESIDUAL_DIM];
    float m2[CY3DGNE_RESIDUAL_DIM];
    float nbMin[CY3DGNE_RESIDUAL_DIM];
    float nbMax[CY3DGNE_RESIDUAL_DIM];
    [ForceUnroll]
    for (uint k = 0u; k < CY3DGNE_RESIDUAL_DIM; ++k) {
        mean[k] = 0.0;
        m2[k] = 0.0;
        nbMin[k] = 1e30;
        nbMax[k] = -1e30;
    }

    for (uint dy = 0u; dy < 3u; ++dy) {
        for (uint dx = 0u; dx < 3u; ++dx) {
            uint t = ((ltid.y + dy) * kTile + (ltid.x + dx)) * CY3DGNE_RESIDUAL_DIM;
            [ForceUnroll]
            for (uint k = 0u; k < CY3DGNE_RESIDUAL_DIM; ++k) {
                float nv = sTile[t + k];
                mean[k] += nv;
                m2[k] += nv * nv;
                nbMin[k] = min(nbMin[k], nv);
                nbMax[k] = max(nbMax[k], nv);
            }
        }
    }

    float histV[CY3DGNE_RESIDUAL_DIM];
    sampleCatmullRom5Tap(prevU, prevV, pc.width, pc.height, histV);

    float curV[CY3DGNE_RESIDUAL_DIM];
    unpackPacket(curPkt, curV);

    float outV[CY3DGNE_RESIDUAL_DIM];
    static const float kInv9 = 1.0 / 9.0;
    [ForceUnroll]
    for (uint k = 0u; k < CY3DGNE_RESIDUAL_DIM; ++k) {
        float mu = mean[k] * kInv9;
        float var = max(m2[k] * kInv9 - mu * mu, 0.0);
        float sigma = sqrt(var);
        float lo = max(nbMin[k], mu - pc.varianceClampGamma * sigma);
        // mu can exceed nbMax by one rounding step on flat neighbourhoods (and gamma < 0 inverts
        // the window): keep lo <= hi, clamp() is undefined otherwise (same fix as temporal.cpp).
        float hi = max(lo, min(nbMax[k], mu + pc.varianceClampGamma * sigma));
        float clampedHist = clamp(histV[k], lo, hi);
        outV[k] = lerp(curV[k], clampedHist, alpha);
    }

    gOutStabilized[idx] = packPacket(outV, curPkt.r3.y);
}
