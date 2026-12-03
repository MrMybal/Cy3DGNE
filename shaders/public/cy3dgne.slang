// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT
//
// Public reusable Slang module for Cy3DGNE (Cy 3D-Guided Neural Enhancement):
//   import cy3dgne;

module cy3dgne;

public static const uint CY3DGNE_FEATURE_DIM = 48u;
public static const uint CY3DGNE_RESIDUAL_DIM = 13u;
public static const uint CY3DGNE_MATERIAL_COUNT = 5u;

public static const uint CY3DGNE_MAT_DIELECTRIC = 0u;
public static const uint CY3DGNE_MAT_METAL      = 1u;
public static const uint CY3DGNE_MAT_SKIN       = 2u;
public static const uint CY3DGNE_MAT_FOLIAGE    = 3u;
public static const uint CY3DGNE_MAT_FABRIC     = 4u;

public struct Cy3dgnePyramidTexel {
    public float4 meanColorDepth; // .rgb = mean linear HDR, .w = mean depth
    public float4 sssColorWeight; // .rgb = weighted SSS sum, .w = SSS weight sum
    public float4 meanNormalGrad; // .xyz = mean normal, .w = depthGrad
};

public struct Cy3dgneResidualBounds {
    public float cAoMin;
    public float cAoMax;
    public float maxStructDelta;
    public float maxBounceDelta;
    public float maxSssDelta;
    public float gToneMin;
    public float gToneMax;
    public float pad0;
};

public struct Cy3dgneResidualPacket {
    public float4 r0; // (cAo, dStruct.r, dStruct.g, dStruct.b)
    public float4 r1; // (dBounce.r, dBounce.g, dBounce.b, gTone.r)
    public float4 r2; // (dSss.r, dSss.g, dSss.b, gTone.g)
    public float4 r3; // (gTone.b, validMask, 0, 0)
};

public bool cy3dgneIsSssMaterial(uint matId) {
    return (matId == CY3DGNE_MAT_SKIN) || (matId == CY3DGNE_MAT_FOLIAGE);
}

public float cy3dgneRgbLuma(float3 rgb) {
    return 0.2126 * rgb.x + 0.7152 * rgb.y + 0.0722 * rgb.z;
}

public float cy3dgneHdrLogCompress(float x) {
    static const float kInvLog17 = 1.0 / 2.833213344;
    float v = isfinite(x) ? max(x, 0.0) : 0.0;
    return log(1.0 + v) * kInvLog17;
}

public float cy3dgneSafeSigmoid(float x) {
    if (x >= 0.0) {
        float z = exp(-x);
        return 1.0 / (1.0 + z);
    }
    float z = exp(x);
    return z / (1.0 + z);
}

public float cy3dgneComputeAoBias(Cy3dgneResidualBounds b) {
    float span = max(b.cAoMax - b.cAoMin, 1e-5);
    float p = clamp((1.0 - b.cAoMin) / span, 1e-4, 1.0 - 1e-4);
    return log(p / (1.0 - p));
}

public Cy3dgneResidualPacket cy3dgneIdentityResidual(float validMask) {
    Cy3dgneResidualPacket p;
    p.r0 = float4(1.0, 0.0, 0.0, 0.0);
    p.r1 = float4(0.0, 0.0, 0.0, 1.0);
    p.r2 = float4(0.0, 0.0, 0.0, 1.0);
    p.r3 = float4(1.0, validMask, 0.0, 0.0);
    return p;
}

public Cy3dgneResidualPacket cy3dgneDecodeBoundedResiduals(
    float rawZ[CY3DGNE_RESIDUAL_DIM],
    uint matId,
    float validMask,
    Cy3dgneResidualBounds b)
{
    if (validMask <= 0.0) {
        return cy3dgneIdentityResidual(0.0);
    }

    float z0  = isfinite(rawZ[0])  ? rawZ[0]  : 0.0;
    float z1  = isfinite(rawZ[1])  ? rawZ[1]  : 0.0;
    float z2  = isfinite(rawZ[2])  ? rawZ[2]  : 0.0;
    float z3  = isfinite(rawZ[3])  ? rawZ[3]  : 0.0;
    float z4  = isfinite(rawZ[4])  ? rawZ[4]  : 0.0;
    float z5  = isfinite(rawZ[5])  ? rawZ[5]  : 0.0;
    float z6  = isfinite(rawZ[6])  ? rawZ[6]  : 0.0;
    float z7  = isfinite(rawZ[7])  ? rawZ[7]  : 0.0;
    float z8  = isfinite(rawZ[8])  ? rawZ[8]  : 0.0;
    float z9  = isfinite(rawZ[9])  ? rawZ[9]  : 0.0;
    float z10 = isfinite(rawZ[10]) ? rawZ[10] : 0.0;
    float z11 = isfinite(rawZ[11]) ? rawZ[11] : 0.0;
    float z12 = isfinite(rawZ[12]) ? rawZ[12] : 0.0;

    float aoBias = cy3dgneComputeAoBias(b);
    float cAo = b.cAoMin + (b.cAoMax - b.cAoMin) * cy3dgneSafeSigmoid(z0 + aoBias);

    float3 dS = b.maxStructDelta * tanh(float3(z1, z2, z3));
    float3 dB = b.maxBounceDelta * tanh(float3(z4, z5, z6));
    float sssScale = cy3dgneIsSssMaterial(matId) ? b.maxSssDelta : 0.0;
    float3 dSss = sssScale * tanh(float3(z7, z8, z9));

    float gMid = 0.5 * (b.gToneMin + b.gToneMax);
    float gHalf = 0.5 * (b.gToneMax - b.gToneMin);
    float3 gT = gMid + gHalf * tanh(float3(z10, z11, z12));

    Cy3dgneResidualPacket p;
    p.r0 = float4(cAo, dS.x, dS.y, dS.z);
    p.r1 = float4(dB.x, dB.y, dB.z, gT.x);
    p.r2 = float4(dSss.x, dSss.y, dSss.z, gT.y);
    p.r3 = float4(gT.z, 1.0, 0.0, 0.0);
    return p;
}

public Cy3dgneResidualPacket cy3dgneBlendResiduals(
    Cy3dgneResidualPacket a,
    Cy3dgneResidualPacket b,
    float alpha)
{
    float t = clamp(alpha, 0.0, 1.0);
    Cy3dgneResidualPacket o;
    o.r0 = lerp(a.r0, b.r0, t);
    o.r1 = lerp(a.r1, b.r1, t);
    o.r2 = lerp(a.r2, b.r2, t);
    o.r3 = lerp(a.r3, b.r3, t);
    o.r3.y = a.r3.y;
    return o;
}

// Exact deterministic composition (guaranteed bit-exact passthrough at s==0 && tau==0)
public float4 cy3dgneComposeEnhancedPixel(
    float4 baseColorHDR,
    float4 albedoRoughness,
    Cy3dgneResidualPacket res,
    float structureIntensity,
    float toneIntensity)
{
    if (structureIntensity == 0.0 && toneIntensity == 0.0) {
        return baseColorHDR;
    }
    if (res.r3.y <= 0.0 || baseColorHDR.w <= 0.0) {
        return baseColorHDR;
    }

    float s = clamp(structureIntensity, 0.0, 1.0);
    float tau = clamp(toneIntensity, 0.0, 1.0);

    float aoMul = 1.0 + (res.r0.x - 1.0) * s;
    float3 gTone = float3(res.r1.w, res.r2.w, res.r3.x);
    float3 gMul = 1.0 + (gTone - 1.0) * tau;

    float3 outRgb = baseColorHDR.rgb * aoMul * gMul
                  + s * res.r0.yzw
                  + tau * (albedoRoughness.rgb * res.r1.xyz + res.r2.xyz);
    return float4(outRgb, baseColorHDR.w);
}

public Cy3dgnePyramidTexel cy3dgneSamplePyramidBilinear(
    StructuredBuffer<Cy3dgnePyramidTexel> level,
    uint w,
    uint h,
    float u,
    float v)
{
    float fx = clamp(u, 0.0, 1.0) * float(w) - 0.5;
    float fy = clamp(v, 0.0, 1.0) * float(h) - 0.5;
    int x0 = int(floor(fx));
    int y0 = int(floor(fy));
    float tx = fx - float(x0);
    float ty = fy - float(y0);

    uint cx0 = uint(clamp(x0, 0, int(w) - 1));
    uint cx1 = uint(clamp(x0 + 1, 0, int(w) - 1));
    uint cy0 = uint(clamp(y0, 0, int(h) - 1));
    uint cy1 = uint(clamp(y0 + 1, 0, int(h) - 1));

    Cy3dgnePyramidTexel t00 = level[cy0 * w + cx0];
    Cy3dgnePyramidTexel t10 = level[cy0 * w + cx1];
    Cy3dgnePyramidTexel t01 = level[cy1 * w + cx0];
    Cy3dgnePyramidTexel t11 = level[cy1 * w + cx1];

    Cy3dgnePyramidTexel o;
    o.meanColorDepth = lerp(lerp(t00.meanColorDepth, t10.meanColorDepth, tx),
                            lerp(t01.meanColorDepth, t11.meanColorDepth, tx), ty);
    o.sssColorWeight = lerp(lerp(t00.sssColorWeight, t10.sssColorWeight, tx),
                            lerp(t01.sssColorWeight, t11.sssColorWeight, tx), ty);
    o.meanNormalGrad = lerp(lerp(t00.meanNormalGrad, t10.meanNormalGrad, tx),
                            lerp(t01.meanNormalGrad, t11.meanNormalGrad, tx), ty);
    return o;
}

public void cy3dgnePackPyramidLevelFeatures(
    uint baseOff,
    float d,
    float denomD,
    bool isSss,
    Cy3dgnePyramidTexel t,
    Cy3dgnePyramidTexel colT,
    inout float feat[CY3DGNE_FEATURE_DIM])
{
    feat[baseOff + 0u] = cy3dgneHdrLogCompress(colT.meanColorDepth.x);
    feat[baseOff + 1u] = cy3dgneHdrLogCompress(colT.meanColorDepth.y);
    feat[baseOff + 2u] = cy3dgneHdrLogCompress(colT.meanColorDepth.z);
    feat[baseOff + 3u] = clamp(((d - t.meanColorDepth.w) / denomD) * 2.5, -1.0, 1.0);
    feat[baseOff + 4u] = t.meanNormalGrad.w;
    float nLen = length(t.meanNormalGrad.xyz);
    feat[baseOff + 5u] = clamp(1.0 - nLen, 0.0, 1.0);

    if (isSss && t.sssColorWeight.w > 1e-4) {
        float invW = 1.0 / t.sssColorWeight.w;
        feat[baseOff + 6u] = cy3dgneHdrLogCompress(t.sssColorWeight.x * invW);
        feat[baseOff + 7u] = cy3dgneHdrLogCompress(t.sssColorWeight.y * invW);
        feat[baseOff + 8u] = cy3dgneHdrLogCompress(t.sssColorWeight.z * invW);
    } else {
        feat[baseOff + 6u] = 0.0;
        feat[baseOff + 7u] = 0.0;
        feat[baseOff + 8u] = 0.0;
    }
}

public void cy3dgneExtractPixelFeatures(
    uint x, uint y,
    uint width, uint height,
    uint w1, uint h1,
    uint w2, uint h2,
    uint w3, uint h3,
    float4 col,
    float4 albR,
    float4 normM,
    float d,
    uint matId,
    float4 l0,
    StructuredBuffer<Cy3dgnePyramidTexel> pyr1,
    StructuredBuffer<Cy3dgnePyramidTexel> pyr2,
    StructuredBuffer<Cy3dgnePyramidTexel> pyr3,
    out float feat[CY3DGNE_FEATURE_DIM])
{
    bool isSss = cy3dgneIsSssMaterial(matId);

    feat[0] = cy3dgneHdrLogCompress(col.x);
    feat[1] = cy3dgneHdrLogCompress(col.y);
    feat[2] = cy3dgneHdrLogCompress(col.z);
    feat[3] = cy3dgneHdrLogCompress(cy3dgneRgbLuma(col.rgb));

    feat[4] = clamp(albR.x, 0.0, 1.0);
    feat[5] = clamp(albR.y, 0.0, 1.0);
    feat[6] = clamp(albR.z, 0.0, 1.0);
    feat[7] = clamp(albR.w, 0.0, 1.0);
    feat[8] = clamp(normM.w, 0.0, 1.0);

    feat[9]  = clamp(normM.x, -1.0, 1.0);
    feat[10] = clamp(normM.y, -1.0, 1.0);
    feat[11] = clamp(normM.z, -1.0, 1.0);
    feat[12] = 1.0 / (1.0 + max(d, 0.0));

    [ForceUnroll]
    for (uint m = 0u; m < CY3DGNE_MATERIAL_COUNT; ++m) {
        feat[13u + m] = (matId == m) ? 1.0 : 0.0;
    }

    feat[18] = l0.x;
    feat[19] = l0.y;
    feat[20] = l0.z;

    float u = (float(x) + 0.5) / float(width);
    float v = (float(y) + 0.5) / float(height);
    float denomD = max(d, 0.05);

    Cy3dgnePyramidTexel p1 = cy3dgneSamplePyramidBilinear(pyr1, w1, h1, u, v);
    cy3dgnePackPyramidLevelFeatures(21u, d, denomD, isSss, p1, p1, feat);

    Cy3dgnePyramidTexel p2 = cy3dgneSamplePyramidBilinear(pyr2, w2, h2, u, v);
    cy3dgnePackPyramidLevelFeatures(30u, d, denomD, isSss, p2, p2, feat);

    Cy3dgnePyramidTexel p3 = cy3dgneSamplePyramidBilinear(pyr3, w3, h3, u, v);
    float dirU = clamp(u + normM.x * (2.5 / float(w3)), 0.0, 1.0);
    float dirV = clamp(v - normM.y * (2.5 / float(h3)), 0.0, 1.0);
    Cy3dgnePyramidTexel p3Dir = cy3dgneSamplePyramidBilinear(pyr3, w3, h3, dirU, dirV);
    cy3dgnePackPyramidLevelFeatures(39u, d, denomD, isSss, p3, p3Dir, feat);
}

public Cy3dgneResidualPacket cy3dgneComputeAnalyticalResiduals(
    float feat[CY3DGNE_FEATURE_DIM],
    float4 baseColorHDR,
    float4 albedoRoughness,
    float4 normalMetallic,
    uint matId,
    Cy3dgneResidualBounds bounds)
{
    if (baseColorHDR.w <= 0.0) {
        return cy3dgneIdentityResidual(0.0);
    }

    float cav0 = max(feat[20], 0.0);
    float cav1 = max(feat[24], 0.0);
    float cav2 = max(feat[33], 0.0);
    float nvar0 = feat[19];
    float nvar1 = feat[26];
    float nvar2 = feat[35];

    float occ = clamp(0.50 * cav0 + 0.45 * cav1 + 0.35 * cav2 +
                      0.30 * nvar0 + 0.25 * nvar1 + 0.20 * nvar2, 0.0, 0.75);
    float cAo = clamp(1.0 - 0.65 * occ, bounds.cAoMin, bounds.cAoMax);

    float3 dS = float3(0.0, 0.0, 0.0);
    float nz = clamp(abs(normalMetallic.z), 0.0, 1.0);
    float fresnel = (1.0 - nz) * (1.0 - nz) * (1.0 - nz);
    float lum = cy3dgneRgbLuma(baseColorHDR.rgb);

    if (matId == CY3DGNE_MAT_FABRIC) {
        float sheen = 0.14 * fresnel * (0.25 + lum);
        dS = sheen * (0.5 + 0.5 * albedoRoughness.rgb);
    } else if (matId == CY3DGNE_MAT_METAL) {
        float specBoost = 0.12 * (1.0 - albedoRoughness.w) * (0.3 * fresnel + 0.5 * nvar0);
        dS = specBoost * albedoRoughness.rgb;
    }
    dS = clamp(dS, -bounds.maxStructDelta, bounds.maxStructDelta);

    static const float kLog17 = 2.833213344;
    float3 p2 = max(exp(clamp(float3(feat[30], feat[31], feat[32]), 0.0, 2.0) * kLog17) - 1.0, 0.0);
    float3 p3 = max(exp(clamp(float3(feat[39], feat[40], feat[41]), 0.0, 2.0) * kLog17) - 1.0, 0.0);
    float diffuseScale = (1.0 - normalMetallic.w) * 0.20;
    float3 dB = clamp((0.35 * p2 + 0.65 * p3) * diffuseScale, -bounds.maxBounceDelta, bounds.maxBounceDelta);

    float3 dSss = float3(0.0, 0.0, 0.0);
    if (cy3dgneIsSssMaterial(matId)) {
        float3 s2 = max(exp(clamp(float3(feat[36], feat[37], feat[38]), 0.0, 2.0) * kLog17) - 1.0, 0.0);
        float3 s3 = max(exp(clamp(float3(feat[45], feat[46], feat[47]), 0.0, 2.0) * kLog17) - 1.0, 0.0);
        float3 sss = 0.45 * s2 + 0.55 * s3;
        float wrap = clamp(0.45 + 0.55 * (1.0 - nz), 0.0, 1.0);
        if (matId == CY3DGNE_MAT_SKIN) {
            dSss = float3(0.34, 0.14, 0.07) * wrap * max(sss - 0.35 * baseColorHDR.rgb, 0.0);
        } else {
            dSss = float3(0.18, 0.32, 0.08) * wrap * max(sss - 0.30 * baseColorHDR.rgb, 0.0);
        }
        dSss = clamp(dSss, -bounds.maxSssDelta, bounds.maxSssDelta);
    }

    float lumDelta = tanh((feat[3] - 0.35) * 1.5);
    float gTone = clamp(1.0 + 0.05 * lumDelta, bounds.gToneMin, bounds.gToneMax);

    Cy3dgneResidualPacket p;
    p.r0 = float4(cAo, dS.x, dS.y, dS.z);
    p.r1 = float4(dB.x, dB.y, dB.z, gTone);
    p.r2 = float4(dSss.x, dSss.y, dSss.z, gTone);
    p.r3 = float4(gTone, 1.0, 0.0, 0.0);
    return p;
}
