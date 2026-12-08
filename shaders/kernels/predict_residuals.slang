// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT
//
// Fused Zero-Copy Inline PredictResiduals Compute Kernels:
//   - mainPredictResidualsFp16       (CyNNL 0.3 inline contract: cynnlEvalInlineFp16)
//   - mainPredictResidualsDp4a       (CyNNL 0.3 inline contract: cynnlEvalInlineDp4a)
//   - mainPredictResidualsCoopMat    (Cy3DGNE 16x16x16 CoopMat GEMM, identity encoding, W<=64)
//   - mainPredictResidualsCoopVec    (CyNNL 0.3 inline contract: cynnlEvalInlineCoopVec)
//   - mainPredictResidualsAnalytical (zero-MLP analytical Contact AO + SSS + tonal polish)
//   - mainBlendResiduals             (Multi-Model A/B live blending)
//   - mainExtractFeaturesOnly        (48-D feature export for GPU distillation training)
//
// Every 1D kernel is dispatched with cynnl::vk::ComputeKernel::dispatchLinear() (group count folded
// under maxComputeWorkGroupCount[0]) and recovers its pixel with cynnlLinearThreadIndex().

module predict_residuals;

import cynnl;
import cy3dgne;
#if defined(CY3DGNE_ENABLE_COOPVEC) || defined(CY3DGNE_ENABLE_COOPMAT)
import cynnl_coopvec; // CynnlCoopLayerMeta (mirrored by cynnl::vk::CoopLayerMeta, shader_types.hpp)
#endif
#ifdef CY3DGNE_ENABLE_COOPMAT
using namespace linalg;
#endif

struct PredictPC {
    uint width;
    uint height;
    uint w1;
    uint h1;
    uint w2;
    uint h2;
    uint w3;
    uint h3;
    uint numLayers;
    uint hiddenWidth;
    uint useOptimalLayout;
    float blendAlpha;
    float leakyAlpha;
    float cAoMin;
    float cAoMax;
    float maxStructDelta;
    float maxBounceDelta;
    float maxSssDelta;
    float gToneMin;
    float gToneMax;
    float depthToMeters; // host depth unit -> meters
};

[[vk::push_constant]]
ConstantBuffer<PredictPC> pc;

#if defined(CY3DGNE_MODE_BLEND)
[[vk::binding(0, 0)]] StructuredBuffer<Cy3dgneResidualPacket>   gInResA;
[[vk::binding(1, 0)]] StructuredBuffer<Cy3dgneResidualPacket>   gInResB;
[[vk::binding(2, 0)]] RWStructuredBuffer<Cy3dgneResidualPacket> gOutResBlend;
#else
// Common G-Buffer + 4-level Pyramid bindings [0..8]
[[vk::binding(0, 0)]] StructuredBuffer<float4>              gBaseColorHDR;
[[vk::binding(1, 0)]] StructuredBuffer<float4>              gAlbedoRoughness;
[[vk::binding(2, 0)]] StructuredBuffer<float4>              gNormalMetallic;
[[vk::binding(3, 0)]] StructuredBuffer<float>               gDepth;
[[vk::binding(4, 0)]] StructuredBuffer<uint>                gMaterialClassId;
[[vk::binding(5, 0)]] StructuredBuffer<float4>              gPyr0;
[[vk::binding(6, 0)]] StructuredBuffer<Cy3dgnePyramidTexel> gPyr1;
[[vk::binding(7, 0)]] StructuredBuffer<Cy3dgnePyramidTexel> gPyr2;
[[vk::binding(8, 0)]] StructuredBuffer<Cy3dgnePyramidTexel> gPyr3;

#if defined(CY3DGNE_MODE_EXTRACT)
[[vk::binding(9, 0)]] RWStructuredBuffer<float>             gOutFeatures;
#else
// Output residuals [9]
[[vk::binding(9, 0)]] RWStructuredBuffer<Cy3dgneResidualPacket> gOutResiduals;
#endif

// CyNNL inline contract [10..]: descriptor, then InlineInferBindings::forPath(<path>) in order.
#if defined(CY3DGNE_MODE_FP16)
[[vk::binding(10, 0)]] StructuredBuffer<CynnlInlineEvalDesc>    gDesc;
[[vk::binding(11, 0)]] StructuredBuffer<CynnlEncodingSliceDesc> gSlices;
[[vk::binding(12, 0)]] StructuredBuffer<CynnlGridLevelDesc>     gGridLevels;
[[vk::binding(13, 0)]] ByteAddressBuffer                        gEncParamsFp16;
[[vk::binding(14, 0)]] StructuredBuffer<CynnlLayerDesc>         gLayers;
[[vk::binding(15, 0)]] ByteAddressBuffer                        gMlpFp16;
#elif defined(CY3DGNE_MODE_DP4A)
[[vk::binding(10, 0)]] StructuredBuffer<CynnlInlineEvalDesc>    gDesc;
[[vk::binding(11, 0)]] StructuredBuffer<CynnlEncodingSliceDesc> gSlices;
[[vk::binding(12, 0)]] StructuredBuffer<CynnlGridLevelDesc>     gGridLevels;
[[vk::binding(13, 0)]] ByteAddressBuffer                        gEncParamsFp16;
[[vk::binding(14, 0)]] StructuredBuffer<CynnlLayerDesc>         gLayers;
[[vk::binding(15, 0)]] ByteAddressBuffer                        gInt8Weights;
[[vk::binding(16, 0)]] StructuredBuffer<float>                  gInt8Scales;
[[vk::binding(17, 0)]] StructuredBuffer<float>                  gMlpFloatParams;
#elif defined(CY3DGNE_ENABLE_COOPVEC)
[[vk::binding(10, 0)]] StructuredBuffer<CynnlInlineEvalDesc>    gDesc;
[[vk::binding(11, 0)]] StructuredBuffer<CynnlEncodingSliceDesc> gSlices;
[[vk::binding(12, 0)]] StructuredBuffer<CynnlGridLevelDesc>     gGridLevels;
[[vk::binding(13, 0)]] ByteAddressBuffer                        gEncParamsFp16;
[[vk::binding(14, 0)]] StructuredBuffer<CynnlCoopLayerMeta>     gCoopLayers;
[[vk::binding(15, 0)]] ByteAddressBuffer                        gCoopWeightBytes;
[[vk::binding(16, 0)]] ByteAddressBuffer                        gCoopBiasBytes;
#elif defined(CY3DGNE_ENABLE_COOPMAT)
// Row-major FP16 copy of the CoopVec weights (CyNNL's own buffer, or Cy3DGNE's copy when CyNNL keeps
// it in InferencingOptimal layout), CoopVec layer metadata and biases.
[[vk::binding(10, 0)]] StructuredBuffer<CynnlCoopLayerMeta> gCoopLayers;
[[vk::binding(11, 0)]] RWStructuredBuffer<half>             gCoopWeights;
[[vk::binding(12, 0)]] StructuredBuffer<half>               gCoopBiases;
#endif
#endif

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

CynnlActivationParams loadActParams() {
    CynnlActivationParams ap;
    ap.leakyAlpha = pc.leakyAlpha;
    ap.softplusBeta = 1.0;
    ap.safeExpMaxLog = 10.0;
    return ap;
}

#if defined(CY3DGNE_MODE_FP16) || defined(CY3DGNE_MODE_DP4A)
// Shared front end of the inline neural paths: 48-D features of pixel idx into the CyNNL input vector.
// Returns false for invalid (background) pixels, whose identity residual is already written.
bool loadNetworkInput(uint idx, out float4 col, out uint matId, out float inVec[CYNNL_MAX_HIDDEN]) {
    uint y = idx / pc.width;
    uint x = idx - y * pc.width;
    col = gBaseColorHDR[idx];
    matId = gMaterialClassId[idx];
    [ForceUnroll]
    for (uint i = 0u; i < CYNNL_MAX_HIDDEN; ++i) inVec[i] = 0.0;
    if (col.w <= 0.0) {
        gOutResiduals[idx] = cy3dgneIdentityResidual(0.0);
        return false;
    }
    float feat[CY3DGNE_FEATURE_DIM];
    cy3dgneExtractPixelFeatures(
        x, y, pc.width, pc.height, pc.w1, pc.h1, pc.w2, pc.h2, pc.w3, pc.h3,
        col, gAlbedoRoughness[idx], gNormalMetallic[idx], gDepth[idx] * pc.depthToMeters, matId,
        gPyr0[idx], gPyr1, gPyr2, gPyr3, feat);
    [ForceUnroll]
    for (uint i = 0u; i < CY3DGNE_FEATURE_DIM; ++i) inVec[i] = feat[i];
    return true;
}

void storeNetworkOutput(uint idx, float4 col, uint matId, float outVec[CYNNL_MAX_HIDDEN]) {
    float rawZ[CY3DGNE_RESIDUAL_DIM];
    [ForceUnroll]
    for (uint k = 0u; k < CY3DGNE_RESIDUAL_DIM; ++k) rawZ[k] = outVec[k];
    gOutResiduals[idx] = cy3dgneDecodeBoundedResiduals(rawZ, matId, col.w, loadBounds());
}
#endif

#if defined(CY3DGNE_MODE_FP16)
[shader("compute")]
[numthreads(64, 1, 1)]
public void mainPredictResidualsFp16(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint idx = cynnlLinearThreadIndex(gid, ltid, 64u);
    if (idx >= pc.width * pc.height) return;

    float4 col;
    uint matId;
    float inVec[CYNNL_MAX_HIDDEN];
    if (!loadNetworkInput(idx, col, matId, inVec)) return;

    float outVec[CYNNL_MAX_HIDDEN];
    cynnlEvalInlineFp16(gDesc[0], 0u, gSlices, gGridLevels, gEncParamsFp16, gLayers, gMlpFp16, inVec, outVec);
    storeNetworkOutput(idx, col, matId, outVec);
}
#endif

#if defined(CY3DGNE_MODE_DP4A) && defined(CY3DGNE_DP4A_W)
// Identity(48) -> MLP (hidden width CY3DGNE_DP4A_W, one shader variant per width) -> 13 outputs.
// The generic cynnlEvalInlineDp4a goes through float[128] vectors indexed at run time (encoding,
// first and output layers) and its dispatcher instantiates every width up to 64, so the driver
// allocates registers for the widest one. Here every dimension is a compile-time constant: all
// activations stay in registers and the weight rows are read 16 bytes at a time. The arithmetic is
// the one of cynnlMlpEvalDp4a / cynnlMlpEvalDp4aW (same per-sample INT8 activation scale, same
// rounding, same accumulation order). The host selects this kernel only for identity48 models whose
// hidden width matches the variant (the INT8 row stride of the first layer is then 48 bytes and the
// one of the other layers is W bytes, see CyNNL network_vk.cpp).
#define DP4A_W CY3DGNE_DP4A_W

// INT8 activation scale of a vector (cynnlMlpEvalDp4a: m = max |x|, scale = m / 127 or 1).
float cy3dgneActScale(float maxAct) {
    return (maxAct > 1e-8) ? (maxAct / 127.0) : 1.0;
}

// Dense INT8 layer y[o] = act(dot(Wq[o], xq) * wScale[o] * actScale + b[o]) for o < OUT.
// rowBytes = IN (multiple of 16), xPacked holds IN / 4 packed INT8 activations.
void cy3dgneDp4aLayer<let IN : int, let OUT : int>(
    CynnlLayerDesc lay, CynnlActivationParams ap, uint xPacked[IN / 4], float actScale, out float y[OUT])
{
    uint wByteBase = lay.quantWeightByteOff;
    bool useBias = (lay.useBias != 0u);
    [ForceUnroll]
    for (int o = 0; o < OUT; ++o) {
        int acc = 0;
        uint rowByteOff = wByteBase + uint(o * IN);
        [ForceUnroll]
        for (int kv = 0; kv < IN / 16; ++kv) {
            uint4 w = gInt8Weights.Load4(rowByteOff + uint(16 * kv));
            acc = dot4add_i8packed(w.x, xPacked[4 * kv + 0], acc);
            acc = dot4add_i8packed(w.y, xPacked[4 * kv + 1], acc);
            acc = dot4add_i8packed(w.z, xPacked[4 * kv + 2], acc);
            acc = dot4add_i8packed(w.w, xPacked[4 * kv + 3], acc);
        }
        float v = float(acc) * (gInt8Scales[lay.quantScaleOffset + uint(o)] * actScale);
        if (useBias) {
            v += gMlpFloatParams[lay.biasOffset + uint(o)];
        }
        y[o] = cynnlActivateForward(lay.activation, v, ap);
    }
}

// Quantizes x[N] with its own per-sample scale and packs it 4 values per uint.
float cy3dgnePackActivations<let N : int>(float x[N], out uint xPacked[N / 4]) {
    float maxAct = 0.0;
    [ForceUnroll]
    for (int i = 0; i < N; ++i) maxAct = max(maxAct, abs(x[i]));
    float actScale = cy3dgneActScale(maxAct);
    float invActScale = 1.0 / actScale;
    [ForceUnroll]
    for (int kv = 0; kv < N / 4; ++kv) {
        xPacked[kv] = cynnlPackInt8x4(cynnlQuantizeInt8(x[4 * kv + 0], invActScale),
                                      cynnlQuantizeInt8(x[4 * kv + 1], invActScale),
                                      cynnlQuantizeInt8(x[4 * kv + 2], invActScale),
                                      cynnlQuantizeInt8(x[4 * kv + 3], invActScale));
    }
    return actScale;
}

[shader("compute")]
[numthreads(64, 1, 1)]
public void mainPredictResidualsDp4a48(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint idx = cynnlLinearThreadIndex(gid, ltid, 64u);
    if (idx >= pc.width * pc.height) return;

    uint y = idx / pc.width;
    uint x = idx - y * pc.width;
    float4 col = gBaseColorHDR[idx];
    uint matId = gMaterialClassId[idx];
    if (col.w <= 0.0) {
        gOutResiduals[idx] = cy3dgneIdentityResidual(0.0);
        return;
    }

    float feat[CY3DGNE_FEATURE_DIM];
    cy3dgneExtractPixelFeatures(
        x, y, pc.width, pc.height, pc.w1, pc.h1, pc.w2, pc.h2, pc.w3, pc.h3,
        col, gAlbedoRoughness[idx], gNormalMetallic[idx], gDepth[idx] * pc.depthToMeters, matId,
        gPyr0[idx], gPyr1, gPyr2, gPyr3, feat);
    // Identity encoding: same sanitisation as CyNNL (non-finite inputs -> 0)
    [ForceUnroll]
    for (int i = 0; i < 48; ++i) feat[i] = cynnlSanitizeInput(feat[i]);

    CynnlInlineEvalDesc desc = gDesc[0];
    CynnlActivationParams ap = cynnlInlineActivationParams(desc);
    uint numLayers = desc.numLayers;

    uint xIn[12];
    float scaleIn = cy3dgnePackActivations<48>(feat, xIn);
    float h[DP4A_W];
    cy3dgneDp4aLayer<48, DP4A_W>(gLayers[0], ap, xIn, scaleIn, h);

    uint xH[DP4A_W / 4];
    for (uint l = 1u; l + 1u < numLayers; ++l) {
        float s = cy3dgnePackActivations<DP4A_W>(h, xH);
        cy3dgneDp4aLayer<DP4A_W, DP4A_W>(gLayers[l], ap, xH, s, h);
    }

    float sOut = cy3dgnePackActivations<DP4A_W>(h, xH);
    float rawZ[13];
    cy3dgneDp4aLayer<DP4A_W, 13>(gLayers[numLayers - 1u], ap, xH, sOut, rawZ);
    gOutResiduals[idx] = cy3dgneDecodeBoundedResiduals(rawZ, matId, col.w, loadBounds());
}
#elif defined(CY3DGNE_MODE_DP4A)
[shader("compute")]
[numthreads(64, 1, 1)]
public void mainPredictResidualsDp4a(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint idx = cynnlLinearThreadIndex(gid, ltid, 64u);
    if (idx >= pc.width * pc.height) return;

    float4 col;
    uint matId;
    float inVec[CYNNL_MAX_HIDDEN];
    if (!loadNetworkInput(idx, col, matId, inVec)) return;

    float outVec[CYNNL_MAX_HIDDEN];
    cynnlEvalInlineDp4a(gDesc[0], 0u, gSlices, gGridLevels, gEncParamsFp16, gLayers,
                        gInt8Weights, gInt8Scales, gMlpFloatParams, inVec, outVec);
    storeNetworkOutput(idx, col, matId, outVec);
}
#endif

#if defined(CY3DGNE_ENABLE_COOPVEC)
// Cy3DGNE networks are always Identity(48) -> MLP -> 13 outputs, so the CoopVec path is specialised
// at compile time (paddedIn = 48, OutN = 16) on top of CyNNL's public cynnlCoopVecLayer and the
// inline descriptor (offsets, layout, activations). The generic cynnlEvalInlineCoopVec instantiates
// every (paddedIn, HidN, OutN) combination and goes through 128-float arrays: ~5x slower on RTX 3090
// (see the CyNNL report). The host only selects this kernel for Identity(48) models with a hidden
// width of 16, 32 or 64 (identity48); a 128-wide instantiation alone costs ~2x at the Tiny preset
// (register pressure of the whole shader).
CoopVec<half, 16> cy3dgneCoopVecMlp48<int HidN>(uint numLayers, bool opt, CynnlActivationParams ap, CoopVec<half, 48> x) {
    CoopVec<half, HidN> h = cynnlCoopVecLayer<48, HidN>(x, gCoopLayers[0u], 0u, 0u, 0u, opt,
                                                       gCoopWeightBytes, gCoopBiasBytes, ap);
    for (uint l = 1u; l + 1u < numLayers; ++l) {
        h = cynnlCoopVecLayer<HidN, HidN>(h, gCoopLayers[l], 0u, 0u, 0u, opt, gCoopWeightBytes, gCoopBiasBytes, ap);
    }
    return cynnlCoopVecLayer<HidN, 16>(h, gCoopLayers[numLayers - 1u], 0u, 0u, 0u, opt,
                                       gCoopWeightBytes, gCoopBiasBytes, ap);
}

[shader("compute")]
[numthreads(64, 1, 1)]
public void mainPredictResidualsCoopVec(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint idx = cynnlLinearThreadIndex(gid, ltid, 64u);
    if (idx >= pc.width * pc.height) return;

    uint y = idx / pc.width;
    uint x = idx - y * pc.width;
    float4 col = gBaseColorHDR[idx];
    uint matId = gMaterialClassId[idx];
    if (col.w <= 0.0) {
        gOutResiduals[idx] = cy3dgneIdentityResidual(0.0);
        return;
    }

    float feat[CY3DGNE_FEATURE_DIM];
    cy3dgneExtractPixelFeatures(
        x, y, pc.width, pc.height, pc.w1, pc.h1, pc.w2, pc.h2, pc.w3, pc.h3,
        col, gAlbedoRoughness[idx], gNormalMetallic[idx], gDepth[idx] * pc.depthToMeters, matId,
        gPyr0[idx], gPyr1, gPyr2, gPyr3, feat);

    // Identity encoding, same sanitisation as CyNNL (non-finite inputs -> 0)
    CoopVec<half, 48> xVec;
    [ForceUnroll]
    for (int i = 0; i < 48; ++i) xVec[i] = half(cynnlSanitizeInput(feat[i]));

    // Shape, layout and activation parameters come from the CyNNL inline descriptor (dynamically
    // uniform): only the fields used are read.
    uint hiddenWidth = gDesc[0].hiddenWidth;
    uint numLayers = gDesc[0].numLayers;
    bool opt = (gDesc[0].coopVecOptimalLayout != 0u);
    CynnlActivationParams ap;
    ap.leakyAlpha = gDesc[0].leakyAlpha;
    ap.softplusBeta = gDesc[0].softplusBeta;
    ap.safeExpMaxLog = gDesc[0].safeExpMaxLog;
    CoopVec<half, 16> outV;
    if (hiddenWidth == 16u)      outV = cy3dgneCoopVecMlp48<16>(numLayers, opt, ap, xVec);
    else if (hiddenWidth == 32u) outV = cy3dgneCoopVecMlp48<32>(numLayers, opt, ap, xVec);
    else                         outV = cy3dgneCoopVecMlp48<64>(numLayers, opt, ap, xVec);

    float rawZ[CY3DGNE_RESIDUAL_DIM];
    [ForceUnroll]
    for (int k = 0; k < CY3DGNE_RESIDUAL_DIM; ++k) rawZ[k] = float(outV[k]);
    gOutResiduals[idx] = cy3dgneDecodeBoundedResiduals(rawZ, matId, col.w, loadBounds());
}
#endif

#if defined(CY3DGNE_ENABLE_COOPMAT)
typealias MatA    = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA>;
typealias MatB    = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixB>;
typealias MatCH16 = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;

groupshared half sBuf[32 * 64];

void gemmInPlaceW64(uint paddedIn, uint paddedOut, uint stride, uint wBase) {
    MatCH16 a0_0 = MatCH16(half(0.0)), a1_0 = MatCH16(half(0.0));
    MatCH16 a0_1 = MatCH16(half(0.0)), a1_1 = MatCH16(half(0.0));
    MatCH16 a0_2 = MatCH16(half(0.0)), a1_2 = MatCH16(half(0.0));
    MatCH16 a0_3 = MatCH16(half(0.0)), a1_3 = MatCH16(half(0.0));

    for (uint kOff = 0u; kOff < paddedIn; kOff += 16u) {
        MatA mA0 = MatA.Load<CoopMatMatrixLayout.RowMajor>(sBuf, kOff, stride);
        MatA mA1 = MatA.Load<CoopMatMatrixLayout.RowMajor>(sBuf, 16u * stride + kOff, stride);
        {
            MatB mB = MatB.Load<CoopMatMatrixLayout.ColumnMajor>(gCoopWeights, wBase + 0u * paddedIn + kOff, paddedIn);
            a0_0 = coopMatMulAdd<half, false>(mA0, mB, a0_0);
            a1_0 = coopMatMulAdd<half, false>(mA1, mB, a1_0);
        }
        if (paddedOut >= 32u) {
            MatB mB = MatB.Load<CoopMatMatrixLayout.ColumnMajor>(gCoopWeights, wBase + 16u * paddedIn + kOff, paddedIn);
            a0_1 = coopMatMulAdd<half, false>(mA0, mB, a0_1);
            a1_1 = coopMatMulAdd<half, false>(mA1, mB, a1_1);
        }
        if (paddedOut >= 48u) {
            MatB mB = MatB.Load<CoopMatMatrixLayout.ColumnMajor>(gCoopWeights, wBase + 32u * paddedIn + kOff, paddedIn);
            a0_2 = coopMatMulAdd<half, false>(mA0, mB, a0_2);
            a1_2 = coopMatMulAdd<half, false>(mA1, mB, a1_2);
        }
        if (paddedOut >= 64u) {
            MatB mB = MatB.Load<CoopMatMatrixLayout.ColumnMajor>(gCoopWeights, wBase + 48u * paddedIn + kOff, paddedIn);
            a0_3 = coopMatMulAdd<half, false>(mA0, mB, a0_3);
            a1_3 = coopMatMulAdd<half, false>(mA1, mB, a1_3);
        }
    }

    GroupMemoryBarrierWithGroupSync();

    a0_0.Store<CoopMatMatrixLayout.RowMajor>(sBuf, 0u, stride);
    a1_0.Store<CoopMatMatrixLayout.RowMajor>(sBuf, 16u * stride + 0u, stride);
    if (paddedOut >= 32u) {
        a0_1.Store<CoopMatMatrixLayout.RowMajor>(sBuf, 16u, stride);
        a1_1.Store<CoopMatMatrixLayout.RowMajor>(sBuf, 16u * stride + 16u, stride);
    }
    if (paddedOut >= 48u) {
        a0_2.Store<CoopMatMatrixLayout.RowMajor>(sBuf, 32u, stride);
        a1_2.Store<CoopMatMatrixLayout.RowMajor>(sBuf, 16u * stride + 32u, stride);
    }
    if (paddedOut >= 64u) {
        a0_3.Store<CoopMatMatrixLayout.RowMajor>(sBuf, 48u, stride);
        a1_3.Store<CoopMatMatrixLayout.RowMajor>(sBuf, 16u * stride + 48u, stride);
    }
    GroupMemoryBarrierWithGroupSync();
}

[shader("compute")]
[numthreads(32, 1, 1)]
public void mainPredictResidualsCoopMat(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint total = pc.width * pc.height;
    uint baseIdx = cynnlLinearGroupIndex(gid) * 32u;
    if (baseIdx >= total) return;

    uint lane = ltid.x;
    uint idx = baseIdx + lane;
    uint stride = max(48u, pc.hiddenWidth);
    uint rowBase = lane * stride;

    float4 col = float4(0.0, 0.0, 0.0, 0.0);
    uint matId = 0u;

    if (idx < total) {
        uint y = idx / pc.width;
        uint x = idx - y * pc.width;
        col = gBaseColorHDR[idx];
        matId = gMaterialClassId[idx];
        float feat[CY3DGNE_FEATURE_DIM];
        cy3dgneExtractPixelFeatures(
            x, y, pc.width, pc.height, pc.w1, pc.h1, pc.w2, pc.h2, pc.w3, pc.h3,
            col, gAlbedoRoughness[idx], gNormalMetallic[idx], gDepth[idx] * pc.depthToMeters, matId,
            gPyr0[idx], gPyr1, gPyr2, gPyr3, feat);
        for (uint i = 0u; i < 48u; ++i) sBuf[rowBase + i] = half(feat[i]);
        for (uint i = 48u; i < stride; ++i) sBuf[rowBase + i] = half(0.0);
    } else {
        for (uint i = 0u; i < stride; ++i) sBuf[rowBase + i] = half(0.0);
    }
    GroupMemoryBarrierWithGroupSync();

    CynnlActivationParams ap = loadActParams();
    for (uint l = 0u; l < pc.numLayers; ++l) {
        CynnlCoopLayerMeta m = gCoopLayers[l];
        gemmInPlaceW64(m.paddedIn, m.paddedOut, stride, m.dstWeightHalfOff);

        uint totalElems = 32u * m.paddedOut;
        for (uint e = lane; e < totalElems; e += 32u) {
            uint row = e / m.paddedOut;
            uint c = e - row * m.paddedOut;
            uint sIdx = row * stride + c;
            float val = float(sBuf[sIdx]) + float(gCoopBiases[m.dstBiasHalfOff + c]);
            val = (c < m.outDim) ? cynnlActivateForward(m.activation, val, ap) : 0.0;
            sBuf[sIdx] = half(val);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (idx < total) {
        if (col.w <= 0.0) {
            gOutResiduals[idx] = cy3dgneIdentityResidual(0.0);
        } else {
            float rawZ[CY3DGNE_RESIDUAL_DIM];
            [ForceUnroll]
            for (uint k = 0u; k < CY3DGNE_RESIDUAL_DIM; ++k) {
                rawZ[k] = float(sBuf[rowBase + k]);
            }
            gOutResiduals[idx] = cy3dgneDecodeBoundedResiduals(rawZ, matId, col.w, loadBounds());
        }
    }
}
#endif

#if defined(CY3DGNE_MODE_ANALYTICAL)
[shader("compute")]
[numthreads(64, 1, 1)]
public void mainPredictResidualsAnalytical(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint total = pc.width * pc.height;
    uint idx = cynnlLinearThreadIndex(gid, ltid, 64u);
    if (idx >= total) return;

    uint y = idx / pc.width;
    uint x = idx - y * pc.width;
    float4 col = gBaseColorHDR[idx];
    float4 albR = gAlbedoRoughness[idx];
    float4 normM = gNormalMetallic[idx];
    uint matId = gMaterialClassId[idx];

    float feat[CY3DGNE_FEATURE_DIM];
    cy3dgneExtractPixelFeatures(
        x, y, pc.width, pc.height, pc.w1, pc.h1, pc.w2, pc.h2, pc.w3, pc.h3,
        col, albR, normM, gDepth[idx] * pc.depthToMeters, matId,
        gPyr0[idx], gPyr1, gPyr2, gPyr3, feat);

    gOutResiduals[idx] = cy3dgneComputeAnalyticalResiduals(feat, col, albR, normM, matId, loadBounds());
}
#endif

#if defined(CY3DGNE_MODE_EXTRACT)
[shader("compute")]
[numthreads(64, 1, 1)]
public void mainExtractFeaturesOnly(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint total = pc.width * pc.height;
    uint idx = cynnlLinearThreadIndex(gid, ltid, 64u);
    if (idx >= total) return;

    uint y = idx / pc.width;
    uint x = idx - y * pc.width;
    float feat[CY3DGNE_FEATURE_DIM];
    cy3dgneExtractPixelFeatures(
        x, y, pc.width, pc.height, pc.w1, pc.h1, pc.w2, pc.h2, pc.w3, pc.h3,
        gBaseColorHDR[idx], gAlbedoRoughness[idx], gNormalMetallic[idx], gDepth[idx] * pc.depthToMeters,
        gMaterialClassId[idx], gPyr0[idx], gPyr1, gPyr2, gPyr3, feat);

    uint base = idx * CY3DGNE_FEATURE_DIM;
    [ForceUnroll]
    for (uint i = 0u; i < CY3DGNE_FEATURE_DIM; ++i) {
        gOutFeatures[base + i] = feat[i];
    }
}
#endif

#if defined(CY3DGNE_MODE_BLEND)
[shader("compute")]
[numthreads(64, 1, 1)]
public void mainBlendResiduals(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint total = pc.width * pc.height;
    uint idx = cynnlLinearThreadIndex(gid, ltid, 64u);
    if (idx >= total) return;

    gOutResBlend[idx] = cy3dgneBlendResiduals(gInResA[idx], gInResB[idx], pc.blendAlpha);
}
#endif
