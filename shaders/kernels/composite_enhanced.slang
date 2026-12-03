// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT
//
// Exact Deterministic Composition Kernel (bit-exact passthrough at s == 0 && tau == 0)

module composite_enhanced;

import cy3dgne;

struct CompositePC {
    uint width;
    uint height;
    float structureIntensity;
    float toneIntensity;
};

[[vk::push_constant]]
ConstantBuffer<CompositePC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<float4>                gBaseColorHDR;
[[vk::binding(1, 0)]] StructuredBuffer<float4>                gAlbedoRoughness;
[[vk::binding(2, 0)]] StructuredBuffer<Cy3dgneResidualPacket> gStabilizedResiduals;
[[vk::binding(3, 0)]] RWStructuredBuffer<float4>              gOutputHDR;

[shader("compute")]
[numthreads(8, 8, 1)]
public void mainCompositeEnhanced(uint3 tid : SV_DispatchThreadID) {
    uint x = tid.x;
    uint y = tid.y;
    if (x >= pc.width || y >= pc.height) return;

    uint idx = y * pc.width + x;
    gOutputHDR[idx] = cy3dgneComposeEnhancedPixel(
        gBaseColorHDR[idx],
        gAlbedoRoughness[idx],
        gStabilizedResiduals[idx],
        pc.structureIntensity,
        pc.toneIntensity);
}
