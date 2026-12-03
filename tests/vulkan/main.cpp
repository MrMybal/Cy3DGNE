// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT

#define DOCTEST_CONFIG_IMPLEMENT
#include <doctest/doctest.h>

#include "vk_test_harness.hpp"
#include <cstdio>

int main(int argc, char** argv) {
    const auto& env = cy3dgne::test::VkTestEnv::shared();
    if (!env.ok) {
        std::fprintf(stderr, "Vulkan test environment unavailable: %s\n", env.errorMsg.c_str());
        return 1;
    }
    const auto& caps = env.ctx.capabilities();
    std::printf("[Cy3DGNE Vulkan Tests] GPU: %s | FP16=%d DP4a=%d CoopMat=%d CoopVec=%d (opt=%d) | validation=%d\n",
                caps.deviceName.c_str(),
                caps.supportsFp16 ? 1 : 0,
                caps.supportsDp4a ? 1 : 0,
                caps.canUseCoopMat16x16x16 ? 1 : 0,
                caps.supportsCoopVec ? 1 : 0,
                caps.coopVecSupportsOptimalLayout ? 1 : 0,
                env.host->validationEnabled() ? 1 : 0);

    doctest::Context context;
    context.applyCommandLine(argc, argv);
    const int rc = context.run();
    if (env.validationErrors() > 0u) {
        std::fprintf(stderr, "[Cy3DGNE Vulkan Tests] %u Vulkan validation error(s); last: %s\n",
                     env.validationErrors(), env.host->lastValidationError().c_str());
        return rc != 0 ? rc : 2;
    }
    return rc;
}
