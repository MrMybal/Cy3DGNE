# Cy3DGNE Vulkan 1.3 + Slang runtime (cy3dgne::vk).
# Shaders are compiled with CyNNL's public cynnl_add_slang_shader() (CyNNL >= 0.3): same pinned
# slangc as CyNNL, CyNNL's public Slang modules on the include path and tracked as dependencies.

set(CY3DGNE_SHADER_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated_shaders")

add_library(cy3dgne_vk STATIC
    session_vk.cpp
)
add_library(cy3dgne::vk ALIAS cy3dgne_vk)

set(_cy3dgne_slang_include_dirs
    "${PROJECT_SOURCE_DIR}/shaders/public"
    "${PROJECT_SOURCE_DIR}/shaders/kernels"
)
file(GLOB _cy3dgne_public_slang CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/shaders/public/*.slang")

# cy3dgne_vk_shader(<name> <source> <entry> [DEFINES ...] [CAPABILITIES ...])
function(cy3dgne_vk_shader name source entry)
    cmake_parse_arguments(PARSE_ARGV 3 ARG "" "" "DEFINES;CAPABILITIES")
    cynnl_add_slang_shader(
        NAME ${name}
        SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/${source}"
        ENTRY ${entry}
        STAGE compute
        PROFILE spirv_1_6
        OUTPUT_DIR "${CY3DGNE_SHADER_GEN_DIR}"
        NAMESPACE cy3dgne::shaders
        INCLUDE_DIRS ${_cy3dgne_slang_include_dirs}
        DEFINES ${ARG_DEFINES}
        CAPABILITIES ${ARG_CAPABILITIES}
        DEPENDS ${_cy3dgne_public_slang}
        TARGET cy3dgne_vk
    )
endfunction()

# 1. 4-level 3D-aware spatial pyramid
cy3dgne_vk_shader(pyramid_level0     pyramid_build.slang mainPyramidLevel0)
cy3dgne_vk_shader(pyramid_level1     pyramid_build.slang mainPyramidLevel1)
cy3dgne_vk_shader(pyramid_downsample pyramid_build.slang mainPyramidDownsample DEFINES CY3DGNE_PYR_DOWNSAMPLE=1)

# 2. Fused PredictResiduals kernels. The neural paths evaluate the CyNNL network with the CyNNL 0.3
#    inline contract (cynnlEvalInlineFp16 / Dp4a / CoopVec); CoopMat keeps a Cy3DGNE GEMM kernel
#    (CyNNL has no per-thread inline CoopMat evaluator).
cy3dgne_vk_shader(predict_fp16       predict_residuals.slang mainPredictResidualsFp16       DEFINES CY3DGNE_MODE_FP16=1)
# sm_6_4: capability of dot4add_i8packed (cynnlEvalInlineDp4a), as in CyNNL's own DP4a kernels
cy3dgne_vk_shader(predict_dp4a       predict_residuals.slang mainPredictResidualsDp4a       DEFINES CY3DGNE_MODE_DP4A=1
                  CAPABILITIES sm_6_4)
# Identity(48) models: one fully specialised DP4a variant per hidden width (register-resident MLP)
foreach(_w 16 32 64)
    cy3dgne_vk_shader(predict_dp4a48_w${_w} predict_residuals.slang mainPredictResidualsDp4a48
                      DEFINES CY3DGNE_MODE_DP4A=1 CY3DGNE_DP4A_W=${_w}
                      CAPABILITIES sm_6_4)
endforeach()
cy3dgne_vk_shader(predict_coopmat    predict_residuals.slang mainPredictResidualsCoopMat    DEFINES CY3DGNE_ENABLE_COOPMAT=1
                  CAPABILITIES spvCooperativeMatrixKHR)
cy3dgne_vk_shader(predict_coopvec    predict_residuals.slang mainPredictResidualsCoopVec    DEFINES CY3DGNE_ENABLE_COOPVEC=1
                  CAPABILITIES spvCooperativeVectorNV)
cy3dgne_vk_shader(predict_analytical predict_residuals.slang mainPredictResidualsAnalytical DEFINES CY3DGNE_MODE_ANALYTICAL=1)
cy3dgne_vk_shader(extract_features   predict_residuals.slang mainExtractFeaturesOnly        DEFINES CY3DGNE_MODE_EXTRACT=1)
cy3dgne_vk_shader(blend_residuals    predict_residuals.slang mainBlendResiduals             DEFINES CY3DGNE_MODE_BLEND=1)

# 3. Temporal residual stabilization & exact composition
cy3dgne_vk_shader(temporal_stabilize temporal_stabilize.slang mainTemporalStabilize)
cy3dgne_vk_shader(composite_enhanced composite_enhanced.slang mainCompositeEnhanced)

# 4. GPU distillation: exact output gradient (split training) / legacy pseudo-targets
cy3dgne_vk_shader(train_pseudo_targets train_pseudo_targets.slang mainComputePseudoTargets)

target_include_directories(cy3dgne_vk
    PUBLIC
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

target_link_libraries(cy3dgne_vk
    PUBLIC
        cy3dgne::core
        cynnl::vk
)

set_target_properties(cy3dgne_vk PROPERTIES
    CY3DGNE_PUBLIC_SLANG_DIR "${PROJECT_SOURCE_DIR}/shaders/public"
)
cy3dgne_configure_target(cy3dgne_vk)
