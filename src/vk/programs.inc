// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT
//
// Every compute program cy3dgne_vk loads: the one list. src/vk/CMakeLists.txt reads it to compile the
// SPIR-V at build time, and cy3dgne::vk::spirvPrograms() (cy3dgne/vk/shader_programs.hpp) exposes it
// at run time. docs/BuildManifest.md explains how a host compiles them itself.
//
// CY3DGNE_PROGRAM(name, source, entry point, profile, capabilities, defines)
//   name          SPIR-V file <name>.spv and the key of IShaderBinarySource::spirv() (prefixed with
//                 cy3dgne_ so that one host source can serve CyNNL's programs and these)
//   source        file in shaders/kernels/
//   entry point   compute entry point (-entry, kept in the SPIR-V by -fvk-use-entrypoint-name)
//   profile       -profile
//   capabilities  -capability, space separated
//   defines       -D, space separated
// Every program: -target spirv -stage compute -fvk-use-entrypoint-name -emit-spirv-directly -O2
// -I shaders/kernels -I shaders/public -I <CyNNL>/shaders/public. Keep one entry per line (CMake
// parses this file).

CY3DGNE_PROGRAM(cy3dgne_pyramid_level0, "pyramid_build.slang", "mainPyramidLevel0", "spirv_1_6", "", "")
CY3DGNE_PROGRAM(cy3dgne_pyramid_level1, "pyramid_build.slang", "mainPyramidLevel1", "spirv_1_6", "", "")
CY3DGNE_PROGRAM(cy3dgne_pyramid_downsample, "pyramid_build.slang", "mainPyramidDownsample", "spirv_1_6", "", "CY3DGNE_PYR_DOWNSAMPLE=1")
CY3DGNE_PROGRAM(cy3dgne_predict_fp16, "predict_residuals.slang", "mainPredictResidualsFp16", "spirv_1_6", "", "CY3DGNE_MODE_FP16=1")
CY3DGNE_PROGRAM(cy3dgne_predict_dp4a, "predict_residuals.slang", "mainPredictResidualsDp4a", "spirv_1_6", "sm_6_4", "CY3DGNE_MODE_DP4A=1")
CY3DGNE_PROGRAM(cy3dgne_predict_dp4a48_w16, "predict_residuals.slang", "mainPredictResidualsDp4a48", "spirv_1_6", "sm_6_4", "CY3DGNE_MODE_DP4A=1 CY3DGNE_DP4A_W=16")
CY3DGNE_PROGRAM(cy3dgne_predict_dp4a48_w32, "predict_residuals.slang", "mainPredictResidualsDp4a48", "spirv_1_6", "sm_6_4", "CY3DGNE_MODE_DP4A=1 CY3DGNE_DP4A_W=32")
CY3DGNE_PROGRAM(cy3dgne_predict_dp4a48_w64, "predict_residuals.slang", "mainPredictResidualsDp4a48", "spirv_1_6", "sm_6_4", "CY3DGNE_MODE_DP4A=1 CY3DGNE_DP4A_W=64")
CY3DGNE_PROGRAM(cy3dgne_predict_coopmat, "predict_residuals.slang", "mainPredictResidualsCoopMat", "spirv_1_6", "spvCooperativeMatrixKHR", "CY3DGNE_ENABLE_COOPMAT=1")
CY3DGNE_PROGRAM(cy3dgne_predict_coopvec, "predict_residuals.slang", "mainPredictResidualsCoopVec", "spirv_1_6", "spvCooperativeVectorNV", "CY3DGNE_ENABLE_COOPVEC=1")
CY3DGNE_PROGRAM(cy3dgne_predict_analytical, "predict_residuals.slang", "mainPredictResidualsAnalytical", "spirv_1_6", "", "CY3DGNE_MODE_ANALYTICAL=1")
CY3DGNE_PROGRAM(cy3dgne_extract_features, "predict_residuals.slang", "mainExtractFeaturesOnly", "spirv_1_6", "", "CY3DGNE_MODE_EXTRACT=1")
CY3DGNE_PROGRAM(cy3dgne_blend_residuals, "predict_residuals.slang", "mainBlendResiduals", "spirv_1_6", "", "CY3DGNE_MODE_BLEND=1")
CY3DGNE_PROGRAM(cy3dgne_temporal_stabilize, "temporal_stabilize.slang", "mainTemporalStabilize", "spirv_1_6", "", "")
CY3DGNE_PROGRAM(cy3dgne_composite_enhanced, "composite_enhanced.slang", "mainCompositeEnhanced", "spirv_1_6", "", "")
CY3DGNE_PROGRAM(cy3dgne_train_pseudo_targets, "train_pseudo_targets.slang", "mainComputePseudoTargets", "spirv_1_6", "", "")
