cmake_minimum_required(VERSION 3.23)

project(Cy3DGNE
    VERSION 0.1.0
    DESCRIPTION "Cy 3D-Guided Neural Enhancement - Real-time bounded residual neural rendering library (C++20 + Slang + Vulkan 1.3)"
    LANGUAGES C CXX
)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
set(_cy3dgne_is_top_level OFF)
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    set(_cy3dgne_is_top_level ON)
endif()

option(CY3DGNE_ENABLE_VULKAN    "Build Vulkan 1.3 + Slang runtime (cy3dgne::vk)" ON)
option(CY3DGNE_BUILD_TRAIN      "Build cy3dgne::train library and cy3dgne-train CLI" ON)
option(CY3DGNE_BUILD_TESTS      "Build unit and parity tests"                 ${_cy3dgne_is_top_level})
option(CY3DGNE_BUILD_BENCHMARKS "Build Vulkan benchmarks (requires Vulkan)"   ${_cy3dgne_is_top_level})
option(CY3DGNE_WARNINGS_AS_ERRORS "Treat compiler warnings as errors on Cy3DGNE targets (/WX, -Werror)" OFF)

# Cyngine build conditions (docs/BuildManifest.md). The engine compiles Cy3DGNE's sources itself;
# these options reproduce its compiler options and its four build tiers in a standalone build
# (same scheme as CyNNL's CYNNL_CYNGINE_STRICT / CYNNL_CYNGINE_TIER).
option(CY3DGNE_CYNGINE_STRICT "Compile Cy3DGNE (and the CyNNL it builds) with the warning, floating-point and C runtime options of Cyngine (Clang only)" OFF)
set(CY3DGNE_CYNGINE_TIER "" CACHE STRING "Reproduce a Cyngine build tier: empty, Debug, Development, Test or Shipping (implies CY3DGNE_CYNGINE_STRICT)")
set_property(CACHE CY3DGNE_CYNGINE_TIER PROPERTY STRINGS "" Debug Development Test Shipping)
if(NOT CY3DGNE_CYNGINE_TIER STREQUAL "")
    if(NOT CY3DGNE_CYNGINE_TIER MATCHES "^(Debug|Development|Test|Shipping)$")
        message(FATAL_ERROR "CY3DGNE_CYNGINE_TIER must be empty, Debug, Development, Test or Shipping (got '${CY3DGNE_CYNGINE_TIER}')")
    endif()
    if(NOT _cy3dgne_is_top_level)
        message(FATAL_ERROR "CY3DGNE_CYNGINE_TIER is for a standalone Cy3DGNE build only")
    endif()
    set(CY3DGNE_CYNGINE_STRICT ON)
    # The tier alone decides optimisation and NDEBUG, whatever CMAKE_BUILD_TYPE says.
    foreach(_cfg IN ITEMS DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
        set(CMAKE_C_FLAGS_${_cfg} "")
        set(CMAKE_CXX_FLAGS_${_cfg} "")
        set(CMAKE_EXE_LINKER_FLAGS_${_cfg} "")
        set(CMAKE_SHARED_LINKER_FLAGS_${_cfg} "")
    endforeach()
endif()
if(CY3DGNE_CYNGINE_STRICT)
    if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        message(FATAL_ERROR "CY3DGNE_CYNGINE_STRICT needs Clang (clang-cl on Windows), as Cyngine does (found ${CMAKE_CXX_COMPILER_ID})")
    endif()
    set(CY3DGNE_WARNINGS_AS_ERRORS ON)
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

set(CY3DGNE_DIR "${PROJECT_SOURCE_DIR}" CACHE PATH "Root directory of Cy3DGNE")
set(CYNNL_DIR "${PROJECT_SOURCE_DIR}/../CyNNL" CACHE PATH "Path to the CyNNL 0.4 source directory (add_subdirectory)")
option(CY3DGNE_USE_INSTALLED_CYNNL "Use an installed CyNNL package (find_package) instead of CYNNL_DIR" OFF)
set(CY3DGNE_PUBLIC_SLANG_DIR "${PROJECT_SOURCE_DIR}/shaders/public"
    CACHE PATH "Directory containing Cy3DGNE public inline Slang modules (import cy3dgne;)")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ---------------------------------------------------------------------------
# Dependency on CyNNL 0.4 (never modified by Cy3DGNE)
#   - CY3DGNE_USE_INSTALLED_CYNNL=ON : find_package(CyNNL 0.4 CONFIG REQUIRED)
#   - otherwise                      : add_subdirectory(${CYNNL_DIR})
# The minimum version is also enforced at compile time (include/cy3dgne/core/types.hpp).
# ---------------------------------------------------------------------------
if(NOT TARGET cynnl::core)
    if(CY3DGNE_USE_INSTALLED_CYNNL)
        find_package(CyNNL 0.4 CONFIG REQUIRED)
    else()
        if(NOT EXISTS "${CYNNL_DIR}/CMakeLists.txt")
            message(FATAL_ERROR "Cy3DGNE: CyNNL not found at '${CYNNL_DIR}'. Pass -DCYNNL_DIR=/path/to/CyNNL "
                                "or -DCY3DGNE_USE_INSTALLED_CYNNL=ON.")
        endif()
        set(CYNNL_ENABLE_VULKAN    ${CY3DGNE_ENABLE_VULKAN} CACHE BOOL "" FORCE)
        set(CYNNL_BUILD_TESTS      OFF CACHE BOOL "" FORCE)
        set(CYNNL_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
        # CyNNL takes the Cyngine options from its own switch; the tier (optimisation, NDEBUG) is
        # applied to its targets below, since CYNNL_CYNGINE_TIER is for a standalone CyNNL only.
        set(CYNNL_CYNGINE_STRICT ${CY3DGNE_CYNGINE_STRICT} CACHE BOOL "" FORCE)
        add_subdirectory("${CYNNL_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/cynnl_build")
        set(_cy3dgne_built_cynnl ON)
    endif()
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(FetchDeps) # third_party/ only: nothing is downloaded

# ---------------------------------------------------------------------------
# Warning / optimization flags helper (everything PRIVATE)
# ---------------------------------------------------------------------------
# Tier of a Cyngine build (CY3DGNE_CYNGINE_TIER): optimisation, NDEBUG and the engine's definitions.
function(cy3dgne_apply_cyngine_tier target_name)
    if(CY3DGNE_CYNGINE_TIER STREQUAL "")
        return()
    endif()
    string(TOUPPER "${CY3DGNE_CYNGINE_TIER}" _tier)
    target_compile_definitions(${target_name} PRIVATE CYNGINE_BUILD_${_tier}=1)
    if(CY3DGNE_CYNGINE_TIER MATCHES "^(Debug|Development)$")
        target_compile_definitions(${target_name} PRIVATE CYNGINE_ASSERTS=1)
    else()
        target_compile_definitions(${target_name} PRIVATE CYNGINE_ASSERTS=0 NDEBUG)
    endif()
    if(CY3DGNE_CYNGINE_TIER STREQUAL "Debug")
        target_compile_options(${target_name} PRIVATE $<IF:$<BOOL:${MSVC}>,/Od,-O0>)
    elseif(CY3DGNE_CYNGINE_TIER STREQUAL "Shipping")
        # ThinLTO: the archiver must be llvm-lib / llvm-ar (the Cyngine toolchain file sets them).
        target_compile_options(${target_name} PRIVATE $<IF:$<BOOL:${MSVC}>,/clang:-O3,-O3> -flto=thin)
        if(NOT MSVC)
            target_link_options(${target_name} PRIVATE -flto=thin)
        endif()
    else()
        target_compile_options(${target_name} PRIVATE $<IF:$<BOOL:${MSVC}>,/O2,-O2>)
    endif()
endfunction()

# Options of a Cyngine build that are not warnings (C runtime, floating point, debug info).
function(cy3dgne_apply_cyngine_strict target_name)
    if(NOT CY3DGNE_CYNGINE_STRICT)
        return()
    endif()
    if(MSVC)
        # Clang 23 rejects /fp:precise next to -ffp-contract=off (-Woverriding-option).
        target_compile_options(${target_name} PRIVATE /utf-8 /Zi /clang:-ffp-contract=off /clang:-fno-fast-math
            $<$<COMPILE_LANGUAGE:CXX>:/EHsc>)
        target_compile_definitions(${target_name} PRIVATE _ITERATOR_DEBUG_LEVEL=0)
        set_target_properties(${target_name} PROPERTIES MSVC_RUNTIME_LIBRARY MultiThreadedDLL)
        target_link_options(${target_name} PRIVATE /DEBUG)
    else()
        target_compile_options(${target_name} PRIVATE -g -fno-omit-frame-pointer -ffp-contract=off -fno-fast-math)
        target_link_options(${target_name} PRIVATE -fuse-ld=lld)
        # Cyngine links libstdc++ statically into the executable.
        get_target_property(_type ${target_name} TYPE)
        if(_type STREQUAL "EXECUTABLE")
            target_link_options(${target_name} PRIVATE -static-libstdc++ -static-libgcc)
        endif()
    endif()
    cy3dgne_apply_cyngine_tier(${target_name})
endfunction()

function(cy3dgne_configure_target target_name)
    target_compile_features(${target_name} PRIVATE cxx_std_20)
    cy3dgne_apply_cyngine_strict(${target_name})
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /permissive- /Zc:__cplusplus)
        if(CMAKE_GENERATOR MATCHES "Visual Studio")
            target_compile_options(${target_name} PRIVATE /MP)
        endif()
        if(CY3DGNE_WARNINGS_AS_ERRORS)
            target_compile_options(${target_name} PRIVATE /WX)
        endif()
        target_compile_definitions(${target_name} PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
    else()
        # -Wno-missing-field-initializers: the Vulkan idiom `VkFooInfo info{VK_STRUCTURE_TYPE_FOO_INFO};`
        # deliberately value-initializes the remaining members.
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic -Wno-missing-field-initializers)
        if(CY3DGNE_WARNINGS_AS_ERRORS)
            target_compile_options(${target_name} PRIVATE -Werror)
        endif()
    endif()
endfunction()

# CyNNL built here: give its targets the tier of this build (optimisation, NDEBUG).
if(_cy3dgne_built_cynnl AND NOT CY3DGNE_CYNGINE_TIER STREQUAL "")
    foreach(_t IN ITEMS cynnl_core cynnl_vk cynnl_volk cynnl_vk_headless)
        if(TARGET ${_t})
            get_target_property(_cy3dgne_imported ${_t} IMPORTED)
            if(NOT _cy3dgne_imported)
                cy3dgne_apply_cyngine_tier(${_t})
            endif()
        endif()
    endforeach()
endif()

# ---------------------------------------------------------------------------
# Target: cy3dgne_core (ALIAS cy3dgne::core, 100% C++20, zero Vulkan)
# ---------------------------------------------------------------------------
add_library(cy3dgne_core STATIC
    src/core/residual.cpp
    src/core/pyramid.cpp
    src/core/loss.cpp
    src/core/temporal.cpp
    src/core/model.cpp
    src/core/session_cpu.cpp
    src/core/scene.cpp
)
add_library(cy3dgne::core ALIAS cy3dgne_core)

target_include_directories(cy3dgne_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

target_link_libraries(cy3dgne_core
    PUBLIC
        cynnl::core
)

set_target_properties(cy3dgne_core PROPERTIES
    CY3DGNE_PUBLIC_SLANG_DIR "${PROJECT_SOURCE_DIR}/shaders/public"
)
cy3dgne_configure_target(cy3dgne_core)

# ---------------------------------------------------------------------------
# Target: cy3dgne_vk (ALIAS cy3dgne::vk, Vulkan 1.3 + Slang, optional)
# ---------------------------------------------------------------------------
if(CY3DGNE_ENABLE_VULKAN AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/vk/CMakeLists.txt")
    add_subdirectory(src/vk)
endif()

# ---------------------------------------------------------------------------
# Target: cy3dgne_train (ALIAS cy3dgne::train) + CLI cy3dgne-train
# ---------------------------------------------------------------------------
if(CY3DGNE_BUILD_TRAIN)
    set(_train_sources
        src/train/distiller_cpu.cpp
    )
    if(CY3DGNE_ENABLE_VULKAN AND TARGET cy3dgne::vk AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/train/distiller_gpu.cpp")
        list(APPEND _train_sources src/train/distiller_gpu.cpp)
    endif()

    add_library(cy3dgne_train STATIC ${_train_sources})
    add_library(cy3dgne::train ALIAS cy3dgne_train)

    target_include_directories(cy3dgne_train
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:include>
    )
    target_link_libraries(cy3dgne_train PUBLIC cy3dgne::core)
    if(CY3DGNE_ENABLE_VULKAN AND TARGET cy3dgne::vk)
        target_link_libraries(cy3dgne_train PUBLIC cy3dgne::vk)
        target_compile_definitions(cy3dgne_train PUBLIC CY3DGNE_HAS_VULKAN=1)
    else()
        target_compile_definitions(cy3dgne_train PUBLIC CY3DGNE_HAS_VULKAN=0)
    endif()
    cy3dgne_configure_target(cy3dgne_train)

    add_executable(cy3dgne-train src/train/cli_main.cpp)
    target_link_libraries(cy3dgne-train PRIVATE cy3dgne::train)
    cy3dgne_configure_target(cy3dgne-train)
endif()

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(CY3DGNE_BUILD_TESTS)
    enable_testing()

    add_executable(cy3dgne-tests-cpu
        tests/cpu/main.cpp
        tests/cpu/test_model_format.cpp
        tests/cpu/test_residual_and_grad.cpp
        tests/cpu/test_temporal_and_multimodel.cpp
        tests/cpu/test_cpu_distillation.cpp
    )
    target_link_libraries(cy3dgne-tests-cpu PRIVATE cy3dgne::core cy3dgne::train doctest::doctest)
    cy3dgne_configure_target(cy3dgne-tests-cpu)
    add_test(NAME cy3dgne-tests-cpu COMMAND cy3dgne-tests-cpu)

    if(CY3DGNE_ENABLE_VULKAN AND TARGET cy3dgne::vk AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/vulkan/CMakeLists.txt")
        # The Vulkan tests run on CyNNL's HeadlessHost (cynnl::vk_headless), which CyNNL 0.4 builds
        # with add_subdirectory() but does not install with its CMake package.
        if(TARGET cynnl::vk_headless)
            add_subdirectory(tests/vulkan)
        else()
            message(WARNING "Cy3DGNE: cynnl::vk_headless is unavailable (installed CyNNL package): "
                            "Vulkan tests are not built.")
        endif()
    endif()
endif()

# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------
if(CY3DGNE_BUILD_BENCHMARKS AND CY3DGNE_ENABLE_VULKAN AND TARGET cy3dgne::vk AND TARGET cynnl::vk_headless
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/CMakeLists.txt")
    add_subdirectory(bench)
endif()
