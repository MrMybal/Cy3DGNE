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

set(CY3DGNE_DIR "${PROJECT_SOURCE_DIR}" CACHE PATH "Root directory of Cy3DGNE")
set(CYNNL_DIR "${PROJECT_SOURCE_DIR}/../CyNNL" CACHE PATH "Path to the CyNNL 0.3 source directory (add_subdirectory)")
option(CY3DGNE_USE_INSTALLED_CYNNL "Use an installed CyNNL package (find_package) instead of CYNNL_DIR" OFF)
set(CY3DGNE_PUBLIC_SLANG_DIR "${PROJECT_SOURCE_DIR}/shaders/public"
    CACHE PATH "Directory containing Cy3DGNE public inline Slang modules (import cy3dgne;)")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ---------------------------------------------------------------------------
# Dependency on CyNNL 0.3 (never modified by Cy3DGNE)
#   - CY3DGNE_USE_INSTALLED_CYNNL=ON : find_package(CyNNL 0.3 CONFIG REQUIRED)
#   - otherwise                      : add_subdirectory(${CYNNL_DIR})
# The minimum version is also enforced at compile time (include/cy3dgne/core/types.hpp).
# ---------------------------------------------------------------------------
if(NOT TARGET cynnl::core)
    if(CY3DGNE_USE_INSTALLED_CYNNL)
        find_package(CyNNL 0.3 CONFIG REQUIRED)
    else()
        if(NOT EXISTS "${CYNNL_DIR}/CMakeLists.txt")
            message(FATAL_ERROR "Cy3DGNE: CyNNL not found at '${CYNNL_DIR}'. Pass -DCYNNL_DIR=/path/to/CyNNL "
                                "or -DCY3DGNE_USE_INSTALLED_CYNNL=ON.")
        endif()
        set(CYNNL_ENABLE_VULKAN    ${CY3DGNE_ENABLE_VULKAN} CACHE BOOL "" FORCE)
        set(CYNNL_BUILD_TESTS      OFF CACHE BOOL "" FORCE)
        set(CYNNL_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
        add_subdirectory("${CYNNL_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/cynnl_build")
    endif()
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(FetchDeps)

# ---------------------------------------------------------------------------
# Warning / optimization flags helper
# ---------------------------------------------------------------------------
function(cy3dgne_configure_target target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /permissive- /Zc:__cplusplus /MP)
        target_compile_definitions(${target_name} PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endfunction()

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
        # The Vulkan tests run on CyNNL's HeadlessHost (cynnl::vk_headless), which CyNNL 0.3 builds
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
