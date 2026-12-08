# ---------------------------------------------------------------------------
# Third-party code (third_party/, nothing is downloaded at configure time)
# ---------------------------------------------------------------------------
# doctest 2.4.11 (MIT License, third_party/doctest) - CPU & Vulkan unit/parity tests only.
# A doctest::doctest target defined before Cy3DGNE (for instance by the host) is used as is;
# CY3DGNE_DOCTEST_INCLUDE_DIR points to another copy (the directory that contains doctest/doctest.h).
if(CY3DGNE_BUILD_TESTS AND NOT TARGET doctest::doctest)
    set(CY3DGNE_DOCTEST_INCLUDE_DIR "${PROJECT_SOURCE_DIR}/third_party" CACHE PATH
        "Directory containing doctest/doctest.h (doctest 2.4.11)")
    if(NOT EXISTS "${CY3DGNE_DOCTEST_INCLUDE_DIR}/doctest/doctest.h")
        message(FATAL_ERROR "Cy3DGNE: doctest/doctest.h not found in CY3DGNE_DOCTEST_INCLUDE_DIR='${CY3DGNE_DOCTEST_INCLUDE_DIR}'")
    endif()
    add_library(cy3dgne_doctest INTERFACE)
    # SYSTEM: the tests' strict warnings do not apply to doctest itself
    target_include_directories(cy3dgne_doctest SYSTEM INTERFACE "${CY3DGNE_DOCTEST_INCLUDE_DIR}")
    add_library(doctest::doctest ALIAS cy3dgne_doctest)
endif()
