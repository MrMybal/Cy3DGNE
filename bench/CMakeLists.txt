add_executable(cy3dgne-bench
    bench_main.cpp
)

target_link_libraries(cy3dgne-bench
    PRIVATE
        cy3dgne::vk
        cy3dgne::train
        cynnl::vk_headless
)

target_compile_definitions(cy3dgne-bench PRIVATE CY3DGNE_BENCH_SPIRV_DIR="${CY3DGNE_SPIRV_OUTPUT_DIR}")
cy3dgne_configure_target(cy3dgne-bench)
