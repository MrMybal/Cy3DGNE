add_executable(cy3dgne-tests-vulkan
    main.cpp
    test_vk_parity.cpp
    test_vk_distillation_and_features.cpp
)

target_link_libraries(cy3dgne-tests-vulkan
    PRIVATE
        cy3dgne::vk
        cy3dgne::train
        cynnl::vk_headless
        doctest::doctest
)

cy3dgne_configure_target(cy3dgne-tests-vulkan)
add_test(NAME cy3dgne-tests-vulkan COMMAND cy3dgne-tests-vulkan)
