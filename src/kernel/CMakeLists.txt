target_sources(dtfft PRIVATE
    dtfft_abstract_kernel.F90
    dtfft_kernel_host.F90
    impl/dtfft_kernel_host_sm.F90
)

foreach(variant IN ITEMS base block_4 block_8 block_16 block_32 block_64 co)
    string(REGEX REPLACE "_[0-9]+$" "" family "${variant}")
    set(block_define "")
    if(variant MATCHES "^block_([0-9]+)$")
        set(block_define "#define BLOCK_SIZE ${CMAKE_MATCH_1}")
    endif()

    set(variant_sources impl/dtfft_kernel_host_${variant}_sm.F90)
    foreach(format IN ITEMS c2r r2c c2p p2c p2p)
        string(TOUPPER "${format}" format_macro)
        set(submodule_name "dtfft_kernel_host_${variant}_${format}_sm")
        set(source "${CMAKE_CURRENT_BINARY_DIR}/impl/${submodule_name}.F90")
        configure_file(impl/dtfft_kernel_host_mixed_sm.F90.in "${source}" @ONLY)
        list(APPEND variant_sources "${source}")
    endforeach()
    target_sources(dtfft PRIVATE ${variant_sources})

    # The Fortran dependency scanner cannot follow '#include HOST_ROUTINES'.
    set_property(SOURCE ${variant_sources} TARGET_DIRECTORY dtfft
        APPEND PROPERTY OBJECT_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/include/_dtfft_kernel_host_${family}_routines.inc"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/_dtfft_kernel_host_format.inc"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/_dtfft_kernel_host_execute.inc")
endforeach()
set_property(SOURCE impl/dtfft_kernel_host_sm.F90 TARGET_DIRECTORY dtfft
    APPEND PROPERTY OBJECT_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/include/_dtfft_kernel_host_interface.inc")

if (DTFFT_WITH_CUDA)
    target_sources(dtfft PRIVATE
        dtfft_kernel_device.F90
        dtfft_rtc_block_optimizer.F90
        dtfft_rtc_module_cache.F90
        dtfft_rtc_module.F90
        interfaces/dtfft_interface_nvrtc.F90
    )
endif()

target_include_directories(dtfft PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if(DTFFT_BUILD_TESTS)
    add_subdirectory(tests)
endif()
