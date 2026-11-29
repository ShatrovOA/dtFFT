set(TEST_SOURCES
  "test_plan_save_load.F90"
  "test_serializer.F90"
  "test_pencils.F90"
  "test_plan_config.F90"
  "test_mem_alloc.F90"
)

if(DTFFT_WITH_CUDA)
  list(APPEND TEST_SOURCES "test_hybrid.F90")
  if(NOT DTFFT_WITH_DEVICE_AWARE_MPI)
    dtfft_add_test(test_pinned_memory test_pinned_memory.F90 TEST_UTILS MAX_PROCS 1)
  endif()
endif()

foreach(test ${TEST_SOURCES})
  get_filename_component(test_name ${test} NAME_WLE)
  set(min_procs 1)
  set(test_args)
  if(test_name STREQUAL "test_plan_config" OR test_name STREQUAL "test_hybrid")
    set(min_procs 2)
  endif()
  if(test_name STREQUAL "test_hybrid")
    list(APPEND test_args SKIP_RETURN_CODE 77)
  endif()
  # Saving and loading a plan is inherently collective: the file holds one record per rank
  # and the number of ranks is part of the plan identity. Run across the same range of
  # process counts as the integration tests.
  dtfft_add_test(${test_name} ${test}
    TEST_UTILS
    LINKER_LANGUAGE Fortran
    MIN_PROCS ${min_procs}
    NAME_NPROCS
    ${test_args}
  )
endforeach()
