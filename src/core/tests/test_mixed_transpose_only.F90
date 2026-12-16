#include "dtfft_config.h"
program test_mixed_transpose_only
    use, intrinsic :: iso_fortran_env, only: int8, int32, int64, real64
    use iso_c_binding, only: c_ptr, c_loc, c_null_ptr
    use dtfft
    use test_suite, only: test_suite_t, plan_platform, copy_to_platform, copy_from_platform
#include "_dtfft_mpi.h"
    implicit none

    type(dtfft_transform_t), parameter :: TRANSFORMS(3) = &
        [DTFFT_TRANSFORM_C2C, DTFFT_TRANSFORM_R2R, DTFFT_TRANSFORM_R2R]
    type(dtfft_layout_t), parameter :: PENCIL_LAYOUTS(3) = &
        [DTFFT_LAYOUT_X_PENCILS, DTFFT_LAYOUT_Y_PENCILS, DTFFT_LAYOUT_Z_PENCILS]
    type(dtfft_transpose_t), parameter :: FORWARD_TRANSPOSES(2) = &
        [DTFFT_TRANSPOSE_X_TO_Y, DTFFT_TRANSPOSE_Y_TO_Z]
    character(len=6), parameter :: FORWARD_NAMES(2) = ["X to Y", "Y to Z"]
    type(test_suite_t) :: test
    integer(int32) :: rank, ranks, ierr, ndims, dims(3), grid(3)

    call test%create("Mixed transpose-only plans")
    call MPI_Comm_rank(MPI_COMM_WORLD, rank, ierr)
    call MPI_Comm_size(MPI_COMM_WORLD, ranks, ierr)
    dims = max([16, 12, 10], 2 * ranks)

    do ndims = 2, 3
        grid = 1
        call check_case(dims(:ndims), grid(:ndims), final_reshape=.false.)
        if (ranks < 2) cycle

        grid(1) = ranks
        ! Split both the first and last axes to exercise final reshape on a real brick grid.
        if (ranks >= 4 .and. mod(ranks, 2) == 0) then
            grid(ndims) = 2
            grid(1) = ranks / 2
        endif
        call check_case(dims(:ndims), grid(:ndims), final_reshape=.false.)
        if (grid(ndims) > 1) call check_case(dims(:ndims), grid(:ndims), final_reshape=.true.)
    enddo
    call check_execute_status("R2C/C2C", dims(:2), [DTFFT_TRANSFORM_R2C, DTFFT_TRANSFORM_C2C], &
                              DTFFT_DOUBLE, DTFFT_ERROR_R2C_EXECUTE_CALLED)
    call check_execute_status("R2C/R2R/C2C", dims, [DTFFT_TRANSFORM_R2C, DTFFT_TRANSFORM_R2R, DTFFT_TRANSFORM_C2C], &
                              DTFFT_DOUBLE, DTFFT_ERROR_R2C_EXECUTE_CALLED)
    call check_execute_status("R2R/R2C/C2C", dims, [DTFFT_TRANSFORM_R2R, DTFFT_TRANSFORM_R2C, DTFFT_TRANSFORM_C2C], &
                              DTFFT_SINGLE, DTFFT_ERROR_R2C_EXECUTE_CALLED)
    call check_execute_status("R2R/R2R/R2C", dims, [DTFFT_TRANSFORM_R2R, DTFFT_TRANSFORM_R2R, DTFFT_TRANSFORM_R2C], &
                              DTFFT_DOUBLE, DTFFT_ERROR_R2C_EXECUTE_CALLED)
    call check_execute_status("R2R/C2C/R2R", dims, [DTFFT_TRANSFORM_R2R, DTFFT_TRANSFORM_C2C, DTFFT_TRANSFORM_R2R], &
                              DTFFT_DOUBLE, DTFFT_SUCCESS)
    call test%finalize()

contains

    subroutine check_execute_status(name, global_dims, axes, precision, expected)
        character(len=*), intent(in) :: name
        integer(int32), intent(in) :: global_dims(:), expected
        type(dtfft_transform_t), intent(in) :: axes(:)
        type(dtfft_precision_t), intent(in) :: precision
        type(dtfft_plan_mixed_t) :: plan
        integer(int8), allocatable, target :: zeros(:)
        type(c_ptr) :: input, output
        integer(int64) :: bytes
        integer(int32) :: error_code, failures

        failures = test%failure_count()
        call plan%create(global_dims, axes, precision=precision, executor=DTFFT_EXECUTOR_NONE, error_code=error_code)
        call test%check(name//" create plan", error_code, DTFFT_SUCCESS)
        if (test%failure_count() /= failures) return

        bytes = plan%get_alloc_bytes()
        allocate(zeros(bytes), source=0_int8)
        input = plan%mem_alloc_ptr(bytes)
        output = plan%mem_alloc_ptr(bytes)
        call copy_to_platform(plan_platform(plan), input, c_loc(zeros), bytes)
        call plan%execute_ptr(input, output, DTFFT_EXECUTE_FORWARD, aux=c_null_ptr, error_code=error_code)
        call test%check(name//" forward", error_code, expected)
        if (expected == DTFFT_ERROR_R2C_EXECUTE_CALLED) then
            call plan%execute_ptr(input, input, DTFFT_EXECUTE_FORWARD, aux=c_null_ptr, error_code=error_code)
            call test%check(name//" forward in place", error_code, expected)
            call plan%execute_ptr(input, output, DTFFT_EXECUTE_BACKWARD, aux=c_null_ptr, error_code=error_code)
            call test%check(name//" backward", error_code, expected)
            call plan%execute_ptr(input, input, DTFFT_EXECUTE_BACKWARD, aux=c_null_ptr, error_code=error_code)
            call test%check(name//" backward in place", error_code, expected)
        endif
        call plan%mem_free_ptr(input)
        call plan%mem_free_ptr(output)
        call plan%destroy(error_code)
        call test%check(name//" destroy plan", error_code, DTFFT_SUCCESS)
    end subroutine check_execute_status

    subroutine check_case(global_dims, process_grid, final_reshape)
        integer(int32), intent(in) :: global_dims(:), process_grid(:)
        logical, intent(in) :: final_reshape
        type(dtfft_config_t) :: config
        type(dtfft_plan_mixed_t) :: plan
        type(dtfft_pencil_t) :: brick
        integer(int32) :: dimensions, coord(size(global_dims)), lower(size(global_dims)), upper(size(global_dims))
        integer(int32) :: error_code, failures, operation
        logical :: with_bricks
        character(len=64) :: name

        dimensions = size(global_dims)
        with_bricks = process_grid(1) > 1
        write(name, '(i0,"D bricks=",l1," final reshape=",l1,": ")') dimensions, with_bricks, final_reshape
        config = dtfft_config_t(interleaved_output=.true., enable_fourier_reshape=final_reshape, &
                                enable_y_slab=.false., enable_z_slab=.false., &
                                backend=DTFFT_BACKEND_MPI_A2A, reshape_backend=DTFFT_BACKEND_MPI_A2A)
        failures = test%failure_count()
        call dtfft_set_config(config, error_code)
        call test%check(trim(name)//" set config", error_code, DTFFT_SUCCESS)
        if (test%failure_count() /= failures) return

        if (with_bricks) then
            coord = 0
            coord(1) = mod(rank, process_grid(1))
            coord(dimensions) = rank / process_grid(1)
            lower = global_dims * coord / process_grid
            upper = global_dims * (coord + 1) / process_grid
            brick = dtfft_pencil_t(lower, upper - lower)
        endif

        ! Separate plans keep persistent MPI requests tied to their own buffers.
        do operation = 1, 2
            failures = test%failure_count()
            if (with_bricks) then
                call plan%create(brick, TRANSFORMS(:dimensions), precision=DTFFT_DOUBLE, &
                                 executor=DTFFT_EXECUTOR_NONE, error_code=error_code)
            else
                call plan%create(global_dims, TRANSFORMS(:dimensions), precision=DTFFT_DOUBLE, &
                                 executor=DTFFT_EXECUTOR_NONE, error_code=error_code)
            endif
            call test%check(trim(name)//" create plan", error_code, DTFFT_SUCCESS)
            if (test%failure_count() /= failures) return

            if (operation == 1) then
                call check_transposes(plan, dimensions, trim(name))
            else
                call check_execute(plan, dimensions, with_bricks, final_reshape, trim(name))
            endif
            call plan%destroy(error_code)
            call test%check(trim(name)//" destroy plan", error_code, DTFFT_SUCCESS)
        enddo
    end subroutine check_case

    subroutine check_transposes(plan, dimensions, name)
        class(dtfft_plan_t), intent(inout) :: plan
        integer(int32), intent(in) :: dimensions
        character(len=*), intent(in) :: name
        type(dtfft_pencil_t) :: from, to
        real(real64), allocatable, target :: input(:), output(:)
        type(c_ptr) :: input_ptr, output_ptr
        integer(int64) :: bytes
        integer(int32) :: axis, error_code, failures

        from = plan%get_pencil(DTFFT_LAYOUT_X_PENCILS)
        bytes = plan%get_alloc_bytes()
        input_ptr = plan%mem_alloc_ptr(bytes)
        output_ptr = plan%mem_alloc_ptr(bytes)
        allocate(input(bytes/8), output(bytes/8), source=0.0_real64)
        call fill_complex_input(input, from%size)

        do axis = 1, dimensions - 1
            failures = test%failure_count()
            call copy_to_platform(plan_platform(plan), input_ptr, c_loc(input), bytes)
            call copy_to_platform(plan_platform(plan), output_ptr, c_loc(output), bytes)
            call plan%transpose_ptr(input_ptr, output_ptr, FORWARD_TRANSPOSES(axis), aux=c_null_ptr, error_code=error_code)
            call test%check(name//" transpose "//FORWARD_NAMES(axis), error_code, DTFFT_SUCCESS)
            if (test%failure_count() /= failures) exit
            call copy_from_platform(plan_platform(plan), c_loc(output), output_ptr, bytes)
            to = plan%get_pencil(PENCIL_LAYOUTS(axis + 1))
            call test%check(name//" reported transpose format", to%format == DTFFT_FORMAT_COMPLEX_PLANAR)
            call test%check(name//" planar transpose output "//FORWARD_NAMES(axis), is_planar(output, to))
            input(:2 * to%size) = output(:2 * to%size)
            output = 0.0_real64
        enddo
        call plan%mem_free_ptr(input_ptr)
        call plan%mem_free_ptr(output_ptr)
    end subroutine check_transposes

    subroutine check_execute(plan, dimensions, with_bricks, final_reshape, name)
        class(dtfft_plan_t), intent(inout) :: plan
        integer(int32), intent(in) :: dimensions
        logical, intent(in) :: with_bricks, final_reshape
        character(len=*), intent(in) :: name
        type(dtfft_pencil_t) :: from, to
        real(real64), allocatable, target :: input(:), output(:)
        type(c_ptr) :: input_ptr, output_ptr
        integer(int64) :: bytes
        integer(int32) :: out_starts(dimensions), out_counts(dimensions), error_code, failures

        from = plan%get_pencil(merge(DTFFT_LAYOUT_X_BRICKS, DTFFT_LAYOUT_X_PENCILS, with_bricks))
        to = plan%get_pencil(merge(DTFFT_LAYOUT_Z_BRICKS, PENCIL_LAYOUTS(dimensions), final_reshape))
        call test%check(name//" input format", from%format == DTFFT_FORMAT_COMPLEX_INTERLEAVED)
        call test%check(name//" output format", to%format == DTFFT_FORMAT_COMPLEX_PLANAR)
        failures = test%failure_count()
        call plan%get_local_sizes(out_starts=out_starts, out_counts=out_counts, error_code=error_code)
        call test%check(name//" get output layout", error_code, DTFFT_SUCCESS)
        if (test%failure_count() /= failures) return
        call test%check(name//" output decomposition", all(out_starts == to%starts) .and. all(out_counts == to%counts))

        bytes = plan%get_alloc_bytes()
        input_ptr = plan%mem_alloc_ptr(bytes)
        output_ptr = plan%mem_alloc_ptr(bytes)
        allocate(input(bytes/8), output(bytes/8), source=0.0_real64)
        call fill_complex_input(input, from%size)
        failures = test%failure_count()
        call copy_to_platform(plan_platform(plan), input_ptr, c_loc(input), bytes)
        call copy_to_platform(plan_platform(plan), output_ptr, c_loc(output), bytes)
        call plan%execute_ptr(input_ptr, output_ptr, DTFFT_EXECUTE_FORWARD, aux=c_null_ptr, error_code=error_code)
        call test%check(name//" execute", error_code, DTFFT_SUCCESS)
        if (test%failure_count() == failures) then
            call copy_from_platform(plan_platform(plan), c_loc(output), output_ptr, bytes)
            call test%check(name//" planar execute output", is_planar(output, to))
        endif
        call plan%mem_free_ptr(input_ptr)
        call plan%mem_free_ptr(output_ptr)
    end subroutine check_execute

    subroutine fill_complex_input(input, elements)
        real(real64), intent(inout) :: input(:)
        integer(int64), intent(in) :: elements

        input(1:2 * elements:2) = 1.0_real64
        input(2:2 * elements:2) = 2.0_real64
    end subroutine fill_complex_input

    logical function is_planar(output, pencil)
        real(real64), intent(in) :: output(:)
        type(dtfft_pencil_t), intent(in) :: pencil
        integer(int64) :: row_size, row, start

        is_planar = .false.
        row_size = pencil%counts(1)
        do row = 0, product(int(pencil%counts(2:), int64)) - 1
            start = 2 * row * row_size
            if (any(output(start+1:start+row_size) /= 1.0_real64)) return
            if (any(output(start+row_size+1:start+2*row_size) /= 2.0_real64)) return
        enddo
        is_planar = .true.
    end function is_planar
end program test_mixed_transpose_only
