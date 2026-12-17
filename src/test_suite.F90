module test_suite
use iso_fortran_env, only: int8, int32, int64, output_unit, error_unit
use iso_c_binding, only: c_double, c_int32_t, c_ptr, c_f_pointer, c_loc, c_size_t, c_sizeof
use dtfft, only: dtfft_plan_t, dtfft_plan_r2r_t, DTFFT_SUCCESS, DTFFT_EXECUTE_FORWARD, DTFFT_EXECUTE_BACKWARD
use dtfft_parameters, only: dtfft_platform_t, DTFFT_PLATFORM_HOST, DTFFT_PLATFORM_CUDA, operator(==)
#include "dtfft_config.h"
#include "_dtfft_mpi.h"
#include "_dtfft_private.h"
#if defined(DTFFT_WITH_CUDA)
use dtfft_interface_cuda_runtime
#include "_dtfft_cuda.h"
#endif
use dtfft_utils
implicit none
private

public :: test_suite_t, check_r2r_transpose_roundtrip
public :: alloc_buffer, free_buffer, copy_to_platform, copy_from_platform
public :: plan_platform, plan_uses_device_memory, copy_test_buffer, coordinate_values

    type :: test_suite_t
    private
        integer(int32) :: comm_rank
        integer(int32) :: failures = 0_int32
        type(string), allocatable :: failed_tests(:)
    contains
        procedure :: create
        procedure :: finalize
        procedure, private :: check_integer
        procedure, private :: check_logical
        generic, public :: check => check_integer, check_logical
        procedure, public :: assert_true, assert_false
        procedure, public :: failure_count
    end type test_suite_t

contains

    subroutine create(self, name)
        class(test_suite_t), intent(inout)  :: self
        character(len=*),    intent(in)     :: name
        integer(int32)    :: ierr             !! Error code
        logical           :: is_mpi_init      !! Is MPI initialized?
        integer(int32) :: comm_size


        call MPI_Initialized(is_mpi_init, ierr)
        if ( .not. is_mpi_init ) then
            call MPI_Init(ierr)
        endif
        call MPI_Comm_size(MPI_COMM_WORLD, comm_size, ierr)
        call MPI_Comm_rank(MPI_COMM_WORLD, self%comm_rank, ierr)
        if ( self%comm_rank == 0 ) then
            write(output_unit, '(a)') repeat("=", 30)
            write(output_unit, '(a)') "  Test "//name
            write(output_unit, '(a,i0)')     "  Ranks: ", comm_size
            write(output_unit, '(a)') repeat("=", 30)
            flush(output_unit)
        endif
        allocate(self%failed_tests(100))
    end subroutine create

    subroutine finalize(self)
        class(test_suite_t), intent(inout)  :: self
        integer(int32)    :: ierr             !! Error code
        integer(int32) :: i

        if ( self%comm_rank == 0 ) then
            if ( self%failures == 0 ) then
                write(output_unit, "(a)") "All tests PASSED"
            else
                write(output_unit, "(i0,a)") self%failures, " test(s) FAILED"
                do i = 1, self%failures
                    write(output_unit, "(a)") self%failed_tests(i)%raw
                enddo
            endif
            flush(output_unit)
        endif
        call destroy_strings(self%failed_tests)
        if ( self%failures == 0 ) then
            call MPI_Finalize(ierr)
        else
            call MPI_Abort(MPI_COMM_WORLD, self%failures, ierr)
        endif
    end subroutine finalize

    subroutine check_integer(self, name, actual, expected)
        class(test_suite_t), intent(inout) :: self
        character(len=*), intent(in) :: name
        integer(int32), intent(in) :: actual, expected
        integer(int32) :: failed, local_failed, reported_actual
        integer(int32) :: comm_size, first_rank, ierr

        local_failed = merge(1_int32, 0_int32, actual /= expected)
        call MPI_Allreduce(local_failed, failed, 1, MPI_INTEGER4, MPI_MAX, MPI_COMM_WORLD, ierr)
        if ( failed == 0 ) return

        call MPI_Comm_size(MPI_COMM_WORLD, comm_size, ierr)
        call MPI_Allreduce(merge(actual, expected, local_failed /= 0), reported_actual, 1, &
                           MPI_INTEGER4, MPI_MAX, MPI_COMM_WORLD, ierr)
        call MPI_Allreduce(merge(self%comm_rank, comm_size, local_failed /= 0), first_rank, 1, &
                           MPI_INTEGER4, MPI_MIN, MPI_COMM_WORLD, ierr)
        self%failures = self%failures + 1_int32
        if ( self%comm_rank == 0 ) then
            write(output_unit, "(a, a, a, i0, a, i0, a, i0, a)") &
            "FAIL ", name, ": got ", reported_actual, ", expected ", expected, &
            " (first failing rank ", first_rank, ")"
            flush(output_unit)
        endif
        self%failed_tests(self%failures) = string(name)
    end subroutine check_integer

    subroutine check_logical(self, name, condition)
        class(test_suite_t), intent(inout) :: self
        character(len=*), intent(in) :: name
        logical, intent(in) :: condition
        integer(int32) :: failed, rank, ierr

        call MPI_Allreduce(merge(0_int32, 1_int32, condition), failed, 1, &
                           MPI_INTEGER4, MPI_MAX, MPI_COMM_WORLD, ierr)
        if ( failed == 0 ) return

        call MPI_Comm_rank(MPI_COMM_WORLD, rank, ierr)
        self%failures = self%failures + 1_int32
        if ( rank == 0 ) write(output_unit, "(a, a)") "FAIL ", name
        self%failed_tests(self%failures) = string(name)
    end subroutine check_logical

    subroutine assert_true(self, message, condition)
        class(test_suite_t), intent(inout) :: self
        character(len=*), intent(in) :: message
        logical, intent(in) :: condition
        integer(int32) :: rank, ierr

        if ( condition ) return

        self%failures = self%failures + 1_int32
        call MPI_Comm_rank(MPI_COMM_WORLD, rank, ierr)
        if ( rank == 0 ) write(error_unit, "(a)") "Assertion failed: "//trim(message)
        ! call MPI_Abort(MPI_COMM_WORLD, 1, ierr)
        self%failed_tests(self%failures) = string(message)
    end subroutine assert_true

    subroutine assert_false(self, message, condition)
        class(test_suite_t), intent(inout) :: self
        character(len=*), intent(in) :: message
        logical, intent(in) :: condition
        ! integer(int32) :: rank, ierr

        call self%assert_true(message, .not.condition)

        ! if ( .not. condition ) return

        ! self%failures = self%failures + 1_int32
        ! call MPI_Comm_rank(MPI_COMM_WORLD, rank, ierr)
        ! if ( rank == 0 ) write(error_unit, "(a)") "Assertion failed: "//trim(message)
        ! ! call MPI_Abort(MPI_COMM_WORLD, 1, ierr)
    end subroutine assert_false

    integer(int32) function failure_count(self)
        class(test_suite_t), intent(in) :: self

        failure_count = self%failures
    end function failure_count

    function alloc_buffer(platform, bytes) result(ptr)
    !! Allocates buffer on a given platform
        type(dtfft_platform_t), intent(in)  :: platform !! Target platform
        integer(int64),         intent(in)  :: bytes    !! Number of bytes to allocate
        type(c_ptr)                         :: ptr      !! Allocated buffer

        if ( platform == DTFFT_PLATFORM_HOST ) then
            ptr = mem_alloc_host(bytes)
        else
#ifdef DTFFT_WITH_CUDA
            CUDA_CALL( cudaMalloc(ptr, int(bytes, c_size_t)) )
#else
            INTERNAL_ERROR("CUDA platform requested in a build without CUDA")
#endif
        endif
        if ( is_null_ptr(ptr) ) then
            INTERNAL_ERROR("Failed to allocate "//to_str(bytes)//" bytes")
        endif
    end function alloc_buffer

    subroutine free_buffer(platform, ptr)
    !! Frees buffer allocated by `alloc_buffer`
        type(dtfft_platform_t), intent(in)  :: platform !! Target platform
        type(c_ptr),            intent(in)  :: ptr      !! Buffer to free

        if ( platform == DTFFT_PLATFORM_HOST ) then
            call mem_free_host(ptr)
        else
#ifdef DTFFT_WITH_CUDA
            CUDA_CALL( cudaFree(ptr) )
#endif
        endif
    end subroutine free_buffer

    subroutine copy_to_platform(platform, dst, src, bytes)
    !! Copies a host buffer to a buffer on the given platform.
        type(dtfft_platform_t), intent(in) :: platform
        type(c_ptr),            intent(in) :: dst, src
        integer(int64),         intent(in) :: bytes
        integer(int32) :: ierr

        ierr = copy_test_buffer(dst, src, int(bytes, c_size_t), platform == DTFFT_PLATFORM_CUDA, to_plan=.true.)
        if ( ierr /= DTFFT_SUCCESS ) then
            INTERNAL_ERROR("Failed to copy to platform buffer, error code "//to_str(ierr))
        endif
    end subroutine copy_to_platform

    subroutine copy_from_platform(platform, dst, src, bytes)
    !! Copies a buffer on the given platform to a host buffer.
        type(dtfft_platform_t), intent(in) :: platform
        type(c_ptr),            intent(in) :: dst, src
        integer(int64),         intent(in) :: bytes
        integer(int32) :: ierr

        ierr = copy_test_buffer(src, dst, int(bytes, c_size_t), platform == DTFFT_PLATFORM_CUDA, to_plan=.false.)
        if ( ierr /= DTFFT_SUCCESS ) then
            INTERNAL_ERROR("Failed to copy from platform buffer, error code "//to_str(ierr))
        endif
    end subroutine copy_from_platform

    type(dtfft_platform_t) function plan_platform(plan)
        class(dtfft_plan_t), intent(in) :: plan

#ifdef DTFFT_WITH_CUDA
        plan_platform = plan%get_platform()
#else
        plan_platform = DTFFT_PLATFORM_HOST
#endif
    end function plan_platform

    logical function plan_uses_device_memory(plan)
        class(dtfft_plan_t), intent(in) :: plan

        plan_uses_device_memory = plan_platform(plan) == DTFFT_PLATFORM_CUDA
    end function plan_uses_device_memory

    integer(int32) function copy_test_buffer(plan_buffer, host_buffer, n_bytes, on_device, to_plan) result(ierr)
        type(c_ptr), intent(in) :: plan_buffer, host_buffer
        integer(c_size_t), intent(in) :: n_bytes
        logical, intent(in) :: on_device, to_plan
        integer(int8), pointer :: plan_bytes(:), host_bytes(:)

        ierr = DTFFT_SUCCESS
        if ( n_bytes == 0 ) return
#ifdef DTFFT_WITH_CUDA
        if ( on_device ) then
            if ( to_plan ) then
                ierr = cudaMemcpy(plan_buffer, host_buffer, n_bytes, cudaMemcpyHostToDevice)
                if ( ierr == cudaSuccess ) ierr = cudaDeviceSynchronize()
            else
                ierr = cudaDeviceSynchronize()
                if ( ierr == cudaSuccess ) ierr = cudaMemcpy(host_buffer, plan_buffer, n_bytes, cudaMemcpyDeviceToHost)
            endif
            return
        endif
#endif
        call c_f_pointer(plan_buffer, plan_bytes, [n_bytes])
        call c_f_pointer(host_buffer, host_bytes, [n_bytes])
        if ( to_plan ) then
            plan_bytes = host_bytes
        else
            host_bytes = plan_bytes
        endif
    end function copy_test_buffer

    subroutine check_r2r_transpose_roundtrip(test, plan, case_name, domain)
    !! Checks both layouts of a 3D double-precision transpose-only R2R plan.
        class(test_suite_t), intent(inout) :: test
        type(dtfft_plan_r2r_t), intent(inout) :: plan
        character(len=*), intent(in) :: case_name
        integer(int32), intent(in) :: domain(3)
        real(c_double), allocatable, target :: host_input(:), host_output(:)
        real(c_double), allocatable :: expected_input(:), expected_output(:)
        integer(int32) :: ierr
        integer(int32) :: in_starts(3), in_counts(3), out_starts(3), out_counts(3)
        integer(int64) :: buffer_bytes, aux_bytes, strides(3)
        integer(c_size_t) :: input_bytes, output_bytes
        type(c_ptr) :: input_ptr, output_ptr, aux_ptr
        logical :: on_device

        call plan%report()
        buffer_bytes = plan%get_alloc_bytes(ierr)
        call test%check(case_name//": get allocation size", ierr, DTFFT_SUCCESS)
        call plan%get_local_sizes(in_starts, in_counts, out_starts, out_counts, error_code=ierr)
        call test%check(case_name//": get local sizes", ierr, DTFFT_SUCCESS)
        aux_bytes = plan%get_aux_bytes(ierr)
        call test%check(case_name//": get auxiliary size", ierr, DTFFT_SUCCESS)
        buffer_bytes = max(buffer_bytes, 8_int64)

        input_ptr = plan%mem_alloc_ptr(buffer_bytes, ierr)
        call test%check(case_name//": allocate input", ierr, DTFFT_SUCCESS)
        output_ptr = plan%mem_alloc_ptr(buffer_bytes, ierr)
        call test%check(case_name//": allocate output", ierr, DTFFT_SUCCESS)
        aux_ptr = plan%mem_alloc_ptr(max(aux_bytes, 8_int64), ierr)
        call test%check(case_name//": allocate auxiliary buffer", ierr, DTFFT_SUCCESS)
        on_device = plan_uses_device_memory(plan)
        input_bytes = int(product(in_counts), c_size_t) * c_sizeof(0.0_c_double)
        output_bytes = int(product(out_counts), c_size_t) * c_sizeof(0.0_c_double)
        allocate(host_input(max(1, product(in_counts))), host_output(max(1, product(out_counts))))

        strides = [1_int64, int(domain(1), int64), int(domain(1), int64) * domain(2)]
        expected_input = coordinate_values(in_starts, in_counts, strides)
        ! The forward layout stores coordinates in Z, X, Y order.
        expected_output = coordinate_values(out_starts, out_counts, strides([3, 1, 2]))
        host_input(:size(expected_input)) = expected_input
        host_output = 0.0_c_double
        ierr = copy_test_buffer(input_ptr, c_loc(host_input), input_bytes, on_device, to_plan=.true.)
        call test%check(case_name//": initialize input", ierr, DTFFT_SUCCESS)
        ierr = copy_test_buffer(output_ptr, c_loc(host_output), output_bytes, on_device, to_plan=.true.)
        call test%check(case_name//": initialize output", ierr, DTFFT_SUCCESS)

        call plan%execute_ptr(input_ptr, output_ptr, DTFFT_EXECUTE_FORWARD, aux_ptr, ierr)
        call test%check(case_name//": forward execute", ierr, DTFFT_SUCCESS)
        ierr = copy_test_buffer(output_ptr, c_loc(host_output), output_bytes, on_device, to_plan=.false.)
        call test%check(case_name//": read forward result", ierr, DTFFT_SUCCESS)
        call test%check(case_name//": forward data placement", count(host_output(:size(expected_output)) /= expected_output), 0)
        host_input = 0.0_c_double
        ierr = copy_test_buffer(input_ptr, c_loc(host_input), input_bytes, on_device, to_plan=.true.)
        call test%check(case_name//": clear input", ierr, DTFFT_SUCCESS)
        call plan%execute_ptr(output_ptr, input_ptr, DTFFT_EXECUTE_BACKWARD, aux_ptr, ierr)
        call test%check(case_name//": backward execute", ierr, DTFFT_SUCCESS)
        ierr = copy_test_buffer(input_ptr, c_loc(host_input), input_bytes, on_device, to_plan=.false.)
        call test%check(case_name//": read backward result", ierr, DTFFT_SUCCESS)
        call test%check(case_name//": forward/backward exact roundtrip", count(host_input(:size(expected_input)) /= expected_input), 0)

        call plan%mem_free_ptr(input_ptr, ierr)
        call plan%mem_free_ptr(output_ptr, ierr)
        call plan%mem_free_ptr(aux_ptr, ierr)
    end subroutine check_r2r_transpose_roundtrip

    function coordinate_values(starts, counts, strides) result(values)
        integer(int32), intent(in) :: starts(3), counts(3)
        integer(int64), intent(in) :: strides(3)
        real(c_double) :: values(product(counts))
        integer(int32) :: i, j, k

        values = [(((real(1_int64 + i * strides(1) + j * strides(2) + k * strides(3), c_double), &
                    i = starts(1), starts(1) + counts(1) - 1), &
                    j = starts(2), starts(2) + counts(2) - 1), &
                    k = starts(3), starts(3) + counts(3) - 1)]
    end function coordinate_values

end module test_suite
