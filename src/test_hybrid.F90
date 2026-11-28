!------------------------------------------------------------------------------------------------
! Copyright (c) 2021 - 2025, Oleg Shatrov
! All rights reserved.
! This file is part of dtFFT library.

! dtFFT is free software: you can redistribute it and/or modify
! it under the terms of the GNU General Public License as published by
! the Free Software Foundation, either version 3 of the License, or
! (at your option) any later version.

! dtFFT is distributed in the hope that it will be useful,
! but WITHOUT ANY WARRANTY; without even the implied warranty of
! MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
! GNU General Public License for more details.

! You should have received a copy of the GNU General Public License
! along with this program.  If not, see <https://www.gnu.org/licenses/>.
!------------------------------------------------------------------------------------------------
#include "dtfft_config.h"
#if defined(DTFFT_WITH_FFTW) && (defined(DTFFT_WITH_MOCK_ENABLED) || defined(DTFFT_WITH_CUFFT))
#define TEST_HYBRID_FFT
#endif
program test_hybrid
use iso_fortran_env, only: int8, int32, int64, real64
use iso_c_binding, only: c_loc, c_associated, c_size_t, c_sizeof
use dtfft
#ifdef DTFFT_WITH_ZFP
use dtfft_abstract_compressor, only: abstract_compressor
use dtfft_compressor, only: create_compressor, DTFFT_COMPRESSION_LIB_NONE
use dtfft_errors, only: DTFFT_ERROR_COMPRESSION_INVALID_LIBRARY, DTFFT_ERROR_COMPRESSION_INVALID_MODE, &
                        DTFFT_ERROR_COMPRESSION_INVALID_RATE
use dtfft_parameters, only: DIMS_PERMUTE_NONE
#endif
use test_suite, only: test_suite_t, check_r2r_transpose_roundtrip, copy_test_buffer, plan_uses_device_memory, coordinate_values
#ifndef DTFFT_WITH_MOCK_ENABLED
use dtfft_interface_cuda_runtime, only: cudaGetDeviceCount, cudaSetDevice, cudaSuccess
use dtfft_utils, only: is_device_ptr
#endif
#include "_dtfft_mpi.h"
implicit none
    integer(int32), parameter :: BRICK_COUNTS(3) = [4, 16, 8]
    integer(int32) :: comm_size, comm_rank, ierr, z_parts, domain(3), starts(3)
    integer(int32) :: platform_override_length
    logical :: platform_overridden
    type(dtfft_pencil_t) :: pencil
    type(dtfft_plan_r2r_t) :: plan
    type(test_suite_t) :: test
#ifndef DTFFT_WITH_MOCK_ENABLED
    integer(int32) :: device_count
    logical :: have_cuda
#endif

    call test%create("Hybrid plan execution and memory")
    call MPI_Comm_size(MPI_COMM_WORLD, comm_size, ierr)
    call MPI_Comm_rank(MPI_COMM_WORLD, comm_rank, ierr)
    call get_environment_variable("DTFFT_PLATFORM", length=platform_override_length)
    platform_overridden = platform_override_length > 0
    call MPI_Allreduce(MPI_IN_PLACE, platform_overridden, 1, MPI_LOGICAL, MPI_LOR, MPI_COMM_WORLD, ierr)
    if ( platform_overridden ) then
        if ( comm_rank == 0 ) write(*, '(a)') "Skipping hybrid test: DTFFT_PLATFORM overrides rank-local configuration"
        call MPI_Finalize(ierr)
        stop 77
    endif
#ifndef DTFFT_WITH_MOCK_ENABLED
    if ( comm_rank == 0 ) then
        device_count = 0
        ierr = cudaGetDeviceCount(device_count)
        have_cuda = ierr == cudaSuccess .and. device_count > 0
        if ( have_cuda ) have_cuda = cudaSetDevice(0) == cudaSuccess
    endif
    call MPI_Bcast(have_cuda, 1, MPI_LOGICAL, 0, MPI_COMM_WORLD, ierr)
    if ( .not. have_cuda ) then
        if ( comm_rank == 0 ) write(*, '(a)') "Skipping hybrid test: no CUDA device on rank 0"
        call MPI_Finalize(ierr)
        stop 77
    endif
#endif
    if ( comm_size >= 2 ) then
        z_parts = 1
        if ( mod(comm_size, 4) == 0 ) z_parts = 2
        domain = BRICK_COUNTS * [comm_size / z_parts, 1, z_parts]
        starts = BRICK_COUNTS * [comm_rank / z_parts, 0, mod(comm_rank, z_parts)]
        pencil = dtfft_pencil_t(starts, BRICK_COUNTS)

        call test_hybrid_backend("hybrid MPI P2P", DTFFT_BACKEND_MPI_P2P, DTFFT_ESTIMATE, BRICK_COUNTS)
        call test_hybrid_backend("hybrid adaptive", DTFFT_BACKEND_ADAPTIVE, DTFFT_EXHAUSTIVE, BRICK_COUNTS)
        call test_hybrid_async("hybrid async MPI P2P", DTFFT_BACKEND_MPI_P2P, [3, 5] * comm_size + 1)
        call test_hybrid_async("hybrid async MPI A2A uneven", DTFFT_BACKEND_MPI_A2A, [3, 5] * comm_size + 1)
        call test_hybrid_async("hybrid async MPI A2A even", DTFFT_BACKEND_MPI_A2A, [3, 5] * comm_size)
#ifdef DTFFT_WITH_ZFP
        if ( comm_size == 2 ) call test_hybrid_compression_config()
#endif
    endif
    call test%finalize()

contains

    subroutine test_hybrid_backend(case_name, backend, effort, bricks)
        character(len=*), intent(in) :: case_name
        type(dtfft_backend_t), intent(in) :: backend
        type(dtfft_effort_t), intent(in) :: effort
        integer(int32), intent(in) :: bricks(:)
        type(dtfft_config_t) :: config
        type(dtfft_backend_t) :: selected_backend
        integer(int32) :: failures, active_rank
        logical :: allocation_ok

        config = dtfft_config_t(backend=backend, reshape_backend=backend, enable_z_slab=.false., &
                                enable_fourier_reshape=.true., enable_mpi_backends=.true., &
                                enable_pipelined_backends=.false., enable_fused_backends=.false., enable_rma_backends=.false., &
                                n_measure_warmup_iters=0, n_measure_iters=2)
        if ( comm_rank == 0 ) config%platform = DTFFT_PLATFORM_CUDA
        call dtfft_set_config(config, ierr)
        call test%check(case_name//": set config", ierr, DTFFT_SUCCESS)
        failures = test%failure_count()
        call plan%create(pencil, effort=effort, executor=DTFFT_EXECUTOR_NONE, error_code=ierr)
        call test%check(case_name//": create plan", ierr, DTFFT_SUCCESS)
        if ( test%failure_count() /= failures ) return

        selected_backend = plan%get_backend(ierr)
        call test%check(case_name//": transpose backend", selected_backend == backend)
        selected_backend = plan%get_reshape_backend(ierr)
        call test%check(case_name//": reshape backend", selected_backend == backend)

        ! Only one participant allocates and frees before each collective test assertion.
        do active_rank = 0, comm_size - 1
            allocation_ok = .true.
            if ( comm_rank == active_rank ) allocation_ok = check_local_allocation()
            call test%check(case_name//": rank-local mem_alloc and mem_free", allocation_ok)
        enddo

        call check_r2r_transpose_roundtrip(test, plan, case_name, domain)
        call plan%destroy(ierr)
        call test%check(case_name//": destroy plan", ierr, DTFFT_SUCCESS)
#ifdef TEST_HYBRID_FFT
        call test_hybrid_fft(case_name//" C2C", effort, bricks)
#endif
    end subroutine test_hybrid_backend

    subroutine test_hybrid_async(tag, backend, dims)
        character(len=*), intent(in) :: tag
        type(dtfft_backend_t), intent(in) :: backend
        integer(int32), intent(in) :: dims(2)
        type(dtfft_layout_t), parameter :: layouts(*) = [DTFFT_LAYOUT_X_BRICKS, DTFFT_LAYOUT_X_PENCILS, DTFFT_LAYOUT_Y_PENCILS]
        integer(int32), parameter :: output_layouts(*) = [2, 3, 2, 1]
        character(len=20), parameter :: step_names(*) = [character(len=20) :: "bricks to X pencils", "X to Y", &
                                                                              "Y to X", "X pencils to bricks"]
        type(dtfft_config_t) :: config
        type(dtfft_pencil_t) :: brick, local_layouts(size(layouts))
        type(dtfft_request_t) :: request
        real(real64), pointer :: input(:), output(:), aux(:), swap(:)
        real(real64), allocatable, target :: host_buffer(:), expected(:)
        integer(int64) :: alloc_size, aux_size, strides(2)
        integer(c_size_t) :: bytes
        integer(int32) :: i, step, dst, failures, start_status, x_start, x_end
        logical :: on_device, started, is_reshape
        character(len=:), allocatable :: step_tag

        config = dtfft_config_t(backend=backend, reshape_backend=backend, enable_mpi_backends=.true.)
        if ( comm_rank == 0 ) config%platform = DTFFT_PLATFORM_CUDA
        failures = test%failure_count()
        call dtfft_set_config(config, ierr)
        call test%check(tag//": set config", ierr, DTFFT_SUCCESS)
        ! Split the bricks along X so forming X pencils requires an exchange.
        x_start = comm_rank * dims(1) / comm_size
        x_end = (comm_rank + 1) * dims(1) / comm_size
        brick = dtfft_pencil_t([x_start, 0], [x_end - x_start, dims(2)])
        call plan%create(brick, precision=DTFFT_DOUBLE, executor=DTFFT_EXECUTOR_NONE, error_code=ierr)
        call test%check(tag//": create plan", ierr, DTFFT_SUCCESS)
        if ( test%failure_count() /= failures ) return

        on_device = plan_uses_device_memory(plan)
        call test%check(tag//": rank platform", on_device .eqv. (comm_rank == 0))
        call test%check(tag//": transpose backend", plan%get_backend() == backend)
        call test%check(tag//": reshape backend", plan%get_reshape_backend() == backend)
        alloc_size = plan%get_alloc_size(ierr)
        call test%check(tag//": get allocation size", ierr, DTFFT_SUCCESS)
        aux_size = plan%get_aux_size(ierr)
        call test%check(tag//": get auxiliary size", ierr, DTFFT_SUCCESS)
        do i = 1, size(layouts)
            local_layouts(i) = plan%get_pencil(layouts(i), ierr)
            call test%check(tag//": get layout", ierr, DTFFT_SUCCESS)
        enddo
        call plan%mem_alloc(alloc_size, input, error_code=ierr)
        call test%check(tag//": allocate input", ierr, DTFFT_SUCCESS)
        call plan%mem_alloc(alloc_size, output, error_code=ierr)
        call test%check(tag//": allocate output", ierr, DTFFT_SUCCESS)
        call plan%mem_alloc(max(1_int64, aux_size), aux, error_code=ierr)
        call test%check(tag//": allocate auxiliary buffer", ierr, DTFFT_SUCCESS)

        if ( test%failure_count() == failures ) then
            strides = [1_int64, int(dims(1), int64)]
            expected = coordinate_values([brick%starts, 0], [brick%counts, 1], [strides, 0_int64])
            bytes = size(expected, kind=c_size_t) * c_sizeof(0.0_real64)
            ierr = copy_test_buffer(c_loc(input), c_loc(expected), bytes, on_device, to_plan=.true.)
            call test%check(tag//": initialize X bricks", ierr, DTFFT_SUCCESS)

            allocate(host_buffer(alloc_size))
            do step = 1, size(output_layouts)
                dst = output_layouts(step)
                step_tag = tag//" "//trim(step_names(step))
                expected = coordinate_values([local_layouts(dst)%starts, 0], [local_layouts(dst)%counts, 1], &
                                             [cshift(strides, merge(1, 0, layouts(dst) == DTFFT_LAYOUT_Y_PENCILS)), 0_int64])
                bytes = size(expected, kind=c_size_t) * c_sizeof(0.0_real64)
                host_buffer(:size(expected)) = 0.0_real64
                ierr = copy_test_buffer(c_loc(output), c_loc(host_buffer), bytes, on_device, to_plan=.true.)
                call test%check(step_tag//": initialize output", ierr, DTFFT_SUCCESS)

                is_reshape = step == 1 .or. step == 4
                select case (step)
                case (1)
                    request = plan%reshape_start(input, output, DTFFT_RESHAPE_X_BRICKS_TO_PENCILS, aux, start_status)
                case (2)
                    request = plan%transpose_start(input, output, DTFFT_TRANSPOSE_X_TO_Y, aux, start_status)
                case (3)
                    request = plan%transpose_start(input, output, DTFFT_TRANSPOSE_Y_TO_X, aux, start_status)
                case (4)
                    request = plan%reshape_start(input, output, DTFFT_RESHAPE_X_PENCILS_TO_BRICKS, aux, start_status)
                end select
                started = c_associated(request%val)
                if ( is_reshape ) then
                    call plan%reshape_end(request, ierr)
                else
                    call plan%transpose_end(request, ierr)
                endif
                call test%check(step_tag//": start", start_status, DTFFT_SUCCESS)
                call test%check(step_tag//": end", ierr, DTFFT_SUCCESS)
                call test%check(step_tag//": request lifecycle", started .and. .not. c_associated(request%val))

                ierr = copy_test_buffer(c_loc(output), c_loc(host_buffer), bytes, on_device, to_plan=.false.)
                call test%check(step_tag//": read output", ierr, DTFFT_SUCCESS)
                call test%check(step_tag//": data placement", count(host_buffer(:size(expected)) /= expected), 0)
                swap => input
                input => output
                output => swap
            enddo
        endif

        if ( associated(input) ) call plan%mem_free(input)
        if ( associated(output) ) call plan%mem_free(output)
        if ( associated(aux) ) call plan%mem_free(aux)
        call plan%destroy(ierr)
        call test%check(tag//": destroy plan", ierr, DTFFT_SUCCESS)
    end subroutine test_hybrid_async

#ifdef DTFFT_WITH_ZFP
    subroutine test_hybrid_compression_config()
        real(real64), parameter :: RATE = 32.0_real64
        type(dtfft_compression_config_t) :: zfp_config, conf

        zfp_config = dtfft_compression_config_t(DTFFT_COMPRESSION_LIB_ZFP, DTFFT_COMPRESSION_MODE_FIXED_RATE, rate=RATE)
        conf = zfp_config
        if ( comm_rank == 1 ) conf%compression_lib = DTFFT_COMPRESSION_LIB_NONE
        call check_compression_error(conf, "hybrid ZFP: different libraries", DTFFT_ERROR_COMPRESSION_INVALID_LIBRARY)

        conf = zfp_config
        if ( comm_rank == 1 ) conf%rate = RATE / 2
        call check_compression_error(conf, "hybrid ZFP: different rates", DTFFT_ERROR_COMPRESSION_INVALID_RATE)

        conf = zfp_config
        if ( comm_rank == 1 ) then
            conf = dtfft_compression_config_t(DTFFT_COMPRESSION_LIB_ZFP, &
                DTFFT_COMPRESSION_MODE_FIXED_PRECISION, precision=32)
        endif
        call check_compression_error(conf, "hybrid ZFP: different modes", DTFFT_ERROR_COMPRESSION_INVALID_MODE)
    end subroutine test_hybrid_compression_config

    subroutine check_compression_error(conf, tag, expected_error)
        type(dtfft_compression_config_t), intent(in) :: conf
        integer(int32), intent(in) :: expected_error
        character(len=*), intent(in) :: tag
        type(dtfft_platform_t) :: platform
        class(abstract_compressor), allocatable :: compressor

        platform = DTFFT_PLATFORM_HOST
        if ( comm_rank == 0 ) platform = DTFFT_PLATFORM_CUDA
        ierr = create_compressor(conf, 3_int8, platform, MPI_REAL8, DIMS_PERMUTE_NONE, MPI_COMM_WORLD, .true., compressor)
        call test%check(tag, ierr, expected_error)
        if ( allocated(compressor) ) call compressor%destroy()
    end subroutine check_compression_error
#endif

#ifdef TEST_HYBRID_FFT
    subroutine test_hybrid_fft(case_name, effort, bricks)
        character(len=*), intent(in) :: case_name
        type(dtfft_effort_t), intent(in) :: effort
        integer(int32), intent(in) :: bricks(:)
        integer(int32), parameter :: IMPULSE(3) = [1, 2, 3]
        real(real64), parameter :: TOLERANCE = 1.0e-11_real64
        real(real64), parameter :: TWO_PI = 2.0_real64 * acos(-1.0_real64)
        complex(real64), parameter :: AMPLITUDE = cmplx(2.0_real64, -1.0_real64, real64)
        type(dtfft_plan_c2c_t) :: fft_plan
        type(dtfft_executor_t) :: executor
        complex(real64), pointer :: input(:), spectrum(:), aux(:)
        complex(real64), allocatable, target :: host_input(:), host_spectrum(:)
        complex(real64) :: expected_input(product(bricks)), expected
        integer(int64) :: alloc_size, aux_size
        integer(c_size_t) :: input_bytes, spectrum_bytes
        integer(int32) :: failures, out_starts(3), out_counts(3), local(3)
        integer(int32) :: x, y, z, position, mismatches
        real(real64) :: phase, normalization, phase_step(3)
        logical :: on_device

        failures = test%failure_count()
        executor = DTFFT_EXECUTOR_FFTW3
#ifndef DTFFT_WITH_MOCK_ENABLED
        if ( comm_rank == 0 ) executor = DTFFT_EXECUTOR_CUFFT
#endif
        call fft_plan%create(pencil, precision=DTFFT_DOUBLE, effort=effort, executor=executor, error_code=ierr)
        call test%check(case_name//": create plan", ierr, DTFFT_SUCCESS)
        if ( test%failure_count() /= failures ) return
        on_device = plan_uses_device_memory(fft_plan)

        call fft_plan%get_local_sizes(out_starts=out_starts, out_counts=out_counts, alloc_size=alloc_size, error_code=ierr)
        call test%check(case_name//": get output layout", ierr, DTFFT_SUCCESS)
        aux_size = fft_plan%get_aux_size(ierr)
        call test%check(case_name//": get auxiliary size", ierr, DTFFT_SUCCESS)

        call fft_plan%mem_alloc(alloc_size, input, error_code=ierr)
        call test%check(case_name//": allocate input", ierr, DTFFT_SUCCESS)
        call fft_plan%mem_alloc(alloc_size, spectrum, error_code=ierr)
        call test%check(case_name//": allocate spectrum", ierr, DTFFT_SUCCESS)
        call fft_plan%mem_alloc(max(1_int64, aux_size), aux, error_code=ierr)
        call test%check(case_name//": allocate auxiliary buffer", ierr, DTFFT_SUCCESS)

        if ( test%failure_count() == failures ) then
            allocate(host_input(size(expected_input)), host_spectrum(max(1, product(out_counts))))
            input_bytes = int(size(expected_input), c_size_t) * c_sizeof(AMPLITUDE)
            spectrum_bytes = int(product(out_counts), c_size_t) * c_sizeof(AMPLITUDE)
            expected_input = 0
            local = IMPULSE - starts
            if ( all(local >= 0) .and. all(local < bricks) ) then
                position = 1 + local(1) + bricks(1) * (local(2) + bricks(2) * local(3))
                expected_input(position) = AMPLITUDE
            endif
            host_input = expected_input
            host_spectrum = 0
            ierr = copy_test_buffer(c_loc(input), c_loc(host_input), input_bytes, on_device, to_plan=.true.)
            call test%check(case_name//": initialize input", ierr, DTFFT_SUCCESS)
            ierr = copy_test_buffer(c_loc(spectrum), c_loc(host_spectrum), spectrum_bytes, on_device, to_plan=.true.)
            call test%check(case_name//": initialize spectrum", ierr, DTFFT_SUCCESS)

            call fft_plan%execute(input, spectrum, DTFFT_EXECUTE_FORWARD, aux, ierr)
            call test%check(case_name//": forward FFT", ierr, DTFFT_SUCCESS)
            ierr = copy_test_buffer(c_loc(spectrum), c_loc(host_spectrum), spectrum_bytes, on_device, to_plan=.false.)
            call test%check(case_name//": read spectrum", ierr, DTFFT_SUCCESS)

            ! The output layout stores Z, X, Y, including when final reshape is enabled.
            phase_step = -TWO_PI * real(IMPULSE, real64) / real(domain, real64)
            position = 0
            mismatches = 0
            do y = out_starts(3), out_starts(3) + out_counts(3) - 1
                do x = out_starts(2), out_starts(2) + out_counts(2) - 1
                    do z = out_starts(1), out_starts(1) + out_counts(1) - 1
                        position = position + 1
                        phase = dot_product(phase_step, real([x, y, z], real64))
                        expected = AMPLITUDE * cmplx(cos(phase), sin(phase), real64)
                        if ( .not. (abs(host_spectrum(position) - expected) <= TOLERANCE) ) mismatches = mismatches + 1
                    enddo
                enddo
            enddo
            call test%check(case_name//": impulse spectrum", mismatches, 0)

            host_input = 0
            ierr = copy_test_buffer(c_loc(input), c_loc(host_input), input_bytes, on_device, to_plan=.true.)
            call test%check(case_name//": clear input", ierr, DTFFT_SUCCESS)
            call fft_plan%execute(spectrum, input, DTFFT_EXECUTE_BACKWARD, aux, ierr)
            call test%check(case_name//": backward FFT", ierr, DTFFT_SUCCESS)
            ierr = copy_test_buffer(c_loc(input), c_loc(host_input), input_bytes, on_device, to_plan=.false.)
            call test%check(case_name//": read backward result", ierr, DTFFT_SUCCESS)
            normalization = real(product(int(domain, int64)), real64)
            call test%check(case_name//": normalized roundtrip", &
                            all(abs(host_input / normalization - expected_input) <= TOLERANCE))
        endif

        if ( associated(input) ) call fft_plan%mem_free(input)
        if ( associated(spectrum) ) call fft_plan%mem_free(spectrum)
        if ( associated(aux) ) call fft_plan%mem_free(aux)
        call fft_plan%destroy(ierr)
        call test%check(case_name//": destroy plan", ierr, DTFFT_SUCCESS)
    end subroutine test_hybrid_fft
#endif

    logical function check_local_allocation() result(ok)
        integer(int64) :: alloc_size
        integer(int32), parameter :: LOWER_BOUND = -2
        real(real64), pointer :: buffer(:)
        real(real64), allocatable, target :: host_buffer(:)
        real(real64) :: rank_value
        integer(c_size_t) :: n_bytes
        logical :: on_device

        alloc_size = plan%get_alloc_size(ierr) + int(comm_rank, int64)
        ok = ierr == DTFFT_SUCCESS .and. alloc_size > 0_int64
        if ( .not. ok ) return

        call plan%mem_alloc(alloc_size, buffer, lbound=LOWER_BOUND, error_code=ierr)
        ok = ierr == DTFFT_SUCCESS .and. associated(buffer)
        if ( .not. ok ) return

        rank_value = real(comm_rank + 1, real64)
        ok = size(buffer, kind=int64) == alloc_size .and. lbound(buffer, 1) == LOWER_BOUND
        on_device = plan_uses_device_memory(plan)
#ifndef DTFFT_WITH_MOCK_ENABLED
        ok = ok .and. (is_device_ptr(c_loc(buffer)) .eqv. on_device)
#endif
        if ( ok ) then
            allocate(host_buffer(alloc_size), source=rank_value)
            n_bytes = int(alloc_size, c_size_t) * c_sizeof(rank_value)
            ierr = copy_test_buffer(c_loc(buffer), c_loc(host_buffer), n_bytes, on_device, to_plan=.true.)
            ok = ierr == DTFFT_SUCCESS
            if ( ok ) then
                host_buffer = 0
                ierr = copy_test_buffer(c_loc(buffer), c_loc(host_buffer), n_bytes, on_device, to_plan=.false.)
                ok = ierr == DTFFT_SUCCESS .and. all(host_buffer == rank_value)
            endif
        endif
        call plan%mem_free(buffer, ierr)
        ok = ok .and. ierr == DTFFT_SUCCESS
    end function check_local_allocation

end program test_hybrid
