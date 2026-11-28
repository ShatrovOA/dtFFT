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
program test_plan_config
use iso_fortran_env, only: int32
use dtfft
#ifdef DTFFT_WITH_MOCK_ENABLED
use iso_c_binding, only: c_int, c_loc
use dtfft_config, only: get_conf_stream, destroy_stream
use dtfft_parameters, only: NULL_STREAM
use dtfft_utils, only: is_same_ptr, is_null_ptr
#endif
#ifdef DTFFT_WITH_NCCL
use dtfft_interface_cuda_runtime, only: cudaGetDeviceCount, cudaSetDevice, cudaSuccess
#endif
use test_suite, only: test_suite_t, check_r2r_transpose_roundtrip
#include "_dtfft_mpi.h"
implicit none
    integer(int32) :: comm_size, comm_rank, ierr
    type(dtfft_config_t) :: config
    type(dtfft_pencil_t) :: pencil
    type(dtfft_plan_r2r_t) :: plan
    type(test_suite_t) :: test

    call test%create("Collective plan configuration")
    call MPI_Comm_size(MPI_COMM_WORLD, comm_size, ierr)
    call MPI_Comm_rank(MPI_COMM_WORLD, comm_rank, ierr)
    call test_collective_config()
#ifdef DTFFT_WITH_MOCK_ENABLED
    call test_stream_config()
#endif
    call test%finalize()

contains
    subroutine test_collective_config()
        integer(int32), parameter :: DIMS(3) = [8, 8, 8], BRICK_COUNTS(3) = [4, 4, 4]
        integer(int32) :: brick_domain(3)
        integer(int32) :: failures
#ifdef DTFFT_WITH_NCCL
        integer(int32) :: platform_override_length, device_count
        logical :: platform_overridden, have_cuda
#endif

        if ( comm_size < 2 ) return

        config = dtfft_config_t(backend=DTFFT_BACKEND_MPI_DATATYPE, reshape_backend=DTFFT_BACKEND_MPI_DATATYPE)
        if ( comm_rank == comm_size - 1 ) config%backend = DTFFT_BACKEND_MPI_P2P
        call dtfft_set_config(config)
        call plan%create(DIMS, error_code=ierr)
        call test%check("different transpose backends", ierr, DTFFT_ERROR_INVALID_BACKEND)

        config%backend = DTFFT_BACKEND_MPI_DATATYPE
        if ( comm_rank == comm_size - 1 ) config%reshape_backend = DTFFT_BACKEND_MPI_P2P
        call dtfft_set_config(config)
        brick_domain = BRICK_COUNTS * [comm_size, 1, 1]
        pencil = dtfft_pencil_t([comm_rank * BRICK_COUNTS(1), 0, 0], BRICK_COUNTS)
        call plan%create(pencil, error_code=ierr)
        call test%check("different active reshape backends", ierr, DTFFT_ERROR_INVALID_BACKEND)

        failures = test%failure_count()
        call plan%create(DIMS, error_code=ierr)
        call test%check("different unused reshape backends", ierr, DTFFT_SUCCESS)
        if ( test%failure_count() /= failures ) return
        call check_r2r_transpose_roundtrip(test, plan, "different unused reshape backends", DIMS)
        call plan%destroy()

        if ( comm_size /= 2 ) return
        if ( comm_rank == comm_size - 1 ) config%n_measure_iters = config%n_measure_iters + 1
        call dtfft_set_config(config)
        call plan%create(DIMS, effort=DTFFT_PATIENT, error_code=ierr)
        call test%check("different measurement counts", ierr, DTFFT_ERROR_INVALID_USAGE)

        config = dtfft_config_t(backend=DTFFT_BACKEND_MPI_DATATYPE, reshape_backend=DTFFT_BACKEND_ADAPTIVE)
        call dtfft_set_config(config)
        call plan%create(pencil, error_code=ierr)
        call test%check("reshape adaptive without sufficient effort", ierr, DTFFT_ERROR_INVALID_BACKEND)

        config%reshape_backend = DTFFT_BACKEND_MPI_DATATYPE
        call dtfft_set_config(config)
        failures = test%failure_count()
        call plan%create(pencil, error_code=ierr)
        call test%check("retry after reshape configuration error", ierr, DTFFT_SUCCESS)
        if ( test%failure_count() /= failures ) return
        call check_r2r_transpose_roundtrip(test, plan, "retry after reshape configuration error", brick_domain)
        call plan%destroy()

#ifdef DTFFT_WITH_NCCL
        call get_environment_variable("DTFFT_PLATFORM", length=platform_override_length)
        platform_overridden = platform_override_length > 0
        call MPI_Allreduce(MPI_IN_PLACE, platform_overridden, 1, MPI_LOGICAL, MPI_LOR, MPI_COMM_WORLD, ierr)
        if ( platform_overridden ) then
            if ( comm_rank == 0 ) write(*, '(a)') "Skipping hybrid NCCL checks: DTFFT_PLATFORM overrides rank-local configuration"
            return
        endif
        config = dtfft_config_t(backend=DTFFT_BACKEND_NCCL, reshape_backend=DTFFT_BACKEND_NCCL)
        if ( comm_rank == 0 ) config%platform = DTFFT_PLATFORM_CUDA
        call dtfft_set_config(config)
        call plan%create(DIMS, error_code=ierr)
        call test%check("hybrid NCCL transpose", ierr, DTFFT_ERROR_INVALID_PLATFORM_BACKEND)

        ! Plan creation validates the CUDA device before checking the reshape backend.
        if ( comm_rank == 0 ) then
            device_count = 0
            ierr = cudaGetDeviceCount(device_count)
            have_cuda = ierr == cudaSuccess .and. device_count > 0
            if ( have_cuda ) have_cuda = cudaSetDevice(0) == cudaSuccess
        endif
        call MPI_Bcast(have_cuda, 1, MPI_LOGICAL, 0, MPI_COMM_WORLD, ierr)
        if ( .not. have_cuda ) then
            if ( comm_rank == 0 ) write(*, '(a)') "Skipping hybrid NCCL reshape check: no usable CUDA device on rank 0"
            return
        endif

        config%backend = DTFFT_BACKEND_MPI_P2P
        call dtfft_set_config(config)
        call plan%create(pencil, error_code=ierr)
        call test%check("hybrid NCCL reshape", ierr, DTFFT_ERROR_INVALID_PLATFORM_BACKEND)
#endif
    end subroutine test_collective_config

#ifdef DTFFT_WITH_MOCK_ENABLED
    subroutine test_stream_config()
        integer(c_int), target :: stream_token = 0_c_int
        type(dtfft_stream_t) :: user_stream, selected_stream
        type(dtfft_config_t) :: user_config

        ! The mock accepts a synthetic handle so the configured stream can be distinguished from stream 0.
        user_stream = dtfft_stream_t(c_loc(stream_token))
        user_config = dtfft_config_t(stream=user_stream)
        call dtfft_set_config(user_config, ierr)
        call test%check("configure user stream", ierr, DTFFT_SUCCESS)
        selected_stream = get_conf_stream()
        call test%check("select user stream", is_same_ptr(selected_stream%stream, user_stream%stream))

        call dtfft_set_config(dtfft_config_t(stream=NULL_STREAM), ierr)
        call test%check("configure CUDA stream 0", ierr, DTFFT_SUCCESS)
        selected_stream = get_conf_stream()
        call test%check("select CUDA stream 0", is_null_ptr(selected_stream%stream))

        call dtfft_set_config(user_config, ierr)
        call test%check("restore user stream", ierr, DTFFT_SUCCESS)
        call dtfft_set_config(dtfft_config_t(), ierr)
        call test%check("configure internal stream", ierr, DTFFT_SUCCESS)
        selected_stream = get_conf_stream()
        call test%check("reset to internal stream", .not. is_same_ptr(selected_stream%stream, user_stream%stream))
        call destroy_stream()
    end subroutine test_stream_config
#endif

end program test_plan_config
