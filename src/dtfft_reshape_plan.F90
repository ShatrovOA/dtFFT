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
#include "dtfft.f03"
module dtfft_reshape_plan
!! This module describes [[reshape_plan]] class
use, intrinsic :: iso_fortran_env
use dtfft_abstract_backend, only: backend_helper
#if defined(DTFFT_WITH_CUDA) && defined(WITHOUT_DEVICE_AWARE)
use dtfft_pinned_memory, only: pinned_pool_scope
#endif
use dtfft_abstract_compressor, only: DTFFT_COMPRESSION_MODE_FIXED_RATE, operator(==)
use dtfft_compressor, only: dtfft_compression_config_t
use dtfft_abstract_reshape_handle, only: abstract_reshape_handle, reshape_container, create_args
use dtfft_config
use dtfft_errors
use dtfft_parameters
use dtfft_pencil, only: dtfft_pencil_t, pencil, pencil_init, get_float_buffer_size, DTFFT_FORMAT_DEFAULT, DTFFT_FORMAT_COMPLEX_INTERLEAVED, DTFFT_FORMAT_COMPLEX_PLANAR, operator(==), operator(/=)
use dtfft_abstract_reshape_plan, only: abstract_reshape_plan, allocate_plans, destroy_plans, execute_autotune
use dtfft_serializer
use dtfft_utils
#include "_dtfft_mpi.h"
#include "_dtfft_profile.h"
#include "_dtfft_cuda.h"
#include "_dtfft_private.h"
implicit none
private
public :: reshape_plan

#define SIDX CONF_DTFFT_RESHAPE_X_BRICKS_TO_PENCILS
#define EIDX CONF_DTFFT_RESHAPE_Z_BRICKS_TO_PENCILS


    integer(int32), parameter :: NEIGHBOR_GROUP = 1
    integer(int32), parameter :: STRIDED_GROUP = 2

    character(len=*), parameter :: RESHAPE_PLAN_TYPE = "__reshape_plan"


    type, extends(abstract_reshape_plan) :: reshape_plan
        !! Reshape Plan class
        !! This class is a container for transposition plans
        private
        integer(int32)             :: init_grid(3) = 0
        integer(int32)             :: final_grid(3) = 0
        TYPE_MPI_COMM, allocatable :: comms(:)
        logical                    :: is_final_enabled
    contains
        procedure, non_overridable, pass(self), public :: create            !! Creates transpose plan
        procedure, non_overridable, pass(self), public :: get_grid          !! Returns grid for specified reshape
        procedure                                      :: destroy_private => destroy
        procedure                                      :: load_private => load
        procedure                                      :: save_private => save
    end type reshape_plan

contains

    subroutine destroy(self)
        class(reshape_plan), intent(inout) :: self
        integer(int32)                     :: d, ierr

        ! if ( allocated(self%init_grid) ) deallocate(self%init_grid)
        ! if ( allocated(self%final_grid) ) deallocate(self%final_grid)
        ! call self%reshape_plan_base%destroy()
        if ( allocated(self%comms) ) then
            do d = 2, 3
                call MPI_Comm_free(self%comms(d), ierr)
            enddo
            deallocate(self%comms)
        endif
    end subroutine destroy

    subroutine save(self, fh)
        class(reshape_plan), intent(in)    :: self
        type(serializer),    intent(inout) :: fh

        call fh%save(RESHAPE_PLAN_TYPE)
        call fh%save(self%is_final_enabled)
        call fh%save(self%init_grid)
        call fh%save(self%final_grid)
    end subroutine save

    integer(int32) function load(self, fh) result(ierr)
        class(reshape_plan), intent(inout)    :: self
        type(serializer),    intent(inout)    :: fh
        character(len=len(RESHAPE_PLAN_TYPE)) :: plan_type

        ierr = DTFFT_SUCCESS
        call fh%load(plan_type)
        if ( plan_type /= RESHAPE_PLAN_TYPE ) then
            ierr = DTFFT_ERROR_FILE_INVALID
            return
        endif
        call fh%load(self%is_final_enabled)
        call fh%load(self%init_grid)
        call fh%load(self%final_grid)
    end function load

    subroutine get_grid(self, dim, grid)
        !! Returns grid decomposition for specified dimension
        class(reshape_plan), target, intent(in)  :: self
        !! Reshape plan
        integer(int8),               intent(in)  :: dim
        !! Dimension: 1 for initial grid, other values for final grid
        integer(int32), pointer,     intent(out) :: grid(:)
        !! Pointer to grid array

        if ( dim == 1 ) then
            grid => self%init_grid
        else
            grid => self%final_grid
        endif
    end subroutine get_grid

    function create(self, platform, ipencil, pencils, comm, local_comms, base_dtype, base_storage, effort, backend, &
        base_init_dtype, base_init_storage, is_hybrid, bricks, is_final_enabled, interleaved_output) result(error_code)
        !! Creates reshape plan
        !!
        !! This function initializes the reshape plan by creating communicators for brick layouts,
        !! setting up grid decompositions, and allocating reshape operation plans.
        class(reshape_plan),    intent(inout) :: self           !! Reshape plan to be initialized
        type(dtfft_platform_t), intent(in)    :: platform       !! Platform to create plan for (HOST or CUDA)
        type(pencil_init),      intent(in)    :: ipencil        !! Pencil decomposition passed by user
        type(pencil),           intent(in)    :: pencils(:)     !! Array of pencil decompositions for different layouts
        TYPE_MPI_COMM,          intent(in)    :: comm           !! Global MPI communicator
        TYPE_MPI_COMM,          intent(in)    :: local_comms(:) !! Local MPI communicators for each dimension
        TYPE_MPI_DATATYPE,      intent(in)    :: base_dtype     !! Base MPI datatype for complex data
        integer(int64),         intent(in)    :: base_storage   !! Number of bytes needed to store single complex element
        type(dtfft_effort_t),   intent(in)    :: effort         !! dtFFT planner effort level (ESTIMATE, MEASURE, PATIENT, EXHAUSTIVE)
        type(dtfft_backend_t),  intent(in)    :: backend        !! Communication backend used for transpose plans
        TYPE_MPI_DATATYPE,      intent(in)    :: base_init_dtype    !! Base MPI datatype for real data
        integer(int64),         intent(in)    :: base_init_storage  !! Number of bytes needed to store single real element
        logical,                intent(in)    :: is_hybrid          !! Is hybrid execution enabled
        type(pencil),           intent(out)   :: bricks(:)          !! Pencils describing brick data distribution
        logical,                intent(out)   :: is_final_enabled   !! Flag indicating if final reshape in Fourier space is enabled
        logical, optional,      intent(in)    :: interleaved_output !! Use interleaved complex data on the Fourier brick side.
        integer(int32)                        :: error_code     !! Error code: DTFFT_SUCCESS on success
        integer(int8)                         :: ndims      !! Number of dimensions
        integer(int8)                         :: d
        integer(int32)                        :: c_size, ierr
        TYPE_MPI_COMM, allocatable            :: temp_comms(:)
        integer(int64)                        :: min_buffer_size_real, min_buffer_size_complex, distribution_weight
        real(real64)                          :: ts, te
        type(dtfft_backend_t)                 :: backends(SIDX:EIDX)
        type(dtfft_backend_t)                 :: backend_to_use   !! Backend `init` is initialized with
#if defined(DTFFT_WITH_CUDA) && defined(WITHOUT_DEVICE_AWARE)
        type(pinned_pool_scope) :: staging_scope
#endif

        error_code = DTFFT_SUCCESS

        backend_to_use = get_conf_reshape_backend()
        if (self%is_loaded) backend_to_use = self%backend
        if (pencils(1)%format /= DTFFT_FORMAT_DEFAULT .and. is_backend_cufftmp(backend_to_use)) then
            error_code = DTFFT_ERROR_INVALID_BACKEND
            return
        endif

#ifdef DTFFT_WITH_COMPRESSION
        CHECK_CALL( self%init(RESHAPE_PLAN_TYPE, platform, effort, backend_to_use, DTFFT_EXHAUSTIVE, is_hybrid, comm, get_conf_reshape(), base_dtype), error_code )
#else
        CHECK_CALL( self%init(RESHAPE_PLAN_TYPE, platform, effort, backend_to_use, DTFFT_EXHAUSTIVE, is_hybrid, comm), error_code )
#endif

        if ( .not. is_backend_compatible(backend, self%backend) .and. effort%val < DTFFT_EXHAUSTIVE%val .and. backend /= DTFFT_BACKEND_ADAPTIVE ) then
            WRITE_WARN("Incompatible reshape backend detected, it has been ignored")
            self%backend = get_compatible(backend, platform)
        endif

        ndims = size(ipencil%dims, kind=int8)
        call bricks(1)%create(ndims, 1_int8, ipencil%dims, ipencil%comms, lstarts=ipencil%starts, lcounts=ipencil%counts, format=pencils(1)%format)
        distribution_weight = ipencil%distribution_weight

        call MPI_Comm_size(ipencil%comms(ndims), c_size, ierr)

        ! allocate( self%init_grid(ndims), self%final_grid(ndims) )
        do d = 1, ndims
            call MPI_Comm_size(ipencil%comms(d), self%init_grid(d), ierr)
        enddo

        allocate( temp_comms(ndims), self%comms(3) )

        ! Reshape displacements along X follow the original order of the bricks.
        call MPI_Comm_dup(ipencil%comms(1), self%comms(2), ierr)

        call create_custom_comm(local_comms(ndims), c_size, NEIGHBOR_GROUP, self%comms(3))
        call create_custom_comm(local_comms(ndims), c_size, STRIDED_GROUP, temp_comms(ndims))

        if ( ndims == 3 ) then
            temp_comms(2) = local_comms(2)
        endif

        block
            integer(int32) :: slow_count, min_start
            TYPE_MPI_COMM  :: final_comms(ndims)
            integer(int32) :: final_sizes(ndims)

            call MPI_Allreduce(pencils(ndims)%counts(ndims), slow_count, 1, MPI_INTEGER, MPI_SUM, self%comms(3), ierr)

            final_comms(1) = self%comms(3)
            final_sizes(1) = pencils(ndims)%counts(1)
            if ( ndims == 2 ) then
                final_comms(2) = MPI_COMM_SELF
                final_sizes(2) = slow_count
            else
                final_comms(2) = MPI_COMM_SELF
                final_comms(3) = MPI_COMM_SELF

                final_sizes(2) = pencils(ndims)%counts(2)
                final_sizes(3) = slow_count
            endif

            call bricks(2)%create(ndims, ndims, final_sizes, final_comms, lstarts=pencils(ndims)%starts, &
                lcounts = pencils(ndims)%counts, is_distributed = .true., distribution_weight = distribution_weight, format=pencils(ndims)%format)

            if (present(interleaved_output)) then
                if (interleaved_output .and. bricks(2)%format == DTFFT_FORMAT_COMPLEX_PLANAR) then
                    bricks(2)%format = DTFFT_FORMAT_COMPLEX_INTERLEAVED
                endif
            endif
            call MPI_Allreduce(pencils(ndims)%starts(ndims), min_start, 1, MPI_INTEGER, MPI_MIN, self%comms(3), ierr)
            bricks(2)%starts(ndims) = bricks(2)%starts(ndims) + min_start

            if ( ndims == 3 ) then
                bricks(2)%starts(2) = pencils(ndims)%starts(2)
            endif
        end block

        temp_comms(1) = self%comms(3)
        call MPI_Comm_size(temp_comms(1), self%final_grid(ndims), ierr)
        call MPI_Comm_size(temp_comms(2), self%final_grid(1), ierr)

        if ( ndims == 3 ) then
            call MPI_Comm_size(temp_comms(3), self%final_grid(2), ierr)
        endif
        if ( .not. self%is_loaded ) then
            self%is_final_enabled = self%final_grid(ndims) > 1 .and. get_conf_fourier_reshape_enabled()
        endif
        is_final_enabled = self%is_final_enabled

        call MPI_Comm_free(temp_comms(ndims), ierr)
        deallocate( temp_comms )

        min_buffer_size_real = get_float_buffer_size(bricks(1), pencils(1), base_init_storage)
        min_buffer_size_complex = get_float_buffer_size(bricks(2), pencils(ndims), base_storage)
        self%min_buffer_size = max(min_buffer_size_real, min_buffer_size_complex)

        if ( self%is_loaded ) then
            WRITE_INFO("Loaded reshape plan from file, autotune skipped")
        else if ( effort == DTFFT_EXHAUSTIVE ) then
#if defined(DTFFT_WITH_CUDA) && defined(WITHOUT_DEVICE_AWARE)
            if ( platform == DTFFT_PLATFORM_CUDA ) call staging_scope%open()
#endif
            ts = MPI_Wtime()

            PHASE_BEGIN("Autotune reshape plan", COLOR_AUTOTUNE)
            WRITE_INFO("Starting autotune of reshape plans...")
            call autotune_reshape_plan(platform, comm, self%comms, base_init_dtype, base_init_storage, base_dtype, base_storage, &
                bricks, pencils, self%stream, self%min_buffer_size * FLOAT_STORAGE_SIZE, self%compression_config, is_hybrid, backend, self%backend, backends)
            PHASE_END("Autotune reshape plan")
            WRITE_INFO("DTFFT_EXHAUSTIVE: Selected reshape backend is "//dtfft_get_backend_string(self%backend))

            te = MPI_Wtime()
            WRITE_INFO("Time spent on autotune: "//to_str(te - ts)//" [s]")
        endif
        ! self%backends(:) = backends(:)

        ts = MPI_Wtime()
        call self%helper%create(platform, comm, self%comms, is_backend_nccl(self%backend), [bricks(1), bricks(2), pencils(1), pencils(ndims)])
        call create_reshape_plans(self%plans, self%backend, platform, self%helper, effort, .false., &
            base_init_dtype, base_init_storage, base_dtype, base_storage, bricks, pencils, self%compression_config, is_hybrid, backends)

#if defined(DTFFT_WITH_CUDA) && defined(WITHOUT_DEVICE_AWARE)
        call staging_scope%close(self%helper%staging)
#endif
        te = MPI_Wtime()
        WRITE_INFO("Time spent on creating final reshape plans: "//to_str(te - ts)//" [s]")

        allocate( self%names(CONF_DTFFT_RESHAPE_X_BRICKS_TO_PENCILS:CONF_DTFFT_RESHAPE_Z_BRICKS_TO_PENCILS), self%colors(CONF_DTFFT_RESHAPE_X_BRICKS_TO_PENCILS:CONF_DTFFT_RESHAPE_Z_BRICKS_TO_PENCILS) )
        do d = CONF_DTFFT_RESHAPE_X_BRICKS_TO_PENCILS, CONF_DTFFT_RESHAPE_Z_BRICKS_TO_PENCILS
            self%names(d) = string("Reshape "//RESHAPE_NAMES(d))
            self%colors(d) = COLOR_RESHAPE_PALLETTE(d)
        end do
        self%is_loaded = .false.
    end function create

    subroutine create_custom_comm(old_comm, new_size, group_type, new_comm)
        !! Creates custom MPI communicator by splitting processes into groups
        !!
        !! This subroutine divides processes from an existing communicator into groups
        !! based on the specified group type: neighbor groups or strided groups.
        TYPE_MPI_COMM,  intent(in)  :: old_comm
        !! Original MPI communicator to split
        integer(int32), intent(in)  :: new_size
        !! Size of each group in the new communicator
        integer(int32), intent(in)  :: group_type
        !! Type of grouping: NEIGHBOR_GROUP (consecutive ranks) or STRIDED_GROUP (interleaved ranks)
        TYPE_MPI_COMM,  intent(out) :: new_comm
        !! Newly created MPI communicator
        integer(int32)              :: ierror
        integer(int32)              :: old_rank, old_size, color

        call MPI_Comm_rank(old_comm, old_rank, ierror)
        call MPI_Comm_size(old_comm, old_size, ierror)

        select case(group_type)
        case(NEIGHBOR_GROUP)
            color = old_rank / new_size
        case(STRIDED_GROUP)
            color = mod(old_rank, new_size)
        end select
        call MPI_Comm_split(old_comm, color, old_rank, new_comm, ierror)
    end subroutine create_custom_comm

    pure logical function is_backend_compatible(backend1, backend2)
        !! Checks if two communication backends are compatible
        !!
        !! Backends are compatible if they belong to the same family:
        !! MPI backends are compatible with each other, NCCL with NCCL, NVSHMEM with NVSHMEM.
        !!
        !! @return .true. if backends are compatible, .false. otherwise
        type(dtfft_backend_t), intent(in) :: backend1
        !! First backend to compare
        type(dtfft_backend_t), intent(in) :: backend2
        !! Second backend to compare

        is_backend_compatible = .true.
        if ( is_backend_mpi(backend1) .and. is_backend_mpi(backend2) ) return
        if ( is_backend_nccl(backend1) .and. is_backend_nccl(backend2) ) return
        if ( is_backend_nvshmem(backend1) .and. is_backend_nvshmem(backend2) ) return
        is_backend_compatible = .false.
    end function is_backend_compatible

    pure type(dtfft_backend_t) function get_compatible(backend, platform)
        !! Returns a compatible reshape backend for the given main backend and platform
        !!
        !! Selects an appropriate reshape backend based on the main backend family:
        !! - For MPI backends: returns MPI_P2P (GPU) or MPI_DATATYPE (CPU)
        !! - For NCCL backends: returns NCCL
        !! - For NVSHMEM backends: returns CUFFTMP
        !!
        !! @return Compatible backend for reshape operations
        type(dtfft_backend_t),  intent(in) :: backend
        !! Input backend from main FFT plan
        type(dtfft_platform_t), intent(in) :: platform
        !! Execution platform (HOST or CUDA)

        if ( is_backend_mpi(backend) ) then
            if ( platform == DTFFT_PLATFORM_CUDA ) then
                get_compatible = DTFFT_BACKEND_MPI_P2P
            else
                get_compatible = DTFFT_BACKEND_MPI_DATATYPE
            endif
        else if ( is_backend_nccl(backend) ) then
            get_compatible = DTFFT_BACKEND_NCCL
        else if ( is_backend_nvshmem(backend) ) then
            get_compatible = DTFFT_BACKEND_CUFFTMP
        endif
    end function get_compatible

    subroutine create_reshape_plans(plans, backend, platform, helper, effort, force_effort, base_init_dtype, base_init_storage, &
        base_dtype, base_storage, bricks, pencils, compression_config, is_hybrid, backends, plan_id)
        !! Creates and allocates all reshape operation plans
        !!
        !! This subroutine allocates and initializes plans for all four reshape operations:
        !! - X_BRICKS_TO_PENCILS: brick to pencil in X dimension (real space)
        !! - X_PENCILS_TO_BRICKS: pencil to brick in X dimension (real space)
        !! - Z_PENCILS_TO_BRICKS: pencil to brick in Z dimension (Fourier space)
        !! - Z_BRICKS_TO_PENCILS: brick to pencil in Z dimension (Fourier space)
        type(reshape_container), allocatable, intent(inout) :: plans(:)
        !! Array of reshape plan containers to be allocated and initialized
        type(dtfft_backend_t),                intent(in)    :: backend
        !! Communication backend to use for reshape operations
        type(dtfft_platform_t),               intent(in)    :: platform
        !! Execution platform (HOST or CUDA)
        type(backend_helper),                 intent(inout) :: helper
        !! Backend helper for communication setup
        type(dtfft_effort_t),                 intent(in)    :: effort
        !! dtFFT planner effort level
        logical,                              intent(in)    :: force_effort
        !!
        TYPE_MPI_DATATYPE,                    intent(in)    :: base_init_dtype
        !! Base MPI datatype for real space data
        integer(int64),                       intent(in)    :: base_init_storage
        !! Number of bytes needed to store single real element
        TYPE_MPI_DATATYPE,                    intent(in)    :: base_dtype
        !! Base MPI datatype for Fourier space data
        integer(int64),                       intent(in)    :: base_storage
        !! Number of bytes needed to store single complex element
        type(pencil), target,                 intent(in)    :: bricks(:)
        !! Pencils describing brick data distribution
        type(pencil), target,                 intent(in)    :: pencils(:)
        !! Array of pencil decompositions
        type(dtfft_compression_config_t),     intent(in)    :: compression_config
        !! Compression configuration for reshape plan
        logical,                              intent(in)    :: is_hybrid
        !! Is hybrid execution enabled
        type(dtfft_backend_t), optional,      intent(in)    :: backends(SIDX:EIDX)
        !! Adaptive backends
        integer(int8), optional,              intent(in)    :: plan_id
        !! Single plan id to create
        type(create_args)                                   :: args
        logical                                             :: is_adaptive

        if ( .not. allocated(plans) ) then
            if ( present(plan_id) ) then
                allocate( plans(plan_id:plan_id) )
            else
                allocate( plans(SIDX:EIDX) )
            endif
        endif

        is_adaptive = backend == DTFFT_BACKEND_ADAPTIVE

#ifdef DTFFT_DEBUG
        if ( is_adaptive .and. .not. present(backends) ) then
            INTERNAL_ERROR("is_adaptive .and. .not. present(backends)")
        endif
#endif
        ! if ( .not. allocated(plans) ) then
        if ( is_adaptive ) then
            call allocate_plans(plans, backends=backends)
        else
            call allocate_plans(plans, backend)
        endif
        ! endif

        args%platform = platform
        args%helper = helper
        args%effort = effort
        args%backend = backend
        args%force_effort = force_effort
        args%transpose_mode = TRANSPOSE_MODE_NOT_SET
        args%compression_config = compression_config
        args%base_type = base_init_dtype
        args%base_storage = base_init_storage
        if ( present(plan_id) ) then
            if ( plan_id == CONF_DTFFT_RESHAPE_Z_PENCILS_TO_BRICKS .or. plan_id == CONF_DTFFT_RESHAPE_Z_BRICKS_TO_PENCILS ) then
                args%base_type = base_dtype
                args%base_storage = base_storage
            endif
            block
                type(pencil), pointer :: p1, p2

                select case ( plan_id )
                case ( CONF_DTFFT_RESHAPE_X_BRICKS_TO_PENCILS )
                    p1 => bricks(1)
                    p2 => pencils(1)
                case ( CONF_DTFFT_RESHAPE_X_PENCILS_TO_BRICKS )
                    p1 => pencils(1)
                    p2 => bricks(1)
                case ( CONF_DTFFT_RESHAPE_Z_PENCILS_TO_BRICKS )
                    p1 => pencils(size(pencils))
                    p2 => bricks(2)
                case ( CONF_DTFFT_RESHAPE_Z_BRICKS_TO_PENCILS )
                    p1 => bricks(2)
                    p2 => pencils(size(pencils))
                case default
                    INTERNAL_ERROR("create_reshape_plans: unrecognized plan_id")
                endselect

                call plans(plan_id)%p%create(p1, p2, is_hybrid, args)
            end block
        else
            if ( is_adaptive ) args%backend = backends(CONF_DTFFT_RESHAPE_X_BRICKS_TO_PENCILS)
            call plans(CONF_DTFFT_RESHAPE_X_BRICKS_TO_PENCILS)%p%create(bricks(1), pencils(1), is_hybrid, args)
            if ( is_adaptive ) args%backend = backends(CONF_DTFFT_RESHAPE_X_PENCILS_TO_BRICKS)
            call plans(CONF_DTFFT_RESHAPE_X_PENCILS_TO_BRICKS)%p%create(pencils(1), bricks(1), is_hybrid, args)

            args%base_type = base_dtype
            args%base_storage = base_storage
            if ( is_adaptive ) args%backend = backends(CONF_DTFFT_RESHAPE_Z_PENCILS_TO_BRICKS)
            call plans(CONF_DTFFT_RESHAPE_Z_PENCILS_TO_BRICKS)%p%create(pencils(size(pencils)), bricks(2), is_hybrid, args)
            if ( is_adaptive ) args%backend = backends(CONF_DTFFT_RESHAPE_Z_BRICKS_TO_PENCILS)
            call plans(CONF_DTFFT_RESHAPE_Z_BRICKS_TO_PENCILS)%p%create(bricks(2), pencils(size(pencils)), is_hybrid, args)
        endif
    end subroutine create_reshape_plans

    subroutine autotune_reshape_plan(                                                                &
        platform, base_comm, comms, base_init_dtype, base_init_storage, base_dtype, base_storage, bricks, pencils, stream, &
        buffer_size, compression_config, is_hybrid, transpose_backend, best_backend, backends)
        !! Runs autotune for all backends
        type(dtfft_platform_t),           intent(in)    :: platform         !! Platform to create plan for
        TYPE_MPI_COMM,                    intent(in)    :: base_comm        !! 3D Cartesian comm
        TYPE_MPI_COMM,                    intent(in)    :: comms(:)         !! 1D comms
        TYPE_MPI_DATATYPE,                intent(in)    :: base_init_dtype  !! Base MPI datatype for real space data
        integer(int64),                   intent(in)    :: base_init_storage!! Number of bytes needed to store single real element
        TYPE_MPI_DATATYPE,                intent(in)    :: base_dtype       !! Base MPI datatype for Fourier space data
        integer(int64),                   intent(in)    :: base_storage     !! Number of bytes needed to store single complex element
        type(pencil),                     intent(in)    :: bricks(:)        !! Pencils describing brick data distribution
        type(pencil),                     intent(in)    :: pencils(:)       !! Array of pencil decompositions
        type(dtfft_stream_t),             intent(in)    :: stream           !! Stream to use
        integer(int64),                   intent(in)    :: buffer_size      !! Size of the buffer to use during autotune (in bytes)
        type(dtfft_compression_config_t), intent(in)    :: compression_config
        logical,                          intent(in)    :: is_hybrid      !! Is hybrid execution enabled
        type(dtfft_backend_t),            intent(in)    :: transpose_backend!! Backend used in transpose plans
        type(dtfft_backend_t),            intent(inout) :: best_backend     !! Best backend selected
        type(dtfft_backend_t),            intent(out)   :: backends(SIDX:EIDX)        !! Forward backends
        type(dtfft_backend_t), allocatable              :: backends_to_run(:)
        type(dtfft_backend_t)                           :: current_backend_id
        real(real32)                                    :: execution_time, best_time_
        integer(int32)                                  :: b
        integer(int8)                                   :: r
        type(reshape_container), allocatable            :: plans(:)
        logical                                         :: nccl_enabled
#ifdef DTFFT_WITH_CUDA
        logical :: nvshmem_enabled
#endif
        character(len=:), allocatable :: testing_phase
        type(backend_helper)          :: helper
        logical                       :: pipe_enabled, mpi_enabled, dtype_enabled, rma_enabled, fused_enabled
        logical                       :: compressed_enabled
#ifdef DTFFT_WITH_COMPRESSION
        type(dtfft_compression_config_t) :: conf
#endif
        logical      :: is_adaptive
        real(real32) :: timers(SIDX:EIDX)

        allocate( backends_to_run, source=VALID_BACKENDS )

        nccl_enabled = .false.
#ifdef DTFFT_WITH_CUDA
        nccl_enabled = .not. is_hybrid .and. platform == DTFFT_PLATFORM_CUDA .and. get_conf_nccl_enabled()
        nvshmem_enabled = get_conf_nvshmem_enabled()
#endif

        call helper%create(platform, base_comm, comms, nccl_enabled, [bricks(1), bricks(2), pencils(1), pencils(size(pencils))])

        pipe_enabled = get_conf_pipelined_enabled()
        dtype_enabled = get_conf_datatype_enabled() .and. .not. is_hybrid
        mpi_enabled = get_conf_mpi_enabled(is_hybrid)
        rma_enabled = get_conf_rma_enabled()
        fused_enabled = get_conf_fused_enabled()

        compressed_enabled = .false.

#ifdef DTFFT_WITH_COMPRESSION
        conf = get_conf_reshape()
        compressed_enabled = get_conf_compression_enabled() .and. conf%compression_mode == DTFFT_COMPRESSION_MODE_FIXED_RATE
#endif

        is_adaptive = best_backend == DTFFT_BACKEND_ADAPTIVE

        best_time_ = MAX_REAL32
        timers(:) = MAX_REAL32

        do b = 1, size(backends_to_run)
            current_backend_id = backends_to_run(b)
            if (pencils(1)%format /= DTFFT_FORMAT_DEFAULT .and. is_backend_cufftmp(current_backend_id)) cycle
            if ( .not. is_backend_compatible(transpose_backend, current_backend_id) .and. transpose_backend /= DTFFT_BACKEND_ADAPTIVE ) cycle
            if ( is_backend_pipelined(current_backend_id) .and. .not.pipe_enabled ) cycle
            if ( is_backend_mpi(current_backend_id) .and. .not.mpi_enabled .and. .not.current_backend_id == DTFFT_BACKEND_MPI_DATATYPE ) cycle
            if ( current_backend_id == DTFFT_BACKEND_MPI_DATATYPE .and. .not.dtype_enabled ) cycle
            if ( is_backend_rma(current_backend_id) .and. .not.rma_enabled ) cycle
            if ( is_backend_fused(current_backend_id) .and. .not. fused_enabled) cycle
            if ( is_backend_compressed(current_backend_id) .and. .not. compressed_enabled ) cycle
            if ( current_backend_id == DTFFT_BACKEND_ADAPTIVE ) cycle
            if ( is_hybrid .and. .not. is_backend_mpi(current_backend_id) ) cycle
#ifdef DTFFT_WITH_CUDA
            if ( platform == DTFFT_PLATFORM_CUDA ) then
                if ( current_backend_id == DTFFT_BACKEND_MPI_DATATYPE ) cycle
                if ( is_backend_nvshmem(current_backend_id) .and. .not.nvshmem_enabled ) cycle
                if ( is_backend_nccl(current_backend_id) .and. .not.nccl_enabled) cycle
                ! DTFFT_BACKEND_CUFFTMP == DTFFT_BACKEND_CUFFTMP_PIPELINED for this plan
                if ( current_backend_id == DTFFT_BACKEND_CUFFTMP_PIPELINED ) cycle
            else
                if ( is_backend_nccl(current_backend_id) .or. is_backend_nvshmem(current_backend_id) ) cycle
            endif
#endif

            allocate( testing_phase, source="Testing backend "//dtfft_get_backend_string(current_backend_id) )
            REGION_BEGIN(testing_phase, COLOR_AUTOTUNE2)
            WRITE_INFO(testing_phase)

            if ( is_adaptive ) then
                do r = SIDX, EIDX
                    execution_time = autotune_adaptive(platform, current_backend_id, base_comm, base_init_dtype, base_init_storage, base_dtype, &
                        base_storage, bricks, pencils, stream, buffer_size, compression_config, is_hybrid, helper, r)
                    if ( execution_time < timers(r) ) then
                        timers(r) = execution_time
                        backends(r) = current_backend_id
                    endif
                enddo
            else
                call create_reshape_plans(plans, current_backend_id, platform, helper, DTFFT_ESTIMATE, .true., base_init_dtype, base_init_storage, &
                    base_dtype, base_storage, bricks, pencils, compression_config, is_hybrid)

                execution_time = execute_autotune(plans, base_comm, current_backend_id, platform, helper, stream, buffer_size, is_hybrid, 4)
                if ( execution_time < best_time_ ) then
                    best_time_ = execution_time
                    best_backend = current_backend_id
                endif
                call destroy_plans(plans)
                deallocate( plans )
            endif

            REGION_END(testing_phase)
            deallocate(testing_phase)
        enddo

        call helper%destroy()

    end subroutine autotune_reshape_plan

    real(real32) function autotune_adaptive(platform, backend, base_comm, base_init_dtype, base_init_storage, base_dtype, base_storage, bricks, pencils, stream, &
        buffer_size, compression_config, is_hybrid, helper, plan_id) result(execution_time)

        type(dtfft_platform_t),           intent(in)    :: platform         !! Platform to create plan for
        type(dtfft_backend_t),            intent(in)    :: backend
        TYPE_MPI_COMM,                    intent(in)    :: base_comm        !! 3D Cartesian comm
        TYPE_MPI_DATATYPE,                intent(in)    :: base_init_dtype  !! Base MPI datatype for real space data
        integer(int64),                   intent(in)    :: base_init_storage!! Number of bytes needed to store single real element
        TYPE_MPI_DATATYPE,                intent(in)    :: base_dtype       !! Base MPI datatype for Fourier space data
        integer(int64),                   intent(in)    :: base_storage     !! Number of bytes needed to store single complex element
        type(pencil),                     intent(in)    :: bricks(:)        !! Pencils describing brick data distribution
        type(pencil),                     intent(in)    :: pencils(:)       !! Array of pencil decompositions
        type(dtfft_stream_t),             intent(in)    :: stream           !! Stream to use
        integer(int64),                   intent(in)    :: buffer_size      !! Size of the buffer to use during autotune (in bytes)
        type(dtfft_compression_config_t), intent(in)    :: compression_config
        logical,                          intent(in)    :: is_hybrid  !! Is hybrid execution enabled
        type(backend_helper),             intent(inout) :: helper
        integer(int8),                    intent(in)    :: plan_id
        type(string)                                    :: reshape
        type(reshape_container), allocatable            :: plans(:)

        reshape = string("Reshape "//RESHAPE_NAMES(plan_id))
        REGION_BEGIN(reshape%raw, COLOR_AUTOTUNE)
        WRITE_INFO("  "//reshape%raw)
        call create_reshape_plans(plans, backend, platform, helper, DTFFT_ESTIMATE, .true., base_init_dtype, base_init_storage, &
            base_dtype, base_storage, bricks, pencils, compression_config, is_hybrid, plan_id = plan_id)

        execution_time = execute_autotune(plans, base_comm, backend, platform, helper, stream, buffer_size, is_hybrid, 4)
        call destroy_plans(plans)
        REGION_END(reshape%raw)
        deallocate( plans )
        call reshape%destroy()
    end function autotune_adaptive
end module dtfft_reshape_plan
