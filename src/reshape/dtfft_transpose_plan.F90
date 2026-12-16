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
module dtfft_transpose_plan
!! Builds distributed [[transpose_plan]] objects between pencil layouts, including MPI process grids,
!! slab optimizations, backend autotuning, and serialization of plan settings.
use, intrinsic :: iso_fortran_env
use, intrinsic :: iso_c_binding
use dtfft_abstract_backend, only: backend_helper
#if defined(DTFFT_WITH_CUDA) && defined(WITHOUT_DEVICE_AWARE)
use dtfft_pinned_memory, only: pinned_pool_scope
#endif
#ifdef DTFFT_WITH_COMPRESSION
use dtfft_abstract_compressor
use dtfft_compressor, only: dtfft_compression_config_t
#endif
use dtfft_abstract_reshape_handle, only: reshape_container, create_args
use dtfft_config
use dtfft_errors
use dtfft_parameters
use dtfft_pencil
use dtfft_abstract_reshape_plan, only: allocate_plans, abstract_reshape_plan, execute_autotune, destroy_plans
use dtfft_serializer, only: serializer
use dtfft_utils
#include "_dtfft_mpi.h"
#include "_dtfft_profile.h"
#include "_dtfft_cuda.h"
#include "_dtfft_private.h"
implicit none
private
public :: transpose_plan

    character(len=*), parameter :: TRANSPOSE_PLAN_TYPE = "__transpose_plan"  !! Tag identifying a serialized transpose plan record.


    type, extends(abstract_reshape_plan) :: transpose_plan  !! Distributed transpose plan with slab flags and the selected MPI process grid.
        private
        logical        :: is_z_slab         !! Whether the Z-slab optimization is active.
        logical        :: is_y_slab         !! Whether the Y-slab optimization is active.
        integer(int32) :: grid_dims(3) = 0  !! Number of MPI ranks along each selected process-grid axis.
    contains
        procedure, non_overridable, pass(self), public :: create                      !! Builds the transpose plan and its pencil layouts.
        procedure, non_overridable, pass(self), public :: get_z_slab                  !! Returns .true. if Z-slab optimization is enabled
        procedure, non_overridable, pass(self), public :: get_y_slab                  !! Returns .true. if Y-slab optimization is enabled
        procedure                                      :: destroy_private => destroy  !! Transpose-specific hook called by the base plan destructor.
        procedure                                      :: load_private => load        !! Reads the transpose-specific settings.
        procedure                                      :: save_private => save        !! Writes the transpose-specific settings.
    end type transpose_plan

contains

    subroutine destroy(self)
        !! Invoked by the base plan destructor. The transpose plan owns no additional resources.
        class(transpose_plan), intent(inout) :: self  !! Transpose plan being destroyed by the base plan.
    end subroutine destroy

    function create(self, platform, dims, base_comm, effort, base_dtype, base_storage, is_hybrid, cart_comm, comms, pencils, ipencil, transforms) result(error_code)
        !! Creates the pencil layouts, MPI communicators, and forward and backward transpose plans.
        !! Autotunes the grid and transpose settings according to the requested planning effort.
        class(transpose_plan),             intent(inout) :: self           !! Transpose plan to initialize or reconstruct from loaded settings.
        type(dtfft_platform_t),            intent(in)    :: platform       !! Target execution platform.
        integer(int32),                    intent(in)    :: dims(:)        !! Global extent of each axis before any transform.
        TYPE_MPI_COMM,                     intent(in)    :: base_comm      !! MPI communicator containing the participating ranks.
        type(dtfft_effort_t),              intent(in)    :: effort         !! Planning effort that determines the scope of autotuning.
        TYPE_MPI_DATATYPE,                 intent(in)    :: base_dtype     !! MPI datatype of a base element.
        integer(int64),                    intent(in)    :: base_storage   !! Storage size of a base element in bytes.
        logical,                           intent(in)    :: is_hybrid      !! Whether the plan uses hybrid host and device execution.
        TYPE_MPI_COMM,                     intent(out)   :: cart_comm      !! MPI communicator spanning the process grid.
        TYPE_MPI_COMM,                     intent(out)   :: comms(:)       !! One-dimensional MPI communicator for each process-grid axis.
        type(pencil),                      intent(out)   :: pencils(:)     !! Pencil layouts after the corresponding axis transforms.
        type(pencil_init), optional,       intent(in)    :: ipencil        !! Optional user-supplied initial pencil distribution and communicators.
        type(dtfft_transform_t), optional, intent(in)    :: transforms(:)  !! Optional transform kinds in axis order for deriving mixed-transform pencil layouts.
        integer(int32)                                   :: error_code     !! dtFFT status code for plan creation.
        logical                     :: cond1                                 !! Whether the extents permit a slab split across all ranks along Z.
        logical                     :: cond2                                 !! Whether the extents permit a slab split across all ranks along Y.
        integer(int32), allocatable :: comm_dims(:)                          !! Initial process-grid shape from the caller or MPI_Dims_create.
        integer(int8)               :: ndims                                 !! Number of dimensions
        integer(int32)              :: comm_size                             !! Number of MPI processes
        integer(int32)              :: top_type                              !! Topology type
        integer(int32)              :: ierr                                  !! Error code
        logical                     :: is_custom_cart_comm                   !! Custom cartesian communicator provided by user
        integer(int8)               :: d
        TYPE_MPI_COMM               :: base_comm_                            !! Communicator used for planning, narrowed to the Z axis for a user-supplied Z slab.
        integer(int8)               :: n_transpose_plans
        integer(int32), allocatable :: best_decomposition(:)                 !! Process-grid shape retained after autotuning.
        type(pencil)                :: input_pencils(size(dims))             !! Pencil layouts into which each forward transpose writes.
        logical                     :: pencils_created                       !! Whether the initial grid is fixed and its pencil layouts have been created.
        real(real64)                :: ts, te                                !! Start and end times for the current planning phase, in seconds.
        ! integer(int8) :: best_forward_ids(3), best_backward_ids(3)
        logical               :: invalid_grid_selected                       !! Whether an initial grid axis has more ranks than grid points.
        logical               :: z_slab_from_conf, y_slab_from_conf          !! Whether configuration permits Z and Y slabs for this request, respectively.
        logical               :: exec_autotune                               !! Whether this request enters the profiling phase for autotuning.
        type(dtfft_backend_t) :: backend_to_use                              !! Configured backend or backend restored from a plan file.
#if defined(DTFFT_WITH_CUDA) && defined(WITHOUT_DEVICE_AWARE)
        type(pinned_pool_scope) :: staging_scope                             !! Temporary pinned-memory pool scope for CUDA benchmarking.
#endif
        type(dtfft_transpose_mode_t) :: transpose_mode, best_transpose_mode  !! Configured mode and selected whole-grid mode, respectively.
        type(dtfft_transpose_mode_t) :: fmodes(3), bmodes(3)                 !! Selected modes for forward and backward transpose stages, respectively.
        type(dtfft_backend_t)        :: fbacks(3), bbacks(3)                 !! Selected backends for forward and backward transpose stages, respectively.
        logical                      :: is_z_slab, is_y_slab

        error_code = DTFFT_SUCCESS

        backend_to_use = get_conf_backend()
        if (self%is_loaded) backend_to_use = self%backend
        if (present(transforms) .and. is_backend_cufftmp(backend_to_use)) then
            error_code = DTFFT_ERROR_INVALID_BACKEND
            return
        endif

#ifdef DTFFT_WITH_COMPRESSION
        CHECK_CALL( self%init(TRANSPOSE_PLAN_TYPE, platform, effort, backend_to_use, DTFFT_PATIENT, is_hybrid, base_comm, get_conf_transpose(), base_dtype), error_code )
#else
        CHECK_CALL( self%init(TRANSPOSE_PLAN_TYPE, platform, effort, backend_to_use, DTFFT_PATIENT, is_hybrid, base_comm), error_code )
#endif

        call MPI_Comm_size(base_comm, comm_size, ierr)
        call MPI_Topo_test(base_comm, top_type, ierr)
        base_comm_ = base_comm

        ndims = size(dims, kind=int8)
        allocate( comm_dims(ndims) )
        comm_dims(:) = 0

        is_custom_cart_comm = .false.
        is_z_slab = .false.; z_slab_from_conf = get_conf_z_slab_enabled()
        is_y_slab = .false.; y_slab_from_conf = get_conf_y_slab_enabled()

        if ( present(transforms) .and. ndims == 3 ) then
            z_slab_from_conf = z_slab_from_conf .and. can_combine(1)
            y_slab_from_conf = y_slab_from_conf .and. can_combine(2)
        endif

        invalid_grid_selected = .false.
        if ( present(ipencil) ) then
            is_custom_cart_comm = .true.
            do d = 1, ndims
                call MPI_Comm_size(ipencil%comms(d), comm_dims(d), ierr)
            enddo
            if ( comm_dims(1) /= 1 ) then
                error_code = DTFFT_ERROR_INVALID_COMM_FAST_DIM
                return
            endif
            if ( ndims == 3 ) then
                if (comm_dims(2) == 1 .and. z_slab_from_conf ) then
                    is_z_slab = .true.
                    base_comm_ = ipencil%comms(3)
                else if ( comm_dims(3) == 1 .and. y_slab_from_conf ) then
                    is_y_slab = .true.
                    base_comm_ = ipencil%comms(2)
                endif
            endif
        else ! ipencil not present
            if ( top_type == MPI_CART ) then
                is_custom_cart_comm = .true.
                block
                    integer(int32)              :: grid_ndims       ! Number of dims in user defined cartesian communicator
                    integer(int32), allocatable :: temp_dims(:)     ! Temporary dims needed by MPI_Cart_get
                    integer(int32), allocatable :: temp_coords(:)   ! Temporary coordinates needed by MPI_Cart_get
                    logical, allocatable        :: temp_periods(:)  ! Temporary periods needed by MPI_Cart_get

                    call MPI_Cartdim_get(base_comm_, grid_ndims, ierr)
                    if ( grid_ndims > ndims ) then
                        error_code = DTFFT_ERROR_INVALID_COMM_DIMS
                        return
                    endif
                    comm_dims(:) = 1
                    allocate(temp_dims(grid_ndims), temp_periods(grid_ndims), temp_coords(grid_ndims))
                    call MPI_Cart_get(base_comm_, grid_ndims, temp_dims, temp_periods, temp_coords, ierr)
                    if ( grid_ndims == ndims ) then
                        if ( temp_dims(1) /= 1 ) then
                            error_code = DTFFT_ERROR_INVALID_COMM_FAST_DIM
                            return
                        endif
                        comm_dims(:) = temp_dims
                    elseif ( grid_ndims == ndims - 1 ) then
                        comm_dims(2:) = temp_dims
                    elseif ( grid_ndims == ndims - 2 ) then
                        comm_dims(3) = temp_dims(1)
                    endif
                    deallocate(temp_dims, temp_periods, temp_coords)

                    do d = 2, ndims
                        if ( comm_dims(d) > dims(d) .and. .not. self%is_loaded ) then
                            WRITE_WARN("Number of MPI processes in direction "//to_str(d)//" greater then number of physical points: "//to_str(comm_dims(d))//" > "//to_str(dims(d)))
                        endif
                    enddo
                    if ( ndims == 3 ) then
                        if (comm_dims(2) == 1 .and. z_slab_from_conf ) then
                            is_z_slab = .true.
                        else if ( comm_dims(3) == 1 .and. y_slab_from_conf ) then
                            is_y_slab = .true.
                        endif
                    endif
                endblock
            else !  top_type /= MPI_CART
                comm_dims(:) = 0
                comm_dims(1) = 1
                cond1 = comm_size <= dims(ndims)
                cond2 = comm_size <= dims(1) .and. comm_size <= dims(2)
#ifdef DTFFT_WITH_CUDA
                if ( platform == DTFFT_PLATFORM_CUDA .or. is_hybrid ) then
                    cond1 = DEF_TILE_SIZE <= dims(ndims) / comm_size
                    cond2 = DEF_TILE_SIZE <= dims(1) / comm_size .and. DEF_TILE_SIZE <= dims(2) / comm_size
                endif
#endif
                if ( ndims == 3 ) then
                    if ( cond1 .and. z_slab_from_conf ) then
                        comm_dims(2) = 1
                        comm_dims(3) = comm_size
                        is_z_slab = .true.
                    else if ( cond2 .and. y_slab_from_conf ) then
                        comm_dims(2) = comm_size
                        comm_dims(3) = 1
                        is_y_slab = .true.
                    else if ( cond1 ) then
                        comm_dims(2) = 1
                        comm_dims(3) = comm_size
                    else if ( cond2 ) then
                        comm_dims(2) = comm_size
                        comm_dims(3) = 1
                    endif
                endif
                call MPI_Dims_create(comm_size, int(ndims, int32), comm_dims, ierr)
                if(dims(ndims - 1) < comm_dims(ndims - 1) .or. dims(ndims) < comm_dims(ndims) ) then
                    WRITE_WARN("Unable to create correct grid decomposition.")
                    invalid_grid_selected = .true.
                endif
            endif
        endif

        if ( self%is_loaded ) then
            comm_dims(:) = self%grid_dims(:ndims)
        else
            self%is_y_slab = is_y_slab
            self%is_z_slab = is_z_slab
        endif

        transpose_mode = get_conf_transpose_mode()
        best_transpose_mode = transpose_mode
        fmodes(:) = transpose_mode
        bmodes(:) = transpose_mode
        fbacks(:) = DTFFT_BACKEND_NONE
        bbacks(:) = DTFFT_BACKEND_NONE


        allocate( best_decomposition(ndims) )
        best_decomposition(:) = comm_dims(:)
        call MPI_Comm_size(base_comm_, comm_size, ierr)
        if ( comm_size == 1 .and. self%backend /= DTFFT_BACKEND_MPI_DATATYPE ) self%backend = DTFFT_BACKEND_NONE

        pencils_created = .false.
        if ( ndims == 2 .or. is_custom_cart_comm .or. self%is_z_slab .or. self%is_y_slab ) then
            pencils_created = .true.
            call create_pencils_and_comm(dims, base_comm_, comm_dims, cart_comm, comms, pencils, input_pencils, ipencil=ipencil, transforms=transforms)
        endif

        ts = MPI_Wtime()

        exec_autotune = (effort%val >= DTFFT_MEASURE%val .and. .not.pencils_created ) .or. (effort%val >= DTFFT_PATIENT%val) .and. comm_size > 1
        if ( exec_autotune .and. .not.self%is_loaded ) then
            PHASE_BEGIN("Autotune transpose plan", COLOR_AUTOTUNE)
            WRITE_INFO("Starting autotune of transpose plans...")
        endif

        if ( self%is_loaded ) then
            WRITE_INFO("Loaded transpose plan from file, autotune skipped")
        else if ( effort%val >= DTFFT_PATIENT%val .and. comm_size > 1 .and. .not.invalid_grid_selected) then
#if defined(DTFFT_WITH_CUDA) && defined(WITHOUT_DEVICE_AWARE)
            if ( platform == DTFFT_PLATFORM_CUDA ) call staging_scope%open()
#endif
            if ( self%backend == DTFFT_BACKEND_ADAPTIVE ) then
                if ( pencils_created ) then
                    call run_autotune_backend(                                                                                                                  &
                        platform, comms, cart_comm, effort, transpose_mode, base_dtype, pencils, input_pencils, is_hybrid, base_storage, self%stream, self%is_z_slab, self%is_y_slab, &
                        fmodes, bmodes, backend = self%backend, fbacks = fbacks, bbacks = bbacks)
                else
                    call autotune_grid_decomposition(                                                                                                           &
                        platform, dims, base_comm_, effort, transpose_mode, base_dtype, base_storage, &
                        self%stream, is_hybrid, fmodes, bmodes, best_decomposition, backend = self%backend, fbacks = fbacks, bbacks = bbacks, transforms = transforms)
                endif
            else
                if ( pencils_created ) then
                    call run_autotune_backend(                                                                                                                  &
                        platform, comms, cart_comm, effort, transpose_mode, base_dtype, pencils, input_pencils, is_hybrid, base_storage, self%stream, self%is_z_slab, self%is_y_slab, &
                        fmodes, bmodes, best_backend = self%backend, best_transpose_mode = best_transpose_mode)
                else
                    call autotune_grid_decomposition(                                                                                                           &
                        platform, dims, base_comm_, effort, transpose_mode, base_dtype, base_storage, &
                        self%stream, is_hybrid, fmodes, bmodes, best_decomposition, best_backend = self%backend, best_transpose_mode = best_transpose_mode, transforms = transforms)
                endif
            endif
        else if ( ndims == 3                                                                                                                                    &
                .and. .not.is_custom_cart_comm                                                                                                                  &
                .and. .not.self%is_z_slab                                                                                                                       &
                .and. .not.self%is_y_slab                                                                                                                       &
                .and. effort == DTFFT_MEASURE                                                                                                                   &
                .and. comm_size > 1 ) then
#if defined(DTFFT_WITH_CUDA) && defined(WITHOUT_DEVICE_AWARE)
            if ( platform == DTFFT_PLATFORM_CUDA ) call staging_scope%open()
#endif
            call autotune_grid_decomposition(                                                                                                                   &
                platform, dims, base_comm_, effort, transpose_mode, base_dtype, base_storage, &
                self%stream, is_hybrid, fmodes, bmodes, best_decomposition, backend = self%backend, transforms = transforms)
        endif

        if ( exec_autotune .and. .not.self%is_loaded ) then
            PHASE_END("Autotune transpose plan")
        endif
        te = MPI_Wtime()

        if ( effort%val >= DTFFT_MEASURE%val .and. ndims > 2 .and. comm_size > 1 .and. .not.self%is_loaded ) then
            if ( self%is_z_slab ) then
                WRITE_INFO("Skipped search of MPI processor grid due to Z-slab optimization enabled")
            else if ( self%is_y_slab ) then
                WRITE_INFO("Skipped search of MPI processor grid due to Y-slab optimization enabled")
            else if ( is_custom_cart_comm ) then
                WRITE_INFO("Skipped search of MPI processor grid due to custom grid provided")
            else if ( invalid_grid_selected ) then
                WRITE_INFO("Skipped search of MPI processor grid due to lack of work per process")
            else
                WRITE_INFO("DTFFT_MEASURE: Selected MPI processor grid 1x"//to_str(best_decomposition(2))//"x"//to_str(best_decomposition(3)))
            endif
        endif
        if ( effort%val >= DTFFT_PATIENT%val .and. comm_size > 1 .and. .not.self%is_loaded ) then
            WRITE_INFO("DTFFT_PATIENT: Selected backend is "//dtfft_get_backend_string(self%backend))
        endif

        n_transpose_plans = ndims - 1_int8; if( self%is_z_slab ) n_transpose_plans = n_transpose_plans + 1_int8

        if ( effort%val >= DTFFT_PATIENT%val .and. self%backend == DTFFT_BACKEND_MPI_DATATYPE .and. comm_size > 1 .and. .not.self%is_loaded ) then
            WRITE_INFO("DTFFT_PATIENT: Selected transpose modes:")
            do d = 1, n_transpose_plans
                WRITE_INFO("    "//TRANSPOSE_NAMES( d)//": "//trim(TRANSPOSE_MODE_NAMES(fmodes(d)%val)))
                WRITE_INFO("    "//TRANSPOSE_NAMES(-d)//": "//trim(TRANSPOSE_MODE_NAMES(bmodes(d)%val)))
            enddo
        endif
        if ( exec_autotune .and. .not.self%is_loaded ) then
            WRITE_INFO("Time spent on autotune: "//to_str(te - ts)//" [s]")
        endif

        if ( .not.pencils_created ) then
            call create_pencils_and_comm(dims, base_comm_, best_decomposition, cart_comm, comms, pencils, input_pencils, transforms=transforms)
        endif


        self%grid_dims(:) = 0
        self%grid_dims(:ndims) = best_decomposition(:ndims)

        ts = MPI_Wtime()
        if ( .not. self%is_loaded ) then
            allocate( self%plans(-1 * n_transpose_plans:n_transpose_plans) )
            if ( self%backend == DTFFT_BACKEND_ADAPTIVE ) then
                block
                    type(dtfft_backend_t), allocatable :: backs(:)  !! Backends indexed by signed transpose identifier for adaptive plan allocation.

                    allocate( backs(-1 * n_transpose_plans:n_transpose_plans) )
                    do d = 1, n_transpose_plans
                        backs(-1 * n_transpose_plans + d - 1) = bbacks(n_transpose_plans - d + 1)
                        backs(d) = fbacks(d)
                    enddo
                    backs(0) = DTFFT_BACKEND_NONE

                    call allocate_plans(self%plans, backends=backs)

                    deallocate(backs)
                endblock
            else
                call allocate_plans(self%plans, self%backend)
            endif
        endif
        call self%helper%create(platform, cart_comm, comms, is_backend_nccl(self%backend), pencils)

        block
            type(create_args) :: args                                 !! Settings for creating the final transpose handles.
            logical           :: is_diff_transpose_mode, is_adaptive

            args%platform = platform
            args%helper = self%helper
            args%effort = effort
            args%backend = self%backend
            args%force_effort = .false.
            args%base_type = base_dtype
            args%base_storage = base_storage
            args%transpose_mode = best_transpose_mode
#ifdef DTFFT_WITH_COMPRESSION
            args%compression_config = self%compression_config
#endif
            is_adaptive = self%backend == DTFFT_BACKEND_ADAPTIVE
            is_diff_transpose_mode = is_adaptive .or. self%backend == DTFFT_BACKEND_MPI_DATATYPE

            do d = 1_int8, ndims - 1_int8
                if ( is_diff_transpose_mode ) args%transpose_mode = fmodes(d)
                if ( is_adaptive ) args%backend = fbacks(d)
                call self%plans(d)%p%create(pencils(d), input_pencils(d + 1), is_hybrid, args)
                if ( is_diff_transpose_mode ) args%transpose_mode = bmodes(d)
                if ( is_adaptive ) args%backend = bbacks(d)
                call self%plans(-d)%p%create(input_pencils(d + 1), pencils(d), is_hybrid, args)
            enddo
            if ( self%is_z_slab ) then
                if ( is_diff_transpose_mode ) args%transpose_mode = fmodes(3)
                if ( is_adaptive ) args%backend = fbacks(3)
                call self%plans(3)%p%create(pencils(1), input_pencils(3), is_hybrid, args)
                if ( is_diff_transpose_mode ) args%transpose_mode = bmodes(3)
                if ( is_adaptive ) args%backend = bbacks(3)
                call self%plans(-3)%p%create(input_pencils(3), pencils(1), is_hybrid, args)
            endif
        endblock
#if defined(DTFFT_WITH_CUDA) && defined(WITHOUT_DEVICE_AWARE)
        call staging_scope%close(self%helper%staging)
#endif
        te = MPI_Wtime()
        WRITE_INFO("Time spent on creating final transpose plans: "//to_str(te - ts)//" [s]")

        self%min_buffer_size = max(maxval(pencils%buffer_bytes(base_storage)), &
                                   maxval(input_pencils%buffer_bytes(base_storage))) / FLOAT_STORAGE_SIZE
        allocate( self%names(CONF_DTFFT_TRANSPOSE_Z_TO_X:CONF_DTFFT_TRANSPOSE_X_TO_Z), self%colors(CONF_DTFFT_TRANSPOSE_Z_TO_X:CONF_DTFFT_TRANSPOSE_X_TO_Z) )
        do d = CONF_DTFFT_TRANSPOSE_Z_TO_X, CONF_DTFFT_TRANSPOSE_X_TO_Z
            self%names(d) = string("Transpose "//TRANSPOSE_NAMES(d))
            self%colors(d) = COLOR_TRANSPOSE_PALLETTE(d)
        end do
        deallocate( best_decomposition, comm_dims )
        self%is_loaded = .false.
        error_code = DTFFT_SUCCESS
    contains
        logical function can_combine(axis)
        !! Whether a slab can process adjacent axes in one local stage.
            integer, intent(in) :: axis !! First axis of the pair in forward execution order.
            associate(first => transforms(axis), second => transforms(axis+1))
                can_combine = first == second .or. (first == DTFFT_TRANSFORM_R2C .and. second == DTFFT_TRANSFORM_C2C)
            end associate
        end function can_combine
    end function create

    subroutine save(self, fh)
        !! Writes the transpose plan tag, slab flags, and process grid to the serializer.
        class(transpose_plan), intent(in)    :: self  !! Transpose plan whose settings are written.
        type(serializer),      intent(inout) :: fh    !! Serializer positioned at the transpose plan record.

        call fh%save(TRANSPOSE_PLAN_TYPE)
        call fh%save(self%is_y_slab)
        call fh%save(self%is_z_slab)
        call fh%save(self%grid_dims)
    end subroutine save

    integer(int32) function load(self, fh) result(ierr)
        !! Checks the serialized plan tag and restores the slab flags and process grid.
        !! Returns DTFFT_SUCCESS on success or DTFFT_ERROR_FILE_INVALID for an unexpected tag.
        class(transpose_plan), intent(inout)    :: self  !! Transpose plan whose settings are restored.
        type(serializer),      intent(inout)    :: fh    !! Serializer positioned at the transpose plan record to read.
        character(len=len(TRANSPOSE_PLAN_TYPE)) :: plan_type  !! Plan type tag read from the serialized record.

        ierr = DTFFT_SUCCESS
        call fh%load(plan_type)
        if ( plan_type /= TRANSPOSE_PLAN_TYPE ) then
            ierr = DTFFT_ERROR_FILE_INVALID
            return
        endif
        call fh%load(self%is_y_slab)
        call fh%load(self%is_z_slab)
        call fh%load(self%grid_dims)
    end function load

    pure logical function get_z_slab(self)
        !! Returns .true. if Z-slab optimization is enabled
        class(transpose_plan), intent(in) :: self  !! Transpose plan instance.
        get_z_slab = self%is_z_slab
    end function get_z_slab

    pure logical function get_y_slab(self)
        !! Returns .true. if Y-slab optimization is enabled
        class(transpose_plan), intent(in) :: self  !! Transpose plan instance.
        get_y_slab = self%is_y_slab
    end function get_y_slab


    subroutine autotune_grid_decomposition(                                                                 &
        platform, dims, base_comm, effort, transpose_mode, base_dtype, base_storage, stream, is_hybrid, &
        fmodes, bmodes, best_decomposition, backend, min_execution_time, best_backend, best_transpose_mode, &
        fbacks, bbacks, transforms)
        !! Benchmarks candidate process grids and selects the one with the shortest measured transpose time.
        !! Uses an MPI-generated grid and default transpose settings when no candidate can be timed.
        type(dtfft_platform_t),                 intent(in)    :: platform               !! Target execution platform.
        integer(int32),                         intent(in)    :: dims(:)                !! Global extent of each axis before any transform.
        TYPE_MPI_COMM,                          intent(in)    :: base_comm              !! MPI communicator containing the participating ranks.
        type(dtfft_effort_t),                   intent(in)    :: effort                 !! Planning effort used to select autotuning options.
        type(dtfft_transpose_mode_t),           intent(in)    :: transpose_mode         !! Initial transpose mode used for benchmarking.
        TYPE_MPI_DATATYPE,                      intent(in)    :: base_dtype             !! MPI datatype of a base element.
        integer(int64),                         intent(in)    :: base_storage           !! Storage size of a base element in bytes.
        type(dtfft_stream_t),                   intent(in)    :: stream                 !! Execution stream used during benchmarking.
        logical,                                intent(in)    :: is_hybrid              !! Whether the plan uses hybrid host and device execution.
        type(dtfft_transpose_mode_t),           intent(inout) :: fmodes(:)              !! Transpose mode for each forward stage, updated by tuning.
        type(dtfft_transpose_mode_t),           intent(inout) :: bmodes(:)              !! Transpose mode for each backward stage, updated by tuning.
        integer(int32),                         intent(out)   :: best_decomposition(:)  !! Selected number of MPI ranks along each axis.
        type(dtfft_backend_t), optional,        intent(in)    :: backend                !! Backend to benchmark. Omit to search eligible backends, or pass DTFFT_BACKEND_ADAPTIVE to tune each transpose.
        real(real32), optional,                 intent(out)   :: min_execution_time     !! Best measured iteration time in milliseconds, or zero if no grid was timed.
        type(dtfft_backend_t), optional,        intent(out)   :: best_backend           !! Backend selected by the whole-grid benchmark.
        type(dtfft_transpose_mode_t), optional, intent(out)   :: best_transpose_mode    !! Transpose mode selected for the whole grid.
        type(dtfft_backend_t), optional,        intent(out)   :: fbacks(:)              !! Backends selected for individual forward transposes in adaptive tuning.
        type(dtfft_backend_t), optional,        intent(out)   :: bbacks(:)              !! Backends selected for individual backward transposes in adaptive tuning.
        type(dtfft_transform_t), optional,      intent(in)    :: transforms(:)          !! Optional transform kinds in axis order for deriving mixed-transform pencil layouts.
        integer(int8)                                         :: ndims
        type(dtfft_backend_t)                                 :: best_backend_
        type(dtfft_transpose_mode_t)                          :: best_transpose_mode_
        integer(int32)                                        :: comm_size, square_root, i, current_timer, k, ierr
        real(real32)                                          :: current_time, elapsed_time
        real(real32), allocatable                             :: timers(:)                                          !! Measured iteration time for each benchmarked grid.
        integer(int32), allocatable                           :: decomps(:, :)                                      !! Y and Z process-grid extents for each benchmarked grid.
        type(dtfft_backend_t), allocatable                    :: backends(:)                                        !! Selected whole-grid backend for each benchmarked grid.
        type(dtfft_transpose_mode_t), allocatable             :: transpose_modes(:)                                 !! Selected whole-grid mode for each benchmarked grid.
        type(dtfft_transpose_mode_t), allocatable             :: forw_modes(:, :)                                   !! Selected forward modes for each grid, with one column per benchmark.
        type(dtfft_transpose_mode_t), allocatable             :: back_modes(:, :)                                   !! Selected backward modes for each grid, with one column per benchmark.
        type(dtfft_transpose_mode_t)                          :: forw(3), back(3)
        type(dtfft_backend_t), allocatable                    :: fbacks_(:, :)                                      !! Selected forward backends for each grid, with one column per benchmark.
        type(dtfft_backend_t), allocatable                    :: bbacks_(:, :)                                      !! Selected backward backends for each grid, with one column per benchmark.
        type(dtfft_backend_t)                                 :: fbacks_local(3), bbacks_local(3)

        call MPI_Comm_size(base_comm, comm_size, ierr)
        ndims = size(dims, kind=int8)

        square_root = int(sqrt(real(comm_size, real64))) + 1
        allocate(timers(2 * square_root))
        allocate(decomps(2, 2 * square_root))
        allocate(backends(2 * square_root))
        allocate(transpose_modes(2 * square_root))
        allocate(forw_modes(3, 2 * square_root))
        allocate(back_modes(3, 2 * square_root))
        allocate(fbacks_(3, 2 * square_root))
        allocate(bbacks_(3, 2 * square_root))

        current_timer = 0
        do i = 1, square_root - 1
            if ( mod( comm_size, i ) /= 0 ) cycle

            forw(:) = fmodes(:)
            back(:) = bmodes(:)

            call autotune_grid(                                                                                                                         &
                platform, dims, base_comm, effort, transpose_mode, base_dtype, [1, i, comm_size / i], base_storage, stream, is_hybrid, forw, back, &
                backend = backend, best_time = current_time, best_backend = best_backend_, best_transpose_mode = best_transpose_mode_, fbacks = fbacks_local, bbacks = bbacks_local, transforms = transforms)
            if ( current_time > 0.0 ) then
                current_timer = current_timer + 1
                timers(current_timer) = current_time
                decomps(1, current_timer) = i
                decomps(2, current_timer) = comm_size / i
                forw_modes(:, current_timer) = forw(:)
                back_modes(:, current_timer) = back(:)
                backends(current_timer) = best_backend_
                transpose_modes(current_timer) = best_transpose_mode_
                fbacks_(:, current_timer) = fbacks_local(:)
                bbacks_(:, current_timer) = bbacks_local(:)
            endif

            if ( i /= comm_size / i) then
                forw(:) = fmodes(:)
                back(:) = bmodes(:)

                call autotune_grid(                                                                                                                     &
                    platform, dims, base_comm, effort, transpose_mode, base_dtype, [1, comm_size / i, i], base_storage, stream, is_hybrid, forw, back, &
                    backend = backend, best_time = current_time, best_backend = best_backend_, best_transpose_mode = best_transpose_mode_, fbacks = fbacks_local, bbacks = bbacks_local, transforms = transforms)
                if ( current_time > 0.0 ) then
                    current_timer = current_timer + 1
                    timers(current_timer) = current_time
                    decomps(1, current_timer) = comm_size / i
                    decomps(2, current_timer) = i
                    forw_modes(:, current_timer) = forw(:)
                    back_modes(:, current_timer) = back(:)
                    backends(current_timer) = best_backend_
                    transpose_modes(current_timer) = best_transpose_mode_
                    fbacks_(:, current_timer) = fbacks_local(:)
                    bbacks_(:, current_timer) = bbacks_local(:)
                endif
            endif
        enddo

        ! Fall back to an MPI-generated grid if every candidate was skipped.
        if ( current_timer == 0 ) then
            WRITE_WARN("Unable to execute grid autotuning. Setting default values")
            current_timer = 1
            timers(1) = 0.0_real32
            decomps(:, 1) = 0
            call MPI_Dims_create(comm_size, 2, decomps(:, 1), ierr)
            if ( present( backend ) ) then
                if ( backend /= DTFFT_BACKEND_ADAPTIVE ) then
                    backends(1) = backend
                else
                    backends(1) = get_correct_backend(DTFFT_BACKEND_NONE)
                endif
            else
                backends(1) = get_correct_backend(DTFFT_BACKEND_NONE)
            endif
            if ( present(fbacks) .and. present(bbacks) ) then
                fbacks_(:, 1) = DTFFT_BACKEND_NONE;    fbacks_(:, 1) = get_correct_backend(fbacks_(:, 1))
                bbacks_(:, 1) = DTFFT_BACKEND_NONE;    bbacks_(:, 1) = get_correct_backend(bbacks_(:, 1))
            endif
            forw_modes(:, 1) = transpose_mode
            back_modes(:, 1) = transpose_mode
            transpose_modes(1) = transpose_mode
        endif

        elapsed_time = MAX_REAL32
        k = 1
        do i = 1, current_timer
            if ( timers(i) < elapsed_time ) then
                elapsed_time = timers(i)
                k = i
            endif
        enddo

        best_decomposition(1) = 1
        best_decomposition(2) = decomps(1, k)
        best_decomposition(3) = decomps(2, k)

        fmodes(:) = forw_modes(:, k)
        bmodes(:) = back_modes(:, k)
        if ( present(best_backend) ) best_backend = backends(k)
        if ( present(min_execution_time) ) min_execution_time = elapsed_time
        if ( present(best_transpose_mode) ) best_transpose_mode = transpose_modes(k)
        if ( present(fbacks) ) fbacks(:) = fbacks_(:, k)
        if ( present(bbacks) ) bbacks(:) = bbacks_(:, k)
        deallocate( timers, decomps, backends, transpose_modes, forw_modes, back_modes, fbacks_, bbacks_ )
    end subroutine autotune_grid_decomposition

    subroutine autotune_grid(                                                                                       &
        platform, dims, base_comm, effort, transpose_mode, base_dtype, comm_dims, base_storage, stream, is_hybrid, &
        fmodes, bmodes, backend, best_time, best_backend, best_transpose_mode, fbacks, bbacks, transforms)
        !! Checks whether the candidate grid fits the pencil layouts, then benchmarks its transpose backends.
        type(dtfft_platform_t),                 intent(in)    :: platform             !! Target execution platform.
        integer(int32),                         intent(in)    :: dims(:)              !! Global extent of each axis before any transform.
        TYPE_MPI_COMM,                          intent(in)    :: base_comm            !! MPI communicator containing the participating ranks.
        type(dtfft_effort_t),                   intent(in)    :: effort               !! Planning effort used to select autotuning options.
        type(dtfft_transpose_mode_t),           intent(in)    :: transpose_mode       !! Initial transpose mode used for benchmarking.
        TYPE_MPI_DATATYPE,                      intent(in)    :: base_dtype           !! MPI datatype of a base element.
        integer(int32),                         intent(in)    :: comm_dims(:)         !! Number of MPI ranks along each process-grid axis.
        integer(int64),                         intent(in)    :: base_storage         !! Storage size of a base element in bytes.
        type(dtfft_stream_t),                   intent(in)    :: stream               !! Execution stream used during benchmarking.
        logical,                                intent(in)    :: is_hybrid            !! Whether the plan uses hybrid host and device execution.
        type(dtfft_transpose_mode_t),           intent(inout) :: fmodes(:)            !! Transpose mode for each forward stage, updated by tuning.
        type(dtfft_transpose_mode_t),           intent(inout) :: bmodes(:)            !! Transpose mode for each backward stage, updated by tuning.
        type(dtfft_backend_t), optional,        intent(in)    :: backend              !! Backend to benchmark. Omit to search eligible backends, or pass DTFFT_BACKEND_ADAPTIVE to tune each transpose.
        type(dtfft_backend_t), optional,        intent(out)   :: best_backend         !! Backend selected by the whole-grid benchmark.
        real(real32), optional,                 intent(out)   :: best_time            !! Best measured iteration time in milliseconds, or a negative value if the grid was skipped.
        type(dtfft_transpose_mode_t), optional, intent(out)   :: best_transpose_mode  !! Transpose mode selected for the whole grid.
        type(dtfft_backend_t), optional,        intent(out)   :: fbacks(:)            !! Backends selected for individual forward transposes in adaptive tuning.
        type(dtfft_backend_t), optional,        intent(out)   :: bbacks(:)            !! Backends selected for individual backward transposes in adaptive tuning.
        type(dtfft_transform_t), optional,      intent(in)    :: transforms(:)        !! Optional transform kinds in axis order for deriving mixed-transform pencil layouts.
        type(pencil)                                          :: input_pencils(size(dims))
        type(pencil), allocatable                             :: pencils(:)
        character(len=:), allocatable                         :: phase_name                 !! Caliper phase name
        integer(int8)                                         :: d, ndims
        TYPE_MPI_COMM, allocatable                            :: comms(:)
        TYPE_MPI_COMM                                         :: cart_comm
        integer(int32)                                        :: mpi_ierr
        integer(int8), allocatable                            :: cperm(:, :), dperm(:, :)
        integer(int32)                                        :: grid_extent(size(dims))    !! Global extent per axis used when checking a candidate, including any R2C reduction.

        best_time = -1.0
        ndims = size(dims, kind=int8)

        if ( ndims == 3 ) then
            call get_permutations(ndims, dperm, cperm)
            grid_extent = dims
            do d = 1, ndims
                if (present(transforms)) then
                    if (transforms(d) == DTFFT_TRANSFORM_R2C) grid_extent(d) = dims(d) / 2 + 1
                endif
                if ( grid_extent(dperm(2, d)) < comm_dims(cperm(2, d)) .or. grid_extent(dperm(3, d)) < comm_dims(cperm(3, d)) ) then
                    deallocate(dperm, cperm)
                    return
                endif
            enddo
            deallocate(dperm, cperm)
            allocate( phase_name, source = "Testing grid 1x"//to_str(comm_dims(2))//"x"//to_str(comm_dims(3)) )
        else
            allocate( phase_name, source = "Testing grid 1x"//to_str(comm_dims(2)) )
        endif

        WRITE_INFO("")
        WRITE_INFO(phase_name)
        REGION_BEGIN(phase_name, COLOR_AUTOTUNE)

        allocate( comms(ndims), pencils(ndims) )
        call create_pencils_and_comm(dims, base_comm, comm_dims, cart_comm, comms, pencils, input_pencils, transforms=transforms)

        call run_autotune_backend(platform, comms, cart_comm, effort, transpose_mode, base_dtype, pencils, input_pencils, is_hybrid, base_storage, stream, .false., .false., &
            fmodes, bmodes, backend, best_time, best_backend, best_transpose_mode, fbacks, bbacks)

        do d = 1, ndims
            call pencils(d)%destroy()
            call MPI_Comm_free(comms(d), mpi_ierr)
        enddo
        call MPI_Comm_free(cart_comm, mpi_ierr)
        deallocate( comms, pencils )
        REGION_END(phase_name)
    end subroutine autotune_grid

    subroutine run_autotune_backend(                                                                                            &
        platform, comms, cart_comm, effort, transpose_mode, base_dtype, pencils, input_pencils, is_hybrid, base_storage, stream, is_z_slab, is_y_slab, &
        fmodes, bmodes, backend, best_time, best_backend, best_transpose_mode, fbacks, bbacks)
        !! Benchmarks eligible backends for a fixed grid. Adaptive tuning selects a backend and mode
        !! for each transpose direction, while the other policies select a backend for the whole grid.
        type(dtfft_platform_t),                 intent(in)    :: platform                      !! Target execution platform.
        TYPE_MPI_COMM,                          intent(in)    :: comms(:)                      !! One-dimensional MPI communicator for each process-grid axis.
        TYPE_MPI_COMM,                          intent(in)    :: cart_comm                     !! MPI communicator spanning the process grid.
        type(dtfft_effort_t),                   intent(in)    :: effort                        !! Planning effort used to select autotuning options.
        type(dtfft_transpose_mode_t),           intent(in)    :: transpose_mode                !! Initial transpose mode used for benchmarking.
        TYPE_MPI_DATATYPE,                      intent(in)    :: base_dtype                    !! MPI datatype of a base element.
        type(pencil),                           intent(in)    :: pencils(:), input_pencils(:)  !! Pencils after each axis transform (pencils) and before it (input_pencils).
        logical,                                intent(in)    :: is_hybrid                     !! Whether the plan uses hybrid host and device execution.
        integer(int64),                         intent(in)    :: base_storage                  !! Storage size of a base element in bytes.
        type(dtfft_stream_t),                   intent(in)    :: stream                        !! Execution stream used during benchmarking.
        logical,                                intent(in)    :: is_z_slab                     !! Whether to use the direct X-to-Z and Z-to-X slab transposes.
        logical,                                intent(in)    :: is_y_slab                     !! Whether Y-slab optimization removes the second transpose stage.
        type(dtfft_transpose_mode_t),           intent(inout) :: fmodes(:)                     !! Transpose mode for each forward stage, updated by tuning.
        type(dtfft_transpose_mode_t),           intent(inout) :: bmodes(:)                     !! Transpose mode for each backward stage, updated by tuning.
        type(dtfft_backend_t), optional,        intent(in)    :: backend                       !! Backend to benchmark. Omit to search eligible backends, or pass DTFFT_BACKEND_ADAPTIVE to tune each transpose.
        real(real32), optional,                 intent(out)   :: best_time                     !! Selected whole-grid time or sum of adaptive per-transpose times, in milliseconds.
        type(dtfft_backend_t), optional,        intent(out)   :: best_backend                  !! Backend selected by the whole-grid benchmark.
        type(dtfft_transpose_mode_t), optional, intent(out)   :: best_transpose_mode           !! Transpose mode selected for the whole grid.
        type(dtfft_backend_t), optional,        intent(out)   :: fbacks(:)                     !! Backends selected for individual forward transposes in adaptive tuning.
        type(dtfft_backend_t), optional,        intent(out)   :: bbacks(:)                     !! Backends selected for individual backward transposes in adaptive tuning.
        type(dtfft_backend_t), allocatable                    :: backends_to_run(:), fbacks_(:), bbacks_(:)  !! Candidates to benchmark, followed by the best forward and backward choices for adaptive tuning.
        type(dtfft_backend_t)                                 :: current_backend_id, best_backend_           !! Backend under test and best whole-grid backend found so far, respectively.
        type(dtfft_transpose_mode_t)                          :: best_transpose_mode_
        logical                                               :: is_udb                                      !! Whether the caller selected a specific backend to benchmark.
        real(real32)                                          :: execution_time, best_time_
        integer(int32)                                        :: b, mode, first_mode, last_mode
        logical :: nccl_enabled
#ifdef DTFFT_WITH_CUDA
        logical :: nvshmem_enabled
#endif
        type(dtfft_backend_t) :: backend_                                                              !! Requested backend or adaptive selection policy.
        type(backend_helper)  :: helper
        type(create_args)     :: create_kwargs
        logical               :: pipe_enabled, mpi_enabled, dtype_enabled, rma_enabled, fused_enabled
        logical               :: compressed_enabled
#ifdef DTFFT_WITH_COMPRESSION
        type(dtfft_compression_config_t) :: conf
#endif
        integer(int32)            :: n_transpose_plans
        real(real32), allocatable :: ftimes(:), btimes(:)  !! Shortest adaptive timings for forward and backward stages, in milliseconds.

        n_transpose_plans = size(pencils, kind=int8) - 1_int8
        if ( is_z_slab ) n_transpose_plans = n_transpose_plans + 1

        allocate( fbacks_(n_transpose_plans), source=DTFFT_BACKEND_NONE )
        allocate( bbacks_(n_transpose_plans), source=DTFFT_BACKEND_NONE )
        allocate( ftimes(n_transpose_plans), source=MAX_REAL32 )
        allocate( btimes(n_transpose_plans), source=MAX_REAL32 )

        fbacks_(:) = DTFFT_BACKEND_NONE;   fbacks_(:) = get_correct_backend(fbacks_)
        bbacks_(:) = DTFFT_BACKEND_NONE;   bbacks_(:) = get_correct_backend(bbacks_)
        ftimes(:) = MAX_REAL32
        btimes(:) = MAX_REAL32
        if ( is_z_slab ) then
            ftimes(1:2) = 0.0_real32
            btimes(1:2) = 0.0_real32
        else if ( is_y_slab ) then
            ftimes(2) = 0.0_real32
            btimes(2) = 0.0_real32
        endif

        backend_ = DTFFT_BACKEND_NONE
        is_udb = .false.
        if ( present(backend) ) then
            backend_ = backend
            if ( backend == DTFFT_BACKEND_ADAPTIVE ) then
                allocate( backends_to_run, source=VALID_BACKENDS(1:size(VALID_BACKENDS) - 1) )
            else
                allocate( backends_to_run(1) )
                backends_to_run(1) = backend
                is_udb = .true.
            endif
        else
            allocate( backends_to_run, source=VALID_BACKENDS(1:size(VALID_BACKENDS) - 1) )
        endif
        best_backend_ = backends_to_run(1)

        pipe_enabled = get_conf_pipelined_enabled()
        dtype_enabled = get_conf_datatype_enabled() .and. .not. is_hybrid
        mpi_enabled = get_conf_mpi_enabled(is_hybrid)
        rma_enabled = get_conf_rma_enabled()
        fused_enabled = get_conf_fused_enabled()
        nccl_enabled = .false.
#ifdef DTFFT_WITH_CUDA
        nccl_enabled = .not. is_hybrid .and. ((platform == DTFFT_PLATFORM_CUDA .and. get_conf_nccl_enabled()) .or. &
                       (is_udb .and. is_backend_nccl(backends_to_run(1))))
        nvshmem_enabled = get_conf_nvshmem_enabled()
#endif

        compressed_enabled = .false.
#ifdef DTFFT_WITH_COMPRESSION
        conf = get_conf_transpose()
        compressed_enabled = get_conf_compression_enabled() .and. conf%compression_mode == DTFFT_COMPRESSION_MODE_FIXED_RATE
#endif

        call helper%create(platform, cart_comm, comms, nccl_enabled, pencils)

        create_kwargs%effort = DTFFT_ESTIMATE
        create_kwargs%force_effort = .true.
        create_kwargs%platform = platform
        create_kwargs%helper = helper
        create_kwargs%base_type = base_dtype
        create_kwargs%base_storage = base_storage
        create_kwargs%transpose_mode = transpose_mode
#ifdef DTFFT_WITH_COMPRESSION
        create_kwargs%compression_config = conf
#endif

        best_transpose_mode_ = transpose_mode
        fmodes(:) = transpose_mode
        bmodes(:) = transpose_mode

        best_time_ = MAX_REAL32

        do b = 1, size(backends_to_run)
            current_backend_id = backends_to_run(b)
            ! cuFFTMp does not use the formatted pack/unpack path.
            if (pencils(1)%format /= DTFFT_FORMAT_DEFAULT .and. is_backend_cufftmp(current_backend_id)) cycle
            if ( .not.is_udb) then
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
                    if ( is_backend_nvshmem(current_backend_id) .and. .not.nvshmem_enabled ) cycle
                    if ( is_backend_nccl(current_backend_id) .and. .not.nccl_enabled) cycle
                    if ( current_backend_id == DTFFT_BACKEND_MPI_DATATYPE ) cycle
                else
                    if ( is_backend_nccl(current_backend_id) .or. is_backend_nvshmem(current_backend_id) ) cycle
                endif
#endif
            endif

            create_kwargs%backend = current_backend_id

            if ( backend_ == DTFFT_BACKEND_ADAPTIVE ) then
                block
                    type(dtfft_transpose_mode_t), allocatable :: lfmodes(:), lbmodes(:)
                    real(real32), allocatable                 :: lftimes(:), lbtimes(:)
                    integer(int32)                            :: i

                    allocate( lftimes(n_transpose_plans), lbtimes(n_transpose_plans) )
                    allocate( lfmodes(n_transpose_plans), lbmodes(n_transpose_plans) )

                    call execute_single(backend_, effort, create_kwargs, helper, pencils, input_pencils, is_hybrid, is_z_slab, is_y_slab, lfmodes, lbmodes, lftimes, lbtimes)
                    if ( is_z_slab ) then
                        if ( lftimes(3) < ftimes(3) ) then
                            fmodes(3) = lfmodes(3)
                            fbacks_(3) = current_backend_id
                            ftimes(3) = lftimes(3)
                        endif
                        if ( lbtimes(3) < btimes(3) ) then
                            bmodes(3) = lbmodes(3)
                            bbacks_(3) = current_backend_id
                            btimes(3) = lbtimes(3)
                        endif
                    else
                        do i = 1, n_transpose_plans
                            if ( lftimes(i) < ftimes(i) ) then
                                fmodes(i) = lfmodes(i)
                                fbacks_(i) = current_backend_id
                                ftimes(i) = lftimes(i)
                            endif
                            if ( lbtimes(i) < btimes(i) ) then
                                bmodes(i) = lbmodes(i)
                                bbacks_(i) = current_backend_id
                                btimes(i) = lbtimes(i)
                            endif
                        enddo
                    endif

                    deallocate(lftimes, lbtimes, lfmodes, lbmodes)
                endblock
            else

                ! Hybrid ranks must benchmark the same backend in the same collective calls.
                first_mode = transpose_mode%val
                last_mode = transpose_mode%val
                if ( .not.is_hybrid .and. platform == DTFFT_PLATFORM_HOST .and. &
                        current_backend_id /= DTFFT_BACKEND_MPI_DATATYPE .and. effort == DTFFT_EXHAUSTIVE ) then
                    first_mode = CONF_DTFFT_TRANSPOSE_MODE_PACK
                    last_mode = CONF_DTFFT_TRANSPOSE_MODE_UNPACK
                endif

                do mode = first_mode, last_mode
                    create_kwargs%transpose_mode = dtfft_transpose_mode_t(mode)
                    execution_time = execute_many(cart_comm, create_kwargs, pencils, input_pencils, is_hybrid, helper, is_z_slab, is_y_slab, effort, stream, fmodes, bmodes)
                    if ( execution_time < best_time_ ) then
                        best_time_ = execution_time
                        best_backend_ = current_backend_id
                        best_transpose_mode_ = dtfft_transpose_mode_t(mode)
                    endif
                enddo
            endif
        enddo

        call helper%destroy()

        if ( present(best_time)) then
            if ( backend_ == DTFFT_BACKEND_ADAPTIVE ) then
                best_time = sum(ftimes) + sum(btimes)
            else
                best_time = best_time_
            endif
        endif
        if ( present(best_backend) ) best_backend = best_backend_
        if ( present(best_transpose_mode) ) best_transpose_mode = best_transpose_mode_
        if ( present(fbacks) ) fbacks(:size(fbacks_)) = fbacks_(:)
        if ( present(bbacks) ) bbacks(:size(bbacks_)) = bbacks_(:)
    end subroutine run_autotune_backend

    real(real32) function execute_many(cart_comm, create_kwargs, pencils, input_pencils, is_hybrid, helper, is_z_slab, is_y_slab, effort, stream, fmodes, bmodes)
        !! Times the forward and backward transpose sequence for one backend.
        !! Returns the slowest rank's mean iteration time in milliseconds, or the sum of those times
        !! for the individually tuned transposes at DTFFT_PATIENT or higher with MPI datatype.
        TYPE_MPI_COMM,                intent(in)    :: cart_comm                     !! MPI communicator spanning the process grid.
        type(create_args),            intent(inout) :: create_kwargs                 !! Settings for temporary transpose plans. The transpose mode can change during tuning.
        type(pencil),                 intent(in)    :: pencils(:), input_pencils(:)  !! Pencils after each axis transform (pencils) and before it (input_pencils).
        logical,                      intent(in)    :: is_hybrid                     !! Whether the plan uses hybrid host and device execution.
        type(backend_helper),         intent(inout) :: helper                        !! Shared backend resources used to create and benchmark transpose plans.
        logical,                      intent(in)    :: is_z_slab                     !! Whether to use the direct X-to-Z and Z-to-X slab transposes.
        logical,                      intent(in)    :: is_y_slab                     !! Whether Y-slab optimization removes the second transpose stage.
        type(dtfft_effort_t),         intent(in)    :: effort                        !! Planning effort used to select autotuning options.
        type(dtfft_stream_t),         intent(in)    :: stream                        !! Execution stream used during benchmarking.
        type(dtfft_transpose_mode_t), intent(inout) :: fmodes(:)                     !! Transpose mode for each forward stage, updated by tuning.
        type(dtfft_transpose_mode_t), intent(inout) :: bmodes(:)                     !! Transpose mode for each backward stage, updated by tuning.
        type(reshape_container), allocatable        :: plans(:)              !! Temporary forward and backward handles for the benchmark.
        integer(int64)                              :: alloc_size            !! Input and output buffer size in bytes.
        integer(int32)                              :: i, n_transpose_plans
        character(len=:), allocatable               :: testing_phase

        if ( is_z_slab ) then
            n_transpose_plans = 1
        else
            n_transpose_plans = size(pencils, kind=int8) - 1_int8
        endif

        if ( is_y_slab ) then
            n_transpose_plans = n_transpose_plans - 1_int8
        endif

        allocate( plans(2 * n_transpose_plans) )

        call allocate_plans(plans, create_kwargs%backend)
        if ( create_kwargs%backend == DTFFT_BACKEND_MPI_DATATYPE .or. create_kwargs%platform == DTFFT_PLATFORM_CUDA .or. is_hybrid) then
            allocate( testing_phase, source="Testing backend "//dtfft_get_backend_string(create_kwargs%backend) )
        else
            allocate( testing_phase, source="Testing backend "//dtfft_get_backend_string(create_kwargs%backend)//", transpose mode = "//trim(TRANSPOSE_MODE_NAMES(create_kwargs%transpose_mode%val)) )
        endif
        REGION_BEGIN(testing_phase, COLOR_AUTOTUNE2)
        WRITE_INFO(testing_phase)

        alloc_size = max(maxval(pencils%buffer_bytes(create_kwargs%base_storage)), &
                         maxval(input_pencils%buffer_bytes(create_kwargs%base_storage)))

        if ( create_kwargs%backend == DTFFT_BACKEND_MPI_DATATYPE .and. effort%val >= DTFFT_PATIENT%val) then
            block
                real(real32) :: ftimes(3), btimes(3)
                call execute_single(DTFFT_BACKEND_MPI_DATATYPE, effort, create_kwargs, helper, pencils, input_pencils, is_hybrid, is_z_slab, is_y_slab, fmodes, bmodes, ftimes, btimes, .true.)
                execute_many = sum(ftimes) + sum(btimes)
                WRITE_INFO("  Execution time on a grid using fastest transpositions: "//to_str(real(execute_many, real64))//" [ms]")
            endblock
        else
            if ( is_z_slab ) then
                call plans(1)%p%create(pencils(1), input_pencils(3), is_hybrid, create_kwargs)
                call plans(2)%p%create(input_pencils(3), pencils(1), is_hybrid, create_kwargs)
            else
                do i = 1, n_transpose_plans
                    call plans(i)%p%create(pencils(i), input_pencils(i + 1), is_hybrid, create_kwargs)
                    call plans(i + n_transpose_plans)%p%create(input_pencils(i + 1), pencils(i), is_hybrid, create_kwargs)
                enddo
            endif
            execute_many = execute_autotune(plans, cart_comm, create_kwargs%backend, create_kwargs%platform, helper, stream, alloc_size, is_hybrid)
        endif

        call destroy_plans(plans)
        deallocate(plans)
        REGION_END(testing_phase)
        deallocate(testing_phase)
    end function execute_many

    subroutine execute_single(                                                                                      &
        base_backend, effort, create_kwargs, helper, pencils, input_pencils, is_hybrid, &
        is_z_slab, is_y_slab, fmodes, bmodes, ftimes, btimes, phase_created)
        !! Benchmarks each required transpose independently and selects a mode for each direction.
        type(dtfft_backend_t),        intent(in)    :: base_backend                  !! Requested backend policy used to decide whether to test multiple transpose modes.
        type(dtfft_effort_t),         intent(in)    :: effort                        !! Planning effort used to select autotuning options.
        type(create_args),            intent(inout) :: create_kwargs                 !! Settings for temporary transpose plans. The transpose mode can change during tuning.
        type(backend_helper),         intent(inout) :: helper                        !! Shared backend resources used to create and benchmark transpose plans.
        type(pencil),                 intent(in)    :: pencils(:), input_pencils(:)  !! Pencils after each axis transform (pencils) and before it (input_pencils).
        logical,                      intent(in)    :: is_hybrid                     !! Whether the plan uses hybrid host and device execution.
        logical,                      intent(in)    :: is_z_slab                     !! Whether to use the direct X-to-Z and Z-to-X slab transposes.
        logical,                      intent(in)    :: is_y_slab                     !! Whether Y-slab optimization removes the second transpose stage.
        type(dtfft_transpose_mode_t), intent(inout) :: fmodes(:)                     !! Transpose mode for each forward stage, updated by tuning.
        type(dtfft_transpose_mode_t), intent(inout) :: bmodes(:)                     !! Transpose mode for each backward stage, updated by tuning.
        real(real32),                 intent(out)   :: ftimes(:)                     !! Best mean iteration time in milliseconds for each forward transpose, or zero for a skipped stage.
        real(real32),                 intent(out)   :: btimes(:)                     !! Best mean iteration time in milliseconds for each backward transpose, or zero for a skipped stage.
        logical, optional,            intent(in)    :: phase_created                 !! Whether the caller already opened the profiling region. Defaults to false.
        integer(int8)                               :: dim             !! Counter
        integer(int8)                               :: ndims           !! Number of dimensions
        character(len=:), allocatable               :: testing_phase   !! Caliper phase name
        logical                                     :: phase_created_

        ndims = size(pencils, kind=int8)
        if ( is_y_slab ) ndims = ndims - 1_int8

        ftimes(:) = 0._real32
        btimes(:) = 0._real32

        OPTVAL(phase_created_, .false., phase_created)
        if ( .not.phase_created_ ) then
            allocate( testing_phase, source="Testing backend "//dtfft_get_backend_string(create_kwargs%backend) )
            REGION_BEGIN(testing_phase, COLOR_AUTOTUNE2)
            WRITE_INFO(testing_phase)
        endif

        if( is_z_slab ) then
            call execute_single_transpose_modes(base_backend, effort, create_kwargs, helper, pencils(1), input_pencils(3), is_hybrid, 3_int8, fmodes(3), bmodes(3), ftimes(3), btimes(3))
        else
            do dim = 1_int8, ndims - 1_int8
                call execute_single_transpose_modes(base_backend, effort, create_kwargs, helper, pencils(dim), input_pencils(dim + 1), is_hybrid, dim, fmodes(dim), bmodes(dim), ftimes(dim), btimes(dim))
            enddo
        endif
        if ( .not.phase_created_ ) then
            REGION_END(testing_phase)
            deallocate( testing_phase )
        endif
    end subroutine execute_single

    subroutine execute_single_transpose_modes(base_backend, effort, create_kwargs, helper, from, to, is_hybrid, transpose_name_id, fmode, bmode, forward_time, backward_time)
        !! Times both directions between two pencil layouts. Tests pack and unpack modes for
        !! MPI datatype or exhaustive planning and uses the configured mode otherwise.
        type(dtfft_backend_t),        intent(in)    :: base_backend       !! Requested backend policy used to decide whether to test multiple transpose modes.
        type(dtfft_effort_t),         intent(in)    :: effort             !! Planning effort used to select autotuning options.
        type(create_args),            intent(inout) :: create_kwargs      !! Settings for temporary transpose plans. The transpose mode can change during tuning.
        type(backend_helper),         intent(inout) :: helper             !! Shared backend resources used to create and benchmark transpose plans.
        type(pencil),                 intent(in)    :: from               !! Source pencil layout.
        type(pencil),                 intent(in)    :: to                 !! Destination pencil layout.
        logical,                      intent(in)    :: is_hybrid          !! Whether the plan uses hybrid host and device execution.
        integer(int8),                intent(in)    :: transpose_name_id  !! Forward transpose identifier. Its negation identifies the reverse transpose.
        type(dtfft_transpose_mode_t), intent(out)   :: fmode              !! Fastest tested mode for the forward transpose.
        type(dtfft_transpose_mode_t), intent(out)   :: bmode              !! Fastest tested mode for the backward transpose.
        real(real32),                 intent(out)   :: forward_time       !! Mean iteration time in milliseconds on the slowest rank for the selected forward mode.
        real(real32),                 intent(out)   :: backward_time      !! Mean iteration time in milliseconds on the slowest rank for the selected backward mode.
        real(real32)                                :: time            !! Timer
        integer(int32)                              :: transpose_mode  !! Counter
        type(dtfft_transpose_mode_t)                :: tmode           !! Pack or unpack mode under test.

        forward_time = huge(1._real32)
        backward_time = huge(1._real32)

        if ( base_backend == DTFFT_BACKEND_MPI_DATATYPE .or. effort == DTFFT_EXHAUSTIVE ) then
            do transpose_mode = CONF_DTFFT_TRANSPOSE_MODE_PACK, CONF_DTFFT_TRANSPOSE_MODE_UNPACK
                tmode = dtfft_transpose_mode_t(transpose_mode)
                create_kwargs%transpose_mode = tmode

                time = run_execute_single(create_kwargs, helper, from, to, is_hybrid, transpose_name_id)
                if ( time < forward_time ) then
                    forward_time = time
                    fmode = tmode
                endif

                time = run_execute_single(create_kwargs, helper, to, from, is_hybrid, -1_int8 * transpose_name_id)
                if ( time < backward_time ) then
                    backward_time = time
                    bmode = tmode
                endif
            enddo
        else
            forward_time = run_execute_single(create_kwargs, helper, from, to, is_hybrid, transpose_name_id); fmode = create_kwargs%transpose_mode
            backward_time = run_execute_single(create_kwargs, helper, to, from, is_hybrid, -1_int8 * transpose_name_id); bmode = create_kwargs%transpose_mode
        endif
    end subroutine execute_single_transpose_modes

    function run_execute_single(create_kwargs, helper, from, to, is_hybrid, transpose_name_id) result(elapsed_time)
        !! Creates and benchmarks one directed transpose with the configured warmup and measurement counts.
        type(create_args),    intent(inout) :: create_kwargs      !! Settings and backend for the temporary transpose plan.
        type(backend_helper), intent(inout) :: helper             !! Shared backend resources used to create and benchmark transpose plans.
        type(pencil),         intent(in)    :: from               !! Source pencil layout.
        type(pencil),         intent(in)    :: to                 !! Destination pencil layout.
        logical,              intent(in)    :: is_hybrid          !! Whether the plan uses hybrid host and device execution.
        integer(int8),        intent(in)    :: transpose_name_id  !! Signed transpose identifier used for logging and profiling.
        real(real32)                        :: elapsed_time  !! Mean iteration time in milliseconds on the slowest rank.
        character(len=:), allocatable       :: phase_name    !! Caliper phase name
        type(reshape_container)             :: plan(1)       !! Temporary handle for the directed transpose.
        integer(int64)                      :: buffer_size   !! Bytes needed for the larger of the local source and destination pencils.
        type(dtfft_stream_t)                :: stream

        allocate( phase_name, source="  Testing plan "//TRANSPOSE_NAMES(transpose_name_id)//", transpose mode = "//trim(TRANSPOSE_MODE_NAMES(create_kwargs%transpose_mode%val)) )
        REGION_BEGIN(phase_name, 0)
        WRITE_INFO(phase_name)

        call allocate_plans(plan, create_kwargs%backend)

        call plan(1)%p%create(from, to, is_hybrid, create_kwargs)
        buffer_size = max(from%buffer_bytes(create_kwargs%base_storage), to%buffer_bytes(create_kwargs%base_storage))
        stream = NULL_STREAM
#ifdef DTFFT_WITH_CUDA
        if ( create_kwargs%platform == DTFFT_PLATFORM_CUDA ) stream = get_conf_stream()
#endif
        elapsed_time = execute_autotune(plan, helper%comms(1), create_kwargs%backend, create_kwargs%platform, &
                                        helper, stream, buffer_size, is_hybrid, 4)

        call destroy_plans(plan)
        REGION_END(phase_name)
        deallocate(phase_name)
    end function run_execute_single

    subroutine get_permutations(ndims, dperm, cperm)
        !! Builds the data-axis and communicator-axis permutations for the 2D or 3D pencil layouts.
        integer(int8),              intent(in)  :: ndims        !! Number of data dimensions, either two or three.
        integer(int8), allocatable, intent(out) :: dperm(:, :)  !! Data-axis permutation in each column, indexed by pencil orientation.
        integer(int8), allocatable, intent(out) :: cperm(:, :)  !! Process-grid axis permutation in each column, indexed by pencil orientation.

        allocate(dperm(ndims, ndims), cperm(ndims, ndims))
        if ( ndims == 2_int8 ) then
            dperm(1, 1) = 1
            dperm(2, 1) = 2
            cperm(:, 1) = dperm(:, 1)

            dperm(1, 2) = 2
            dperm(2, 2) = 1

            cperm(:, 2) = cperm(:, 1)
        else
            dperm(1, 1) = 1
            dperm(2, 1) = 2
            dperm(3, 1) = 3
            cperm(:, 1) = dperm(:, 1)

            dperm(1, 2) = 2
            dperm(2, 2) = 3
            dperm(3, 2) = 1

            cperm(1, 2) = 1
            cperm(2, 2) = 3
            cperm(3, 2) = 2

            dperm(1, 3) = 3
            dperm(2, 3) = 1
            dperm(3, 3) = 2

            cperm(:, 3) = cperm(:, 1)
        endif
    end subroutine get_permutations

    subroutine create_pencils_and_comm(dims, old_comm, comm_dims, comm, local_comms, pencils, input_pencils, ipencil, transforms)
        !! Creates the process-grid communicators and the pencil layouts before and after each axis transform.
        !! For mixed transforms, tracks the physical format and the reduced extent after the real-to-complex transform.
        integer(int32),                    intent(in)           :: dims(:)           !! Global extent of each axis before any transform.
        TYPE_MPI_COMM,                     intent(in)           :: old_comm          !! Parent MPI communicator containing all process-grid ranks.
        integer(int32),                    intent(in)           :: comm_dims(:)      !! Number of MPI ranks along each process-grid axis.
        TYPE_MPI_COMM,                     intent(out)          :: comm              !! MPI communicator spanning the process grid.
        TYPE_MPI_COMM,                     intent(out)          :: local_comms(:)    !! One-dimensional MPI communicator for each process-grid axis.
        type(pencil),                      intent(out)          :: pencils(:)        !! Pencil layouts after the corresponding axis transforms.
        type(pencil),                      intent(out)          :: input_pencils(:)  !! Pencil layouts before the corresponding axis transforms.
        type(pencil_init),                 intent(in), optional :: ipencil           !! Optional user-supplied initial pencil distribution and communicators.
        type(dtfft_transform_t), optional, intent(in)           :: transforms(:)     !! Optional transform kinds in axis order for deriving mixed-transform pencil layouts.
        integer(int8)                                           :: ndims                     !! Number of dimensions
        integer(int8)                                           :: d                         !! Counter
        integer(int8)                                           :: i, j, k                   !! Pencil index, local axis index, and R2C axis index, respectively.
        integer(int8), allocatable                              :: dperm(:, :), cperm(:, :)  !! Data and communicator axis permutations, respectively.
        integer(int32), allocatable                             :: transposed_dims(:, :)     !! Global extents after axis permutation and any R2C reduction.
        TYPE_MPI_COMM, allocatable                              :: transposed_comms(:, :)    !! Axis communicators in the order required by each pencil.
        integer(int32), allocatable                             :: lstarts(:), lcounts(:)    !! Rank-local starts and counts propagated from one pencil to the next.
        integer(int64)                                          :: weights(3)                !! Distribution weights used to split each pencil across ranks.
        integer(int32)                                          :: ierr
        type(dtfft_format_t)                                   :: formats(0:size(comm_dims)) !! Input format followed by each pencil's output format.

        ndims = size(comm_dims, kind=int8)
        call create_cart_comm(old_comm, comm_dims, comm, local_comms, ipencil=ipencil)
        call get_permutations(ndims, dperm, cperm)

        allocate( transposed_dims(ndims, ndims), transposed_comms(ndims, ndims) )
        k = -1
        formats(:) = DTFFT_FORMAT_DEFAULT
        if (present(transforms)) formats = mixed_pencil_formats(transforms)
        do i = 1, ndims
            if (present(transforms)) then
                if (transforms(i) == DTFFT_TRANSFORM_R2C) k = i
            endif
            do j = 1, ndims
                transposed_dims(j, i) = dims(dperm(j, i))
                transposed_comms(j, i) = local_comms(cperm(j, i))
                if ( dperm(j,i) == k ) transposed_dims(j, i) = transposed_dims(j, i) / 2 + 1
            enddo
        enddo
        deallocate( dperm, cperm )

        if ( present(ipencil) ) then
            allocate(lstarts, source=ipencil%starts)
            allocate(lcounts, source=ipencil%counts)
            if (k == 1) lcounts(1) = transposed_dims(1,1)
            weights = ipencil%distribution_weight
            if ( ndims == 3 .and. ipencil%distribution_weight > 0_int64 ) then
                ! The new split must agree across the axis carried over from the previous pencil.
                call MPI_Allreduce(ipencil%distribution_weight, weights(2), 1, MPI_INTEGER8, MPI_SUM, local_comms(3), ierr)
                call MPI_Allreduce(ipencil%distribution_weight, weights(3), 1, MPI_INTEGER8, MPI_SUM, local_comms(2), ierr)
            endif
            do d = 1, ndims
                call pencils(d)%create(ndims, d, transposed_dims(:, d), transposed_comms(:, d), &
                    lstarts = lstarts, lcounts = lcounts, distribution_weight = weights(d), format = formats(d))
                lcounts(:) = pencils(d)%counts(:)
                lstarts(:) = pencils(d)%starts(:)
            enddo

            deallocate(lstarts, lcounts)
        else
            do d = 1, ndims
                call pencils(d)%create(ndims, d, transposed_dims(:, d), transposed_comms(:, d), format=formats(d))
            enddo
        endif

        input_pencils = pencils
        if (k > 0) then
            input_pencils(k)%format = DTFFT_FORMAT_REAL
            input_pencils(k)%counts(1) = dims(k)
        endif

        deallocate(transposed_dims, transposed_comms)
    end subroutine create_pencils_and_comm

    subroutine create_cart_comm(old_comm, comm_dims, comm, local_comms, ipencil)
        !! Creates communicators for the process grid and each of its axes.
        !! Duplicates the supplied communicators when a user-defined pencil is present.
        TYPE_MPI_COMM,     intent(in)           :: old_comm        !! Parent MPI communicator containing all process-grid ranks.
        integer(int32),    intent(in)           :: comm_dims(:)    !! Number of MPI ranks along each process-grid axis.
        TYPE_MPI_COMM,     intent(out)          :: comm            !! MPI communicator spanning the process grid.
        TYPE_MPI_COMM,     intent(out)          :: local_comms(:)  !! One-dimensional MPI communicator for each process-grid axis.
        type(pencil_init), intent(in), optional :: ipencil         !! Optional user-supplied initial pencil distribution and communicators.
        logical, allocatable                    :: periods(:)      !! Periodicity flags, set to false for every axis.
        logical, allocatable                    :: remain_dims(:)  !! Mask selecting the one axis to retain in MPI_Cart_sub.
        integer(int8)                           :: dim             !! Counter
        integer(int32)                          :: ierr            !! Error code
        integer(int8)                           :: ndims
        TYPE_MPI_COMM                           :: temp_cart_comm  !! Temporary MPI Cartesian communicator used to derive groups.
        TYPE_MPI_COMM, allocatable              :: temp_comms(:)   !! Temporary one-dimensional MPI Cartesian subcommunicators.

        ndims = size(comm_dims, kind=int8)

        if ( present( ipencil ) ) then
            call MPI_Comm_dup(old_comm, comm, ierr)
            do dim = 1, ndims
                call MPI_Comm_dup(ipencil%comms(dim), local_comms(dim), ierr)
            enddo
            return
        endif
        allocate(periods(ndims), source = .false.)

        call MPI_Cart_create(old_comm, int(ndims, int32), comm_dims, periods, .true., temp_cart_comm, ierr)
        call create_subcomm_include_all(temp_cart_comm, comm)
        if ( GET_MPI_VALUE(comm) == GET_MPI_VALUE(MPI_COMM_NULL) ) then
            INTERNAL_ERROR("comm == MPI_COMM_NULL")
        endif

        allocate(temp_comms(ndims))

        allocate( remain_dims(ndims), source = .false. )
        do dim = 1, ndims
            remain_dims(dim) = .true.
            call MPI_Cart_sub(temp_cart_comm, remain_dims, temp_comms(dim), ierr)
            call create_subcomm_include_all(temp_comms(dim), local_comms(dim))
            if ( GET_MPI_VALUE(local_comms(dim)) == GET_MPI_VALUE(MPI_COMM_NULL) ) then
                INTERNAL_ERROR("local_comms(dim) == MPI_COMM_NULL: dim = "//to_str(dim))
            endif
            remain_dims(dim) = .false.
        enddo
        call MPI_Comm_free(temp_cart_comm, ierr)
        do dim = 1, ndims
            call MPI_Comm_free(temp_comms(dim), ierr)
        enddo
        deallocate(temp_comms)
        deallocate(remain_dims, periods)
    end subroutine create_cart_comm
end module dtfft_transpose_plan
