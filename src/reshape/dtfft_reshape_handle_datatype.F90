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
module dtfft_reshape_handle_datatype
!! This module describes [[reshape_handle_datatype]] class
!! It executes either transposition or reshaping from bricks to pencils and vice versa using MPI_Ialltoall(w) with custom MPI datatypes
!! For the end user this is `DTFFT_BACKEND_MPI_DATATYPE` - backend.
!! But since it does not perform sequence: transpose -> exchange -> unpack, it is internally treated as reshape_handle.
use, intrinsic :: iso_fortran_env
use, intrinsic :: iso_c_binding
use dtfft_abstract_reshape_handle, only: abstract_reshape_handle, create_args, execute_args
use dtfft_errors
use dtfft_parameters
use dtfft_pencil
use dtfft_serializer, only: serializer
use dtfft_utils
#ifdef DTFFT_WITH_CUDA
use dtfft_interface_cuda_runtime
#endif
#include "_dtfft_mpi.h"
! #include "_dtfft_private.h"
#include "_dtfft_profile.h"
#include "_dtfft_cuda.h"
implicit none
private
public :: reshape_handle_datatype

    integer(MPI_ADDRESS_KIND), parameter :: LB = 0
    !! Lower bound for all derived datatypes

#if defined (ENABLE_PERSISTENT_COMM)
# if defined(ENABLE_PERSISTENT_COLLECTIVES)
#   if defined(OMPI_FIX_REQUIRED)
    logical, parameter :: IS_P2P_ENABLED = .true.
#   else
    logical, parameter :: IS_P2P_ENABLED = .false.
#   endif
# else
    logical, parameter :: IS_P2P_ENABLED = .true.
# endif
#else
# if defined(OMPI_FIX_REQUIRED)
    logical, parameter :: IS_P2P_ENABLED = .true.
# else
    logical, parameter :: IS_P2P_ENABLED = .false.
# endif
#endif
    !! Is point-to-point communication enabled

    type :: mixed_layout
        integer(int32), allocatable            :: counts(:, :)  !! Intersection with each peer, in local pencil order
        integer(MPI_ADDRESS_KIND), allocatable :: offsets(:)
        integer(MPI_ADDRESS_KIND)              :: strides(3), extent
    end type mixed_layout

    type :: handle_t
        !! Transposition handle class
        TYPE_MPI_DATATYPE, allocatable :: dtypes(:)           !! Datatypes buffer
        integer(int32), allocatable    :: counts(:)           !! Number of datatypes (always equals 1)
        integer(int32), allocatable    :: displs(:)           !! Displacements is bytes
    contains
        procedure, pass(self) :: create => create_handle          !! Creates transposition handle
        procedure, pass(self) :: destroy => destroy_handle        !! Destroys transposition handle
    end type handle_t


    type, extends(abstract_reshape_handle) :: reshape_handle_datatype
        !! Transpose backend that uses MPI_Ialltoall(w) with custom MPI datatypes
        ! private
        TYPE_MPI_COMM  :: comm                   !! 1d communicator
        logical        :: is_even = .false.      !! Is decomposition even
        logical        :: is_empty = .false.     !! The communicator has no data to exchange
        logical        :: use_p2p = IS_P2P_ENABLED !! Use peer requests for uneven exchanges
        logical        :: formatted = .false.
        integer(int64) :: zero_words = 0
#ifdef DTFFT_WITH_CUDA
        logical :: device_buffer = .false.
#endif
        logical                       :: is_active = .false.    !! Is async transposition active
        type(handle_t)                :: send                   !! Handle to send data
        type(handle_t)                :: recv                   !! Handle to recieve data
        TYPE_MPI_REQUEST, allocatable :: requests(:)            !! Requests for communication
        integer(int32)                :: n_requests             !! Actual number of requests, can be less than size(requests)
        integer(int64)                :: min_buffer_size
#if defined(ENABLE_PERSISTENT_COMM)
        logical :: is_request_created = .false.     !! Is request created
#endif
    contains
        private
        procedure, pass(self), public :: create_private => create !! Initializes class
        procedure, pass(self), public :: execute                !! Performs MPI_Ialltoall(w)
        procedure, pass(self), public :: execute_end            !! Waits for MPI_Ialltoall(w) to complete
        procedure, pass(self), public :: destroy                !! Destroys class
        procedure, pass(self), public :: get_async_active       !! Returns .true. if async transposition is active
        procedure, pass(self), public :: get_backend_private => get_backend
        procedure, pass(self), public :: save_private
        procedure, pass(self), public :: load_private
    end type reshape_handle_datatype

contains

    subroutine create_handle(self, n)
        !! Creates reshape handle
        class(handle_t), intent(inout) :: self   !! Reshape handle
        integer(int32),  intent(in)    :: n      !! Number of datatypes to be created

        call self%destroy()
        allocate(self%dtypes(n), source = MPI_DATATYPE_NULL)
        allocate(self%counts(n), source = 1_int32)
        allocate(self%displs(n), source = 0_int32)
    end subroutine create_handle

    subroutine destroy_handle(self)
        !! Destroys reshape handle
        class(handle_t), intent(inout) :: self   !! Reshape handle
        integer(int32)                 :: i      !! Counter
        integer(int32)                 :: ierr   !! Error code

        if ( allocated(self%dtypes) ) then
            do i = 1, size(self%dtypes)
                call MPI_Type_free(self%dtypes(i), ierr)
            enddo
            deallocate(self%dtypes)
        endif
        if ( allocated(self%displs) ) deallocate(self%displs)
        if ( allocated(self%counts) ) deallocate(self%counts)
    end subroutine destroy_handle

    subroutine create(self, comm, send, recv, is_hybrid, kwargs)
        !! Creates `reshape_handle_datatype` class
        class(reshape_handle_datatype), intent(inout) :: self           !! Reshape handle
        TYPE_MPI_COMM,                  intent(in)    :: comm           !! MPI Communicator
        type(pencil),                   intent(in)    :: send           !! Send pencil
        type(pencil),                   intent(in)    :: recv           !! Recv pencil
        logical,                        intent(in)    :: is_hybrid      !! Is hybrid execution enabled
        type(create_args),              intent(in)    :: kwargs         !! Additional arguments
        integer(int32)                                :: comm_size          !! Size of 1d communicator
        integer(int32)                                :: n_neighbors        !! Number of datatypes to be created
        integer(int32), allocatable                   :: recv_counts(:, :)   !! Each processor should know how much data each processor recieves
        integer(int32), allocatable                   :: send_counts(:, :)   !! Each processor should know how much data each processor sends
        integer(int32), allocatable                   :: recv_starts(:, :)
        integer(int32), allocatable                   :: send_starts(:, :)
        integer(int32)                                :: i                  !! Counter
        integer(int32)                                :: ierr               !! Error code
        integer(int32)                                :: send_displ, recv_displ
        type(dtfft_transpose_t)                       :: transpose_type
        type(dtfft_reshape_t)                         :: reshape_type
        type(dtfft_transpose_mode_t)                  :: tmode
        TYPE_MPI_DATATYPE                             :: base_type
        integer(int64)                                :: base_storage, scalar_bytes
        integer(int8)                                 :: reshape_strat
        integer                                       :: first_axis, component_after
        type(mixed_layout)                            :: send_layout, recv_layout
        logical                                       :: zslab, yslab, regular, mixed_transpose

        call self%destroy()
        self%comm = comm
        call MPI_Comm_size(comm, comm_size, ierr)
        self%is_even = send%is_even .and. recv%is_even
        self%is_active = .false.

        self%formatted = send%format /= DTFFT_FORMAT_DEFAULT .and. recv%format /= DTFFT_FORMAT_DEFAULT
#ifdef DTFFT_WITH_CUDA
        self%device_buffer = self%formatted .and. kwargs%platform == DTFFT_PLATFORM_CUDA
#endif
        base_type = kwargs%base_type
        base_storage = kwargs%base_storage
        if (send%format == recv%format) then
            select case (send%format%val)
            case (DTFFT_FORMAT_REAL%val)
                ! Mixed plans pass the complex element size, even for real pencils.
                base_storage = base_storage / 2
                base_type = MPI_REAL
                if (base_storage == DOUBLE_STORAGE_SIZE) base_type = MPI_DOUBLE_PRECISION
                self%formatted = .false.
            case (DTFFT_FORMAT_COMPLEX_INTERLEAVED%val)
                self%formatted = .false.
            end select
        endif
        self%zero_words = 0
        allocate(self%requests(2 * comm_size))

#if defined(ENABLE_PERSISTENT_COMM)
        self%is_request_created = .false.
#endif

        allocate(recv_counts(recv%rank, comm_size), source = 0_int32)
        allocate(send_counts, source = recv_counts)
        call MPI_Allgather(recv%counts, int(recv%rank, int32), MPI_INTEGER4, recv_counts, int(recv%rank, int32), MPI_INTEGER4, comm, ierr)
        call MPI_Allgather(send%counts, int(send%rank, int32), MPI_INTEGER4, send_counts, int(send%rank, int32), MPI_INTEGER4, comm, ierr)
        associate (idle_ranks => any(send_counts == 0, dim=1) .and. any(recv_counts == 0, dim=1))
            self%is_empty = all(idle_ranks)
            self%use_p2p = IS_P2P_ENABLED
#if defined(ENABLE_PERSISTENT_COMM) && defined(ENABLE_PERSISTENT_COLLECTIVES)
            ! MPI_Alltoallw_init in Open MPI can corrupt an idle rank's request.
            self%use_p2p = self%use_p2p .or. any(idle_ranks)
#endif
        end associate
        allocate(recv_starts, source=recv_counts)
        allocate(send_starts, source=send_counts)
        call MPI_Allgather(recv%starts, int(recv%rank, int32), MPI_INTEGER4, recv_starts, int(recv%rank, int32), MPI_INTEGER4, comm, ierr)
        call MPI_Allgather(send%starts, int(send%rank, int32), MPI_INTEGER4, send_starts, int(send%rank, int32), MPI_INTEGER4, comm, ierr)

        transpose_type = kwargs%helper%transpose_type
        reshape_type = kwargs%helper%reshape_type
        tmode = self%transpose_mode

        if (self%formatted) then
            call get_mixed_layout(send, recv, recv_counts, recv_starts, base_storage, send_layout)
            call get_mixed_layout(recv, send, send_counts, send_starts, base_storage, recv_layout)
            deallocate(recv_counts, send_counts, recv_starts, send_starts)
            regular = send_layout%extent >= 0 .and. recv_layout%extent >= 0
            self%is_even = regular
            if (comm_size > 1) call MPI_Allreduce(regular, self%is_even, 1, MPI_LOGICAL, MPI_LAND, comm, ierr)
        endif
        n_neighbors = merge(1, comm_size, self%is_even)

        if ( .not. self%formatted .and. .not. self%is_transpose .and. send%rank == 3 ) then
            zslab = .true.
            yslab = .true.
            if ( reshape_type == DTFFT_RESHAPE_X_BRICKS_TO_PENCILS .or. reshape_type == DTFFT_RESHAPE_Z_BRICKS_TO_PENCILS ) then
                do i = 1, n_neighbors
                    zslab = zslab .and. send%counts(2) == recv_counts(2, i)
                    yslab = yslab .and. send%counts(3) == recv_counts(3, i)
                enddo
            else
                do i = 1, n_neighbors
                    zslab = zslab .and. send_counts(2, i) == recv%counts(2)
                    yslab = yslab .and. send_counts(3, i) == recv%counts(3)
                enddo
            endif
            if( zslab ) then
                reshape_strat = 1
            else if ( yslab ) then
                reshape_strat = 2
            else
                reshape_strat = 3
            endif
            if ( reshape_strat == 3 .and. self%is_even ) then
                self%is_even = .false.
                n_neighbors = comm_size
            endif
        endif

        call self%send%create(n_neighbors)
        call self%recv%create(n_neighbors)
        self%min_buffer_size = get_float_buffer_size(send, recv, kwargs%base_storage)

        if (self%formatted) then
            first_axis = 1
            component_after = send%rank
            mixed_transpose = kwargs%platform == DTFFT_PLATFORM_HOST .and. self%is_transpose .and. &
                send%aligned_dim /= recv%aligned_dim
            scalar_bytes = base_storage / 2
            base_type = MPI_REAL
            if (scalar_bytes == DOUBLE_STORAGE_SIZE) base_type = MPI_DOUBLE_PRECISION
            if (self%is_transpose) then
                ! Both MPI types describe the same message, in receiver order for PACK
                ! and sender order for UNPACK. Planar rows contain Re(:) then Im(:).
                if (tmode == DTFFT_TRANSPOSE_MODE_UNPACK) then
                    first_axis = send%aligned_dim
                    component_after = merge(1, 0, send%format == DTFFT_FORMAT_COMPLEX_PLANAR)
                else
                    first_axis = recv%aligned_dim
                    component_after = merge(1, 0, recv%format == DTFFT_FORMAT_COMPLEX_PLANAR)
                endif
            endif
            do i = 1, n_neighbors
                if (mixed_transpose) then
                    associate (send_counts => send_layout%counts(:, i), recv_counts => recv_layout%counts(:, i), &
                               send_stride => send_layout%strides, recv_stride => recv_layout%strides)
                        if (send%rank == 2) then
                            call create_mixed_transpose_2d(send, send_counts, send_stride, recv, recv_counts, recv_stride, &
                                                           tmode, base_type, scalar_bytes, self%send%dtypes(i), self%recv%dtypes(i))
                        else if (any(transpose_type == [DTFFT_TRANSPOSE_X_TO_Y, DTFFT_TRANSPOSE_Y_TO_Z, DTFFT_TRANSPOSE_Z_TO_X])) then
                            call create_mixed_forw_permutation(send, send_counts, send_stride, recv, recv_counts, recv_stride, &
                                                               tmode, base_type, scalar_bytes, self%send%dtypes(i), self%recv%dtypes(i))
                        else
                            call create_mixed_back_permutation(send, send_counts, send_stride, recv, recv_counts, recv_stride, &
                                                               tmode, base_type, scalar_bytes, self%send%dtypes(i), self%recv%dtypes(i))
                        endif
                    end associate
                else
                    call mixed_datatype(send, recv, send_layout, i, base_type, scalar_bytes, first_axis, component_after, self%send%dtypes(i))
                    call mixed_datatype(recv, send, recv_layout, i, base_type, scalar_bytes, first_axis, component_after, self%recv%dtypes(i))
                endif
                call commit_mixed_datatype(send_layout, i, self%is_even, base_type, self%send%dtypes(i), self%send%counts(i))
                call commit_mixed_datatype(recv_layout, i, self%is_even, base_type, self%recv%dtypes(i), self%recv%counts(i))
            enddo
            deallocate(send_layout%counts, send_layout%offsets, recv_layout%counts, recv_layout%offsets)
            if (send%format == DTFFT_FORMAT_REAL .and. recv%format /= DTFFT_FORMAT_REAL) then
                self%zero_words = product(int(recv%counts, int64)) * (base_storage/FLOAT_STORAGE_SIZE)
            endif
            return
        endif

        recv_displ = 0
        do i = 1, n_neighbors
            if ( self%is_transpose ) then
                if ( send%rank == 2 ) then
                    call create_transpose_2d(send, send_counts(:, i), recv, recv_counts(:, i), tmode, base_type, base_storage, self%send%dtypes(i), send_displ, self%recv%dtypes(i), recv_displ)
                else if ( any( transpose_type == [DTFFT_TRANSPOSE_X_TO_Y, DTFFT_TRANSPOSE_Y_TO_Z]) ) then
                    call create_forw_permutation(send, send_counts(:, i), recv, recv_counts(:, i), tmode, base_type, base_storage, self%send%dtypes(i), send_displ, self%recv%dtypes(i), recv_displ)
                else if ( any( transpose_type == [DTFFT_TRANSPOSE_Y_TO_X, DTFFT_TRANSPOSE_Z_TO_Y]) ) then
                    call create_back_permutation(send, send_counts(:, i), recv, recv_counts(:, i), tmode, base_type, base_storage, self%send%dtypes(i), send_displ, self%recv%dtypes(i), recv_displ)
                else if ( transpose_type == DTFFT_TRANSPOSE_X_TO_Z ) then
                    call create_transpose_XZ(send, send_counts(:, i), recv, recv_counts(:, i), tmode, base_type, base_storage, self%send%dtypes(i), send_displ, self%recv%dtypes(i), recv_displ)
                else
                    call create_transpose_ZX(send, send_counts(:, i), recv, recv_counts(:, i), tmode, base_type, base_storage, self%send%dtypes(i), send_displ, self%recv%dtypes(i), recv_displ)
                endif
            else
                if ( reshape_type == DTFFT_RESHAPE_X_BRICKS_TO_PENCILS .or. reshape_type == DTFFT_RESHAPE_Z_BRICKS_TO_PENCILS ) then
                    if ( send%rank == 2 ) then
                        call create_reshape_21(send, send_counts(:, i), recv, recv_counts(:, i), base_type, base_storage, self%send%dtypes(i), send_displ, self%recv%dtypes(i), recv_displ)
                    else
                        call create_reshape_32(send, send_counts(:, i), recv, recv_counts(:, i), recv_starts(:, i), base_type, base_storage, self%send%dtypes(i), send_displ, self%recv%dtypes(i), recv_displ, reshape_strat)
                    endif
                else
                    if ( send%rank == 2 ) then
                        call create_reshape_12(send, send_counts(:, i), recv, recv_counts(:, i), base_type, base_storage, self%send%dtypes(i), send_displ, self%recv%dtypes(i), recv_displ)
                    else
                        call create_reshape_23(send, send_counts(:, i), send_starts(:, i), recv, recv_counts(:, i), base_type, base_storage, self%send%dtypes(i), send_displ, self%recv%dtypes(i), recv_displ, reshape_strat)
                    endif
                endif
            endif
            if ( self%is_even ) then
                self%send%displs(i) = send_displ
                self%recv%displs(i) = recv_displ
            else
                if ( i < n_neighbors ) then
                    if ( any(send%counts == 0) ) then
                        self%send%displs(i + 1) = self%send%displs(i)
                    else
                        self%send%displs(i + 1) = self%send%displs(i) + send_displ
                    endif
                    if (  any(recv%counts == 0)) then
                        self%recv%displs(i + 1) = self%recv%displs(i)
                    else
                        self%recv%displs(i + 1) = self%recv%displs(i) + recv_displ
                    endif
                    recv_displ = self%recv%displs(i + 1)
                endif
            endif
        enddo

        if ( self%use_p2p ) then
            self%send%displs(:) = self%send%displs(:) / int(FLOAT_STORAGE_SIZE, int32)
            self%recv%displs(:) = self%recv%displs(:) / int(FLOAT_STORAGE_SIZE, int32)
            if ( .not. self%is_even ) then
                if ( any(send%counts == 0) ) self%send%counts(:) = 0
                if ( any(recv%counts == 0) ) self%recv%counts(:) = 0
                do i = 1, n_neighbors
                    if ( any(recv_counts(:, i) == 0) ) then
                        self%send%counts(i) = 0
                    endif
                    if ( any(send_counts(:, i) == 0) ) then
                        self%recv%counts(i) = 0
                    endif
                enddo
            endif
        endif
        deallocate(recv_counts, send_counts, recv_starts, send_starts)
    end subroutine create

    subroutine get_mixed_layout(local, remote, remote_counts, remote_starts, complex_bytes, layout)
        type(pencil),       intent(in)  :: local, remote
        integer(int32),     intent(in)  :: remote_counts(:, :), remote_starts(:, :)
        integer(int64),     intent(in)  :: complex_bytes
        type(mixed_layout), intent(out) :: layout
        integer                         :: axis, j, k, n, peer, peers, lower
        integer(MPI_ADDRESS_KIND)       :: pitch, step

        n = local%rank
        peers = size(remote_counts, 2)
        allocate(layout%counts(n, peers), layout%offsets(peers))
        layout%offsets = 0
        pitch = complex_bytes/2
        if (local%format == DTFFT_FORMAT_COMPLEX_INTERLEAVED) pitch = complex_bytes
        do j = 1, n
            axis = modulo(local%aligned_dim+j-2, n)+1
            k = modulo(axis-remote%aligned_dim, n)+1
            layout%strides(j) = pitch
            do peer = 1, peers
                lower = max(local%starts(j), remote_starts(k, peer))
                layout%counts(j, peer) = max(0, min(local%starts(j)+local%counts(j), &
                    remote_starts(k, peer)+remote_counts(k, peer))-lower)
                layout%offsets(peer) = layout%offsets(peer) + (lower-local%starts(j))*pitch
            enddo
            pitch = pitch*local%counts(j)
            if (j == 1 .and. local%format == DTFFT_FORMAT_COMPLEX_PLANAR) pitch = 2*pitch
        enddo
        ! Alltoall repeats the first peer's typemap at a fixed byte extent.
        layout%extent = -1
        if (any(layout%counts(:, 1) == 0)) return
        step = 0
        if (peers > 1) step = layout%offsets(2) - layout%offsets(1)
        do peer = 2, peers
            if (any(layout%counts(:, peer) /= layout%counts(:, 1))) return
            if (layout%offsets(peer) - layout%offsets(peer-1) /= step) return
        enddo
        layout%extent = step
    end subroutine get_mixed_layout

    subroutine mixed_datatype(local, remote, layout, peer, scalar, scalar_bytes, first_axis, component_after, dtype)
        type(pencil),       intent(in)  :: local, remote
        type(mixed_layout), intent(in)  :: layout
        integer,            intent(in)  :: peer, first_axis, component_after
        TYPE_MPI_DATATYPE,  intent(in)  :: scalar
        integer(int64),     intent(in)  :: scalar_bytes
        TYPE_MPI_DATATYPE,  intent(out) :: dtype
        TYPE_MPI_DATATYPE               :: nested, next_type
        integer                         :: axis, j, n, ierr
        integer(MPI_ADDRESS_KIND)       :: gap

        n = local%rank
        call MPI_Type_contiguous(1, scalar, nested, ierr)
        do j = 0, n
            if (j == component_after .and. local%format /= DTFFT_FORMAT_REAL .and. remote%format /= DTFFT_FORMAT_REAL) then
                gap = scalar_bytes
                if (local%format == DTFFT_FORMAT_COMPLEX_PLANAR) gap = gap*local%counts(1)
                call MPI_Type_create_hvector(2, 1, gap, nested, next_type, ierr)
                call MPI_Type_free(nested, ierr)
                nested = next_type
            endif
            if (j == n) exit
            axis = modulo(first_axis-int(local%aligned_dim)+j, n)+1
            call MPI_Type_create_hvector(layout%counts(axis, peer), 1, layout%strides(axis), nested, next_type, ierr)
            call MPI_Type_free(nested, ierr)
            nested = next_type
        enddo
        dtype = nested
    end subroutine mixed_datatype

    subroutine commit_mixed_datatype(layout, peer, regular, base_type, dtype, dtype_count)
        type(mixed_layout), intent(in)    :: layout
        integer,            intent(in)    :: peer
        logical,            intent(in)    :: regular
        TYPE_MPI_DATATYPE,  intent(in)    :: base_type
        TYPE_MPI_DATATYPE,  intent(inout) :: dtype
        integer(int32),     intent(out)   :: dtype_count
        TYPE_MPI_DATATYPE                 :: temp
        integer                           :: ierr

        if (any(layout%counts(:, peer) == 0)) then
            dtype_count = 0
            call MPI_Type_free(dtype, ierr)
            call MPI_Type_dup(base_type, dtype, ierr)
            return
        endif
        dtype_count = 1
        if (layout%offsets(peer) /= 0) then
            call MPI_Type_create_hindexed_block(1, 1, [layout%offsets(peer)], dtype, temp, ierr)
            call MPI_Type_free(dtype, ierr)
            dtype = temp
        endif
        if (regular .and. size(layout%offsets) > 1) then
            call MPI_Type_create_resized(dtype, LB, layout%extent, temp, ierr)
            call MPI_Type_free(dtype, ierr)
            dtype = temp
        endif
        call MPI_Type_commit(dtype, ierr)
    end subroutine commit_mixed_datatype

    elemental type(dtfft_backend_t) function get_backend(self)
        class(reshape_handle_datatype), intent(in) :: self       !! Abstract reshape Handle
        get_backend = DTFFT_BACKEND_MPI_DATATYPE
    end function get_backend

    subroutine save_private(self, fh)
        !! Nothing to do here
        class(reshape_handle_datatype), intent(in)    :: self         !! Abstract reshape Handle
        type(serializer),               intent(inout) :: fh
    end subroutine save_private

    integer(int32) function load_private(self, fh) result(ierr)
        !! Nothing to do here
        class(reshape_handle_datatype), intent(inout) :: self         !! Abstract reshape Handle
        type(serializer),               intent(inout) :: fh

        ierr = DTFFT_SUCCESS
    end function load_private

    subroutine execute(self, in, out, kwargs, error_code)
        !! Executes transposition/reshaping
        class(reshape_handle_datatype), intent(inout) :: self         !! Datatype handle
        type(c_ptr),                    intent(in)    :: in           !! Send pointer
        type(c_ptr),                    intent(in)    :: out          !! Recv pointer
        type(execute_args),             intent(inout) :: kwargs       !! Additional arguments
        integer(int32),                 intent(out)   :: error_code   !! Result of execution
        integer(int32)                                :: i, comm_size, ierr
#if defined(ENABLE_PERSISTENT_COMM) && !defined(ENABLE_PERSISTENT_COLLECTIVES)
        integer(MPI_ADDRESS_KIND) :: lower_bound, send_extent, recv_extent
#endif
        real(real32), pointer, contiguous :: pin(:), pout(:)

        call c_f_pointer(in, pin, [self%min_buffer_size])
        call c_f_pointer(out, pout, [self%min_buffer_size])


        error_code = DTFFT_SUCCESS
        if ( self%is_active ) then
            error_code = DTFFT_ERROR_TRANSPOSE_ACTIVE
            return
        endif
        if ( self%is_empty ) then
            self%n_requests = 0
            self%is_active = .not. (kwargs%exec_type == EXEC_BLOCKING)
            return
        endif

#ifdef DTFFT_WITH_CUDA
        if (self%device_buffer) then
            CUDA_CALL( cudaStreamSynchronize(kwargs%stream) )
            if (self%zero_words > 0) then
                CUDA_CALL( cudaMemset(out, 0, self%zero_words*FLOAT_STORAGE_SIZE) )
                CUDA_CALL( cudaStreamSynchronize(NULL_STREAM) )
            endif
        else
#endif
            if (self%zero_words > 0) pout(:self%zero_words) = 0
#ifdef DTFFT_WITH_CUDA
        endif
#endif
        call MPI_Comm_size(self%comm, comm_size, ierr)
#if defined (ENABLE_PERSISTENT_COMM)
        if ( .not. self%is_request_created ) then
# if defined(ENABLE_PERSISTENT_COLLECTIVES)
            if ( self%is_even ) then
                self%n_requests = 1
                call MPI_Alltoall_init(pin, 1, self%send%dtypes(1), pout, 1, self%recv%dtypes(1), self%comm, MPI_INFO_NULL, self%requests(1), ierr)
#   if !defined(OMPI_FIX_REQUIRED)
            else if ( .not. self%use_p2p ) then
                self%n_requests = 1
                call MPI_Alltoallw_init(pin, self%send%counts, self%send%displs, self%send%dtypes, pout, self%recv%counts, self%recv%displs, self%recv%dtypes, self%comm, MPI_INFO_NULL, self%requests(1), ierr)
#   endif
            else
                self%n_requests = 0
                do i = 1, comm_size
                    if ( self%recv%counts(i) > 0 ) then
                        self%n_requests = self%n_requests + 1
                        call MPI_Recv_init(pout(self%recv%displs(i) + 1), 1, self%recv%dtypes(i), i - 1, 0_int32, self%comm, self%requests(self%n_requests), ierr)
                    endif
                enddo

                do i = 1, comm_size
                    if ( self%send%counts(i) > 0 ) then
                        self%n_requests = self%n_requests + 1
                        call MPI_Send_init(pin(self%send%displs(i) + 1), 1, self%send%dtypes(i), i - 1, 0_int32, self%comm, self%requests(self%n_requests), ierr)
                    endif
                enddo
            endif
# else
            self%n_requests = 0
            if ( self%is_even ) then
            call MPI_Type_get_extent(self%recv%dtypes(1), lower_bound, recv_extent, ierr)
            call MPI_Type_get_extent(self%send%dtypes(1), lower_bound, send_extent, ierr)
            do i = 1, comm_size
            self%n_requests = self%n_requests + 1
            call MPI_Recv_init(pout((i - 1) * (recv_extent/FLOAT_STORAGE_SIZE) + 1), 1, self%recv%dtypes(1), i - 1, 0_int32, self%comm, self%requests(self%n_requests), ierr)
            enddo

            do i = 1, comm_size
            self%n_requests = self%n_requests + 1
            call MPI_Send_init(pin((i - 1) * (send_extent/FLOAT_STORAGE_SIZE) + 1), 1, self%send%dtypes(1), i - 1, 0_int32, self%comm, self%requests(self%n_requests), ierr)
            enddo
        else
            do i = 1, comm_size
            if ( self%recv%counts(i) > 0 ) then
            self%n_requests = self%n_requests + 1
            call MPI_Recv_init(pout(self%recv%displs(i) + 1), 1, self%recv%dtypes(i), i - 1, 0_int32, self%comm, self%requests(self%n_requests), ierr)
            endif
            enddo

            do i = 1, comm_size
            if ( self%send%counts(i) > 0 ) then
            self%n_requests = self%n_requests + 1
            call MPI_Send_init(pin(self%send%displs(i) + 1), 1, self%send%dtypes(i), i - 1, 0_int32, self%comm, self%requests(self%n_requests), ierr)
            endif
            enddo
            endif
# endif
            self%is_request_created = .true.
        endif

        call MPI_Startall(self%n_requests, self%requests, ierr)
#else
        if ( self%is_even ) then
        self%n_requests = 1
        call MPI_Ialltoall(pin, 1, self%send%dtypes(1), pout, 1, self%recv%dtypes(1), self%comm, self%requests(1), ierr)
        else
# if defined(OMPI_FIX_REQUIRED)
        block
        integer(int32) :: i, comm_size
        call MPI_Comm_size(self%comm, comm_size, ierr)
        self%n_requests = 0

        do i = 1, comm_size
        if ( self%recv%counts(i) > 0 ) then
        self%n_requests = self%n_requests + 1
        call MPI_Irecv(pout(self%recv%displs(i) + 1), 1, self%recv%dtypes(i), i - 1, 0_int32, self%comm, self%requests(self%n_requests), ierr)
        endif
        enddo
        do i = 1, comm_size
        if ( self%send%counts(i) > 0 ) then
        self%n_requests = self%n_requests + 1
        call MPI_Isend(pin(self%send%displs(i) + 1), 1, self%send%dtypes(i), i - 1, 0_int32, self%comm, self%requests(self%n_requests), ierr)
        endif
        enddo
        endblock
# else
        self%n_requests = 1
        call MPI_Ialltoallw(pin, self%send%counts, self%send%displs, self%send%dtypes, pout, self%recv%counts, self%recv%displs, self%recv%dtypes, self%comm, self%requests(1), ierr)
# endif
        endif
#endif
        self%is_active = .true.
        if ( kwargs%exec_type == EXEC_BLOCKING ) call self%execute_end(kwargs, error_code)
    end subroutine execute

    subroutine execute_end(self, kwargs, error_code)
        !! Ends execution of transposition/reshaping
        class(reshape_handle_datatype), intent(inout) :: self       !! Datatype handle
        type(execute_args),             intent(inout) :: kwargs     !! Additional arguments
        integer(int32),                 intent(out)   :: error_code !! Error code
        ! integer(int32)  :: ierr         !! Error code
        ! #ifdef DTFFT_USE_MPI
        !         integer :: statuses(MPI_STATUS_SIZE, self%n_requests)
        ! #endif

        error_code = DTFFT_SUCCESS
        if ( .not. self%is_active ) then
            error_code = DTFFT_ERROR_TRANSPOSE_NOT_ACTIVE
            return
        endif
        call waitall_requests(self%n_requests, self%requests)
        ! #ifdef DTFFT_USE_MPI
        !         call MPI_Waitall(self%n_requests, self%requests, statuses, ierr)
        ! #else
        !         call MPI_Waitall(self%n_requests, self%requests, MPI_STATUSES_IGNORE, ierr)
        ! #endif
        self%is_active = .false.
    end subroutine execute_end

    elemental logical function get_async_active(self)
        !! Returns if async transpose/reshape is active
        class(reshape_handle_datatype), intent(in) :: self         !! Datatype handle
        get_async_active = self%is_active
    end function get_async_active

    subroutine destroy(self)
        !! Destroys `reshape_handle_datatype` class
        class(reshape_handle_datatype), intent(inout) :: self         !! Datatype handle

        call self%send%destroy()
        call self%recv%destroy()
#if defined(ENABLE_PERSISTENT_COMM)
        block
            integer(int32) :: i, ierr
            if( self%is_request_created ) then
                do i = 1, self%n_requests
                    call MPI_Request_free(self%requests(i), ierr)
                enddo
                self%is_request_created = .false.
            endif
        endblock
#endif
        if( allocated(self%requests) ) deallocate( self%requests )
        self%is_active = .false.
        self%is_even = .false.
        self%is_created = .false.
    end subroutine destroy

    subroutine create_transpose_2d(send, send_counts, recv, recv_counts, transpose_mode, base_type, base_storage, send_dtype, send_displ, recv_dtype, recv_displ)
        !! Creates two-dimensional transposition datatypes
        class(pencil),                intent(in)  :: send               !! Information about send buffer
        integer(int32),               intent(in)  :: send_counts(:)     !! Rank i is sending this counts
        class(pencil),                intent(in)  :: recv               !! Information about send buffer
        integer(int32),               intent(in)  :: recv_counts(:)     !! Rank i is recieving this counts
        type(dtfft_transpose_mode_t), intent(in)  :: transpose_mode     !! Transpose mode to use
        TYPE_MPI_DATATYPE,            intent(in)  :: base_type          !! Base MPI_Datatype
        integer(int64),               intent(in)  :: base_storage       !! Number of bytes needed to store single element
        TYPE_MPI_DATATYPE,            intent(out) :: send_dtype         !! Datatype used to send data
        integer(int32),               intent(out) :: send_displ         !! Send displacement in bytes
        TYPE_MPI_DATATYPE,            intent(out) :: recv_dtype         !! Datatype used to recv data
        integer(int32),               intent(out) :: recv_displ         !! Recv displacement in bytes
        TYPE_MPI_DATATYPE                         :: temp1              !! Temporary datatype
        TYPE_MPI_DATATYPE                         :: temp2              !! Temporary datatype
        integer(int32)                            :: ierr               !! Error code

        send_displ = recv_counts(2) * int(base_storage, int32)
        recv_displ = send_counts(2) * int(base_storage, int32)
        if ( transpose_mode == DTFFT_TRANSPOSE_MODE_UNPACK ) then
            call MPI_Type_vector(send%counts(2), recv_counts(2), send%counts(1), base_type, temp1, ierr)
            call MPI_Type_create_resized(temp1, LB, int(send_displ, MPI_ADDRESS_KIND), send_dtype, ierr)
            call free_datatypes(temp1)

            call MPI_Type_vector(recv%counts(2), 1, recv%counts(1), base_type, temp1, ierr)
            call MPI_Type_create_resized(temp1, LB, int(base_storage, MPI_ADDRESS_KIND), temp2, ierr)
            call MPI_Type_contiguous(send_counts(2), temp2, recv_dtype, ierr)
            call free_datatypes(temp1, temp2)
        else
            call MPI_Type_vector(send%counts(2), 1, send%counts(1), base_type, temp1, ierr)
            call MPI_Type_create_resized(temp1, LB, int(base_storage, MPI_ADDRESS_KIND), temp2, ierr)
            call MPI_Type_contiguous(recv_counts(2), temp2, send_dtype, ierr)
            call free_datatypes(temp1, temp2)

            call MPI_Type_vector(recv%counts(2), send_counts(2), recv%counts(1), base_type, temp1, ierr)
            call MPI_Type_create_resized(temp1, LB, int(recv_displ, MPI_ADDRESS_KIND), recv_dtype, ierr)
            call free_datatypes(temp1)
        endif

        call MPI_Type_commit(send_dtype, ierr)
        call MPI_Type_commit(recv_dtype, ierr)
    end subroutine create_transpose_2d

    subroutine create_mixed_transpose_2d(send, send_counts, send_stride, recv, recv_counts, recv_stride, &
            transpose_mode, base_type, base_storage, send_dtype, recv_dtype)
        !! X->Y or Y->X. With send axes (x,y), the receive axes are (y,x).
        type(pencil),                 intent(in)  :: send, recv
        integer(int32),               intent(in)  :: send_counts(:), recv_counts(:)  !! Overlap with this peer, in each pencil's memory order
        integer(MPI_ADDRESS_KIND),    intent(in)  :: send_stride(:), recv_stride(:)  !! Bytes between adjacent coordinates
        type(dtfft_transpose_mode_t), intent(in)  :: transpose_mode
        TYPE_MPI_DATATYPE,            intent(in)  :: base_type
        integer(int64),               intent(in)  :: base_storage  !! Bytes per real component
        TYPE_MPI_DATATYPE,            intent(out) :: send_dtype, recv_dtype
        TYPE_MPI_DATATYPE                         :: row
        integer(int32)                            :: send_width, recv_width, ierr
        logical                                   :: both_components, planar_source

        both_components = send%format /= DTFFT_FORMAT_REAL .and. recv%format /= DTFFT_FORMAT_REAL
        if ( transpose_mode == DTFFT_TRANSPOSE_MODE_UNPACK ) then
            ! Send along x. Receive across y rows at the same x coordinates.
            send_width = mixed_block_width(send_counts(1), 16)
            recv_width = mixed_block_width(recv_counts(2), 16)
            planar_source = both_components .and. send%format == DTFFT_FORMAT_COMPLEX_PLANAR

            call create_mixed_row(send, send_width, send_stride(1), planar_source, base_type, base_storage, row)
            call MPI_Type_create_hvector(send_counts(2), 1, send_stride(2), row, send_dtype, ierr)
            call MPI_Type_free(row, ierr)
            if (both_components .and. .not. planar_source) call add_imaginary(send, base_storage, send_dtype)
            call repeat_mixed_blocks(send_counts(1), send_width, send_stride(1), send_dtype)

            call create_mixed_row(recv, recv_width, recv_stride(2), planar_source, base_type, base_storage, row)
            call MPI_Type_create_hvector(recv_counts(1), 1, recv_stride(1), row, recv_dtype, ierr)
            call MPI_Type_free(row, ierr)
            if (both_components .and. .not. planar_source) call add_imaginary(recv, base_storage, recv_dtype)
            call repeat_mixed_blocks(recv_counts(2), recv_width, recv_stride(2), recv_dtype)
        else
            ! Pack along y. Receive consecutive y values within each destination row.
            send_width = mixed_block_width(send_counts(2), 16)
            recv_width = mixed_block_width(recv_counts(1), 16)

            call create_mixed_row(send, send_width, send_stride(2), both_components, base_type, base_storage, row)
            call MPI_Type_create_hvector(send_counts(1), 1, send_stride(1), row, send_dtype, ierr)
            call MPI_Type_free(row, ierr)
            call repeat_mixed_blocks(send_counts(2), send_width, send_stride(2), send_dtype)

            call create_mixed_row(recv, recv_width, recv_stride(1), both_components, base_type, base_storage, row)
            call MPI_Type_create_hvector(recv_counts(2), 1, recv_stride(2), row, recv_dtype, ierr)
            call MPI_Type_free(row, ierr)
            call repeat_mixed_blocks(recv_counts(1), recv_width, recv_stride(1), recv_dtype)
        endif
    end subroutine create_mixed_transpose_2d

    subroutine create_forw_permutation(send, send_counts, recv, recv_counts, transpose_mode, base_type, base_storage, send_dtype, send_displ, recv_dtype, recv_displ)
        !! Creates three-dimensional X --> Y and Y -> Z transposition datatypes
        class(pencil),                intent(in)  :: send               !! Information about send buffer
        integer(int32),               intent(in)  :: send_counts(:)     !! Rank i is sending this counts
        class(pencil),                intent(in)  :: recv               !! Information about send buffer
        integer(int32),               intent(in)  :: recv_counts(:)     !! Rank i is recieving this counts
        type(dtfft_transpose_mode_t), intent(in)  :: transpose_mode     !! Transpose mode to use
        TYPE_MPI_DATATYPE,            intent(in)  :: base_type          !! Base MPI_Datatype
        integer(int64),               intent(in)  :: base_storage       !! Number of bytes needed to store single element
        TYPE_MPI_DATATYPE,            intent(out) :: send_dtype         !! Datatype used to send data
        integer(int32),               intent(out) :: send_displ         !! Send displacement in bytes
        TYPE_MPI_DATATYPE,            intent(out) :: recv_dtype         !! Datatype used to recv data
        integer(int32),               intent(out) :: recv_displ         !! Recv displacement in bytes
        TYPE_MPI_DATATYPE                         :: temp1                !! Temporary datatype
        TYPE_MPI_DATATYPE                         :: temp2                !! Temporary datatype
        TYPE_MPI_DATATYPE                         :: temp3                !! Temporary datatype
        TYPE_MPI_DATATYPE                         :: temp4                !! Temporary datatype
        integer(int32)                            :: ierr                 !! Error code

        send_displ = recv_counts(3) * int(base_storage, int32)
        recv_displ = send_counts(2) * int(base_storage, int32)
        if ( transpose_mode == DTFFT_TRANSPOSE_MODE_UNPACK ) then
            call MPI_Type_vector(send%counts(2) * send%counts(3), recv_counts(3), send%counts(1), base_type, temp1, ierr)
            call MPI_Type_create_resized(temp1, LB, int(send_displ, MPI_ADDRESS_KIND), send_dtype, ierr)
            call free_datatypes(temp1)

            call MPI_Type_vector(recv%counts(3), 1, recv%counts(1) * recv%counts(2), base_type, temp1, ierr)
            call MPI_Type_create_resized(temp1, LB, int(base_storage, MPI_ADDRESS_KIND), temp2, ierr)
            call MPI_Type_contiguous(send_counts(2), temp2, temp3, ierr)
            call MPI_Type_create_hvector(recv%counts(2), 1, int(recv%counts(1) * base_storage, MPI_ADDRESS_KIND), temp3, temp4, ierr)
            call MPI_Type_create_resized(temp4, LB, int(recv_displ, MPI_ADDRESS_KIND), recv_dtype, ierr)
            call free_datatypes(temp1, temp2, temp3, temp4)
        else
            call MPI_Type_vector(send%counts(2) * send%counts(3), 1, send%counts(1), base_type, temp1, ierr)
            call MPI_Type_create_resized(temp1, LB, int(base_storage, MPI_ADDRESS_KIND), temp2, ierr)
            call MPI_Type_contiguous(recv_counts(3), temp2, send_dtype, ierr)
            call free_datatypes(temp1, temp2)

            call MPI_Type_vector(recv%counts(2), send_counts(2), recv%counts(1), base_type, temp1, ierr)
            call MPI_Type_create_resized(temp1, LB, int(recv_displ, MPI_ADDRESS_KIND), temp2, ierr)
            call MPI_Type_create_hvector(recv%counts(3), 1, int(recv%counts(1) * recv%counts(2) * base_storage, MPI_ADDRESS_KIND), temp2, temp3, ierr)
            call MPI_Type_create_resized(temp3, LB, int(recv_displ, MPI_ADDRESS_KIND), recv_dtype, ierr)
            call free_datatypes(temp1, temp2, temp3)
        endif

        call MPI_Type_commit(send_dtype, ierr)
        call MPI_Type_commit(recv_dtype, ierr)
    end subroutine create_forw_permutation

    integer(int32) function mixed_block_width(nx, max_width) result(width)
        integer(int32), intent(in) :: nx, max_width
        width = min(max_width, max(1, nx))
        do while (mod(nx, width) /= 0)
            width = width - 1
        enddo
    end function mixed_block_width

    subroutine create_mixed_forw_permutation(send, send_counts, send_stride, recv, recv_counts, recv_stride, &
            transpose_mode, base_type, base_storage, send_dtype, recv_dtype)
        !! X->Y, Y->Z and Z->X have the same local permutation: send (x,y,z), receive (y,z,x).
        type(pencil),                 intent(in)  :: send, recv
        integer(int32),               intent(in)  :: send_counts(:), recv_counts(:)  !! Overlap with this peer, in each pencil's memory order
        integer(MPI_ADDRESS_KIND),    intent(in)  :: send_stride(:), recv_stride(:)  !! Bytes between adjacent coordinates
        type(dtfft_transpose_mode_t), intent(in)  :: transpose_mode
        TYPE_MPI_DATATYPE,            intent(in)  :: base_type
        integer(int64),               intent(in)  :: base_storage  !! Bytes per real component
        TYPE_MPI_DATATYPE,            intent(out) :: send_dtype, recv_dtype
        TYPE_MPI_DATATYPE                         :: row, block_type
        integer(int32)                            :: send_width, recv_width, ierr
        logical                                   :: both_components

        both_components = send%format /= DTFFT_FORMAT_REAL .and. recv%format /= DTFFT_FORMAT_REAL
        if ( transpose_mode == DTFFT_TRANSPOSE_MODE_UNPACK ) then
            ! Blocks of x, repeated along y; Re then Im for the block, z outermost.
            send_width = mixed_block_width(send_counts(1), 8)
            recv_width = mixed_block_width(recv_counts(3), 8)

            call MPI_Type_vector(send_width, 1, int(send_stride(1)/base_storage, int32), base_type, row, ierr)
            call MPI_Type_create_hvector(send_counts(2), 1, send_stride(2), row, block_type, ierr)
            if (both_components) call add_imaginary(send, base_storage, block_type)
            call repeat_mixed_blocks(send_counts(1), send_width, send_stride(1), block_type)
            call MPI_Type_create_hvector(send_counts(3), 1, send_stride(3), block_type, send_dtype, ierr)
            call free_datatypes(row, block_type)

            call MPI_Type_create_hvector(recv_width, 1, recv_stride(3), base_type, row, ierr)
            call MPI_Type_create_hvector(recv_counts(1), 1, recv_stride(1), row, block_type, ierr)
            if (both_components) call add_imaginary(recv, base_storage, block_type)
            call repeat_mixed_blocks(recv_counts(3), recv_width, recv_stride(3), block_type)
            call MPI_Type_create_hvector(recv_counts(2), 1, recv_stride(2), block_type, recv_dtype, ierr)
            call free_datatypes(row, block_type)
        else if (send%aligned_dim /= 3 .and. send%format == DTFFT_FORMAT_COMPLEX_INTERLEAVED .and. &
                 recv%format == DTFFT_FORMAT_COMPLEX_PLANAR) then
            ! X->Y or Y->Z PACK: for each (x,z), send Re(y) then Im(y) in receive order.
            call MPI_Type_create_hvector(send_counts(2), 1, send_stride(2), base_type, block_type, ierr)
            call MPI_Type_create_hvector(2, 1, int(base_storage, MPI_ADDRESS_KIND), block_type, row, ierr)
            call MPI_Type_free(block_type, ierr)
            call MPI_Type_create_hvector(send_counts(3), 1, send_stride(3), row, block_type, ierr)
            call MPI_Type_create_hvector(send_counts(1), 1, send_stride(1), block_type, send_dtype, ierr)
            call free_datatypes(row, block_type)

            call MPI_Type_vector(2, recv_counts(1), recv%counts(1), base_type, row, ierr)
            call MPI_Type_create_hvector(recv_counts(2), 1, recv_stride(2), row, block_type, ierr)
            call MPI_Type_create_hvector(recv_counts(3), 1, recv_stride(3), block_type, recv_dtype, ierr)
            call free_datatypes(row, block_type)
        else
            ! Pack y segments for each x, then repeat across z.
            send_width = send_counts(2)
            recv_width = recv_counts(1)
            if (send%format /= DTFFT_FORMAT_COMPLEX_PLANAR) then
                send_width = mixed_block_width(send_counts(2), 16)
                recv_width = mixed_block_width(recv_counts(1), 16)
            endif

            call create_mixed_row(send, send_width, send_stride(2), both_components, base_type, base_storage, row)
            call MPI_Type_create_hvector(send_counts(1), 1, send_stride(1), row, block_type, ierr)
            call repeat_mixed_blocks(send_counts(2), send_width, send_stride(2), block_type)
            call MPI_Type_create_hvector(send_counts(3), 1, send_stride(3), block_type, send_dtype, ierr)
            call free_datatypes(row, block_type)

            call create_mixed_row(recv, recv_width, recv_stride(1), both_components, base_type, base_storage, row)
            call MPI_Type_create_hvector(recv_counts(3), 1, recv_stride(3), row, block_type, ierr)
            call repeat_mixed_blocks(recv_counts(1), recv_width, recv_stride(1), block_type)
            call MPI_Type_create_hvector(recv_counts(2), 1, recv_stride(2), block_type, recv_dtype, ierr)
            call free_datatypes(row, block_type)
        endif
    end subroutine create_mixed_forw_permutation

    subroutine create_mixed_back_permutation(send, send_counts, send_stride, recv, recv_counts, recv_stride, &
            transpose_mode, base_type, base_storage, send_dtype, recv_dtype)
        !! Y->X, Z->Y and X->Z have the same local permutation: send (x,y,z), receive (z,x,y).
        type(pencil),                 intent(in)  :: send, recv
        integer(int32),               intent(in)  :: send_counts(:), recv_counts(:)  !! Overlap with this peer, in each pencil's memory order
        integer(MPI_ADDRESS_KIND),    intent(in)  :: send_stride(:), recv_stride(:)  !! Bytes between adjacent coordinates
        type(dtfft_transpose_mode_t), intent(in)  :: transpose_mode
        TYPE_MPI_DATATYPE,            intent(in)  :: base_type
        integer(int64),               intent(in)  :: base_storage  !! Bytes per real component
        TYPE_MPI_DATATYPE,            intent(out) :: send_dtype, recv_dtype
        TYPE_MPI_DATATYPE                         :: row, block_type
        integer(int32)                            :: send_width, recv_width, ierr
        logical                                   :: both_components

        both_components = send%format /= DTFFT_FORMAT_REAL .and. recv%format /= DTFFT_FORMAT_REAL
        if ( transpose_mode == DTFFT_TRANSPOSE_MODE_UNPACK ) then
            if (send%format == DTFFT_FORMAT_COMPLEX_PLANAR .and. recv%format == DTFFT_FORMAT_COMPLEX_INTERLEAVED) then
                ! Whole Re(x), Im(x) rows, repeated along y and then z.
                call MPI_Type_vector(2, send_counts(1), send%counts(1), base_type, row, ierr)
                call MPI_Type_create_hvector(send_counts(2), 1, send_stride(2), row, block_type, ierr)
                call MPI_Type_create_hvector(send_counts(3), 1, send_stride(3), block_type, send_dtype, ierr)
                call free_datatypes(row, block_type)

                call MPI_Type_create_hvector(recv_counts(2), 1, recv_stride(2), base_type, block_type, ierr)
                call MPI_Type_create_hvector(2, 1, int(base_storage, MPI_ADDRESS_KIND), block_type, row, ierr)
                call MPI_Type_free(block_type, ierr)
                call MPI_Type_create_hvector(recv_counts(3), 1, recv_stride(3), row, block_type, ierr)
                call MPI_Type_create_hvector(recv_counts(1), 1, recv_stride(1), block_type, recv_dtype, ierr)
                call free_datatypes(row, block_type)
                return
            endif
            ! Send along x for each z; Re then Im for a complex block, y outermost.
            send_width = send_counts(1)
            recv_width = recv_counts(2)
            if (both_components) then
                send_width = mixed_block_width(send_counts(1), 16)
                recv_width = mixed_block_width(recv_counts(2), 16)
            endif

            call MPI_Type_vector(send_width, 1, int(send_stride(1)/base_storage, int32), base_type, row, ierr)
            call MPI_Type_create_hvector(send_counts(3), 1, send_stride(3), row, block_type, ierr)
            if (both_components) call add_imaginary(send, base_storage, block_type)
            call repeat_mixed_blocks(send_counts(1), send_width, send_stride(1), block_type)
            call MPI_Type_create_hvector(send_counts(2), 1, send_stride(2), block_type, send_dtype, ierr)
            call free_datatypes(row, block_type)

            call MPI_Type_create_hvector(recv_width, 1, recv_stride(2), base_type, row, ierr)
            call MPI_Type_create_hvector(recv_counts(1), 1, recv_stride(1), row, block_type, ierr)
            if (both_components) call add_imaginary(recv, base_storage, block_type)
            call repeat_mixed_blocks(recv_counts(2), recv_width, recv_stride(2), block_type)
            call MPI_Type_create_hvector(recv_counts(3), 1, recv_stride(3), block_type, recv_dtype, ierr)
            call free_datatypes(row, block_type)
        else
            ! Pack along z for each x. Receive along the aligned z axis.
            send_width = send_counts(3)
            recv_width = recv_counts(1)
            if (send%format /= DTFFT_FORMAT_COMPLEX_PLANAR) then
                send_width = mixed_block_width(send_counts(3), 16)
                recv_width = mixed_block_width(recv_counts(1), 16)
            endif

            call create_mixed_row(send, send_width, send_stride(3), both_components, base_type, base_storage, row)
            call MPI_Type_create_hvector(send_counts(1), 1, send_stride(1), row, block_type, ierr)
            call repeat_mixed_blocks(send_counts(3), send_width, send_stride(3), block_type)
            call MPI_Type_create_hvector(send_counts(2), 1, send_stride(2), block_type, send_dtype, ierr)
            call free_datatypes(row, block_type)

            call create_mixed_row(recv, recv_width, recv_stride(1), both_components, base_type, base_storage, row)
            call MPI_Type_create_hvector(recv_counts(2), 1, recv_stride(2), row, block_type, ierr)
            call repeat_mixed_blocks(recv_counts(1), recv_width, recv_stride(1), block_type)
            call MPI_Type_create_hvector(recv_counts(3), 1, recv_stride(3), block_type, recv_dtype, ierr)
            call free_datatypes(row, block_type)
        endif
    end subroutine create_mixed_back_permutation

    subroutine create_mixed_row(local, width, stride, with_imaginary, base_type, base_storage, row)
        !! Describe one run of real values. If requested, append the imaginary run at the same coordinates.
        type(pencil),              intent(in)  :: local
        integer(int32),            intent(in)  :: width
        integer(MPI_ADDRESS_KIND), intent(in)  :: stride
        logical,                   intent(in)  :: with_imaginary
        TYPE_MPI_DATATYPE,         intent(in)  :: base_type
        integer(int64),            intent(in)  :: base_storage
        TYPE_MPI_DATATYPE,         intent(out) :: row
        integer(int32)                         :: ierr

        if (with_imaginary .and. local%format == DTFFT_FORMAT_COMPLEX_PLANAR .and. stride == base_storage) then
            call MPI_Type_vector(2, width, local%counts(1), base_type, row, ierr)
            return
        endif
        if (stride <= 2*base_storage) then
            call MPI_Type_vector(width, 1, int(stride/base_storage, int32), base_type, row, ierr)
        else
            call MPI_Type_create_hvector(width, 1, stride, base_type, row, ierr)
        endif
        if (with_imaginary) call add_imaginary(local, base_storage, row)
    end subroutine create_mixed_row

    subroutine add_imaginary(local, base_storage, dtype)
        type(pencil),      intent(in)    :: local
        integer(int64),    intent(in)    :: base_storage
        TYPE_MPI_DATATYPE, intent(inout) :: dtype
        TYPE_MPI_DATATYPE                :: pair
        integer(MPI_ADDRESS_KIND)        :: imag_displ
        integer(int32)                   :: ierr

        imag_displ = base_storage
        if (local%format == DTFFT_FORMAT_COMPLEX_PLANAR) imag_displ = local%counts(1)*base_storage
        call MPI_Type_create_hvector(2, 1, imag_displ, dtype, pair, ierr)
        call MPI_Type_free(dtype, ierr)
        dtype = pair
    end subroutine add_imaginary

    subroutine repeat_mixed_blocks(count, width, stride, dtype)
        integer(int32),            intent(in)    :: count, width
        integer(MPI_ADDRESS_KIND), intent(in)    :: stride
        TYPE_MPI_DATATYPE,         intent(inout) :: dtype
        TYPE_MPI_DATATYPE                        :: blocks
        integer(int32)                           :: ierr

        if (count <= width) return
        call MPI_Type_create_hvector(count/width, 1, width*stride, dtype, blocks, ierr)
        call MPI_Type_free(dtype, ierr)
        dtype = blocks
    end subroutine repeat_mixed_blocks

    subroutine create_back_permutation(send, send_counts, recv, recv_counts, transpose_mode, base_type, base_storage, send_dtype, send_displ, recv_dtype, recv_displ)
        !! Creates three-dimensional Y --> X and Z --> Y transposition datatypes
        class(pencil),                intent(in)  :: send               !! Information about send buffer
        integer(int32),               intent(in)  :: send_counts(:)     !! Rank i is sending this counts
        class(pencil),                intent(in)  :: recv               !! Information about send buffer
        integer(int32),               intent(in)  :: recv_counts(:)     !! Rank i is recieving this counts
        type(dtfft_transpose_mode_t), intent(in)  :: transpose_mode     !! Transpose mode to use
        TYPE_MPI_DATATYPE,            intent(in)  :: base_type          !! Base MPI_Datatype
        integer(int64),               intent(in)  :: base_storage       !! Number of bytes needed to store single element
        TYPE_MPI_DATATYPE,            intent(out) :: send_dtype         !! Datatype used to send data
        integer(int32),               intent(out) :: send_displ         !! Send displacement in bytes
        TYPE_MPI_DATATYPE,            intent(out) :: recv_dtype         !! Datatype used to recv data
        integer(int32),               intent(out) :: recv_displ         !! Recv displacement in bytes
        TYPE_MPI_DATATYPE                         :: temp1                !! Temporary datatype
        TYPE_MPI_DATATYPE                         :: temp2                !! Temporary datatype
        TYPE_MPI_DATATYPE                         :: temp3                !! Temporary datatype
        TYPE_MPI_DATATYPE                         :: temp4                !! Temporary datatype
        integer(int32)                            :: ierr                 !! Error code

        send_displ = recv_counts(2) * int(base_storage, int32)
        recv_displ = send_counts(3) * int(base_storage, int32)
        if ( transpose_mode == DTFFT_TRANSPOSE_MODE_UNPACK ) then
            call MPI_Type_vector(send%counts(2) * send%counts(3), recv_counts(2), send%counts(1), base_type, temp1, ierr)
            call MPI_Type_create_resized(temp1, LB, int(send_displ, MPI_ADDRESS_KIND), send_dtype, ierr)
            call free_datatypes(temp1)

            call MPI_Type_vector(recv%counts(2) * recv%counts(3), 1, recv%counts(1), base_type, temp1, ierr)
            call MPI_Type_create_resized(temp1, LB, int(base_storage, MPI_ADDRESS_KIND), temp2, ierr)
            call MPI_Type_contiguous(send_counts(3), temp2, temp3, ierr)
            call MPI_Type_create_resized(temp3, LB, int(recv_displ, MPI_ADDRESS_KIND), recv_dtype, ierr)
            call free_datatypes(temp1, temp2, temp3)
        else
            call MPI_Type_vector(send%counts(3), 1, send%counts(1) * send%counts(2), base_type, temp1, ierr)
            call MPI_Type_create_resized(temp1, LB, int(base_storage, MPI_ADDRESS_KIND), temp2, ierr)
            call MPI_Type_contiguous(recv_counts(2), temp2, temp3, ierr)
            call MPI_Type_create_hvector(send%counts(2), 1, int(send%counts(1) * base_storage, MPI_ADDRESS_KIND), temp3, temp4, ierr)
            call MPI_Type_create_resized(temp4, LB, int(send_displ, MPI_ADDRESS_KIND), send_dtype, ierr)
            call free_datatypes(temp1, temp2, temp3, temp4)

            call MPI_Type_vector(recv%counts(2) * recv%counts(3), send_counts(3), recv%counts(1), base_type, temp1, ierr)
            call MPI_Type_create_resized(temp1, LB, int(recv_displ, MPI_ADDRESS_KIND), recv_dtype, ierr)
            call free_datatypes(temp1)
        endif

        call MPI_Type_commit(send_dtype, ierr)
        call MPI_Type_commit(recv_dtype, ierr)
    end subroutine create_back_permutation

    subroutine create_transpose_XZ(send, send_counts, recv, recv_counts, transpose_mode, base_type, base_storage, send_dtype, send_displ, recv_dtype, recv_displ)
        !! Creates three-dimensional X --> Z transposition datatypes
        !! Can only be used with 3D slab decomposition when slabs are distributed in Z direction
        class(pencil),                intent(in)  :: send               !! Information about send buffer
        integer(int32),               intent(in)  :: send_counts(:)     !! Rank i is sending this counts
        class(pencil),                intent(in)  :: recv               !! Information about send buffer
        integer(int32),               intent(in)  :: recv_counts(:)     !! Rank i is recieving this counts
        type(dtfft_transpose_mode_t), intent(in)  :: transpose_mode     !! Transpose mode to use
        TYPE_MPI_DATATYPE,            intent(in)  :: base_type          !! Base MPI_Datatype
        integer(int64),               intent(in)  :: base_storage       !! Number of bytes needed to store single element
        TYPE_MPI_DATATYPE,            intent(out) :: send_dtype         !! Datatype used to send data
        integer(int32),               intent(out) :: send_displ         !! Send displacement in bytes
        TYPE_MPI_DATATYPE,            intent(out) :: recv_dtype         !! Datatype used to recv data
        integer(int32),               intent(out) :: recv_displ         !! Recv displacement in bytes
        TYPE_MPI_DATATYPE                         :: temp1                !! Temporary datatype
        TYPE_MPI_DATATYPE                         :: temp2                !! Temporary datatype
        TYPE_MPI_DATATYPE                         :: temp3                !! Temporary datatype
        TYPE_MPI_DATATYPE                         :: temp4                !! Temporary datatype
        integer(int32)                            :: ierr                 !! Error code

        send_displ = send%counts(1) * recv_counts(3) * int(base_storage, int32)
        recv_displ = send_counts(3) * int(base_storage, int32)
        if ( transpose_mode == DTFFT_TRANSPOSE_MODE_UNPACK ) then
            call MPI_Type_vector(send%counts(3), send%counts(1), send%counts(1) * send%counts(2), base_type, temp1, ierr)
            call MPI_Type_create_resized(temp1, LB, int(send%counts(1) * base_storage, MPI_ADDRESS_KIND), temp2, ierr)
            call MPI_Type_contiguous(recv_counts(3), temp2, send_dtype, ierr)
            call free_datatypes(temp1, temp2)

            call MPI_Type_vector(recv%counts(2), 1, recv%counts(1), base_type, temp1, ierr)
            call MPI_Type_create_resized(temp1, LB, int(base_storage, MPI_ADDRESS_KIND), temp2, ierr)
            call MPI_Type_contiguous(send_counts(3), temp2, temp3, ierr)
            call MPI_Type_create_hvector(recv%counts(3), 1, int(recv%counts(1) * recv%counts(2) * base_storage, MPI_ADDRESS_KIND), temp3, temp4, ierr)
            call MPI_Type_create_resized(temp4, LB, int(recv_displ, MPI_ADDRESS_KIND), recv_dtype, ierr)
            call free_datatypes(temp1, temp2, temp3, temp4)
        else
            call MPI_Type_vector(send%counts(3), 1, send%counts(1) * send%counts(2), base_type, temp1, ierr)
            call MPI_Type_create_resized(temp1, LB, int(base_storage, MPI_ADDRESS_KIND), temp2, ierr)
            call MPI_Type_contiguous(send%counts(1), temp2, temp3, ierr)
            call MPI_Type_create_hvector(recv_counts(3), 1, int(send%counts(1) * base_storage, MPI_ADDRESS_KIND), temp3, temp4, ierr)
            call MPI_Type_create_resized(temp4, LB, int(send_displ, MPI_ADDRESS_KIND), send_dtype, ierr)
            call free_datatypes(temp1, temp2, temp3, temp4)

            call MPI_Type_vector(recv%counts(2) * recv%counts(3), send_counts(3), recv%counts(1), base_type, temp1, ierr)
            call MPI_Type_create_resized(temp1, LB, int(recv_displ, MPI_ADDRESS_KIND), recv_dtype, ierr)
            call free_datatypes(temp1)
        endif

        call MPI_Type_commit(send_dtype, ierr)
        call MPI_Type_commit(recv_dtype, ierr)
    end subroutine create_transpose_XZ

    subroutine create_transpose_ZX(send, send_counts, recv, recv_counts, transpose_mode, base_type, base_storage, send_dtype, send_displ, recv_dtype, recv_displ)
        !! Creates three-dimensional Z --> X transposition datatypes
        !! Can only be used with 3D slab decomposition when slabs are distributed in Z direction
        class(pencil),                intent(in)  :: send               !! Information about send buffer
        integer(int32),               intent(in)  :: send_counts(:)     !! Rank i is sending this counts
        class(pencil),                intent(in)  :: recv               !! Information about send buffer
        integer(int32),               intent(in)  :: recv_counts(:)     !! Rank i is recieving this counts
        type(dtfft_transpose_mode_t), intent(in)  :: transpose_mode     !! Transpose mode to use
        TYPE_MPI_DATATYPE,            intent(in)  :: base_type          !! Base MPI_Datatype
        integer(int64),               intent(in)  :: base_storage       !! Number of bytes needed to store single element
        TYPE_MPI_DATATYPE,            intent(out) :: send_dtype         !! Datatype used to send data
        integer(int32),               intent(out) :: send_displ         !! Send displacement in bytes
        TYPE_MPI_DATATYPE,            intent(out) :: recv_dtype         !! Datatype used to recv data
        integer(int32),               intent(out) :: recv_displ         !! Recv displacement in bytes
        TYPE_MPI_DATATYPE                         :: temp1                !! Temporary datatype
        TYPE_MPI_DATATYPE                         :: temp2                !! Temporary datatype
        TYPE_MPI_DATATYPE                         :: temp3                !! Temporary datatype
        TYPE_MPI_DATATYPE                         :: temp4                !! Temporary datatype
        integer(int32)                            :: ierr                 !! Error code

        send_displ = recv_counts(3) * int(base_storage, int32)
        recv_displ = recv%counts(1) * send_counts(3) * int(base_storage, int32)
        if ( transpose_mode == DTFFT_TRANSPOSE_MODE_UNPACK ) then
            call MPI_Type_vector(send%counts(2) * send%counts(3), recv_counts(3), send%counts(1), base_type, temp1, ierr)
            call MPI_Type_create_resized(temp1, LB, int(send_displ, MPI_ADDRESS_KIND), send_dtype, ierr)
            call free_datatypes(temp1)

            call MPI_Type_vector(recv%counts(3), 1, recv%counts(1) * recv%counts(2), base_type, temp1, ierr)
            call MPI_Type_create_resized(temp1, LB, int(base_storage, MPI_ADDRESS_KIND), temp2, ierr)
            call MPI_Type_contiguous(recv%counts(1), temp2, temp3, ierr)
            call MPI_Type_create_hvector(send_counts(3), 1, int(recv%counts(1) * base_storage, MPI_ADDRESS_KIND), temp3, temp4, ierr)
            call MPI_Type_create_resized(temp4, LB, int(recv_displ, MPI_ADDRESS_KIND), recv_dtype, ierr)
            call free_datatypes(temp1, temp2, temp3, temp4)
        else
            call MPI_Type_vector(send%counts(2) * send%counts(3), 1, send%counts(1), base_type, temp1, ierr)
            call MPI_Type_create_resized(temp1, LB, int(base_storage, MPI_ADDRESS_KIND), temp2, ierr)
            call MPI_Type_contiguous(recv_counts(3), temp2, send_dtype, ierr)
            call free_datatypes(temp1, temp2)

            call MPI_Type_vector(recv%counts(3), recv%counts(1) * send_counts(3), recv%counts(1) * recv%counts(2), base_type, temp1, ierr)
            call MPI_Type_create_resized(temp1, LB, int(recv_displ, MPI_ADDRESS_KIND), recv_dtype, ierr)
            call free_datatypes(temp1)
        endif

        call MPI_Type_commit(send_dtype, ierr)
        call MPI_Type_commit(recv_dtype, ierr)
    end subroutine create_transpose_ZX

    subroutine create_reshape_32(send, send_counts, recv, recv_counts, recv_starts, base_type, base_storage, send_dtype, send_displ, recv_dtype, recv_displ, reshape_strat)
        !! Creates reshape datatypes from 3d bricks to 2d pencils
        class(pencil),     intent(in)  :: send               !! Information about send buffer
        integer(int32),    intent(in)  :: send_counts(:)     !! Rank i is sending this counts
        class(pencil),     intent(in)  :: recv               !! Information about send buffer
        integer(int32),    intent(in)  :: recv_counts(:)     !! Rank i is recieving this counts
        integer(int32),    intent(in)  :: recv_starts(:)     !! Rank i is recieving to this starts
        TYPE_MPI_DATATYPE, intent(in)  :: base_type          !! Base MPI_Datatype
        integer(int64),    intent(in)  :: base_storage       !! Number of bytes needed to store single element
        TYPE_MPI_DATATYPE, intent(out) :: send_dtype         !! Datatype used to send data
        integer(int32),    intent(out) :: send_displ         !! Send displacement in bytes
        TYPE_MPI_DATATYPE, intent(out) :: recv_dtype         !! Datatype used to recv data
        integer(int32),    intent(out) :: recv_displ         !! Recv displacement in bytes
        integer(int8),     intent(in)  :: reshape_strat
        TYPE_MPI_DATATYPE              :: temp1
        integer(int32)                 :: i, j, k, dsp, dsp2, count, ierr                 !! Error code
        integer(int32), allocatable    :: displs(:)

        select case ( reshape_strat )
        case ( 1_int8 )
            ! Z - slab
            send_displ = send%counts(1) * send%counts(2) * recv_counts(3) * int(base_storage, int32)
            call MPI_Type_contiguous(send%counts(1) * send%counts(2) * recv_counts(3), base_type, send_dtype, ierr)
        case ( 2_int8 )
            ! Y - slab
            send_displ = send%counts(1) * recv_counts(2) * int(base_storage, int32)
            call MPI_Type_vector(recv_counts(3), send%counts(1) * recv_counts(2), send%counts(1) * send%counts(2), base_type, temp1, ierr)
            call MPI_Type_create_resized(temp1, LB, int(send_displ, MPI_ADDRESS_KIND), send_dtype, ierr)
            call free_datatypes(temp1)
        case default
            ! Pencil
            send_displ = 0
            ! send%counts(1) * recv_counts(2) * recv_counts(3) * int(base_storage, int32)
            count = recv_counts(2) * recv_counts(3)
            allocate(displs(count))
            i = 1
            dsp = (recv_starts(3) - send%starts(3)) * send%counts(1) * send%counts(2) + (recv_starts(2) - send%starts(2)) * send%counts(1)
            dsp2 = dsp
            do k = 1, recv_counts(3)
                do j = 1, recv_counts(2)
                    displs(i) = dsp
                    i = i + 1
                    dsp = dsp + send%counts(1)
                enddo
                dsp = dsp2 + k * send%counts(1) * send%counts(2)
            enddo
            call MPI_Type_create_indexed_block(count, send%counts(1), displs, base_type, temp1, ierr)
            call MPI_Type_create_resized(temp1, LB, int(0, MPI_ADDRESS_KIND), send_dtype, ierr)
            call free_datatypes(temp1)
            deallocate(displs)
        endselect
        call MPI_Type_commit(send_dtype, ierr)
        if ( any(recv_counts == 0) ) send_displ = 0

        recv_displ = send_counts(1) * int(base_storage, int32)
        call MPI_Type_vector(recv%counts(2) * recv%counts(3), send_counts(1), recv%counts(1), base_type, temp1, ierr)
        call MPI_Type_create_resized(temp1, LB, int(recv_displ, MPI_ADDRESS_KIND), recv_dtype, ierr)
        call MPI_Type_commit(recv_dtype, ierr)
        if ( any(send_counts == 0) ) recv_displ = 0
        call free_datatypes(temp1)
    end subroutine create_reshape_32

    subroutine create_reshape_23(send, send_counts, send_starts, recv, recv_counts, base_type, base_storage, send_dtype, send_displ, recv_dtype, recv_displ, reshape_strat)
        !! Creates reshape datatypes from 2d pencils to 3d bricks
        class(pencil),     intent(in)    :: send               !! Information about send buffer
        integer(int32),    intent(in)    :: send_counts(:)     !! Rank i is sending this counts
        integer(int32),    intent(in)    :: send_starts(:)     !! Rank i is recieving to this starts
        class(pencil),     intent(in)    :: recv               !! Information about send buffer
        integer(int32),    intent(in)    :: recv_counts(:)     !! Rank i is recieving this counts
        TYPE_MPI_DATATYPE, intent(in)    :: base_type          !! Base MPI_Datatype
        integer(int64),    intent(in)    :: base_storage       !! Number of bytes needed to store single element
        TYPE_MPI_DATATYPE, intent(out)   :: send_dtype         !! Datatype used to send data
        integer(int32),    intent(out)   :: send_displ         !! Send displacement in bytes
        TYPE_MPI_DATATYPE, intent(out)   :: recv_dtype         !! Datatype used to recv data
        integer(int32),    intent(inout) :: recv_displ         !! Recv displacement in bytes
        integer(int8),     intent(in)    :: reshape_strat
        TYPE_MPI_DATATYPE                :: temp1
        integer(int32)                   :: i, j, k, dsp, dsp2, count, ierr                 !! Error code
        integer(int32), allocatable      :: displs(:)

        send_displ = recv_counts(1) * int(base_storage, int32)
        call MPI_Type_vector(send%counts(2) * send%counts(3), recv_counts(1), send%counts(1), base_type, temp1, ierr)
        call MPI_Type_create_resized(temp1, LB, int(send_displ, MPI_ADDRESS_KIND), send_dtype, ierr)
        call free_datatypes(temp1)
        call MPI_Type_commit(send_dtype, ierr)

        select case ( reshape_strat )
        case ( 1_int8 )
            recv_displ = recv%counts(1) * recv%counts(2) * send_counts(3) * int(base_storage, int32)
            call MPI_Type_contiguous(recv%counts(1) * recv%counts(2) * send_counts(3), base_type, recv_dtype, ierr)
        case ( 2_int8 )
            recv_displ = recv%counts(1) * send_counts(2) * int(base_storage, int32)
            call MPI_Type_vector(send_counts(3), recv%counts(1) * send_counts(2), recv%counts(1) * recv%counts(2), base_type, temp1, ierr)
            call MPI_Type_create_resized(temp1, LB, int(recv_displ, MPI_ADDRESS_KIND), recv_dtype, ierr)
            call free_datatypes(temp1)
        case default
            ! Pencil
            count = send_counts(2) * send_counts(3)
            allocate(displs(count))
            i = 1
            dsp = abs(recv%starts(3) - send_starts(3))  * recv%counts(1) * recv%counts(2) + abs(recv%starts(2) - send_starts(2)) * recv%counts(1) - recv_displ / int(base_storage, int32)
            dsp2 = dsp
            do k = 1, send_counts(3)
                do j = 1, send_counts(2)
                    displs(i) = dsp
                    i = i + 1
                    dsp = dsp + recv%counts(1)
                enddo
                dsp = dsp2 + k * recv%counts(1) * recv%counts(2)
            enddo
            call MPI_Type_create_indexed_block(count, recv%counts(1), displs, base_type, temp1, ierr)
            call MPI_Type_create_resized(temp1, LB, int(0, MPI_ADDRESS_KIND), recv_dtype, ierr)
            call free_datatypes(temp1)
            deallocate(displs)
            recv_displ = recv%counts(1) * send_counts(2) * send_counts(3) * int(base_storage, int32)
            ! recv_displ = recv%counts(1) * send_counts(2) * send_counts(3) * int(base_storage, int32)
            ! call MPI_Type_contiguous(recv%counts(1) * recv%counts(2) * send_counts(3), base_type, recv_dtype, ierr)
        endselect
        call MPI_Type_commit(recv_dtype, ierr)
    end subroutine create_reshape_23

    subroutine create_reshape_21(send, send_counts, recv, recv_counts, base_type, base_storage, send_dtype, send_displ, recv_dtype, recv_displ)
        !! Creates reshape datatypes for 2D data: from 2d bricks to 1d slabs
        class(pencil),     intent(in)  :: send               !! Information about send buffer
        integer(int32),    intent(in)  :: send_counts(:)     !! Rank i is sending this counts
        class(pencil),     intent(in)  :: recv               !! Information about send buffer
        integer(int32),    intent(in)  :: recv_counts(:)     !! Rank i is recieving this counts
        TYPE_MPI_DATATYPE, intent(in)  :: base_type          !! Base MPI_Datatype
        integer(int64),    intent(in)  :: base_storage       !! Number of bytes needed to store single element
        TYPE_MPI_DATATYPE, intent(out) :: send_dtype         !! Datatype used to send data
        integer(int32),    intent(out) :: send_displ         !! Send displacement in bytes
        TYPE_MPI_DATATYPE, intent(out) :: recv_dtype         !! Datatype used to recv data
        integer(int32),    intent(out) :: recv_displ         !! Recv displacement in bytes
        TYPE_MPI_DATATYPE              :: temp1
        integer(int32)                 :: ierr                 !! Error code

        send_displ = send%counts(1) * recv_counts(2) * int(base_storage, int32)
        call MPI_Type_contiguous(send%counts(1) * recv_counts(2), base_type, send_dtype, ierr)
        call MPI_Type_commit(send_dtype, ierr)

        recv_displ = send_counts(1) * int(base_storage, int32)
        call MPI_Type_vector(recv%counts(2), send_counts(1), recv%counts(1), base_type, temp1, ierr)
        call MPI_Type_create_resized(temp1, LB, int(recv_displ, MPI_ADDRESS_KIND), recv_dtype, ierr)
        call MPI_Type_commit(recv_dtype, ierr)
        call free_datatypes(temp1)
    end subroutine create_reshape_21

    subroutine create_reshape_12(send, send_counts, recv, recv_counts, base_type, base_storage, send_dtype, send_displ, recv_dtype, recv_displ)
        !! Creates reshape datatypes for 2D data: from 1d slabs to 2d bricks
        class(pencil),     intent(in)  :: send               !! Information about send buffer
        integer(int32),    intent(in)  :: send_counts(:)     !! Rank i is sending this counts
        class(pencil),     intent(in)  :: recv               !! Information about send buffer
        integer(int32),    intent(in)  :: recv_counts(:)     !! Rank i is recieving this counts
        TYPE_MPI_DATATYPE, intent(in)  :: base_type          !! Base MPI_Datatype
        integer(int64),    intent(in)  :: base_storage       !! Number of bytes needed to store single element
        TYPE_MPI_DATATYPE, intent(out) :: send_dtype         !! Datatype used to send data
        integer(int32),    intent(out) :: send_displ         !! Send displacement in bytes
        TYPE_MPI_DATATYPE, intent(out) :: recv_dtype         !! Datatype used to recv data
        integer(int32),    intent(out) :: recv_displ         !! Recv displacement in bytes
        TYPE_MPI_DATATYPE              :: temp1
        integer(int32)                 :: ierr                 !! Error code

        send_displ = recv_counts(1) * int(base_storage, int32)
        call MPI_Type_vector(send%counts(2), recv_counts(1), send%counts(1), base_type, temp1, ierr)
        call MPI_Type_create_resized(temp1, LB, int(send_displ, MPI_ADDRESS_KIND), send_dtype, ierr)
        call MPI_Type_commit(send_dtype, ierr)
        call free_datatypes(temp1)

        recv_displ = recv%counts(1) * send_counts(2) * int(base_storage, int32)
        call MPI_Type_contiguous(recv%counts(1) * send_counts(2), base_type, recv_dtype, ierr)
        call MPI_Type_commit(recv_dtype, ierr)
    end subroutine create_reshape_12

    subroutine free_datatypes(t1, t2, t3, t4)
        !! Frees temporary datatypes
        TYPE_MPI_DATATYPE, intent(inout), optional :: t1     !! Temporary datatype
        TYPE_MPI_DATATYPE, intent(inout), optional :: t2     !! Temporary datatype
        TYPE_MPI_DATATYPE, intent(inout), optional :: t3     !! Temporary datatype
        TYPE_MPI_DATATYPE, intent(inout), optional :: t4     !! Temporary datatype
        integer(int32)                             :: ierr   !! Error code

        if ( present(t1) ) call MPI_Type_free(t1, ierr)
        if ( present(t2) ) call MPI_Type_free(t2, ierr)
        if ( present(t3) ) call MPI_Type_free(t3, ierr)
        if ( present(t4) ) call MPI_Type_free(t4, ierr)
    end subroutine free_datatypes
end module dtfft_reshape_handle_datatype
