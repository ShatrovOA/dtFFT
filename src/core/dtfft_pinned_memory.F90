!------------------------------------------------------------------------------------------------
! Copyright (c) 2021 - 2025, Oleg Shatrov
! All rights reserved.
! This file is part of dtFFT library.
!
! dtFFT is free software: you can redistribute it and/or modify
! it under the terms of the GNU General Public License as published by
! the Free Software Foundation, either version 3 of the License, or
! (at your option) any later version.
!
! dtFFT is distributed in the hope that it will be useful,
! but WITHOUT ANY WARRANTY; without even the implied warranty of
! MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
! GNU General Public License for more details.
!
! You should have received a copy of the GNU General Public License
! along with this program.  If not, see <https://www.gnu.org/licenses/>.
!------------------------------------------------------------------------------------------------
#include "dtfft_config.h"
module dtfft_pinned_memory
!! Process-local pinned host memory pool and shared MPI staging buffers.
!! Each arena is one CUDA host allocation. The pool lends slices of arenas as C pointers.
!! Callers wait for MPI and CUDA accesses to finish before returning a slice.
use, intrinsic :: iso_c_binding, only: c_ptr, c_null_ptr, c_size_t, c_int32_t
use, intrinsic :: iso_fortran_env, only: int32, int64, error_unit
use dtfft_interface_cuda_runtime, only: cudaHostAlloc, cudaFreeHost, cudaHostAllocPortable, cudaGetErrorString, &
                                        cudaEvent, cudaEventCreateWithFlags, cudaEventDisableTiming, &
                                        cudaEventSynchronize, cudaEventDestroy
use dtfft_utils, only: is_null_ptr, is_same_ptr, ptr_offset, write_message
#include "_dtfft_mpi.h"
#include "_dtfft_private.h"
#include "_dtfft_cuda.h"
implicit none
private
public :: pinned_pool_scope
public :: alloc_pinned_memory, free_pinned_memory
public :: mpi_staging_group, mpi_staging_buffers, release_staging_buffers

    integer(int64), parameter :: ALIGNMENT = 64_int64  !! Slice alignment in bytes

    type :: pinned_slice
    !! A slice currently held by a caller.
        type(c_ptr) :: ptr                            !! Pointer returned to the caller
        integer(int64) :: offset                      !! Byte offset from the arena base address
        integer(int64) :: bytes                       !! Length in bytes, including alignment padding
        type(pinned_slice), pointer :: next => null() !! Next slice in increasing address order
    end type pinned_slice

    type :: pinned_arena
    !! One pinned allocation whose address is fixed while any of its slices are in use.
        type(c_ptr) :: base                            !! Address returned by `cudaHostAlloc`
        integer(int64) :: capacity                     !! Total size in bytes
        type(pinned_slice), pointer :: first => null() !! First slice in use, ordered by offset
        type(pinned_arena), pointer :: next => null()  !! Older arena kept alive by outstanding slices
    end type pinned_arena

    type :: pinned_pool_scope
    !! Retains the pool across autotune candidates even when all slices have been returned.
        private
        logical :: active = .false.       !! Whether this scope holds a reference to the pool
    contains
        procedure :: open => open_scope   !! Retains the pool while autotuning
        procedure :: close => close_scope !! Prepares the selected group and releases the scope
    end type pinned_pool_scope

    type :: mpi_staging_buffers
    !! A send/receive pair held at stable addresses for persistent requests and RMA windows.
        type(c_ptr) :: send              !! Start of the pinned slice and send buffer
        type(c_ptr) :: recv              !! Start of the receive buffer within the slice
        type(cudaEvent) :: ready         !! Completion of the most recent CUDA reads from recv
        integer(int64) :: bytes         !! Capacity of each buffer in bytes
        integer(int32) :: references = 1 !! Group reference plus references from handles using the pair
    end type mpi_staging_buffers

    type :: mpi_staging_group
    !! Sizes a single pair from the largest exchange registered by the group of MPI handles.
    private
        integer(int64) :: required_bytes = 0_int64              !! Largest requested size per buffer
        type(mpi_staging_buffers), pointer :: current => null() !! Most recent pair, shared by new handles
    contains
        procedure :: reserve => reserve_staging !! Registers a handle's buffer size
        procedure :: prepare => prepare_staging !! Ensures that the current pair has enough space
        procedure :: acquire => acquire_staging !! Retains the current pair for a handle
        procedure :: destroy => destroy_staging !! Releases the group's reservation and pair
    end type mpi_staging_group

    type(pinned_arena), pointer, save :: arenas => null() !! Most recently allocated arena
    integer(int32), save :: active_scopes = 0             !! Number of open scopes retaining the pool
#ifdef DTFFT_BUILD_TESTS
    integer(int64), public, protected :: arena_allocated_bytes = 0_int64 !! Cumulative bytes allocated by the pool
    integer(int32), public, protected :: arena_free_count = 0_int32      !! Number of arenas released
#endif

contains

    pure integer(int64) function aligned_bytes(bytes)
    !! Rounds a byte count up to the slice alignment.
        integer(int64), intent(in) :: bytes !! Unaligned byte count
        aligned_bytes = bytes + modulo(-bytes, ALIGNMENT)
    end function aligned_bytes

    subroutine open_scope(self)
    !! Retains the pool until the matching close.
        class(pinned_pool_scope), intent(inout) :: self !! Scope retaining the pool
        if ( self%active ) return
        active_scopes = active_scopes + 1
        self%active = .true.
    end subroutine open_scope

    subroutine close_scope(self, staging)
    !! Let the selected plan acquire its staging pair while cached memory is still available.
        class(pinned_pool_scope), intent(inout) :: self
        type(mpi_staging_group), optional, intent(inout) :: staging
        if ( .not. self%active ) return
        if ( present(staging) ) call staging%prepare()
        self%active = .false.
        active_scopes = active_scopes - 1
        if ( active_scopes == 0 ) call discard_empty_head()
    end subroutine close_scope

    subroutine discard_empty_head()
    !! Only the head can be cached without live slices during autotuning.
        if ( .not. associated(arenas) ) return
        if ( .not. associated(arenas%first) ) call remove_arena(arenas)
    end subroutine discard_empty_head

    function alloc_pinned_memory(bytes) result(ptr)
    !! Gets a slice from the pool and allocates another arena if no contiguous range can fit it.
        integer(int64), intent(in) :: bytes !! Requested bytes
        type(c_ptr) :: ptr                 !! Slice address, or `c_null_ptr` for an empty request
        type(pinned_arena), pointer :: arena
        integer(int64) :: length

        ptr = c_null_ptr
        if ( bytes <= 0_int64 ) return
        length = aligned_bytes(bytes)
        arena => arenas
        do while ( associated(arena) )
            ptr = alloc_slice(arena, length)
            if ( .not. is_null_ptr(ptr) ) return
            arena => arena%next
        enddo

        call discard_empty_head()
        call add_arena(length)
        ptr = alloc_slice(arenas, length)
    end function alloc_pinned_memory

    function alloc_slice(arena, bytes) result(ptr)
    !! Finds the first free range in an arena and inserts the new slice in offset order.
        type(pinned_arena), intent(inout) :: arena !! Arena to search
        integer(int64), intent(in) :: bytes        !! Aligned slice length in bytes
        type(c_ptr) :: ptr                        !! Slice address, or `c_null_ptr` if no range fits
        type(pinned_slice), pointer :: current, previous, slice
        integer(int64) :: offset

        ptr = c_null_ptr
        offset = 0_int64
        nullify(previous)
        current => arena%first
        do while ( associated(current) )
            if ( current%offset - offset >= bytes ) exit
            offset = current%offset + current%bytes
            previous => current
            current => current%next
        enddo
        if ( arena%capacity - offset < bytes ) return

        allocate(slice)
        ptr = ptr_offset(arena%base, offset)
        slice%ptr = ptr
        slice%offset = offset
        slice%bytes = bytes
        slice%next => current
        if ( associated(previous) ) then
            previous%next => slice
        else
            arena%first => slice
        endif
    end function alloc_slice

    subroutine free_pinned_memory(ptr)
    !! Returns a slice after the caller has completed all MPI and CUDA accesses to it.
        type(c_ptr), intent(inout) :: ptr !! Slice address, set to `c_null_ptr` on return
        type(pinned_arena), pointer :: arena, previous_arena
        type(pinned_slice), pointer :: slice, previous

        if ( is_null_ptr(ptr) ) return
        nullify(previous_arena)
        arena => arenas
        do while ( associated(arena) )
            nullify(previous)
            slice => arena%first
            do while ( associated(slice) )
                if ( is_same_ptr(ptr, slice%ptr) ) then
                    if ( associated(previous) ) then
                        previous%next => slice%next
                    else
                        arena%first => slice%next
                    endif
                    deallocate(slice)
                    ptr = c_null_ptr
                    if ( .not. associated(arena%first) ) then
                        if ( associated(previous_arena) ) then
                            call remove_arena(previous_arena%next)
                        else if ( active_scopes == 0 ) then
                            call remove_arena(arenas)
                        endif
                    endif
                    return
                endif
                previous => slice
                slice => slice%next
            enddo
            previous_arena => arena
            arena => arena%next
        enddo
        INTERNAL_ERROR("Pointer does not belong to the pinned memory pool")
    end subroutine free_pinned_memory

    subroutine add_arena(bytes)
    !! Allocates a pinned arena and puts it first in the search order.
        integer(int64), intent(in) :: bytes !! Arena size in bytes
        type(pinned_arena), pointer :: arena

        allocate(arena)
        ! Plans in the same process can use different CUDA contexts.
        CUDA_CALL(cudaHostAlloc(arena%base, int(bytes, c_size_t), cudaHostAllocPortable))
#ifdef DTFFT_BUILD_TESTS
        arena_allocated_bytes = arena_allocated_bytes + bytes
#endif
        arena%capacity = bytes
        arena%next => arenas
        arenas => arena
    end subroutine add_arena

    subroutine remove_arena(arena)
    !! Frees an empty arena and preserves the link to the next one.
        type(pinned_arena), pointer, intent(inout) :: arena !! List link pointing to the arena to remove
        type(pinned_arena), pointer :: released

        released => arena
        arena => released%next
        CUDA_CALL(cudaFreeHost(released%base))
#ifdef DTFFT_BUILD_TESTS
        arena_free_count = arena_free_count + 1
#endif
        deallocate(released)
    end subroutine remove_arena

    subroutine reserve_staging(self, bytes)
    !! Raises the group's reservation when a larger handle is created.
        class(mpi_staging_group), intent(inout) :: self !! Group of MPI handles sharing staging
        integer(int64), intent(in) :: bytes             !! Required size of each buffer

        self%required_bytes = max(self%required_bytes, bytes)
    end subroutine reserve_staging

    subroutine prepare_staging(self)
    !! Allocates one pinned slice for both buffers. Older pairs remain valid while referenced by handles.
        class(mpi_staging_group), intent(inout) :: self !! Group whose staging pair is needed

        if ( self%required_bytes == 0_int64 ) return
        if ( associated(self%current) ) then
            if ( self%current%bytes >= self%required_bytes ) return
            call release_staging_buffers(self%current)
        endif

        allocate(self%current)
        self%current%bytes = self%required_bytes
        self%current%send = alloc_pinned_memory(2 * self%required_bytes)
        self%current%recv = ptr_offset(self%current%send, self%required_bytes)
        CUDA_CALL(cudaEventCreateWithFlags(self%current%ready, cudaEventDisableTiming))
    end subroutine prepare_staging

    subroutine acquire_staging(self, buffers)
    !! Gives a handle a reference to the current pair on its first exchange.
        class(mpi_staging_group), intent(inout) :: self          !! Group sharing the pair
        type(mpi_staging_buffers), pointer, intent(out) :: buffers !! Pair retained until the handle is destroyed

        call self%prepare()
        buffers => self%current
        buffers%references = buffers%references + 1
    end subroutine acquire_staging

    subroutine destroy_staging(self)
    !! Releases the group after destroying its handles.
        class(mpi_staging_group), intent(inout) :: self !! Group to release

        call release_staging_buffers(self%current)
        self%required_bytes = 0_int64
    end subroutine destroy_staging

    subroutine release_staging_buffers(buffers)
    !! Returns a pair to the pinned pool after the last reference and pending CUDA copies are gone.
        type(mpi_staging_buffers), pointer, intent(inout) :: buffers !! Pair to release, nullified on return

        if ( .not. associated(buffers) ) return
        buffers%references = buffers%references - 1
        if ( buffers%references == 0 ) then
            CUDA_CALL(cudaEventSynchronize(buffers%ready))
            CUDA_CALL(cudaEventDestroy(buffers%ready))
            call free_pinned_memory(buffers%send)
            deallocate(buffers)
        endif
        nullify(buffers)
    end subroutine release_staging_buffers
end module dtfft_pinned_memory
