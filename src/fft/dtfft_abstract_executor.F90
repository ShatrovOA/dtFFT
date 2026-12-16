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
module dtfft_abstract_executor
!! This module describes Abstraction for all FFT Executors: [[abstract_executor]]
use, intrinsic :: iso_c_binding
use, intrinsic :: iso_fortran_env
use dtfft_pencil,     only: pencil, DTFFT_FORMAT_COMPLEX_PLANAR, DTFFT_FORMAT_REAL, operator(==), operator(/=)
use dtfft_abstract_kernel, only: abstract_kernel, KERNEL_COPY
use dtfft_kernel_host, only: kernel_host
#ifdef DTFFT_WITH_CUDA
use dtfft_kernel_device, only: kernel_device
use dtfft_config, only: get_conf_stream, get_conf_platform
#endif
use dtfft_parameters
use dtfft_errors
use dtfft_utils
#include "_dtfft_profile.h"
#include "_dtfft_private.h"
#include "_dtfft_mpi.h"
implicit none
private
public :: abstract_executor


public :: fft_type_t
    type :: fft_type_t
    !! FFT type
        integer(int8) :: val
    end type fft_type_t

    type(fft_type_t), public, parameter :: FFT_C2C = fft_type_t(0)
        !! Complex to complex FFT
    type(fft_type_t), public, parameter :: FFT_R2C = fft_type_t(1)
        !! Real to complex FFT
    type(fft_type_t), public, parameter :: FFT_R2R = fft_type_t(2)
        !! Real to real FFT

    type(fft_type_t), public, parameter :: FFT_NONE = fft_type_t(3)
        !! Identity stage. Copy the local pencil only when the buffers differ.

public :: fft_rank_t
    type :: fft_rank_t
    !! FFT rank
        integer(int8) :: val
    end type fft_rank_t

    type(fft_rank_t), public, parameter :: FFT_1D = fft_rank_t(1)
        !! 1D FFT
    type(fft_rank_t), public, parameter :: FFT_2D = fft_rank_t(2)
        !! 2D FFT

public :: operator(==)
    interface operator(==)
        module procedure fft_type_eq
        module procedure fft_rank_eq
    end interface

public :: operator(/=)
    interface operator(/=)
        module procedure fft_type_ne
        module procedure fft_rank_ne
    end interface

    type, abstract :: abstract_executor
    !! The "most" abstract executor.
    !! All FFT executors are extending this class.
        type(c_ptr)             :: plan_forward                 !! Pointer to forward plan
        type(c_ptr)             :: plan_backward                !! Pointer to backward plan
        logical,    private     :: is_created = .false.         !! Is plan created?
        logical                 :: is_inverse_copied = .false.  !! Is inverse plan copied?
        type(fft_type_t)        :: fft_type
        class(abstract_kernel), allocatable, private :: copy_kernel !! Local pencil copy for FFT_NONE.
        type(dtfft_stream_t), private :: copy_stream = NULL_STREAM  !! Stream selected when the copy kernel is created.
        character(len=:),  allocatable :: profile
    contains
        procedure,  non_overridable,              pass(self), public  :: create               !! Creates FFT plan
        procedure,  non_overridable,              pass(self), public  :: execute              !! Executes plan
        procedure,  non_overridable,              pass(self), public  :: destroy              !! Destroys plan
        procedure(mem_alloc_interface), deferred, nopass,     public  :: mem_alloc            !! Allocates aligned memory
        procedure(mem_free_interface),  deferred, nopass,     public  :: mem_free             !! Frees aligned memory
        procedure(create_interface),    deferred, pass(self)          :: create_private       !! Creates FFT plan
        procedure(execute_interface),   deferred, pass(self)          :: execute_private      !! Executes plan
        procedure(destroy_interface),   deferred, pass(self)          :: destroy_private      !! Destroys plan
    end type abstract_executor

    abstract interface
        subroutine create_interface(self, fft_rank, fft_type, precision, idist, odist, how_many, fft_sizes, inembed, onembed, error_code, r2r_kinds)
        !! Creates FFT plan
        import
            class(abstract_executor),         intent(inout) :: self           !! FFT Executor
            type(fft_rank_t),                 intent(in)    :: fft_rank       !! Rank of fft: 1 or 2
            type(fft_type_t),                 intent(in)    :: fft_type       !! Type of fft: r2r, r2c, c2c
            type(dtfft_precision_t),          intent(in)    :: precision      !! Precision of fft: DTFFT_SINGLE or DTFFT_DOUBLE
            integer(int32),                   intent(in)    :: idist          !! Distance between the first element of two consecutive signals in a batch of the input data.
            integer(int32),                   intent(in)    :: odist          !! Distance between the first element of two consecutive signals in a batch of the output data.
            integer(int32),                   intent(in)    :: how_many       !! Number of transforms to create
            integer(int32),                   intent(in)    :: fft_sizes(:)   !! Dimensions of transform
            integer(int32),                   intent(in)    :: inembed(:)     !! Storage dimensions of the input data in memory.
            integer(int32),                   intent(in)    :: onembed(:)     !! Storage dimensions of the output data in memory.
            integer(int32),                   intent(inout) :: error_code     !! Error code to be returned to user
            type(dtfft_r2r_kind_t), optional, intent(in)    :: r2r_kinds(:)   !! Kinds of r2r transform
        end subroutine create_interface

        subroutine execute_interface(self, a, b, sign)
        !! Executes plan
        import
            class(abstract_executor), intent(in)  :: self             !! FFT Executor
            type(c_ptr),              intent(in)  :: a                !! Source pointer
            type(c_ptr),              intent(in)  :: b                !! Target pointer
            integer(int8),            intent(in)  :: sign             !! Sign of transform
        end subroutine execute_interface

        subroutine destroy_interface(self)
        !! Destroys plan
        import
            class(abstract_executor), intent(inout) :: self           !! FFT Executor
        end subroutine destroy_interface

        subroutine mem_alloc_interface(alloc_bytes, ptr)
        !! Allocates aligned memory
        import
            integer(int64),           intent(in)    :: alloc_bytes    !! Number of bytes to allocate
            type(c_ptr),              intent(out)   :: ptr            !! Allocated pointer
        end subroutine mem_alloc_interface

        subroutine mem_free_interface(ptr)
        !! Frees aligned memory
        import
            type(c_ptr),               intent(in)    :: ptr            !! Pointer to free
        end subroutine mem_free_interface
    end interface

contains

    integer(int32) function create(self, fft_rank, fft_type, precision, real_pencil, complex_pencil, r2r_kinds, platform)
    !! Creates FFT plan
        class(abstract_executor),           intent(inout) :: self             !! FFT Executor
        type(fft_rank_t),                   intent(in)    :: fft_rank         !! Rank of fft: 1 or 2
        type(fft_type_t),                   intent(in)    :: fft_type         !! Local transform: R2R, R2C, C2C or NONE.
        type(dtfft_precision_t),            intent(in)    :: precision        !! Precision of fft: DTFFT_SINGLE or DTFFT_DOUBLE
        type(pencil),           optional,   intent(in)    :: real_pencil      !! Real data layout, or the pencil to copy for FFT_NONE.
        type(pencil),           optional,   intent(in)    :: complex_pencil   !! Complex data layout
        type(dtfft_r2r_kind_t), optional,   intent(in)    :: r2r_kinds(:)     !! Kinds of r2r transform
        type(dtfft_platform_t), optional,   intent(in)    :: platform         !! Platform of the FFT_NONE copy, including when restoring a saved plan.
        integer(int64) :: element_bytes                                      !! Physical bytes per element of the copied pencil.
#ifdef DTFFT_WITH_CUDA
        type(dtfft_platform_t) :: copy_platform                              !! Plan platform or the configured default.
#endif
        integer(int32),         allocatable   :: fft_sizes(:)     !! Dimensions of transform
        integer(int32),         allocatable   :: inembed(:)       !! Storage dimensions of the input data in memory.
        integer(int32),         allocatable   :: onembed(:)       !! Storage dimensions of the output data in memory.
        integer(int32)                        :: idist            !! Distance between the first element of two consecutive signals in a batch of the input data.
        integer(int32)                        :: odist            !! Distance between the first element of two consecutive signals in a batch of the output data.
        integer(int32)                        :: how_many         !! Number of transforms to create

        create = DTFFT_SUCCESS
        if ( self%is_created ) return

        self%plan_forward = c_null_ptr
        self%plan_backward = c_null_ptr
        self%is_created = .false.
        self%is_inverse_copied = .false.
        self%fft_type = fft_type
        if (fft_type == FFT_NONE) then
            element_bytes = merge(FLOAT_STORAGE_SIZE, DOUBLE_STORAGE_SIZE, precision == DTFFT_SINGLE)
            if (real_pencil%format /= DTFFT_FORMAT_REAL) element_bytes = 2 * element_bytes
#ifdef DTFFT_WITH_CUDA
            OPTVAL(copy_platform, get_conf_platform(), platform)
            if (copy_platform == DTFFT_PLATFORM_CUDA) then
                allocate(kernel_device :: self%copy_kernel)
                self%copy_stream = get_conf_stream()
            else
#endif
                allocate(kernel_host :: self%copy_kernel)
#ifdef DTFFT_WITH_CUDA
            endif
#endif
            call self%copy_kernel%create(real_pencil%counts, DTFFT_ESTIMATE, element_bytes, KERNEL_COPY)
            self%is_created = .true.
            return
        endif

#ifdef DTFFT_DEBUG
        if ( fft_rank /= FFT_1D .and. fft_rank /= FFT_2D ) then
            INTERNAL_ERROR("fft_rank /= FFT_1D .and. fft_rank /= FFT_2D")
        endif
        if ( (fft_type == FFT_R2C).and.(.not.present(complex_pencil) .or. .not.present(real_pencil)) ) then
            INTERNAL_ERROR("(fft_type == FFT_R2C).and.(.not.present(complex_pencil) .or. .not.present(real_pencil))")
        endif
        if ( (fft_type == FFT_R2R).and.(.not.present(real_pencil) .or..not.present(r2r_kinds)) ) then
            INTERNAL_ERROR("(fft_type == FFT_R2R).and.(.not.present(real_pencil) .or..not.present(r2r_kinds))")
        endif
#endif
        allocate( fft_sizes(fft_rank%val), inembed(fft_rank%val), onembed(fft_rank%val) )

        how_many = 0
        select case (fft_type%val)
        case (FFT_C2C%val)
            select case (fft_rank%val)
            case (FFT_1D%val)
                fft_sizes(1) = complex_pencil%counts(1)
            case (FFT_2D%val)
                fft_sizes(1) = complex_pencil%counts(2)
                fft_sizes(2) = complex_pencil%counts(1)
            endselect
            inembed(:) = fft_sizes(:)
            onembed(:) = fft_sizes(:)
            idist = product(fft_sizes)
            odist = idist
            how_many = product(complex_pencil%counts) / idist
        case (FFT_R2C%val)
            select case ( fft_rank%val )
            case ( FFT_1D%val )
                fft_sizes(1) = real_pencil%counts(1)
                onembed(1) = complex_pencil%counts(1)
            case ( FFT_2D%val )
                fft_sizes(1) = real_pencil%counts(2)
                fft_sizes(2) = real_pencil%counts(1)
                onembed(1) = complex_pencil%counts(2)
                onembed(2) = complex_pencil%counts(1)
            endselect
            inembed(:) = fft_sizes(:)
            idist = product(inembed)
            odist = product(onembed)
            how_many = product(real_pencil%counts) / idist
        case (FFT_R2R%val)
            select case (fft_rank%val)
            case (FFT_1D%val)
                fft_sizes(1) = real_pencil%counts(1)
            case (FFT_2D%val)
                fft_sizes(1) = real_pencil%counts(2)
                fft_sizes(2) = real_pencil%counts(1)
            endselect
            inembed(:) = fft_sizes(:)
            onembed(:) = fft_sizes(:)
            idist = product(fft_sizes)
            odist = idist
            how_many = product(real_pencil%counts) / idist
            if ( real_pencil%format == DTFFT_FORMAT_COMPLEX_PLANAR ) then
                if ( fft_rank == FFT_1D ) then
                    how_many = 2 * how_many
                else
                    ! Each row contains Y real values followed by Y imaginary values.
                    inembed(2) = 2 * fft_sizes(2)
                    onembed(2) = inembed(2)
                    idist = product(inembed)
                    odist = idist
                endif
            endif
        endselect
        if ( how_many == 0 ) return

        if ( fft_rank == FFT_1D ) then
            self%profile = "1D "
        else
            self%profile = "2D "
        endif
        self%profile = self%profile//to_str(fft_sizes(1))
        if ( fft_rank == FFT_2D ) self%profile = self%profile // "x" // to_str(fft_sizes(2))
        self%profile = self%profile // ":" // to_str(how_many)

        REGION_BEGIN("create FFT "//self%profile, COLOR_FFT)
        call self%create_private(fft_rank, fft_type, precision, idist, odist, how_many, fft_sizes, inembed, onembed, create, r2r_kinds)
        REGION_END("create FFT "//self%profile)
        ! This should only happen when current process do not have any data, so FFT plan is not required here
        if ( is_null_ptr(self%plan_forward) .or. is_null_ptr(self%plan_backward) ) return
        if ( create == DTFFT_SUCCESS ) self%is_created = .true.
        deallocate( fft_sizes, inembed, onembed )
    end function create

    subroutine execute(self, in, out, sign)
    !! Executes plan
        class(abstract_executor), intent(inout) :: self !! FFT executor and its local copy kernel
        type(c_ptr),              intent(in)  :: in     !! Source buffer
        type(c_ptr),              intent(in)  :: out    !! Target buffer
        integer(int8),            intent(in)  :: sign   !! Sign of transform

        if ( .not.self%is_created ) return
        if (self%fft_type == FFT_NONE) then
            if (.not. is_same_ptr(in, out)) call self%copy_kernel%execute(in, out, self%copy_stream)
            return
        endif
#ifdef DTFFT_DEBUG
        if ( is_same_ptr(in, out) .and. self%fft_type == FFT_R2C ) then
            INTERNAL_ERROR("inplace FFT_R2C")
        endif
#endif
        REGION_BEGIN("FFT "//self%profile, COLOR_FFT)
        call self%execute_private(in, out, sign)
        REGION_END("FFT "//self%profile)
    end subroutine execute

    subroutine destroy(self)
    !! Destroys plan
        class(abstract_executor), intent(inout) :: self             !! FFT Executor
        if ( allocated(self%profile) ) deallocate(self%profile)
        if (allocated(self%copy_kernel)) then
            call self%copy_kernel%destroy()
            deallocate(self%copy_kernel)
            self%copy_stream = NULL_STREAM
        else if (self%is_created) then
            call self%destroy_private()
        endif
        self%plan_forward = c_null_ptr
        self%plan_backward = c_null_ptr
        self%is_created = .false.
        self%is_inverse_copied = .false.
    end subroutine destroy

MAKE_EQ_FUN(fft_type_t, fft_type_eq)
MAKE_EQ_FUN(fft_rank_t, fft_rank_eq)
MAKE_NE_FUN(fft_type_t, fft_type_ne)
MAKE_NE_FUN(fft_rank_t, fft_rank_ne)
end module dtfft_abstract_executor
