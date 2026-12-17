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
#include "dtfft_config.h"
#include "dtfft.f03"
!------------------------------------------------------------------------------------------------
module dtfft_plan
!! This module describes [[dtfft_plan_t]], [[dtfft_plan_c2c_t]], [[dtfft_plan_r2c_t]] and [[dtfft_plan_r2r_t]] types
use, intrinsic :: iso_c_binding
use, intrinsic :: iso_fortran_env
use dtfft_abstract_executor
use dtfft_abstract_kernel, only: abstract_kernel, KERNEL_COPY
use dtfft_kernel_host, only: kernel_host
#ifdef DTFFT_WITH_CUDA
use dtfft_kernel_device, only: kernel_device
#endif
use dtfft_config
use dtfft_executor,                     only: DTFFT_EXECUTOR_NONE, dtfft_executor_t, allocate_executor, is_valid_executor, dtfft_get_executor_string, operator(==), operator(/=)
#ifdef DTFFT_WITH_CUDA
use dtfft_executor,                     only: is_host_executor, is_cuda_executor
#endif
use dtfft_errors
use dtfft_pencil,                       only: pencil_ => pencil, pencil_init, get_local_sizes_private => get_local_sizes, dtfft_pencil_t
use dtfft_pencil, only: mixed_pencil_formats, dtfft_format_t, DTFFT_FORMAT_COMPLEX_INTERLEAVED, DTFFT_FORMAT_COMPLEX_PLANAR, DTFFT_FORMAT_REAL, operator(==), operator(/=)
use dtfft_parameters
use dtfft_reshape_plan,                 only: reshape_plan
use dtfft_transpose_plan,               only: transpose_plan
use dtfft_serializer,                   only: serializer
#ifdef DTFFT_WITH_CUDA
use dtfft_interface_cuda_runtime
#endif
#ifdef DTFFT_WITH_NVSHMEM
use dtfft_interface_nvshmem,            only: is_nvshmem_ptr
#endif
#ifdef DTFFT_WITH_OPENMP
use omp_lib,                            only: omp_get_max_threads
#endif
use dtfft_utils
#include "_dtfft_profile.h"
#include "_dtfft_mpi.h"
#include "_dtfft_cuda.h"
#include "_dtfft_private.h"
implicit none
private
public :: dtfft_plan_t
public :: dtfft_plan_c2c_t
public :: dtfft_plan_r2c_t
public :: dtfft_plan_mixed_t
public :: dtfft_plan_r2r_t
public :: get_plan_kind_from_file

    type :: async_request
    !! Handle for async transpose operation
        integer(int32)          :: request_type         !! Type of request
        logical                 :: is_started = .false. !! Flag that indicates if transpose was started
        type(c_ptr)             :: in                   !! Input pointer
        type(c_ptr)             :: out                  !! Output pointer
        type(c_ptr)             :: aux                  !! Aux pointer
    end type async_request

    integer(int32), parameter :: CHECK_AUX_CALLED_BY_TRANSPOSE = 1
        !! Indicates that `check_aux` was called by transpose operation
    integer(int32), parameter :: CHECK_AUX_CALLED_BY_RESHAPE   = 2
        !! Indicates that `check_aux` was called by reshape operation
    integer(int32), parameter :: CHECK_AUX_CALLED_BY_EXECUTE   = 3
        !! Indicates that `check_aux` was called by execute operation

    type :: fft_executor
    !! FFT handle
        class(abstract_executor), allocatable :: fft
        !! Executor
    end type fft_executor

    type, abstract :: dtfft_plan_t
    !! Abstract class for all ``dtFFT`` plans
    private
        integer(int8)                                 :: ndims
        !! Number of global dimensions
        integer(int32),                   allocatable :: dims(:)
        !! Global dimensions
        integer(int32),                   allocatable :: grid_dims(:)
        !! Grid decomposition dimensions
        type(dtfft_precision_t)                       :: precision
        !! Precision of transform
        logical                                       :: is_created = .false.
        !! Plan creation flag
        logical                                       :: is_transpose_plan = .false.
        !! Plan is transpose only
        logical                                       :: is_aux_alloc = .false.
        !! Auxiliary buffer is allocated internally
        logical                                       :: exchange_needs_aux(2) = .false.
        !! Whether any rank needs workspace for standalone transpose and reshape, respectively
        logical                                       :: is_z_slab = .false.
        !! Using Z-slab optimization
        !!
        !! Only 3D plan.
        !!
        !! When .true., then data is distributed only Z direction and it creates a possibility for optimization:
        !!
        !! - 2 dimensional FFT plan is created for both X and Y dimensions
        !! - Single call to MPI_Alltoall is required to transpose data from X-align to Z-align
        !!
        !! For CUDA build this optimization means single CUDA kernel that tranposes data directly from X to Z
        logical                                       :: is_y_slab = .false.
        !! Using Y-slab optimization
        !!
        !! Only 3D plan.
        !!
        !! When .true., then data is distributed only Y direction and it creates a possibility for optimization:
        !!
        !! - 2 dimensional FFT plan is created for both Y and Z dimensions
        !! - Transpose from Y-align to Z-align is skipped
        logical                                       :: is_reshape_enabled = .false.
        !! Reshape operations from bricks to pencils and vice versa are enabled
        logical                                       :: is_final_reshape_enabled = .false.
        !! Final reshape from pencils to bricks in fourier space is enabled
        !! Default is .false., which means data remains in pencils layout in fourier space
        logical                                       :: is_custom_pencil = .false.
        !! Plan was created from a pencil decomposition provided by user
        type(dtfft_effort_t)                          :: effort
        !! User defined type of effort
        type(dtfft_r2r_kind_t),           allocatable :: r2r_kinds(:)
        !! Kinds of R2R transform, allocated for R2R plans only.
        !!
        !! Retained so that `save` can write them out: a loaded R2R plan needs them to
        !! recreate its FFT plans, and they cannot be recovered from anything else.
        integer(int64)                                :: storage_size
        !! Single element size in bytes
        type(dtfft_executor_t)                        :: executor
        !! FFT executor type
        TYPE_MPI_COMM                                 :: comm
        !! Grid communicator
        TYPE_MPI_COMM,                    allocatable :: comms(:)
        !! Local 1d communicators
        type(transpose_plan)                          :: plan
        !! Transpose plan handle
        type(reshape_plan)                            :: rplan
        !! Reshape plan handle
        type(pencil_),                    allocatable :: pencils(:)
        !! Information about data aligment and datatypes
        type(pencil_)                                 :: bricks(2)
        !! Pencil decomposition info in `bricks` layout for both `real` and `fourier` spaces
        type(pencil_)                                 :: user_pencil
        !! Copy of the pencil decomposition provided by user, valid when `is_custom_pencil`.
        !!
        !! Kept because it is an *input* to plan creation: restoring such a plan from file
        !! means feeding the very same decomposition back in. It cannot be derived from
        !! `bricks`, which are only built when reshape is enabled.
        type(dtfft_platform_t)                        :: platform
        !! Execution platform
#ifdef DTFFT_WITH_CUDA
        type(dtfft_stream_t)                          :: stream
        !! CUDA Stream associated with current plan
#endif
        logical                                       :: is_hybrid
        !! Hybrid execution flag: both GPU and CPU are doing work
        type(dtfft_platform_t),           allocatable :: hybrid_platforms(:)
        !! List of hybrid platforms
        type(dtfft_executor_t),           allocatable :: hybrid_ffts(:)
        !! List of hybrid FFT executors
        type(c_ptr)                                   :: aux_ptr
        !! Auxiliary pointer
        type(fft_executor),               allocatable :: fft(:)
        !! Internal fft runners
        integer(int32),                   allocatable :: fft_mapping(:)
        !! Memory and plan creation optimization.
        !! In case same FFTs needs to be run in different dimensions
        !! only single FFT plan needs to be created
        logical :: is_loading = .false.
    contains
    private
        procedure,  pass(self), non_overridable, public :: transpose          !! Performs single transposition
        procedure,  pass(self), non_overridable, public :: transpose_ptr      !! Performs single transposition using type(c_ptr) pointers instead of buffers
        procedure,  pass(self), non_overridable, public :: transpose_start    !! Starts an asynchronous transpose operation
        procedure,  pass(self), non_overridable, public :: transpose_start_ptr!! Starts an asynchronous transpose operation using type(c_ptr) pointers instead of buffers
        procedure,  pass(self), non_overridable, public :: transpose_end      !! Ends previously started transposition
        procedure,  pass(self), non_overridable, public :: execute            !! Executes plan
        procedure,  pass(self), non_overridable, public :: execute_ptr        !! Executes plan using type(c_ptr) pointers instead of buffers
        procedure,  pass(self), non_overridable, public :: reshape            !! Performs reshape from `bricks` to `pencils` layout or vice versa
        procedure,  pass(self), non_overridable, public :: reshape_ptr        !! Performs reshape from `bricks` to `pencils` layout or vice versa using type(c_ptr) pointers instead of buffers
        procedure,  pass(self), non_overridable, public :: reshape_start      !! Starts an asynchronous reshape operation
        procedure,  pass(self), non_overridable, public :: reshape_start_ptr  !! Starts an asynchronous reshape operation using type(c_ptr) pointers instead of buffers
        procedure,  pass(self), non_overridable, public :: reshape_end        !! Ends an asynchronous reshape operation
        procedure,  pass(self), non_overridable, public :: destroy            !! Destroys plan
        procedure,  pass(self), non_overridable, public :: get_local_sizes    !! Returns local starts and counts in `real` and `fourier` spaces
        procedure,  pass(self), non_overridable, public :: get_alloc_size     !! Wrapper around ``get_local_sizes`` to obtain number of elements only
        procedure,  pass(self), non_overridable, public :: get_z_slab_enabled !! Returns logical value is Z-slab optimization is enabled
        procedure,  pass(self), non_overridable, public :: get_y_slab_enabled !! Returns logical value is Y-slab optimization is enabled
        procedure,  pass(self), non_overridable, public :: get_pencil         !! Returns pencil decomposition
        procedure,  pass(self), non_overridable, public :: get_element_size   !! Returns number of bytes required to store single element.
        procedure,  pass(self), non_overridable, public :: get_alloc_bytes    !! Returns minimum number of bytes required to execute plan
        procedure,  pass(self), non_overridable, public :: get_aux_size       !! Returns size of auxiliary buffer in elements
        procedure,  pass(self), non_overridable, public :: get_aux_bytes      !! Returns minimum number of bytes required for auxiliary buffer
        procedure,  pass(self), non_overridable, public :: get_aux_size_reshape     !! Returns size of auxiliary buffer for `reshape` in elements
        procedure,  pass(self), non_overridable, public :: get_aux_bytes_reshape    !! Returns minimum number of bytes required for auxiliary buffer for `reshape`
        procedure,  pass(self), non_overridable, public :: get_aux_size_transpose   !! Returns size of auxiliary buffer for `transpose` in elements
        procedure,  pass(self), non_overridable, public :: get_aux_bytes_transpose  !! Returns minimum number of bytes required for auxiliary buffer for `transpose`
        procedure,  pass(self), non_overridable, public :: get_executor       !! Returns FFT Executor associated with plan
        procedure,  pass(self), non_overridable, public :: get_dims           !! Returns global dimensions
        procedure,  pass(self), non_overridable, public :: get_grid_dims      !! Returns grid decomposition dimensions
        procedure,  pass(self), non_overridable, public :: get_precision      !! Returns precision of plan
        procedure,  pass(self), non_overridable, public :: report             !! Prints plan details
        procedure,  pass(self), non_overridable, public :: save               !! Saves plan to file
        procedure,  pass(self), non_overridable, public :: load
#ifdef DTFFT_WITH_COMPRESSION
        procedure,  pass(self), non_overridable, public :: report_compression !! Reports compression
#endif
        procedure,  pass(self), non_overridable, public :: mem_alloc_ptr      !! Allocates memory for type(c_ptr)
        generic,                                 public :: mem_alloc =>       &
                                                           mem_alloc_r32_1d,  &
                                                           mem_alloc_r64_1d,  &
                                                           mem_alloc_r32_2d,  &
                                                           mem_alloc_r64_2d,  &
                                                           mem_alloc_r32_3d,  &
                                                           mem_alloc_r64_3d,  &
                                                           mem_alloc_c32_1d,  &
                                                           mem_alloc_c64_1d,  &
                                                           mem_alloc_c32_2d,  &
                                                           mem_alloc_c64_2d,  &
                                                           mem_alloc_c32_3d,  &
                                                           mem_alloc_c64_3d
        !! Allocates memory specific for this plan
        procedure,  pass(self), non_overridable, public :: mem_free_ptr       !! Frees previously allocated memory for type(c_ptr)
        generic,                                 public :: mem_free =>        &
                                                           mem_free_r32_1d,   &
                                                           mem_free_r32_2d,   &
                                                           mem_free_r32_3d,   &
                                                           mem_free_r64_1d,   &
                                                           mem_free_r64_2d,   &
                                                           mem_free_r64_3d,   &
                                                           mem_free_c32_1d,   &
                                                           mem_free_c32_2d,   &
                                                           mem_free_c32_3d,   &
                                                           mem_free_c64_1d,   &
                                                           mem_free_c64_2d,   &
                                                           mem_free_c64_3d
        !! Frees previously allocated memory specific for this plan
        procedure,  pass(self), non_overridable, public :: get_backend        !! Returns selected backend during autotuning
        procedure,  pass(self), non_overridable, public :: get_reshape_backend!! Returns selected backend for reshape operations during autotuning
#ifdef DTFFT_WITH_CUDA
        procedure,  pass(self), non_overridable, public :: get_platform       !! Returns plan execution platform
        generic,                                 public :: get_stream =>     & !! Returns CUDA stream associated with plan
                                                           get_stream_ptr,  &
                                                           get_stream_int64
        procedure,  pass(self), non_overridable         :: get_stream_ptr     !! Returns CUDA stream associated with plan
        procedure,  pass(self), non_overridable         :: get_stream_int64   !! Returns CUDA stream associated with plan
#endif
        procedure,  pass(self), non_overridable         :: execute_private    !! Executes plan
        procedure,  pass(self), non_overridable         :: execute_output_fft !! Executes a Fourier-space FFT stage
        procedure,  pass(self), non_overridable         :: execute_2d         !! Executes 2d plan
        procedure,  pass(self), non_overridable         :: execute_2d_reshape
        procedure,  pass(self), non_overridable         :: execute_z_slab     !! Executes Z slab plan
        procedure,  pass(self), non_overridable         :: execute_z_slab_reshape
        procedure,  pass(self), non_overridable         :: execute_generic    !! Executes plan with specified auxiliary buffer
        procedure,  pass(self), non_overridable         :: execute_generic_reshape
        procedure,  pass(self), non_overridable         :: transpose_private  !! Performs single transposition using type(c_ptr) pointers instead of buffers
        procedure,  pass(self), non_overridable         :: reshape_private    !! Performs reshape from `bricks` to `pencils` layout or vice versa using type(c_ptr) pointers instead of buffers
        procedure,  pass(self), non_overridable         :: check_create_args  !! Check arguments provided to `create` subroutines
        procedure,  pass(self), non_overridable         :: create_private     !! Creates core
        procedure,  pass(self), non_overridable         :: alloc_fft_plans    !! Allocates `fft_executor` classes
        procedure,  pass(self), non_overridable         :: check_aux          !! Checks if aux buffer was passed
                                                                            !! and if not will allocate one internally
        procedure,  pass(self), non_overridable         :: get_local_sizes_internal
        procedure,  pass(self), non_overridable         :: mem_alloc_r32_1d   !! Allocates memory for 1d real32 pointer
        procedure,  pass(self), non_overridable         :: mem_alloc_r64_1d   !! Allocates memory for 1d real64 pointer
        procedure,  pass(self), non_overridable         :: mem_alloc_r32_2d   !! Allocates memory for 2d real32 pointer
        procedure,  pass(self), non_overridable         :: mem_alloc_r64_2d   !! Allocates memory for 2d real64 pointer
        procedure,  pass(self), non_overridable         :: mem_alloc_r32_3d   !! Allocates memory for 2d real32 pointer
        procedure,  pass(self), non_overridable         :: mem_alloc_r64_3d   !! Allocates memory for 2d real64 pointer
        procedure,  pass(self), non_overridable         :: mem_alloc_c32_1d   !! Allocates memory for 1d complex32 pointer
        procedure,  pass(self), non_overridable         :: mem_alloc_c64_1d   !! Allocates memory for 1d complex64 pointer
        procedure,  pass(self), non_overridable         :: mem_alloc_c32_2d   !! Allocates memory for 2d complex32 pointer
        procedure,  pass(self), non_overridable         :: mem_alloc_c64_2d   !! Allocates memory for 2d complex64 pointer
        procedure,  pass(self), non_overridable         :: mem_alloc_c32_3d   !! Allocates memory for 3d complex32 pointer
        procedure,  pass(self), non_overridable         :: mem_alloc_c64_3d   !! Allocates memory for 3d complex64 pointer
        procedure,  pass(self), non_overridable         :: mem_free_r32_1d    !! Frees real32 1d pointer
        procedure,  pass(self), non_overridable         :: mem_free_r64_1d    !! Frees real64 1d pointer
        procedure,  pass(self), non_overridable         :: mem_free_r32_2d    !! Frees real32 2d pointer
        procedure,  pass(self), non_overridable         :: mem_free_r64_2d    !! Frees real64 2d pointer
        procedure,  pass(self), non_overridable         :: mem_free_r32_3d    !! Frees real32 3d pointer
        procedure,  pass(self), non_overridable         :: mem_free_r64_3d    !! Frees real64 3d pointer
        procedure,  pass(self), non_overridable         :: mem_free_c32_1d    !! Frees complex32 1d pointer
        procedure,  pass(self), non_overridable         :: mem_free_c64_1d    !! Frees complex64 1d pointer
        procedure,  pass(self), non_overridable         :: mem_free_c32_2d    !! Frees complex32 2d pointer
        procedure,  pass(self), non_overridable         :: mem_free_c64_2d    !! Frees complex64 2d pointer
        procedure,  pass(self), non_overridable         :: mem_free_c32_3d    !! Frees complex32 3d pointer
        procedure,  pass(self), non_overridable         :: mem_free_c64_3d    !! Frees complex64 3d pointer
    end type dtfft_plan_t

    type, abstract, extends(dtfft_plan_t) :: dtfft_core_c2c
    !! Abstract C2C Plan
    private
    contains
    private
        procedure, pass(self), non_overridable          :: create_c2c_core  !! Creates plan for both C2C and R2C
    end type dtfft_core_c2c

    type, extends(dtfft_core_c2c) :: dtfft_plan_c2c_t
    !! C2C Plan
    private
    contains
    private
        generic,              public  :: create =>          &
                                         create_c2c,        &
                                         create_c2c_pencil
        !! Creates C2C plan
        procedure, pass(self)         :: create_c2c              !! Creates C2C plan using global dimensions
        procedure, pass(self)         :: create_c2c_pencil       !! Creates C2C plan using Pencil of local data
        procedure, pass(self)         :: create_c2c_internal     !! Private method that combines common logic for C2C plan creation
    end type dtfft_plan_c2c_t

    type, extends(dtfft_core_c2c) :: dtfft_plan_r2c_t
    !! R2C Plan
    private
        type(pencil_)  :: real_pencil
        !! "Real" pencil decomposition info
    contains
    private
        generic,              public  :: create => create_r2c,  &
                                                create_r2c_pencil
        !! Creates R2C plan
        procedure, pass(self)         :: create_r2c              !! Creates R2C plan using global dimensions
        procedure, pass(self)         :: create_r2c_pencil       !! Creates R2C plan using Pencil of local data
        procedure, pass(self)         :: create_r2c_internal     !! Private method that combines common logic for R2C plan creation
    end type dtfft_plan_r2c_t

    type, extends(dtfft_plan_t) :: dtfft_plan_r2r_t
    !! R2R Plan
    private
    contains
    private
        generic,              public  :: create =>          &
                                         create_r2r,        &
                                         create_r2r_pencil
        !! Creates R2R plan
        procedure, pass(self)         :: create_r2r               !! Creates R2R plan using global dimensions
        procedure, pass(self)         :: create_r2r_pencil        !! Creates R2R plan using Pencil of local data
        procedure, pass(self)         :: create_r2r_internal      !! Private method that combines common logic for R2R plan creation
    end type dtfft_plan_r2r_t

    type, extends(dtfft_plan_t) :: dtfft_plan_mixed_t
    !! A two- or three-dimensional plan with one transform per axis, in X, Y, Z order.
    !! NONE preserves values and format along an axis. The first active axis sets the input type.
    !! R2C shortens its axis to floor(N/2)+1 and requires real input on that axis.
    !! C2C after real transforms uses the full axis and starts with zero imaginary parts.
    !! Each R2R following a complex transform processes the two components independently.
    !! If the last axis is such an R2R, each local output line stores N real components
    !! followed by N imaginary components by default. Set interleaved_output for complex pairs.
    !! Backward execution accepts the same layout.
    private
        class(dtfft_plan_t), allocatable :: internal_plan
        type(dtfft_transform_t), allocatable :: transforms(:)
        logical :: real_input !! Whether the first active axis takes real input.
        logical :: interleaved_output = .false.
        class(abstract_kernel), allocatable :: p2c, c2p
        !! Local output conversions for the final R2R pencil.
    contains
    private
        generic,              public  :: create => create_mixed,  &
                                                   create_mixed_pencil
        procedure, pass(self)         :: create_mixed               !! Creates mixed plan using global dimensions
        procedure, pass(self)         :: create_mixed_pencil        !! Creates mixed plan using Pencil of local data
        procedure, pass(self)         :: create_mixed_internal      !! Private method that combines common logic for mixed plan creation
        procedure, pass(self), non_overridable :: execute_mixed_r2c !! Executes a mixed plan with R2C on Y or Z
    end type dtfft_plan_mixed_t

#ifdef ENABLE_INPUT_CHECK
#define CHECK_REQUEST(request, handle, converter, check_func)         \
  if( is_null_ptr(request%val) ) ierr = DTFFT_ERROR_INVALID_REQUEST;  \
  CHECK_ERROR_AND_RETURN;                                             \
  call c_f_pointer(request%val, handle);                              \
  if ( .not. handle%is_started                                        \
    .or. .not. check_func(converter(handle%request_type))             \
    .or. is_null_ptr(handle%in)                                       \
    .or. is_null_ptr(handle%out)) ierr = DTFFT_ERROR_INVALID_REQUEST; \
  CHECK_ERROR_AND_RETURN
#else
#define CHECK_REQUEST(request, handle, converter, check_func)         \
  call c_f_pointer(request%val, handle)
#endif

    character(len=*), parameter :: FILE_MAGIC = "__dtfft_plan_"
      !! Marks the file as a ``dtFFT`` plan file
    integer(int16),   parameter :: ENDIAN_MARKER = 258_int16
      !! `0x0102`. Reading back a different value means the file was written on a machine
      !! with different endianness and cannot be interpreted here.
    integer(int8),    parameter :: STANDARD_FORMAT_VERSION = 1_int8
      !! Layout written for C2C, R2C and R2R plans.
    integer(int8),    parameter :: MIXED_FORMAT_VERSION = 2_int8
      !! First layout with MIX plans. The dimension count is followed by one transform
      !! byte per axis and one logical byte for interleaved output.
    integer(int8),    parameter :: FILE_FORMAT_VERSION = MIXED_FORMAT_VERSION
      !! Newest on-disk layout this library supports. Keep the common header stable
      !! so readers can check the version before reading the plan payload.
      !! Use a new version when adding fields or changing their meaning. Retain the
      !! readers for existing layouts back to MIN_READABLE_FORMAT_VERSION.
    integer(int8),    parameter :: MIN_READABLE_FORMAT_VERSION = 1_int8
      !! Oldest on-disk layout this library still knows how to parse

contains

    function effective_plan(self) result(plan)
        class(dtfft_plan_t), target, intent(in) :: self
        class(dtfft_plan_t), pointer :: plan

        plan => self
        select type (self)
        class is (dtfft_plan_mixed_t)
            if (allocated(self%internal_plan)) plan => self%internal_plan
        end select
    end function effective_plan

    subroutine reshape(self, in, out, reshape_type, aux, error_code)
    !! Performs reshape from `bricks` to `pencils` layout or vice versa
    !!
    !! @note
    !! Buffers `in` and `out` cannot be the same
    !! @endnote
        class(dtfft_plan_t),        intent(inout) :: self
        !! Abstract plan
        type(*),  target,           intent(inout) :: in(..)
        !! Incoming buffer of any rank and kind. Note that this buffer
        !! will be modified in GPU build
        type(*),  target,           intent(inout) :: out(..)
        !! Resulting buffer of any rank and kind
        type(dtfft_reshape_t),      intent(in)    :: reshape_type
        !! Type of reshape.
        type(*),  target, optional, intent(inout) :: aux(..)
        !! Optional auxiliary buffer.
        !! Size of buffer must be greater than value
        !! returned by `alloc_size` parameter of [[dtfft_plan_t(type):get_local_sizes]] subroutine
        integer(int32),   optional, intent(out)   :: error_code
        !! Optional error code returned to user
        type(c_ptr)     :: aux_ptr

        OPTVAL_(aux_ptr, c_null_ptr, aux, c_loc(aux))
        call self%reshape_ptr(c_loc(in), c_loc(out), reshape_type, aux_ptr, error_code)
    end subroutine reshape

    subroutine reshape_ptr(self, in, out, reshape_type, aux, error_code)
    !! Performs reshape from `bricks` to `pencils` layout or vice versa using type(c_ptr) pointers instead of buffers
    !! @note
    !! Buffers `in` and `out` cannot be the same
    !! @endnote
        class(dtfft_plan_t), target,        intent(inout) :: self
        !! Abstract plan
        type(c_ptr),                intent(in)    :: in
        !! Incoming pointer. Note that values of this pointer
        !! will be modified in GPU build
        type(c_ptr),                intent(in)    :: out
        !! Resulting pointer
        type(dtfft_reshape_t),      intent(in)    :: reshape_type
        !! Type of reshape.
        type(c_ptr),                intent(in)    :: aux
        !! Auxiliary buffer. Not optional. If not required, c_null_ptr must be passed.
        !! Size of buffer must be greater than value
        !! returned by `alloc_size` parameter of [[dtfft_plan_t(type):get_local_sizes]] subroutine
        integer(int32),   optional, intent(out)   :: error_code
        !! Optional error code returned to user
        class(dtfft_plan_t), pointer :: plan

        plan => effective_plan(self)
        REGION_BEGIN("dtfft_reshape", COLOR_OLIVE)
        call plan%reshape_private(in, out, reshape_type, aux, EXEC_BLOCKING, error_code)
        REGION_END("dtfft_reshape")
    end subroutine reshape_ptr

    function reshape_start(self, in, out, reshape_type, aux, error_code) result(request)
    !! Starts an asynchronous reshape operation
    !! @note
    !! Buffers `in` and `out` cannot be the same
    !! @endnote
        class(dtfft_plan_t),        intent(inout) :: self
        !! Abstract plan
        type(*),  target,           intent(inout) :: in(..)
        !! Incoming buffer of any rank and kind. Note that this buffer
        !! will be modified in GPU build
        type(*),  target,           intent(inout) :: out(..)
        !! Resulting buffer of any rank and kind
        type(dtfft_reshape_t),      intent(in)    :: reshape_type
        !! Type of reshape.
        type(*),  target, optional, intent(inout) :: aux(..)
        !! Optional auxiliary buffer.
        !! Size of buffer must be greater than value
        !! returned by `alloc_size` parameter of [[dtfft_plan_t(type):get_local_sizes]] subroutine
        integer(int32),   optional, intent(out)   :: error_code
        !! Optional error code returned to user
        type(dtfft_request_t)                      :: request
        !! Asynchronous handle describing started reshape operation
        type(c_ptr)     :: aux_ptr

        OPTVAL_(aux_ptr, c_null_ptr, aux, c_loc(aux))
        request = self%reshape_start_ptr(c_loc(in), c_loc(out), reshape_type, aux_ptr, error_code)
    end function reshape_start

    function reshape_start_ptr(self, in, out, reshape_type, aux, error_code) result(request)
    !! Starts an asynchronous reshape operation using type(c_ptr) pointers instead of buffers
    !! @note
    !! Buffers `in` and `out` cannot be the same
    !! @endnote
        class(dtfft_plan_t), target,        intent(inout) :: self
        !! Abstract plan
        type(c_ptr),                intent(in)    :: in
        !! Incoming pointer. Note that values of this pointer
        !! will be modified in GPU build
        type(c_ptr),                intent(in)    :: out
        !! Resulting pointer
        type(dtfft_reshape_t),      intent(in)    :: reshape_type
        !! Type of reshape.
        type(c_ptr),                intent(in)    :: aux
        !! Auxiliary buffer. Not optional. If not required, c_null_ptr must be passed.
        !! Size of buffer must be greater than value
        !! returned by `alloc_size` parameter of [[dtfft_plan_t(type):get_local_sizes]] subroutine
        integer(int32),   optional, intent(out)   :: error_code
        !! Optional error code returned to user
        type(dtfft_request_t)                     :: request
        !! Asynchronous handle describing started reshape operation
        integer(int32)  :: ierr     !! Error code
        type(async_request),     pointer          :: internal_handle
        !! Handle to internal reshape structure
        type(c_ptr) :: true_aux
        class(dtfft_plan_t), pointer :: plan

        plan => effective_plan(self)
        PHASE_BEGIN("dtfft_reshape_start", COLOR_TEAL)
        request = dtfft_request_t(c_null_ptr)
        call plan%reshape_private(in, out, reshape_type, aux, EXEC_NONBLOCKING, ierr, true_aux)
        if( ierr == DTFFT_SUCCESS ) then
            allocate(internal_handle)
            internal_handle%request_type = reshape_type%val
            internal_handle%is_started = .true.
            internal_handle%in = in
            internal_handle%out = out
            internal_handle%aux = true_aux
            request%val = c_loc(internal_handle)
        endif
        if ( present( error_code ) ) error_code = ierr
        PHASE_END("dtfft_reshape_start")
    end function reshape_start_ptr

    subroutine reshape_end(self, request, error_code)
    !! Ends an asynchronous reshape operation
        class(dtfft_plan_t), target,        intent(inout) :: self
        !! Abstract plan
        type(dtfft_request_t),      intent(inout) :: request
        !! Asynchronous handle describing started reshape operation
        integer(int32),   optional, intent(out)   :: error_code
        !! Optional error code returned to user
        type(async_request),    pointer           :: internal_handle
        !! Handle to internal reshape structure
        integer(int32)  :: ierr    !! Error code

        class(dtfft_plan_t), pointer :: plan

        plan => effective_plan(self)
        ierr = DTFFT_SUCCESS
        CHECK_REQUEST(request, internal_handle, dtfft_reshape_t, is_valid_reshape_type)
        PHASE_BEGIN("dtfft_reshape_end", COLOR_SIENNA)
        call plan%rplan%execute_end(internal_handle%in, internal_handle%out, internal_handle%request_type, internal_handle%aux, ierr)
        PHASE_END("dtfft_reshape_end")
        CHECK_ERROR_AND_RETURN
        deallocate(internal_handle)
        request = dtfft_request_t(c_null_ptr)
        if ( present( error_code ) ) error_code = DTFFT_SUCCESS
    end subroutine reshape_end

    subroutine reshape_private(self, in, out, reshape_type, aux, exec_type, error_code, true_aux)
    !! Performs reshape from `bricks` to `pencils` layout or vice versa using type(c_ptr) pointers instead of buffers
        class(dtfft_plan_t),        intent(inout) :: self
        !! Abstract plan
        type(c_ptr),                intent(in)    :: in
        !! Incoming pointer. Note that values of this pointer
        !! will be modified in GPU build
        type(c_ptr),                intent(in)    :: out
        !! Resulting pointer
        type(dtfft_reshape_t),      intent(in)    :: reshape_type
        !! Type of reshape.
        type(c_ptr),                intent(in)    :: aux
        !! Auxiliary buffer. Not optional. If not required, c_null_ptr must be passed.
        !! Size of buffer must be greater than value
        !! returned by `alloc_size` parameter of [[dtfft_plan_t(type):get_local_sizes]] subroutine
        type(async_exec_t),         intent(in)    :: exec_type
        !! Type of asynchronous execution.
        integer(int32),   optional, intent(out)   :: error_code
        !! Optional error code returned to user
        type(c_ptr),      optional, intent(out)   :: true_aux
        integer(int32)  :: ierr    !! Error code
        type(c_ptr)   :: aux1, aux2

        ierr = DTFFT_SUCCESS
#ifdef ENABLE_INPUT_CHECK
        if ( .not. self%is_created )                                                                &
            ierr = DTFFT_ERROR_PLAN_NOT_CREATED
        CHECK_ERROR_AND_RETURN
        if ( .not.is_valid_reshape_type(reshape_type) )                                             &
            ierr = DTFFT_ERROR_INVALID_RESHAPE_TYPE
        CHECK_ERROR_AND_RETURN
        if ( is_same_ptr(in, out) )                                                                 &
            ierr = DTFFT_ERROR_INPLACE_RESHAPE
        CHECK_ERROR_AND_RETURN
        if ( .not. self%is_reshape_enabled )                                                        &
            ierr = DTFFT_ERROR_RESHAPE_NOT_SUPPORTED
        CHECK_ERROR_AND_RETURN
        if ( is_same_ptr(in, aux) .or. is_same_ptr(out, aux) )                                      &
            ierr = DTFFT_ERROR_INVALID_AUX
        CHECK_ERROR_AND_RETURN
# ifdef DTFFT_WITH_CUDA
        if ( self%platform == DTFFT_PLATFORM_CUDA  ) then
            ierr = check_device_pointers(in, out, self%plan%get_backend(), aux)
            CHECK_ERROR_AND_RETURN
        endif
# endif
#endif

        call self%check_aux(aux, CHECK_AUX_CALLED_BY_RESHAPE, aux1, aux2)
        call self%rplan%execute(in, out, reshape_type%val, exec_type, aux1, ierr)
#ifdef ENABLE_INPUT_CHECK
        CHECK_ERROR_AND_RETURN
#endif
        if ( present( error_code ) ) error_code = DTFFT_SUCCESS
        if ( present( true_aux ) ) true_aux = aux1
    end subroutine reshape_private

    subroutine transpose(self, in, out, transpose_type, aux, error_code)
    !! Performs single transposition
    !!
    !! @note
    !! Buffers `in` and `out` cannot be the same
    !! @endnote
        class(dtfft_plan_t),        intent(inout) :: self
        !! Abstract plan
        type(*),  target,           intent(inout) :: in(..)
        !! Incoming buffer of any rank and kind. Note that this buffer
        !! will be modified in GPU build
        type(*),  target,           intent(inout) :: out(..)
        !! Resulting buffer of any rank and kind
        type(dtfft_transpose_t),    intent(in)    :: transpose_type
        !! Type of transposition.
        type(*),  target, optional, intent(inout) :: aux(..)
        !! Optional auxiliary buffer.
        !! If provided, size of buffer must be at least the value
        !! returned by `alloc_size` parameter of [[dtfft_plan_t(type):get_local_sizes]] subroutine
        integer(int32),   optional, intent(out)   :: error_code
        !! Optional error code returned to user
        type(c_ptr)     :: aux_ptr

        OPTVAL_(aux_ptr, c_null_ptr, aux, c_loc(aux))
        call self%transpose_ptr(c_loc(in), c_loc(out), transpose_type, aux_ptr, error_code)
    end subroutine transpose

    subroutine transpose_ptr(self, in, out, transpose_type, aux, error_code)
    !! Performs single transposition using type(c_ptr) pointers instead of buffers
    !!
    !! @note
    !! Buffers `in` and `out` cannot be the same
    !! @endnote
        class(dtfft_plan_t), target,        intent(inout) :: self
        !! Abstract plan
        type(c_ptr),                intent(in)    :: in
        !! Incoming pointer. Note that values of this pointer
        !! will be modified in GPU build
        type(c_ptr),                intent(in)    :: out
        !! Resulting pointer
        type(dtfft_transpose_t),    intent(in)    :: transpose_type
        !! Type of transposition.
        type(c_ptr),                intent(in)    :: aux
        !! Auxiliary buffer. Not optional. If not required, c_null_ptr must be passed.
        !! Size of buffer must be greater than value
        !! returned by `alloc_size` parameter of [[dtfft_plan_t(type):get_local_sizes]] subroutine
        integer(int32),   optional, intent(out)   :: error_code
        !! Optional error code returned to user
        class(dtfft_plan_t), pointer :: plan

        plan => effective_plan(self)
        PHASE_BEGIN("dtfft_transpose", COLOR_TRANSPOSE)
        call plan%transpose_private(in, out, aux, transpose_type, EXEC_BLOCKING, error_code)
        PHASE_END("dtfft_transpose")
    end subroutine transpose_ptr

    function transpose_start(self, in, out, transpose_type, aux, error_code) result(request)
    !! Starts an asynchronous transpose operation
    !!
    !! @note
    !! Buffers `in` and `out` cannot be the same
    !! @endnote
        class(dtfft_plan_t),        intent(inout) :: self
        !! Abstract plan
        type(*),  target,           intent(inout) :: in(..)
        !! Incoming buffer of any rank and kind. Note that this buffer
        !! will be modified in GPU build
        type(*),  target,           intent(inout) :: out(..)
        !! Resulting buffer of any rank and kind
        type(dtfft_transpose_t),    intent(in)    :: transpose_type
        !! Type of transposition.
        type(*),  target, optional, intent(inout) :: aux(..)
        !! Optional auxiliary buffer.
        !! Size of buffer must be greater than value
        !! returned by `alloc_size` parameter of [[dtfft_plan_t(type):get_local_sizes]] subroutine
        integer(int32),   optional, intent(out)   :: error_code
        !! Optional error code returned to user
        type(dtfft_request_t)                     :: request
        !! Asynchronous handle describing started transpose operation
        type(c_ptr)     :: aux_ptr

        OPTVAL_(aux_ptr, c_null_ptr, aux, c_loc(aux))
        request = self%transpose_start_ptr(c_loc(in), c_loc(out), transpose_type, aux_ptr, error_code)
    end function transpose_start

    function transpose_start_ptr(self, in, out, transpose_type, aux, error_code) result(request)
    !! Starts an asynchronous transpose operation using type(c_ptr) pointers instead of buffers
    !!
    !! @note
    !! Buffers `in` and `out` cannot be the same
    !! @endnote
        class(dtfft_plan_t), target,        intent(inout) :: self
        !! Abstract plan
        type(c_ptr),                intent(in)    :: in
        !! Incoming pointer. Note that values of this pointer
        !! will be modified in GPU build
        type(c_ptr),                intent(in)    :: out
        !! Resulting pointer
        type(dtfft_transpose_t),    intent(in)    :: transpose_type
        !! Type of transposition.
        type(c_ptr),                intent(in)    :: aux
        !! Auxiliary buffer. Not optional. If not required, c_null_ptr must be passed.
        !! Size of buffer must be greater than value
        !! returned by `alloc_size` parameter of [[dtfft_plan_t(type):get_local_sizes]] subroutine
        integer(int32),   optional, intent(out)   :: error_code
        !! Optional error code returned to user
        type(dtfft_request_t)                     :: request
        !! Asynchronous handle describing started transpose operation
        integer(int32)  :: ierr     !! Error code
        type(async_request),     pointer      :: internal_handle
        !! Handle to internal transpose structure

        class(dtfft_plan_t), pointer :: plan

        plan => effective_plan(self)
        PHASE_BEGIN("dtfft_transpose_start", COLOR_TRANSPOSE)
        request = dtfft_request_t(c_null_ptr)
        call plan%transpose_private(in, out, aux, transpose_type, EXEC_NONBLOCKING, ierr)
        if( ierr == DTFFT_SUCCESS ) then
            allocate(internal_handle)
            internal_handle%request_type = transpose_type%val
            internal_handle%is_started = .true.
            internal_handle%in = in
            internal_handle%out = out
            internal_handle%aux = c_null_ptr
            request%val = c_loc(internal_handle)
        endif
        if ( present( error_code ) ) error_code = ierr
        PHASE_END("dtfft_transpose_start")
    end function transpose_start_ptr

    subroutine transpose_end(self, request, error_code)
    !! Ends previously started transposition
        class(dtfft_plan_t), target,        intent(inout) :: self
        !! Abstract plan
        type(dtfft_request_t),      intent(inout) :: request
        !! Handle obtained from [[dtfft_plan_t(type):transpose_start]] or [[dtfft_plan_t(type):transpose_start_ptr]]
        integer(int32),   optional, intent(out)   :: error_code
        !! Optional error code returned to user
        type(async_request),    pointer       :: internal_handle
        !! Handle to internal transpose structure
        integer(int32)  :: ierr    !! Error code

        class(dtfft_plan_t), pointer :: plan

        plan => effective_plan(self)
        ierr = DTFFT_SUCCESS
        CHECK_REQUEST(request, internal_handle, dtfft_transpose_t, is_valid_transpose_type)

        PHASE_BEGIN("dtfft_transpose_end", COLOR_TRANSPOSE)
        call plan%plan%execute_end(internal_handle%in, internal_handle%out, internal_handle%request_type, internal_handle%aux, ierr)
        PHASE_END("dtfft_transpose_end")
        CHECK_ERROR_AND_RETURN
        deallocate(internal_handle)
        request = dtfft_request_t(c_null_ptr)
        if ( present( error_code ) ) error_code = DTFFT_SUCCESS
    end subroutine transpose_end

    subroutine transpose_private(self, in, out, aux, transpose_type, exec_type, error_code)
    !! Performs single transposition using type(c_ptr) pointers instead of buffers
    !!
    !! @note
    !! Buffers `in` and `out` cannot be the same
    !! @endnote
        class(dtfft_plan_t),        intent(inout) :: self
        !! Abstract plan
        type(c_ptr),                intent(in)    :: in
        !! Incoming pointer. Note that values of this pointer
        !! will be modified in GPU build
        type(c_ptr),                intent(in)    :: out
        !! Resulting pointer
        type(c_ptr),                intent(in)    :: aux
        !! Auxiliary buffer. Not optional. If not required, c_null_ptr must be passed.
        !! Size of buffer must be greater than value
        !! returned by `alloc_size` parameter of [[dtfft_plan_t(type):get_local_sizes]] subroutine
        type(dtfft_transpose_t),    intent(in)    :: transpose_type
        !! Type of transposition.
        type(async_exec_t),         intent(in)    :: exec_type
        !! Type of asynchronous execution.
        integer(int32),   optional, intent(out)   :: error_code
        !! Optional error code returned to user
        integer(int32)  :: ierr    !! Error code
        type(c_ptr) :: aux1, aux2

        ierr = DTFFT_SUCCESS
#ifdef ENABLE_INPUT_CHECK
        if ( .not. self%is_created ) ierr = DTFFT_ERROR_PLAN_NOT_CREATED
        CHECK_ERROR_AND_RETURN
        if ( .not.is_valid_transpose_type(transpose_type)                                           &
             .or. ( self%ndims == 2 .and. abs(transpose_type%val) > 1 )                             &
             .or. (abs(transpose_type%val) == DTFFT_TRANSPOSE_X_TO_Z%val .and..not.self%is_z_slab)) &
            ierr = DTFFT_ERROR_INVALID_TRANSPOSE_TYPE
        CHECK_ERROR_AND_RETURN
        if ( is_same_ptr(in, out) )                                                                 &
            ierr = DTFFT_ERROR_INPLACE_TRANSPOSE
        CHECK_ERROR_AND_RETURN
        if ( is_same_ptr(in, aux) .or. is_same_ptr(out, aux) )                                      &
            ierr = DTFFT_ERROR_INVALID_AUX
        CHECK_ERROR_AND_RETURN
# ifdef DTFFT_WITH_CUDA
        if ( self%platform == DTFFT_PLATFORM_CUDA  ) then
            ierr = check_device_pointers(in, out, self%plan%get_backend(), aux)
            CHECK_ERROR_AND_RETURN
        endif
# endif
#endif
        call self%check_aux(aux, CHECK_AUX_CALLED_BY_TRANSPOSE, aux1, aux2)
        call self%plan%execute(in, out, transpose_type%val, exec_type, aux1, ierr)
        CHECK_ERROR_AND_RETURN
        if ( present( error_code ) ) error_code = DTFFT_SUCCESS
    end subroutine transpose_private

    subroutine execute(self, in, out, execute_type, aux, error_code)
    !! Executes plan
        class(dtfft_plan_t),        intent(inout) :: self
        !! Abstract plan
        type(*),  target,           intent(inout) :: in(..)
        !! Incoming buffer of any rank and kind
        type(*),  target,           intent(inout) :: out(..)
        !! Resulting buffer of any rank and kind
        type(dtfft_execute_t),      intent(in)    :: execute_type
        !! Type of execution.
        type(*),  target, optional, intent(inout) :: aux(..)
        !! Optional auxiliary buffer.
        !! If provided, size of buffer must be at least the value
        !! returned by [[dtfft_plan_t(type):get_aux_size]] function
        integer(int32),   optional, intent(out)   :: error_code
        !! Optional error code returned to user
        type(c_ptr)     :: aux_ptr

        OPTVAL_(aux_ptr, c_null_ptr, aux, c_loc(aux))
        call self%execute_ptr(c_loc(in), c_loc(out), execute_type, aux_ptr, error_code)
    end subroutine execute

    subroutine execute_ptr(self, in, out, execute_type, aux, error_code)
    !! Executes plan using type(c_ptr) pointers instead of buffers
        class(dtfft_plan_t),        intent(inout) :: self
        !! Abstract plan
        type(c_ptr),                intent(in)    :: in
        !! Incoming pointer. Note that values of this pointer
        !! will be modified in GPU build
        type(c_ptr),                intent(in)    :: out
        !! Resulting pointer
        type(dtfft_execute_t),      intent(in)    :: execute_type
        !! Type of execution.
        type(c_ptr),                intent(in)    :: aux
        !! Auxiliary buffer. Not optional. If not required, c_null_ptr must be passed.
        !! Size of buffer must be greater than value
        !! returned by `alloc_size` parameter of [[dtfft_plan_t(type):get_local_sizes]] subroutine
        integer(int32),   optional, intent(out)   :: error_code
        !! Optional error code returned to user
        integer(int32)  :: ierr     !! Error code
        logical         :: inplace  !! Inplace execution flag
        type(c_ptr)                             :: aux1, aux2
        class(dtfft_plan_t), pointer :: plan

        plan => effective_plan(self)

        inplace = is_same_ptr(in, out)
        ierr = DTFFT_SUCCESS
#ifdef ENABLE_INPUT_CHECK
        if ( .not. plan%is_created )                                                    &
            ierr = DTFFT_ERROR_PLAN_NOT_CREATED
        CHECK_ERROR_AND_RETURN
        if ( .not.is_valid_execute_type(execute_type) )                                 &
            ierr = DTFFT_ERROR_INVALID_EXECUTE_TYPE
        CHECK_ERROR_AND_RETURN
#endif
        if ( plan%is_transpose_plan ) then
            select type( plan )
            class is ( dtfft_plan_r2c_t )
                ierr = DTFFT_ERROR_R2C_EXECUTE_CALLED
            class is (dtfft_plan_mixed_t)
                if (any(plan%transforms == DTFFT_TRANSFORM_R2C)) ierr = DTFFT_ERROR_R2C_EXECUTE_CALLED
            endselect
            CHECK_ERROR_AND_RETURN
        endif
#ifdef ENABLE_INPUT_CHECK
        if ( plan%is_transpose_plan .and. inplace .and.                                 &
            (plan%ndims == 2 .or. plan%is_y_slab                                        &
            .or. (plan%is_reshape_enabled .and.  .not.plan%is_final_reshape_enabled)))  &
        ierr = DTFFT_ERROR_INPLACE_TRANSPOSE
        CHECK_ERROR_AND_RETURN
        if ( is_same_ptr(in, aux) .or. is_same_ptr(out, aux) )                          &
            ierr = DTFFT_ERROR_INVALID_AUX
        CHECK_ERROR_AND_RETURN
        if ( plan%plan%get_async_active() )                                             &
            ierr = DTFFT_ERROR_TRANSPOSE_ACTIVE
        CHECK_ERROR_AND_RETURN
        if ( plan%is_reshape_enabled ) then
            if ( plan%rplan%get_async_active() )                                        &
                ierr = DTFFT_ERROR_RESHAPE_ACTIVE
            CHECK_ERROR_AND_RETURN
        endif
# ifdef DTFFT_WITH_CUDA
        if ( plan%platform == DTFFT_PLATFORM_CUDA  ) then
            ierr = check_device_pointers(in, out, plan%plan%get_backend(), aux)
            CHECK_ERROR_AND_RETURN
        endif
# endif
#endif

        PHASE_BEGIN("dtfft_execute", COLOR_EXECUTE)
        call plan%check_aux(aux, CHECK_AUX_CALLED_BY_EXECUTE, aux1, aux2)
        call plan%execute_private(in, out, execute_type, aux1, inplace, aux2)
        PHASE_END("dtfft_execute")
        if ( present( error_code ) ) error_code = DTFFT_SUCCESS
    end subroutine execute_ptr

    subroutine execute_private(self, in, out, execute_type, aux, inplace, aux2)
    !! Executes plan with specified auxiliary buffer
        class(dtfft_plan_t),        intent(inout) :: self
        !! Abstract plan
        type(c_ptr),                intent(in)    :: in
        !! Source pointer
        type(c_ptr),                intent(in)    :: out
        !! Target pointer
        type(dtfft_execute_t),      intent(in)    :: execute_type
        !! Type of execution.
        type(c_ptr),                intent(in)    :: aux
        !! Auxiliary pointer.
        logical,                    intent(in)    :: inplace
        !! Inplace execution flag
        type(c_ptr),                intent(in)    :: aux2
        !! Second Auxiliary pointer.
        select type ( self )
        class is ( dtfft_plan_mixed_t )
            if ( any(self%transforms(2:) == DTFFT_TRANSFORM_R2C) ) then
                call self%execute_mixed_r2c(in, out, execute_type, aux, aux2)
                return
            endif
        end select
        if ( self%ndims == 2 .or. self%is_y_slab ) then
            if ( self%is_reshape_enabled ) then
                call self%execute_2d_reshape(in, out, execute_type, aux, aux2)
            else
                call self%execute_2d(in, out, execute_type, aux, aux2)
            endif
        else if ( self%is_z_slab ) then
            if ( self%is_reshape_enabled ) then
                call self%execute_z_slab_reshape(in, out, execute_type, aux, aux2)
            else
                call self%execute_z_slab(in, out, execute_type, aux, inplace, aux2)
            endif
        else
            if ( self%is_reshape_enabled ) then
                call self%execute_generic_reshape(in, out, execute_type, aux, aux2)
            else
                call self%execute_generic(in, out, execute_type, aux, aux2)
            endif
        endif
    end subroutine execute_private

    subroutine execute_output_fft(self, axis, in, out, sign, aux)
    !! Use the existing FFT workspace for the planar side of the final mixed R2R.
        class(dtfft_plan_t), intent(inout) :: self
        integer,             intent(in)    :: axis
        type(c_ptr),         intent(in)    :: in, out, aux
        integer(int8),       intent(in)    :: sign
        type(dtfft_stream_t) :: stream

        select type ( self )
        class is ( dtfft_plan_mixed_t )
            if ( allocated(self%p2c) ) then
#ifdef DTFFT_WITH_CUDA
                stream = self%stream
#else
                stream = NULL_STREAM
#endif
                if ( sign == FFT_FORWARD ) then
                    call self%fft(axis)%fft%execute(in, aux, sign)
                    call self%p2c%execute(aux, out, stream)
                else
                    call self%c2p%execute(in, aux, stream)
                    call self%fft(axis)%fft%execute(aux, out, sign)
                endif
                return
            endif
        end select
        call self%fft(self%fft_mapping(axis))%fft%execute(in, out, sign)
    end subroutine execute_output_fft

    subroutine execute_mixed_r2c(self, in, out, execute_type, aux, aux2)
    !! Executes R2C on Y or Z out of place. The preceding X transform is R2R and can run in place.
        class(dtfft_plan_mixed_t),  intent(inout) :: self
        type(c_ptr),                intent(in)    :: in, out
        type(dtfft_execute_t),      intent(in)    :: execute_type
        type(c_ptr),                intent(in)    :: aux, aux2
        type(c_ptr) :: pencil_in, pencil_out, input

        ! Forward FFTs write to pencil_out and transposes write to pencil_in.
        ! A final pencil-to-bricks reshape needs the spectrum in aux.
        pencil_in = aux
        pencil_out = out
        if ( self%is_final_reshape_enabled ) then
            pencil_in = out
            pencil_out = aux
        endif

        input = in
        if ( execute_type == DTFFT_EXECUTE_FORWARD ) then
            if ( self%is_reshape_enabled ) then
                call self%rplan%execute(in, aux, DTFFT_RESHAPE_X_BRICKS_TO_PENCILS%val, EXEC_BLOCKING, aux2)
                input = aux
            endif
            call self%fft(1)%fft%execute(input, pencil_out, FFT_FORWARD)
            if ( self%is_z_slab ) then
                call self%plan%execute(pencil_out, pencil_in, DTFFT_TRANSPOSE_X_TO_Z%val, EXEC_BLOCKING, aux2)
                call self%execute_output_fft(3, pencil_in, pencil_out, FFT_FORWARD, aux)
            else
                call self%plan%execute(pencil_out, pencil_in, DTFFT_TRANSPOSE_X_TO_Y%val, EXEC_BLOCKING, aux2)
                if ( self%ndims == 3 .and. .not. self%is_y_slab ) then
                    call self%fft(2)%fft%execute(pencil_in, pencil_out, FFT_FORWARD)
                    call self%plan%execute(pencil_out, pencil_in, DTFFT_TRANSPOSE_Y_TO_Z%val, EXEC_BLOCKING, aux2)
                    call self%execute_output_fft(3, pencil_in, pencil_out, FFT_FORWARD, aux)
                else
                    call self%execute_output_fft(2, pencil_in, pencil_out, FFT_FORWARD, aux)
                endif
            endif
            if ( self%is_final_reshape_enabled ) then
                call self%rplan%execute(pencil_out, out, DTFFT_RESHAPE_Z_PENCILS_TO_BRICKS%val, EXEC_BLOCKING, aux2)
            endif
        else
            if ( self%is_final_reshape_enabled ) then
                call self%rplan%execute(in, aux, DTFFT_RESHAPE_Z_BRICKS_TO_PENCILS%val, EXEC_BLOCKING, aux2)
                input = aux
            endif
            if ( self%is_z_slab ) then
                call self%execute_output_fft(3, input, pencil_in, FFT_BACKWARD, aux)
                call self%plan%execute(pencil_in, pencil_out, DTFFT_TRANSPOSE_Z_TO_X%val, EXEC_BLOCKING, aux2)
            else
                if ( self%ndims == 3 .and. .not. self%is_y_slab ) then
                    call self%execute_output_fft(3, input, pencil_in, FFT_BACKWARD, aux)
                    call self%plan%execute(pencil_in, pencil_out, DTFFT_TRANSPOSE_Z_TO_Y%val, EXEC_BLOCKING, aux2)
                    call self%fft(2)%fft%execute(pencil_out, pencil_in, FFT_BACKWARD)
                else
                    call self%execute_output_fft(2, input, pencil_in, FFT_BACKWARD, aux)
                endif
                call self%plan%execute(pencil_in, pencil_out, DTFFT_TRANSPOSE_Y_TO_X%val, EXEC_BLOCKING, aux2)
            endif
            if ( self%is_reshape_enabled ) then
                call self%fft(1)%fft%execute(pencil_out, aux, FFT_BACKWARD)
                call self%rplan%execute(aux, out, DTFFT_RESHAPE_X_PENCILS_TO_BRICKS%val, EXEC_BLOCKING, aux2)
            else
                call self%fft(1)%fft%execute(pencil_out, out, FFT_BACKWARD)
            endif
        endif
    end subroutine execute_mixed_r2c

    subroutine execute_2d(self, in, out, execute_type, aux, aux2)
    !! Executes plan with specified auxiliary buffer
        class(dtfft_plan_t),        intent(inout) :: self
        !! Abstract plan
        type(c_ptr),                intent(in)    :: in
        !! Source pointer
        type(c_ptr),                intent(in)    :: out
        !! Target pointer
        type(dtfft_execute_t),      intent(in)    :: execute_type
        !! Type of execution.
        type(c_ptr),                intent(in)    :: aux
        !! Auxiliary pointer.
        type(c_ptr),                intent(in)    :: aux2
        !! Second Auxiliary pointer.

        if ( self%is_transpose_plan ) then
            if ( execute_type == DTFFT_EXECUTE_FORWARD ) then
                ! call self%pencils(1)%output("X aligned", in)
                call self%plan%execute(in, out, DTFFT_TRANSPOSE_X_TO_Y%val, EXEC_BLOCKING, aux)
                ! call self%pencils(2)%output("Y aligned", out)
            else
                call self%plan%execute(in, out, DTFFT_TRANSPOSE_Y_TO_X%val, EXEC_BLOCKING, aux)
                ! call self%pencils(1)%output("X BACK aligned", out)
            endif
            return
        endif

        if ( execute_type == DTFFT_EXECUTE_FORWARD ) then
            call self%fft(1)%fft%execute(in, aux, FFT_FORWARD)
            call self%plan%execute(aux, out, DTFFT_TRANSPOSE_X_TO_Y%val, EXEC_BLOCKING, aux2)
            call self%execute_output_fft(2, out, out, FFT_FORWARD, aux)
        else
            call self%execute_output_fft(2, in, in, FFT_BACKWARD, aux)
            call self%plan%execute(in, aux, DTFFT_TRANSPOSE_Y_TO_X%val, EXEC_BLOCKING, aux2)
            call self%fft(1)%fft%execute(aux, out, FFT_BACKWARD)
        endif
    end subroutine execute_2d

    subroutine execute_2d_reshape(self, in, out, execute_type, aux, aux2)
        !! Executes plan with specified auxiliary buffer
        class(dtfft_plan_t),        intent(inout) :: self
        !! Abstract plan
        type(c_ptr),                intent(in)    :: in
        !! Source pointer
        type(c_ptr),                intent(in)    :: out
        !! Target pointer
        type(dtfft_execute_t),      intent(in)    :: execute_type
        !! Type of execution.
        type(c_ptr),                intent(in)    :: aux
        !! Auxiliary pointer.
        type(c_ptr),                intent(in)    :: aux2
        !! Second Auxiliary pointer.

        if ( self%is_transpose_plan ) then
            if ( execute_type == DTFFT_EXECUTE_FORWARD ) then
                call self%rplan%execute(in, aux, DTFFT_RESHAPE_X_BRICKS_TO_PENCILS%val, EXEC_BLOCKING, aux2)
                if ( self%is_final_reshape_enabled ) then
                    call self% plan%execute(aux, in, DTFFT_TRANSPOSE_X_TO_Y%val, EXEC_BLOCKING, aux2)
                    call self%rplan%execute(in, out, DTFFT_RESHAPE_Z_PENCILS_TO_BRICKS%val, EXEC_BLOCKING, aux2)
                else
                    call self% plan%execute(aux, out, DTFFT_TRANSPOSE_X_TO_Y%val, EXEC_BLOCKING, aux2)
                endif
            else
                if ( self%is_final_reshape_enabled ) then
                    call self%rplan%execute(in, out, DTFFT_RESHAPE_Z_BRICKS_TO_PENCILS%val, EXEC_BLOCKING, aux2)
                    call self% plan%execute(out, aux, DTFFT_TRANSPOSE_Y_TO_X%val, EXEC_BLOCKING, aux2)
                else
                    call self% plan%execute(in, aux, DTFFT_TRANSPOSE_Y_TO_X%val, EXEC_BLOCKING, aux2)
                endif
                call self%rplan%execute(aux, out, DTFFT_RESHAPE_X_PENCILS_TO_BRICKS%val, EXEC_BLOCKING, aux2)
            endif
            return
        endif

        if ( execute_type == DTFFT_EXECUTE_FORWARD ) then
            call self%rplan%execute(in, aux, DTFFT_RESHAPE_X_BRICKS_TO_PENCILS%val, EXEC_BLOCKING, aux2)
            call self%fft(1)%fft%execute(aux, out, FFT_FORWARD)
            call self% plan%execute(out, aux, DTFFT_TRANSPOSE_X_TO_Y%val, EXEC_BLOCKING, aux2)
            if ( self%is_final_reshape_enabled ) then
                call self%fft(self%fft_mapping(2))%fft%execute(aux, aux, FFT_FORWARD)
                call self%rplan%execute(aux, out, DTFFT_RESHAPE_Z_PENCILS_TO_BRICKS%val, EXEC_BLOCKING, aux2)
            else
                call self%execute_output_fft(2, aux, out, FFT_FORWARD, aux)
            endif
        else
            if ( self%is_final_reshape_enabled ) then
                call self%rplan%execute(in, aux, DTFFT_RESHAPE_Z_BRICKS_TO_PENCILS%val, EXEC_BLOCKING, aux2)
                call self%fft(self%fft_mapping(2))%fft%execute(aux, aux, FFT_BACKWARD)
            else
                call self%execute_output_fft(2, in, aux, FFT_BACKWARD, aux)
            endif
            call self% plan%execute(aux, in, DTFFT_TRANSPOSE_Y_TO_X%val, EXEC_BLOCKING, aux2)
            call self%fft(1)%fft%execute(in, aux, FFT_BACKWARD)
            call self%rplan%execute(aux, out, DTFFT_RESHAPE_X_PENCILS_TO_BRICKS%val, EXEC_BLOCKING, aux2)
        endif
    end subroutine execute_2d_reshape

    subroutine execute_z_slab(self, in, out, execute_type, aux, inplace, aux2)
    !! Executes plan with specified auxiliary buffer
        class(dtfft_plan_t),        intent(inout) :: self
        !! Abstract plan
        type(c_ptr),                intent(in)    :: in
        !! Source pointer
        type(c_ptr),                intent(in)    :: out
        !! Target pointer
        type(dtfft_execute_t),      intent(in)    :: execute_type
        !! Type of execution.
        type(c_ptr),                intent(in)    :: aux
        !! Auxiliary pointer.
        logical,                    intent(in)    :: inplace
        !! Inplace execution flag
        type(c_ptr),                intent(in)    :: aux2
        !! Second Auxiliary pointer.

        if ( self%is_transpose_plan ) then
            if ( inplace ) then
                call self%execute_generic(in, out, execute_type, aux, aux2)
                return
            endif
            if ( execute_type == DTFFT_EXECUTE_FORWARD ) then
                ! call self%pencils(1)%output("X align", in)
                call self%plan%execute(in, out, DTFFT_TRANSPOSE_X_TO_Z%val, EXEC_BLOCKING, aux)
                ! call self%pencils(3)%output("Z align", out)
            else
                call self%plan%execute(in, out, DTFFT_TRANSPOSE_Z_TO_X%val, EXEC_BLOCKING, aux)
                ! call self%pencils(1)%output("BACK X align", out)
            endif
            return
        endif

        if ( execute_type == DTFFT_EXECUTE_FORWARD ) then
            call self%fft(1)%fft%execute(in, aux, FFT_FORWARD)
            call self%plan%execute(aux, out, DTFFT_TRANSPOSE_X_TO_Z%val, EXEC_BLOCKING, aux2)
            call self%execute_output_fft(3, out, out, FFT_FORWARD, aux)
        else
            call self%execute_output_fft(3, in, in, FFT_BACKWARD, aux)
            call self%plan%execute(in, aux, DTFFT_TRANSPOSE_Z_TO_X%val, EXEC_BLOCKING, aux2)
            call self%fft(1)%fft%execute(aux, out, FFT_BACKWARD)
        endif
    end subroutine execute_z_slab

    subroutine execute_z_slab_reshape(self, in, out, execute_type, aux, aux2)
    !! Executes plan with specified auxiliary buffer
        class(dtfft_plan_t),        intent(inout) :: self
        !! Abstract plan
        type(c_ptr),                intent(in)    :: in
        !! Source pointer
        type(c_ptr),                intent(in)    :: out
        !! Target pointer
        type(dtfft_execute_t),      intent(in)    :: execute_type
        !! Type of execution.
        type(c_ptr),                intent(in)    :: aux
        !! Auxiliary pointer.
        type(c_ptr),                intent(in)    :: aux2
        !! Second Auxiliary pointer.

        if ( self%is_transpose_plan ) then
            if ( execute_type == DTFFT_EXECUTE_FORWARD ) then
                call self%rplan%execute(in, aux, DTFFT_RESHAPE_X_BRICKS_TO_PENCILS%val, EXEC_BLOCKING, aux2)
                call self% plan%execute(aux, out, DTFFT_TRANSPOSE_X_TO_Z%val, EXEC_BLOCKING, aux2)
            else
                call self% plan%execute(in, aux, DTFFT_TRANSPOSE_Z_TO_X%val, EXEC_BLOCKING, aux2)
                call self%rplan%execute(aux, out, DTFFT_RESHAPE_X_PENCILS_TO_BRICKS%val, EXEC_BLOCKING, aux2)
            endif
            return
        endif

        if ( execute_type == DTFFT_EXECUTE_FORWARD ) then
            call self%rplan%execute(in, aux, DTFFT_RESHAPE_X_BRICKS_TO_PENCILS%val, EXEC_BLOCKING, aux2)
            call self%fft(1)%fft%execute(aux, in, FFT_FORWARD)
            call self%plan%execute(in, aux, DTFFT_TRANSPOSE_X_TO_Z%val, EXEC_BLOCKING, aux2)
            call self%execute_output_fft(3, aux, out, FFT_FORWARD, aux)
        else
            call self%execute_output_fft(3, in, aux, FFT_BACKWARD, aux)
            call self%plan%execute(aux, in, DTFFT_TRANSPOSE_Z_TO_X%val, EXEC_BLOCKING, aux2)
            call self%fft(1)%fft%execute(in, aux, FFT_BACKWARD)
            call self%rplan%execute(aux, out, DTFFT_RESHAPE_X_PENCILS_TO_BRICKS%val, EXEC_BLOCKING, aux2)
        endif
    end subroutine execute_z_slab_reshape

    subroutine execute_generic(self, in, out, execute_type, aux, aux2)
    !! Executes plan with specified auxiliary buffer
        class(dtfft_plan_t),        intent(inout) :: self
        !! Abstract plan
        type(c_ptr),                intent(in)    :: in
        !! Source pointer
        type(c_ptr),                intent(in)    :: out
        !! Target pointer
        type(dtfft_execute_t),      intent(in)    :: execute_type
        !! Type of execution.
        type(c_ptr),                intent(in)    :: aux
        !! Auxiliary pointer.
        type(c_ptr),                intent(in)    :: aux2
        !! Second Auxiliary pointer.

        if ( self%is_transpose_plan ) then
            if ( execute_type == DTFFT_EXECUTE_FORWARD ) then
                ! call self%pencils(1)%output("X aling", in)
                call self%plan%execute(in, aux, DTFFT_TRANSPOSE_X_TO_Y%val, EXEC_BLOCKING, aux2)
                ! call self%pencils(2)%output("Y aling", aux)
                call self%plan%execute(aux, out, DTFFT_TRANSPOSE_Y_TO_Z%val, EXEC_BLOCKING, aux2)
                ! call self%pencils(3)%output("Z aling", out)
            else
                call self%plan%execute(in, aux, DTFFT_TRANSPOSE_Z_TO_Y%val, EXEC_BLOCKING, aux2)
                ! call self%pencils(2)%output("BACK Y aling", aux)
                call self%plan%execute(aux, out, DTFFT_TRANSPOSE_Y_TO_X%val, EXEC_BLOCKING, aux2)
                ! call self%pencils(1)%output("BACK X aling", out)
            endif
            return
        endif

        if ( execute_type == DTFFT_EXECUTE_FORWARD ) then
            call self%fft(1)%fft%execute(in, aux, FFT_FORWARD)
            call self%plan%execute(aux, out, DTFFT_TRANSPOSE_X_TO_Y%val, EXEC_BLOCKING, aux2)
            call self%fft(self%fft_mapping(2))%fft%execute(out, out, FFT_FORWARD)
            call self%plan%execute(out, aux, DTFFT_TRANSPOSE_Y_TO_Z%val, EXEC_BLOCKING, aux2)
            call self%execute_output_fft(3, aux, out, FFT_FORWARD, aux)
        else
            call self%execute_output_fft(3, in, aux, FFT_BACKWARD, aux)
            call self%plan%execute(aux, in, DTFFT_TRANSPOSE_Z_TO_Y%val, EXEC_BLOCKING, aux2)
            call self%fft(self%fft_mapping(2))%fft%execute(in, in, FFT_BACKWARD)
            call self%plan%execute(in, aux, DTFFT_TRANSPOSE_Y_TO_X%val, EXEC_BLOCKING, aux2)
            call self%fft(1)%fft%execute(aux, out, FFT_BACKWARD)
        endif
    end subroutine execute_generic

    subroutine execute_generic_reshape(self, in, out, execute_type, aux, aux2)
    !! Executes plan with specified auxiliary buffer
        class(dtfft_plan_t),        intent(inout) :: self
        !! Abstract plan
        type(c_ptr),                intent(in)    :: in
        !! Source pointer
        type(c_ptr),                intent(in)    :: out
        !! Target pointer
        type(dtfft_execute_t),      intent(in)    :: execute_type
        !! Type of execution.
        type(c_ptr),                intent(in)    :: aux
        !! Auxiliary pointer.
        type(c_ptr),                intent(in)    :: aux2
        !! Second Auxiliary pointer.

        if ( self%is_transpose_plan ) then
            if ( execute_type == DTFFT_EXECUTE_FORWARD ) then
                call self%rplan%execute(in, aux, DTFFT_RESHAPE_X_BRICKS_TO_PENCILS%val, EXEC_BLOCKING, aux2)
                call self% plan%execute(aux, in, DTFFT_TRANSPOSE_X_TO_Y%val, EXEC_BLOCKING, aux2)
                if ( self%is_final_reshape_enabled ) then
                    call self% plan%execute(in, aux, DTFFT_TRANSPOSE_Y_TO_Z%val, EXEC_BLOCKING, aux2)
                    call self%rplan%execute(aux, out, DTFFT_RESHAPE_Z_PENCILS_TO_BRICKS%val, EXEC_BLOCKING, aux2)
                else
                    ! Should be ok, since DTFFT_ERROR_INPLACE_TRANSPOSE is checked earlier
                    call self% plan%execute(in, out, DTFFT_TRANSPOSE_Y_TO_Z%val, EXEC_BLOCKING, aux2)
                endif
            else
                if ( self%is_final_reshape_enabled ) then
                    call self%rplan%execute(in, aux, DTFFT_RESHAPE_Z_BRICKS_TO_PENCILS%val, EXEC_BLOCKING, aux2)
                    call self% plan%execute(aux, out, DTFFT_TRANSPOSE_Z_TO_Y%val, EXEC_BLOCKING, aux2)
                else
                    call self% plan%execute(in, out, DTFFT_TRANSPOSE_Z_TO_Y%val, EXEC_BLOCKING, aux2)
                endif
                call self% plan%execute(out, aux, DTFFT_TRANSPOSE_Y_TO_X%val, EXEC_BLOCKING, aux2)
                call self%rplan%execute(aux, out, DTFFT_RESHAPE_X_PENCILS_TO_BRICKS%val, EXEC_BLOCKING, aux2)
            endif
            return
        endif

        if ( execute_type == DTFFT_EXECUTE_FORWARD ) then
            call self%rplan%execute(in, aux, DTFFT_RESHAPE_X_BRICKS_TO_PENCILS%val, EXEC_BLOCKING, aux2)
            call self%fft(1)%fft%execute(aux, out, FFT_FORWARD)
            call self%plan%execute(out, aux, DTFFT_TRANSPOSE_X_TO_Y%val, EXEC_BLOCKING, aux2)
            call self%fft(self%fft_mapping(2))%fft%execute(aux, aux, FFT_FORWARD)
            call self%plan%execute(aux, out, DTFFT_TRANSPOSE_Y_TO_Z%val, EXEC_BLOCKING, aux2)
            if ( self%is_final_reshape_enabled ) then
                call self%fft(self%fft_mapping(3))%fft%execute(out, aux, FFT_FORWARD)
                call self%rplan%execute(aux, out, DTFFT_RESHAPE_Z_PENCILS_TO_BRICKS%val, EXEC_BLOCKING, aux2)
            else
                call self%execute_output_fft(3, out, out, FFT_FORWARD, aux)
            endif
        else
            if ( self%is_final_reshape_enabled ) then
                call self%rplan%execute(in, aux, DTFFT_RESHAPE_Z_BRICKS_TO_PENCILS%val, EXEC_BLOCKING, aux2)
                call self%fft(self%fft_mapping(3))%fft%execute(aux, in, FFT_BACKWARD)
            else
                call self%execute_output_fft(3, in, in, FFT_BACKWARD, aux)
            endif
            call self%plan%execute(in, aux, DTFFT_TRANSPOSE_Z_TO_Y%val, EXEC_BLOCKING, aux2)
            call self%fft(self%fft_mapping(2))%fft%execute(aux, aux, FFT_BACKWARD)
            call self%plan%execute(aux, in, DTFFT_TRANSPOSE_Y_TO_X%val, EXEC_BLOCKING, aux2)
            call self%fft(1)%fft%execute(in, aux, FFT_BACKWARD)
            call self%rplan%execute(aux, out, DTFFT_RESHAPE_X_PENCILS_TO_BRICKS%val, EXEC_BLOCKING, aux2)
        endif
    end subroutine execute_generic_reshape

    subroutine destroy(self, error_code)
    !! Destroys plan, frees all memory
        class(dtfft_plan_t),        intent(inout) :: self
        !! Abstract plan
        integer(int32), optional,   intent(out)   :: error_code
        !! Optional Error Code returned to user
        select type (self)
        class is (dtfft_plan_mixed_t)
            if (allocated(self%internal_plan)) then
                call destroy_internal(self%internal_plan, error_code)
                deallocate(self%internal_plan)
                self%is_created = .false.
                return
            endif
        end select
        call destroy_internal(self, error_code)
    end subroutine destroy

    subroutine destroy_internal(self, error_code)
    !! Destroys plan, frees all memory
        class(dtfft_plan_t),        intent(inout) :: self
        !! Abstract plan
        integer(int32), optional,   intent(out)   :: error_code
        !! Optional Error Code returned to user
        integer(int32)  :: d        !! Counter
        integer(int32)  :: ierr     !! Error code

        ierr = DTFFT_SUCCESS
        if ( .not. self%is_created ) ierr = DTFFT_ERROR_PLAN_NOT_CREATED
        CHECK_ERROR_AND_RETURN

        PHASE_BEGIN("dtfft_destroy", COLOR_DESTROY)

        call self%user_pencil%destroy()
        if (allocated(self%r2r_kinds)) deallocate(self%r2r_kinds)
        select type(self)
        class is (dtfft_plan_mixed_t)
            if (allocated(self%transforms)) deallocate(self%transforms)
            if ( allocated(self%p2c) ) then
                call self%p2c%destroy()
                call self%c2p%destroy()
                deallocate(self%p2c, self%c2p)
            endif
        end select
        if ( allocated(self%dims) ) deallocate(self%dims)
        if ( allocated(self%grid_dims) ) deallocate( self%grid_dims )
        if ( allocated(self%hybrid_platforms) ) deallocate(self%hybrid_platforms)
        if ( allocated(self%hybrid_ffts) ) deallocate(self%hybrid_ffts)

        select type ( self )
        class is ( dtfft_plan_r2c_t )
            call self%real_pencil%destroy()
        endselect

        if ( allocated(self%pencils) ) then
            do d = 1, self%ndims
                call self%pencils(d)%destroy()
            enddo
            deallocate(self%pencils)
        endif

        if ( self%is_reshape_enabled ) then
            call self%bricks(1)%destroy()
            call self%bricks(2)%destroy()
        endif

        if ( self%is_aux_alloc ) then
            call self%mem_free_ptr(self%aux_ptr)
            self%is_aux_alloc = .false.
        endif

        if ( allocated(self%fft) ) then
            do d = 1, self%ndims
                call self%fft(d)%fft%destroy()
                if ( allocated(self%fft(d)%fft) ) deallocate(self%fft(d)%fft)
            enddo
            deallocate(self%fft)
            deallocate(self%fft_mapping)
        endif

        self%is_created = .false.
        self%is_aux_alloc = .false.

#ifdef DTFFT_WITH_CUDA
        call destroy_stream()
#endif

        block
            logical     :: is_finalized
            ! Following calls may contain calls to MPI
            ! Must make sure that MPI is still enabled
            call MPI_Finalized(is_finalized, ierr)

            if ( is_finalized ) ierr = DTFFT_ERROR_MPI_FINALIZED
            CHECK_ERROR_AND_RETURN
        end block

        call self%plan%destroy()
        if ( self%is_reshape_enabled ) call self%rplan%destroy()
        self%is_reshape_enabled = .false.

        if ( allocated(self%comms) ) then
            do d = 1, self%ndims
                call MPI_Comm_free(self%comms(d), ierr)
            enddo
            deallocate(self%comms)
        endif
        call MPI_Comm_free(self%comm, ierr)

        self%ndims = -1
        if ( present( error_code ) ) error_code = DTFFT_SUCCESS
        PHASE_END("dtfft_destroy")
        ! call cali_flush(0)
    end subroutine destroy_internal

    logical function get_z_slab_enabled(self, error_code)
    !! Returns logical value is Z-slab optimization enabled internally
        class(dtfft_plan_t), target,        intent(in)    :: self
        !! Abstract plan
        integer(int32), optional,   intent(out)   :: error_code
        !! Optional error code returned to user
        integer(int32)  :: ierr     !! Error code

        class(dtfft_plan_t), pointer :: plan

        plan => effective_plan(self)
        ierr = DTFFT_SUCCESS
        get_z_slab_enabled = .false.
        if ( .not. plan%is_created ) ierr = DTFFT_ERROR_PLAN_NOT_CREATED
        CHECK_ERROR_AND_RETURN

        get_z_slab_enabled = plan%is_z_slab
        if ( present( error_code ) ) error_code = DTFFT_SUCCESS
    end function get_z_slab_enabled

    logical function get_y_slab_enabled(self, error_code)
    !! Returns logical value is Y-slab optimization enabled internally
        class(dtfft_plan_t), target,        intent(in)    :: self
        !! Abstract plan
        integer(int32), optional,   intent(out)   :: error_code
        !! Optional error code returned to user
        integer(int32)  :: ierr     !! Error code

        class(dtfft_plan_t), pointer :: plan

        plan => effective_plan(self)
        ierr = DTFFT_SUCCESS
        get_y_slab_enabled = .false.
        if ( .not. plan%is_created ) ierr = DTFFT_ERROR_PLAN_NOT_CREATED
        CHECK_ERROR_AND_RETURN

        get_y_slab_enabled = plan%is_y_slab
        if ( present( error_code ) ) error_code = DTFFT_SUCCESS
    end function get_y_slab_enabled

    type(dtfft_pencil_t) function get_pencil(self, layout, error_code)
    !! Returns pencil decomposition
        class(dtfft_plan_t), target,        intent(in)    :: self
        !! Abstract plan
        type(dtfft_layout_t),       intent(in)    :: layout
        !! Required layout
        integer(int32), optional,   intent(out)   :: error_code
        !! Optional error code returned to user
        integer(int32)  :: ierr     !! Error code
        logical         :: is_valid

        class(dtfft_plan_t), pointer :: plan

        plan => effective_plan(self)
        ierr = DTFFT_SUCCESS
        if ( .not. plan%is_created ) ierr = DTFFT_ERROR_PLAN_NOT_CREATED
        CHECK_ERROR_AND_RETURN
        if ( .not.is_valid_layout(layout) ) ierr = DTFFT_ERROR_INVALID_LAYOUT
        CHECK_ERROR_AND_RETURN

        is_valid = .true.
        if ( .not. plan%is_reshape_enabled .and. (layout == DTFFT_LAYOUT_X_BRICKS .or. layout == DTFFT_LAYOUT_Z_BRICKS) ) is_valid = .false.
        if ( plan%ndims == 2 .and. layout == DTFFT_LAYOUT_Z_PENCILS ) is_valid = .false.
        if ( layout == DTFFT_LAYOUT_X_PENCILS_FOURIER ) then
            select type (plan)
            class is ( dtfft_plan_r2c_t )
            class is ( dtfft_plan_mixed_t )
                is_valid = plan%transforms(1) == DTFFT_TRANSFORM_R2C
            class default
                is_valid = .false.
            endselect
        endif
        if ( .not. is_valid ) ierr = DTFFT_ERROR_INVALID_LAYOUT
        CHECK_ERROR_AND_RETURN

        select case ( layout%val )
        case ( CONF_DTFFT_LAYOUT_X_BRICKS )
            get_pencil = plan%bricks(1)%make_public()
        case ( CONF_DTFFT_LAYOUT_X_PENCILS )
            select type ( plan )
            class is ( dtfft_plan_r2c_t )
                get_pencil = plan%real_pencil%make_public()
            class default
                get_pencil = plan%pencils(1)%make_public()
            end select
        case ( CONF_DTFFT_LAYOUT_Y_PENCILS )
            get_pencil = plan%pencils(2)%make_public()
        case ( CONF_DTFFT_LAYOUT_Z_PENCILS )
            get_pencil = plan%pencils(3)%make_public()
        case ( CONF_DTFFT_LAYOUT_X_PENCILS_FOURIER )
            get_pencil = plan%pencils(1)%make_public()
        case ( CONF_DTFFT_LAYOUT_Z_BRICKS )
            get_pencil = plan%bricks(2)%make_public()
        endselect
        select type(plan)
        class is (dtfft_plan_r2r_t)
            get_pencil%format = DTFFT_FORMAT_REAL
        class is (dtfft_plan_c2c_t)
            get_pencil%format = DTFFT_FORMAT_COMPLEX_INTERLEAVED
        class is (dtfft_plan_r2c_t)
            get_pencil%format = DTFFT_FORMAT_COMPLEX_INTERLEAVED
            if (layout == DTFFT_LAYOUT_X_PENCILS .or. layout == DTFFT_LAYOUT_X_BRICKS) get_pencil%format = DTFFT_FORMAT_REAL
        class is (dtfft_plan_mixed_t)
            if (layout == DTFFT_LAYOUT_X_PENCILS .and. plan%transforms(1) == DTFFT_TRANSFORM_R2C) then
                get_pencil%counts(1) = plan%dims(1)
                get_pencil%size = product(int(get_pencil%counts,int64))
                get_pencil%format = DTFFT_FORMAT_REAL
            endif
            if (allocated(plan%p2c)) then
                ! The final copy changes the user-visible output of the last FFT pencil.
                if (layout == merge(DTFFT_LAYOUT_Y_PENCILS, DTFFT_LAYOUT_Z_PENCILS, plan%ndims == 2 .or. plan%is_y_slab)) &
                    get_pencil%format = DTFFT_FORMAT_COMPLEX_INTERLEAVED
            endif
        end select
        if ( present( error_code ) ) error_code = DTFFT_SUCCESS
    end function get_pencil

    integer(int64) function get_element_size(self, error_code)
    !! Returns number of bytes required to store single element.
        class(dtfft_plan_t), target,        intent(in)    :: self
        !! Abstract plan
        integer(int32), optional,   intent(out)   :: error_code
        !! Optional error code returned to user
        integer(int32)  :: ierr     !! Error code

        class(dtfft_plan_t), pointer :: plan

        plan => effective_plan(self)
        ierr = DTFFT_SUCCESS
        get_element_size = 0
        if ( .not. plan%is_created ) ierr = DTFFT_ERROR_PLAN_NOT_CREATED
        CHECK_ERROR_AND_RETURN
        select type (plan)
        class is ( dtfft_plan_r2c_t )
            get_element_size = plan%storage_size / 2
        class is (dtfft_plan_mixed_t)
            get_element_size = plan%storage_size
            if (plan%real_input) get_element_size = get_element_size/2
        class default
            get_element_size = plan%storage_size
        endselect
        if ( present( error_code ) ) error_code = DTFFT_SUCCESS
    end function get_element_size

    integer(int64) function get_alloc_bytes(self, error_code)
    !! Returns minimum number of bytes required to execute plan
        class(dtfft_plan_t), target,        intent(in)    :: self
        !! Abstract plan
        integer(int32), optional,   intent(out)   :: error_code
        !! Optional error code returned to user
        integer(int32)  :: ierr         !! Error code
        integer(int64)  :: alloc_size   !! Number of elements required
        integer(int64)  :: element_size !! Size of each element
        class(dtfft_plan_t), pointer :: plan

        plan => effective_plan(self)
        ierr = DTFFT_SUCCESS
        get_alloc_bytes = 0
        if ( .not. plan%is_created ) ierr = DTFFT_ERROR_PLAN_NOT_CREATED
        CHECK_ERROR_AND_RETURN

        alloc_size = plan%get_alloc_size()
        element_size = plan%get_element_size()
        get_alloc_bytes = alloc_size * element_size
        if ( present( error_code ) ) error_code = DTFFT_SUCCESS
    end function get_alloc_bytes

    integer(int64) function get_aux_size(self, error_code)
    !! Returns minimum number of elements required for auxiliary buffer
    !! which may be different from `alloc_size` when backend is pipelined
        class(dtfft_plan_t),        intent(in)    :: self
        !! Abstract plan
        integer(int32), optional,   intent(out)   :: error_code
        !! Optional error code returned to user
        integer(int32)  :: ierr         !! Error code
        integer(int64) :: aux_bytes

        ierr = DTFFT_SUCCESS
        get_aux_size = 0
        aux_bytes = self%get_aux_bytes(ierr)
        CHECK_ERROR_AND_RETURN
        get_aux_size = aux_bytes / self%get_element_size()
        if ( present( error_code ) ) error_code = DTFFT_SUCCESS
    end function get_aux_size

    integer(int64) function get_aux_bytes(self, error_code)
    !! Returns minimum number of bytes required for auxiliary buffer
    !! which may be different from `alloc_bytes` when backend is pipelined
        class(dtfft_plan_t), target,        intent(in)    :: self
        !! Abstract plan
        integer(int32), optional,   intent(out)   :: error_code
        !! Optional error code returned to user
        integer(int32)  :: ierr         !! Error code
        class(dtfft_plan_t), pointer :: plan

        plan => effective_plan(self)
        ierr = DTFFT_SUCCESS
        get_aux_bytes = 0
        if ( .not. plan%is_created ) ierr = DTFFT_ERROR_PLAN_NOT_CREATED
        CHECK_ERROR_AND_RETURN
        if ( plan%is_reshape_enabled ) then
            get_aux_bytes = plan%rplan%get_aux_bytes()
        endif

        get_aux_bytes = max( get_aux_bytes, plan%plan%get_aux_bytes() )
        ! Pipelined backend returns non-zero value when workspace is needed.
        ! `dtfft_plan_t` always needs aux buffer in order to support inplace execution
        get_aux_bytes = get_aux_bytes + fft_workspace_bytes(plan)
        if ( present( error_code ) ) error_code = DTFFT_SUCCESS
    end function get_aux_bytes

    integer(int64) function fft_workspace_bytes(plan)
        class(dtfft_plan_t), intent(in) :: plan

        fft_workspace_bytes = plan%get_alloc_bytes()
        if (.not. any(plan%exchange_needs_aux)) return
        select type (plan)
        class is (dtfft_plan_mixed_t)
            ! The exchange workspace follows the FFT buffer. Keep its complex elements aligned
            ! when the largest pencil holds an odd number of real scalars.
            if (plan%pencils(plan%ndims)%format /= DTFFT_FORMAT_REAL) then
                fft_workspace_bytes = fft_workspace_bytes + modulo(-fft_workspace_bytes, plan%storage_size)
            endif
        end select
    end function fft_workspace_bytes

    integer(int64) function get_aux_size_reshape(self, error_code)
    !! Returns minimum number of elements required for `reshape` auxiliary buffer
        class(dtfft_plan_t),        intent(in)    :: self
        !! Abstract plan
        integer(int32), optional,   intent(out)   :: error_code
        !! Optional error code returned to user
        integer(int32)  :: ierr         !! Error code

        get_aux_size_reshape = self%get_aux_bytes_reshape(ierr)
        CHECK_ERROR_AND_RETURN
        get_aux_size_reshape = get_aux_size_reshape / self%get_element_size()
        if ( present( error_code ) ) error_code = DTFFT_SUCCESS
    end function get_aux_size_reshape

    integer(int64) function get_aux_bytes_reshape(self, error_code)
    !! Returns minimum number of bytes required for `reshape` auxiliary buffer
        class(dtfft_plan_t), target,        intent(in)    :: self
        !! Abstract plan
        integer(int32), optional,   intent(out)   :: error_code
        !! Optional error code returned to user
        integer(int32)  :: ierr         !! Error code
        class(dtfft_plan_t), pointer :: plan

        plan => effective_plan(self)
        ierr = DTFFT_SUCCESS
        get_aux_bytes_reshape = 0
        if ( .not. plan%is_created ) ierr = DTFFT_ERROR_PLAN_NOT_CREATED
        CHECK_ERROR_AND_RETURN
        if ( .not. plan%is_reshape_enabled )                                                        &
        ierr = DTFFT_ERROR_RESHAPE_NOT_SUPPORTED
        CHECK_ERROR_AND_RETURN

        get_aux_bytes_reshape = plan%rplan%get_aux_bytes()
        if ( present( error_code ) ) error_code = DTFFT_SUCCESS
    end function get_aux_bytes_reshape

    integer(int64) function get_aux_size_transpose(self, error_code)
    !! Returns minimum number of elements required for `reshape` auxiliary buffer
        class(dtfft_plan_t),        intent(in)    :: self
        !! Abstract plan
        integer(int32), optional,   intent(out)   :: error_code
        !! Optional error code returned to user
        integer(int32)  :: ierr         !! Error code

        get_aux_size_transpose = self%get_aux_bytes_transpose(ierr)
        CHECK_ERROR_AND_RETURN
        get_aux_size_transpose = get_aux_size_transpose / self%get_element_size()
        if ( present( error_code ) ) error_code = DTFFT_SUCCESS
    end function get_aux_size_transpose

    integer(int64) function get_aux_bytes_transpose(self, error_code)
    !! Returns minimum number of bytes required for `transpose` auxiliary buffer
        class(dtfft_plan_t), target,        intent(in)    :: self
        !! Abstract plan
        integer(int32), optional,   intent(out)   :: error_code
        !! Optional error code returned to user
        integer(int32)  :: ierr         !! Error code
        class(dtfft_plan_t), pointer :: plan

        plan => effective_plan(self)
        ierr = DTFFT_SUCCESS
        get_aux_bytes_transpose = 0
        if ( .not. plan%is_created ) ierr = DTFFT_ERROR_PLAN_NOT_CREATED
        CHECK_ERROR_AND_RETURN

        get_aux_bytes_transpose = plan%plan%get_aux_bytes()
        if ( present( error_code ) ) error_code = DTFFT_SUCCESS
    end function get_aux_bytes_transpose

    type(dtfft_executor_t) function get_executor(self, error_code)
    !! Returns FFT Executor associated with plan
        class(dtfft_plan_t), target,        intent(in)    :: self
        !! Abstract plan
        integer(int32), optional,   intent(out)   :: error_code
        !! Optional error code returned to user
        integer(int32)  :: ierr     !! Error code
        class(dtfft_plan_t), pointer :: plan

        plan => effective_plan(self)
        ierr = DTFFT_SUCCESS
        get_executor = dtfft_executor_t(VARIABLE_NOT_SET)
        if ( .not. plan%is_created ) ierr = DTFFT_ERROR_PLAN_NOT_CREATED
        CHECK_ERROR_AND_RETURN

        get_executor = plan%executor
        if ( present( error_code ) ) error_code = DTFFT_SUCCESS
    end function get_executor

    subroutine get_dims(self, dims, error_code)
    !! Returns global dimensions
        class(dtfft_plan_t), target,  intent(in)  :: self
        !! Abstract plan
        integer(int32),     pointer,  intent(out) :: dims(:)
        !! Global dimensions
        integer(int32),    optional,  intent(out) :: error_code
        !! Optional error code returned to user
        integer(int32)  :: ierr     !! Error code
        class(dtfft_plan_t), pointer :: plan

        plan => effective_plan(self)
        ierr = DTFFT_SUCCESS
        if ( .not. plan%is_created ) ierr = DTFFT_ERROR_PLAN_NOT_CREATED
        CHECK_ERROR_AND_RETURN

        dims => plan%dims
        if ( present( error_code ) ) error_code = DTFFT_SUCCESS
    end subroutine get_dims

    subroutine get_grid_dims(self, grid_dims, error_code)
    !! Returns grid decomposition dimensions
        class(dtfft_plan_t), target,  intent(in)  :: self
        !! Abstract plan
        integer(int32),     pointer,  intent(out) :: grid_dims(:)
        !! Grid dimensions
        integer(int32),    optional,  intent(out) :: error_code
        !! Optional error code returned to user
        integer(int32)  :: ierr     !! Error code
        class(dtfft_plan_t), pointer :: plan

        plan => effective_plan(self)
        ierr = DTFFT_SUCCESS
        if ( .not. plan%is_created ) ierr = DTFFT_ERROR_PLAN_NOT_CREATED
        CHECK_ERROR_AND_RETURN

        grid_dims => plan%grid_dims
        if ( present( error_code ) ) error_code = DTFFT_SUCCESS
    end subroutine get_grid_dims

    type(dtfft_precision_t) function get_precision(self, error_code)
    !! Returns precision of the plan
        class(dtfft_plan_t), target,        intent(in)    :: self
        !! Abstract plan
        integer(int32), optional,   intent(out)   :: error_code
        !! Optional error code returned to user
        integer(int32)  :: ierr     !! Error code
        class(dtfft_plan_t), pointer :: plan

        plan => effective_plan(self)
        ierr = DTFFT_SUCCESS
        get_precision = dtfft_precision_t(VARIABLE_NOT_SET)
        if ( .not. plan%is_created ) ierr = DTFFT_ERROR_PLAN_NOT_CREATED
        CHECK_ERROR_AND_RETURN

        get_precision = plan%precision
        if ( present( error_code ) ) error_code = DTFFT_SUCCESS
    end function get_precision

    subroutine report(self, error_code)
    !! Prints plan-related information to stdout
        class(dtfft_plan_t), target,        intent(in)  :: self
        !! Abstract plan
        integer(int32), optional,   intent(out) :: error_code
        !! Optional error code returned to user
        integer(int32)  :: ierr                   !! Error code
        integer(int32)  :: i
        character(len=:), allocatable :: names
        type(string), allocatable :: strs(:)
        class(dtfft_plan_t), pointer :: plan

        plan => effective_plan(self)
        ierr = DTFFT_SUCCESS
        if ( .not. plan%is_created ) ierr = DTFFT_ERROR_PLAN_NOT_CREATED
        CHECK_ERROR_AND_RETURN
        WRITE_REPORT("**Plan report**")
        WRITE_REPORT("  dtFFT Version        :  "//to_str(DTFFT_VERSION_MAJOR)//"."//to_str(DTFFT_VERSION_MINOR)//"."//to_str(DTFFT_VERSION_PATCH))
        WRITE_REPORT("  Number of dimensions :  "//to_str(plan%ndims))
        WRITE_REPORT("  Global dimensions    :  "//get_grid_str(plan%dims))
        WRITE_REPORT("  Grid decomposition   :  "//get_grid_str(plan%grid_dims))
        if ( plan%is_reshape_enabled ) then
        block
            integer(int32), pointer :: comm_dims(:)

            call plan%rplan%get_grid(1_int8, comm_dims)
        WRITE_REPORT("  Initial grid         :  "//get_grid_str(comm_dims))
            call plan%rplan%get_grid(2_int8, comm_dims)
        WRITE_REPORT("  Final grid           :  "//get_grid_str(comm_dims))
            if ( plan%is_final_reshape_enabled ) then
        WRITE_REPORT("  Final reshape enabled:  True")
            else
        WRITE_REPORT("  Final reshape enabled:  False")
            endif
            nullify(comm_dims)
        endblock
        endif
#ifdef DTFFT_WITH_CUDA
        if ( plan%is_hybrid ) then
            allocate(strs(size(plan%hybrid_platforms)))
            do i = 1, size(plan%hybrid_platforms)
                strs(i) = string(get_platform_string(plan%hybrid_platforms(i)))
            enddo
            names = join(strs, ", ")
        WRITE_REPORT("  Execution platform   :  Hybrid ("//names//")")
            call destroy_strings(strs)
            deallocate(names)
        else
        WRITE_REPORT("  Execution platform   :  "//get_platform_string(plan%platform))
        endif
#endif
#ifdef DTFFT_WITH_OPENMP
        if ( plan%platform == DTFFT_PLATFORM_HOST ) then
        WRITE_REPORT("  Number of OMP threads:  "//to_str(omp_get_max_threads()))
        endif
#endif
        select type( plan )
        class is ( dtfft_plan_c2c_t )
        WRITE_REPORT("  Plan type            :  Complex-to-Complex")
        class is ( dtfft_plan_r2r_t )
        WRITE_REPORT("  Plan type            :  Real-to-Real")
        class is ( dtfft_plan_r2c_t )
        WRITE_REPORT("  Plan type            :  Real-to-Complex")
        class is ( dtfft_plan_mixed_t )
            allocate(strs(plan%ndims))
            do i = 1, plan%ndims
                select case (plan%transforms(i)%val)
                case (DTFFT_TRANSFORM_NONE%val)
                    strs(i) = string("NONE")
                case (DTFFT_TRANSFORM_C2C%val)
                    strs(i) = string(PLAN_C2C%val)
                case (DTFFT_TRANSFORM_R2C%val)
                    strs(i) = string(PLAN_R2C%val)
                case (DTFFT_TRANSFORM_R2R%val)
                    strs(i) = string(PLAN_R2R%val)
                end select
            enddo
        WRITE_REPORT("  Plan type            :  Mixed: "//join(strs, "/"))
            if (plan%interleaved_output) then
        WRITE_REPORT("  Complex output layout:  Interleaved")
            endif
            call destroy_strings(strs)
        endselect
        WRITE_REPORT("  Plan precision       :  "//dtfft_get_precision_string(plan%precision))
        if ( plan%is_hybrid ) then
            allocate(strs(size(plan%hybrid_ffts)))
            do i = 1, size(plan%hybrid_ffts)
                strs(i) = string(dtfft_get_executor_string(plan%hybrid_ffts(i)))
            enddo
            names = join(strs, ", ")
            WRITE_REPORT("  FFT Executor type    :  Hybrid ("//names//")")
            call destroy_strings(strs)
            deallocate(names)
        else
            WRITE_REPORT("  FFT Executor type    :  "//dtfft_get_executor_string(plan%executor))
        endif
        if ( plan%ndims == 3 ) then
            if ( plan%is_z_slab ) then
        WRITE_REPORT("  Z-slab enabled       :  True")
            else
        WRITE_REPORT("  Z-slab enabled       :  False")
            endif
            if ( plan%is_y_slab ) then
        WRITE_REPORT("  Y-slab enabled       :  True")
            else
        WRITE_REPORT("  Y-slab enabled       :  False")
            endif
        endif
        WRITE_REPORT("  Backend              :  "//dtfft_get_backend_string(plan%plan%get_backend()))
        if ( plan%plan%get_backend() == DTFFT_BACKEND_ADAPTIVE ) call plan%plan%report_backends()
        if ( plan%is_reshape_enabled ) then
        WRITE_REPORT("  Reshape Backend      :  "//dtfft_get_backend_string(plan%rplan%get_backend()))
            if ( plan%rplan%get_backend() == DTFFT_BACKEND_ADAPTIVE ) call plan%rplan%report_backends()
        endif
        WRITE_REPORT("**End of report**")
        if ( present( error_code ) ) error_code = DTFFT_SUCCESS
    end subroutine report

    function get_grid_str(dims) result(grid_str)
    !! Returns grid dimensions as string
        integer(int32), intent(in)    :: dims(:)
        !! Grid dimensions
        character(len=:), allocatable :: grid_str
        !! Grid string
        if ( size(dims) == 2 ) then
            allocate(grid_str, source=to_str(dims(1))//"x"//to_str(dims(2)))
        else
            allocate(grid_str, source=to_str(dims(1))//"x"//to_str(dims(2))//"x"//to_str(dims(3)))
        endif
    end function get_grid_str

    subroutine save(self, filename, error_code)
    !! Saves plan to file
        class(dtfft_plan_t), target,        intent(in)  :: self
        !! Abstract plan
        character(len=*),           intent(in)  :: filename
        !! Name of file
        integer(int32), optional,   intent(out) :: error_code
        !! Optional error code returned to user
        integer(int32)    :: ierr     !! Error code
        type(serializer) :: fh
        type(plan_kind_t) :: plan_kind
        integer(int8) :: d
        integer(int32) :: comm_size

        class(dtfft_plan_t), pointer :: plan

        plan => effective_plan(self)
        ierr = DTFFT_SUCCESS
        if ( .not. plan%is_created ) ierr = DTFFT_ERROR_PLAN_NOT_CREATED
        CHECK_ERROR_AND_RETURN

        ierr = fh%create(plan%comm, filename, MPI_MODE_WRONLY + MPI_MODE_CREATE)
        CHECK_ERROR_AND_RETURN

        call fh%save(FILE_MAGIC)
        plan_kind = get_plan_kind(plan)
        call fh%save(plan_kind%val)
        call fh%save(ENDIAN_MARKER)
        call fh%save(merge(MIXED_FORMAT_VERSION, STANDARD_FORMAT_VERSION, plan_kind == PLAN_MIXED))
        call MPI_Comm_size(plan%comm, comm_size, ierr)
        call fh%save(comm_size)
        call fh%save(plan%ndims)
        select type (plan)
        class is (dtfft_plan_mixed_t)
            do d = 1, plan%ndims
                call fh%save(int(plan%transforms(d)%val, int8))
            enddo
            call fh%save(plan%interleaved_output)
        end select
        call fh%save(plan%dims)
        call fh%save(int(plan%precision%val, int8))

        call fh%save(plan%is_custom_pencil)
        if ( plan%is_custom_pencil ) then
            call plan%user_pencil%save(fh)
        endif
        call fh%save(int(plan%executor%val, int8), .true.)
        call fh%save(int(plan%platform%val, int8), .true.)
        if ( .not. plan%is_transpose_plan ) then
            if ( plan_kind == PLAN_R2R ) then
                do d = 1, plan%ndims
                    call fh%save(int(plan%r2r_kinds(d)%val, int8))
                enddo
            endif
            select type (plan)
            class is (dtfft_plan_mixed_t)
                do d = 1, plan%ndims
                    if ( plan%transforms(d) == DTFFT_TRANSFORM_R2R ) &
                        call fh%save(int(plan%r2r_kinds(d)%val, int8))
                enddo
            end select
        endif
        call plan%plan%save(fh)
        call fh%save(plan%is_reshape_enabled)
        if ( plan%is_reshape_enabled ) then
            call plan%rplan%save(fh)
        endif

        call fh%destroy()

        if ( present( error_code ) ) error_code = DTFFT_SUCCESS
    end subroutine save

    subroutine load(self, filename, comm, error_code)
    !! Loads plan from file
        class(dtfft_plan_t),        intent(inout)   :: self
        !! Abstract plan
        character(len=*),           intent(in)      :: filename
        !! Name of file
        TYPE_MPI_COMM,  optional,   intent(in)      :: comm
        !! Communicator
        integer(int32), optional,   intent(out)     :: error_code
        !! Optional error code returned to user
        integer(int32) :: ierr
        type(plan_kind_t) :: plan_kind
        TYPE_MPI_COMM :: comm_

        select type(self)
        class is (dtfft_plan_mixed_t)
            ierr = DTFFT_SUCCESS
            if (self%is_created .or. allocated(self%internal_plan)) ierr = DTFFT_ERROR_PLAN_IS_CREATED
            CHECK_ERROR_AND_RETURN
            OPTVAL(comm_, MPI_COMM_WORLD, comm)
            ierr = get_plan_kind_from_file(filename,comm_,plan_kind)
            CHECK_ERROR_AND_RETURN
            if (plan_kind == PLAN_C2C) allocate(dtfft_plan_c2c_t :: self%internal_plan)
            if (plan_kind == PLAN_R2C) allocate(dtfft_plan_r2c_t :: self%internal_plan)
            if (plan_kind == PLAN_R2R) allocate(dtfft_plan_r2r_t :: self%internal_plan)
            if (allocated(self%internal_plan)) then
                call load_internal(self%internal_plan, filename, comm, ierr)
                self%is_created = ierr == DTFFT_SUCCESS
                if (ierr /= DTFFT_SUCCESS) deallocate(self%internal_plan)
                if (present(error_code)) error_code = ierr
                return
            endif
        end select
        call load_internal(self,filename,comm,error_code)
    end subroutine load

    subroutine load_internal(self, filename, comm, error_code)
    !! Loads plan from file
        class(dtfft_plan_t),        intent(inout)   :: self
        !! Abstract plan
        character(len=*),           intent(in)      :: filename
        !! Name of file
        TYPE_MPI_COMM,  optional,   intent(in)      :: comm
        !! Communicator
        integer(int32), optional,   intent(out)     :: error_code
        !! Optional error code returned to user
        integer(int32) :: ierr
        type(plan_kind_t) :: plan_kind
        type(serializer) :: fh
        integer(int16) :: marker
        integer(int8) :: d, file_version, ndims, temp
        type(dtfft_precision_t) :: precision
        type(dtfft_executor_t) :: executor
        type(dtfft_r2r_kind_t), allocatable :: kinds(:)
        type(dtfft_transform_t), allocatable :: transforms(:)
        type(dtfft_pencil_t) :: p
        integer(int32), allocatable :: dims(:)
        TYPE_MPI_COMM :: comm_
        integer(int32) :: comm_size, load_comm_size

        ierr = DTFFT_SUCCESS
        if ( self%is_created ) ierr = DTFFT_ERROR_PLAN_IS_CREATED
        CHECK_ERROR_AND_RETURN
        OPTVAL(comm_, MPI_COMM_WORLD, comm)
        ierr = load_file(filename, fh, plan_kind, comm_)
        if ( ierr /= DTFFT_SUCCESS .and. fh%get_open() ) call fh%destroy()
        CHECK_ERROR_AND_RETURN

        select type (self)
        class is ( dtfft_plan_c2c_t )
            if ( plan_kind /= PLAN_C2C ) ierr = DTFFT_ERROR_FILE_PLAN_MISMATCH
        class is ( dtfft_plan_r2c_t )
            if ( plan_kind /= PLAN_R2C ) ierr = DTFFT_ERROR_FILE_PLAN_MISMATCH
        class is ( dtfft_plan_r2r_t )
            if ( plan_kind /= PLAN_R2R ) ierr = DTFFT_ERROR_FILE_PLAN_MISMATCH
        end select
        if ( ierr /= DTFFT_SUCCESS .and. fh%get_open() ) call fh%destroy()
        CHECK_ERROR_AND_RETURN

        call fh%load(marker)
        if ( marker /= ENDIAN_MARKER ) then
            ierr = DTFFT_ERROR_FILE_INVALID
        endif
        if ( ierr /= DTFFT_SUCCESS .and. fh%get_open() ) call fh%destroy()
        CHECK_ERROR_AND_RETURN

        call fh%load(file_version)
        if ( file_version > FILE_FORMAT_VERSION .or. file_version < MIN_READABLE_FORMAT_VERSION .or. &
             (plan_kind == PLAN_MIXED .and. file_version < MIXED_FORMAT_VERSION) ) then
            ierr = DTFFT_ERROR_FILE_VERSION_MISMATCH
        endif
        if ( ierr /= DTFFT_SUCCESS .and. fh%get_open() ) call fh%destroy()
        CHECK_ERROR_AND_RETURN

        call MPI_Comm_size(comm_, comm_size, ierr)
        call fh%load(load_comm_size)
        if ( comm_size /= load_comm_size ) then
            ierr = DTFFT_ERROR_FILE_PLAN_MISMATCH
        endif
        if ( ierr /= DTFFT_SUCCESS .and. fh%get_open() ) call fh%destroy()
        CHECK_ERROR_AND_RETURN
        call fh%load(ndims)
        if ( .not. is_valid_dimension(ndims) ) then
            ierr = DTFFT_ERROR_FILE_INVALID
            call fh%destroy()
        endif
        CHECK_ERROR_AND_RETURN
        select type (self)
        class is (dtfft_plan_mixed_t)
            allocate(transforms(ndims))
            do d = 1, ndims
                call fh%load(temp)
                transforms(d)%val = int(temp, int32)
            enddo
            call fh%load(self%interleaved_output)
        end select
        allocate(dims(ndims))
        call fh%load(dims)
        call fh%load(temp); precision%val = int(temp, int32)
        call fh%load(self%is_custom_pencil)
        if ( self%is_custom_pencil ) then
            ierr = self%user_pencil%load(fh)
        endif
        call fh%load(temp, .true.); executor%val = int(temp, int32)
        call fh%load(temp, .true.); self%platform%val = int(temp, int8)

        allocate( kinds(ndims) )
        if ( plan_kind == PLAN_R2R .and. executor /= DTFFT_EXECUTOR_NONE ) then
            do d = 1, ndims
                call fh%load(temp); kinds(d)%val = int(temp, int32)
            enddo
        endif
        if (plan_kind == PLAN_MIXED) then
            kinds = DTFFT_DCT_2
            if ( executor /= DTFFT_EXECUTOR_NONE ) then
                do d = 1, ndims
                    if ( transforms(d) /= DTFFT_TRANSFORM_R2R ) cycle
                    call fh%load(temp)
                    kinds(d)%val = int(temp, int32)
                enddo
            endif
        endif
        ierr = self%plan%load(fh)
        if ( ierr /= DTFFT_SUCCESS .and. fh%get_open() ) call fh%destroy()
        CHECK_ERROR_AND_RETURN

        call fh%load(self%is_reshape_enabled)
        if ( self%is_reshape_enabled ) then
            ierr = self%rplan%load(fh)
            if ( ierr /= DTFFT_SUCCESS .and. fh%get_open() ) call fh%destroy()
            CHECK_ERROR_AND_RETURN
        endif

        self%is_loading = .true.
        if ( self%is_custom_pencil ) then
            p = self%user_pencil%make_public()
            select type (self)
            class is (dtfft_plan_mixed_t)
                call self%create(p,transforms,kinds,comm,precision,DTFFT_ESTIMATE,executor,ierr)
            class is ( dtfft_plan_c2c_t )
                call self%create(p, comm, precision, DTFFT_ESTIMATE, executor, ierr)
            class is ( dtfft_plan_r2c_t )
                call self%create(p, comm, precision, DTFFT_ESTIMATE, executor, ierr)
            class is ( dtfft_plan_r2r_t )
                call self%create(p, kinds, comm, precision, DTFFT_ESTIMATE, executor, ierr)
            end select
        else
            select type (self)
            class is (dtfft_plan_mixed_t)
                call self%create(dims,transforms,kinds,comm,precision,DTFFT_ESTIMATE,executor,ierr)
            class is ( dtfft_plan_c2c_t )
                call self%create(dims, comm, precision, DTFFT_ESTIMATE, executor, ierr)
            class is ( dtfft_plan_r2c_t )
                call self%create(dims, comm, precision, DTFFT_ESTIMATE, executor, ierr)
            class is ( dtfft_plan_r2r_t )
                call self%create(dims, kinds, comm, precision, DTFFT_ESTIMATE, executor, ierr)
            end select
        endif

        deallocate(dims, kinds)

        self%is_loading = .false.
        call fh%destroy()
        if ( ierr /= DTFFT_SUCCESS ) then
            call self%plan%destroy(discard_loaded=.true.)
            call self%rplan%destroy(discard_loaded=.true.)
        endif
        if ( present(error_code) ) error_code = ierr
    end subroutine load_internal

    integer(int32) function get_plan_kind_from_file(filename, comm, plan_kind) result(ierr)
    !! Reads only the plan kind out of a plan file.
    !!
    !! Needed because the concrete plan class has to be allocated before
    !! [[dtfft_plan_t:load]] can be called on it, and only the file knows which one it is.
        character(len=*),         intent(in)  :: filename   !! Name of file
        TYPE_MPI_COMM,            intent(in)  :: comm       !! Communicator to load the plan on
        type(plan_kind_t),        intent(out) :: plan_kind  !! Kind of plan stored in file
        type(serializer) :: fh

        CHECK_CALL( load_file(filename, fh, plan_kind, comm), ierr )
        call fh%destroy()
    end function get_plan_kind_from_file

    integer(int32) function load_file(filename, fh, plan_kind, comm) result(ierr)
        character(len=*),           intent(in)      :: filename
        !! Name of file
        type(serializer),           intent(out)     :: fh
        !! 
        type(plan_kind_t),          intent(out)     :: plan_kind
        !! 
        TYPE_MPI_COMM,  optional,   intent(in)      :: comm
        !! Communicator
        character(len=len(FILE_MAGIC)) :: header

        ierr = DTFFT_SUCCESS
        plan_kind = PLAN_KIND_NOT_SET
        ierr = fh%create(comm, filename, MPI_MODE_RDONLY)
        if ( ierr /= DTFFT_SUCCESS ) return

        call fh%load(header)
        if ( header /= FILE_MAGIC ) then
            ierr = DTFFT_ERROR_FILE_INVALID
            call fh%destroy()
            return
        endif

        call fh%load(plan_kind%val)
        if ( .not. is_valid_plan_kind(plan_kind) ) then
            ierr = DTFFT_ERROR_FILE_INVALID
            call fh%destroy()
        endif
    end function load_file

    type(plan_kind_t) function get_plan_kind(plan)
    !! Maps the dynamic type of a plan onto [[plan_kind_t]].
    !!
    !! The kind is not stored inside the plan itself, since nothing but the plan file needs it.
        class(dtfft_plan_t),    intent(in) :: plan    !! Plan

        get_plan_kind = PLAN_KIND_NOT_SET
        select type ( plan )
        type is (dtfft_plan_mixed_t)
            get_plan_kind = PLAN_MIXED
        type is ( dtfft_plan_c2c_t )
            get_plan_kind = PLAN_C2C
        type is ( dtfft_plan_r2c_t )
            get_plan_kind = PLAN_R2C
        type is ( dtfft_plan_r2r_t )
            get_plan_kind = PLAN_R2R
        endselect
    end function get_plan_kind

#ifdef DTFFT_WITH_COMPRESSION
    subroutine report_compression(self, error_code)
    !! Report compression ratios for all operations where compression was performed
    !! This function can be repeatedly called after plan creation and after execution
    !! to see how compression ratios evolve.
        class(dtfft_plan_t), target,        intent(in)  :: self
        !! Abstract plan
        integer(int32), optional,   intent(out) :: error_code
        !! Optional error code returned to user
        integer(int32)  :: ierr     !! Error code
        logical :: transpose_compressed, reshape_compressed

        class(dtfft_plan_t), pointer :: plan

        plan => effective_plan(self)
        ierr = DTFFT_SUCCESS
        if ( .not. plan%is_created ) ierr = DTFFT_ERROR_PLAN_NOT_CREATED
        CHECK_ERROR_AND_RETURN
        transpose_compressed = is_backend_compressed(plan%plan%get_backend())
        reshape_compressed = is_backend_compressed(plan%rplan%get_backend())
        if ( .not.transpose_compressed  .and. .not.reshape_compressed ) ierr = DTFFT_ERROR_COMPRESSION_NOT_USED
        CHECK_ERROR_AND_RETURN

        WRITE_REPORT("**Compression report**")
        if ( plan%is_reshape_enabled .and. reshape_compressed) then
            call plan%rplan%report_compression()
        endif
        if ( transpose_compressed ) then
            call plan%plan%report_compression()
        endif
        WRITE_REPORT("**End of report**")
        if ( present( error_code ) ) error_code = DTFFT_SUCCESS
    end subroutine report_compression
#endif

    type(dtfft_backend_t) function get_backend(self, error_code)
    !! Returns selected backend during autotuning
        class(dtfft_plan_t), target,        intent(in)  :: self
        !! Abstract plan
        integer(int32), optional,   intent(out) :: error_code
        !! Optional error code returned to user
        integer(int32)  :: ierr     !! Error code

        class(dtfft_plan_t), pointer :: plan

        plan => effective_plan(self)
        ierr = DTFFT_SUCCESS
        get_backend = DTFFT_BACKEND_NONE
        if ( .not. plan%is_created ) ierr = DTFFT_ERROR_PLAN_NOT_CREATED
        CHECK_ERROR_AND_RETURN

        get_backend = plan%plan%get_backend()
        if ( present( error_code ) ) error_code = ierr
    end function get_backend

    type(dtfft_backend_t) function get_reshape_backend(self, error_code)
    !! Returns selected reshape backend during autotuning
        class(dtfft_plan_t), target,        intent(in)  :: self
        !! Abstract plan
        integer(int32), optional,   intent(out) :: error_code
        !! Optional error code returned to user
        integer(int32)  :: ierr     !! Error code

        class(dtfft_plan_t), pointer :: plan

        plan => effective_plan(self)
        ierr = DTFFT_SUCCESS
        get_reshape_backend = DTFFT_BACKEND_NONE
        if ( .not. plan%is_created ) ierr = DTFFT_ERROR_PLAN_NOT_CREATED
        CHECK_ERROR_AND_RETURN
        if ( .not. plan%is_reshape_enabled ) ierr = DTFFT_ERROR_RESHAPE_NOT_SUPPORTED
        CHECK_ERROR_AND_RETURN

        get_reshape_backend = plan%rplan%get_backend()
        if ( present( error_code ) ) error_code = ierr
    end function get_reshape_backend

#ifdef DTFFT_WITH_CUDA
    type(dtfft_platform_t) function get_platform(self, error_code)
        !! Returns execution platform of the plan (HOST or CUDA)
        class(dtfft_plan_t), target,        intent(in)  :: self
        !! Abstract plan
        integer(int32), optional,   intent(out) :: error_code
        !! Optional error code returned to user
        integer(int32)  :: ierr     !! Error code
        class(dtfft_plan_t), pointer :: plan

        plan => effective_plan(self)
        ierr = DTFFT_SUCCESS
        get_platform = PLATFORM_NOT_SET
        if ( .not. plan%is_created ) ierr = DTFFT_ERROR_PLAN_NOT_CREATED
        CHECK_ERROR_AND_RETURN

        get_platform = plan%platform
        if ( present( error_code ) ) error_code = ierr
    end function get_platform

    subroutine get_stream_ptr(self, stream, error_code)
    !! Returns CUDA stream associated with plan
        class(dtfft_plan_t), target,        intent(in)  :: self
        !! Abstract plan
        type(dtfft_stream_t),       intent(out) :: stream
        !! dtFFT Stream
        integer(int32), optional,   intent(out) :: error_code
        !! Optional error code returned to user
        integer(int32)  :: ierr     !! Error code

        class(dtfft_plan_t), pointer :: plan

        plan => effective_plan(self)
        ierr = DTFFT_SUCCESS
        stream = NULL_STREAM
        if ( .not. plan%is_created ) ierr = DTFFT_ERROR_PLAN_NOT_CREATED
        CHECK_ERROR_AND_RETURN
        if ( plan%platform == DTFFT_PLATFORM_HOST ) ierr = DTFFT_ERROR_INVALID_USAGE
        CHECK_ERROR_AND_RETURN

        stream = plan%stream
        if ( present( error_code ) ) error_code = ierr
    end subroutine get_stream_ptr

    subroutine get_stream_int64(self, stream, error_code)
    !! Returns CUDA stream associated with plan
        class(dtfft_plan_t),        intent(in)  :: self
        !! Abstract plan
        integer(int64),             intent(out) :: stream
        !! CUDA-Fortran Stream
        integer(int32), optional,   intent(out) :: error_code
        !! Optional error code returned to user
        integer(int32)        :: ierr     !! Error code
        type(dtfft_stream_t)  :: stream_  !! dtFFT Stream

        call self%get_stream(stream_, error_code=ierr)
        if ( ierr == DTFFT_SUCCESS) stream = dtfft_get_cuda_stream(stream_)
        if ( present( error_code ) ) error_code = ierr
    end subroutine get_stream_int64

    integer(int32) function check_device_pointers(in, out, backend, aux) result(error_code)
    !! Checks if device pointers are provided by user
        type(c_ptr),            intent(in)  :: in
        !! First pointer
        type(c_ptr),            intent(in)  :: out
        !! Second pointer
        type(dtfft_backend_t),  intent(in)  :: backend
        !! Backend. Required to check for `nvshmem` pointer
        type(c_ptr),            intent(in)  :: aux
        !! Optional auxiliary pointer.
        logical(c_bool) :: is_devptr    !! Are pointers device pointers?

        error_code = DTFFT_SUCCESS

        if ( is_backend_nvshmem(backend) ) then
#ifdef DTFFT_WITH_NVSHMEM
        is_devptr = is_nvshmem_ptr(in) .and. is_nvshmem_ptr(out)
        if ( .not. is_null_ptr(aux) ) is_devptr = is_devptr .and. is_nvshmem_ptr(aux)
        if ( .not. is_devptr ) error_code = DTFFT_ERROR_NOT_NVSHMEM_PTR
#endif
        else
            is_devptr = is_device_ptr(in) .and. is_device_ptr(out)
            if ( .not. is_null_ptr(aux) ) is_devptr = is_devptr .and. is_device_ptr(aux)
            if ( .not. is_devptr ) error_code = DTFFT_ERROR_NOT_DEVICE_PTR
        endif
    end function check_device_pointers
#endif

    subroutine get_local_sizes(self, in_starts, in_counts, out_starts, out_counts, alloc_size, error_code)
    !! Obtain local starts and counts in ``real`` and ``fourier`` spaces
        class(dtfft_plan_t), target,        intent(in)  :: self
        !! Abstract plan
        integer(int32), optional,   intent(out) :: in_starts(:)
        !! Starts of local portion of data in ``real`` space (0-based)
        integer(int32), optional,   intent(out) :: in_counts(:)
        !! Number of elements of local portion of data in 'real' space
        integer(int32), optional,   intent(out) :: out_starts(:)
        !! Starts of local portion of data in ``fourier`` space (0-based)
        integer(int32), optional,   intent(out) :: out_counts(:)
        !! Number of elements of local portion of data in ``fourier`` space
        integer(int64), optional,   intent(out) :: alloc_size
        !! Minimal number of elements required to execute plan
        integer(int32), optional,   intent(out) :: error_code
        !! Optional error code returned to user
        integer(int32)  :: ierr                 !! Error code
        integer(int64) :: brick_size, input_storage, element_size

        class(dtfft_plan_t), pointer :: plan

        plan => effective_plan(self)
        ierr = DTFFT_SUCCESS
        if ( .not. plan%is_created ) ierr = DTFFT_ERROR_PLAN_NOT_CREATED
        CHECK_ERROR_AND_RETURN
        if ( .not. present(in_starts)       &
        .and..not. present(in_counts)       &
        .and..not. present(out_starts)      &
        .and..not. present(out_counts)      &
        .and..not. present(alloc_size)) ierr = DTFFT_ERROR_INVALID_USAGE
        CHECK_ERROR_AND_RETURN

        brick_size = 0
        if ( plan%is_reshape_enabled ) then
            call get_local_sizes_private([plan%bricks(1)], in_starts, in_counts)
            if (present(alloc_size)) then
                element_size = plan%get_element_size()
                input_storage = plan%storage_size
                select type (plan)
                class is (dtfft_plan_r2c_t)
                    input_storage = element_size
                end select
                brick_size = max(plan%bricks(1)%buffer_bytes(input_storage), &
                                 plan%bricks(2)%buffer_bytes(plan%storage_size)) / element_size
            endif
            if ( plan%is_final_reshape_enabled ) then
                call get_local_sizes_private([plan%bricks(2)], out_starts=out_starts, out_counts=out_counts)
                call plan%get_local_sizes_internal(alloc_size=alloc_size)
            else
                call plan%get_local_sizes_internal(out_starts=out_starts, out_counts=out_counts, alloc_size=alloc_size)
            endif
        else
            call plan%get_local_sizes_internal(in_starts, in_counts, out_starts, out_counts, alloc_size)
        endif
        ! Empty ranks still need valid buffer addresses for collective calls.
        if ( present( alloc_size ) ) alloc_size = max(1_int64, brick_size, alloc_size)
        if ( present( error_code ) ) error_code = DTFFT_SUCCESS
    end subroutine get_local_sizes

    subroutine get_local_sizes_internal(self, in_starts, in_counts, out_starts, out_counts, alloc_size)
    !! Obtain local starts and counts in ``real`` and ``fourier`` spaces
        class(dtfft_plan_t),        intent(in)  :: self
        !! Abstract plan
        integer(int32), optional,   intent(out) :: in_starts(:)
        !! Starts of local portion of data in ``real`` space (0-based)
        integer(int32), optional,   intent(out) :: in_counts(:)
        !! Number of elements of local portion of data in 'real' space
        integer(int32), optional,   intent(out) :: out_starts(:)
        !! Starts of local portion of data in ``fourier`` space (0-based)
        integer(int32), optional,   intent(out) :: out_counts(:)
        !! Number of elements of local portion of data in ``fourier`` space
        integer(int64), optional,   intent(out) :: alloc_size
        !! Minimal number of elements required to execute plan

        select type ( self )
        class is (dtfft_plan_r2c_t)
            if (present( in_starts ) )    in_starts(1:self%ndims)   = self%real_pencil%starts(1:self%ndims)
            if (present( in_counts ) )    in_counts(1:self%ndims)   = self%real_pencil%counts(1:self%ndims)
            call get_local_sizes_private(self%pencils, out_starts=out_starts, out_counts=out_counts, alloc_size=alloc_size, is_y_slab=self%is_y_slab)
            if ( present( alloc_size ) )  alloc_size = max(product(int(self%real_pencil%counts, int64)), 2 * alloc_size)
        class is (dtfft_plan_mixed_t)
            call get_local_sizes_private(self%pencils,in_starts,in_counts,out_starts,out_counts,is_y_slab=self%is_y_slab)
            if (self%transforms(1) == DTFFT_TRANSFORM_R2C .and. present(in_counts)) in_counts(1) = self%dims(1)
            if (present(alloc_size)) then
                block
                    integer :: axis
                    alloc_size = maxval(self%pencils%buffer_bytes(self%storage_size)) / self%get_element_size()
                    ! An R2C axis also needs space for its unreduced real input.
                    do axis = 1,self%ndims
                        if (self%transforms(axis) == DTFFT_TRANSFORM_R2C) alloc_size = max(alloc_size, &
                            int(self%dims(axis),int64)*product(int(self%pencils(axis)%counts(2:),int64)))
                    enddo
                end block
            endif
        class default
            call get_local_sizes_private(self%pencils, in_starts, in_counts, out_starts, out_counts, alloc_size, is_y_slab=self%is_y_slab)
        endselect
    end subroutine get_local_sizes_internal

    function get_alloc_size(self, error_code) result(alloc_size)
    !! Wrapper around ``get_local_sizes`` to obtain number of elements only
        class(dtfft_plan_t),        intent(in)  :: self
        !! Abstract plan
        integer(int32), optional,   intent(out) :: error_code
        !! Optional error code returned to user
        integer(int64)                          :: alloc_size
        !! Minimal number of elements required to execute plan

        call self%get_local_sizes(alloc_size=alloc_size, error_code=error_code)
    end function get_alloc_size

    integer(int32) function create_private(self, sngl_type, sngl_storage_size, dbl_type, dbl_storage_size, dims, pencil, &
        comm, kinds, sngl_type_init, sngl_storage_size_init, dbl_type_init, dbl_storage_size_init, transforms)
    !! Creates core
        class(dtfft_plan_t),              intent(inout) :: self
        !! Abstract plan
        TYPE_MPI_DATATYPE,                intent(in)    :: sngl_type
        !! MPI_Datatype for single precision plan
        integer(int64),                   intent(in)    :: sngl_storage_size
        !! Number of bytes needed to store single element (single precision)
        TYPE_MPI_DATATYPE,                intent(in)    :: dbl_type
        !! MPI_Datatype for double precision plan
        integer(int64),                   intent(in)    :: dbl_storage_size
        !! Number of bytes needed to store single element (double precision)
        integer(int32),         optional, intent(in)    :: dims(:)
        !! Global dimensions of transform
        type(dtfft_pencil_t),   optional, intent(in)    :: pencil
        !! Pencil of local portion of data
        TYPE_MPI_COMM,          optional, intent(in)    :: comm
        !! User-defined communicator
        type(dtfft_r2r_kind_t), optional, intent(in)    :: kinds(:)
        !! Kinds of R2R transform
        TYPE_MPI_DATATYPE,      optional, intent(in)    :: sngl_type_init
        !! MPI_Datatype for single precision plan (should be passed only for R2C plans)
        integer(int64),         optional, intent(in)    :: sngl_storage_size_init
        !! Number of bytes needed to store single element (single precision) (should be passed only for R2C plans)
        TYPE_MPI_DATATYPE,      optional, intent(in)    :: dbl_type_init
        !! MPI_Datatype for double precision plan (should be passed only for R2C plans)
        integer(int64),         optional, intent(in)    :: dbl_storage_size_init
        !! Number of bytes needed to store single element (double precision) (should be passed only for R2C plans)
        type(dtfft_transform_t), optional, intent(in) :: transforms(:)
#define __FUNC__ create_private
        TYPE_MPI_DATATYPE       :: base_dtype           !! MPI_Datatype for current precision
        integer(int64)          :: base_storage         !! Number of bytes needed to store single element
        TYPE_MPI_COMM           :: comm_                !! MPI Communicator
        integer(int8)           :: d                    !! Counter
        integer(int32)          :: ierr
        TYPE_MPI_DATATYPE       :: base_dtype_init      !! MPI_Datatype for R2C initial precision
        integer(int64)          :: base_storage_init    !! Number of bytes needed to store single element for R2C initial precision

        create_private = DTFFT_SUCCESS
        OPTVAL(comm_, MPI_COMM_WORLD, comm)
        self%is_hybrid = .false.
#ifdef DTFFT_WITH_CUDA
        self%is_hybrid = .not. is_same_value(int(self%platform%val, int32), comm_)
#endif
        block
            type(dtfft_backend_t) :: backend

            backend = get_conf_backend()
            if ( self%is_loading ) backend = self%plan%get_backend()
            CHECK_INTERNAL_CALL( check_collective_backend(backend, self%is_hybrid, comm_, "backend") )
        end block

        base_storage = -1
        select case ( self%precision%val )
        case ( DTFFT_SINGLE%val )
            base_storage = sngl_storage_size
            base_dtype = sngl_type
        case ( DTFFT_DOUBLE%val )
            base_storage = dbl_storage_size
            base_dtype = dbl_type
        case default
            INTERNAL_ERROR("unknown precision")
        endselect
        self%storage_size = base_storage

        if ( present(sngl_type_init) ) then
            select case ( self%precision%val )
            case ( DTFFT_SINGLE%val )
                base_storage_init = sngl_storage_size_init
                base_dtype_init = sngl_type_init
            case ( DTFFT_DOUBLE%val )
                base_storage_init = dbl_storage_size_init
                base_dtype_init = dbl_type_init
            endselect
        else
            base_storage_init = base_storage
            base_dtype_init = base_dtype
        endif

        if ( allocated(self%pencils) ) then
            do d = 1, size(self%pencils, kind=int8)
                call self%pencils(d)%destroy()
            enddo
            deallocate( self%pencils )
        endif

        if ( allocated(self%comms) ) then
        ! Can potentially leak some memory
            deallocate( self%comms )
        endif

        call self%plan%destroy()

        allocate(self%pencils(self%ndims))
        allocate(self%comms(self%ndims))

#ifdef DTFFT_WITH_CUDA
        CHECK_INTERNAL_CALL( check_plan_devices(self%platform, comm_) )
        if ( self%platform == DTFFT_PLATFORM_CUDA ) self%stream = get_conf_stream()
#endif

        if ( allocated(self%r2r_kinds) ) deallocate( self%r2r_kinds )
        if ( present(kinds) ) allocate( self%r2r_kinds, source=kinds )

        self%is_reshape_enabled = .false.
        self%is_final_reshape_enabled = .false.
        self%exchange_needs_aux = .false.
        self%is_custom_pencil = present(pencil)
        call self%user_pencil%destroy()
        if ( present(pencil) ) then
            ! Remember the decomposition as given, so that `save`/`load` can feed the
            ! identical input back into this very function
            self%user_pencil%rank = pencil%ndims
            self%user_pencil%aligned_dim = 1_int8
            self%user_pencil%is_even = .false.
            self%user_pencil%is_distributed = .false.
            allocate( self%user_pencil%starts, source=pencil%starts )
            allocate( self%user_pencil%counts, source=pencil%counts )
        endif

        if ( present(pencil) ) then
        block
            integer(int32), allocatable :: fixed_dims(:)
            type(pencil_init) :: ipencil, opencil
            integer(int32) :: fsize
            type(pencil_) :: temp_pencil
            type(dtfft_backend_t) :: backend
            logical :: interleaved_output

            CHECK_INTERNAL_CALL( ipencil%create(pencil, comm_) )
            call MPI_Comm_size(ipencil%comms(1), fsize, ierr)
            if ( .not. is_same_value(merge(1_int32, 0_int32, fsize > 1), comm_) ) then
                call ipencil%destroy()
                create_private = DTFFT_ERROR_INVALID_CART_COMM
                return
            endif
            if ( fsize > 1 ) then
                backend = get_conf_reshape_backend()
                if ( self%is_loading ) backend = self%rplan%get_backend()
                create_private = check_collective_backend(backend, self%is_hybrid, comm_, "reshape_backend")
                if ( create_private /= DTFFT_SUCCESS ) then
                    call ipencil%destroy()
                    return
                endif
                if ( .not. self%is_loading ) then
                    if ( .not. is_same_value(merge(1_int32, 0_int32, get_conf_fourier_reshape_enabled()), comm_) ) then
                        WRITE_ERROR("Ranks must agree on enable_fourier_reshape")
                        call ipencil%destroy()
                        create_private = DTFFT_ERROR_INVALID_USAGE
                        return
                    endif
                endif
            endif
            ! After creating internal pencil and validating user passed pencil
            ! We finally know global dimensions `dims`
            allocate( self%dims, source=ipencil%dims )
            allocate( fixed_dims, source=self%dims )

            select type( self )
            class is ( dtfft_plan_r2c_t )
                fixed_dims(1) = fixed_dims(1) / 2 + 1
            endselect

            if ( fsize > 1 ) then
                self%is_reshape_enabled = .true.

                create_private = opencil%from_bricks(self%platform, ipencil, comm_)
                if ( create_private /= DTFFT_SUCCESS ) then
                    call ipencil%destroy()
                    return
                endif

                select type( self )
                class is ( dtfft_plan_r2c_t )
                    opencil%counts(1) = fixed_dims(1)
                endselect

                create_private = self%plan%create(self%platform, fixed_dims, comm_, self%effort, base_dtype, &
                    base_storage, self%is_hybrid, self%comm, self%comms, self%pencils, opencil, transforms)
                if ( create_private /= DTFFT_SUCCESS ) then
                    call opencil%destroy()
                    call ipencil%destroy()
                    return
                endif

                interleaved_output = .false.
                select type( self )
                class is ( dtfft_plan_r2c_t )
                    opencil%counts(1) = self%dims(1)
                    call self%real_pencil%create(self%ndims, 1_int8, self%dims, self%comms, lstarts=opencil%starts, lcounts=opencil%counts)
                    temp_pencil = self%pencils(1)
                    self%pencils(1) = self%real_pencil
                class is (dtfft_plan_mixed_t)
                    interleaved_output = self%interleaved_output
                    temp_pencil = self%pencils(1)
                    if (transforms(1) == DTFFT_TRANSFORM_R2C) then
                        self%pencils(1)%counts(1) = self%dims(1)
                        self%pencils(1)%format = DTFFT_FORMAT_REAL
                    endif
                endselect
                call opencil%destroy()

                create_private = self%rplan%create(self%platform, ipencil, self%pencils, comm_, self%comms, base_dtype, base_storage, &
                    self%effort, self%plan%get_backend(), base_dtype_init, base_storage_init, self%is_hybrid, self%bricks, &
                    self%is_final_reshape_enabled, interleaved_output=interleaved_output)
                if ( create_private /= DTFFT_SUCCESS ) then
                    call self%plan%destroy()
                    do d = 1, self%ndims
                        call MPI_Comm_free(self%comms(d), ierr)
                    enddo
                    call MPI_Comm_free(self%comm, ierr)
                    call ipencil%destroy()
                    return
                endif

                select type( self )
                class is ( dtfft_plan_r2c_t )
                    self%pencils(1) = temp_pencil
                class is (dtfft_plan_mixed_t)
                    self%pencils(1) = temp_pencil
                endselect

            ! print*,'brick1 = ',self%bricks(1)%starts,self%bricks(1)%counts
            ! select type( self )
            ! class is ( dtfft_plan_r2c_t )
            !   print*,'real pencil = ',self%real_pencil%starts,self%real_pencil%counts
            ! endselect
            ! print*,'pencils1 = ',self%pencils(1)%starts,self%pencils(1)%counts
            ! print*,'pencils2 = ',self%pencils(2)%starts,self%pencils(2)%counts
            ! if ( self%ndims == 3 ) print*,'pencils3 = ',self%pencils(3)%starts,self%pencils(3)%counts
            ! print*,'brick2 = ',self%bricks(2)%starts,self%bricks(2)%counts

            else
                select type( self )
                class is ( dtfft_plan_r2c_t )
                    ipencil%counts(1) = fixed_dims(1)
                endselect

                create_private = self%plan%create(self%platform, fixed_dims, comm_, self%effort, base_dtype, base_storage, self%is_hybrid, &
                    self%comm, self%comms, self%pencils, ipencil, transforms)
                if ( create_private /= DTFFT_SUCCESS ) then
                    call ipencil%destroy()
                    return
                endif

                block
                    select type( self )
                    class is ( dtfft_plan_r2c_t )
                        ipencil%counts(1) = self%dims(1)
                        call self%real_pencil%create(self%ndims, 1_int8, self%dims, self%comms, lstarts=ipencil%starts, lcounts=ipencil%counts)
                    endselect
                endblock
            endif
            deallocate( fixed_dims )
            call ipencil%destroy()
        endblock
        else
            CHECK_INTERNAL_CALL( self%plan%create(self%platform, dims, comm_, self%effort, base_dtype, base_storage, self%is_hybrid, \
                self%comm, self%comms, self%pencils, transforms=transforms) )
        endif

        block
            integer(int32) :: local_aux_required(2), global_aux_required(2)

            local_aux_required(CHECK_AUX_CALLED_BY_TRANSPOSE) = merge(1, 0, self%plan%is_aux_needed())
            local_aux_required(CHECK_AUX_CALLED_BY_RESHAPE) = merge(1, 0, self%rplan%is_aux_needed())
            call MPI_Allreduce(local_aux_required, global_aux_required, 2, MPI_INTEGER4, MPI_MAX, self%comm, ierr)
            self%exchange_needs_aux = global_aux_required /= 0
        endblock

        self%is_z_slab = self%plan%get_z_slab()
        self%is_y_slab = self%plan%get_y_slab()
        if ( self%is_final_reshape_enabled .and. self%is_z_slab ) self%is_final_reshape_enabled = .false.

        if ( allocated( self%grid_dims ) ) deallocate( self%grid_dims )
        allocate( self%grid_dims(self%ndims) )
        do d = 1, self%ndims
            call MPI_Comm_size(self%comms(d), self%grid_dims(d), ierr)
        enddo
        call self%alloc_fft_plans(kinds)

#ifdef DTFFT_WITH_CUDA
        if ( self%is_hybrid ) then
            block
                integer(int32) :: comm_size, i
                integer(int32) :: local_values(2)
                integer(int32), allocatable :: values(:,:), unique_values(:)

                local_values = [int(self%platform%val, int32), int(self%executor%val, int32)]
                call MPI_Comm_size(comm_, comm_size, ierr)
                allocate(values(2, comm_size))
                call MPI_Allgather(local_values, size(local_values), MPI_INTEGER4, &
                                   values, size(local_values), MPI_INTEGER4, comm_, ierr)

                call get_unique(values(1,:), unique_values)
                self%hybrid_platforms = [(dtfft_platform_t(unique_values(i)), i = 1, size(unique_values))]
                call get_unique(values(2,:), unique_values)
                self%hybrid_ffts = [(dtfft_executor_t(unique_values(i)), i = 1, size(unique_values))]
            end block
        endif
#endif

        self%is_aux_alloc = .false.
#undef __FUNC__
    end function create_private

    integer(int32) function check_plan_args(self, dims, pencil, comm, precision, effort, executor, kinds, transforms) result(error_code)
    !! Validates constructor arguments on all ranks before creating the plan.
        class(dtfft_plan_t),               intent(inout) :: self
        integer(int32),          optional, intent(in)    :: dims(:)
        type(dtfft_pencil_t),    optional, intent(in)    :: pencil
        TYPE_MPI_COMM,           optional, intent(in)    :: comm
        type(dtfft_precision_t), optional, intent(in)    :: precision
        type(dtfft_effort_t),    optional, intent(in)    :: effort
        type(dtfft_executor_t),  optional, intent(in)    :: executor
        type(dtfft_r2r_kind_t),  optional, intent(in)    :: kinds(:)
        type(dtfft_transform_t), optional, intent(in)    :: transforms(:)
        TYPE_MPI_COMM :: comm_

        CHECK_CALL( init_internal(), error_code )
        OPTVAL(comm_, MPI_COMM_WORLD, comm)
        if ( GET_MPI_VALUE(comm_) == GET_MPI_VALUE(MPI_COMM_NULL) ) then
            error_code = DTFFT_ERROR_INVALID_COMM_TYPE
            return
        endif
        CHECK_CALL( self%check_create_args(dims, pencil, comm, precision, effort, executor, kinds, transforms), error_code )
        CHECK_CALL( check_collective_plan_args(self, comm_, present(pencil), kinds, transforms), error_code )
    end function check_plan_args

    integer(int32) function check_collective_plan_args(self, comm, with_pencil, kinds, transforms) result(error_code)
        class(dtfft_plan_t), intent(in) :: self
        TYPE_MPI_COMM,       intent(in) :: comm
        logical,             intent(in) :: with_pencil
        type(dtfft_r2r_kind_t), optional, intent(in) :: kinds(:)
        type(dtfft_transform_t), optional, intent(in) :: transforms(:)
        type(plan_kind_t) :: plan_kind
        type(dtfft_transpose_mode_t)                  :: transpose_mode
        integer(int32), allocatable                   :: temp(:)
        type(dtfft_format_t) :: formats(0:self%ndims) !! Input and per-axis formats used to validate collective settings.
        integer(int32) :: i

        error_code = DTFFT_SUCCESS
        plan_kind = get_plan_kind(self)
        if ( .not. is_same_value([merge(1_int32, 0_int32, plan_kind == PLAN_R2C), &
                                  merge(1_int32, 0_int32, plan_kind == PLAN_R2R), int(self%ndims, int32), &
                                  merge(1_int32, 0_int32, present(transforms)), &
                                  merge(1_int32, 0_int32, with_pencil), &
                                  merge(1_int32, 0_int32, self%is_transpose_plan)], comm) ) then
            WRITE_ERROR("Ranks must agree on the plan type, dimension count and input layout")
            error_code = DTFFT_ERROR_INVALID_USAGE
            return
        endif
        if ( .not. is_same_value(self%precision%val, comm) ) then
            error_code = DTFFT_ERROR_INVALID_PRECISION
            return
        endif
        if ( .not. is_same_value(self%effort%val, comm) ) then
            error_code = DTFFT_ERROR_INVALID_EFFORT
            return
        endif
        if ( .not. with_pencil ) then
            if ( .not. is_same_value(self%dims, comm) ) then
                error_code = DTFFT_ERROR_INVALID_DIMENSION_SIZE
                return
            endif
        endif
        if ( present(transforms) ) then
            allocate(temp(size(transforms)))
            do i = 1, size(temp)
                temp(i) = transforms(i)%val
            enddo
            if ( .not. is_same_value(temp, comm) ) then
                error_code = DTFFT_ERROR_INVALID_USAGE
                return
            endif
            deallocate(temp)
            formats = mixed_pencil_formats(transforms)
            if ( .not. self%is_loading .and. .not. self%is_transpose_plan .and. &
                formats(self%ndims) == DTFFT_FORMAT_COMPLEX_PLANAR ) then
                if ( .not. is_same_value(merge(1_int32, 0_int32, get_conf_interleaved_output()), comm) ) then
                    WRITE_ERROR("Ranks must agree on interleaved_output")
                    error_code = DTFFT_ERROR_INVALID_USAGE
                    return
                endif
            endif
            if ( .not. self%is_transpose_plan .and. any(transforms == DTFFT_TRANSFORM_R2R) ) then
                allocate(temp(size(transforms)))
                do i = 1, size(temp)
                    temp(i) = kinds(i)%val
                enddo
                if ( .not. is_same_value(pack(temp, transforms == DTFFT_TRANSFORM_R2R), comm) ) then
                    error_code = DTFFT_ERROR_INVALID_USAGE
                    return
                endif
                deallocate(temp)
            endif
        else if ( plan_kind == PLAN_R2R .and. .not. self%is_transpose_plan ) then
            allocate(temp(size(kinds)))
            do i = 1, size(temp)
                temp(i) = kinds(i)%val
            enddo
            if ( .not. is_same_value(temp, comm) ) then
                error_code = DTFFT_ERROR_INVALID_R2R_KINDS
                return
            endif
            deallocate(temp)
        endif
        transpose_mode = get_conf_transpose_mode()
        if ( .not. is_same_value([int(transpose_mode%val, int32), &
                                  merge(1_int32, 0_int32, get_conf_z_slab_enabled()), &
                                  merge(1_int32, 0_int32, get_conf_y_slab_enabled())], comm) ) then
            WRITE_ERROR("Ranks must agree on transpose_mode and slab optimizations")
            error_code = DTFFT_ERROR_INVALID_USAGE
        endif
    end function check_collective_plan_args

    integer(int32) function check_collective_backend(backend, is_hybrid, comm, option_name) result(error_code)
        type(dtfft_backend_t), intent(in) :: backend
        logical,               intent(in) :: is_hybrid
        TYPE_MPI_COMM,         intent(in) :: comm
        character(len=*),      intent(in) :: option_name

        error_code = DTFFT_SUCCESS
        if ( .not. is_same_value(backend%val, comm) ) then
            WRITE_ERROR("Ranks must use the same "//option_name)
            error_code = DTFFT_ERROR_INVALID_BACKEND
        else if ( is_hybrid .and. .not. (is_backend_mpi(backend) .or. backend == DTFFT_BACKEND_ADAPTIVE) ) then
            WRITE_ERROR("Hybrid "//option_name//" must be an MPI backend or ADAPTIVE")
            error_code = DTFFT_ERROR_INVALID_PLATFORM_BACKEND
        endif
    end function check_collective_backend

#ifdef DTFFT_WITH_CUDA
    integer(int32) function check_plan_devices(platform, comm) result(error_code)
        type(dtfft_platform_t), intent(in) :: platform
        TYPE_MPI_COMM,          intent(in) :: comm
        TYPE_MPI_COMM :: local_comm, gpu_comm
        integer(int32) :: n_devices, current_device, gpu_comm_size, color, ierr
        integer(int32), allocatable :: local_devices(:)

        error_code = DTFFT_SUCCESS
        call MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, local_comm, ierr)
        color = MPI_UNDEFINED
        if ( platform == DTFFT_PLATFORM_CUDA ) color = 0
        call MPI_Comm_split(local_comm, color, 0, gpu_comm, ierr)
        call MPI_Comm_free(local_comm, ierr)

        if ( platform == DTFFT_PLATFORM_CUDA ) then
            call MPI_Comm_size(gpu_comm, gpu_comm_size, ierr)
            allocate(local_devices(gpu_comm_size))

            current_device = -1
            ierr = cudaGetDeviceCount(n_devices)
            if ( ierr == cudaSuccess ) then
                if ( n_devices >= gpu_comm_size ) then
                    ierr = cudaGetDevice(current_device)
                    if ( ierr /= cudaSuccess ) current_device = -1
                endif
            endif
            call MPI_Allgather(current_device, 1, MPI_INTEGER, local_devices, 1, MPI_INTEGER, gpu_comm, ierr)
            if ( any(local_devices < 0) .or. count_unique(local_devices) /= gpu_comm_size ) then
                error_code = DTFFT_ERROR_GPU_NOT_SET
            endif
            call MPI_Comm_free(gpu_comm, ierr)
        endif
        ALL_REDUCE_INPLACE(error_code, MPI_INTEGER, MPI_MAX, comm, ierr)
    end function check_plan_devices
#endif

    integer(int32) function check_create_args(self, dims, pencil, comm, precision, effort, executor, kinds, transforms)
    !! Check arguments provided by user and sets private variables
        class(dtfft_plan_t),                intent(inout) :: self
        !! Abstract plan
        integer(int32),         optional,   intent(in)    :: dims(:)
        !! Global dimensions of transform
        type(dtfft_pencil_t),   optional,   intent(in)    :: pencil
        !! Pencil of local portion of data
        TYPE_MPI_COMM,          optional,   intent(in)    :: comm
        !! Optional MPI Communicator
        type(dtfft_precision_t),optional,   intent(in)    :: precision
        !! Precision of transform: `DTFFT_SINGLE` or `DTFFT_DOUBLE`
        type(dtfft_effort_t),   optional,   intent(in)    :: effort
        !! Effort level for the plan creation
        type(dtfft_executor_t), optional,   intent(in)    :: executor
        !! Type of External FFT Executor
        type(dtfft_r2r_kind_t), optional,   intent(in)    :: kinds(:)
        !! Kinds of R2R transform
        type(dtfft_transform_t), optional,   intent(in)    :: transforms(:)
        !! Transform for each axis of a mixed plan
#define __FUNC__ check_create_args
        integer(int32)          :: ierr             !! Error code
        integer(int32)          :: top_type         !! MPI Comm topology type
        integer(int32)          :: dim              !! Counter
        logical :: needs_r2r_kinds

        check_create_args = DTFFT_ERROR_PLAN_IS_CREATED
        if ( self%is_created ) return
        needs_r2r_kinds = .false.
        select type ( self )
        class is ( dtfft_plan_mixed_t )
            if ( allocated(self%internal_plan) ) return
        class is ( dtfft_plan_r2r_t )
            needs_r2r_kinds = .true.
        end select
        check_create_args = DTFFT_SUCCESS
        if ( .not. self%is_loading ) then
            self%platform = get_conf_platform()
        endif
#ifdef DTFFT_DEBUG
        if ( .not.present(dims) .and. .not.present(pencil) ) then
            INTERNAL_ERROR(".not.present(dims) .and. .not.present(pencil)")
        endif
        if ( present(dims) .and. present(pencil) ) then
            INTERNAL_ERROR("present(dims) .and. present(pencil)")
        endif
#endif
        if ( allocated(self%dims) ) deallocate(self%dims)
        if ( present(dims) ) then
            if ( size(dims) > huge(self%ndims) ) then
                check_create_args = DTFFT_ERROR_INVALID_N_DIMENSIONS
                return
            endif
            self%ndims = size(dims, kind=int8)
            CHECK_INPUT_PARAMETER(self%ndims, is_valid_dimension, DTFFT_ERROR_INVALID_N_DIMENSIONS)
            if ( any(dims <= 0) ) then
                check_create_args = DTFFT_ERROR_INVALID_DIMENSION_SIZE
                return
            endif
            allocate( self%dims, source=dims )
        else
            CHECK_INTERNAL_CALL( pencil%check_shape() )
            self%ndims = size(pencil%starts, kind=int8)
        endif

        if ( present(comm) ) then
            call MPI_Topo_test(comm, top_type, ierr)
            CHECK_INPUT_PARAMETER(top_type, is_valid_comm_type, DTFFT_ERROR_INVALID_COMM_TYPE)
        endif

        self%precision = DTFFT_DOUBLE
        if ( present(precision) ) then
            CHECK_INPUT_PARAMETER(precision, is_valid_precision, DTFFT_ERROR_INVALID_PRECISION)
            self%precision = precision
        endif

        self%effort = DTFFT_ESTIMATE
        if ( present(effort) .and. .not. self%is_loading ) then
            CHECK_INPUT_PARAMETER(effort, is_valid_effort, DTFFT_ERROR_INVALID_EFFORT)
            self%effort = effort
        endif

        self%is_transpose_plan = .false.
        self%executor = DTFFT_EXECUTOR_NONE
        if ( present(executor) ) then
            CHECK_INPUT_PARAMETER(executor, is_valid_executor, DTFFT_ERROR_INVALID_EXECUTOR)
#ifdef DTFFT_WITH_CUDA
            if ( self%platform == DTFFT_PLATFORM_HOST ) then
                CHECK_INPUT_PARAMETER(executor, is_host_executor, DTFFT_ERROR_INVALID_PLATFORM_EXECUTOR)
            else if ( self%platform == DTFFT_PLATFORM_CUDA  ) then
# ifdef DTFFT_WITH_MOCK_ENABLED
                CHECK_INPUT_PARAMETER(executor, is_host_executor, DTFFT_ERROR_INVALID_PLATFORM_EXECUTOR)
# else
                CHECK_INPUT_PARAMETER(executor, is_cuda_executor, DTFFT_ERROR_INVALID_PLATFORM_EXECUTOR)
# endif
            endif
#endif
            self%executor = executor
        endif
        if ( self%executor == DTFFT_EXECUTOR_NONE ) self%is_transpose_plan = .true.

        if ( present(transforms) ) then
            if ( size(transforms) /= self%ndims ) then
                check_create_args = DTFFT_ERROR_INVALID_N_DIMENSIONS
                return
            endif
            if (all(transforms == DTFFT_TRANSFORM_NONE)) then
                check_create_args = DTFFT_ERROR_INVALID_USAGE
                return
            endif
            do dim = 1, self%ndims
                CHECK_INPUT_PARAMETER(transforms(dim), is_valid_transform_type, DTFFT_ERROR_INVALID_USAGE)
                if ( transforms(dim) == DTFFT_TRANSFORM_R2C .and. &
                     any(transforms(:dim-1) == DTFFT_TRANSFORM_C2C .or. transforms(:dim-1) == DTFFT_TRANSFORM_R2C) ) then
                    check_create_args = DTFFT_ERROR_INVALID_USAGE
                    return
                endif
            enddo
            needs_r2r_kinds = any(transforms == DTFFT_TRANSFORM_R2R)
        endif
        if ( needs_r2r_kinds .and. .not. self%is_transpose_plan ) then
            if ( .not. present(kinds) ) then
                check_create_args = DTFFT_ERROR_MISSING_R2R_KINDS
                return
            endif
            if ( size(kinds) < self%ndims .or. (present(transforms) .and. size(kinds) /= self%ndims) ) then
                check_create_args = DTFFT_ERROR_INVALID_R2R_KINDS
                return
            endif
            do dim = 1, self%ndims
                if ( present(transforms) ) then
                    if ( transforms(dim) /= DTFFT_TRANSFORM_R2R ) cycle
                endif
                CHECK_INPUT_PARAMETER(kinds(dim), is_valid_r2r_kind, DTFFT_ERROR_INVALID_R2R_KINDS)
            enddo
        endif
#undef __FUNC__
    end function check_create_args

    subroutine alloc_fft_plans(self, kinds)
    !! Allocates [[abstract_executor]] with required FFT class
    !! and populates [[dtfft_plan_t(type):fft_mapping]] with similar FFT ids
        class(dtfft_plan_t),              intent(inout) :: self
        !! Abstract plan
        type(dtfft_r2r_kind_t), optional, intent(in)    :: kinds(:)
        !! Kinds of R2R transform
        integer(int8)                                   :: dim, dim2
        !! Counters
        type(dtfft_r2r_kind_t),           allocatable   :: kinds_(:)
        !! Dummy kinds

        if ( self%is_transpose_plan ) return

        allocate(self%fft(self%ndims))
        allocate(self%fft_mapping(self%ndims))

        do dim = 1, self%ndims
            self%fft_mapping(dim) = dim

            call allocate_executor(self%executor, self%fft(dim)%fft)
            if ( .not. allocated( self%fft(dim)%fft ) ) then
                INTERNAL_ERROR("Executor type unrecognized")
            endif
        enddo
        select type (self)
        class is (dtfft_plan_mixed_t)
            return
        end select
        if( self%is_z_slab .or. self%is_y_slab ) return

        allocate(kinds_(self%ndims))
        kinds_(:) = dtfft_r2r_kind_t(-1); if ( present(kinds) ) kinds_(:) = kinds(:)
        ! Searching for similar FFT transforms in order to reduce time of plan creation
        ! and reduce memory usage
        ! Most profitable in GPU build
        do dim = 1_int8, self%ndims
            do dim2 = 1_int8, dim - 1_int8
                if ( dim == dim2 ) cycle
                select type ( self )
                class is ( dtfft_plan_r2c_t )
                    if ( dim2 == 1 ) cycle
                endselect
                if ( self%pencils(dim)%counts(1) == self%pencils(dim2)%counts(1)                    &
                    .and. product(self%pencils(dim)%counts) == product(self%pencils(dim2)%counts)  &
                    .and. kinds_(dim) == kinds_(dim2) ) then
                    self%fft_mapping(dim) = dim2
                endif
            enddo
        enddo
        deallocate(kinds_)
    end subroutine alloc_fft_plans

    subroutine check_aux(self, aux, called_by, aux_ptr, aux2_ptr)
    !! Checks if aux buffer was passed by user and if not will allocate one internally
        class(dtfft_plan_t),            intent(inout) :: self
        !! Abstract plan
        type(c_ptr),                    intent(in)    :: aux
        !! Optional auxiliary buffer.
        integer(int32),                 intent(in)    :: called_by
        !! Indicates which function called `check_aux` for correct allocation
        type(c_ptr),                    intent(out)   :: aux_ptr
        !! Auxiliary buffer pointer
        type(c_ptr),                    intent(out)   :: aux2_ptr
        !! Second Auxiliary buffer pointer (used transpose/reshape operations)
        integer(int64)                                :: alloc_size
        !! Number of bytes to allocate
        integer(int32) :: ierr

        aux_ptr = aux
        aux2_ptr = c_null_ptr
        if (called_by /= CHECK_AUX_CALLED_BY_EXECUTE) then
            ! All ranks must agree before skipping a potentially collective allocation.
            if (.not. self%exchange_needs_aux(called_by)) return
        endif

        if (self%is_aux_alloc) then
            aux_ptr = self%aux_ptr
        else if (is_null_ptr(aux)) then
            alloc_size = self%get_aux_bytes()
            WRITE_DEBUG("Allocating auxiliary buffer of "//to_str(alloc_size)//" bytes")
            self%aux_ptr = self%mem_alloc_ptr(alloc_size, ierr);  DTFFT_CHECK(ierr)
            self%is_aux_alloc = .true.
            aux_ptr = self%aux_ptr
        endif
        if (called_by == CHECK_AUX_CALLED_BY_EXECUTE .and. any(self%exchange_needs_aux)) then
            aux2_ptr = ptr_offset(aux_ptr, fft_workspace_bytes(self))
        endif
    end subroutine check_aux

    subroutine create_r2r(self, dims, kinds, comm, precision, effort, executor, error_code)
    !! R2R Plan Constructor
        class(dtfft_plan_r2r_t),          intent(inout) :: self
        !! R2R Plan
        integer(int32),                   intent(in)    :: dims(:)
        !! Global dimensions of transform
        type(dtfft_r2r_kind_t), optional, intent(in)    :: kinds(:)
        !! Kinds of R2R transform
        TYPE_MPI_COMM,          optional, intent(in)    :: comm
        !! Communicator
        type(dtfft_precision_t),optional, intent(in)    :: precision
        !! Presicion of Transform
        type(dtfft_effort_t),   optional, intent(in)    :: effort
        !! Effort level for the plan creation
        type(dtfft_executor_t), optional, intent(in)    :: executor
        !! Type of External FFT Executor
        integer(int32),         optional, intent(out)   :: error_code
        !! Optional Error Code returned to user
        integer(int32)          :: ierr               !! Error code

        CHECK_OPTIONAL_CALL( self%create_r2r_internal(dims=dims, kinds=kinds, comm=comm,precision=precision, effort=effort, executor=executor) )
        if ( present( error_code ) ) error_code = DTFFT_SUCCESS
    end subroutine create_r2r

    subroutine create_r2r_pencil(self, pencil, kinds, comm, precision, effort, executor, error_code)
    !! R2R Plan Constructor
        class(dtfft_plan_r2r_t),          intent(inout) :: self
        !! R2R Plan
        type(dtfft_pencil_t),             intent(in)    :: pencil
        !! Local pencil of data to be transformed
        type(dtfft_r2r_kind_t), optional, intent(in)    :: kinds(:)
        !! Kinds of R2R transform
        TYPE_MPI_COMM,          optional, intent(in)    :: comm
        !! Communicator
        type(dtfft_precision_t),optional, intent(in)    :: precision
        !! Presicion of Transform
        type(dtfft_effort_t),   optional, intent(in)    :: effort
        !! Effort level for the plan creation
        type(dtfft_executor_t), optional, intent(in)    :: executor
        !! Type of External FFT Executor
        integer(int32),         optional, intent(out)   :: error_code
        !! Optional Error Code returned to user
        integer(int32)          :: ierr               !! Error code

        CHECK_OPTIONAL_CALL( self%create_r2r_internal(pencil=pencil, kinds=kinds, comm=comm, precision=precision, effort=effort, executor=executor) )
        if ( present( error_code ) ) error_code = DTFFT_SUCCESS
    end subroutine create_r2r_pencil

    integer(int32) function create_r2r_internal(self, dims, pencil, kinds, comm, precision, effort, executor)
    !! Creates plan for R2R plans
        class(dtfft_plan_r2r_t),          intent(inout) :: self
        !! R2R Plan
        integer(int32),         optional, intent(in)    :: dims(:)
        !! Global dimensions of transform
        type(dtfft_pencil_t),   optional, intent(in)    :: pencil
        !! Pencil of data to be transformed
        type(dtfft_r2r_kind_t), optional, intent(in)    :: kinds(:)
        !! Kinds of R2R transform
        TYPE_MPI_COMM,          optional, intent(in)    :: comm
        !! Communicator
        type(dtfft_precision_t),optional, intent(in)    :: precision
        !! Presicion of Transform
        type(dtfft_effort_t),   optional, intent(in)    :: effort
        !! Effort level for the plan creation
        type(dtfft_executor_t), optional, intent(in)    :: executor
        !! Type of External FFT Executor
#define __FUNC__ create_r2r_internal
        type(fft_rank_t)        :: fft_rank           !! Rank of FFT transform
        integer(int32)          :: dim                !! Counter
        type(dtfft_r2r_kind_t)  :: r2r_kinds(2)       !! Transposed Kinds of R2R transform

        CHECK_INTERNAL_CALL( check_plan_args(self, dims, pencil, comm, precision, effort, executor, kinds) )

        PHASE_BEGIN("dtfft_create_r2r", COLOR_CREATE)
        CHECK_INTERNAL_CALL( self%create_private(MPI_REAL, FLOAT_STORAGE_SIZE, MPI_REAL8, DOUBLE_STORAGE_SIZE, \
            dims=dims, pencil=pencil, comm=comm, kinds=kinds) )

        if ( .not. self%is_transpose_plan ) then
            do dim = 1, self%ndims
                r2r_kinds(1) = kinds(dim)
                fft_rank = FFT_1D
                if ( self%is_z_slab .and. dim == 1 ) then
                    r2r_kinds(1) = kinds(2)
                    r2r_kinds(2) = kinds(1)
                    fft_rank = FFT_2D
                else if ( self%is_y_slab .and. dim == 2 ) then
                    r2r_kinds(1) = kinds(3)
                    r2r_kinds(2) = kinds(2)
                    fft_rank = FFT_2D
                endif
                if ( self%is_z_slab .and. dim == 2 ) cycle
                if ( self%is_y_slab .and. dim == 3 ) cycle
                CHECK_INTERNAL_CALL( self%fft(self%fft_mapping(dim))%fft%create(fft_rank, FFT_R2R, self%precision, \
                    real_pencil=self%pencils(dim), r2r_kinds=r2r_kinds) )
            enddo
        endif
        self%is_created = .true.
        PHASE_END("dtfft_create_r2r")
#undef __FUNC__
    end function create_r2r_internal

    subroutine create_c2c(self, dims, comm, precision, effort, executor, error_code)
    !! C2C Plan Constructor
        class(dtfft_plan_c2c_t),          intent(inout) :: self
        !! C2C Plan
        integer(int32),                   intent(in)    :: dims(:)
        !! Global dimensions of transform
        TYPE_MPI_COMM,          optional, intent(in)    :: comm
        !! Communicator
        type(dtfft_precision_t),optional, intent(in)    :: precision
        !! Presicion of Transform
        type(dtfft_effort_t),   optional, intent(in)    :: effort
        !! Effort level for the plan creation
        type(dtfft_executor_t), optional, intent(in)    :: executor
        !! Type of External FFT Executor
        integer(int32),         optional, intent(out)   :: error_code
        !! Optional Error Code returned to user
        integer(int32)                    :: ierr               !! Error code

        CHECK_OPTIONAL_CALL( self%create_c2c_internal(dims=dims, comm=comm, precision=precision, effort=effort, executor=executor) )
        if ( present( error_code ) ) error_code = DTFFT_SUCCESS
    end subroutine create_c2c

    subroutine create_c2c_pencil(self, pencil, comm, precision, effort, executor, error_code)
    !! C2C Plan Constructor
        class(dtfft_plan_c2c_t),          intent(inout) :: self
        !! C2C Plan
        type(dtfft_pencil_t),             intent(in)    :: pencil
        !! Local pencil of data to be transformed
        TYPE_MPI_COMM,          optional, intent(in)    :: comm
        !! Communicator
        type(dtfft_precision_t),optional, intent(in)    :: precision
        !! Presicion of Transform
        type(dtfft_effort_t),   optional, intent(in)    :: effort
        !! Effort level for the plan creation
        type(dtfft_executor_t), optional, intent(in)    :: executor
        !! Type of External FFT Executor
        integer(int32),         optional, intent(out)   :: error_code
        !! Optional Error Code returned to user
        integer(int32)                    :: ierr               !! Error code

        CHECK_OPTIONAL_CALL( self%create_c2c_internal(pencil=pencil, comm=comm, precision=precision, effort=effort, executor=executor) )
        if ( present( error_code ) ) error_code = DTFFT_SUCCESS
    end subroutine create_c2c_pencil

    integer(int32) function create_c2c_internal(self, dims, pencil, comm, precision, effort, executor)
    !! Private method that combines common logic for C2C plan creation
        class(dtfft_plan_c2c_t),          intent(inout) :: self
        !! C2C Plan
        integer(int32),         optional, intent(in)    :: dims(:)
        !! Global dimensions of transform
        type(dtfft_pencil_t),   optional, intent(in)    :: pencil
        !! Pencil of data to be transformed
        TYPE_MPI_COMM,          optional, intent(in)    :: comm
        !! Communicator
        type(dtfft_precision_t),optional, intent(in)    :: precision
        !! Presicion of Transform
        type(dtfft_effort_t),   optional, intent(in)    :: effort
        !! Effort level for the plan creation
        type(dtfft_executor_t), optional, intent(in)    :: executor
        !! Type of External FFT Executor
#define __FUNC__ create_c2c_internal

    CHECK_INTERNAL_CALL( check_plan_args(self, dims, pencil, comm, precision, effort, executor) )

    PHASE_BEGIN("dtfft_create_c2c", COLOR_CREATE)
    CHECK_INTERNAL_CALL( self%create_c2c_core(dims, pencil, comm) )
    self%is_created = .true.
    PHASE_END("dtfft_create_c2c")
#undef __FUNC__
    end function create_c2c_internal

    integer(int32) function create_c2c_core(self, dims, pencil, comm, sngl_type_init, sngl_storage_size_init, dbl_type_init, dbl_storage_size_init)
    !! Creates plan for both C2C and R2C
        class(dtfft_core_c2c),            intent(inout) :: self
        !! C2C Plan
        integer(int32),         optional, intent(in)    :: dims(:)
        !! Global dimensions of transform
        type(dtfft_pencil_t),   optional, intent(in)    :: pencil
        !! Pencil of data to be transformed
        TYPE_MPI_COMM,          optional, intent(in)    :: comm
        !! Communicator
        TYPE_MPI_DATATYPE,      optional, intent(in)    :: sngl_type_init
        !! MPI_Datatype for single precision plan (should be passed only for R2C plans)
        integer(int64),         optional, intent(in)    :: sngl_storage_size_init
        !! Number of bytes needed to store single element (single precision) (should be passed only for R2C plans)
        TYPE_MPI_DATATYPE,      optional, intent(in)    :: dbl_type_init
        !! MPI_Datatype for double precision plan (should be passed only for R2C plans)
        integer(int64),         optional, intent(in)    :: dbl_storage_size_init
        !! Number of bytes needed to store single element (double precision) (should be passed only for R2C plans)
#define __FUNC__ create_c2c_core
        integer(int8)           :: dim                  !! Counter
        integer(int8)           :: fft_start            !! 1 for c2c, 2 for r2c
        type(fft_rank_t)        :: fft_rank             !! Rank of FFT transform

        CHECK_INTERNAL_CALL( self%create_private(MPI_COMPLEX, COMPLEX_STORAGE_SIZE, MPI_DOUBLE_COMPLEX, DOUBLE_COMPLEX_STORAGE_SIZE, \
            dims=dims, pencil=pencil, comm=comm, sngl_type_init=sngl_type_init, \
            sngl_storage_size_init=sngl_storage_size_init, dbl_type_init=dbl_type_init, dbl_storage_size_init=dbl_storage_size_init) )

        if ( self%is_transpose_plan ) return
        fft_start = 1
        select type ( self )
        class is (dtfft_plan_r2c_t)
            fft_start = 2
        endselect
        do dim = fft_start, self%ndims
            fft_rank = FFT_1D
            if ( (self%is_z_slab .and. dim == 1) .or. (self%is_y_slab .and. dim == 2) ) fft_rank = FFT_2D
            if ( (self%is_z_slab .and. dim == 2) .or. (self%is_y_slab .and. dim == 3) ) cycle
            CHECK_INTERNAL_CALL( self%fft(self%fft_mapping(dim))%fft%create(fft_rank, FFT_C2C, self%precision, complex_pencil=self%pencils(dim)) )
        enddo
#undef __FUNC__
    end function create_c2c_core

    subroutine create_r2c(self, dims, comm, precision, effort, executor, error_code)
    !! R2C Generic Plan Constructor
        class(dtfft_plan_r2c_t),          intent(inout) :: self
        !! C2C Plan
        integer(int32),                   intent(in)    :: dims(:)
        !! Global dimensions of transform
        TYPE_MPI_COMM,          optional, intent(in)    :: comm
        !! Communicator
        type(dtfft_precision_t),optional, intent(in)    :: precision
        !! Presicion of Transform
        type(dtfft_effort_t),   optional, intent(in)    :: effort
        !! Effort level for the plan creation
        type(dtfft_executor_t), optional, intent(in)    :: executor
        !! Type of External FFT Executor
        integer(int32),         optional, intent(out)   :: error_code
        !! Optional Error Code returned to user
        integer(int32)                    :: ierr               !! Error code

        CHECK_OPTIONAL_CALL( self%create_r2c_internal(dims=dims, comm=comm, precision=precision, effort=effort, executor=executor) )
        if ( present( error_code ) ) error_code = DTFFT_SUCCESS
    end subroutine create_r2c

    subroutine create_r2c_pencil(self, pencil, comm, precision, effort, executor, error_code)
    !! R2C Plan Constructor with pencil
        class(dtfft_plan_r2c_t),          intent(inout) :: self
        !! R2C Plan
        type(dtfft_pencil_t),             intent(in)    :: pencil
        !! Local pencil of data to be transformed
        TYPE_MPI_COMM,          optional, intent(in)    :: comm
        !! Communicator
        type(dtfft_precision_t),optional, intent(in)    :: precision
        !! Presicion of Transform
        type(dtfft_effort_t),   optional, intent(in)    :: effort
        !! Effort level for the plan creation
        type(dtfft_executor_t), optional, intent(in)    :: executor
        !! Type of External FFT Executor
        integer(int32),         optional, intent(out)   :: error_code
        !! Optional Error Code returned to user
        integer(int32)                    :: ierr               !! Error code

        CHECK_OPTIONAL_CALL( self%create_r2c_internal(pencil=pencil, comm=comm, precision=precision, effort=effort, executor=executor) )
        if ( present( error_code ) ) error_code = DTFFT_SUCCESS
    end subroutine create_r2c_pencil

    integer(int32) function create_r2c_internal(self, dims, pencil, comm, precision, effort, executor)
    !! Private method that combines common logic for R2C plan creation
        class(dtfft_plan_r2c_t),          intent(inout) :: self
        !! R2C Plan
        integer(int32),         optional, intent(in)    :: dims(:)
        !! Global dimensions of transform
        type(dtfft_pencil_t),   optional, intent(in)    :: pencil
        !! Local pencil of data to be transformed
        TYPE_MPI_COMM,          optional, intent(in)    :: comm
        !! Communicator
        type(dtfft_precision_t),optional, intent(in)    :: precision
        !! Presicion of Transform
        type(dtfft_effort_t),   optional, intent(in)    :: effort
        !! Effort level for the plan creation
        type(dtfft_executor_t), optional, intent(in)    :: executor
        !! Type of External FFT Executor
#define __FUNC__ create_r2c_internal
        integer(int32),   allocatable     :: fixed_dims(:)      !! Fixed dimensions for R2C
        type(fft_rank_t)                  :: fft_rank           !! Rank of FFT transform

        CHECK_INTERNAL_CALL( check_plan_args(self, dims, pencil, comm, precision, effort, executor) )

        PHASE_BEGIN("dtfft_create_r2c", COLOR_CREATE)
        if ( present(dims) ) then
            allocate(fixed_dims, source=dims)
            fixed_dims(1) = int(dims(1) / 2, int32) + 1
            CHECK_INTERNAL_CALL( self%create_c2c_core(dims=fixed_dims, comm=comm, \
                sngl_type_init=MPI_REAL, sngl_storage_size_init=FLOAT_STORAGE_SIZE, dbl_type_init=MPI_REAL8, \
                dbl_storage_size_init=DOUBLE_STORAGE_SIZE) )
            deallocate( fixed_dims )

            call self%real_pencil%create(self%ndims, 1_int8, dims, self%comms)
        else
            ! Do not know global dimensions
            ! They are computed when private pencil is created
            CHECK_INTERNAL_CALL( self%create_c2c_core(pencil=pencil, comm=comm, \
                sngl_type_init=MPI_REAL, sngl_storage_size_init=FLOAT_STORAGE_SIZE, dbl_type_init=MPI_REAL8, \
                dbl_storage_size_init=DOUBLE_STORAGE_SIZE) )
        endif

        if ( .not. self%is_transpose_plan ) then
            fft_rank = FFT_1D;  if ( self%is_z_slab ) fft_rank = FFT_2D
            CHECK_INTERNAL_CALL( self%fft(1)%fft%create(fft_rank, FFT_R2C, self%precision, real_pencil=self%real_pencil, complex_pencil=self%pencils(1)) )
        endif
        PHASE_END("dtfft_create_r2c")
        self%is_created = .true.
#undef __FUNC__
    end function create_r2c_internal

    subroutine create_mixed(self, dims, transforms, kinds, comm, precision, effort, executor, error_code)
    !! Mixed Generic Plan Constructor
        class(dtfft_plan_mixed_t),        intent(inout) :: self
        !! Mixed Plan
        integer(int32),                   intent(in)    :: dims(:)
        !! Global dimensions of transform
        type(dtfft_transform_t),          intent(in)    :: transforms(:)
        !! Type of transforms to create
        type(dtfft_r2r_kind_t), optional, intent(in)    :: kinds(:)
        !! Kinds of R2R transform
        TYPE_MPI_COMM,          optional, intent(in)    :: comm
        !! Communicator
        type(dtfft_precision_t),optional, intent(in)    :: precision
        !! Presicion of Transform
        type(dtfft_effort_t),   optional, intent(in)    :: effort
        !! Effort level for the plan creation
        type(dtfft_executor_t), optional, intent(in)    :: executor
        !! Type of External FFT Executor
        integer(int32),         optional, intent(out)   :: error_code
        !! Optional Error Code returned to user
        integer(int32)                    :: ierr               !! Error code

        CHECK_OPTIONAL_CALL( self%create_mixed_internal(transforms, kinds=kinds, dims=dims, comm=comm, precision=precision, effort=effort, executor=executor) )
        if ( present( error_code ) ) error_code = DTFFT_SUCCESS
    end subroutine create_mixed

    subroutine create_mixed_pencil(self, pencil, transforms, kinds, comm, precision, effort, executor, error_code)
    !! Mixed Generic Plan Constructor
        class(dtfft_plan_mixed_t),        intent(inout) :: self
        !! Mixed Plan
        type(dtfft_pencil_t),             intent(in)    :: pencil
        !! Global dimensions of transform
        type(dtfft_transform_t),          intent(in)    :: transforms(:)
        !! Type of transforms to create
        type(dtfft_r2r_kind_t), optional, intent(in)    :: kinds(:)
        !! Kinds of R2R transform
        TYPE_MPI_COMM,          optional, intent(in)    :: comm
        !! Communicator
        type(dtfft_precision_t),optional, intent(in)    :: precision
        !! Presicion of Transform
        type(dtfft_effort_t),   optional, intent(in)    :: effort
        !! Effort level for the plan creation
        type(dtfft_executor_t), optional, intent(in)    :: executor
        !! Type of External FFT Executor
        integer(int32),         optional, intent(out)   :: error_code
        !! Optional Error Code returned to user
        integer(int32)                    :: ierr               !! Error code

        CHECK_OPTIONAL_CALL( self%create_mixed_internal(transforms, kinds=kinds, pencil=pencil, comm=comm, precision=precision, effort=effort, executor=executor) )
        if ( present( error_code ) ) error_code = DTFFT_SUCCESS
    end subroutine create_mixed_pencil

    integer(int32) function create_mixed_internal(self, transforms, kinds, dims, pencil, comm, precision, effort, executor)
    !! Selects a standard plan or creates the per-axis mixed transforms.
        class(dtfft_plan_mixed_t),        intent(inout) :: self
        !! Mixed Plan
        type(dtfft_transform_t),          intent(in)    :: transforms(:)
        !! Type of transforms to create
        type(dtfft_r2r_kind_t), optional, intent(in)    :: kinds(:)
        !! Kinds of R2R transform
        integer(int32),         optional, intent(in)    :: dims(:)
        !! Global dimensions of transform
        type(dtfft_pencil_t),   optional, intent(in)    :: pencil
        !! Local pencil of data to be transformed
        TYPE_MPI_COMM,          optional, intent(in)    :: comm
        !! Communicator
        type(dtfft_precision_t),optional, intent(in)    :: precision
        !! Presicion of Transform
        type(dtfft_effort_t),   optional, intent(in)    :: effort
        !! Effort level for the plan creation
        type(dtfft_executor_t), optional, intent(in)    :: executor
        !! Type of External FFT Executor
#define __FUNC__ create_mixed_internal
        integer :: d, ierr
        class(dtfft_plan_t), allocatable :: internal_plan
        type(fft_rank_t) :: fft_rank
        type(pencil_) :: layout
        type(dtfft_format_t) :: formats(0:size(transforms)) !! Input and per-axis formats for this plan.

        __FUNC__ = DTFFT_SUCCESS
        if ( size(transforms) > 0 .and. .not. self%is_created .and. .not. allocated(self%internal_plan) ) then
            if ( all(transforms == DTFFT_TRANSFORM_C2C) ) then
                allocate( dtfft_plan_c2c_t :: internal_plan )
            else if ( transforms(1) == DTFFT_TRANSFORM_R2C .and. all(transforms(2:) == DTFFT_TRANSFORM_C2C) ) then
                allocate( dtfft_plan_r2c_t :: internal_plan )
            else if ( all(transforms == DTFFT_TRANSFORM_R2R) ) then
                allocate( dtfft_plan_r2r_t :: internal_plan )
            endif
        endif

        if ( allocated(internal_plan) ) then
            select type ( plan => internal_plan )
            type is ( dtfft_plan_c2c_t )
                CHECK_INTERNAL_CALL( plan%create_c2c_internal(dims, pencil, comm, precision, effort, executor) )
            type is ( dtfft_plan_r2c_t )
                CHECK_INTERNAL_CALL( plan%create_r2c_internal(dims, pencil, comm, precision, effort, executor) )
            type is ( dtfft_plan_r2r_t )
                CHECK_INTERNAL_CALL( plan%create_r2r_internal(dims, pencil, kinds, comm, precision, effort, executor) )
            end select
            call move_alloc(internal_plan, self%internal_plan)
            self%is_created = .true.
            return
        endif

        CHECK_INTERNAL_CALL( check_plan_args(self, dims, pencil, comm, precision, effort, executor, kinds, transforms) )
        self%transforms = transforms
        formats = mixed_pencil_formats(transforms)
        self%real_input = formats(0) == DTFFT_FORMAT_REAL
        if ( .not. self%is_loading ) then
            self%interleaved_output = .not. self%is_transpose_plan .and. get_conf_interleaved_output() .and. &
                formats(self%ndims) == DTFFT_FORMAT_COMPLEX_PLANAR
        endif
        create_mixed_internal = self%create_private(MPI_COMPLEX, COMPLEX_STORAGE_SIZE, MPI_DOUBLE_COMPLEX, DOUBLE_COMPLEX_STORAGE_SIZE, &
            dims=dims, pencil=pencil, kinds=kinds, comm=comm, transforms=transforms)
        if (create_mixed_internal /= DTFFT_SUCCESS) return
        self%is_created = .true.
        if (self%is_transpose_plan) return
        if ( self%interleaved_output .and. .not. self%is_final_reshape_enabled ) then
            d = self%ndims
            if (self%is_y_slab) d = 2
            if (self%platform == DTFFT_PLATFORM_HOST) then
                allocate(kernel_host :: self%p2c, self%c2p)
#ifdef DTFFT_WITH_CUDA
            else
                allocate(kernel_device :: self%p2c, self%c2p)
#endif
            endif
            call self%p2c%create(self%pencils(d)%counts, self%effort, self%storage_size, KERNEL_COPY, &
                input_format=DTFFT_FORMAT_COMPLEX_PLANAR, output_format=DTFFT_FORMAT_COMPLEX_INTERLEAVED)
            call self%c2p%create(self%pencils(d)%counts, self%effort, self%storage_size, KERNEL_COPY, &
                input_format=DTFFT_FORMAT_COMPLEX_INTERLEAVED, output_format=DTFFT_FORMAT_COMPLEX_PLANAR)
        endif
        do d = 1, self%ndims
            if ((self%is_z_slab .and. d == 2) .or. (self%is_y_slab .and. d == 3)) cycle
            fft_rank = FFT_1D
            if ((self%is_z_slab .and. d == 1) .or. (self%is_y_slab .and. d == 2)) fft_rank = FFT_2D
            layout = self%pencils(d)
            select case (transforms(d)%val)
            case (DTFFT_TRANSFORM_NONE%val)
                create_mixed_internal = self%fft(d)%fft%create(fft_rank, FFT_NONE, self%precision, real_pencil=layout, platform=self%platform)
            case (DTFFT_TRANSFORM_R2R%val)
                create_mixed_internal = self%fft(d)%fft%create(fft_rank, FFT_R2R, self%precision, real_pencil=layout, &
                    r2r_kinds=kinds(d+fft_rank%val-1:d:-1))
            case (DTFFT_TRANSFORM_C2C%val)
                create_mixed_internal = self%fft(d)%fft%create(fft_rank, FFT_C2C, self%precision, complex_pencil=layout)
            case (DTFFT_TRANSFORM_R2C%val)
                ! fixing `real` input layout
                layout%counts(1) = self%dims(d)
                create_mixed_internal = self%fft(d)%fft%create(fft_rank, FFT_R2C, self%precision, real_pencil=layout, complex_pencil=self%pencils(d))
            end select
            ALL_REDUCE_INPLACE(create_mixed_internal, MPI_INTEGER, MPI_MAX, self%comm, ierr)
            if (create_mixed_internal /= DTFFT_SUCCESS) then
                call self%destroy()
                return
            endif
        enddo
    end function create_mixed_internal

    function mem_alloc_ptr(self, alloc_bytes, error_code) result(ptr)
    !! Allocates memory specific for this plan
        class(dtfft_plan_t), target,        intent(inout) :: self
        !! Abstract plan
        integer(int64),             intent(in)    :: alloc_bytes
        !! Number of bytes to allocate
        type(c_ptr)                               :: ptr
        !! Allocated pointer
        integer(int32), optional,   intent(out)   :: error_code
        !! Optional error code returned to user
        integer(int32)  :: ierr     !! Error code

        class(dtfft_plan_t), pointer :: plan

        plan => effective_plan(self)
        ierr = DTFFT_SUCCESS
        ptr = c_null_ptr
        if ( .not. plan%is_created ) ierr = DTFFT_ERROR_PLAN_NOT_CREATED
        CHECK_ERROR_AND_RETURN
        if ( alloc_bytes < FLOAT_STORAGE_SIZE ) ierr = DTFFT_ERROR_INVALID_ALLOC_BYTES
        CHECK_ERROR_AND_RETURN

        if ( plan%platform == DTFFT_PLATFORM_HOST ) then
            if( plan%is_transpose_plan ) then
                ptr = mem_alloc_host(alloc_bytes)
            else
                call plan%fft(1)%fft%mem_alloc(alloc_bytes, ptr)
            endif
            if ( is_null_ptr(ptr) ) ierr = DTFFT_ERROR_ALLOC_FAILED
#ifdef DTFFT_WITH_CUDA
        else
            call plan%plan%mem_alloc(plan%comm, alloc_bytes, plan%is_hybrid, ptr, ierr)
#endif
        endif
        CHECK_ERROR_AND_RETURN
        if ( present( error_code ) ) error_code = DTFFT_SUCCESS
    end function mem_alloc_ptr

    subroutine mem_free_ptr(self, ptr, error_code)
    !! Frees previously allocated memory specific for this plan
        class(dtfft_plan_t), target,        intent(inout) :: self
        !! Abstract plan
        type(c_ptr),                intent(in)    :: ptr
        !! Pointer allocated with [[dtfft_plan_t(type):mem_alloc]]
        integer(int32), optional,   intent(out)   :: error_code
        !! Optional error code returned to user
        integer(int32)  :: ierr     !! Error code

        class(dtfft_plan_t), pointer :: plan

        plan => effective_plan(self)
        ierr = DTFFT_SUCCESS
        if ( .not. plan%is_created ) ierr = DTFFT_ERROR_PLAN_NOT_CREATED
        CHECK_ERROR_AND_RETURN

        if ( plan%platform == DTFFT_PLATFORM_HOST ) then
            if( plan%is_transpose_plan ) then
                call mem_free_host(ptr)
            else
                call plan%fft(1)%fft%mem_free(ptr)
            endif
#ifdef DTFFT_WITH_CUDA
        else
            call plan%plan%mem_free(ptr, ierr)
#endif
        endif
        CHECK_ERROR_AND_RETURN
        if ( present( error_code ) ) error_code = DTFFT_SUCCESS
    end subroutine mem_free_ptr

#define STORAGE_BYTES FLOAT_STORAGE_SIZE
#define BUFFER_TYPE real(real32)
#define ALLOC_1D mem_alloc_r32_1d
#define ALLOC_2D mem_alloc_r32_2d
#define ALLOC_3D mem_alloc_r32_3d
#define FREE_1D mem_free_r32_1d
#define FREE_2D mem_free_r32_2d
#define FREE_3D mem_free_r32_3d
#include "_dtfft_mem_alloc_free.inc"

#define STORAGE_BYTES DOUBLE_STORAGE_SIZE
#define BUFFER_TYPE real(real64)
#define ALLOC_1D mem_alloc_r64_1d
#define ALLOC_2D mem_alloc_r64_2d
#define ALLOC_3D mem_alloc_r64_3d
#define FREE_1D mem_free_r64_1d
#define FREE_2D mem_free_r64_2d
#define FREE_3D mem_free_r64_3d
#include "_dtfft_mem_alloc_free.inc"

#define STORAGE_BYTES COMPLEX_STORAGE_SIZE
#define BUFFER_TYPE complex(real32)
#define ALLOC_1D mem_alloc_c32_1d
#define ALLOC_2D mem_alloc_c32_2d
#define ALLOC_3D mem_alloc_c32_3d
#define FREE_1D mem_free_c32_1d
#define FREE_2D mem_free_c32_2d
#define FREE_3D mem_free_c32_3d
#include "_dtfft_mem_alloc_free.inc"

#define STORAGE_BYTES DOUBLE_COMPLEX_STORAGE_SIZE
#define BUFFER_TYPE complex(real64)
#define ALLOC_1D mem_alloc_c64_1d
#define ALLOC_2D mem_alloc_c64_2d
#define ALLOC_3D mem_alloc_c64_3d
#define FREE_1D mem_free_c64_1d
#define FREE_2D mem_free_c64_2d
#define FREE_3D mem_free_c64_3d
#include "_dtfft_mem_alloc_free.inc"
end module dtfft_plan
