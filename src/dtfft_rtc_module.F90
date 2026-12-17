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
module dtfft_rtc_module
!! Module for managing nvRTC compiled CUDA kernels
!! Each module has only one templated kernel that can be instantiated with different parameters
use, intrinsic :: iso_fortran_env
use, intrinsic :: iso_c_binding
use dtfft_abstract_kernel
use dtfft_interface_cuda
use dtfft_interface_cuda_runtime
use dtfft_interface_nvrtc
use dtfft_errors
use dtfft_config
use dtfft_parameters
use dtfft_pencil
use dtfft_rtc_block_optimizer, only: kernel_config
use dtfft_utils
#ifdef DTFFT_WITH_MOCK_ENABLED
use dtfft_kernel_host, only: kernel_host
#endif
#include "_dtfft_cuda.h"
#include "_dtfft_mpi.h"
#include "_dtfft_private.h"
#include "_dtfft_profile.h"
implicit none
private
public :: nvrtc_module

    type :: nvrtc_module
        !! Class for managing nvRTC compiled CUDA kernels
        private
        logical                          :: is_created = .false.   !! Is module created
        type(string)                     :: basic_name             !! Basic kernel name
        integer(int8)                    :: ndims                  !! Number of dimensions
        type(CUmodule)                   :: cumod                  !! CUDA module
        type(nvrtcProgram)               :: prog                   !! nvRTC program
        type(kernel_type_t)              :: kernel_type            !! Type of kernel
        integer(int64)                   :: base_storage           !! Number of bytes needed to store single element
        type(dtfft_format_t)             :: input_format
        type(dtfft_format_t)             :: output_format
        type(kernel_config), allocatable :: configs(:)             !! Kernel configurations that this module was compiled for
#ifdef DTFFT_WITH_MOCK_ENABLED
        type(c_ptr) :: kernel_host_ptr        !! Mock kernel host pointer
#endif
    contains
        private
        procedure, pass(self), public :: create     !! Creates module with given parameters
        procedure, pass(self), public :: destroy    !! Destroys module and frees resources
        procedure, pass(self), public :: get        !! Returns kernel ready to be executed
        generic, public :: check => &
                                         check_instance, &
                                         check_module
        !! Checks if kernel is with given parameters is available in this module
        procedure, pass(self) :: check_instance !! Checks if kernel with given parameters is available in this module
        procedure, pass(self) :: check_module   !! Basic check that this module provides kernels of given type
    end type nvrtc_module

    type, extends(string) :: codegen_t
        !! Class for generating CUDA code
    contains
        procedure, pass(self) :: add => add_line  !! Adds new line to CUDA code
    end type codegen_t


contains
    subroutine add_line(self, line)
        !! Adds new line to CUDA code
        class(codegen_t), intent(inout) :: self     !! Kernel code
        character(len=*), intent(in)    :: line     !! Line to add

        if (.not. allocated(self%raw)) allocate (self%raw, source="")
        self%raw = self%raw//line//c_new_line
    end subroutine add_line

    function get(self, ndims, kernel_type, base_storage, tile_size, block_rows, input_format, output_format, fun) result(ierr)
        !! Returns kernel ready to be executed
        class(nvrtc_module),  intent(in)  :: self               !! This module
        integer(int8),        intent(in)  :: ndims              !! Number of dimensions requested by the caller
        type(kernel_type_t),  intent(in)  :: kernel_type        !! Type of kernel to build
        integer(int64),       intent(in)  :: base_storage       !! Number of bytes needed to store single element
        integer(int32),       intent(in)  :: tile_size          !! Size of shared memory tile, template parameter
        integer(int32),       intent(in)  :: block_rows         !! Number of rows processed by single thread, template parameter
        type(dtfft_format_t), intent(in)  :: input_format
        type(dtfft_format_t), intent(in)  :: output_format
        type(CUfunction),     intent(out) :: fun                !! Resulting kernel
        integer(int32)                    :: ierr
        integer(int32)                    :: i          !! Loop variable
        integer(int32)                    :: config_id  !! Configuration ID
#ifndef DTFFT_WITH_MOCK_ENABLED
        type(c_ptr)         :: mangled    !! Mangled kernel name
        type(kernel_config) :: config !! Found configuration

        fun = CUfunction(c_null_ptr)
#endif
        ierr = -1
        if ( .not. self%check(ndims, kernel_type, base_storage, tile_size, block_rows, input_format, output_format) ) return
        config_id = -1
        do i = 1, size(self%configs, dim=1)
            if (tile_size == self%configs(i)%tile_size .and. block_rows == self%configs(i)%block_rows) then
                config_id = i
                exit
            end if
        end do
#ifdef DTFFT_DEBUG
        if (config_id < 0) then
            INTERNAL_ERROR("nvrtc_module.get: config_id < 0")
        endif
#endif
#ifndef DTFFT_WITH_MOCK_ENABLED
        config = self%configs(config_id)
        mangled = get_mangled_name(self%basic_name%raw, self%prog, config%tile_size, config%block_rows, config%padding)
        CUDA_CALL( cuModuleGetFunction(fun, self%cumod, mangled) )
#else
        fun%ndims = ndims
        fun%kernel_type = kernel_type
        fun%base_storage = base_storage
        fun%input_format = input_format
        fun%output_format = output_format
#endif
        ierr = DTFFT_SUCCESS
    end function get

    logical function check_instance(self, ndims, kernel_type, base_storage, tile_size, block_rows, input_format, output_format)
        !! Checks if kernel with given parameters is available in this module
        class(nvrtc_module),  intent(in) :: self               !! This module
        integer(int8),        intent(in) :: ndims              !! Number of dimensions requested by the caller
        type(kernel_type_t),  intent(in) :: kernel_type        !! Type of kernel to build
        integer(int64),       intent(in) :: base_storage       !! Number of bytes needed to store single element
        integer(int32),       intent(in) :: tile_size          !! Size of shared memory tile, template parameter
        integer(int32),       intent(in) :: block_rows         !! Number of rows processed by single thread, template parameter
        type(dtfft_format_t), intent(in) :: input_format
        type(dtfft_format_t), intent(in) :: output_format
        integer(int32)                   :: i !! Loop variable


        check_instance = .false.
        if ( .not. self%check(ndims, kernel_type, base_storage, input_format, output_format) ) return
        do i = 1, size(self%configs, dim=1)
            if (tile_size == self%configs(i)%tile_size .and. block_rows == self%configs(i)%block_rows) then
                check_instance = .true.
                return
            end if
        end do
    end function check_instance

    logical function check_module(self, ndims, kernel_type, base_storage, input_format, output_format)
        !! Basic check that this module provides kernels of given type
        class(nvrtc_module),  intent(in) :: self               !! This module
        integer(int8),        intent(in) :: ndims              !! Number of dimensions requested by the caller
        type(kernel_type_t),  intent(in) :: kernel_type        !! Type of kernel to build
        integer(int64),       intent(in) :: base_storage       !! Number of bytes needed to store single element
        type(dtfft_format_t), intent(in) :: input_format
        type(dtfft_format_t), intent(in) :: output_format

        check_module = .false.
        if (.not. self%is_created) return
        if (kernel_type /= self%kernel_type) then
            if (.not. any(kernel_type == [KERNEL_COPY, KERNEL_COPY_PIPELINED])) return
            if (.not. any(self%kernel_type == [KERNEL_COPY, KERNEL_COPY_PIPELINED])) return
        endif
        if (base_storage /= self%base_storage) return
        if (input_format /= self%input_format .or. output_format /= self%output_format) return
        if (ndims /= self%ndims .and. .not.any(kernel_type == [KERNEL_PERMUTE_FORWARD, KERNEL_PACK_PIPELINED, &
            KERNEL_UNPACK_PIPELINED, KERNEL_PACK_FORWARD, KERNEL_COPY, KERNEL_COPY_PIPELINED])) return
        check_module = .true.
    end function check_module

    subroutine create(self, ndims, kernel_type, base_storage, configs, props, input_format, output_format)
        !! Creates module with given parameters, compiles nvRTC program and loads it as CUDA module
        class(nvrtc_module),  intent(inout) :: self               !! This module
        integer(int8),        intent(in)    :: ndims            !! Number of dimensions requested by the caller
        type(kernel_type_t),  intent(in)    :: kernel_type        !! Type of kernel to build
        integer(int64),       intent(in)    :: base_storage       !! Number of bytes needed to store single element
        type(kernel_config),  intent(in)    :: configs(:)         !! Kernel configurations that this module should be compiled for
        type(device_props),   intent(in)    :: props              !! GPU architecture properties
        type(dtfft_format_t), intent(in)    :: input_format
        type(dtfft_format_t), intent(in)    :: output_format
        type(codegen_t)                     :: code             !! Generated code
        character(len=:), allocatable       :: region_name      !! Phase name for profiling
        character(len=:), allocatable       :: debug_str
        integer(int32)                      :: i                !! Loop variable
        integer(c_size_t)                   :: cubinSizeRet     !! Size of cubin
        type(c_ptr)                         :: cubin            !! Cubin data

        call self%destroy()
        self%ndims = ndims
        self%base_storage = base_storage
        self%kernel_type = kernel_type
        self%input_format = input_format
        self%output_format = output_format
        self%cumod = CUmodule(c_null_ptr)
        allocate (self%configs( size(configs) ))
        do i = 1, size(configs)
            self%configs(i)%tile_size = configs(i)%tile_size
            self%configs(i)%block_rows = configs(i)%block_rows
            self%configs(i)%padding = configs(i)%padding
        enddo

        self%basic_name = get_kernel_string(kernel_type)

        region_name = "Compiling "//self%basic_name%raw//", ndims = "//to_str(self%ndims) // ", storage = " // to_str(base_storage)
        allocate( debug_str, source = region_name //", ndims = "//to_str(self%ndims) // ", storage = " // to_str(base_storage) &
             // " " // to_str(input_format%val) // " -> " // to_str(output_format%val) )
        REGION_BEGIN(region_name, COLOR_FFT)
        WRITE_DEBUG(debug_str)
        deallocate(debug_str)

        code = get_code(self%basic_name%raw, base_storage, kernel_type, input_format, output_format)
        WRITE_DEBUG(code%raw)
        self%prog = compile_program(code, self%basic_name%raw, configs, props)
        call code%destroy()

        NVRTC_CALL( nvrtcGetCUBINSize(self%prog, cubinSizeRet) )
        cubin = mem_alloc_host(cubinSizeRet)
        NVRTC_CALL( nvrtcGetCUBIN(self%prog, cubin) )
        CUDA_CALL( cuModuleLoadData(self%cumod, cubin) )
        call mem_free_host(cubin)
        REGION_END(region_name)

        self%is_created = .true.
        deallocate( region_name )
    end subroutine create

    subroutine destroy(self)
        !! Destroys module and frees resources
        class(nvrtc_module), intent(inout) :: self

        if ( .not. self%is_created ) return
#ifndef DTFFT_WITH_MOCK_ENABLED
        if ( is_null_ptr(self%cumod%ptr) .or. is_null_ptr(self%prog%cptr) ) then
            INTERNAL_ERROR("nvrtc_module.destroy: is_null_ptr(self%cumod%ptr)")
        endif
#endif
        NVRTC_CALL( nvrtcDestroyProgram(self%prog) )
        CUDA_CALL( cuModuleUnload(self%cumod) )
        self%cumod = CUmodule(c_null_ptr)
        self%prog = nvrtcProgram(c_null_ptr)
        if( allocated( self%configs ) ) deallocate(self%configs)
        call self%basic_name%destroy()
        self%is_created = .false.
    end subroutine destroy

    function compile_program(code, prog_name, configs, props) result(prog)
        !! Compiles nvRTC program with given configurations
        type(codegen_t),     intent(in)   :: code               !! CUDA code to compile
        character(len=*),    intent(in)   :: prog_name          !! Basic kernel name
        type(kernel_config), intent(in)   :: configs(:)         !! Kernel configurations that this module should be compiled for
        type(device_props),  intent(in)   :: props              !! GPU architecture properties
        type(nvrtcProgram)                :: prog               !! Resulting nvRTC program
        integer(int32)                    :: num_options        !! Number of compilation options
        type(string), target, allocatable :: options(:)         !! Compilation options
        type(c_ptr), allocatable          :: c_options(:)       !! C style, null-string terminated options
        character(c_char), allocatable    :: c_code(:)          !! CUDA C Code to compile
        integer(int32)                    :: i              !! Loop variable
        integer(int32)                    :: compile_result !! Result of compilation
        character(len=:), allocatable     :: prog_name_

#ifdef DTFFT_DEBUG
        num_options = 3
#else
        num_options = 1
#endif

        allocate( c_options(num_options), options(num_options) )
        options(1) = string("--gpu-architecture=sm_"//to_str(props%compute_capability_major)//to_str(props%compute_capability_minor) // c_null_char)
#ifdef DTFFT_DEBUG
        options(2) = string("--device-debug" // c_null_char)
        options(3) = string("--generate-line-info" // c_null_char)
#endif
        do i = 1, num_options
            c_options(i) = c_loc(options(i)%raw)
        enddo

        call astring_f2c(code%raw, c_code)
        prog_name_ = prog_name//".cu"//c_null_char
        NVRTC_CALL( nvrtcCreateProgram(prog, c_code, prog_name_, 0, c_null_ptr, c_null_ptr) )
        deallocate( c_code, prog_name_ )

        do i = 1, size(configs)
            call set_name_expression(prog, prog_name, configs(i)%tile_size, configs(i)%block_rows, configs(i)%padding)
        enddo

        compile_result = nvrtcCompileProgram(prog, num_options, c_options)
        if ( compile_result /= 0 ) then
            block
                type(c_ptr)                   :: c_log
                integer(c_size_t)             :: log_size
                character(len=:), allocatable :: f_log

                NVRTC_CALL( nvrtcGetProgramLogSize(prog, log_size) )
                c_log = mem_alloc_host(log_size)
                NVRTC_CALL( nvrtcGetProgramLog(prog, c_log) )
                call string_c2f(c_log, f_log)

                write(error_unit, "(a)") "dtFFT Internal Error: failed to compile kernel"
                write(error_unit, "(a)") "CUDA Code:"
                write(error_unit, "(a)") code%raw
                write(error_unit, "(a)") "Compilation log:"
                write(error_unit, "(a)") f_log

                INTERNAL_ERROR("compile_program: Compilation failed")
            endblock
        endif

        call destroy_strings(options)
        deallocate( c_options )
    end function compile_program

    function get_name_expression(basic_name, tile_dim, block_rows, padding) result(expression)
        !! Generates name expression for given template parameters
        character(len=*), intent(in)   :: basic_name       !! Basic kernel name
        integer(int32),   intent(in)   :: tile_dim         !! Size of shared memory tile, template parameter
        integer(int32),   intent(in)   :: block_rows       !! Number of rows processed by single thread, template parameter
        integer(int32),   intent(in)   :: padding          !! Padding to avoid shared memory bank conflicts, template parameter
        character(c_char), allocatable :: expression(:)  !! Resulting name expression
        character(len=:), allocatable  :: str  !! Temporary string

        allocate (str, source=basic_name//"<"//to_str(tile_dim)//","//to_str(block_rows)//","//to_str(padding)//">"//c_null_char)
        call astring_f2c(str, expression)
        deallocate (str)
    end function get_name_expression

    subroutine set_name_expression(prog, basic_name, tile_dim, block_rows, padding)
        !! Sets name expression for given template parameters to nvRTC program
        type(nvrtcProgram), intent(in) :: prog         !! nvRTC program
        character(len=*),   intent(in) :: basic_name   !! Basic kernel name
        integer(int32),     intent(in) :: tile_dim     !! Size of shared memory tile, template parameter
        integer(int32),     intent(in) :: block_rows   !! Number of rows processed by single thread, template parameter
        integer(int32),     intent(in) :: padding      !! Padding to avoid shared memory bank conflicts, template parameter
        character(c_char), allocatable :: expression(:)!! Name expression

        expression = get_name_expression(basic_name, tile_dim, block_rows, padding)
        NVRTC_CALL( nvrtcAddNameExpression(prog, expression) )
        deallocate (expression)
    end subroutine set_name_expression

#ifndef DTFFT_WITH_MOCK_ENABLED
    function get_mangled_name(basic_name, prog, tile_dim, block_rows, padding) result(mangled)
    !! Gets mangled name for given template parameters from nvRTC program
        character(len=*),   intent(in) :: basic_name   !! Basic kernel name
        type(nvrtcProgram), intent(in) :: prog         !! nvRTC program
        integer(int32),     intent(in) :: tile_dim     !! Size of shared memory tile, template parameter
        integer(int32),     intent(in) :: block_rows   !! Number of rows processed by single thread, template parameter
        integer(int32),     intent(in) :: padding      !! Padding to avoid shared memory bank conflicts, template parameter
        type(c_ptr)                    :: mangled      !! Mangled kernel name
        character(c_char), allocatable :: expression(:)!! Name expression

        expression = get_name_expression(basic_name, tile_dim, block_rows, padding)
        NVRTC_CALL( nvrtcGetLoweredName(prog, expression, mangled) )
        deallocate (expression)
    end function get_mangled_name
#endif

    function get_code(kernel_name, base_storage, kernel_type, input_format, output_format) result(code)
        !! Generates a CUDA kernel for the requested operation and storage formats.
        character(len=*),     intent(in) :: kernel_name
        integer(int64),       intent(in) :: base_storage
        type(kernel_type_t),  intent(in) :: kernel_type
        type(dtfft_format_t), intent(in) :: input_format
        type(dtfft_format_t), intent(in) :: output_format
        type(codegen_t)                  :: code
        character(:), allocatable           :: scalar, vector, tile_type, in_type, out_type, element_expr
        character(*), parameter :: tile_xy = "tile[threadIdx.x][threadIdx.y + offset]", &
                                   tile_yx = "tile[threadIdx.y + offset][threadIdx.x]"
        character(:), allocatable :: nx, ny, nz, limit_y, in_width, out_width
        character(:), allocatable :: in_slice, out_slice, in_stride, out_stride
        character(:), allocatable :: ibase, obase, in_scale, out_scale, out_axis, load_cell, store_cell
        logical                   :: plain, in_planar, out_planar, real_in, real_out, copy, pack, unpack, transpose, tiled

        plain = input_format == DTFFT_FORMAT_DEFAULT
        in_planar = input_format == DTFFT_FORMAT_COMPLEX_PLANAR
        out_planar = output_format == DTFFT_FORMAT_COMPLEX_PLANAR
        real_in = input_format == DTFFT_FORMAT_REAL
        real_out = output_format == DTFFT_FORMAT_REAL
        copy = any(kernel_type == [KERNEL_COPY, KERNEL_COPY_PIPELINED])
        pack = is_pack_kernel(kernel_type)
        unpack = is_unpack_kernel(kernel_type)
        transpose = is_transpose_kernel(kernel_type)

        if (plain) then
            select case (base_storage)
            case (FLOAT_STORAGE_SIZE)
                tile_type = "float"
            case (DOUBLE_STORAGE_SIZE)
                tile_type = "double"
            case (DOUBLE_COMPLEX_STORAGE_SIZE)
                tile_type = "double2"
            case default
                INTERNAL_ERROR("get_code: unknown base_storage")
            end select
            in_type = tile_type
            out_type = tile_type
        else
            scalar = trim(merge("double", "float ", base_storage == DOUBLE_COMPLEX_STORAGE_SIZE))
            vector = scalar//"2"
            in_type = scalar
            out_type = scalar
            if (input_format == DTFFT_FORMAT_COMPLEX_INTERLEAVED) in_type = vector
            if (output_format == DTFFT_FORMAT_COMPLEX_INTERLEAVED) out_type = vector
            tile_type = vector
            if (real_in .or. real_out) tile_type = scalar
        endif

        call code%add("template <int TILE_DIM, int BLOCK_ROWS, int PADDING>")
        call code%add("__global__ void "//kernel_name//"("//out_type//" * __restrict__ out, const "//in_type//" * __restrict__ in,")
        call code%add("    const int nx, const int ny, const int nz")
        if (copy .or. pack .or. unpack) call code%add("    ,const int nxx, const int nyy, const int nzz, const int din, const int dout")
        call code%add(") {")
        if (copy) then
            call add_copy()
            call code%add("}")
            return
        endif

        ! Strides in logical elements. The planar side has two scalar rows per complex row.
        nx = "nx"
        ny = "ny"
        nz = "nz"
        if (pack .or. unpack) then
            nx = "nxx"
            ny = "nyy"
            nz = "nzz"
        endif
        limit_y = ny
        in_width = "nx"
        in_slice = "nx * ny"
        in_stride = "nx"
        out_width = nx
        out_slice = nx//" * "//ny
        out_stride = nx
        select case (kernel_type%val)
        case (KERNEL_PACK_PIPELINED%val)
            ! The packed rows use the message width.
        case (KERNEL_UNPACK_PIPELINED%val, KERNEL_PERMUTE_BACKWARD_END_PIPELINED%val)
            in_width = nx
            in_slice = nx//" * "//ny
            in_stride = nx
            if (kernel_type == KERNEL_PERMUTE_BACKWARD_END_PIPELINED) then
                in_slice = nx
                in_stride = nx//" * "//nz
            endif
            out_width = "nx"
            out_slice = "nx * ny"
            out_stride = "nx"
        case (KERNEL_PERMUTE_FORWARD%val, KERNEL_PACK_FORWARD%val)
            if (plain) in_slice = "ny * nx"
            out_width = ny
            out_slice = ny
            out_stride = ny//" * "//nz
        case (KERNEL_PERMUTE_BACKWARD%val, KERNEL_PACK_BACKWARD%val, KERNEL_PERMUTE_BACKWARD_START%val)
            limit_y = nz
            in_slice = "nx"
            in_stride = "nx * ny"
            out_width = nz
            out_slice = nx//" * "//nz
            out_stride = nz
            if (kernel_type == KERNEL_PERMUTE_BACKWARD_START) then
                out_slice = nz
                out_stride = ny//" * "//nz
            endif
        case default
            INTERNAL_ERROR("Unsupported CUDA kernel "//kernel_name)
        end select

        tiled = plain .or. transpose .or. out_planar .or. (unpack .and. real_out)
        if (tiled) call code%add("    __shared__ "//tile_type//" tile[TILE_DIM][TILE_DIM + PADDING];")
        call code%add("    const int x_in = threadIdx.x + TILE_DIM * blockIdx.x;")
        call code%add("    const int y_in = threadIdx.y + TILE_DIM * blockIdx.y;")
        call code%add("    const int z = blockIdx.z;")
        if (transpose) then
            call code%add("    const int x_out = threadIdx.y + TILE_DIM * blockIdx.x;")
            call code%add("    const int y_out = threadIdx.x + TILE_DIM * blockIdx.y;")
        endif

        ibase = "x_in"
        obase = "x_in"
        if (transpose) obase = "y_out"
        if (pack .or. unpack) then
            if (in_planar .and. pack) then
                ! A pencil slice may begin in the middle of any planar row.
                call code%add("    const int input_column = din + x_in;")
                ibase = "input_column + (input_column / nx) * nx"
            else if (in_planar) then
                ibase = "2 * din + x_in"
            else
                ibase = "din + x_in"
            endif
            if (out_planar .and. unpack) then
                call code%add("    const int output_column = dout + x_in;")
                obase = "output_column + (output_column / nx) * nx"
            else if (out_planar) then
                obase = "2 * dout + "//obase
            else
                obase = "dout + "//obase
            endif
        endif
        in_scale = ""
        out_scale = ""
        if (in_planar) in_scale = "2 * "
        if (out_planar) out_scale = "2 * "
        out_axis = merge("x", "y", transpose)
        ! A 2D launch has nz = 1 and blockIdx.z = 0, so it uses the same strides as 3D.
        ibase = ibase//" + "//in_scale//"z * "//in_slice
        obase = obase//" + "//out_scale//"z * "//out_slice
        call code%add("    const int ibase = "//ibase//";")
        call code%add("    const int obase = "//obase//";")

        ! Match the plain forward tile orientation for single-precision real conversions.
        if (plain .or. (kernel_type == KERNEL_PERMUTE_FORWARD .and. base_storage == COMPLEX_STORAGE_SIZE .and. (real_in .or. real_out))) then
            load_cell = tile_xy
            store_cell = tile_yx
        else
            load_cell = tile_yx
            store_cell = tile_xy
        endif
        if (.not. transpose) store_cell = load_cell

        call begin_loop(.false.)
        call input_index()
        element_expr = "in[iidx]"
        if (real_out) element_expr = element_expr//".x"
        if (tiled) then
            if (in_planar) then
                call code%add("            "//load_cell//".x = in[iidx];")
                call end_loop()
                call begin_loop(.false.)
                call input_index()
                call code%add("            "//load_cell//".y = in[iidx + "//in_width//"];")
            else
                call code%add("            "//load_cell//" = "//element_expr//";")
            endif
            call end_loop()
            call code%add("    __syncthreads();")
            call begin_loop(transpose)
            element_expr = store_cell
        else if (in_planar) then
            element_expr = "make_"//vector//"(in[iidx], in[iidx + "//in_width//"])"
        endif

        call output_index()
        if (out_planar) then
            call code%add("            out[oidx] = "//element_expr//".x;")
            call end_loop()
            call begin_loop(transpose)
            call output_index()
            call code%add("            out[oidx + "//out_width//"] = "//element_expr//".y;")
        else
            if (real_in) element_expr = "make_"//vector//"("//element_expr//", 0)"
            call code%add("            out[oidx] = "//element_expr//";")
        endif
        call end_loop()
        call code%add("}")
    contains
        subroutine begin_loop(transposed_store)
            logical, intent(in) :: transposed_store
            call code%add("    #pragma unroll")
            call code%add("    for (int offset = 0; offset < TILE_DIM; offset += BLOCK_ROWS) {")
            if (transposed_store) then
                call code%add("        const int x = x_out + offset;")
                call code%add("        if (x < "//nx//" && y_out < "//limit_y//") {")
            else
                call code%add("        const int y = y_in + offset;")
                call code%add("        if (x_in < "//nx//" && y < "//limit_y//") {")
            endif
        end subroutine

        subroutine input_index()
            call code%add("            const int iidx = ibase + "//in_scale//"y * "//in_stride//";")
        end subroutine

        subroutine output_index()
            call code%add("            const int oidx = obase + "//out_scale//out_axis//" * "//out_stride//";")
        end subroutine

        subroutine end_loop()
            call code%add("        }")
            call code%add("    }")
        end subroutine

        subroutine add_copy()
            nx = "nxx"
            limit_y = "nyy"
            call code%add("    const int x_in = threadIdx.x + TILE_DIM * blockIdx.x;")
            call code%add("    const int y_in = threadIdx.y + TILE_DIM * blockIdx.y;")
            call begin_loop(.false.)
            call code%add("            const int row = (y + (int)blockIdx.z * nyy) * nxx;")
            if (in_planar .and. output_format == DTFFT_FORMAT_COMPLEX_INTERLEAVED) then
                call code%add("            const int i = 2 * (din + row) + x_in;")
                call code%add("            out[dout + row + x_in] = make_"//vector//"(in[i], in[i + nxx]);")
            else if (out_planar .and. input_format == DTFFT_FORMAT_COMPLEX_INTERLEAVED) then
                call code%add("            const int j = 2 * (dout + row) + x_in;")
                call code%add("            const "//vector//" v = in[din + row + x_in];")
                call code%add("            out[j] = v.x;")
                call code%add("            out[j + nxx] = v.y;")
            else
                INTERNAL_ERROR("CUDA copy kernel requires planar/interleaved conversion")
            endif
            call end_loop()
        end subroutine add_copy
    end function get_code
end module dtfft_rtc_module
