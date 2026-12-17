#include "dtfft_config.h"
program test_rtc_module_cache
use iso_c_binding
use iso_fortran_env
use dtfft_abstract_kernel
use dtfft_config
use dtfft_errors
use dtfft_interface_cuda, only: CUfunction, load_cuda, cuLaunchKernel, dim3, MAX_KERNEL_ARGS
use dtfft_interface_nvrtc, only: load_nvrtc
use dtfft_interface_cuda_runtime, only: device_props, cudaGetDevice, get_device_props, cudaGetErrorString
use dtfft_interface_cuda_runtime, only: cudaMalloc, cudaFree, cudaMemcpy, cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, &
                                        cudaStreamCreate, cudaStreamSynchronize, cudaStreamDestroy
use dtfft_parameters
use dtfft_pencil
use dtfft_rtc_block_optimizer, only: kernel_config
use dtfft_rtc_module
use dtfft_rtc_module_cache
use test_suite, only: test_suite_t
#include "_dtfft_cuda.h"
#include "_dtfft_mpi.h"
implicit none
    type(device_props) :: props
    type(kernel_config) :: configs(2)
    type(kernel_config) :: extra_configs(2)
    type(nvrtc_module) :: mod
    type(CUfunction) :: fun
    integer(c_int) :: device_id
    integer(int32) :: ierr
    type(test_suite_t) :: test
    type(dtfft_format_t), parameter :: c = DTFFT_FORMAT_COMPLEX_INTERLEAVED, p = DTFFT_FORMAT_COMPLEX_PLANAR, def = DTFFT_FORMAT_DEFAULT

    call test%create("RTC Module Cache")

    call test%check("init_internal failed", init_internal(), DTFFT_SUCCESS)
    call test%check("load_cuda failed", load_cuda(), DTFFT_SUCCESS)
    call test%check("load_nvrtc failed", load_nvrtc(), DTFFT_SUCCESS)

#ifndef DTFFT_WITH_MOCK_ENABLED
    ! Initialize the primary context before loading the CUBIN through the driver API.
    CUDA_CALL( cudaFree(c_null_ptr) )
#endif
    CUDA_CALL( cudaGetDevice(device_id) )
    call get_device_props(device_id, props)
    call check_pack_launch()

    configs(1)%tile_size = 32
    configs(1)%block_rows = 8
    configs(1)%padding = 1
    configs(2)%tile_size = 64
    configs(2)%block_rows = 8
    configs(2)%padding = 1

    call mod%create(3_int8, KERNEL_PERMUTE_FORWARD, FLOAT_STORAGE_SIZE, configs, props, def, def)

    call test%assert_true("check_module failed after create", mod%check(3_int8, KERNEL_PERMUTE_FORWARD, FLOAT_STORAGE_SIZE, def, def))
    call test%assert_true("check_instance failed for 32x8", mod%check(3_int8, KERNEL_PERMUTE_FORWARD, FLOAT_STORAGE_SIZE, 32, 8, def, def))

    ierr = mod%get(3_int8, KERNEL_PERMUTE_FORWARD, FLOAT_STORAGE_SIZE, 32, 8, def, def, fun)
    call test%assert_true("module get failed for 32x8", ierr == DTFFT_SUCCESS)
    call verify_function(fun, 3, KERNEL_PERMUTE_FORWARD, FLOAT_STORAGE_SIZE)

    ierr = mod%get(3_int8, KERNEL_PERMUTE_FORWARD, FLOAT_STORAGE_SIZE, 64, 8, def, def, fun)
    call test%assert_true("module get failed for 64x8", ierr == DTFFT_SUCCESS)
    call verify_function(fun, 3, KERNEL_PERMUTE_FORWARD, FLOAT_STORAGE_SIZE)

    call mod%destroy()

    call mod%create(2_int8, KERNEL_PACK_FORWARD, DOUBLE_COMPLEX_STORAGE_SIZE, [kernel_config(32,8,1)], props, c, p)
    call test%assert_true("same mixed specialization", &
        mod%check(2_int8, KERNEL_PACK_FORWARD, DOUBLE_COMPLEX_STORAGE_SIZE, 32, 8, c, p))
    call test%assert_true("reversed layouts need a different kernel", &
        .not. mod%check(2_int8, KERNEL_PACK_FORWARD, DOUBLE_COMPLEX_STORAGE_SIZE, p, c))
    ! call test%assert_true("large buffers require wide offsets", &
    !     .not. mod%check(2_int8, KERNEL_PACK_FORWARD, DOUBLE_COMPLEX_STORAGE_SIZE, c, p))
    ierr = mod%get(3_int8, KERNEL_PACK_FORWARD, DOUBLE_COMPLEX_STORAGE_SIZE, 32, 8, c, p, fun)
    call test%assert_true("3D mixed pack reuses the 2D specialization", ierr == DTFFT_SUCCESS)
    if (ierr == DTFFT_SUCCESS) call verify_function(fun, 3, KERNEL_PACK_FORWARD, DOUBLE_COMPLEX_STORAGE_SIZE)
    call test%assert_true("ordinary kernel has a different signature", &
        .not. mod%check(2_int8, KERNEL_PACK_FORWARD, DOUBLE_COMPLEX_STORAGE_SIZE, def, def))
    call mod%destroy()

    call mod%create(2_int8, KERNEL_PERMUTE_FORWARD, DOUBLE_COMPLEX_STORAGE_SIZE, [kernel_config(32,8,1)], props, c, p)
    ierr = mod%get(3_int8, KERNEL_PERMUTE_FORWARD, DOUBLE_COMPLEX_STORAGE_SIZE, 32, 8, c, p, fun)
    call test%assert_true("3D local forward reuses the 2D specialization", ierr == DTFFT_SUCCESS)
    if (ierr == DTFFT_SUCCESS) call verify_function(fun, 3, KERNEL_PERMUTE_FORWARD, DOUBLE_COMPLEX_STORAGE_SIZE)
    call mod%destroy()

    call mod%create(2_int8, KERNEL_COPY, COMPLEX_STORAGE_SIZE, [kernel_config(128,1,0)], props, c, p)
    call test%assert_true("copy cannot satisfy a pack lookup", &
        .not. mod%check(2_int8, KERNEL_PACK_PIPELINED, COMPLEX_STORAGE_SIZE, 128, 1, c, p))
    ierr = mod%get(3_int8, KERNEL_COPY_PIPELINED, COMPLEX_STORAGE_SIZE, 128, 1, c, p, fun)
    call test%assert_true("per-peer 3D copy reuses the 2D copy specialization", ierr == DTFFT_SUCCESS)
    call verify_function(fun, 3, KERNEL_COPY_PIPELINED, COMPLEX_STORAGE_SIZE)
    call mod%destroy()

    call create_nvrtc_module(3_int8, KERNEL_PERMUTE_FORWARD, FLOAT_STORAGE_SIZE, configs, props, def, def)

    fun = get_kernel_instance(3_int8, KERNEL_PERMUTE_FORWARD, FLOAT_STORAGE_SIZE, 32, 8, def, def)
    call verify_function(fun, 3, KERNEL_PERMUTE_FORWARD, FLOAT_STORAGE_SIZE)

    extra_configs(1) = configs(1)
    extra_configs(2)%tile_size = 16
    extra_configs(2)%block_rows = 16
    extra_configs(2)%padding = 1

    call create_nvrtc_module(3_int8, KERNEL_PERMUTE_FORWARD, FLOAT_STORAGE_SIZE, extra_configs, props, def, def)

    fun = get_kernel_instance(3_int8, KERNEL_PERMUTE_FORWARD, FLOAT_STORAGE_SIZE, 16, 16, def, def)
    call verify_function(fun, 3, KERNEL_PERMUTE_FORWARD, FLOAT_STORAGE_SIZE)

    call test%finalize()

contains

    subroutine check_pack_launch()
        type(kernel_config), parameter :: config = kernel_config(32,4,4)
        integer(int32) :: args(MAX_KERNEL_ARGS), i, pass, status
        real(c_double), target :: input(30), output(30), expected(30)
        integer(int64), parameter :: bytes = 30 * DOUBLE_STORAGE_SIZE
        ! type(mixed_kernel_spec) :: spec
        type(nvrtc_module) :: standalone
        type(CUfunction) :: pack
        type(c_ptr) :: src, dst
        type(dtfft_stream_t) :: stream
        character(32), parameter :: labels(*) = [character(32) :: "pack from standalone RTC module", &
            "pack from new cache entry", "pack from reused cache entry"]

        ! The same C2P pack and buffers exercise module lookup, cache insertion, and cache reuse separately.
        ! spec%formats = [c,p]
        args(1:8) = [5,3,1,3,3,1,2,6]
        input = [(real(i,c_double), i=1,30)]
        expected = 0
        do i = 0,2
            expected(13+6*i:15+6*i) = input(5+10*i:9+10*i:2)
            expected(16+6*i:18+6*i) = input(6+10*i:10+10*i:2)
        enddo
        CUDA_CALL( cudaStreamCreate(stream) )
        CUDA_CALL( cudaMalloc(src,bytes) )
        CUDA_CALL( cudaMalloc(dst,bytes) )
        CUDA_CALL( cudaMemcpy(src,c_loc(input),bytes,cudaMemcpyHostToDevice) )
        do pass = 1, size(labels)
            write(output_unit,'(a)') trim(labels(pass))
            flush(output_unit)
            if (pass == 1) then
                call standalone%create(2_int8, KERNEL_PACK_PIPELINED, DOUBLE_COMPLEX_STORAGE_SIZE, [config], props, c, p)
                status = standalone%get(2_int8, KERNEL_PACK_PIPELINED, DOUBLE_COMPLEX_STORAGE_SIZE, 32, 4, c, p, pack)
                call test%assert_true("standalone pack lookup", status == DTFFT_SUCCESS)
                if (status /= DTFFT_SUCCESS) exit
            else
                call create_nvrtc_module(2_int8, KERNEL_PACK_PIPELINED, DOUBLE_COMPLEX_STORAGE_SIZE, [config], props, c, p)
                pack = get_kernel_instance(2_int8, KERNEL_PACK_PIPELINED, DOUBLE_COMPLEX_STORAGE_SIZE, 32, 4, c, p)
            endif
            output = 0
            CUDA_CALL( cudaMemcpy(dst,c_loc(output),bytes,cudaMemcpyHostToDevice) )
            CUDA_CALL( cuLaunchKernel(pack,src,dst,dim3(1,1,1),dim3(32,4,1),stream,8,args) )
            CUDA_CALL( cudaStreamSynchronize(stream) )
            CUDA_CALL( cudaMemcpy(c_loc(output),dst,bytes,cudaMemcpyDeviceToHost) )
            call test%assert_true(trim(labels(pass)), all(output == expected))
        enddo
        call standalone%destroy()
        CUDA_CALL( cudaFree(src) )
        CUDA_CALL( cudaFree(dst) )
        CUDA_CALL( cudaStreamDestroy(stream) )
    end subroutine check_pack_launch

    subroutine verify_function(fun, ndims, kernel_type, base_storage)
        type(CUfunction), intent(in) :: fun
        integer(int32), intent(in) :: ndims
        type(kernel_type_t), intent(in) :: kernel_type
        integer(int64), intent(in) :: base_storage
        integer(int32) :: consume_args

        consume_args = ndims + kernel_type%val + int(base_storage, int32) + storage_size(fun)
        if (consume_args == -1) then
            call test%assert_true("unexpected consumed argument marker", .false.)
        end if

#ifdef DTFFT_WITH_MOCK_ENABLED
        call test%assert_true("mock function ndims mismatch", fun%ndims == ndims)
        call test%assert_true("mock function kernel_type mismatch", fun%kernel_type == kernel_type)
        call test%assert_true("mock function base_storage mismatch", fun%base_storage == base_storage)
#else
        call test%assert_true("kernel handle retrieved", c_associated(fun%ptr))
#endif
    end subroutine verify_function

end program test_rtc_module_cache
