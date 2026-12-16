program test_kernel_device_mixed
use iso_c_binding, only: c_ptr, c_loc, c_int32_t
use iso_fortran_env, only: int8, int32, int64, error_unit
use dtfft_abstract_kernel
use dtfft_config, only: init_internal
use dtfft_errors, only: DTFFT_SUCCESS
use dtfft_interface_cuda, only: load_cuda, CUfunction
use dtfft_rtc_module_cache, only: get_kernel_instance
use dtfft_interface_cuda_runtime
use dtfft_interface_nvrtc, only: load_nvrtc
use dtfft_kernel_device
use dtfft_kernel_host
use dtfft_parameters
use dtfft_pencil
use dtfft_utils, only: string
use test_suite, only: test_suite_t
#include "_dtfft_cuda.h"
#include "_dtfft_mpi.h"
    implicit none
    type(dtfft_format_t), parameter :: r = DTFFT_FORMAT_REAL, c = DTFFT_FORMAT_COMPLEX_INTERLEAVED, p = DTFFT_FORMAT_COMPLEX_PLANAR
    type(dtfft_format_t), parameter :: inputs(*) = [r, r, c, c, c, p, p], outputs(*) = [r, c, r, c, p, c, p]
    type(kernel_type_t), parameter :: operations(*) = [KERNEL_COPY, KERNEL_COPY_PIPELINED, KERNEL_PACK, KERNEL_PACK_PIPELINED, &
        KERNEL_UNPACK, KERNEL_UNPACK_PIPELINED, KERNEL_PACK_FORWARD, KERNEL_PACK_BACKWARD, KERNEL_PERMUTE_FORWARD, &
        KERNEL_PERMUTE_BACKWARD, KERNEL_PERMUTE_BACKWARD_START, KERNEL_PERMUTE_BACKWARD_END, KERNEL_PERMUTE_BACKWARD_END_PIPELINED]
    integer(int64), parameter :: storage(*) = [COMPLEX_STORAGE_SIZE, DOUBLE_COMPLEX_STORAGE_SIZE]
    type(test_suite_t)        :: test
    type(dtfft_stream_t)      :: stream
    integer                   :: f, op, prec

    call test%create("Mixed device kernels")
    call test%check("init_internal", init_internal(), DTFFT_SUCCESS)
    call test%check("load_cuda", load_cuda(), DTFFT_SUCCESS)
    call test%check("load_nvrtc", load_nvrtc(), DTFFT_SUCCESS)
    CUDA_CALL( cudaStreamCreate(stream) )
    do prec = 1, size(storage)
        do f = 1, size(inputs)
            do op = 1, size(operations)
                if (any(operations(op) == [KERNEL_COPY, KERNEL_COPY_PIPELINED]) .and. inputs(f) /= outputs(f) .and. &
                    (inputs(f) == r .or. outputs(f) == r)) cycle
                print*,'operations(op) = ',operations(op)%val
                ! Exercise full and partial tiles along both axes, including XZ transposes.
                call check_shape([35, 5, 33], operations(op), inputs(f), outputs(f), storage(prec))
                if (any(operations(op) == [KERNEL_PERMUTE_BACKWARD_START, KERNEL_PERMUTE_BACKWARD_END, &
                                           KERNEL_PERMUTE_BACKWARD_END_PIPELINED])) cycle
                call check_shape([37, 41], operations(op), inputs(f), outputs(f), storage(prec))
            enddo
        enddo
        call check_shape([1, 5, 33], KERNEL_COPY, p, p, storage(prec))
        call check_shape([1, 5, 33], KERNEL_COPY_PIPELINED, p, c, storage(prec))
    enddo
    CUDA_CALL( cudaStreamDestroy(stream) )
    call test%finalize()
contains
    subroutine check_shape(dims, operation, src, dst, element_bytes)
        integer(int32),       intent(in)    :: dims(:)
        type(kernel_type_t),  intent(in)    :: operation
        type(dtfft_format_t), intent(in)    :: src, dst
        integer(int64),       intent(in)    :: element_bytes
        type(kernel_device)                 :: device
        type(kernel_host)                   :: host
        type(kernel_options)                :: options, saved_options
        type(dtfft_effort_t)                :: effort
        type(CUfunction)                    :: ordinary
        type(c_ptr)                         :: device_in, device_out
        integer(int32), allocatable, target :: input(:), expected(:), actual(:)
        integer(int32), allocatable         :: peers(:, :)
        integer(int32)                      :: nx, ny, nz, peer, i, layout
        integer(int64)                      :: bytes
        type(string)                        :: name
        character(180)                      :: label

        nx = dims(1)
        ny = dims(2)
        nz = 1
        if (size(dims) == 3) nz = dims(3)
        ! Distinct finite bit patterns in either precision. Include a trailing guard.
        allocate(input(product(dims)*int(element_bytes/4)+4))
        allocate(expected(size(input)), actual(size(input)))
        do i = 1, size(input)
            input(i) = int(z'3f000000', int32) + i
        enddo
        bytes = size(input, kind=int64)*4
        CUDA_CALL( cudaMalloc(device_in, bytes) )
        CUDA_CALL( cudaMalloc(device_out, bytes) )
        CUDA_CALL( cudaMemcpy(device_in, c_loc(input), bytes, cudaMemcpyHostToDevice) )
        name = get_kernel_string(operation)

        ! Permutations support both a local pencil and a distributed pencil.
        do layout = 1, 2
            if (layout == 1 .and. (is_pack_kernel(operation) .or. is_unpack_kernel(operation))) cycle
            if (layout == 2) then
                if (any(operation == [KERNEL_COPY, KERNEL_PERMUTE_BACKWARD_START])) cycle
                allocate(peers(5, 3))
                peers(:, 1) = [0, ny, nz, 0, 0]
                peers(:, 2) = [2, ny, nz, 0, (nx-2)*ny*nz]
                peers(:, 3) = [nx-2, ny, nz, 2, 0]
                if (operation == KERNEL_COPY_PIPELINED .and. nx < 2) then
                    peers(:, 2) = [2, 1, 1, 0, product(dims)-2]
                    peers(:, 3) = [product(dims)-2, 1, 1, 2, 0]
                else if (operation == KERNEL_COPY_PIPELINED) then
                    peers(4,3) = 2*ny*nz
                endif
                if (is_unpack_kernel(operation)) peers(4:5, :) = peers(5:4:-1, :)
            endif
            effort = DTFFT_ESTIMATE
            if (src == c .and. dst == p .and. size(dims) == 2 .and. &
                any(operation == [KERNEL_PERMUTE_FORWARD, KERNEL_COPY_PIPELINED])) effort = DTFFT_EXHAUSTIVE
            call device%create(dims, effort, element_bytes, operation, peers, input_format=src, output_format=dst)
            print*,'created device: ',src%val,dst%val
            if (src == r .and. dst == c .and. operation == KERNEL_PERMUTE_FORWARD .and. layout == 1) then
                saved_options = device%get_kernel_options()
                call device%create(dims, effort, element_bytes, operation, peers, options=saved_options, input_format=src, output_format=dst)
                options = device%get_kernel_options()
                call test%check("mixed forward replays the saved tile", options%tile_size == saved_options%tile_size .and. &
                    options%block_rows == saved_options%block_rows)
            endif
            if (any(operation == [KERNEL_COPY, KERNEL_COPY_PIPELINED])) then
                saved_options = device%get_kernel_options()
                if (src == dst) then
                    call test%check("memcpy uses no CUDA tile", saved_options%tile_size == 0 .and. saved_options%block_rows == 0)
                else
                    call test%check("layout conversion uses a CUDA tile", saved_options%tile_size > 0 .and. saved_options%block_rows > 0)
                    call device%create(dims, effort, element_bytes, operation, peers, options=saved_options, input_format=src, output_format=dst)
                endif
            else if (src == dst .and. layout == 1) then
                options = device%get_kernel_options()
                if (operation == KERNEL_PERMUTE_FORWARD .and. src /= p) then
                    ! An identity format must populate the ordinary NVRTC cache entry at the physical element width.
                    ordinary = get_kernel_instance(size(dims, kind=int8), operation, merge(element_bytes/2, element_bytes, src == r), &
                        int(options%tile_size, int32), int(options%block_rows, int32), src, dst)
                endif
            endif
            call host%create(dims, DTFFT_ESTIMATE, element_bytes, operation, peers, input_format=src, output_format=dst)
            do peer = 0, 3
                if (peer > 0 .and. .not. is_pipelined_kernel(operation)) exit
                expected = -1
                actual = -1
                CUDA_CALL( cudaMemcpy(device_out, c_loc(actual), bytes, cudaMemcpyHostToDevice) )
                if (peer == 0) then
                    if (is_pipelined_kernel(operation)) then
                        print*,'is_pipelined_kernel'
                        do i = 1, size(peers, 2)
                            if (any(peers(1:3, i) == 0)) cycle
                            call host%execute(c_loc(input), c_loc(expected), stream, i)
                            call device%execute(device_in, device_out, stream, i, sync=.true.)
                        enddo
                    else
                        call host%execute(c_loc(input), c_loc(expected), stream)
                        call device%execute(device_in, device_out, stream, sync=.true.)
                    endif
                else
                    if (all(peers(1:3, peer) /= 0)) call host%execute(c_loc(input), c_loc(expected), stream, peer)
                    call device%execute(device_in, device_out, stream, peer, sync=.true.)
                endif
                CUDA_CALL( cudaMemcpy(c_loc(actual), device_out, bytes, cudaMemcpyDeviceToHost) )
                write(label, '(a,"(",i0,") ",i0,"->",i0," bytes=",i0," ndims=",i0," layout=",i0," peer=",i0)') &
                    name%raw, operation%val, src%val, dst%val, element_bytes, size(dims), layout, peer
                call test%check(trim(label), all(actual == expected))
            enddo
            call host%destroy()
            call device%destroy()
            if (allocated(peers)) deallocate(peers)
        enddo
        CUDA_CALL( cudaFree(device_out) )
        CUDA_CALL( cudaFree(device_in) )
    end subroutine check_shape
end program test_kernel_device_mixed
