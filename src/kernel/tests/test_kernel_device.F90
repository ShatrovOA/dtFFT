program test_device_kernels
use iso_c_binding
use iso_fortran_env
use dtfft_abstract_kernel
use dtfft_interface_cuda_runtime
use dtfft_interface_cuda
use dtfft_interface_nvrtc
use dtfft_config
use dtfft_kernel_device
use dtfft_kernel_host
use dtfft_pencil, only: DTFFT_FORMAT_COMPLEX_INTERLEAVED, DTFFT_FORMAT_COMPLEX_PLANAR
use dtfft_parameters
use dtfft_utils
use test_suite, only: test_suite_t
#include "_dtfft_cuda.h"
#include "_dtfft_mpi.h"
#include "_dtfft_private.h"
implicit none
    integer(int32) :: ierror
    integer(int32), parameter :: uneven_neighbors(5, 3) = reshape([18, 0, 1, 0, 0, &
        18, 25, 1, 0, 0, 18, 130, 1, 450, 450], [5, 3])
    type(dtfft_stream_t) :: stream
    type(test_suite_t)   :: test

    call test%create("Device Kernels")

    ierror = init_internal()
    ierror = load_cuda()
    ierror = load_nvrtc()

    CUDA_CALL( cudaStreamCreate(stream) )

    call check_planar_messages()
    call check_empty_neighbors()
    call execute_test([18, 155], KERNEL_PERMUTE_FORWARD)
    call execute_test([18, 155], KERNEL_PACK)
    call execute_test([18, 155], KERNEL_UNPACK)
    call execute_test([18, 155], KERNEL_PACK_FORWARD)
    print*,'DONE 4'
    call execute_test([18, 155], KERNEL_PACK, uneven_neighbors)
    call execute_test([18, 155], KERNEL_UNPACK, uneven_neighbors)


    call execute_test([18, 33, 155], KERNEL_PERMUTE_FORWARD)
    call execute_test([18, 33, 155], KERNEL_PERMUTE_BACKWARD)
    call execute_test([18, 33, 155], KERNEL_PERMUTE_BACKWARD_START)
    call execute_test([18, 33, 155], KERNEL_PERMUTE_BACKWARD_END)
    call execute_test([18, 33, 155], KERNEL_PACK)
    call execute_test([18, 33, 155], KERNEL_UNPACK)
    call execute_test([18, 33, 155], KERNEL_PACK_FORWARD)
    call execute_test([18, 33, 155], KERNEL_PACK_BACKWARD)

    CUDA_CALL( cudaStreamDestroy(stream) )

    call test%finalize()

contains

    subroutine check_empty_neighbors()
        integer(int32), parameter :: peers(5, 3) = reshape([0, 1, 1, 0, 0, &
            1, 0, 1, 0, 0, 1, 1, 0, 0, 0], [5, 3])
        real(real32), target :: input, output
        type(kernel_device) :: dev
        type(c_ptr) :: source, dest

        input = 1
        output = -1
        CUDA_CALL( cudaMalloc(source, FLOAT_STORAGE_SIZE) )
        CUDA_CALL( cudaMalloc(dest, FLOAT_STORAGE_SIZE) )
        CUDA_CALL( cudaMemcpy(source, c_loc(input), FLOAT_STORAGE_SIZE, cudaMemcpyHostToDevice) )
        CUDA_CALL( cudaMemcpy(dest, c_loc(output), FLOAT_STORAGE_SIZE, cudaMemcpyHostToDevice) )
        call dev%create([1, 1, 1], DTFFT_EXHAUSTIVE, FLOAT_STORAGE_SIZE, KERNEL_PACK, peers)
        call dev%execute(source, dest, stream, sync=.true.)
        CUDA_CALL( cudaMemcpy(c_loc(output), dest, FLOAT_STORAGE_SIZE, cudaMemcpyDeviceToHost) )
        call test%check("pack with only empty neighbors preserves output", output == -1)
        call dev%destroy()
        CUDA_CALL( cudaFree(dest) )
        CUDA_CALL( cudaFree(source) )
    end subroutine

    subroutine check_planar_messages()
        integer(int32), parameter :: dims(2) = [5, 3]
        integer(int32)            :: peers(5, 2)
        integer                   :: i, peer, x, y, j
        real(real64), target      :: input(30), expected(30), result(30)
        type(kernel_device)       :: dev
        type(c_ptr)               :: source, dest
        integer(int64), parameter :: bytes = 15 * DOUBLE_COMPLEX_STORAGE_SIZE

        do i = 1, 15
            input(2*i-1:2*i) = [real(i, real64), real(-i, real64)]
        enddo
        peers(:, 1) = [2, 3, 1, 0, 0]
        peers(:, 2) = [3, 3, 1, 2, 6]
        do peer = 1, 2
            do y = 0, 2
                do x = 0, peers(1, peer)-1
                    i = 1 + x + 5*y + peers(4, peer)
                    j = 1 + 2*peers(5, peer) + x + 2*peers(1, peer)*y
                    expected(j) = input(2*i-1)
                    expected(j+peers(1, peer)) = input(2*i)
                enddo
            enddo
        enddo
        CUDA_CALL( cudaMalloc(source, bytes) )
        CUDA_CALL( cudaMalloc(dest, bytes) )
        CUDA_CALL( cudaMemcpy(source, c_loc(input), bytes, cudaMemcpyHostToDevice) )
        call dev%create(dims, DTFFT_ESTIMATE, DOUBLE_COMPLEX_STORAGE_SIZE, KERNEL_PACK, peers, &
                        input_format = DTFFT_FORMAT_COMPLEX_INTERLEAVED, output_format = DTFFT_FORMAT_COMPLEX_PLANAR)
        result = 0
        CUDA_CALL( cudaMemcpy(dest, c_loc(result), bytes, cudaMemcpyHostToDevice) )
        ! call dev%execute(source, dest, stream, neighbor=2, sync=.true.)
        ! CUDA_CALL( cudaMemcpy(c_loc(result), dest, bytes, cudaMemcpyDeviceToHost) )
        ! j = 2*peers(5, 2)
        ! call test%check("pack only the selected peer", all(result(:j) == 0) .and. all(result(j+1:) == expected(j+1:)))
        call dev%execute(source, dest, stream, sync=.true.)
        CUDA_CALL( cudaMemcpy(c_loc(result), dest, bytes, cudaMemcpyDeviceToHost) )
        call test%check("per-peer real and imaginary planes", all(result == expected))
        call dev%destroy()

        peers(4:5, :) = peers(5:4:-1, :)
        result = 0
        CUDA_CALL( cudaMemcpy(source, c_loc(result), bytes, cudaMemcpyHostToDevice) )
        call dev%create(dims, DTFFT_ESTIMATE, DOUBLE_COMPLEX_STORAGE_SIZE, KERNEL_UNPACK, peers, &
                        input_format = DTFFT_FORMAT_COMPLEX_PLANAR, output_format = DTFFT_FORMAT_COMPLEX_INTERLEAVED)
        call dev%execute(dest, source, stream, sync=.true.)
        CUDA_CALL( cudaMemcpy(c_loc(result), source, bytes, cudaMemcpyDeviceToHost) )
        call test%check("merge per-peer planes", all(result == input))
        call dev%destroy()
        CUDA_CALL( cudaFree(source) )
        CUDA_CALL( cudaFree(dest) )
    end subroutine

    subroutine execute_test(dims, kernel_type, neighbors)
        integer(int32),           intent(in) :: dims(:)
        type(kernel_type_t),      intent(in) :: kernel_type
        integer(int32), optional, intent(in) :: neighbors(:, :)
        type(c_ptr)                          :: p1, p2, p2_host, p3, gold
        integer(int32), allocatable          :: locals(:, :)
        type(dtfft_effort_t)                 :: effort
        type(kernel_device)                  :: dev
        type(kernel_host)                    :: host
        real(real32), pointer, contiguous    :: p2_host_(:), p3_(:), gold_(:)
        integer(int32)                       :: i
        real(real32)                         :: rnd
        type(string)                         :: kernel_string

        effort = DTFFT_ESTIMATE
        if ( present(neighbors) ) then
            allocate(locals, source=neighbors)
            effort = DTFFT_EXHAUSTIVE
        else
            allocate(locals(5, 1), source=0_int32)
            locals(1:size(dims), 1) = dims(:)
            if ( size(dims) == 2 ) locals(3, 1) = 1
        endif

        kernel_string = get_kernel_string(kernel_type)
        print*, 'Testing kernel '//kernel_string%raw//', ndims = '//to_str(size(dims))

        call dev%create(dims, effort, FLOAT_STORAGE_SIZE, kernel_type, locals)
         print*,'created device'
        call host%create(dims, effort, FLOAT_STORAGE_SIZE, kernel_type, locals)
        print*,'created host'
        if ( present(neighbors) ) then
            call test%check("DEVICE largest neighbor", dev%get_largest_neighbor(), 3_int32)
            call test%check("HOST largest neighbor", host%get_largest_neighbor(), 3_int32)
        endif

        CUDA_CALL( cudaMalloc(p1, FLOAT_STORAGE_SIZE * product(dims)) )
        CUDA_CALL( cudaMalloc(p2, FLOAT_STORAGE_SIZE * product(dims)) )
        p2_host = mem_alloc_host(FLOAT_STORAGE_SIZE * product(dims))
        p3 = mem_alloc_host(FLOAT_STORAGE_SIZE * product(dims))
        gold = mem_alloc_host(FLOAT_STORAGE_SIZE * product(dims))

        call c_f_pointer(p3, p3_, [product(dims)])
        call c_f_pointer(gold, gold_, [product(dims)])
        ! gold_ = -1._real32
        do i = 1, product(dims)
            call random_number(rnd)
            p3_(i) = rnd * real(i, real32)
        enddo

        CUDA_CALL( cudaMemcpy(p1, p3, FLOAT_STORAGE_SIZE * product(dims), cudaMemcpyHostToDevice) )
        CUDA_CALL( cudaDeviceSynchronize() )
print*,'executing host'
        call host%execute(p3, gold, stream, 1)
print*,'done'
        call dev%execute(p1, p2, stream, 1)

        CUDA_CALL( cudaDeviceSynchronize() )
        call c_f_pointer(p2_host, p2_host_, [product(dims)])
        p2_host_(:) = -1._real32
        CUDA_CALL( cudaMemcpy(p2_host, p2, FLOAT_STORAGE_SIZE * product(dims), cudaMemcpyDeviceToHost) )

        ! call c_f_pointer(p2_host, p2_host_, [product(dims)])
        do i = 1, product(dims)
            if (abs(p2_host_(i) - gold_(i)) > 1e-6) then
                print*, 'i = ', i, 'gold = ', gold_(i), 'dev = ', p2_host_(i)
                INTERNAL_ERROR("Mismatch between device and host results")
            end if
        enddo
        call mem_free_host(p2_host)
        call mem_free_host(p3)
        call mem_free_host(gold)
        CUDA_CALL( cudaFree(p1) )
        CUDA_CALL( cudaFree(p2) )
        call dev%destroy()
        call host%destroy()
        print*, 'SUCCESS'
    end subroutine execute_test
end program test_device_kernels
