#include "dtfft_config.h"
program test_backend_mpi
use iso_c_binding
use iso_fortran_env
use dtfft_backend_mpi
use dtfft_abstract_backend
! use dtfft_abstract_compressor
use dtfft_abstract_kernel
use dtfft_kernel_host
! #ifdef DTFFT_WITH_ZFP
! use dtfft_compressor_zfp
! #elif defined(DTFFT_WITH_SZ3)
! use dtfft_compressor_sz3
! #endif
#ifdef DTFFT_WITH_CUDA
use dtfft_kernel_device
#endif
use dtfft_errors,          only: DTFFT_SUCCESS
use dtfft_parameters
use dtfft_pencil,          only: pencil
use dtfft_utils
use test_suite, only: test_suite_t, alloc_buffer, free_buffer, copy_to_platform, copy_from_platform
#include "_dtfft_mpi.h"
implicit none
    integer(int32) :: ierr, comm_rank, comm_size
    integer(int32) :: n_backends, n_platforms, global_sizes(4)
    type(dtfft_backend_t) :: backends(10)
    type(dtfft_platform_t) :: platforms(2)
    type(pencil), target :: pencils(1)
    TYPE_MPI_COMM :: comms(1)
    type(test_suite_t) :: test

    call test%create("MPI Backends")
    call MPI_Comm_rank(MPI_COMM_WORLD, comm_rank, ierr)
    call MPI_Comm_size(MPI_COMM_WORLD, comm_size, ierr)

    n_backends = 0
    call add_backend(DTFFT_BACKEND_MPI_P2P)
    call add_backend(DTFFT_BACKEND_MPI_A2A)
    call add_backend(DTFFT_BACKEND_MPI_P2P_PIPELINED)
    call add_backend(DTFFT_BACKEND_MPI_P2P_SCHEDULED)
    call add_backend(DTFFT_BACKEND_MPI_P2P_FUSED)
#ifdef DTFFT_WITH_RMA
    call add_backend(DTFFT_BACKEND_MPI_RMA)
    call add_backend(DTFFT_BACKEND_MPI_RMA_PIPELINED)
    call add_backend(DTFFT_BACKEND_MPI_RMA_FUSED)
#endif

    platforms(1) = DTFFT_PLATFORM_HOST
    n_platforms = 1
#if defined(DTFFT_WITH_CUDA) && !defined(DTFFT_RUNNING_CICD)
    platforms(2) = DTFFT_PLATFORM_CUDA
    n_platforms = 2
#endif

    global_sizes(1) = 5
    global_sizes(2) = 13
    global_sizes(3) = 75
    global_sizes(4) = 115

    ! Give each source-destination pair exactly two elements.
    call run_backend(DTFFT_BACKEND_MPI_A2A, 2 * comm_size**2, DTFFT_PLATFORM_HOST)

    block
        integer(int32) :: i, j, k
        do k = 1, n_platforms
            do j = 1, size(global_sizes)
                if (comm_rank == 0) then
                    write(output_unit, '(a,i0)') "Testing platform "//get_platform_string(platforms(k))//" with global size ", global_sizes(j)
                end if
                do i = 1, n_backends
                    call run_backend(backends(i), global_sizes(j), platforms(k))
                end do
            enddo
        enddo
    end block

    call test%finalize()

contains

    subroutine add_backend(b)
        type(dtfft_backend_t), intent(in) :: b
        n_backends = n_backends + 1
        backends(n_backends) = b
    end subroutine add_backend

  !------------------------------------------------------------
  ! Compute the local slice for a given rank.
  ! Mirrors dtfft_pencil get_local_size: the last `res` ranks get one extra.
  !------------------------------------------------------------
    pure subroutine local_size(n_global, nprocs, rank, lstart, lcount)
        integer(int32), intent(in)  :: n_global, nprocs, rank
        integer(int32), intent(out) :: lstart, lcount
        integer(int32) :: res, base, i

        base   = n_global / nprocs
        res    = mod(n_global, nprocs)
        lcount = base + merge(1, 0, rank >= nprocs - res)
        lstart = 0
        do i = 0, rank - 1
            lstart = lstart + base + merge(1, 0, i >= nprocs - res)
        end do
    end subroutine local_size

  !------------------------------------------------------------
  ! Main per-backend test routine.
  !
  ! 1D buffer redistribution:
  !   Each rank r owns local_size(r) = block_dist(N_GLOBAL, comm_size, r) floats.
  !   Rank r splits its local_size(r) into comm_size chunks and sends chunk s
  !   to rank s.  Counts are in floats (base_storage = FLOAT_STORAGE_SIZE,
  !   scaler = 1, so element == float).
  !
  !   send_count(r→s) = block_dist(local_size(r), comm_size, s)
  !   recv_count(r←s) = block_dist(local_size(s), comm_size, r)
  !------------------------------------------------------------
  subroutine run_backend(b, global_size, platform)
    type(dtfft_backend_t),  intent(in)  :: b
    integer(int32),         intent(in)  :: global_size
    type(dtfft_platform_t), intent(in)  :: platform

    integer(int32), allocatable :: send_counts(:), recv_counts(:)
    integer(int32), allocatable :: send_displs(:), recv_displs(:)
    ! integer(int32), allocatable :: all_send_counts(:), all_recv_counts(:)
    real(real32),   allocatable, target :: in_buf(:), out_buf(:), aux_buf(:)
    type(c_ptr) :: in_ptr, out_ptr, aux_ptr
    class(abstract_kernel), allocatable :: pack, unpack
    type(backend_mpi)      :: backend
    type(backend_helper)   :: helper
    integer(int32), allocatable :: pack_locals(:,:), unpack_locals(:,:)
    integer(int32) :: r, err_local, buffer_size, ierr
    integer(int32) :: my_local_size, my_start    ! this rank's slice of N_GLOBAL
    integer(int32) :: rs, rc                     ! remote start/count (temp)
    integer(int64) :: aux_bytes, buffer_bytes, input_bytes
    integer(int32) :: total_recv
    real(real32)   :: expected, got

    allocate(send_counts(comm_size), recv_counts(comm_size))
    allocate(send_displs(comm_size), recv_displs(comm_size))
    ! allocate(all_send_counts(comm_size), all_recv_counts(comm_size))

    comms(1) = MPI_COMM_WORLD
    call helper%create(platform, MPI_COMM_WORLD, comms, .false., pencils)

    if ( platform == DTFFT_PLATFORM_HOST ) then
        allocate(kernel_host :: pack)
        allocate(kernel_host :: unpack)
#ifdef DTFFT_WITH_CUDA
    else
        allocate(kernel_device :: pack)
        allocate(kernel_device :: unpack)
#endif
    endif

    call local_size(global_size, comm_size, comm_rank, my_start, my_local_size)

    allocate(pack_locals(5, comm_size))
    send_displs(1) = 0
    ! ---- how many of THIS rank's elements go to each rank? ----
    do r = 0, comm_size - 1
      call local_size(my_local_size, comm_size, r, rs, rc)
      send_counts(r + 1) = rc
      if ( r > 0 ) then
        send_displs(r + 1) = send_displs(r) + send_counts(r)
      endif

      pack_locals(1:2, r + 1) = 1
      pack_locals(3, r + 1) = rc
      pack_locals(4:5, r + 1) = send_displs(r + 1)
    end do

    call MPI_Alltoall(send_counts, 1, MPI_INTEGER, recv_counts, 1, MPI_INTEGER, MPI_COMM_WORLD, ierr)

    ! ---- send_count(this→s): split my local buffer into comm_size chunks ----
    
    ! total_send = 0
    ! do r = 1, comm_size
    !   call local_slice(my_local_size, comm_size, r - 1, rs, rc)
    !   send_counts(r) = rc
    !   send_displs(r) = total_send
    !   total_send = total_send + rc

    ! end do

    ! ---- recv_count(this←s): chunk of rank s's buffer destined for this rank ----
    allocate(unpack_locals(5, comm_size))
    total_recv = 0
    recv_displs(1) = 0
    do r = 1, comm_size
      ! call local_slice(all_local_sizes(r), comm_size, comm_rank, rs, rc)
      ! recv_counts(r) = rc
      ! recv_displs(r) = total_recv
      if ( r > 1) recv_displs(r) = recv_displs(r - 1) + recv_counts(r - 1)
      ! total_recv = total_recv + rc
      unpack_locals(1:2, r) = 1
      unpack_locals(3, r) = recv_counts(r)
      unpack_locals(4:5, r) = recv_displs(r)
    end do
    total_recv = sum(recv_counts)

    if ( comm_rank == 0 ) then
        print*,'Running backend = '//dtfft_get_backend_string(b)
    endif
    ! ---- create backend (base_storage = FLOAT_STORAGE_SIZE, scaler = 1) ----
    call backend%create(b, helper, platform, 1_int8, &
                        send_displs, send_counts, recv_displs, recv_counts, &
                        FLOAT_STORAGE_SIZE)

    if (b == DTFFT_BACKEND_MPI_A2A .and. platform == DTFFT_PLATFORM_HOST) then
        call test%check("MPI_A2A uses fixed counts only for uniform blocks", &
                        backend%use_alltoall .eqv. (mod(global_size, comm_size**2) == 0))
    endif

    call pack%create([max(my_local_size, 1)], DTFFT_ESTIMATE, FLOAT_STORAGE_SIZE, KERNEL_COPY_PIPELINED, pack_locals)
    call unpack%create([max(total_recv, 1)], DTFFT_ESTIMATE, FLOAT_STORAGE_SIZE, KERNEL_COPY_PIPELINED, unpack_locals)
    if (backend%is_pipelined .or. backend%is_fused) then
        call backend%set_pack_kernel(pack)
        call backend%set_unpack_kernel(unpack)
    end if


    buffer_size = max(my_local_size, total_recv, 1)
    allocate(in_buf(buffer_size), out_buf(buffer_size))
    in_buf  = 0.0_real32
    out_buf = -3.0_real32

    ! fill in_buf: each rank's local slice with its rank+1 value
    in_buf(1:my_local_size) = real(comm_rank + 1, real32)

    in_ptr = c_loc(in_buf)
    out_ptr = c_loc(out_buf)
    aux_ptr = c_null_ptr
    aux_bytes = backend%get_aux_bytes()
    ALL_REDUCE_INPLACE(aux_bytes, MPI_INTEGER8, MPI_MAX, MPI_COMM_WORLD, ierr)
    ! if (comm_rank == 0) 
    ! print*,'aux_bytes = ',aux_bytes
    if (aux_bytes > 0) then
        allocate(aux_buf(aux_bytes / FLOAT_STORAGE_SIZE))
        aux_buf = -2.0_real32
        aux_ptr = c_loc(aux_buf)
    end if

    buffer_bytes = buffer_size * FLOAT_STORAGE_SIZE
    if (platform == DTFFT_PLATFORM_CUDA) then
        ! A receive-heavy rank may have only its outgoing data in the input allocation.
        input_bytes = buffer_bytes
        if (b == DTFFT_BACKEND_MPI_P2P .or. b == DTFFT_BACKEND_MPI_A2A) input_bytes = max(1, my_local_size) * FLOAT_STORAGE_SIZE
        in_ptr = alloc_buffer(platform, input_bytes)
        out_ptr = alloc_buffer(platform, buffer_bytes)
        call copy_to_platform(platform, in_ptr, c_loc(in_buf), input_bytes)
        call copy_to_platform(platform, out_ptr, c_loc(out_buf), buffer_bytes)
        if (aux_bytes > 0) then
            aux_ptr = alloc_buffer(platform, aux_bytes)
            call copy_to_platform(platform, aux_ptr, c_loc(aux_buf), aux_bytes)
        end if
    end if

    ! ---- execute ----
    call backend%execute(in_ptr, out_ptr, NULL_STREAM, aux_ptr, EXEC_BLOCKING, err_local)
    call test%check("FAIL ["//dtfft_get_backend_string(b)//"] execute error = "//to_str(err_local), err_local, DTFFT_SUCCESS)

    if (platform == DTFFT_PLATFORM_CUDA) then
        call copy_from_platform(platform, c_loc(out_buf), out_ptr, buffer_bytes)
    end if

    do r = 1, comm_size
        if (recv_counts(r) > 0) then
            expected = real(r, real32)   ! sender rank+1
            got = out_buf(recv_displs(r) + 1)
            call test%assert_false("FAIL ["//dtfft_get_backend_string(b)//"] from rank "//to_str(r - 1)// &
                    " expected="//to_str(expected)//" got="//to_str(got), abs(got - expected) > 1.0e-6_real32)
        end if
    end do

    call MPI_Barrier(MPI_COMM_WORLD, ierr)
    ! ---- report ----
    ! if (comm_rank == 0) then
    !     write(output_unit, '(a)') "  PASSED ["//dtfft_get_backend_string(b)//"]"
    ! end if

    call pack%destroy()
    call unpack%destroy()
    deallocate(pack, unpack)
    call backend%destroy()
    call helper%destroy()
    if (platform == DTFFT_PLATFORM_CUDA) then
        call free_buffer(platform, in_ptr)
        call free_buffer(platform, out_ptr)
        if (aux_bytes > 0) call free_buffer(platform, aux_ptr)
    end if
    deallocate(in_buf, out_buf)
    if (allocated(aux_buf)) deallocate(aux_buf)
    deallocate(send_counts, recv_counts, send_displs, recv_displs)
    ! deallocate(all_local_sizes)
  end subroutine run_backend

end program test_backend_mpi
