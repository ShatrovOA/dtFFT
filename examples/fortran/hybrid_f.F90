! Run on one node with one GPU rank and one CPU rank.
!   mpiexec -n 2 ./build-hybrid/examples/hybrid_f

#include "dtfft_config.h"
program hybrid_f
use iso_fortran_env, only: int32, int64, real64
use iso_c_binding, only: c_loc, c_size_t
use dtfft
use example_utils, only: complexDoubleH2D, scaleComplexDouble, checkAndReportComplexDouble, NULL_STREAM
use dtfft_interface_cuda_runtime, only: cudaDeviceSynchronize, cudaSetDevice, cudaStreamSynchronize, cudaSuccess
#include "_dtfft_mpi.h"
#include "dtfft.f03"
implicit none
  integer(int32), parameter :: DIMS(3) = [48, 32, 24]
  integer(int32), parameter :: GPU_RANKS = 1
  integer(c_size_t), parameter :: GLOBAL_SIZE = product(int(DIMS, c_size_t))
  integer(int32) :: rank, comm_size, ierr, counts(3), i, local_size
  integer(int64) :: alloc_size, aux_size
  logical :: on_cuda
  real(real64) :: tf, tb, start_time
  complex(real64), allocatable, target :: reference(:)
  complex(real64), pointer :: input(:), output(:), aux(:)
  type(dtfft_executor_t) :: executor
  type(dtfft_config_t) :: config
  type(dtfft_plan_c2c_t) :: plan
  type(dtfft_stream_t) :: stream

  call MPI_Init(ierr)
  call MPI_Comm_rank(MPI_COMM_WORLD, rank, ierr)
  call MPI_Comm_size(MPI_COMM_WORLD, comm_size, ierr)
  if (comm_size <= GPU_RANKS) then
    if (rank == 0) print '(a,i0,a)', "Launch more than ", GPU_RANKS, " MPI ranks."
    call MPI_Finalize(ierr)
    stop 1
  endif
  on_cuda = rank < GPU_RANKS
  if (on_cuda) call check_cuda(cudaSetDevice(rank))
  print '(a,i0,2a)', "Rank ", rank, ": ", merge("CUDA", "HOST", on_cuda)
  ! Communicate through MPI on every rank and choose the local FFT executor.
  config = dtfft_config_t(backend=DTFFT_BACKEND_MPI_P2P, enable_z_slab=.false.)
#ifdef DTFFT_WITH_FFTW
  executor = DTFFT_EXECUTOR_FFTW3
#else
  executor = DTFFT_EXECUTOR_MKL
#endif
  if (on_cuda) config%platform = DTFFT_PLATFORM_CUDA
#ifndef DTFFT_WITH_MOCK_ENABLED
#ifdef DTFFT_WITH_CUFFT
  if (on_cuda) executor = DTFFT_EXECUTOR_CUFFT
#else
  if (on_cuda) executor = DTFFT_EXECUTOR_VKFFT
#endif
#endif
  call dtfft_set_config(config, ierr); DTFFT_CHECK(ierr)

  ! Every rank supplies the same global dimensions in Fortran order (X, Y, Z).
  call plan%create(DIMS, precision=DTFFT_DOUBLE, executor=executor, error_code=ierr); DTFFT_CHECK(ierr)
  call plan%report(ierr); DTFFT_CHECK(ierr)
  call plan%get_local_sizes(in_counts=counts, alloc_size=alloc_size, error_code=ierr); DTFFT_CHECK(ierr)
  aux_size = plan%get_aux_size(ierr); DTFFT_CHECK(ierr)
  stream = NULL_STREAM
  if (on_cuda) then
    call plan%get_stream(stream, ierr); DTFFT_CHECK(ierr)
  endif

  ! The plan allocates ordinary host memory or device memory on this rank.
  call plan%mem_alloc(alloc_size, input, error_code=ierr); DTFFT_CHECK(ierr)
  call plan%mem_alloc(alloc_size, output, error_code=ierr); DTFFT_CHECK(ierr)
  call plan%mem_alloc(max(1_int64, aux_size), aux, error_code=ierr); DTFFT_CHECK(ierr)

  ! Prepare a reference on the host and copy it to the rank's plan buffer.
  local_size = product(counts)
  allocate(reference(local_size))
  do i = 1, local_size
    reference(i) = cmplx(rank + 1, real(mod(i, 13) - 6, real64) / 13, real64)
  enddo
  call complexDoubleH2D(c_loc(reference), c_loc(input), int(local_size, c_size_t), config%platform%val)
  if (on_cuda) call check_cuda(cudaDeviceSynchronize())

  ! All ranks execute both transforms, regardless of where their buffers live.
  start_time = MPI_Wtime()
  call plan%execute(input, output, DTFFT_EXECUTE_FORWARD, aux, ierr); DTFFT_CHECK(ierr)
  if (on_cuda) call check_cuda(cudaStreamSynchronize(stream))
  tf = MPI_Wtime() - start_time

  start_time = MPI_Wtime()
  call plan%execute(output, input, DTFFT_EXECUTE_BACKWARD, aux, ierr); DTFFT_CHECK(ierr)
  if (on_cuda) call check_cuda(cudaStreamSynchronize(stream))
  tb = MPI_Wtime() - start_time

  call scaleComplexDouble(executor%val, c_loc(input), int(local_size, c_size_t), &
                          GLOBAL_SIZE, config%platform%val, stream)
#ifndef DTFFT_WITH_MOCK_ENABLED
  call checkAndReportComplexDouble(GLOBAL_SIZE, tf, tb, c_loc(input), int(local_size, c_size_t), &
                                  c_loc(reference), config%platform%val)
#else
  call checkAndReportComplexDouble(GLOBAL_SIZE, tf, tb, c_loc(input), int(local_size, c_size_t), c_loc(reference))
#endif

  call plan%mem_free(aux, ierr); DTFFT_CHECK(ierr)
  call plan%mem_free(output, ierr); DTFFT_CHECK(ierr)
  call plan%mem_free(input, ierr); DTFFT_CHECK(ierr)
  call plan%destroy(ierr); DTFFT_CHECK(ierr)
  call MPI_Finalize(ierr)

contains

  subroutine check_cuda(status)
    integer(int32), intent(in) :: status
    integer(int32) :: mpi_error

    if (status /= cudaSuccess) then
      print '(a,i0)', "CUDA error = ", status
      call MPI_Abort(MPI_COMM_WORLD, status, mpi_error)
    endif
  end subroutine check_cuda

end program hybrid_f
