! Synthesize a complex plane wave from one coefficient of a Fourier / cosine spectrum.
!   mpiexec -n 2 ./build/examples/mixed_2d_f
#include "dtfft_config.h"
program mixed_2d_f
  use iso_fortran_env, only: real32, real64, int64, error_unit
  use iso_c_binding, only: c_loc, c_int32_t
  use dtfft
  use example_utils, only: mixed_example_executor, floatH2D, checkAndReportComplexFloat
#ifdef DTFFT_WITH_CUDA
  use dtfft_interface_cuda_runtime, only: cudaDeviceSynchronize, cudaGetErrorString
#include "_dtfft_cuda.h"
#endif
#include "_dtfft_mpi.h"
#include "dtfft.f03"
  implicit none
  integer, parameter :: nx = 32, ny = 19, kx = 3
  complex(real32), parameter :: amplitude = (1.0_real32, -0.5_real32)
  real(real32), parameter :: pi = acos(-1.0_real32)
  type(dtfft_plan_mixed_t) :: plan
  type(dtfft_executor_t) :: executor
  type(dtfft_pencil_t) :: pencil
  integer :: ierr, rank, starts(2), counts(2), out_starts(2), out_counts(2), column, i
  integer(int64) :: alloc_size
  real(real32), allocatable, target :: modes(:,:)
  complex(real32), allocatable, target :: samples(:,:)
  complex(real32), pointer :: field(:)
  real(real32), pointer :: spectrum(:)
  real(real32) :: phase
  real(real64) :: tb
#ifdef DTFFT_WITH_CUDA
  type(dtfft_platform_t) :: platform
#endif

  call MPI_Init(ierr)
  call MPI_Comm_rank(MPI_COMM_WORLD, rank, ierr)
  executor%val = mixed_example_executor()
  if (executor == DTFFT_EXECUTOR_NONE) then
    call MPI_Finalize(ierr)
    stop 77
  endif
  call plan%create([nx,ny], [DTFFT_TRANSFORM_C2C, DTFFT_TRANSFORM_R2R], &
                   kinds=[DTFFT_DCT_2, DTFFT_DCT_2], precision=DTFFT_SINGLE, executor=executor, error_code=ierr)
  DTFFT_CHECK(ierr)
  call plan%get_local_sizes(starts, counts, out_starts, out_counts, alloc_size, ierr); DTFFT_CHECK(ierr)
  call plan%mem_alloc(alloc_size, field, error_code=ierr); DTFFT_CHECK(ierr)
  call plan%mem_alloc(2 * alloc_size, spectrum, error_code=ierr); DTFFT_CHECK(ierr)
  allocate(modes(2 * out_counts(1), out_counts(2)), samples(counts(1), counts(2)))

  ! The Y pencil stores a row for each local kx. Its default layout is
  ! [Re(ky=0..ny-1), Im(ky=0..ny-1)]. Set only the ky=0 coefficient.
  pencil = plan%get_pencil(DTFFT_LAYOUT_Y_PENCILS, ierr); DTFFT_CHECK(ierr)
  modes = 0
  column = kx - out_starts(2) + 1
  if (column >= 1 .and. column <= out_counts(2)) then
    modes(1,column) = real(amplitude)
    if (pencil%format == DTFFT_FORMAT_COMPLEX_PLANAR) then
      modes(ny+1,column) = aimag(amplitude)
    else
      modes(2,column) = aimag(amplitude)
    endif
  endif
#ifdef DTFFT_WITH_CUDA
  platform = plan%get_platform(ierr); DTFFT_CHECK(ierr)
  call floatH2D(c_loc(modes), c_loc(spectrum), size(modes,kind=int64), platform%val)
  if (platform == DTFFT_PLATFORM_CUDA) then
    CUDA_CALL(cudaDeviceSynchronize())
  endif
#else
  call floatH2D(c_loc(modes), c_loc(spectrum), size(modes,kind=int64))
#endif
  tb = MPI_Wtime()
  call plan%execute(spectrum, field, DTFFT_EXECUTE_BACKWARD, error_code=ierr); DTFFT_CHECK(ierr)
#ifdef DTFFT_WITH_CUDA
  if (platform == DTFFT_PLATFORM_CUDA) then
    CUDA_CALL(cudaDeviceSynchronize())
  endif
#endif
  tb = MPI_Wtime() - tb

  ! The inverse DCT of its DC mode is constant along Y. The unnormalized
  ! inverse Fourier transform of mode kx is exp(+2*pi*i*kx*x/nx).
  do i = 1, counts(1)
    phase = 2*pi*kx*(starts(1)+i-1)/nx
    samples(i,:) = amplitude * exp(cmplx(0.0_real32, phase, real32))
  enddo
  if (rank == 0) print '(a,i0)', "Inverse Fourier / cosine mode ", kx
#ifdef DTFFT_WITH_CUDA
  call checkAndReportComplexFloat(int(nx*ny,int64), -1.0_real64, tb, c_loc(field), size(samples,kind=int64), &
                                  c_loc(samples), platform%val)
#else
  call checkAndReportComplexFloat(int(nx*ny,int64), -1.0_real64, tb, c_loc(field), size(samples,kind=int64), c_loc(samples))
#endif
  deallocate(modes, samples)
  call plan%mem_free(spectrum)
  call plan%mem_free(field)
  call plan%destroy(ierr); DTFFT_CHECK(ierr)
  call MPI_Finalize(ierr)
end program mixed_2d_f
