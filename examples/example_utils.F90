#include "dtfft_config.h"
module example_utils
use iso_fortran_env
use iso_c_binding
use dtfft
use dtfft_parameters, only: COMPLEX_STORAGE_SIZE, DOUBLE_COMPLEX_STORAGE_SIZE, DOUBLE_STORAGE_SIZE, FLOAT_STORAGE_SIZE
use dtfft_utils, only: to_str, mem_alloc_host, mem_free_host
#include "_dtfft_mpi.h"
#include "_dtfft_private.h"
#if defined(DTFFT_WITH_CUDA)
use dtfft_parameters, only: NULL_STREAM
use dtfft_interface_cuda_runtime
#include "_dtfft_cuda.h"
#endif
implicit none
private
public :: COMPLEX_STORAGE_SIZE, DOUBLE_COMPLEX_STORAGE_SIZE, DOUBLE_STORAGE_SIZE, FLOAT_STORAGE_SIZE
public :: to_str
#if defined(DTFFT_WITH_CUDA)
public :: NULL_STREAM
#endif
public :: mem_alloc_host, mem_free_host
public :: attach_gpu_to_process
public :: mixed_example_executor
public :: scaleComplexDouble, &
          scaleComplexFloat,  &
          scaleDouble,        &
          scaleFloat

public :: checkAndReportComplexDouble,  &
          checkAndReportComplexFloat,   &
          checkAndReportDouble,         &
          checkAndReportFloat

public :: setTestValuesComplexDouble,   &
          setTestValuesComplexFloat,    &
          setTestValuesDouble,          &
          setTestValuesFloat

public :: complexDoubleH2D,         &
          complexFloatH2D,          &
          doubleH2D,                &
          floatH2D

public :: createGridDims

  interface report
    module procedure :: reportSingle
    module procedure :: reportDouble
  end interface report

#if defined(DTFFT_WITH_CUDA) && !defined(DTFFT_WITH_MOCK_ENABLED)
  interface
    subroutine scaleComplexFloatCUDA(buffer, count, scale, stream) bind(C, name="scaleComplexFloatCUDA")
    import
      type(c_ptr),          value :: buffer
      integer(c_size_t),    value :: count
      integer(c_size_t),    value :: scale
      type(dtfft_stream_t), value :: stream
    end subroutine scaleComplexFloatCUDA

    subroutine scaleComplexDoubleCUDA(buffer, count, scale, stream) bind(C, name="scaleComplexDoubleCUDA")
    import
      type(c_ptr),          value :: buffer
      integer(c_size_t),    value :: count
      integer(c_size_t),    value :: scale
      type(dtfft_stream_t), value :: stream
    end subroutine scaleComplexDoubleCUDA

    subroutine scaleFloatCUDA(buffer, count, scale, stream) bind(C, name="scaleFloatCUDA")
    import
      type(c_ptr),          value :: buffer
      integer(c_size_t),    value :: count
      integer(c_size_t),    value :: scale
      type(dtfft_stream_t), value :: stream
    end subroutine scaleFloatCUDA

    subroutine scaleDoubleCUDA(buffer, count, scale, stream) bind(C, name="scaleDoubleCUDA")
    import
      type(c_ptr),          value :: buffer
      integer(c_size_t),    value :: count
      integer(c_size_t),    value :: scale
      type(dtfft_stream_t), value :: stream
    end subroutine scaleDoubleCUDA
  end interface
#endif

contains

  subroutine reportSingle(tf, tb, local_error, n_global)
    real(real64),       intent(in)  :: tf
    real(real64),       intent(in)  :: tb
    real(real32),       intent(in)  :: local_error
    integer(int64),     intent(in)  :: n_global
    real(real32)        :: errthr

    errthr = 5.0_real32 * log( real(n_global, real32) ) / log(real(2.0, real32)) * (nearest(1._real32, 1._real32) - nearest(1._real32,-1._real32))
    call report_internal(tf, tb, real(local_error, real64), real(errthr, real64))
  end subroutine reportSingle

  subroutine reportDouble(tf, tb, local_error, n_global)
    real(real64),       intent(in)  :: tf
    real(real64),       intent(in)  :: tb
    real(real64),       intent(in)  :: local_error
    integer(int64),     intent(in)  :: n_global
    real(real64)        :: errthr

    errthr = 5.0_real64 * log( real(n_global, real64) ) / log(real(2.0, real64)) * (nearest(1._real64, 1._real64) - nearest(1._real64,-1._real64))
    call report_internal(tf, tb, local_error, errthr)
  end subroutine reportDouble

  subroutine report_internal(tf, tb, local_error, error_threshold)
    real(real64),       intent(in)  :: tf
    real(real64),       intent(in)  :: tb
    real(real64),       intent(in)  :: local_error
    real(real64),       intent(in)  :: error_threshold
    integer(int32)                  :: comm_rank, comm_size, ierr
    real(real64) :: global_error

    call MPI_Comm_size(MPI_COMM_WORLD, comm_size, ierr)
    call MPI_Comm_rank(MPI_COMM_WORLD, comm_rank, ierr)

    call MPI_Allreduce(local_error, global_error, 1, MPI_REAL8, MPI_MAX, MPI_COMM_WORLD, ierr)
    if(comm_rank == 0) then
      write(output_unit, '(a)') repeat("*", 40)
      if(global_error <= error_threshold .and. global_error >= 0._real64) then
        write(output_unit, '(a)') "            Test PASSED!"
      else
        write(output_unit, '(a, d16.5, a, d16.5)') "Test FAILED... error = ", global_error, ' threshold = ', error_threshold
        call MPI_Abort(MPI_COMM_WORLD, -1, ierr)
      endif
      write(output_unit, '(a)') repeat("*", 40)
    endif
    ! A negative time denotes a direction the example did not execute.
    if (tf >= 0) call write_timers("Forward", tf, comm_rank, comm_size)
    if (comm_rank == 0 .and. tf >= 0 .and. tb >= 0) write(output_unit, '(a)') repeat("-", 40)
    if (tb >= 0) call write_timers("Backward", tb, comm_rank, comm_size)
    if(comm_rank == 0) write(output_unit, '(a)') repeat("*", 40)
  end subroutine report_internal

  subroutine write_timers(direction, execution_time, comm_rank, comm_size)
    character(len=*), intent(in)  :: direction
    real(real64),     intent(in)  :: execution_time
    integer(int32),   intent(in)  :: comm_rank
    integer(int32),   intent(in)  :: comm_size
    real(real64) :: max_time, min_time, avg_time
    integer(int32) :: ierr

    call MPI_Allreduce(execution_time, max_time, 1, MPI_REAL8, MPI_MAX, MPI_COMM_WORLD, ierr)
    call MPI_Allreduce(execution_time, min_time, 1, MPI_REAL8, MPI_MIN, MPI_COMM_WORLD, ierr)
    call MPI_Allreduce(execution_time, avg_time, 1, MPI_REAL8, MPI_SUM, MPI_COMM_WORLD, ierr)
    avg_time = avg_time / real(comm_size, real64)

    if ( comm_rank == 0 ) then
      write(output_unit, '(a)') direction//" execution time"
      write(output_unit, '(a)') "  max: "//to_str(max_time)//" [s]"
      write(output_unit, '(a)') "  min: "//to_str(min_time)//" [s]"
      write(output_unit, '(a)') "  avg: "//to_str(avg_time)//" [s]"
    endif
  end subroutine write_timers

  subroutine attach_gpu_to_process() bind(C)
#if defined(DTFFT_WITH_CUDA)
    integer(int32) :: comm_rank, ierr, host_rank, host_size, num_devices
    TYPE_MPI_COMM  :: host_comm
    character(len=5) :: platform_env

    call get_environment_variable("DTFFT_PLATFORM", platform_env)
    ! Default execution on device
    if ( trim(adjustl(platform_env)) == "host" ) return

    CUDA_CALL( cudaGetDeviceCount(num_devices) )
    if ( num_devices == 0 ) return

    call MPI_Comm_rank(MPI_COMM_WORLD, comm_rank, ierr)
    call MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, comm_rank, MPI_INFO_NULL, host_comm, ierr)
    call MPI_Comm_rank(host_comm, host_rank, ierr)
    call MPI_Comm_size(host_comm, host_size, ierr)
    call MPI_Comm_free(host_comm, ierr)

    if ( host_size > num_devices ) return
    CUDA_CALL( cudaSetDevice(host_rank) )
#endif
  end subroutine attach_gpu_to_process

  ! All mixed FFT examples here use a cosine or sine transform on at least one axis.
  integer(c_int32_t) function mixed_example_executor() bind(C)
    use dtfft_config, only: get_conf_platform
#include "dtfft.f03"
    type(dtfft_config_t) :: config
    integer :: ierr, rank

    config = dtfft_config_t(enable_mpi_backends=.true.)
#if defined(DTFFT_WITH_VKFFT) && !defined(DTFFT_WITH_FFTW)
    config%platform = DTFFT_PLATFORM_CUDA
#endif
    call dtfft_set_config(config, ierr); DTFFT_CHECK(ierr)
    mixed_example_executor = DTFFT_EXECUTOR_NONE%val
#ifdef DTFFT_WITH_FFTW
    mixed_example_executor = DTFFT_EXECUTOR_FFTW3%val
#endif
#ifdef DTFFT_WITH_CUDA

    if (get_conf_platform() == DTFFT_PLATFORM_CUDA) then
      call attach_gpu_to_process()
#ifndef DTFFT_WITH_MOCK_ENABLED
      mixed_example_executor = DTFFT_EXECUTOR_NONE%val
#ifdef DTFFT_WITH_VKFFT
      mixed_example_executor = DTFFT_EXECUTOR_VKFFT%val
#endif
#endif
    endif
#endif
    if (mixed_example_executor == DTFFT_EXECUTOR_NONE%val) then
      call MPI_Comm_rank(MPI_COMM_WORLD, rank, ierr)
      if (rank == 0) print '(a)', "Mixed FFT examples need FFTW on HOST or VkFFT on CUDA."
    endif
  end function mixed_example_executor

  subroutine setTestValuesDouble(buffer, buf_size) bind(C, name="setTestValuesDouble")
    type(c_ptr),        intent(in), value :: buffer
    integer(c_size_t),  intent(in), value :: buf_size
    real(real64), pointer :: buf(:)
    real(real64) :: rnd
    integer(int64) :: i

    call c_f_pointer(buffer, buf, [buf_size])
    do i = 1, buf_size
      call random_number(rnd)
      buf(i) = rnd
    enddo
  end subroutine setTestValuesDouble

  subroutine setTestValuesFloat(buffer, buf_size) bind(C, name="setTestValuesFloat")
    type(c_ptr),        intent(in), value :: buffer
    integer(c_size_t),  intent(in), value :: buf_size
    real(real32), pointer :: buf(:)
    real(real32) :: rnd
    integer(int64) :: i
    ! integer :: rank, ierr

    ! call MPI_Comm_rank(MPI_COMM_WORLD, rank, ierr)

    call c_f_pointer(buffer, buf, [buf_size])
    do i = 1, buf_size
      call random_number(rnd)
      buf(i) = rnd
      ! buf(i) = real(rank * 1000 + i, real32) !rnd
    enddo
  end subroutine setTestValuesFloat

  subroutine setTestValuesComplexDouble(buffer, buf_size) bind(C, name="setTestValuesComplexDouble")
    type(c_ptr),        intent(in), value :: buffer
    integer(c_size_t),  intent(in), value :: buf_size
    call setTestValuesDouble(buffer, 2 * buf_size)
  end subroutine setTestValuesComplexDouble

  subroutine setTestValuesComplexFloat(buffer, buf_size) bind(C, name="setTestValuesComplexFloat")
    type(c_ptr),        intent(in), value :: buffer
    integer(c_size_t),  intent(in), value :: buf_size
    call setTestValuesFloat(buffer, 2 * buf_size)
  end subroutine setTestValuesComplexFloat

#define FUNC_NAME doubleH2D
#define FUNC_NAME_STR "doubleH2D"
#define DTYPE real(real64)
#define STORAGE_BYTES DOUBLE_STORAGE_SIZE
#include "h2d.inc"

#define FUNC_NAME floatH2D
#define FUNC_NAME_STR "floatH2D"
#define DTYPE real(real32)
#define STORAGE_BYTES FLOAT_STORAGE_SIZE
#include "h2d.inc"

#define FUNC_NAME complexDoubleH2D
#define FUNC_NAME_STR "complexDoubleH2D"
#define DTYPE complex(real64)
#define STORAGE_BYTES DOUBLE_COMPLEX_STORAGE_SIZE
#include "h2d.inc"

#define FUNC_NAME complexFloatH2D
#define FUNC_NAME_STR "complexFloatH2D"
#define DTYPE complex(real32)
#define STORAGE_BYTES COMPLEX_STORAGE_SIZE
#include "h2d.inc"

  subroutine scaleFloatHost(buffer, buf_size, scale) bind(C, name="scaleFloatHost")
    type(c_ptr),        value :: buffer
    integer(c_size_t),  value :: buf_size
    integer(c_size_t),  value :: scale
    real(real32), pointer :: buf(:)

    call c_f_pointer(buffer, buf, [buf_size])
    buf(:) = buf(:) / real(scale, real32)
  end subroutine scaleFloatHost

  subroutine scaleDoubleHost(buffer, buf_size, scale) bind(C, name="scaleDoubleHost")
    type(c_ptr),        value :: buffer
    integer(c_size_t),  value :: buf_size
    integer(c_size_t),  value :: scale
    real(real64), pointer :: buf(:)

    call c_f_pointer(buffer, buf, [buf_size])
    buf(:) = buf(:) / real(scale, real64)
  end subroutine scaleDoubleHost

  subroutine scaleComplexFloatHost(buffer, buf_size, scale) bind(C, name="scaleComplexFloatHost")
    type(c_ptr),        value :: buffer
    integer(c_size_t),  value :: buf_size
    integer(c_size_t),  value :: scale
    call scaleFloatHost(buffer, 2 * buf_size, scale)
  end subroutine scaleComplexFloatHost

  subroutine scaleComplexDoubleHost(buffer, buf_size, scale) bind(C, name="scaleComplexDoubleHost")
    type(c_ptr),        value :: buffer
    integer(c_size_t),  value :: buf_size
    integer(c_size_t),  value :: scale
    call scaleDoubleHost(buffer, 2 * buf_size, scale)
  end subroutine scaleComplexDoubleHost

#if defined(DTFFT_WITH_MOCK_ENABLED)
  subroutine scaleComplexFloatCUDA(buffer, count, scale, stream) bind(C, name="scaleComplexFloatCUDA")
    type(c_ptr),          value :: buffer
    integer(c_size_t),    value :: count
    integer(c_size_t),    value :: scale
    type(dtfft_stream_t), value :: stream
    call scaleComplexFloatHost(buffer, count, scale)
  end subroutine scaleComplexFloatCUDA

  subroutine scaleComplexDoubleCUDA(buffer, count, scale, stream) bind(C, name="scaleComplexDoubleCUDA")
    type(c_ptr),          value :: buffer
    integer(c_size_t),    value :: count
    integer(c_size_t),    value :: scale
    type(dtfft_stream_t), value :: stream
    call scaleComplexDoubleHost(buffer, count, scale)
  end subroutine scaleComplexDoubleCUDA

  subroutine scaleFloatCUDA(buffer, count, scale, stream) bind(C, name="scaleFloatCUDA")
    type(c_ptr),          value :: buffer
    integer(c_size_t),    value :: count
    integer(c_size_t),    value :: scale
    type(dtfft_stream_t), value :: stream
    call scaleFloatHost(buffer, count, scale)
  end subroutine scaleFloatCUDA

  subroutine scaleDoubleCUDA(buffer, count, scale, stream) bind(C, name="scaleDoubleCUDA")
    type(c_ptr),          value :: buffer
    integer(c_size_t),    value :: count
    integer(c_size_t),    value :: scale
    type(dtfft_stream_t), value :: stream
    call scaleDoubleHost(buffer, count, scale)
  end subroutine scaleDoubleCUDA
#endif

  function checkFloat(check, buf, buf_size) result(err)
    type(c_ptr)         :: check
    type(c_ptr)         :: buf
    integer(c_size_t)   :: buf_size
    real(c_float)       :: err
    real(real32),  pointer :: check_(:)
    real(real32),  pointer :: buf_(:)

    call c_f_pointer(check, check_, [buf_size])
    call c_f_pointer(buf, buf_, [buf_size])
    err = maxval(abs(check_ - buf_))
  end function checkFloat

  function checkDouble(check, buf, buf_size) result(err)
    type(c_ptr)         :: check
    type(c_ptr)         :: buf
    integer(c_size_t)  :: buf_size
    real(c_double)     :: err
    real(real64),  pointer :: check_(:)
    real(real64),  pointer :: buf_(:)

    call c_f_pointer(check, check_, [buf_size])
    call c_f_pointer(buf, buf_, [buf_size])
    err = maxval(abs(check_ - buf_))
  end function checkDouble

  function checkComplexFloat(check, buf, buf_size) result(err)
    type(c_ptr)         :: check
    type(c_ptr)         :: buf
    integer(c_size_t)  :: buf_size
    real(c_float)      :: err
    err = checkFloat(check, buf, 2 * buf_size)
  end function checkComplexFloat

  function checkComplexDouble(check, buf, buf_size) result(err)
    type(c_ptr)         :: check
    type(c_ptr)         :: buf
    integer(c_size_t)  :: buf_size
    real(c_double)     :: err
    err = checkDouble(check, buf, 2 * buf_size)
  end function checkComplexDouble

  subroutine createGridDims(ndims, dims, grid, starts, counts) bind(C, name="createGridDims")
    integer(c_int32_t), intent(in), value :: ndims
    integer(c_int32_t), intent(in)    :: dims(*)
    integer(c_int32_t), intent(inout) :: grid(*)
    integer(c_int32_t), intent(out)   :: starts(*)
    integer(c_int32_t), intent(out)   :: counts(*)
    integer(int32) :: comm_size, comm_rank, temp_rank, i, ierr
    integer(int32) :: coords(ndims)

    call MPI_Comm_size(MPI_COMM_WORLD, comm_size, ierr)
    call MPI_Comm_rank(MPI_COMM_WORLD, comm_rank, ierr)
    call MPI_Dims_create(comm_size, ndims, grid, ierr)

    coords(:) = 0
    temp_rank = comm_rank

    do i = 1, ndims
      coords(i) = mod(temp_rank, grid(i))
      temp_rank = temp_rank / grid(i)
    end do

    do i = 1, ndims
      counts(i) = dims(i) / grid(i)
      starts(i) = coords(i) * counts(i)

      if (coords(i) == grid(i) - 1) then
        counts(i) = counts(i) + mod(dims(i), grid(i))
      end if
    end do
  end subroutine createGridDims


#define FUNC_NAME scaleComplexDouble
#define FUNC_NAME_STR "scaleComplexDouble"
#define DTYPE complex(real64)
#include "scale.inc"

#define FUNC_NAME scaleComplexFloat
#define FUNC_NAME_STR "scaleComplexFloat"
#define DTYPE complex(real32)
#include "scale.inc"

#define FUNC_NAME scaleDouble
#define FUNC_NAME_STR "scaleDouble"
#define DTYPE real(real64)
#include "scale.inc"

#define FUNC_NAME scaleFloat
#define FUNC_NAME_STR "scaleFloat"
#define DTYPE real(real32)
#include "scale.inc"


#define STORAGE_BYTES DOUBLE_COMPLEX_STORAGE_SIZE
#define FUNC_NAME checkAndReportComplexDouble
#define FUNC_NAME_STR "checkAndReportComplexDouble"
#define CHECK_FUNC checkComplexDouble
#define ERROR_PRECISION c_double
#include "check_and_report.inc"

#define STORAGE_BYTES COMPLEX_STORAGE_SIZE
#define FUNC_NAME checkAndReportComplexFloat
#define FUNC_NAME_STR "checkAndReportComplexFloat"
#define CHECK_FUNC checkComplexFloat
#define ERROR_PRECISION c_float
#include "check_and_report.inc"

#define STORAGE_BYTES DOUBLE_STORAGE_SIZE
#define FUNC_NAME checkAndReportDouble
#define FUNC_NAME_STR "checkAndReportDouble"
#define CHECK_FUNC checkDouble
#define ERROR_PRECISION c_double
#include "check_and_report.inc"

#define STORAGE_BYTES FLOAT_STORAGE_SIZE
#define FUNC_NAME checkAndReportFloat
#define FUNC_NAME_STR "checkAndReportFloat"
#define CHECK_FUNC checkFloat
#define ERROR_PRECISION c_float
#include "check_and_report.inc"
end module example_utils
