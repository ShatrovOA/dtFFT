.. _f_link:

#####################
Fortran API Reference
#####################

The ``dtFFT`` library provides a header file, ``dtfft.f03``, which can be included in Fortran source files using ``#include "dtfft.f03"``.
This file defines the ``DTFFT_CHECK`` macro for checking error codes returned by library functions:

.. code-block:: fortran

  call plan%execute(a, b, DTFFT_EXECUTE_FORWARD, aux, error_code)
  DTFFT_CHECK(error_code)  ! Checks for execution errors

All library functionality is contained in the Fortran module ``dtfft``, which should be imported with the ``use dtfft`` statement in your code.

Error Codes
===========

.. f:function:: dtfft_get_error_string(error_code)

  Gets the string description of an error code

  :p integer(int32) error_code [in]: Error code to convert to string
  :r character(len=:), allocatable: Error string explaining error.

All error codes that ``dtFFT`` can return are listed below.

.. f:variable:: DTFFT_SUCCESS

  Successful execution

.. f:variable:: DTFFT_ERROR_MPI_FINALIZED

  MPI_Init is not called or MPI_Finalize has already been called

.. f:variable:: DTFFT_ERROR_PLAN_NOT_CREATED

  Plan not created

.. f:variable:: DTFFT_ERROR_INVALID_TRANSPOSE_TYPE

  Invalid ``transpose_type`` provided

.. f:variable:: DTFFT_ERROR_INVALID_N_DIMENSIONS

  Invalid Number of dimensions provided. Valid options are 2 and 3

.. f:variable:: DTFFT_ERROR_INVALID_DIMENSION_SIZE

  One or more provided dimension sizes <= 0

.. f:variable:: DTFFT_ERROR_INVALID_COMM_TYPE

  Invalid communicator type provided

.. f:variable:: DTFFT_ERROR_INVALID_PRECISION

  Invalid ``precision`` parameter provided

.. f:variable:: DTFFT_ERROR_INVALID_EFFORT

  Invalid ``effort`` parameter provided

.. f:variable:: DTFFT_ERROR_INVALID_EXECUTOR

  Invalid ``executor`` parameter provided

.. f:variable:: DTFFT_ERROR_INVALID_COMM_DIMS

  Number of dimensions in provided Cartesian communicator > Number of dimension passed to `create` subroutine

.. f:variable:: DTFFT_ERROR_INVALID_COMM_FAST_DIM

  Passed Cartesian communicator with number of processes in 1st (fastest varying) dimension > 1

.. f:variable:: DTFFT_ERROR_MISSING_R2R_KINDS

  For R2R plan, ``kinds`` parameter must be passed if ``executor`` != :f:var:`DTFFT_EXECUTOR_NONE`

.. f:variable:: DTFFT_ERROR_INVALID_R2R_KINDS

  Invalid values detected in ``kinds`` parameter

.. f:variable:: DTFFT_ERROR_R2C_TRANSPOSE_PLAN

  Legacy error code for requesting a transpose-only R2C plan.

.. f:variable:: DTFFT_ERROR_R2C_EXECUTE_CALLED

  Execution was requested for an R2C plan or a mixed plan containing R2C with
  ``executor = DTFFT_EXECUTOR_NONE``.

.. f:variable:: DTFFT_ERROR_INPLACE_TRANSPOSE

  Inplace transpose is not supported

.. f:variable:: DTFFT_ERROR_INVALID_AUX

  Invalid ``aux`` buffer provided

.. f:variable:: DTFFT_ERROR_INVALID_DIM

  Invalid ``dim`` passed to :f:func:`get_pencil`

.. f:variable:: DTFFT_ERROR_INVALID_USAGE

  Invalid API Usage. Probably passed NULL pointer

.. f:variable:: DTFFT_ERROR_PLAN_IS_CREATED

  Trying to create already created plan

.. f:variable:: DTFFT_ERROR_ALLOC_FAILED

  Internal allocation failed

.. f:variable:: DTFFT_ERROR_FREE_FAILED

  Internal memory free failed

.. f:variable:: DTFFT_ERROR_INVALID_ALLOC_BYTES

  Invalid ``alloc_bytes`` provided

.. f:variable:: DTFFT_ERROR_DLOPEN_FAILED

  Dynamic library loading failed

.. f:variable:: DTFFT_ERROR_DLSYM_FAILED

  Dynamic library symbol lookup failed

.. f:variable:: DTFFT_ERROR_PENCIL_ARRAYS_SIZE_MISMATCH

  Sizes of starts and counts arrays passed to dtfft_pencil_t constructor do not match.

.. f:variable:: DTFFT_ERROR_PENCIL_ARRAYS_INVALID_SIZES

  Sizes of starts and counts < 2 or > 3 provided to dtfft_pencil_t constructor.

.. f:variable:: DTFFT_ERROR_PENCIL_INVALID_COUNTS

  Invalid counts provided to dtfft_pencil_t constructor.

.. f:variable:: DTFFT_ERROR_PENCIL_INVALID_STARTS

  Invalid starts provided to dtfft_pencil_t constructor.

.. f:variable:: DTFFT_ERROR_PENCIL_SHAPE_MISMATCH

  Processes have same lower bounds but different sizes in some dimensions.

.. f:variable:: DTFFT_ERROR_PENCIL_OVERLAP

  Pencil overlap detected, i.e. two processes share same part of global space

.. f:variable:: DTFFT_ERROR_PENCIL_NOT_CONTINUOUS

  Local pencils do not cover the global space without gaps.

.. f:variable:: DTFFT_ERROR_PENCIL_NOT_INITIALIZED

  Pencil is not initialized, i.e. constructor subroutine was not called

.. f:variable:: DTFFT_ERROR_INVALID_MEASURE_WARMUP_ITERS

  Invalid `n_measure_warmup_iters` provided

.. f:variable:: DTFFT_ERROR_INVALID_MEASURE_ITERS

  Invalid `n_measure_iters` provided

.. f:variable:: DTFFT_ERROR_INVALID_REQUEST

  Invalid `dtfft_request_t` provided

.. f:variable:: DTFFT_ERROR_TRANSPOSE_ACTIVE

  Attempting to execute already active transposition

.. f:variable:: DTFFT_ERROR_TRANSPOSE_NOT_ACTIVE

  Attempting to finalize non-active transposition

.. f:variable:: DTFFT_ERROR_R2R_FFT_NOT_SUPPORTED

  Selected ``executor`` do not support R2R FFTs

.. f:variable:: DTFFT_ERROR_GPU_INVALID_STREAM

  Invalid stream provided

.. f:variable:: DTFFT_ERROR_INVALID_BACKEND

  Invalid backend provided

.. f:variable:: DTFFT_ERROR_GPU_NOT_SET

  Multiple MPI Processes located on same host share same GPU which is not supported

.. f:variable:: DTFFT_ERROR_VKFFT_R2R_2D_PLAN

  When using R2R FFT and executor type is vkFFT and plan uses Z-slab optimization, it is required that types of R2R transform are same in X and Y directions

.. f:variable:: DTFFT_ERROR_BACKENDS_DISABLED

  Passed ``effort`` ==  :f:var:`DTFFT_PATIENT` but all Backends has been disabled by :f:type:`dtfft_config_t`.

.. f:variable:: DTFFT_ERROR_NOT_DEVICE_PTR

  One of pointers passed to :f:func:`execute` or :f:func:`transpose` cannot be accessed from device

.. f:variable:: DTFFT_ERROR_NOT_NVSHMEM_PTR

  One of pointers passed to :f:func:`execute` or :f:func:`transpose` is not and ``NVSHMEM`` pointer

.. f:variable:: DTFFT_ERROR_INVALID_PLATFORM

  Invalid platform provided

.. f:variable:: DTFFT_ERROR_INVALID_PLATFORM_EXECUTOR

  Invalid executor provided for selected platform

.. f:variable:: DTFFT_ERROR_INVALID_PLATFORM_BACKEND

  Invalid backend provided for selected platform

.. f:variable:: DTFFT_ERROR_COMPRESSION_CUDA_NOT_SUPPORTED

  CUDA support is not available for compression

.. f:variable:: DTFFT_ERROR_COMPRESSION_INVALID_RATE

  Invalid compression rate

.. f:variable:: DTFFT_ERROR_COMPRESSION_INVALID_PRECISION

  Invalid compression precision

.. f:variable:: DTFFT_ERROR_COMPRESSION_INVALID_TOLERANCE

  Invalid compression tolerance

.. f:variable:: DTFFT_ERROR_FILE_NOT_FOUND

  Plan file cannot be opened

.. f:variable:: DTFFT_ERROR_FILE_INVALID

  Plan file is not a valid ``dtFFT`` plan file or is corrupted

.. f:variable:: DTFFT_ERROR_FILE_VERSION_MISMATCH

  Plan file layout is not one this version of ``dtFFT`` can read: either newer than this
  library understands, or an older layout that is no longer supported

.. f:variable:: DTFFT_ERROR_FILE_PLAN_MISMATCH

  Plan stored in file does not match current run: different number of MPI processes,
  different plan class, different platform, or a backend that is not available in this build

.. f:variable:: DTFFT_ERROR_FILE_WRITE_FAILED

  Failed to write plan to file

.. f:variable:: DTFFT_ERROR_FILE_BACKEND_NOT_SUPPORTED

  Plan file contains a backend that is not supported by this build

Basic types
===========


dtfft_execute_t
---------------------

.. f:type:: dtfft_execute_t

  Enumerated type used to specify the direction of execution in the :f:func:`execute` method.

Type Parameters
_____________________

.. f:variable:: DTFFT_EXECUTE_FORWARD

  Forward execution: Performs the sequence XYZ to YXZ to ZXY.

.. f:variable:: DTFFT_EXECUTE_BACKWARD

  Backward execution: Performs the sequence ZXY to YXZ to XYZ.

------

dtfft_transpose_t
-----------------------

.. f:type:: dtfft_transpose_t

  Enumerated type used to specify the transposition direction in the :f:func:`transpose` method.

Type Parameters
_____________________

.. f:variable:: DTFFT_TRANSPOSE_X_TO_Y

  Transpose from Fortran X-aligned to Fortran Y-aligned

.. f:variable:: DTFFT_TRANSPOSE_Y_TO_X

  Transpose from Fortran Y-aligned to Fortran X-aligned

.. f:variable:: DTFFT_TRANSPOSE_Y_TO_Z

  Transpose from Fortran Y-aligned to Fortran Z aligned

.. f:variable:: DTFFT_TRANSPOSE_Z_TO_Y

  Transpose from Fortran Z-aligned to Fortran Y-aligned

.. f:variable:: DTFFT_TRANSPOSE_X_TO_Z

  Transpose from Fortran X-aligned to Fortran Z-aligned

.. note:: This value is valid to pass only in 3D Plan and value returned by :f:func:`get_z_slab_enabled` must be ``.true.``

.. f:variable:: DTFFT_TRANSPOSE_Z_TO_X

  Transpose from Fortran Z aligned to Fortran X aligned

.. note:: This value is valid to pass only in 3D Plan and value returned by :f:func:`get_z_slab_enabled` must be ``.true.``

------

dtfft_reshape_t
-----------------------

.. f:type:: dtfft_reshape_t

  Enumerated type used to specify the reshape direction in the :f:func:`reshape` method.

Type Parameters
_____________________

.. f:variable:: DTFFT_RESHAPE_X_BRICKS_TO_PENCILS

  Perform reshape to X-aligned pencils from X-aligned bricks

.. f:variable:: DTFFT_RESHAPE_X_PENCILS_TO_BRICKS

  Perform reshape to X-aligned bricks from X-aligned pencils

.. f:variable:: DTFFT_RESHAPE_Z_PENCILS_TO_BRICKS

  Perform reshape to Z-aligned bricks from Z-aligned pencils

.. f:variable:: DTFFT_RESHAPE_Z_BRICKS_TO_PENCILS

  Perform reshape to Z-aligned pencils from Z-aligned bricks

.. f:variable:: DTFFT_RESHAPE_Y_PENCILS_TO_BRICKS

  Perform reshape to Y-aligned bricks from Y-aligned pencils. This is an alias to :f:var:`DTFFT_RESHAPE_Z_PENCILS_TO_BRICKS` for 2D plans

.. f:variable:: DTFFT_RESHAPE_Y_BRICKS_TO_PENCILS

  Perform reshape to Y-aligned pencils from Y-aligned bricks. This is an alias to :f:var:`DTFFT_RESHAPE_Z_BRICKS_TO_PENCILS` for 2D plans

------

dtfft_executor_t
-----------------------

.. f:type:: dtfft_executor_t

  Type that specifies external FFT executor

Type Parameters
_____________________

.. f:variable:: DTFFT_EXECUTOR_NONE

  Do not create any FFT plans. Creates transpose only plan.

.. f:variable:: DTFFT_EXECUTOR_FFTW3

  FFTW3 Executor (Host only)

.. f:variable:: DTFFT_EXECUTOR_MKL

  MKL DFTI Executor (Host only)

.. f:variable:: DTFFT_EXECUTOR_CUFFT

  CUFFT Executor (GPU Only)

.. f:variable:: DTFFT_EXECUTOR_VKFFT

  VkFFT Executor (GPU Only)

Related Type functions
______________________

.. f:function:: dtfft_get_executor_string(executor)

  Gets the string description of an error code

  :p dtfft_executor_t executor [in]: Executor type to convert to string
  :r character(len=:), allocatable: String representation of dtfft_executor_t

------

dtfft_effort_t
-----------------------

.. f:type:: dtfft_effort_t

  Type that specifies effort that ``dtFFT`` should use when creating plan

Type Parameters
_____________________

.. f:variable:: DTFFT_ESTIMATE

  Create plan as fast as possible

.. f:variable:: DTFFT_MEASURE

  Will attempt to find best MPI Grid decomposition.
  Passing this flag and MPI Communicator with cartesian topology to any plan constructor is same as ``DTFFT_ESTIMATE``

.. f:variable:: DTFFT_PATIENT

  This effort option extends ``DTFFT_MEASURE`` by selecting the best-performing communication backend for All-to-All communications.

.. f:variable:: DTFFT_EXHAUSTIVE

  This maximum-effort option extends ``DTFFT_PATIENT`` by including kernel autotuning (both host and GPU, depending on the execution platform) and selecting the best-performing backend for reshape operations.

  This level also enables autotuning of :f:type:`dtfft_transpose_mode_t` by executing each generic backend twice. It is not recommended to use this effort level with **Global-dimension workflow** on a huge number of processes.

------

dtfft_precision_t
-----------------------

.. f:type:: dtfft_precision_t

  Type that specifies precision of ``dtFFT`` plan

Type Parameters
_____________________

.. f:variable:: DTFFT_SINGLE

  Use Single precision

.. f:variable:: DTFFT_DOUBLE

  Use Double precision

Related Type functions
______________________

.. f:function:: dtfft_get_precision_string(precision)

  Gets the string description of an error code

  :p dtfft_precision_t precision [in]: Precision level to convert to string
  :r character(len=:), allocatable: String representation of dtfft_precision_t

------

dtfft_transform_t
-----------------

.. f:type:: dtfft_transform_t

  Specifies the forward transform for one axis of a :f:type:`dtfft_plan_mixed_t`.

Type Parameters
_______________

.. f:variable:: DTFFT_TRANSFORM_R2R

  Apply the cosine or sine transform selected by the corresponding
  :f:type:`dtfft_r2r_kind_t` entry. For complex data, transform the real
  and imaginary components independently.

.. f:variable:: DTFFT_TRANSFORM_C2C

  Apply a complex Fourier transform along the full axis. When this follows
  real-valued stages, the imaginary components start at zero.

.. f:variable:: DTFFT_TRANSFORM_R2C

  Transform real data to a complex spectrum. An axis of length ``N`` yields
  ``floor(N/2) + 1`` complex coefficients.

.. f:variable:: DTFFT_TRANSFORM_NONE

  Skip the local transform on this axis. Its extent and data format are
  preserved, and the plan still performs the required redistributions.

------

dtfft_r2r_kind_t
-----------------------

.. f:type:: dtfft_r2r_kind_t

  Type that specifies various kinds of R2R FFTs

Type Parameters
_____________________

.. f:variable:: DTFFT_DCT_1

  DCT-I (Logical N=2*(n-1), inverse is :f:var:`DTFFT_DCT_1`)

.. f:variable:: DTFFT_DCT_2

  DCT-II (Logical N=2*n, inverse is :f:var:`DTFFT_DCT_3`)

.. f:variable:: DTFFT_DCT_3

  DCT-III (Logical N=2*n, inverse is :f:var:`DTFFT_DCT_2`)

.. f:variable:: DTFFT_DCT_4

  DCT-IV (Logical N=2*n, inverse is :f:var:`DTFFT_DCT_4`)

.. f:variable:: DTFFT_DST_1

  DST-I (Logical N=2*(n+1), inverse is :f:var:`DTFFT_DST_1`)

.. f:variable:: DTFFT_DST_2

  DST-II (Logical N=2*n, inverse is :f:var:`DTFFT_DST_3`)

.. f:variable:: DTFFT_DST_3

  DST-III (Logical N=2*n, inverse is :f:var:`DTFFT_DST_2` )

.. f:variable:: DTFFT_DST_4

  DST-IV (Logical N=2*n, inverse is :f:var:`DTFFT_DST_4`)

------

dtfft_backend_t
---------------

.. f:type:: dtfft_backend_t

  Type that specifies various GPU Backend present in ``dtFFT``

Type Parameters
_____________________

.. f:variable:: DTFFT_BACKEND_MPI_DATATYPE

  Backend that uses MPI datatypes.

  Not really recommended to use when ``platform`` is :f:var:`DTFFT_PLATFORM_CUDA`, since it is a million times slower than other backends. It is present here just to show how slow MPI Datatypes are for GPU usage

.. f:variable:: DTFFT_BACKEND_MPI_P2P

  MPI peer-to-peer algorithm

.. f:variable:: DTFFT_BACKEND_MPI_P2P_PIPELINED

  MPI peer-to-peer algorithm with overlapping data copying and unpacking

.. f:variable:: DTFFT_BACKEND_MPI_A2A

  MPI backend using MPI_Alltoallv

.. f:variable:: DTFFT_BACKEND_MPI_RMA

  MPI RMA backend

.. f:variable:: DTFFT_BACKEND_MPI_RMA_PIPELINED

  Pipelined MPI RMA backend

.. f:variable:: DTFFT_BACKEND_MPI_P2P_SCHEDULED

  MPI peer-to-peer algorithm with scheduled communication

.. f:variable:: DTFFT_BACKEND_MPI_P2P_FUSED

  MPI peer-to-peer pipelined algorithm with overlapping packing, exchange and unpacking with scheduled communication

.. f:variable:: DTFFT_BACKEND_MPI_RMA_FUSED

  MPI RMA pipelined algorithm with overlapping packing, exchange and unpacking with scheduled communication

.. f:variable:: DTFFT_BACKEND_MPI_P2P_COMPRESSED

  MPI peer-to-peer compressed algorithm

.. f:variable:: DTFFT_BACKEND_MPI_RMA_COMPRESSED

  MPI RMA compressed algorithm

.. f:variable:: DTFFT_BACKEND_NCCL

  NCCL backend

.. f:variable:: DTFFT_BACKEND_NCCL_PIPELINED

  NCCL backend with overlapping data copying and unpacking

.. f:variable:: DTFFT_BACKEND_NCCL_COMPRESSED

  NCCL backend that performs compression before data exchange and decompression after.

.. f:variable:: DTFFT_BACKEND_CUFFTMP

  cuFFTMp backend

.. f:variable:: DTFFT_BACKEND_CUFFTMP_PIPELINED

  cuFFTMp backend that uses additional buffer to avoid extra copy and gain performance.

.. f:variable:: DTFFT_BACKEND_ADAPTIVE

  Adaptive backend that selects best backend for each transpose/reshape operation during plan creation.

Related Type functions
_______________________

.. f:function:: dtfft_get_backend_string(backend)

  Gets the string description of a GPU backend

  :p dtfft_backend_t backend [in]:
    Backend
  :r character(len=:), allocatable string:
    Backend string

.. f:function:: dtfft_get_backend_pipelined(backend)

  .. deprecated:: 3.3.0
    For auxiliary buffer sizing, use ``plan%get_aux_bytes()``.

  Check if backend is pipelined

  :p dtfft_backend_t backend [in]: Backend to check
  :r logical:
    ``.true.`` if backend is pipelined, ``.false.`` otherwise

------

dtfft_transpose_mode_t
----------------------

.. f:type:: dtfft_transpose_mode_t

  Type that specifies at which stage the local transposition is performed during global exchange.

Type Parameters
_______________

.. f:variable:: DTFFT_TRANSPOSE_MODE_PACK

  Perform transposition during the packing stage (Sender side).

.. f:variable:: DTFFT_TRANSPOSE_MODE_UNPACK

  Perform transposition during the unpacking stage (Receiver side).

------

dtfft_access_mode_t
-------------------

.. f:type:: dtfft_access_mode_t

  Type that specifies the memory access pattern (optimization target) for local transposition in Generic backends.

Type Parameters
_______________

.. f:variable:: DTFFT_ACCESS_MODE_WRITE

  Optimize for contiguous write access (default).

.. f:variable:: DTFFT_ACCESS_MODE_READ

  Optimize for contiguous read access.

------

dtfft_compression_mode_t
------------------------

.. f:type:: dtfft_compression_mode_t

  Type that specifies compression mode.

Type Parameters
_______________

.. f:variable:: DTFFT_COMPRESSION_MODE_LOSSLESS

  Lossless compression mode.

.. f:variable:: DTFFT_COMPRESSION_MODE_FIXED_RATE

  Fixed rate compression mode. This mode is unique for ZFP compression library.

.. f:variable:: DTFFT_COMPRESSION_MODE_FIXED_PRECISION

  Fixed precision compression mode. This mode targets relative error.

.. f:variable:: DTFFT_COMPRESSION_MODE_FIXED_ACCURACY

  Fixed accuracy compression mode. This mode targets absolute error.

------

dtfft_compression_lib_t
-----------------------

.. f:type:: dtfft_compression_lib_t

  Type that specifies compression library.

Type Parameters
_______________

.. f:variable:: DTFFT_COMPRESSION_LIB_ZFP

  ZFP compression library.
  Supported modes:

    Host: all modes

    CUDA: only :f:var:`DTFFT_COMPRESSION_MODE_FIXED_RATE`

.. f:variable:: DTFFT_COMPRESSION_LIB_SZ3

  SZ3 host compression library.
  Supported modes:

    Host:
      - :f:var:`DTFFT_COMPRESSION_MODE_LOSSLESS`
      - :f:var:`DTFFT_COMPRESSION_MODE_FIXED_PRECISION`
      - :f:var:`DTFFT_COMPRESSION_MODE_FIXED_ACCURACY`

    CUDA: not supported

.. f:variable:: DTFFT_COMPRESSION_LIB_SZP

  SZp host compression library.
  Supported modes:

    Host:
      - :f:var:`DTFFT_COMPRESSION_MODE_FIXED_PRECISION`
      - :f:var:`DTFFT_COMPRESSION_MODE_FIXED_ACCURACY`

    CUDA: not supported

.. .. f:variable:: DTFFT_COMPRESSION_LIB_CUSZ

..   cuSZ GPU compression library.

.. f:variable:: DTFFT_COMPRESSION_LIB_CUSZP

  cuSZp GPU compression library. Supported modes:

    CUDA: only :f:var:`DTFFT_COMPRESSION_MODE_FIXED_ACCURACY`
    
    Host: not supported

.. f:variable:: DTFFT_COMPRESSION_LIB_BITCOMP

  bitcomp compression library. Supported modes:

    Host:
      - :f:var:`DTFFT_COMPRESSION_MODE_LOSSLESS`
      - :f:var:`DTFFT_COMPRESSION_MODE_FIXED_PRECISION`
      - :f:var:`DTFFT_COMPRESSION_MODE_FIXED_ACCURACY`

    CUDA:
      - :f:var:`DTFFT_COMPRESSION_MODE_LOSSLESS`
      - :f:var:`DTFFT_COMPRESSION_MODE_FIXED_ACCURACY`

------

dtfft_compression_config_t
--------------------------

.. f:type:: dtfft_compression_config_t

  Type that specifies compression configuration.

  :f dtfft_compression_lib_t compression_lib:
    Compression library to use.

  :f dtfft_compression_mode_t compression_mode:
    Compression mode to use.

  :f real(real64) rate:
    Rate for ``DTFFT_COMPRESSION_MODE_FIXED_RATE``.

  :f integer(int32) precision:
    Precision for ``DTFFT_COMPRESSION_MODE_FIXED_PRECISION``.

  :f real(real64) tolerance:
    Tolerance for ``DTFFT_COMPRESSION_MODE_FIXED_ACCURACY``.

------

dtfft_config_t
-----------------------

.. f:type:: dtfft_config_t

  Type that can be used to set additional configuration parameters to ``dtFFT``

  :f logical enable_log:
    Should dtFFT print additional information during plan creation or not.

    Default is ``.false.``

  :f logical enable_z_slab:
    Should ``dtFFT`` use Z-slab optimization or not.

    Default is ``.true.``

    One should consider disabling Z-slab optimization in order to resolve :f:var:`DTFFT_ERROR_VKFFT_R2R_2D_PLAN` error or when underlying FFT implementation of 2D plan is too slow.

    In all other cases it is considered that Z-slab is always faster, since it reduces number of data transpositions.

  :f logical enable_y_slab:
    Should ``dtFFT`` use Y-slab optimization or not.

    Default is ``.false.``

    One should consider disabling Y-slab optimization in order to resolve :f:var:`DTFFT_ERROR_VKFFT_R2R_2D_PLAN` error or when underlying FFT implementation of 2D plan is too slow.

    In all other cases it is considered that Y-slab is always faster, since it reduces number of data transpositions.

  :f integer(int32) n_measure_warmup_iters:
    Number of warmup iterations to execute during backend and kernel autotuning when effort level is ``DTFFT_MEASURE`` or higher.

    Default is 2

  :f integer(int32) n_measure_iters:
    Number of iterations to execute during backend and kernel autotuning when effort level is ``DTFFT_MEASURE`` or higher.

    Default is 5

    When ``dtFFT`` is built with CUDA support, this value also used to determine number
    of iterations when selecting block of threads for NVRTC transpose kernel

  :f type(dtfft_platform_t) platform:

    Selects platform to execute plan.

    Default is :f:var:`DTFFT_PLATFORM_HOST`

    This option is only defined in a build with device support. Even when dtFFT is built with device support, it does not necessarily mean that all plans must be device-related.

    .. note:: This field is only present in the API when ``dtFFT`` was compiled with CUDA Support.

  :f type(dtfft_stream_t) stream:

    Main CUDA stream that will be used in dtFFT.

    A new configuration selects a stream managed by dtFFT. Set this field
    to ``dtfft_stream_t(c_null_ptr)`` to use CUDA stream 0.

    :f:func:`get_stream` returns the stream associated with the plan.
    A user-created stream must remain valid until the plan is destroyed.

    .. note:: This field is only present in the API when ``dtFFT`` was compiled with CUDA Support.

  :f type(dtfft_backend_t) backend:

    Backend that will be used by dtFFT when ``effort`` is ``DTFFT_ESTIMATE`` or ``DTFFT_MEASURE``.

    Default for HOST platform is :f:var:`DTFFT_BACKEND_MPI_DATATYPE`.

    Default for CUDA platform is :f:var:`DTFFT_BACKEND_NCCL` if NCCL is enabled, otherwise :f:var:`DTFFT_BACKEND_MPI_P2P`.

  :f type(dtfft_backend_t) reshape_backend:

    Backend that will be used by dtFFT for reshape operations.

    Defaults are same as `backend`.

  :f logical enable_datatype_backend:
    Should ``DTFFT_BACKEND_MPI_DATATYPE`` be considered for autotuning when ``effort`` is ``DTFFT_PATIENT`` or ``DTFFT_EXHAUSTIVE``.

    Default is ``.true.``

    This option only works when ``platform`` is ``DTFFT_PLATFORM_HOST``.
    When ``platform`` is ``DTFFT_PLATFORM_CUDA``, ``DTFFT_BACKEND_MPI_DATATYPE`` is always disabled during autotuning.

  :f logical enable_mpi_backends:

    Should MPI Backends be enabled when ``effort`` is ``DTFFT_PATIENT`` or ``DTFFT_EXHAUSTIVE``.

    Default is ``.false.``

    The following applies only to CUDA builds.
    MPI Backends are disabled by default during autotuning process due to OpenMPI Bug https://github.com/open-mpi/ompi/issues/12849
    It was noticed that during plan autotuning GPU memory not being freed completely.
    For example:
    1024x1024x512 C2C, double precision, single GPU, using Z-slab optimization, with MPI backends enabled, plan autotuning will leak 8Gb GPU memory.
    Without Z-slab optimization, running on 4 GPUs, will leak 24Gb on each of the GPUs.

    One of the workarounds is to disable MPI Backends by default, which is done here.

    Other is to pass "--mca btl_smcuda_use_cuda_ipc 0" to ``mpiexec``,
    but it was noticed that disabling CUDA IPC seriously affects overall performance of MPI algorithms

  :f logical enable_pipelined_backends:

    Should pipelined backends be enabled when ``effort`` is ``DTFFT_PATIENT`` or ``DTFFT_EXHAUSTIVE``.

    Default is ``.true.``

  :f logical enable_rma_backends:

    Should RMA backends be enabled when ``effort`` is ``DTFFT_PATIENT`` or ``DTFFT_EXHAUSTIVE``.

    Default is ``.true.``

  :f logical enable_fused_backends:

    Should fused backends be enabled when ``effort`` is ``DTFFT_PATIENT`` or ``DTFFT_EXHAUSTIVE``.

    Default is ``.true.``

  :f logical enable_nccl_backends:
    Should NCCL Backends be enabled when ``effort`` is ``DTFFT_PATIENT`` or ``DTFFT_EXHAUSTIVE``.

    Default is ``.true.``

    .. note:: This field is only present in the API when ``dtFFT`` was compiled with CUDA Support.

  :f logical enable_nvshmem_backends:
    Should NVSHMEM Backends be enabled when ``effort`` is ``DTFFT_PATIENT`` or ``DTFFT_EXHAUSTIVE``.

    Default is ``.true.``

    .. note:: This field is only present in the API when ``dtFFT`` was compiled with CUDA Support.

  :f logical enable_kernel_autotune:
    Should dtFFT try to optimize kernel launch parameters during plan creation when ``effort`` is below ``DTFFT_EXHAUSTIVE``.

    Default is ``.false.``

    Kernel optimization is always enabled for ``DTFFT_EXHAUSTIVE`` effort level.
    Setting this option to true enables kernel optimization for lower effort levels (``DTFFT_ESTIMATE``, ``DTFFT_MEASURE``, ``DTFFT_PATIENT``).
    This may increase plan creation time but can improve runtime performance.
    Since kernel optimization is performed without data transfers, the time increase is usually minimal.

    This option can also be controlled using the ``DTFFT_ENABLE_KERNEL_AUTOTUNE`` environment variable.

  :f logical interleaved_output:
    Use interleaved complex output for a mixed FFT plan whose last active transform is R2R after C2C or R2C.
    The default is ``.false.`` (planar rows). Set ``DTFFT_INTERLEAVED_OUTPUT=1`` to enable it.
    See :f:func:`execute` and :f:func:`transpose` for the output layouts.

  :f logical enable_fourier_reshape:
    Should dtFFT execute reshapes from pencils to bricks and vice versa in Fourier space during calls to ``execute``.

    Default is ``.false.``

    When enabled, data will be in brick layout in Fourier space, which may be useful for certain operations
    between forward and backward transforms. However, this requires additional data transpositions
    and will reduce overall FFT performance.

    This option can also be controlled using the ``DTFFT_ENABLE_FOURIER_RESHAPE`` environment variable.

  :f dtfft_transpose_mode_t transpose_mode:
    Specifies at which stage the local transposition is performed during global exchange.

    Default is :f:var:`DTFFT_TRANSPOSE_MODE_PACK`

  :f dtfft_access_mode_t access_mode:
    Specifies the memory access pattern (write/read) for local transposition in Generic backends.

    Default is :f:var:`DTFFT_ACCESS_MODE_WRITE`

    This option can also be controlled using the ``DTFFT_ACCESS_MODE`` environment variable.

  :f int32 block_size:
    Tile edge length, in array elements, for blocked host kernels when autotuning
    is disabled. This is the number of elements along each dimension, not the
    total number of elements in a tile.

    Default is 0, which disables blocking. Valid values are 0, 4, 8, 16, 32, and 64.

  :f int32 co_threshold:
    Recursion threshold for cache-oblivious host kernels: stop subdividing a block
    and process it directly when it contains no more than this many elements.

    Default is 1024. The value must be non-negative.

  :f logical enable_compressed_backends:
    Should compressed backends be enabled when ``effort`` is ``DTFFT_PATIENT`` or ``DTFFT_EXHAUSTIVE``.

    Default is ``.false.``

    Only fixed-rate compression can be used during autotuning, since it provides predictable performance characteristics and does not require data-dependent decisions at runtime.
    To enable compressed backends during autotuning, set this option to ``.true.``, set compression type to ``DTFFT_COMPRESSION_MODE_FIXED_RATE`` and provide desired compression rate.

    This option can also be controlled using the ``DTFFT_ENABLE_COMPRESSED_BACKENDS`` environment variable.

  :f dtfft_compression_config_t compression_config_transpose:
    Options for compression approach during transpositions.

  :f dtfft_compression_config_t compression_config_reshape:
    Options for compression approach during reshape operations.

Related Type functions
_______________________

.. f:function:: dtfft_create_config(config)

  Creates dtfft_config_t object and sets default values to it.

  :p dtfft_config_t config [out]: Constructed ``dtFFT`` config ready to be set by call to :f:func:`dtfft_set_config`

------

.. f:function:: dtfft_config_t([enable_log, enable_z_slab, enable_y_slab, n_measure_warmup_iters, n_measure_iters, platform, stream, backend, reshape_backend, enable_datatype_backend, enable_mpi_backends, enable_pipelined_backends, enable_rma_backends, enable_fused_backends, enable_nccl_backends, enable_nvshmem_backends, enable_kernel_autotune, enable_fourier_reshape, transpose_mode, access_mode, enable_compressed_backends, compression_config_transpose, compression_config_reshape, interleaved_output])

  Type bound constructor. All parameters are optional. Once constructed user can pass config to :f:func:`dtfft_set_config` function in order to set custom configuration to dtFFT.

  .. note:: Some of the parameters are only available when dtFFT is built with CUDA or with Compression support.

  :o logical enable_log [in, optional]:
    Should dtFFT print additional information during plan creation or not.
  :o logical enable_z_slab [in, optional]:
    Should dtFFT use Z-slab optimization or not.
  :o logical enable_y_slab [in, optional]:
    Should dtFFT use Y-slab optimization or not.
  :o integer(int32) n_measure_warmup_iters [in, optional]:
    Number of warmup iterations to execute during backend and kernel autotuning when effort level is ``DTFFT_MEASURE`` or higher.
  :o integer(int32) n_measure_iters [in, optional]:
    Number of iterations to execute during backend and kernel autotuning when effort level is ``DTFFT_MEASURE`` or higher.
  :o dtfft_platform_t platform [in, optional]:
    Selects platform to execute plan.
  :o dtfft_stream_t stream [in, optional]:
    CUDA stream to use. Omit it to let dtFFT manage the stream, or pass
    ``dtfft_stream_t(c_null_ptr)`` to use CUDA stream 0.
  :o dtfft_backend_t backend [in, optional]:
    Backend that will be used by dtFFT when ``effort`` is ``DTFFT_ESTIMATE`` or ``DTFFT_MEASURE``.
  :o dtfft_backend_t reshape_backend [in, optional]:
    Backend that will be used by dtFFT for data reshaping from bricks to pencils and vice versa when ``effort`` is ``DTFFT_ESTIMATE`` or ``DTFFT_MEASURE``.
  :o logical enable_datatype_backend [in, optional]:
    Should ``DTFFT_BACKEND_MPI_DATATYPE`` be considered for autotuning when ``effort`` is ``DTFFT_PATIENT`` or ``DTFFT_EXHAUSTIVE``.
  :o logical enable_mpi_backends [in, optional]:
    Should MPI Backends be enabled when ``effort`` is ``DTFFT_PATIENT`` or ``DTFFT_EXHAUSTIVE``.
  :o logical enable_pipelined_backends [in, optional]:
    Should pipelined backends be enabled when ``effort`` is ``DTFFT_PATIENT`` or ``DTFFT_EXHAUSTIVE``.
  :o logical enable_rma_backends [in, optional]:
    Should RMA backends be enabled when ``effort`` is ``DTFFT_PATIENT`` or ``DTFFT_EXHAUSTIVE``.
  :o logical enable_fused_backends [in, optional]:
    Should fused backends be enabled when ``effort`` is ``DTFFT_PATIENT`` or ``DTFFT_EXHAUSTIVE``.
  :o logical enable_nccl_backends [in, optional]:
    Should NCCL Backends be enabled when ``effort`` is ``DTFFT_PATIENT`` or ``DTFFT_EXHAUSTIVE``.
  :o logical enable_nvshmem_backends [in, optional]:
    Should NVSHMEM Backends be enabled when ``effort`` is ``DTFFT_PATIENT`` or ``DTFFT_EXHAUSTIVE``.
  :o logical enable_kernel_autotune [in, optional]:
    Should dtFFT try to optimize kernel launch parameters during plan creation when ``effort`` is below ``DTFFT_EXHAUSTIVE``.
  :o logical interleaved_output [in, optional]:
    Select interleaved complex output for a mixed FFT plan whose last active transform is R2R after C2C or R2C.
    Defaults to ``.false.``.
  :o logical enable_fourier_reshape [in, optional]:
    Should dtFFT execute reshapes from pencils to bricks in Fourier space.
  :o dtfft_transpose_mode_t transpose_mode [in, optional]:
    Specifies at which stage the local transposition is performed during global exchange.
  :o dtfft_access_mode_t access_mode [in, optional]:
    Specifies the memory access pattern (write/read) for local transposition in Generic backends.
  :o integer(int32) block_size [in, optional]:
    Tile edge length, in array elements, for blocked host kernels when autotuning is disabled. Default is 0, which disables blocking. Valid values are 0, 4, 8, 16, 32, and 64.
  :o integer(int32) co_threshold [in, optional]:
    Recursion threshold for cache-oblivious host kernels: stop subdividing a block and process it directly when it contains no more than this many elements.
    Default is 1024. The value must be non-negative.
  :o logical enable_compressed_backends [in, optional]:
    Should compressed backends be enabled when ``effort`` is ``DTFFT_PATIENT`` or ``DTFFT_EXHAUSTIVE``.
  :o dtfft_compression_config_t compression_config_transpose [in, optional]:
    Options for compression approach during transpositions.
  :o dtfft_compression_config_t compression_config_reshape [in, optional]:
    Options for compression approach during reshape operations.
  :r dtfft_config_t: Constructed ``dtFFT`` config ready to be set by call to :f:func:`dtfft_set_config`

------

.. f:subroutine:: dtfft_set_config(config[, error_code])

  Set configuration values to ``dtFFT``.

  In order to take effect should be called before plan creation

  :p dtfft_config_t config [in]:
    Config to set
  :o integer(int32) error_code [out, optional]:
    Optional error code returned to user

------

dtfft_format_t
--------------

.. f:type:: dtfft_format_t

  Physical storage format of pencil elements.

.. f:variable:: DTFFT_FORMAT_REAL

  One real scalar per element.

.. f:variable:: DTFFT_FORMAT_COMPLEX_INTERLEAVED

  Each element stores its real component followed by its imaginary component.

.. f:variable:: DTFFT_FORMAT_COMPLEX_PLANAR

  Each contiguous row stores all its real components followed by all its imaginary components.

------

dtfft_pencil_t
--------------

.. f:type:: dtfft_pencil_t

  Type used to hold pencil decomposition info.

  There are two ways users might find pencils useful inside dtFFT:

  1. To create a Plan using users's own grid decomposition, you can pass Pencil to Plan constructors.
  2. To obtain Pencil from Plan in all possible layouts, in order to run FFT not available in dtFFT.

  When pencil is returned from :f:func:`get_pencil`, all pencil properties are defined.

  :f int(int8) dim: Aligned dimension id starting from 1
  :f int(int8) ndims: Number of dimensions in a pencil
  :f int(int32) starts(:) [allocatable]: Local starts in natural Fortran order
  :f int(int32) counts(:) [allocatable]: Local counts in natural Fortran order
  :f int(int64) size: Total number of elements in a pencil
  :f dtfft_format_t format: Actual element storage format returned by :f:func:`get_pencil`.

Related Type functions
_______________________

.. f:function:: dtfft_pencil_t(starts, counts)

  Type bound constructor

  :p int(int32) starts(:) [in]: Local starts in natural Fortran order
  :p int(int32) counts(:) [in]: Local counts in natural Fortran order

------

dtfft_platform_t
----------------

.. f:type:: dtfft_platform_t

  Type that specifies the execution platform, such as Host, CUDA, or HIP

Type Parameters
_______________

.. f:variable:: DTFFT_PLATFORM_HOST

  Create HOST-related plan

.. f:variable:: DTFFT_PLATFORM_CUDA

  Create CUDA-related plan

------

dtfft_stream_t
--------------

.. f:type:: dtfft_stream_t

  ``dtFFT`` stream representation.

  :f type(c_ptr) stream:
    Actual stream pointer

Related Type functions
______________________

.. f:function:: dtfft_stream_t(stream)

  C-pointer constructor

  :p type(c_ptr) stream [in]: Stream pointer
  :r dtfft_stream_t: Stream object

.. f:function:: dtfft_stream_t(stream)

  CUDA-Fortran stream constructor

  :p integer(cuda_stream_kind) stream [in]: CUDA-Fortran stream
  :r dtfft_stream_t: Stream object

.. f:function:: dtfft_get_cuda_stream(stream)

  Gets CUDA stream from dtfft_stream_t object

  :p dtfft_stream_t stream [in]: Stream object
  :r integer(cuda_stream_kind): CUDA-Fortran stream

dtfft_request_t
---------------

.. f:type:: dtfft_request_t

  Helper type to manage asynchronous operations

  See :f:func:`transpose_start`, :f:func:`transpose_end`, :f:func:`reshape_start`, :f:func:`reshape_end`


Version handling
================

Parameters
----------

.. f:variable:: DTFFT_VERSION_MAJOR

  ``dtFFT`` Major Version

.. f:variable:: DTFFT_VERSION_MINOR

  ``dtFFT`` Minor Version

.. f:variable:: DTFFT_VERSION_PATCH

  ``dtFFT`` Patch Version

.. f:variable:: DTFFT_VERSION_CODE

  ``dtFFT`` Version Code. Can be used in Version comparison

------

Functions
---------

.. f:function:: dtfft_get_version

  :r integer(int32):
    Version Code defined during compilation

.. f:function:: dtfft_get_version(major, minor, patch)

  Computes Version Code based on Major, Minor and Patch versions

  :p integer(int32) major: Major version
  :p integer(int32) minor: Minor version
  :p integer(int32) patch: Patch version
  :r integer(int32):
    Requested Version Code

------

Abstract plan
=============

.. f:type:: dtfft_plan_t

  Abstract class for all ``dtFFT`` plans

Type bound procedures
-----------------------

reshape
_______

.. f:subroutine:: reshape(in, out, reshape_type [, aux, error_code])

  Performs reshape from bricks to pencils layout or vice versa

  :p type(*), dimension(..) in [inout]:
    Incoming buffer of any rank and kind.
  :p type(*), dimension(..) out [inout]:
    Resulting buffer of any rank and kind
  :p dtfft_reshape_t reshape_type [in]:
    Type of reshape
  :o type(*), dimension(..) aux [inout, optional]:
    Optional auxiliary buffer. If provided, size must be at least the value returned by :f:func:`get_aux_size_reshape`.
  :o integer(int32) error_code [out, optional]:
    Optional error code returned to user

------

reshape_ptr
___________

.. f:subroutine:: reshape_ptr(in, out, reshape_type, aux [, error_code])

  Performs reshape from bricks to pencils layout or vice versa using pointers

  :p type(c_ptr) in [in]:
    Incoming pointer
  :p type(c_ptr) out [in]:
    Resulting pointer
  :p dtfft_reshape_t reshape_type [in]:
    Type of reshape
  :p type(c_ptr) aux [in]:
    Auxiliary pointer. Not optional. Must pass ``c_null_ptr`` if not used. If provided, size must be at least the value returned by :f:func:`get_aux_size_reshape`.
  :o integer(int32) error_code [out, optional]:
    Optional error code returned to user

------

reshape_start
_____________

.. f:function:: reshape_start(in, out, reshape_type [, aux, error_code]) result(request)

  Starts asynchronous reshape operation

  :p type(*), dimension(..) in [inout]:
    Incoming buffer of any rank and kind.
  :p type(*), dimension(..) out [inout]:
    Resulting buffer of any rank and kind
  :p dtfft_reshape_t reshape_type [in]:
    Type of reshape
  :o type(*), dimension(..) aux [inout, optional]:
    Optional auxiliary buffer. If provided, size must be at least the value returned by :f:func:`get_aux_size_reshape`.
  :o integer(int32) error_code [out, optional]:
    Optional error code returned to user
  :r dtfft_request_t request:
    Asynchronous handle describing started reshape operation

------

reshape_start_ptr
_________________

.. f:function:: reshape_start_ptr(in, out, reshape_type, aux [, error_code]) result(request)

  Starts asynchronous reshape operation using pointers

  :p type(c_ptr) in [in]:
    Incoming pointer
  :p type(c_ptr) out [in]:
    Resulting pointer
  :p dtfft_reshape_t reshape_type [in]:
    Type of reshape
  :p type(c_ptr) aux [in]:
    Auxiliary pointer. Not optional. Must pass ``c_null_ptr`` if not used. If provided, size must be at least the value returned by :f:func:`get_aux_size_reshape`.
  :o integer(int32) error_code [out, optional]:
    Optional error code returned to user
  :r dtfft_request_t request:
    Asynchronous handle describing started reshape operation

------

reshape_end
___________

.. f:subroutine:: reshape_end(request [, error_code])

  Ends previously started reshape operation

  :p dtfft_request_t request [inout]:
    Asynchronous handle describing started reshape operation
  :o integer(int32) error_code [out, optional]:
    Optional error code returned to user

------

transpose
_________

.. f:subroutine:: transpose(in, out, transpose_type [, aux, error_code])

  Performs a single transposition and writes the output in the destination pencil's format.

  A transpose into an R2R pencil after C2C or R2C writes planar complex rows regardless
  of ``interleaved_output``.

  :p type(*), dimension(..) in [inout]:
    Incoming buffer of any rank and kind.
  :p type(*), dimension(..) out [inout]:
    Resulting buffer of any rank and kind
  :p dtfft_transpose_t transpose_type [in]:
    Type of transposition
  :o type(*), dimension(..) aux [inout, optional]:
    Optional auxiliary buffer. If provided, size must be at least the value returned by :f:func:`get_aux_size_transpose`.
  :o integer(int32) error_code [out, optional]:
    Optional error code returned to user

------

transpose_ptr
_____________

.. f:subroutine:: transpose_ptr(in, out, transpose_type, aux [, error_code])

  Performs a single transposition using C pointers. See :f:func:`transpose` for the output layout.

  :p type(c_ptr) in [in]:
    Incoming pointer
  :p type(c_ptr) out [in]:
    Resulting pointer
  :p dtfft_transpose_t transpose_type [in]:
    Type of transposition
  :p type(c_ptr) aux [in]:
    Auxiliary pointer. Not optional. Must pass ``c_null_ptr`` if not used. If provided, size must be at least the value returned by :f:func:`get_aux_size_transpose`.
  :o integer(int32) error_code [out, optional]:
    Optional error code returned to user

------

transpose_start
_______________

.. f:function:: transpose_start(in, out, transpose_type [, aux, error_code])

  Starts an asynchronous transpose operation. See :f:func:`transpose` for the output layout.

  :p type(*), dimension(..) in [inout]:
    Incoming buffer of any rank and kind.
  :p type(*), dimension(..) out [inout]:
    Resulting buffer of any rank and kind
  :p dtfft_transpose_t transpose_type [in]:
    Type of transposition
  :o type(*), dimension(..) aux [inout, optional]:
    Optional auxiliary buffer. If provided, size must be at least the value returned by :f:func:`get_aux_size_transpose`.
  :o integer(int32) error_code [out, optional]:
    Optional error code returned to user
  :r dtfft_request_t request:
    Asynchronous handle describing started transpose operation

------

transpose_start_ptr
___________________

.. f:function:: transpose_start_ptr(in, out, transpose_type, aux [, error_code])

  Starts an asynchronous transpose operation using C pointers. See :f:func:`transpose` for the output layout.

  :p type(c_ptr) in [in]:
    Incoming pointer
  :p type(c_ptr) out [in]:
    Resulting pointer
  :p dtfft_transpose_t transpose_type [in]:
    Type of transposition
  :p type(c_ptr) aux [in]:
    Auxiliary pointer. Not optional. Must pass ``c_null_ptr`` if not used. If provided, size must be at least the value returned by :f:func:`get_aux_size_transpose`.
  :o integer(int32) error_code [out, optional]:
    Optional error code returned to user
  :r dtfft_request_t request:
    Asynchronous handle describing started transpose operation

------

transpose_end
_____________

.. f:subroutine:: transpose_end(request [, error_code])

  Ends previously started transposition

  :p dtfft_request_t request [inout]:
    Asynchronous handle describing started transpose operation
  :o integer(int32) error_code [out, optional]:
    Optional error code returned to user

------

execute
_______

.. f:subroutine:: execute(in, out, execute_type [, aux, error_code])

  Executes the plan in the selected direction.

  For an R2C plan or a mixed plan containing R2C, execution in either direction returns
  :f:var:`DTFFT_ERROR_R2C_EXECUTE_CALLED` when ``executor = DTFFT_EXECUTOR_NONE``.

  Forward execution of a mixed FFT plan whose last active transform is R2R after C2C or R2C writes planar complex
  rows by default. Each local row stores its real components followed by its imaginary
  components. Set ``interleaved_output = .true.`` in ``dtfft_config_t`` to write
  interleaved real/imaginary pairs instead. When execution performs a final Fourier reshape,
  the selected format applies to Fourier bricks. Otherwise it applies to the final pencil,
  even when the input uses bricks. Backward execution expects the selected format as input.

  :p type(*), dimension(..) in [inout]:
    Incoming buffer of any rank and kind.
  :p type(*), dimension(..) out [inout]:
    Resulting buffer of any rank and kind
  :p dtfft_execute_t execute_type [in]:
    Type of execution
  :o type(*), dimension(..) aux [inout, optional]:
    Optional auxiliary buffer. If provided, size must be at least the value returned by :f:func:`get_aux_size`.
  :o integer(int32) error_code [out, optional]:
    Optional error code returned to user

------

execute_ptr
___________

.. f:subroutine:: execute_ptr(in, out, execute_type, aux [, error_code])

  Executes the plan using C pointers. See :f:func:`execute` for supported plans and output layouts.

  :p type(c_ptr) in [in]:
    Incoming pointer
  :p type(c_ptr) out [in]:
    Resulting pointer
  :p dtfft_execute_t execute_type [in]:
    Type of execution
  :p type(c_ptr) aux [in]:
    Auxiliary pointer. Not optional. Must pass ``c_null_ptr`` if not used. If provided, size must be at least the value returned by :f:func:`get_aux_bytes`.
  :o integer(int32) error_code [out, optional]:
    Optional error code returned to user

------

destroy
_______

.. f:subroutine:: destroy( [error_code] )

  Destroys plan, frees all memory

  :o integer(int32) error_code [out]: Optional error code returned to user

------

get_local_sizes
_______________

.. f:subroutine:: get_local_sizes([in_starts, in_counts, out_starts, out_counts, alloc_size, error_code])

  Obtain local starts and counts in `real` and `fourier` spaces

  :o integer(int32) in_starts(:) [out, optional]:
    Start indexes in `real` space (0-based)
  :o integer(int32) in_counts(:) [out, optional]:
    Number of elements in `real` space
  :o integer(int32) out_starts(:) [out, optional]:
    Start indexes in `fourier` space (0-based)
  :o integer(int32) out_counts(:) [out, optional]:
    Number of elements in `fourier` space
  :o integer(int64) alloc_size [out, optional]:
    Capacity required for each local input and output buffer, in forward-input elements. See :f:func:`get_alloc_size`.
  :o integer(int32) error_code [out, optional]:
    Optional error code returned to user

------

get_alloc_size
______________

.. f:function:: get_alloc_size([error_code])

  Returns the ``alloc_size`` from :f:func:`get_local_sizes` in forward-input elements.
  R2R and R2C count real scalars. C2C counts complex elements. For a mixed
  plan the first non-NONE forward transform selects the unit by the same rule.
  For real input the count already includes both components of any complex data.
  Use :f:func:`get_alloc_bytes` for the capacity of each buffer in bytes.

  :o integer(int32) error_code [out, optional]:
    Optional error code returned to user
  :r integer(int64):
    Minimum number of elements to be allocated for ``in``, ``out`` buffers required by :f:func:`execute`, :f:func:`transpose`, and :f:func:`reshape`.

------

get_element_size
________________

.. f:function:: get_element_size( [error_code] )

  Returns the size in bytes of one forward-input element, the unit of :f:func:`get_alloc_size`.

  :o integer(int32) error_code [out, optional]:
    Optional error code returned to user
  :r integer(int64): Size of element in bytes

------

get_alloc_bytes
_______________

.. f:function:: get_alloc_bytes([error_code])

  Returns :f:func:`get_alloc_size` multiplied by :f:func:`get_element_size`.
  For auxiliary storage, use :f:func:`get_aux_bytes`, :f:func:`get_aux_bytes_transpose`,
  or :f:func:`get_aux_bytes_reshape` for the corresponding operation.

  :o integer(int32) error_code [out, optional]:
    Optional error code returned to user
  :r integer(int64):
    Minimum number of bytes required for each local input and output buffer.

------

get_aux_size
____________

.. f:function:: get_aux_size([error_code])

  Returns minimum number of elements required for auxiliary buffer which may be different from ``alloc_size`` when backend is pipelined.

  :o integer(int32) error_code [out, optional]:
    Optional error code returned to user
  :r integer(int64):
    Minimum number of elements required for auxiliary buffer.

------

get_aux_bytes
_____________

.. f:function:: get_aux_bytes([error_code])

  Returns minimum number of bytes required for auxiliary buffer.

  :o integer(int32) error_code [out, optional]:
    Optional error code returned to user
  :r integer(int64):
    Minimum number of bytes required for auxiliary buffer.

------

get_aux_size_reshape
____________________

.. f:function:: get_aux_size_reshape([error_code])

  Returns minimum number of elements required for :f:func:`reshape` auxiliary buffer

  :o integer(int32) error_code [out, optional]:
    Optional error code returned to user
  :r integer(int64):
    Minimum number of elements required for auxiliary buffer.

------

get_aux_bytes_reshape
_____________________

.. f:function:: get_aux_bytes_reshape([error_code])

  Returns minimum number of bytes required for :f:func:`reshape` auxiliary buffer

  :o integer(int32) error_code [out, optional]:
    Optional error code returned to user
  :r integer(int64):
    Minimum number of bytes required for auxiliary buffer.

------

get_aux_size_transpose
______________________

.. f:function:: get_aux_size_transpose([error_code])

  Returns minimum number of elements required for :f:func:`transpose` auxiliary buffer

  :o integer(int32) error_code [out, optional]:
    Optional error code returned to user
  :r integer(int64):
    Minimum number of elements required for auxiliary buffer.

------

get_aux_bytes_transpose
_______________________

.. f:function:: get_aux_bytes_transpose([error_code])

  Returns minimum number of bytes required for :f:func:`transpose` auxiliary buffer

  :o integer(int32) error_code [out, optional]:
    Optional error code returned to user
  :r integer(int64):
    Minimum number of bytes required for auxiliary buffer.

------

mem_alloc
_________

Allocates memory tailored to the specific needs of the plan.

.. f:subroutine:: mem_alloc(alloc_size, ptr [, lbound, error_code])

  :p integer(int64) alloc_size [in]: Number of elements to allocate
  :p type(*) ptr(:) [pointer, out]: 1D pointer to allocate
  :o integer(int32) lbound [in, optional]: Lower boundary of allocated pointer
  :o integer(int32) error_code [out, optional]: Optional error code returned to user

------

.. f:subroutine:: mem_alloc(alloc_size, ptr, sizes [, lbounds, error_code])

  :p integer(int64) alloc_size [in]: Number of elements to allocate
  :p type(*) ptr(..) [pointer, out]: 2D or 3D pointer to allocate
  :p integer(int32) sizes(:) [in]: Sizes of each dimension in natural Fortran order. Size of ``sizes`` must match rank of pointer.
  :o integer(int32) lbounds(:) [in, optional]: Lower boundaries of allocated pointer. Size of ``lbounds`` must match rank of pointer.
  :o integer(int32) error_code [out, optional]: Optional error code returned to user

------

mem_alloc_ptr
_____________

Allocates memory tailored to the specific needs of the plan.

.. f:function:: mem_alloc_ptr(alloc_bytes [, error_code])

  :p integer(int64) alloc_bytes [in]: Number of bytes to allocate
  :o integer(int32) error_code [out, optional]: Optional error code returned to user
  :r type(c_ptr): Allocated pointer

------

mem_free
________

Frees memory previously allocated by :f:func:`mem_alloc`.


.. f:subroutine:: mem_free(ptr[, error_code])

  :p type(*) ptr(..) [inout]: Pointer allocated with ``mem_alloc``
  :o integer(int32) error_code [out, optional]: Optional error code returned to user

------

mem_free_ptr
____________

Frees memory previously allocated by :f:func:`mem_alloc_ptr`.


.. f:subroutine:: mem_free_ptr(ptr[, error_code])

  :p type(c_ptr) ptr [in]: Pointer allocated with ``mem_alloc_ptr``
  :o integer(int32) error_code [out, optional]: Optional error code returned to user

------

get_z_slab_enabled
__________________

.. f:function:: get_z_slab_enabled([error_code])

  Returns logical value is Z-slab optimization enabled internally

  :o integer(int32) error_code [out, optional]:
    Optional error code returned to user
  :r logical:
    Boolean value if Z-slab is used.

------

get_y_slab_enabled
__________________

.. f:function:: get_y_slab_enabled([error_code])

  Returns logical value is Y-slab optimization enabled internally

  :o integer(int32) error_code [out, optional]:
    Optional error code returned to user
  :r logical:
    Boolean value if Y-slab is used.

------

get_pencil
__________

.. f:function:: get_pencil(layout[, error_code])

  Obtains pencil information from plan. This can be useful when user wants to use own FFT implementation,
  that is unavailable in ``dtFFT``.

  :p type(dtfft_layout_t) layout [in]:
    Required layout
  :o integer(int32) error_code [out, optional]:
    Optional error code returned to user
  :r dtfft_pencil_t: Pencil data

------

report
______

.. f:subroutine:: report([error_code])

  Prints plan-related information to stdout

  :o integer(int32) error_code [out, optional]:
    Optional error code returned to user

------

save
____

.. f:subroutine:: save(filename[, error_code])

  Saves plan to file.

  A plan created with a high ``effort`` level spends most of its creation time on
  benchmarking. Saving it lets a later run rebuild the same plan with ``load``, without
  measuring anything.

  For a ``dtfft_plan_mixed_t``, the axis transforms determine the plan kind stored in the file:

  * R2R on every axis stores an R2R plan, even when the axes use different DCT or DST kinds.
  * C2C on every axis stores a C2C plan.
  * R2C on X followed by C2C on every remaining axis stores an R2C plan.
  * All other supported combinations store a mixed plan.

  The file records the number of MPI processes and refuses to load on a different one.
  It does **not** record how ranks were placed across nodes and devices: keeping that
  identical between runs is the caller's responsibility. A plan replayed onto a different
  placement stays correct, but the choices in it were measured for a layout that no longer
  holds, so it may no longer be the fastest one.

  A file also carries the layout version of the format itself. A later ``dtFFT`` reads a
  file written by an earlier one as long as it still understands that layout; only a file
  newer than the reader, or one whose layout has been retired, is refused. The library
  version and build configuration are recorded too, but for diagnostics -- what is actually
  enforced is that every backend named in the file exists in this build, since which
  backends are compiled in varies.

  :p character(len=*) filename [in]:
    Name of file to save the plan to
  :o integer(int32) error_code [out, optional]:
    Optional error code returned to user

------

load
____

.. f:subroutine:: load(filename[, comm, error_code])

  Loads plan from file previously written by ``save``.

  The plan is fully rebuilt: communicators, pencils, reshape handles, kernels and FFT plans
  are all created exactly as they are for a freshly tuned plan. Nothing is benchmarked.

  A ``dtfft_plan_mixed_t`` variable can load all four plan kinds. It reads the kind from
  the file and selects the corresponding implementation. For example, a mixed plan
  created with ``[DTFFT_TRANSFORM_R2C, DTFFT_TRANSFORM_C2C]`` saves an R2C file.
  Either ``dtfft_plan_mixed_t`` or ``dtfft_plan_r2c_t`` can load that file.

  When loading into ``dtfft_plan_c2c_t``, ``dtfft_plan_r2c_t``, or ``dtfft_plan_r2r_t``,
  the stored kind must match the variable's type. A different kind returns
  ``DTFFT_ERROR_FILE_PLAN_MISMATCH``.

  :p character(len=*) filename [in]:
    Name of file containing the plan
  :o TYPE_MPI_COMM comm [in, optional]:
    MPI communicator: ``MPI_COMM_WORLD`` (default) or Cartesian communicator
  :o integer(int32) error_code [out, optional]:
    Optional error code returned to user

------


report_compression
__________________

.. f:subroutine:: report_compression([error_code])

  Reports compression ratios for all operations where compression was performed. 
  This function can be repeatedly called after plan creation and after execution to see how compression ratios evolve.

  :o integer(int32) error_code [out, optional]:
    Optional error code returned to user

------

get_executor
____________

.. f:function:: get_executor([error_code])

  Returns FFT Executor associated with plan

  :o integer(int32) error_code [out, optional]:
    Optional error code returned to user
  :r dtfft_executor_t: FFT Executor used by this plan.

------

get_precision
_____________

.. f:function:: get_precision([error_code])

  Returns precision of the plan

  :o integer(int32) error_code [out, optional]:
    Optional error code returned to user
  :r dtfft_precision_t: Precision of the plan.

------

get_dims
________

.. f:subroutine:: get_dims(dims [, error_code])

  Returns global dimensions of the plan.

  :p integer(int32) dims [out, pointer]:
    Global dimensions of the plan.

    Users should not attempt to change values in this pointer.
  :o integer(int32) error_code [out, optional]:
    Optional error code returned to user

------

get_grid_dims
_____________

.. f:subroutine:: get_grid_dims(dims [, error_code])

  Returns grid decomposition dimensions

  :p integer(int32) dims [out, pointer]:
    Grid dimensions of the plan.

    Users should not attempt to change values in this pointer.
  :o integer(int32) error_code [out, optional]:
    Optional error code returned to user

------

get_backend
___________

.. f:function:: get_backend([error_code])

  Returns backend that is used during data transpositions.

  If ``effort`` is :f:var:`DTFFT_ESTIMATE` or :f:var:`DTFFT_MEASURE`, returns the value set by :f:func:`dtfft_set_config`
  or via environment variable ``DTFFT_BACKEND``.

  :o integer(int32) error_code [out, optional]:
    Optional error code returned to user

  :r dtfft_backend_t: Selected backend

------

get_reshape_backend
___________________

.. f:function:: get_reshape_backend([error_code])

  Returns backend that is used during data reshapes from bricks to pencils and vice versa.

  If ``effort`` is :f:var:`DTFFT_ESTIMATE` or :f:var:`DTFFT_MEASURE`, returns the value set by :f:func:`dtfft_set_config`
  or via environment variable ``DTFFT_RESHAPE_BACKEND``.

  :o integer(int32) error_code [out, optional]:
    Optional error code returned to user

  :r dtfft_backend_t: Selected backend

------

get_platform
____________

.. f:function:: get_platform([error_code])

  Returns execution platform of the plan (HOST or CUDA)

  .. note:: This method is only present in the API when ``dtFFT`` was compiled with CUDA Support.

  :o integer(int32) error_code [out, optional]:
    Optional error code returned to user

  :r dtfft_platform_t: Execution platform

------

get_stream
__________

This method is overloaded to support both CUDA and dtFFT streams.

.. f:subroutine:: get_stream(stream[, error_code])

  Returns CUDA stream associated with plan

  .. note:: This method is only present in the API when ``dtFFT`` was compiled with CUDA Support.

  :p integer(cuda_stream_kind): CUDA stream associated with plan

  :o integer(int32) error_code [out, optional]:
    Optional error code returned to user

.. f:subroutine:: get_stream(stream[, error_code])

  Returns dtFFT stream associated with plan

  .. note:: This method is only present in the API when ``dtFFT`` was compiled with CUDA Support.

  :p type(dtfft_stream_t): dtFFT stream associated with plan

  :o integer(int32) error_code [out, optional]:
    Optional error code returned to user

Real-to-Real plan
=================

.. f:type:: dtfft_plan_r2r_t

  Real-to-real plan class

  Extends :f:type:`dtfft_plan_t`

Type bound procedures
---------------------

.. _create_r2r:

create
______

.. f:subroutine:: create(dims [, kinds, comm, precision, effort, executor, error_code])

  R2R Plan Constructor.

  :p integer(int32) dims(:)[in]: Global dimensions of the transform as an integer array.
  :o dtfft_r2r_kind_t kinds(:) [in, optional]: Kinds of R2R transforms, default = empty.
  :o MPI_Comm comm [in, optional]: Communicator for parallel execution, default = MPI_COMM_WORLD.
  :o dtfft_precision_t precision [in, optional]: Precision of the transform, default = :f:var:`DTFFT_DOUBLE`.
  :o dtfft_effort_t effort [in, optional]: How hard ``dtFFT`` should look for best plan, default = :f:var:`DTFFT_ESTIMATE`.
  :o dtfft_executor_t executor [in, optional]: Type of external FFT executor, default = :f:var:`DTFFT_EXECUTOR_NONE`.
  :o integer(int32) error_code [out, optional]: Optional error code returned to the user

------

.. f:subroutine:: create(pencil [, kinds, comm, precision, effort, executor, error_code])

  R2R Plan Constructor using local pencil information

  :p dtfft_pencil_t pencil[in]: Local pencil of data to be transformed
  :o dtfft_r2r_kind_t kinds(:) [in, optional]: Kinds of R2R transforms, default = empty.
  :o MPI_Comm comm [in, optional]: Communicator for parallel execution, default = MPI_COMM_WORLD.
  :o dtfft_precision_t precision [in, optional]: Precision of the transform, default = :f:var:`DTFFT_DOUBLE`.
  :o dtfft_effort_t effort [in, optional]: How hard ``dtFFT`` should look for best plan, default = :f:var:`DTFFT_ESTIMATE`.
  :o dtfft_executor_t executor [in, optional]: Type of external FFT executor, default = :f:var:`DTFFT_EXECUTOR_NONE`.
  :o integer(int32) error_code [out, optional]: Optional error code returned to the user

------

Complex-to-Complex plan
=======================

.. f:type:: dtfft_plan_c2c_t

  Complex-to-complex plan class

  Extends :f:type:`dtfft_plan_t`

Type bound procedures
---------------------

.. _create_c2c:

create
______

.. f:subroutine:: create(dims [, comm, precision, effort, executor, error_code])

  C2C Plan Constructor.

  :p integer(int32) dims(:)[in]: Global dimensions of the transform as an integer array.
  :o MPI_Comm comm [in, optional]: Communicator for parallel execution, default = MPI_COMM_WORLD.
  :o dtfft_precision_t precision [in, optional]: Precision of the transform, default = :f:var:`DTFFT_DOUBLE`.
  :o dtfft_effort_t effort [in, optional]: How hard ``dtFFT`` should look for best plan, default = :f:var:`DTFFT_ESTIMATE`.
  :o dtfft_executor_t executor [in, optional]: Type of external FFT executor, default = :f:var:`DTFFT_EXECUTOR_NONE`.
  :o integer(int32) error_code [out, optional]: Optional error code returned to the user

------

.. f:subroutine:: create(pencil [, comm, precision, effort, executor, error_code])

  C2C Plan Constructor using local pencil information

  :p dtfft_pencil_t pencil[in]: Local pencil of data to be transformed
  :o MPI_Comm comm [in, optional]: Communicator for parallel execution, default = MPI_COMM_WORLD.
  :o dtfft_precision_t precision [in, optional]: Precision of the transform, default = :f:var:`DTFFT_DOUBLE`.
  :o dtfft_effort_t effort [in, optional]: How hard ``dtFFT`` should look for best plan, default = :f:var:`DTFFT_ESTIMATE`.
  :o dtfft_executor_t executor [in, optional]: Type of external FFT executor, default = :f:var:`DTFFT_EXECUTOR_NONE`.
  :o integer(int32) error_code [out, optional]: Optional error code returned to the user

------

Real-to-Complex plan
====================

.. f:type:: dtfft_plan_r2c_t

  Real-to-complex plan class

  Extends :f:type:`dtfft_plan_t`

Type bound procedures
---------------------

.. _create_r2c:

create
______

.. f:subroutine:: create(dims [, comm, precision, effort, executor, error_code])

  R2C Plan Constructor.

  :p integer(int32) dims(:)[in]: Global dimensions of the transform as an integer array.
  :o MPI_Comm comm [in, optional]: Communicator for parallel execution, default = MPI_COMM_WORLD.
  :o dtfft_precision_t precision [in, optional]: Precision of the transform, default = :f:var:`DTFFT_DOUBLE`.
  :o dtfft_effort_t effort [in, optional]: How hard ``dtFFT`` should look for best plan, default = :f:var:`DTFFT_ESTIMATE`.
  :o dtfft_executor_t executor [in, optional]: Type of external FFT executor, default = :f:var:`DTFFT_EXECUTOR_NONE`.
  :o integer(int32) error_code [out, optional]: Optional error code returned to the user

------

.. f:subroutine:: create(pencil[, comm, precision, effort, executor, error_code])

  R2C Plan Constructor using local pencil information

  :p dtfft_pencil_t pencil[in]: Local pencil of data to be transformed
  :o MPI_Comm comm [in, optional]: Communicator for parallel execution, default = MPI_COMM_WORLD.
  :o dtfft_precision_t precision [in, optional]: Precision of the transform, default = :f:var:`DTFFT_DOUBLE`.
  :o dtfft_effort_t effort [in, optional]: How hard ``dtFFT`` should look for best plan, default = :f:var:`DTFFT_ESTIMATE`.
  :o dtfft_executor_t executor [in, optional]: Type of external FFT executor, default = :f:var:`DTFFT_EXECUTOR_NONE`.
  :o integer(int32) error_code [out, optional]: Optional error code returned to the user

------

Mixed plan
==========

.. f:type:: dtfft_plan_mixed_t

  Extends :f:type:`dtfft_plan_t`. A mixed plan selects a :f:type:`dtfft_transform_t`
  for each of its two or three axes. Forward execution visits X, Y, then Z in 3D.
  Backward execution applies the inverse transforms in reverse order.

  At least one axis must have an active transform. If the first active axis is
  R2R or R2C, the plan takes real input. If it is C2C, the plan takes complex
  input. R2C may appear at most once, with only R2R or NONE axes before it.

Type bound procedures
---------------------

.. _create_mixed:

create
______

.. f:subroutine:: create(dims, transforms [, kinds, comm, precision, effort, executor, error_code])

  Creates a mixed plan collectively from global dimensions. dtFFT chooses the local decomposition.

  :p integer(int32) dims(:) [in]: Global axis lengths in Fortran order, fastest axis first.
  :p dtfft_transform_t transforms(:) [in]: One transform per axis, in the same order as ``dims``.
  :o dtfft_r2r_kind_t kinds(:) [in, optional]: One entry per axis. Required when an FFT executor is used and at least one axis is R2R. Only R2R axes use their entries.
  :o MPI_Comm comm [in, optional]: MPI communicator for the plan. Defaults to ``MPI_COMM_WORLD``.
  :o dtfft_precision_t precision [in, optional]: Scalar precision. Defaults to :f:var:`DTFFT_DOUBLE`.
  :o dtfft_effort_t effort [in, optional]: Planning effort. Defaults to :f:var:`DTFFT_ESTIMATE`.
  :o dtfft_executor_t executor [in, optional]: FFT executor. Defaults to :f:var:`DTFFT_EXECUTOR_NONE` for transpose-only execution.
  :o integer(int32) error_code [out, optional]: Status returned by plan creation.

------

.. f:subroutine:: create(pencil, transforms [, kinds, comm, precision, effort, executor, error_code])

  Creates a mixed plan collectively from the input decomposition supplied by the MPI ranks.

  :p dtfft_pencil_t pencil [in]: This rank's zero-based starts and local counts in Fortran axis order.
  :p dtfft_transform_t transforms(:) [in]: One transform per axis, in the same order as the pencil counts.
  :o dtfft_r2r_kind_t kinds(:) [in, optional]: One entry per axis. Required when an FFT executor is used and at least one axis is R2R. Only R2R axes use their entries.
  :o MPI_Comm comm [in, optional]: MPI communicator for the plan. Defaults to ``MPI_COMM_WORLD``.
  :o dtfft_precision_t precision [in, optional]: Scalar precision. Defaults to :f:var:`DTFFT_DOUBLE`.
  :o dtfft_effort_t effort [in, optional]: Planning effort. Defaults to :f:var:`DTFFT_ESTIMATE`.
  :o dtfft_executor_t executor [in, optional]: FFT executor. Defaults to :f:var:`DTFFT_EXECUTOR_NONE` for transpose-only execution.
  :o integer(int32) error_code [out, optional]: Status returned by plan creation.

For example, this plan applies a DCT-II along X and a DST-II along Y. Z stays
in physical space, so its entry in ``kinds`` is ignored.

.. code-block:: fortran

   use dtfft
   use iso_fortran_env, only: int32
   type(dtfft_plan_mixed_t) :: plan
   type(dtfft_transform_t), parameter :: axes(3) = &
       [DTFFT_TRANSFORM_R2R, DTFFT_TRANSFORM_R2R, DTFFT_TRANSFORM_NONE]
   type(dtfft_r2r_kind_t), parameter :: kinds(3) = [DTFFT_DCT_2, DTFFT_DST_2, DTFFT_DCT_2]
   integer(int32) :: ierr

   ! Call collectively after MPI initialization.
   call plan%create([32, 24, 16], axes, kinds, executor=DTFFT_EXECUTOR_FFTW3, error_code=ierr)



