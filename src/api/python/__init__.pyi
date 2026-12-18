"""Type stubs for dtFFT Python interface."""

from abc import ABC
from types import TracebackType
from typing import Any, Protocol, overload

from mpi4py.MPI import Comm

from ._dtfft import (
    AccessMode as AccessMode,
    Backend as Backend,
    CompressionConfig as CompressionConfig,
    CompressionLib as CompressionLib,
    CompressionMode as CompressionMode,
    Effort as Effort,
    Execute as Execute,
    Executor as Executor,
    Format as Format,
    Layout as Layout,
    Platform as Platform,
    Precision as Precision,
    R2RKind as R2RKind,
    Reshape as Reshape,
    Transform as Transform,
    Transpose as Transpose,
    TransposeMode as TransposeMode,
)

__version__: str

class dtfft_Exception(RuntimeError): ...

class Version:
    MAJOR: int
    MINOR: int
    PATCH: int
    CODE: int
    @staticmethod
    @overload
    def get() -> int: ...
    @staticmethod
    @overload
    def get(major: int, minor: int, patch: int) -> int: ...

class Pencil:
    def __init__(self, starts: list[int], counts: list[int]) -> None: ...
    @property
    def ndims(self) -> int: ...
    @property
    def dim(self) -> int: ...
    @property
    def starts(self) -> list[int]: ...
    @property
    def counts(self) -> list[int]: ...
    @property
    def size(self) -> int: ...
    @property
    def format(self) -> Format: ...

class _StreamPointer(Protocol):
    @property
    def ptr(self) -> int: ...

class _Stream(_StreamPointer, Protocol):
    def synchronize(self) -> None: ...
    def __enter__(self) -> _Stream: ...
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
        /,
    ) -> None: ...

class Config:
    enable_log: bool
    """Print additional dtFFT diagnostics. Disabled by default."""
    enable_z_slab: bool
    """Allow the Z-slab optimization. Enabled by default."""
    enable_y_slab: bool
    """Allow the Y-slab optimization. Disabled by default."""
    measure_warmup_iters: int
    """Number of untimed warmup iterations before each autotuning measurement. Defaults to 2."""
    measure_iters: int
    """Number of timed iterations per autotuning measurement. Defaults to 5."""
    backend: Backend
    """Communication backend for pencil transposes at ``ESTIMATE`` or ``MEASURE`` effort."""
    reshape_backend: Backend
    """Communication backend for reshaping data between bricks and pencils at ``ESTIMATE`` or ``MEASURE`` effort."""
    enable_datatype_backend: bool
    """Include the MPI datatype backend in host autotuning. Enabled by default."""
    enable_mpi_backends: bool
    """Include MPI backends in autotuning at ``PATIENT`` or ``EXHAUSTIVE`` effort. Disabled by default."""
    enable_pipelined_backends: bool
    """Include pipelined backends in autotuning. Enabled by default."""
    enable_rma_backends: bool
    """Include remote memory access (RMA) backends in autotuning. Enabled by default."""
    enable_fused_backends: bool
    """Include fused backends in autotuning. Enabled by default."""
    enable_kernel_autotune: bool
    """Tune kernel launch parameters below ``EXHAUSTIVE`` effort. Disabled by default."""
    enable_fourier_reshape: bool
    """Reshape between pencils and bricks in Fourier space during ``Plan.execute``. Disabled by default."""
    interleaved_output: bool
    """Interleave real and imaginary parts when a mixed plan ends in R2R. Disabled by default."""
    transpose_mode: TransposeMode
    """Stage at which to transpose local data during a global exchange. Defaults to ``TransposeMode.PACK``."""
    access_mode: AccessMode
    """Memory access pattern for local transposes on the host. Defaults to ``AccessMode.WRITE``."""
    block_size: int
    """Host tile edge length in elements. Use 4, 8, 16, 32 or 64, or 0 (default) to disable blocking."""
    co_threshold: int
    """Stop subdividing cache-oblivious host tiles at this many elements or fewer. Defaults to 1024."""
    platform: Platform
    """Execution platform. Defaults to ``Platform.HOST``. CUDA builds only."""
    enable_nccl_backends: bool
    """Include NCCL backends in autotuning. Enabled by default in CUDA builds."""
    enable_nvshmem_backends: bool
    """Include NVSHMEM backends in autotuning. Enabled by default in CUDA builds."""
    enable_compressed_backends: bool
    """Include fixed-rate compression in autotuning. Disabled by default. Compression builds only."""
    compression_config_transpose: CompressionConfig
    """Compression settings for pencil transposes. Compression builds only."""
    compression_config_reshape: CompressionConfig
    """Compression settings for reshapes between bricks and pencils. Compression builds only."""

    @property
    def stream(self) -> _Stream | None:
        """CuPy stream for plan operations, or ``None`` if dtFFT manages the stream. CUDA builds only."""
        ...
    @stream.setter
    def stream(self, value: int | _StreamPointer) -> None: ...
    def __init__(
        self,
        *,
        enable_log: bool | None = ...,
        enable_z_slab: bool | None = ...,
        enable_y_slab: bool | None = ...,
        measure_warmup_iters: int | None = ...,
        measure_iters: int | None = ...,
        backend: Backend | None = ...,
        reshape_backend: Backend | None = ...,
        enable_datatype_backend: bool | None = ...,
        enable_mpi_backends: bool | None = ...,
        enable_pipelined_backends: bool | None = ...,
        enable_rma_backends: bool | None = ...,
        enable_fused_backends: bool | None = ...,
        enable_kernel_autotune: bool | None = ...,
        enable_fourier_reshape: bool | None = ...,
        transpose_mode: TransposeMode | None = ...,
        access_mode: AccessMode | None = ...,
        block_size: int | None = ...,
        co_threshold: int | None = ...,
        platform: Platform | None = ...,
        stream: int | _StreamPointer | None = ...,
        enable_nccl_backends: bool | None = ...,
        enable_nvshmem_backends: bool | None = ...,
        enable_compressed_backends: bool | None = ...,
        compression_config_transpose: CompressionConfig | None = ...,
        compression_config_reshape: CompressionConfig | None = ...,
        interleaved_output: bool | None = ...,
    ) -> None: ...

class Request:
    """An asynchronous operation the caller must complete with the matching end method."""

    @property
    def handle(self) -> int:
        """Opaque integer request handle, or zero after completion."""
        ...
    @property
    def kind(self) -> str:
        """Operation name or 'completed'."""
        ...
    def __int__(self) -> int: ...
    def __repr__(self) -> str: ...

def is_fftw_enabled() -> bool: ...
def is_mkl_enabled() -> bool: ...
def is_cufft_enabled() -> bool: ...
def is_vkfft_enabled() -> bool: ...
def is_cuda_enabled() -> bool: ...
def is_transpose_only_enabled() -> bool: ...
def is_nccl_enabled() -> bool: ...
def is_nvshmem_enabled() -> bool: ...
def is_compression_enabled() -> bool: ...
def is_sz3_enabled() -> bool: ...
def is_szp_enabled() -> bool: ...
def is_zfp_enabled() -> bool: ...
def is_cuszp_enabled() -> bool: ...
def is_bitcomp_enabled() -> bool: ...
def get_backend_string(backend: Backend) -> str: ...

class Plan(ABC):
    def execute(self, input: Any, output: Any, execute_type: Execute, aux: Any = ...) -> None: ...
    def transpose(
        self, input: Any, output: Any, transpose_type: Transpose, aux: Any = ...
    ) -> None: ...
    def transpose_start(
        self, input: Any, output: Any, transpose_type: Transpose, aux: Any = ...
    ) -> Request: ...
    def transpose_end(self, request: Request) -> None: ...
    def reshape(self, input: Any, output: Any, reshape_type: Reshape, aux: Any = ...) -> None: ...
    def reshape_start(
        self, input: Any, output: Any, reshape_type: Reshape, aux: Any = ...
    ) -> Request: ...
    def reshape_end(self, request: Request) -> None: ...
    def report(self) -> None: ...
    def save(self, filename: str) -> None: ...
    def report_compression(self) -> None: ...
    def get_pencil(self, layout: Layout) -> Pencil: ...
    @property
    def z_slab_enabled(self) -> bool: ...
    @property
    def y_slab_enabled(self) -> bool: ...
    @property
    def alloc_size(self) -> int: ...
    @property
    def aux_size(self) -> int: ...
    @property
    def aux_bytes(self) -> int: ...
    @property
    def aux_size_reshape(self) -> int: ...
    @property
    def aux_bytes_reshape(self) -> int: ...
    @property
    def aux_size_transpose(self) -> int: ...
    @property
    def aux_bytes_transpose(self) -> int: ...
    @property
    def local_sizes(self) -> tuple[list[int], list[int], list[int], list[int], int]: ...
    @property
    def dims(self) -> list[int]: ...
    @property
    def grid_dims(self) -> list[int]: ...
    @property
    def element_size(self) -> int: ...
    @property
    def alloc_bytes(self) -> int: ...
    @property
    def executor(self) -> Executor: ...
    @property
    def precision(self) -> Precision: ...
    @property
    def backend(self) -> Backend: ...
    @property
    def reshape_backend(self) -> Backend: ...
    @property
    def stream(self) -> _Stream: ...
    @property
    def platform(self) -> Platform: ...
    def alloc_ptr(self, alloc_bytes: int) -> int: ...
    def free_ptr(self, ptr: int) -> None: ...
    def get_ndarray(
        self,
        size: int,
        shape: int | tuple[int, ...] | list[int] | None = ...,
        dtype: Any = ...,
        order: str = ...,
    ) -> Any: ...
    def destroy(self) -> None: ...
    @property
    def dtype(self) -> Any: ...

class PlanC2C(Plan):
    def __init__(
        self,
        dims_or_pencil: list[int] | Pencil | None = ...,
        comm: Comm | int = ...,
        precision: Precision = ...,
        effort: Effort = ...,
        executor: Executor = ...,
        config: Config | None = ...,
        filename: str | None = ...,
    ) -> None: ...

class PlanR2C(Plan):
    def __init__(
        self,
        dims_or_pencil: list[int] | Pencil | None = ...,
        comm: Comm | int = ...,
        precision: Precision = ...,
        effort: Effort = ...,
        executor: Executor = ...,
        config: Config | None = ...,
        filename: str | None = ...,
    ) -> None: ...

class PlanR2R(Plan):
    def __init__(
        self,
        dims_or_pencil: list[int] | Pencil | None = ...,
        kinds: list[R2RKind] | None = ...,
        comm: Comm | int = ...,
        precision: Precision = ...,
        effort: Effort = ...,
        executor: Executor = ...,
        config: Config | None = ...,
        filename: str | None = ...,
    ) -> None: ...

class PlanMixed(Plan):
    def __init__(
        self,
        dims_or_pencil: list[int] | Pencil | None = ...,
        transforms: list[Transform] | None = ...,
        kinds: list[R2RKind] | None = ...,
        comm: Comm | int = ...,
        precision: Precision = ...,
        effort: Effort = ...,
        executor: Executor = ...,
        config: Config | None = ...,
        filename: str | None = ...,
    ) -> None: ...
