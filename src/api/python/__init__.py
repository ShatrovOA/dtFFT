"""
Python interface for dtFFT library.

This module provides a high-level interface to the dtFFT library, allowing
users to create and execute FFT plans using numpy arrays. It includes
convenience classes for different types of FFT plans and handles memory
management and type checking automatically.
"""

from __future__ import annotations

import math
import weakref
from abc import ABC
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, SupportsInt, TypeAlias

import numpy as np
from mpi4py import MPI

from . import _dtfft  # type: ignore


def is_fftw_enabled() -> bool:
    """Return ``True`` if dtFFT was built with FFTW3 support."""
    return _dtfft.is_fftw_enabled()


def is_mkl_enabled() -> bool:
    """Return ``True`` if dtFFT was built with Intel MKL support."""
    return _dtfft.is_mkl_enabled()


def is_cufft_enabled() -> bool:
    """Return ``True`` if dtFFT was built with cuFFT support."""
    return _dtfft.is_cufft_enabled()


def is_vkfft_enabled() -> bool:
    """Return ``True`` if dtFFT was built with VkFFT support."""
    return _dtfft.is_vkfft_enabled()


def is_cuda_enabled() -> bool:
    """Return ``True`` if CUDA platform support is enabled in dtFFT."""
    return _dtfft.is_cuda_enabled()


def is_transpose_only_enabled() -> bool:
    """Return ``True`` if dtFFT was built in transpose-only mode."""
    return _dtfft.is_transpose_only_enabled()


def is_nccl_enabled() -> bool:
    """Return ``True`` if NCCL support is enabled in dtFFT."""
    return _dtfft.is_nccl_enabled()


def is_nvshmem_enabled() -> bool:
    """Return ``True`` if NVSHMEM support is enabled in dtFFT."""
    return _dtfft.is_nvshmem_enabled()


def is_compression_enabled() -> bool:
    """Return ``True`` if compression backends are enabled in dtFFT."""
    return _dtfft.is_compression_enabled()

def is_sz3_enabled() -> bool:
    """Return ``True`` if SZ3 compression support is enabled in dtFFT."""
    return _dtfft.is_sz3_enabled()

def is_szp_enabled() -> bool:
    """Return ``True`` if SZP compression support is enabled in dtFFT."""
    return _dtfft.is_szp_enabled()

def is_zfp_enabled() -> bool:
    """Return ``True`` if ZFP compression support is enabled in dtFFT."""
    return _dtfft.is_zfp_enabled()

def is_cuszp_enabled() -> bool:
    """Return ``True`` if cuSZP compression support is enabled in dtFFT."""
    return _dtfft.is_cuszp_enabled()

def is_bitcomp_enabled() -> bool:
    """Return ``True`` if bitcomp compression support is enabled in dtFFT."""
    return _dtfft.is_bitcomp_enabled()

def get_backend_string(backend: Backend) -> str:
    """Return string representation of a ``Backend`` value."""
    return _dtfft.get_backend_string(backend)


if TYPE_CHECKING:
    AccessMode: TypeAlias = Any
    Backend: TypeAlias = Any
    Effort: TypeAlias = Any
    Execute: TypeAlias = Any
    Executor: TypeAlias = Any
    Format: TypeAlias = Any
    Layout: TypeAlias = Any
    Precision: TypeAlias = Any
    R2RKind: TypeAlias = Any
    Reshape: TypeAlias = Any
    Transform: TypeAlias = Any
    Transpose: TypeAlias = Any
    TransposeMode: TypeAlias = Any
    if is_cuda_enabled():
        Platform: TypeAlias = Any
    if is_compression_enabled():
        CompressionConfig: TypeAlias = Any
        CompressionLib: TypeAlias = Any
        CompressionMode: TypeAlias = Any
else:
    AccessMode = _dtfft.AccessMode
    Backend = _dtfft.Backend
    Effort = _dtfft.Effort
    Execute = _dtfft.Execute
    Executor = _dtfft.Executor
    Format = _dtfft.Format
    Layout = _dtfft.Layout
    Precision = _dtfft.Precision
    R2RKind = _dtfft.R2RKind
    Reshape = _dtfft.Reshape
    Transform = _dtfft.Transform
    Transpose = _dtfft.Transpose
    TransposeMode = _dtfft.TransposeMode
    if is_cuda_enabled():
        Platform = _dtfft.Platform
    if is_compression_enabled():
        CompressionConfig = _dtfft.CompressionConfig
        CompressionLib = _dtfft.CompressionLib
        CompressionMode = _dtfft.CompressionMode

dtfft_Exception = _dtfft.Exception
Version = _dtfft.Version

__version__ = f"{Version.MAJOR}.{Version.MINOR}.{Version.PATCH}"

_ELEMENT_SIZE_C128 = 16  # complex128: 2 × float64
_ELEMENT_SIZE_F64 = 8  # float64 / complex64: 8 bytes

if is_cuda_enabled():
    import cupy as cp  # type: ignore


class UnsupportedMethod(AttributeError):
    def __init__(self, name: str):
        super().__init__(f"Method `{name}` is not supported for current build")


def _check_method_supported(cls, func: str):
    if not hasattr(cls, func):
        raise UnsupportedMethod(func)


def _mpi_handle(comm: MPI.Comm | SupportsInt) -> int:
    if isinstance(comm, MPI.Comm):
        return comm.handle if hasattr(comm, "handle") else MPI._handleof(comm)
    return int(comm)


class Pencil:
    """
    Create a Pencil decomposition object that can be passed to plan constructors.

    Parameters
    ----------
    starts : list[int], optional
        Starting indices of the local data block in each dimension.
    counts : list[int], optional
        Number of elements in the local data block in each dimension.
    pencil : _dtfft.Pencil, optional
        An existing _dtfft.Pencil object to wrap. If provided, `starts` and `counts` are ignored.
        This parameter is intended for internal use when a Pencil object is returned by a plan method,
        and allows wrapping an existing C++ Pencil without copying.
        For user-created Pencil objects, it is more common to specify `starts` and `counts` directly.
    """

    _p: _dtfft.Pencil

    def __init__(
        self,
        starts: list[int] | None = None,
        counts: list[int] | None = None,
        pencil: _dtfft.Pencil | None = None,
    ):
        if pencil is not None:
            self._p = pencil
        else:
            if starts is None or counts is None:
                raise ValueError("Both `starts` and `counts` or `pencil` must be provided")
            self._p = _dtfft.Pencil(starts, counts)

    @classmethod
    def from_pencil(cls, pencil: _dtfft.Pencil):
        """
        Creates Pencil wrapper from an existing _dtfft.Pencil instance.
        This is used internally when a plan method returns a Pencil object.
        """

        return cls(pencil=pencil)

    def __getattr__(self, name):
        if name in ("ndims", "dim", "starts", "counts", "size", "format"):
            return getattr(self._p, f"get_{name}")()
        raise AttributeError(f"`Pencil` object has no attribute '{name}'")


class Config:
    """Configuration object applied before plan creation.

    Read an option as an attribute, for example ``Config().measure_iters``,
    to inspect its default in this build. Assignments update the same object.
    The plan may select different values after applying environment overrides
    and autotuning.

    Parameters
    ----------
    enable_log : bool, optional
        Whether dtFFT should print additional information (default: ``False``).
    enable_z_slab : bool, optional
        Whether dtFFT uses Z-slab optimisation (default: ``True``).
    enable_y_slab : bool, optional
        Whether dtFFT uses Y-slab optimisation (default: ``False``).
    measure_warmup_iters : int, optional
        Number of warmup iterations used during autotuning.
    measure_iters : int, optional
        Number of measurement iterations used during autotuning.
    backend : Backend, optional
        Backend used when ``effort`` is ``ESTIMATE`` or ``MEASURE``.
    reshape_backend : Backend, optional
        Backend used for reshape operations when ``effort`` is ``ESTIMATE`` or ``MEASURE``.
    enable_datatype_backend : bool, optional
        Whether MPI datatype backend is enabled for autotuning (default: ``True``).
    enable_mpi_backends : bool, optional
        Whether MPI backends are enabled for ``PATIENT`` effort (default: ``False``).
    enable_pipelined_backends : bool, optional
        Whether pipelined backends are enabled for ``PATIENT`` effort (default: ``True``).
    enable_rma_backends : bool, optional
        Whether RMA backends are enabled for ``PATIENT`` effort (default: ``True``).
    enable_fused_backends : bool, optional
        Whether fused backends are enabled for ``PATIENT`` effort (default: ``True``).
    enable_kernel_autotune : bool, optional
        Whether kernel launch parameter autotuning is enabled below ``EXHAUSTIVE`` (default: ``False``).
    interleaved_output : bool, optional
        Store complex output when the last active transform is R2R as interleaved pairs. Defaults to False.
    enable_fourier_reshape : bool, optional
        Whether Fourier-space reshapes are executed during ``Plan.execute`` (default: ``False``).
    transpose_mode : TransposeMode, optional
        At which stage local transposition is performed for generic backends.
    access_mode : AccessMode, optional
        Memory access mode for local transposition in generic backends.
    block_size : int, optional
        Tile edge length for blocked host kernels. Use 4, 8, 16, 32 or 64
        elements, or 0 to disable blocking.
    co_threshold : int, optional
        Cache-oblivious host kernels stop subdividing a block when it contains
        at most this many elements. Must be non-negative.
    platform : Platform, optional
        Execution platform (default: ``Platform.HOST``). CUDA builds only.
    stream : cp.cuda.Stream or int, optional
        CUDA stream to use for all operations. Pass ``0`` to use CUDA stream 0.
        A new configuration with the default ``None`` selects a stream managed by dtFFT.
        Reading ``config.stream`` returns the supplied CuPy stream, a CuPy wrapper
        for an integer pointer, or ``None`` for a stream managed by dtFFT.
        Keep a user-provided stream alive until all plans using it are destroyed.
        CUDA builds only.
    enable_nccl_backends : bool, optional
        Whether NCCL backends are enabled for ``PATIENT`` effort (default: ``True``). CUDA builds only.
    enable_nvshmem_backends : bool, optional
        Whether NVSHMEM backends are enabled for ``PATIENT`` effort (default: ``True``). CUDA builds only.
    enable_compressed_backends : bool, optional
        Whether compressed backends are enabled for autotuning. Compression builds only.
    compression_config_transpose : CompressionConfig, optional
        Compression configuration for transpose operations. Compression builds only.
    compression_config_reshape : CompressionConfig, optional
        Compression configuration for reshape operations. Compression builds only.

    Raises
    ------
    AttributeError
        If an option is not available in the current build.

    Notes
    -----
    Values are passed to dtFFT via :func:`set_config` before a plan is created
    or loaded from a file.
    """

    _fields = frozenset(
        name for name, field in vars(_dtfft.Config).items() if isinstance(field, property)
    )
    _stream_owner = None

    def __init__(
        self,
        *,
        enable_log: bool | None = None,
        enable_z_slab: bool | None = None,
        enable_y_slab: bool | None = None,
        measure_warmup_iters: int | None = None,
        measure_iters: int | None = None,
        backend: Backend | None = None,
        reshape_backend: Backend | None = None,
        enable_datatype_backend: bool | None = None,
        enable_mpi_backends: bool | None = None,
        enable_pipelined_backends: bool | None = None,
        enable_rma_backends: bool | None = None,
        enable_fused_backends: bool | None = None,
        enable_kernel_autotune: bool | None = None,
        enable_fourier_reshape: bool | None = None,
        transpose_mode: TransposeMode | None = None,
        access_mode: AccessMode | None = None,
        block_size: int | None = None,
        co_threshold: int | None = None,
        platform: Platform | None = None,
        stream: cp.cuda.Stream | int | None = None,
        enable_nccl_backends: bool | None = None,
        enable_nvshmem_backends: bool | None = None,
        enable_compressed_backends: bool | None = None,
        compression_config_transpose: CompressionConfig | None = None,
        compression_config_reshape: CompressionConfig | None = None,
        interleaved_output: bool | None = None,
    ):
        params = {k: v for k, v in locals().items() if k != "self" and v is not None}
        self._cfg = _dtfft.Config()
        for name, value in params.items():
            setattr(self, name, value)

    def _commit(self):
        _dtfft.set_config(self._cfg)

    def _check_field(self, name: str) -> None:
        if name in self._fields:
            return
        if name in ("stream", "platform", "enable_nccl_backends", "enable_nvshmem_backends"):
            raise AttributeError(f"Property `{name}` is only available in CUDA builds")
        if name in (
            "enable_compressed_backends",
            "compression_config_transpose",
            "compression_config_reshape",
        ):
            raise AttributeError(
                f"Property `{name}` is only available in builds with compression support"
            )
        raise AttributeError(f"`Config` object has no attribute '{name}'")

    def __getattr__(self, name: str) -> Any:
        self._check_field(name)
        value = getattr(self._cfg, name)
        if name == "stream" and value is not None:
            stream_types = (cp.cuda.Stream, getattr(cp.cuda, "ExternalStream", ()))
            if isinstance(self._stream_owner, stream_types):
                return self._stream_owner
            return _cupy_stream(value)
        return value

    def __dir__(self):
        return sorted(set(super().__dir__()) | self._fields)

    def __setattr__(self, name, value):
        if name == "_cfg":
            super().__setattr__(name, value)
            return
        self._check_field(name)
        if name == "stream":
            if isinstance(value, int):
                ptr, owner = value, None
            elif hasattr(value, "ptr"):
                ptr, owner = value.ptr, value
            else:
                raise ValueError(
                    f"Expected an integer or a CUDA stream object with `ptr` attribute for `stream`, got {type(value)}"
                )
            self._cfg.set_stream(ptr)
            super().__setattr__("_stream_owner", owner)
            return

        getattr(self._cfg, f"set_{name}")(value)


def _normalize_shape(shape) -> tuple[int, ...]:
    if shape is None:
        return ()
    if not isinstance(shape, Iterable):
        return (shape,)
    return tuple(int(v) for v in shape)


class _DtfftAllocation:
    def __init__(self, plan_wrapper: Any, ptr: int):
        self._plan_wrapper = plan_wrapper
        self._ptr = int(ptr)
        self._alive = True
        # weakref.finalize holds a strong reference to args, keeping plan_wrapper alive
        self._finalizer = weakref.finalize(self, self._cleanup, self._plan_wrapper, self._ptr)

    @staticmethod
    def _cleanup(plan_wrapper: Any, ptr: int):
        try:
            if plan_wrapper._plan is not None:
                plan_wrapper._plan.free_ptr(int(ptr))
            plan_wrapper._alloc_count -= 1
        except Exception:
            pass

    def close(self) -> None:
        if self._alive:
            self._finalizer()
            self._alive = False


class Request:
    """An asynchronous operation the caller must complete with the matching end method."""

    def __init__(self, handle: _dtfft._RequestHandle, kind: Transpose | Reshape, plan: _dtfft.Plan):
        self._handle = handle
        self._kind = kind
        self._plan = plan

    @property
    def handle(self) -> int:
        """Opaque integer request handle, or zero after completion."""
        return self._handle.value

    @property
    def kind(self) -> str:
        """Operation name or 'completed'."""
        return str(self._kind) if self.handle else "completed"

    def __int__(self) -> int:
        return self.handle

    def __repr__(self) -> str:
        return f"Request(kind={self.kind!r}, handle=0x{self.handle:x})"


class _dtfftStream:
    """
    Stream class that implements CUDA stream protocol.
    """

    def __init__(self, ptr: int):
        self._ptr = ptr

    def __cuda_stream__(self):
        return (0, self._ptr)


def _cupy_stream(ptr: int):
    if ptr == 0:
        return cp.cuda.Stream.null
    if hasattr(cp.cuda.Stream, "from_external"):
        return cp.cuda.Stream.from_external(_dtfftStream(ptr))
    return cp.cuda.ExternalStream(ptr)


class Plan(ABC):
    """Python wrapper around a concrete dtFFT plan instance.

    Plan operations accept writable, C- or Fortran-contiguous arrays on the
    plan's platform via DLPack or the Python buffer protocol. The caller
    supplies the storage and precision required by the plan. No implicit
    dtype or layout conversion is performed.

    This class delegates most of its informational properties to the underlying C++ plan.
    The following properties are dynamically available via ``__getattr__``:

    Properties
    ----------
    z_slab_enabled : bool
        Return whether Z-slab optimization is enabled for this plan.
    y_slab_enabled : bool
        Return whether Y-slab optimization is enabled for this plan.
    alloc_size : int
        Capacity of each local input and output buffer in forward-input elements.
        R2R and R2C count real scalars. C2C counts complex elements. For a mixed
        plan the first non-NONE forward transform selects the unit by the same rule.
        With real input, the count already includes both components of any complex data.
    aux_size : int
        Return auxiliary buffer size (in elements) for ``execute``.
    aux_bytes : int
        Return auxiliary buffer size (in bytes) for ``execute``.
    aux_size_reshape : int
        Return auxiliary buffer size (in elements) for ``reshape``.
    aux_bytes_reshape : int
        Return auxiliary buffer size (in bytes) for ``reshape``.
    aux_size_transpose : int
        Return auxiliary buffer size (in elements) for ``transpose``.
    aux_bytes_transpose : int
        Return auxiliary buffer size (in bytes) for ``transpose``.
    local_sizes : tuple[list[int], list[int], list[int], list[int], int]
        Return local decomposition: ``(in_starts, in_counts, out_starts, out_counts, alloc_size)``.
    dims : list[int]
        Return global plan dimensions in natural Fortran order.
    grid_dims : list[int]
        Return MPI grid dimensions in natural Fortran order.
    element_size : int
        Size in bytes of one forward-input element.
    alloc_bytes : int
        Capacity of each local input and output buffer in bytes (``alloc_size * element_size``).
    executor : Executor
        Return executor selected for this plan.
    precision : Precision
        Return precision selected for this plan.
    backend : Backend
        Return communication backend selected for this plan.
    reshape_backend : Backend
        Return backend selected for reshape operations.
    stream : cupy.cuda.Stream | cupy.cuda.ExternalStream
        Return CUDA stream associated with this plan.
    platform : Platform
        Return execution platform (HOST/CUDA) for this plan.
    """

    _plan: _dtfft.Plan
    _alloc_count: int
    _destroyed: bool
    _dtype: np.dtype

    def __getattr__(self, name: str) -> Any:
        if not hasattr(self._plan, f"get_{name}"):
            if name in ("stream", "platform"):
                raise AttributeError(f"Property `{name}` is only available in CUDA builds")
            raise AttributeError(f"`{self.__class__.__name__}` object has no attribute '{name}'")

        value = getattr(self._plan, f"get_{name}")()
        if name == "stream":
            return _cupy_stream(value)
        return value

    def __init__(self, plan: _dtfft.Plan):
        """Initialize Python wrapper around a concrete dtFFT plan instance."""

        if self.__class__.__name__ == "Plan":
            raise TypeError("Plan is an abstract base class and cannot be instantiated directly")
        self._plan = plan
        self._alloc_count = 0
        self._destroyed = False
        element_size = self.element_size
        complex_input = isinstance(self, PlanC2C)
        if isinstance(self, PlanMixed):
            complex_size = _ELEMENT_SIZE_C128 if self.precision == Precision.DOUBLE else _ELEMENT_SIZE_F64
            complex_input = element_size == complex_size
        if complex_input:
            self._dtype = np.complex128 if element_size == _ELEMENT_SIZE_C128 else np.complex64
        else:
            self._dtype = np.float64 if element_size == _ELEMENT_SIZE_F64 else np.float32

    def execute(
        self,
        input: np.ndarray | cp.ndarray,
        output: np.ndarray | cp.ndarray,
        execute_type: Execute,
        aux: np.ndarray | cp.ndarray = None,
    ) -> None:
        """Execute full plan in ``FORWARD`` or ``BACKWARD`` direction.

        Parameters
        ----------
        input : np.ndarray | cp.ndarray
            Input array containing the source data (e.g., numpy.ndarray or cupy.ndarray).
        output : np.ndarray | cp.ndarray
            Output array where the result will be written.
        execute_type : Execute
            Direction of execution (e.g., ``Execute.FORWARD`` or ``Execute.BACKWARD``).
        aux : np.ndarray | cp.ndarray, optional
            Optional auxiliary array for intermediate data.
        """
        self._plan.execute(input, output, execute_type, aux)

    def transpose(
        self,
        input: np.ndarray | cp.ndarray,
        output: np.ndarray | cp.ndarray,
        transpose_type: Transpose,
        aux: np.ndarray | cp.ndarray = None,
    ) -> None:
        """Transpose data in a single dimension (e.g., X->Y, Y->Z).

        Parameters
        ----------
        input : np.ndarray | cp.ndarray
            Input array containing the source data.
        output : np.ndarray | cp.ndarray
            Output array where transposed data will be written. Must be different from ``input``.
        transpose_type : Transpose
            Type of transpose operation to perform.
        aux : np.ndarray | cp.ndarray, optional
            Optional auxiliary array for intermediate data.
        """
        self._plan.transpose(input, output, transpose_type, aux)

    def reshape(
        self,
        input: np.ndarray | cp.ndarray,
        output: np.ndarray | cp.ndarray,
        reshape_type: Reshape,
        aux: np.ndarray | cp.ndarray = None,
    ) -> None:
        """Reshape data between brick and pencil layouts and vice versa.

        Parameters
        ----------
        input : np.ndarray | cp.ndarray
            Input array containing the source data.
        output : np.ndarray | cp.ndarray
            Output array where reshaped data will be written. Must be different from ``input``.
        reshape_type : Reshape
            Type of reshape operation to perform.
        aux : np.ndarray | cp.ndarray, optional
            Optional auxiliary array for intermediate data.
        """
        self._plan.reshape(input, output, reshape_type, aux)

    def transpose_start(
        self,
        input: np.ndarray | cp.ndarray,
        output: np.ndarray | cp.ndarray,
        transpose_type: Transpose,
        aux: np.ndarray | cp.ndarray = None,
    ) -> Request:
        """Start asynchronous transpose and return a Request.

        Parameters
        ----------
        input : np.ndarray | cp.ndarray
            Input array containing the source data.
        output : np.ndarray | cp.ndarray
            Output array where transposed data will be written. Must be different from ``input``.
        transpose_type : Transpose
            Type of transpose operation to perform.
        aux : np.ndarray | cp.ndarray, optional
            Optional auxiliary array for intermediate data.

        Returns
        -------
        Request
            Pass this request to ``transpose_end``.
        """
        handle = self._plan.transpose_start(input, output, transpose_type, aux)
        return Request(handle, transpose_type, self._plan)

    def transpose_end(self, request: Request) -> None:
        """Finalize asynchronous transpose operation.

        Parameters
        ----------
        request : Request
            The request returned by ``transpose_start``.
        """
        self._check_request(request, Transpose)
        self._plan.transpose_end(request._handle)
        request._plan = None

    def reshape_start(
        self,
        input: np.ndarray | cp.ndarray,
        output: np.ndarray | cp.ndarray,
        reshape_type: Reshape,
        aux: np.ndarray | cp.ndarray = None,
    ) -> Request:
        """Start asynchronous reshape and return a Request.

        Parameters
        ----------
        input : np.ndarray | cp.ndarray
            Input array containing the source data.
        output : np.ndarray | cp.ndarray
            Output array where reshaped data will be written. Must be different from ``input``.
        reshape_type : Reshape
            Type of reshape operation to perform.
        aux : np.ndarray | cp.ndarray, optional
            Optional auxiliary array for intermediate data.

        Returns
        -------
        Request
            Pass this request to ``reshape_end``.
        """
        handle = self._plan.reshape_start(input, output, reshape_type, aux)
        return Request(handle, reshape_type, self._plan)

    def reshape_end(self, request: Request) -> None:
        """Finalize asynchronous reshape operation.

        Parameters
        ----------
        request : Request
            The request returned by ``reshape_start``.
        """
        self._check_request(request, Reshape)
        self._plan.reshape_end(request._handle)
        request._plan = None

    def _check_request(self, request: Request, operation: type[Transpose] | type[Reshape]) -> None:
        if not isinstance(request, Request):
            raise TypeError("Expected a Request")
        if not request.handle:
            raise ValueError("Request has already completed")
        if request._plan is not self._plan:
            raise ValueError("Request belongs to a different plan")
        if not isinstance(request._kind, operation):
            raise dtfft_Exception(f"Expected a {operation.__name__} request, got {request.kind}")

    def report(self) -> None:
        """Print plan-related information to stdout."""
        self._plan.report()

    def save(self, filename: str) -> None:
        """Save the plan to a file.

        A plan created with a high ``effort`` level spends most of its creation time on
        benchmarking. Saving it lets a later run rebuild the same plan from the file
        without measuring anything, by passing ``filename`` to a plan constructor.

        The file records the number of MPI processes and rejects a load that does not
        match it. It does not record how ranks were placed across nodes and devices --
        keeping that identical between runs is up to the caller, otherwise the replayed
        plan stays correct but may no longer be the fastest one.
        """
        self._plan.save(filename)

    def report_compression(self) -> None:
        """Print compression-related information to stdout (if available)."""
        _check_method_supported(self._plan, "report_compression")
        self._plan.report_compression()

    def get_pencil(self, layout: Layout) -> Pencil:
        """Return ``Pencil`` metadata for the requested ``Layout``."""
        return Pencil.from_pencil(self._plan.get_pencil(layout))

    def destroy(self) -> None:
        """Release the plan when no plan-managed arrays are live.

        Complete all outstanding requests before destroying the plan.
        """
        if self._destroyed:
            return

        # The C++ destructor runs when the last reference to the plan is released.
        if self._alloc_count == 0 and self._plan is not None:
            self._plan = None
            self._destroyed = True

    def _resolve_array_backend(self) -> str:
        if not is_cuda_enabled():
            return "numpy"
        return "cupy" if self._plan.get_platform() == Platform.CUDA else "numpy"

    def get_ndarray(
        self,
        size: int,
        shape: int | tuple[int, ...] | list[int] | None = None,
        dtype: Any = None,
        order: str = "C",
    ) -> np.ndarray | cp.ndarray:
        """Allocate an ndarray backed by plan-managed memory.

        Parameters
        ----------
        size : int
            Number of elements to allocate.
        shape : int | tuple[int, ...] | list[int] | None, optional
            Desired array shape. The product of its dimensions may be smaller than `size`.
        dtype : numpy.dtype | type | None, optional
            Element type. If ``None``, uses plan-native dtype.
        order : str, optional
            Memory order passed to NumPy/CuPy ndarray constructor.

        Returns
        -------
        numpy.ndarray or cupy.ndarray
            Array view that uses dtFFT allocation and is automatically freed
            when no longer referenced.
        """
        if shape is None:
            shape = (size,)
        shape = _normalize_shape(shape)

        if math.prod(shape) > size:
            raise ValueError(f"Shape {shape} is too large for requested size {size}")

        np_dtype = np.dtype(self._dtype if dtype is None else dtype)
        if np_dtype.hasobject:
            raise TypeError("Plan buffers cannot contain Python objects")
        nbytes = size * int(np_dtype.itemsize)
        ptr = self._plan.alloc_ptr(nbytes)

        self._alloc_count += 1
        allocation = _DtfftAllocation(self, ptr)

        xp_name = self._resolve_array_backend()
        if xp_name == "numpy":
            buffer = _dtfft._host_buffer(ptr, nbytes, allocation)
            return np.ndarray(shape, dtype=np_dtype, buffer=buffer, order=order)
        if xp_name == "cupy":
            mem = cp.cuda.UnownedMemory(ptr, nbytes, allocation)
            memptr = cp.cuda.MemoryPointer(mem, 0)
            return cp.ndarray(shape=shape, dtype=np_dtype, memptr=memptr, order=order)

        allocation.close()
        raise RuntimeError("Failed to resolve array backend")

    @property
    def dtype(self) -> np.dtype:
        return self._dtype

    @staticmethod
    def _apply_config(config: Config | None = None):
        if config is not None:
            config._commit()


class PlanC2C(Plan):
    """Create a complex-to-complex dtFFT plan.

    Parameters
    ----------
    dims_or_pencil : list[int] | Pencil | None, optional
        Global dimensions (natural Fortran order) or already prepared input
        ``Pencil``. Required when creating a plan without ``filename``.
    comm : mpi4py.MPI.Comm | int, optional
        MPI communicator object or raw handle.
    precision : Precision, optional
        Scalar precision used by the plan.
    effort : Effort, optional
        Planning effort level.
    executor : Executor, optional
        Preferred FFT executor.
    config : Config | None, optional
        Optional configuration applied before plan creation or loading.
    filename : str | None, optional
        Name of the saved plan to load on ``comm``.
    """

    def __init__(
        self,
        dims_or_pencil: list[int] | Pencil | None = None,
        comm: MPI.Comm = MPI.COMM_WORLD,
        precision: Precision = Precision.DOUBLE,
        effort: Effort = Effort.ESTIMATE,
        executor: Executor = Executor.NONE,
        config: Config | None = None,
        filename: str | None = None,
    ) -> None:
        comm_handle = _mpi_handle(comm)
        if filename is None and dims_or_pencil is None:
            raise ValueError("Either dims_or_pencil or filename must be provided")

        Plan._apply_config(config)
        if filename is not None:
            plan = _dtfft.PlanC2C(filename, comm_handle)
        else:
            plan = _dtfft.PlanC2C(
                dims_or_pencil._p if isinstance(dims_or_pencil, Pencil) else dims_or_pencil,
                comm_handle,
                precision,
                effort,
                executor,
            )
        super().__init__(plan)


class PlanR2C(Plan):
    """Create a real-to-complex dtFFT plan.

    Parameters
    ----------
    dims_or_pencil : list[int] | Pencil | None, optional
        Global dimensions (natural Fortran order) or already prepared input
        ``Pencil``. Required when creating a plan without ``filename``.
    executor : Executor
        FFT executor for local real/complex transforms.
    comm : mpi4py.MPI.Comm | int, optional
        MPI communicator object or raw handle.
    precision : Precision, optional
        Scalar precision used by the plan.
    effort : Effort, optional
        Planning effort level.
    config : Config | None, optional
        Optional configuration applied before plan creation or loading.
    filename : str | None, optional
        Name of the saved plan to load on ``comm``.
    """

    def __init__(
        self,
        dims_or_pencil: list[int] | Pencil | None = None,
        comm: MPI.Comm = MPI.COMM_WORLD,
        precision: Precision = Precision.DOUBLE,
        effort: Effort = Effort.ESTIMATE,
        executor: Executor = Executor.NONE,
        config: Config | None = None,
        filename: str | None = None,
    ) -> None:
        comm_handle = _mpi_handle(comm)
        if filename is None and dims_or_pencil is None:
            raise ValueError("Either dims_or_pencil or filename must be provided")

        Plan._apply_config(config)
        if filename is not None:
            plan = _dtfft.PlanR2C(filename, comm_handle)
        else:
            plan = _dtfft.PlanR2C(
                dims_or_pencil._p if isinstance(dims_or_pencil, Pencil) else dims_or_pencil,
                comm_handle,
                precision,
                effort,
                executor,
            )
        super().__init__(plan)


class PlanR2R(Plan):
    """Create a real-to-real dtFFT plan.

    Parameters
    ----------
    dims_or_pencil : list[int] | Pencil | None, optional
        Global dimensions (natural Fortran order) or already prepared input
        ``Pencil``. Required when creating a plan without ``filename``.
    kinds : list[R2RKind] | None, optional
        Transform kinds for each transformed axis.
    comm : mpi4py.MPI.Comm | int, optional
        MPI communicator object or raw handle.
    precision : Precision, optional
        Scalar precision used by the plan.
    effort : Effort, optional
        Planning effort level.
    executor : Executor, optional
        Preferred FFT executor.
    config : Config | None, optional
        Optional configuration applied before plan creation or loading.
    filename : str | None, optional
        Name of the saved plan to load on ``comm``.
    """

    def __init__(
        self,
        dims_or_pencil: list[int] | Pencil | None = None,
        kinds: list[R2RKind] | None = None,
        comm: MPI.Comm = MPI.COMM_WORLD,
        precision: Precision = Precision.DOUBLE,
        effort: Effort = Effort.ESTIMATE,
        executor: Executor = Executor.NONE,
        config: Config | None = None,
        filename: str | None = None,
    ) -> None:
        comm_handle = _mpi_handle(comm)
        if filename is None and dims_or_pencil is None:
            raise ValueError("Either dims_or_pencil or filename must be provided")

        Plan._apply_config(config)
        if filename is not None:
            plan = _dtfft.PlanR2R(filename, comm_handle)
        else:
            if kinds is None:
                kinds = []
            plan = _dtfft.PlanR2R(
                dims_or_pencil._p if isinstance(dims_or_pencil, Pencil) else dims_or_pencil,
                kinds,
                comm_handle,
                precision,
                effort,
                executor,
            )
        super().__init__(plan)


class PlanMixed(Plan):
    """Create a dtFFT plan with a transform type for each axis.

    ``Transform.NONE`` preserves an axis during redistribution. At least one axis
    must be active. The first active axis selects real (R2R/R2C) or complex (C2C) input.
    At most one axis can use ``Transform.R2C``, and it must precede all
    ``Transform.C2C`` axes. A transpose-only plan containing ``Transform.R2C``
    supports individual transposes.

    Parameters
    ----------
    dims_or_pencil : list[int] | Pencil | None, optional
        Global dimensions (natural Fortran order) or already prepared input
        ``Pencil``. Required when creating a plan without ``filename``.
    transforms : list[Transform] | None, optional
        One transform type per axis, in the same order as the dimensions.
        Required when creating a plan without ``filename``.
    kinds : list[R2RKind] | None, optional
        One entry per axis when provided. Only entries on R2R axes are used.
        Required for R2R axes when an FFT executor is used.
    comm : mpi4py.MPI.Comm | int, optional
        MPI communicator object or raw handle.
    precision : Precision, optional
        Scalar precision used by the plan.
    effort : Effort, optional
        Planning effort level.
    executor : Executor, optional
        Preferred FFT executor. Defaults to ``Executor.NONE`` for a transpose-only plan.
    config : Config | None, optional
        Optional configuration applied before plan creation or loading.
    filename : str | None, optional
        Name of the saved plan to load on ``comm``.
    """

    def __init__(
        self,
        dims_or_pencil: list[int] | Pencil | None = None,
        transforms: list[Transform] | None = None,
        kinds: list[R2RKind] | None = None,
        comm: MPI.Comm | int = MPI.COMM_WORLD,
        precision: Precision = Precision.DOUBLE,
        effort: Effort = Effort.ESTIMATE,
        executor: Executor = Executor.NONE,
        config: Config | None = None,
        filename: str | None = None,
    ) -> None:
        comm_handle = _mpi_handle(comm)
        Plan._apply_config(config)
        if filename is not None:
            plan = _dtfft.PlanMixed(filename, comm_handle)
        else:
            if dims_or_pencil is None:
                raise ValueError("Either dims_or_pencil or filename must be provided")
            if transforms is None:
                raise ValueError("transforms must be provided when creating a mixed plan")

            if kinds is None:
                kinds = []
            plan = _dtfft.PlanMixed(
                dims_or_pencil._p if isinstance(dims_or_pencil, Pencil) else dims_or_pencil,
                transforms,
                kinds,
                comm_handle,
                precision,
                effort,
                executor,
            )
        super().__init__(plan)
