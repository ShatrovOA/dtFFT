"""Check Python request ownership, validation and completion."""

import weakref

import numpy as np
from mpi4py import MPI

import dtfft
from dtfft import _dtfft_example_utils as tu


def expect_error(error, function, *args):
    try:
        function(*args)
    except error:
        return
    raise AssertionError(f"{function.__name__} should have raised {error.__name__}")


comm = MPI.COMM_WORLD
comm_rank = comm.Get_rank()

nx, ny, nz = 41, 63, 17

if comm_rank == 0:
    print("---------------------------------------------------")
    print("| dtFFT test Python interface: request_async      |")
    print("---------------------------------------------------")
    print(f" Nx = {nx}, Ny = {ny}, Nz = {nz}")
    print(f" Number of processors: {comm.Get_size()}")
    print("---------------------------------------------------")

tu.attach_gpu_to_process()
# ---------------------------------------------------------------------------
# C2C 3D plan — test transpose_start / transpose_end
# ---------------------------------------------------------------------------
plan = dtfft.PlanC2C([nx, ny, nz])
_, in_counts, _, out_counts, alloc_size = plan.local_sizes


check = np.random.uniform(-1, 1, np.prod(in_counts)) + 1.0j * np.random.uniform(
    -1, 1, np.prod(in_counts)
)

a = plan.get_ndarray(alloc_size, in_counts)
b = plan.get_ndarray(alloc_size, out_counts)

platform = 0
stream = None
if dtfft.is_cuda_enabled():
    platform = plan.platform
    if platform == dtfft.Platform.CUDA:
        stream = plan.stream
    platform = platform.value

tu.complexDoubleH2D(check, a, platform)

# --- transpose_start returns a dtfft.Request ---
request = plan.transpose_start(a, b, dtfft.Transpose.X_TO_Y)
assert isinstance(request, dtfft.Request), f"Expected dtfft.Request, got {type(request)}"

# Request.handle is a non-zero int
assert isinstance(request.handle, int), f"handle is not int: {type(request.handle)}"
assert request.handle != 0, "handle should not be 0"

# Request.kind is a non-empty string
assert isinstance(request.kind, str), f"kind is not str: {type(request.kind)}"
assert len(request.kind) > 0, "kind must not be empty"

assert repr(request) == f"Request(kind={request.kind!r}, handle=0x{request.handle:x})"

# int(request) equals request.handle
assert int(request) == request.handle, (
    f"int(request)={int(request)} != request.handle={request.handle}"
)

# Neither an invalid call nor the wrong end method may consume the request.
expect_error(TypeError, plan.transpose_end, request.handle)
expect_error(dtfft.dtfft_Exception, plan.reshape_end, request)
assert request.kind == str(dtfft.Transpose.X_TO_Y)
plan.transpose_end(request)
assert request.handle == 0
assert request.kind == "completed"
expect_error(ValueError, plan.transpose_end, request)
if stream is not None:
    stream.synchronize()

request2 = plan.transpose_start(b, a, dtfft.Transpose.Y_TO_X)
plan.transpose_end(request2)

if stream is not None:
    stream.synchronize()

if stream is None:
    # Only the request keeps these arrays alive until completion.
    source = plan.get_ndarray(alloc_size)
    target = plan.get_ndarray(alloc_size)
    scratch = plan.get_ndarray(max(1, plan.aux_size_transpose))
    source.fill(1)
    refs = [weakref.ref(array) for array in (source, target, scratch)]
    request = plan.transpose_start(source, target, dtfft.Transpose.X_TO_Y, scratch)
    del source, target, scratch
    assert all(ref() is not None for ref in refs)
    plan.transpose_end(request)
    assert all(ref() is None for ref in refs)

    # A live buffer export prevents the storage from moving during the operation.
    storage = bytearray(plan.alloc_bytes)
    request = plan.transpose_start(storage, b, dtfft.Transpose.X_TO_Y)
    expect_error(BufferError, storage.append, 0)
    plan.transpose_end(request)
    storage.append(0)

    # A failed end on another plan leaves the request valid on its own plan.
    other = dtfft.PlanC2C([nx, ny, nz], executor=dtfft.Executor.NONE)
    source = np.arange(other.alloc_size, dtype=np.complex128)
    count = int(np.prod(other.local_sizes[1]))
    expected = source[:count].copy()
    target = np.empty_like(source)
    request = other.transpose_start(source, target, dtfft.Transpose.X_TO_Y)
    expect_error(ValueError, plan.transpose_end, request)
    other.transpose_end(request)
    source.fill(0)
    other.transpose(target, source, dtfft.Transpose.Y_TO_X)
    np.testing.assert_array_equal(source[:count], expected)

    other.destroy()

# ---------------------------------------------------------------------------
# R2R 3D plan with Pencil decomposition — test reshape_start / reshape_end
# ---------------------------------------------------------------------------
dims = [nx, ny, nz]
grid_dims, starts, counts = tu.createGridDims(dims)

if grid_dims[0] > 1:
    # Only exercise reshape path when there is actually a 3D MPI decomposition
    decomp = dtfft.Pencil(starts, counts)
    kinds = [dtfft.R2RKind.DCT_2] * 3 if dtfft.is_fftw_enabled() else None
    executor = dtfft.Executor.FFTW3 if dtfft.is_fftw_enabled() else dtfft.Executor.NONE
    plan_r = dtfft.PlanR2R(decomp, kinds=kinds, executor=executor)

    _, in_c, _, out_c, alloc_size = plan_r.local_sizes
    brick = plan_r.get_pencil(dtfft.Layout.X_BRICKS)
    pencil = plan_r.get_pencil(dtfft.Layout.X_PENCILS)
    p = plan_r.get_ndarray(alloc_size, brick.counts)
    q = plan_r.get_ndarray(alloc_size, pencil.counts)

    # reshape_start returns Request
    req = plan_r.reshape_start(p, q, dtfft.Reshape.X_BRICKS_TO_PENCILS)
    assert isinstance(req, dtfft.Request), f"reshape_start: expected dtfft.Request, got {type(req)}"
    assert isinstance(req.kind, str) and len(req.kind) > 0
    assert req.handle != 0

    # Complete via Request object
    plan_r.reshape_end(req)

    req2 = plan_r.reshape_start(q, p, dtfft.Reshape.X_PENCILS_TO_BRICKS)
    expect_error(TypeError, plan_r.reshape_end, req2.handle)
    expect_error(dtfft.dtfft_Exception, plan_r.transpose_end, req2)
    plan_r.reshape_end(req2)
    expect_error(ValueError, plan_r.reshape_end, req2)

    plan_r.destroy()

plan.destroy()

if comm_rank == 0:
    print("-" * 51)
    print("Test 'request_async_py' PASSED!")
    print("-" * 51)
