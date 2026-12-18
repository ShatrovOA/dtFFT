"""Check array views and buffer validation on the plan's platform."""

from contextlib import nullcontext

import numpy as np

import dtfft
from dtfft import _dtfft_example_utils as utils


def expect_type_error(fn, *args):
    try:
        fn(*args)
    except TypeError:
        return
    raise AssertionError(f"{fn.__name__} accepted an incompatible buffer")


utils.attach_gpu_to_process()
plan = dtfft.PlanC2C([24, 16], executor=dtfft.Executor.NONE)
size = plan.alloc_size
count = int(np.prod(plan.local_sizes[1]))
cuda = dtfft.is_cuda_enabled() and plan.platform == dtfft.Platform.CUDA
if cuda:
    import cupy as xp
else:
    xp = np

with plan.stream if cuda else nullcontext():
    source = xp.arange(size).astype(plan.dtype)
    expected = source[:count].copy()
    storage = xp.full(size + 2, -1, dtype=plan.dtype)
    target = storage[1:-1]
    plan.execute(source, target, dtfft.Execute.FORWARD)
    source.fill(0)
    plan.execute(target, source, dtfft.Execute.BACKWARD, None)
    xp.testing.assert_array_equal(source[:count], expected)
    assert storage[0] == storage[-1] == -1

    # Copying a strided output into a temporary would silently lose the result.
    strided = xp.empty(2 * size, dtype=plan.dtype)[::2]
    expect_type_error(plan.execute, source, strided, dtfft.Execute.FORWARD)
    expect_type_error(plan.transpose, source, target, dtfft.Transpose.X_TO_Y, strided)
    expect_type_error(plan.execute, strided, target, dtfft.Execute.FORWARD)

if not cuda:
    readonly = np.empty_like(source)
    readonly.flags.writeable = False
    expect_type_error(plan.execute, source, readonly, dtfft.Execute.FORWARD)
    expect_type_error(plan.transpose, source, target, dtfft.Transpose.X_TO_Y, readonly)
plan.destroy()

# The helpers operate on physical memory order and must write into the
# original destination, including for a Fortran-contiguous array.
samples = np.arange(12, dtype=np.float64)
samples.flags.writeable = False
dst = np.empty((3, 4), dtype=np.float64, order="F")
utils.doubleH2D(memoryview(samples), dst)
np.testing.assert_array_equal(dst.ravel(order="F"), samples)
expect_type_error(utils.doubleH2D, samples, np.empty(12, dtype=np.float32))
expect_type_error(utils.doubleH2D, samples, np.empty(24)[::2])

# Check host normalization independently of the FFT and the native error check.
host = dtfft.Platform.HOST.value if dtfft.is_cuda_enabled() else 0
utils.scaleDouble(dtfft.Executor.FFTW3.value, dst, 8, host)
np.testing.assert_array_equal(dst.ravel(order="F"), samples / 8)

for dtype, scale in (
    (np.complex64, utils.scaleComplexFloat),
    (np.complex128, utils.scaleComplexDouble),
):
    values = np.full(19, 8 + 16j, dtype=dtype)
    scale(dtfft.Executor.NONE.value, values, 8, host)
    np.testing.assert_array_equal(values, 8 + 16j)
    scale(dtfft.Executor.FFTW3.value, values[1:-1], 8, host)
    np.testing.assert_array_equal(values[1:-1], 1 + 2j)
    assert values[0] == values[-1] == 8 + 16j
