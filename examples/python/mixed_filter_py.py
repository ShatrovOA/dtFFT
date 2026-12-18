"""Keep only the spatial mean using DCT-II along X and a real FFT along Y.

Run with mpiexec -n 2 python examples/python/mixed_filter_py.py
"""

import os
from contextlib import nullcontext

import dtfft
import dtfft._dtfft_example_utils as utils
import numpy as np
from mpi4py import MPI


def main():
    comm = MPI.COMM_WORLD
    nx, ny = 48, 35
    default_platform = "host" if dtfft.is_fftw_enabled() else "cuda"
    use_cuda = os.getenv("DTFFT_PLATFORM", default_platform).lower() == "cuda"
    config = dtfft.Config(backend=dtfft.Backend.MPI_A2A)
    if use_cuda:
        if not (dtfft.is_cuda_enabled() and dtfft.is_vkfft_enabled()):
            raise RuntimeError("The CUDA example requires dtFFT with VkFFT and CuPy.")
        utils.attach_gpu_to_process()
        executor = dtfft.Executor.VKFFT
        config.platform = dtfft.Platform.CUDA
        if dtfft.is_nccl_enabled():
            config.backend = dtfft.Backend.NCCL
    else:
        if not dtfft.is_fftw_enabled():
            raise RuntimeError("The CPU example requires dtFFT with FFTW.")
        executor = dtfft.Executor.FFTW3


    plan = dtfft.PlanMixed(
        [nx, ny], [dtfft.Transform.R2R, dtfft.Transform.R2C],
        kinds=[dtfft.R2RKind.DCT_2] * 2, executor=executor, config=config,
    )
    plan.report()
    starts, counts, out_starts, out_counts, alloc_size = plan.local_sizes
    # dtFFT reports the contiguous axis first. NumPy/CuPy put it last.
    field = plan.get_ndarray(alloc_size, shape=counts[::-1])
    spectrum = plan.get_ndarray((alloc_size + 1) // 2, shape=out_counts[::-1], dtype=np.complex128)
    platform = plan.platform.value if dtfft.is_cuda_enabled() else 0
    stream = plan.stream if use_cuda else None
    x = np.arange(starts[0], starts[0] + counts[0])
    y = np.arange(starts[1], starts[1] + counts[1])
    samples = 3 + x / 4 + np.sin(2 * np.pi * y[:, None] / ny)
    utils.doubleH2D(samples, field, platform)
    if use_cuda:
        import cupy as cp

        cp.cuda.Stream.null.synchronize()
    with stream if stream is not None else nullcontext():
        tf = MPI.Wtime()
        plan.execute(field, spectrum, dtfft.Execute.FORWARD)
        if stream is not None:
            stream.synchronize()
        tf = MPI.Wtime() - tf

        # The Y pencil has rows indexed by kx and ny//2 + 1 columns indexed by ky.
        # Only the rank owning (kx, ky) = (0, 0) retains a coefficient.
        if out_starts == [0, 0] and spectrum.size:
            spectrum[1:, :] = 0
            spectrum[0, 1:] = 0
        else:
            spectrum.fill(0)

        if stream is not None:
            stream.synchronize()
        tb = MPI.Wtime()
        plan.execute(spectrum, field, dtfft.Execute.BACKWARD)
        if stream is not None:
            stream.synchronize()
        tb = MPI.Wtime() - tb
    utils.scaleDouble(executor.value, field, 2 * nx * ny, platform, stream.ptr if stream is not None else 0)
    mean = 3 + (nx - 1) / 8
    samples.fill(mean)
    if comm.rank == 0:
        print(f"DC-only reconstruction: expected mean {mean:g}", flush=True)
    utils.checkAndReportDouble(nx * ny, tf, tb, field, samples, platform)
    del spectrum, field
    plan.destroy()


if __name__ == "__main__":
    print(dtfft.Version.get())
    main()
