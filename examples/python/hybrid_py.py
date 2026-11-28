# Run on one node with one GPU rank and one CPU rank.
#   mpiexec -n 2 python examples/python/hybrid_py.py

import math
import sys

import dtfft
import dtfft._dtfft_example_utils as tu
import numpy as np
from mpi4py import MPI


def select_fft_executors():
    # The Python bindings expose which FFT executors were built into dtFFT.
    if dtfft.is_mkl_enabled():
        host_executor = dtfft.Executor.MKL
    elif dtfft.is_fftw_enabled():
        host_executor = dtfft.Executor.FFTW3
    else:
        raise RuntimeError("Build dtFFT with MKL or FFTW for HOST ranks.")

    if dtfft.is_vkfft_enabled():
        cuda_executor = dtfft.Executor.VKFFT
    elif dtfft.is_cufft_enabled():
        cuda_executor = dtfft.Executor.CUFFT
    else:
        raise RuntimeError("Build dtFFT with VkFFT or cuFFT for CUDA ranks.")
    return host_executor, cuda_executor


def main():
    gpu_ranks = 1
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    if comm.Get_size() <= gpu_ranks:
        raise ValueError(f"Launch more than {gpu_ranks} MPI ranks.")
    if not dtfft.is_cuda_enabled():
        raise RuntimeError("Build dtFFT with CUDA to run this example.")
    host_executor, cuda_executor = select_fft_executors()

    on_cuda = rank < gpu_ranks
    if on_cuda:
        import cupy as cp

        cp.cuda.Device(rank).use()
    print(f"Rank {rank}: {'CUDA' if on_cuda else 'HOST'}", flush=True)

    # All ranks supply the same global dimensions in Python's dtFFT API.
    dims = [42, 30, 18]
    config = dtfft.Config(
        platform=dtfft.Platform.CUDA if on_cuda else dtfft.Platform.HOST,
        backend=dtfft.Backend.MPI_P2P,
        enable_z_slab=False,
    )
    executor = cuda_executor if on_cuda else host_executor
    plan = dtfft.PlanC2C(dims, comm=comm, executor=executor, config=config)
    plan.report()
    stream = plan.stream if on_cuda else None
    _, in_counts, _, _, alloc_size = plan.local_sizes
    count = math.prod(in_counts)

    # These views use plan-managed memory, with CuPy on CUDA and NumPy on HOST.
    input_buffer = plan.get_ndarray(alloc_size)
    output_buffer = plan.get_ndarray(alloc_size)
    aux = plan.get_ndarray(plan.aux_size) if plan.aux_size else None
    # Initialize the rank-local payload and keep the original data for comparison.
    reference = (rank + 1) + 1j * (np.arange(count) % 13 - 6) / 13
    if on_cuda:
        input_buffer[:count].set(reference)
        cp.cuda.get_current_stream().synchronize()
    else:
        input_buffer[:count] = reference

    # Both platforms participate in the forward and inverse transforms.
    start_time = MPI.Wtime()
    plan.execute(input_buffer, output_buffer, dtfft.Execute.FORWARD, aux)
    if stream is not None:
        stream.synchronize()
    tf = MPI.Wtime() - start_time

    start_time = MPI.Wtime()
    plan.execute(output_buffer, input_buffer, dtfft.Execute.BACKWARD, aux)
    if stream is not None:
        stream.synchronize()
    tb = MPI.Wtime() - start_time

    global_size = math.prod(dims)
    platform = plan.platform.value
    stream_ptr = stream.ptr if stream is not None else 0
    tu.scaleComplexDouble(executor.value, input_buffer[:count], global_size, platform, stream_ptr)
    tu.checkAndReportComplexDouble(global_size, tf, tb, input_buffer, reference, platform)

    # Release the arrays before the plan that owns their memory.
    del input_buffer, output_buffer, aux
    plan.destroy()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Rank {MPI.COMM_WORLD.Get_rank()}: {exc}", file=sys.stderr, flush=True)
        MPI.COMM_WORLD.Abort(1)
