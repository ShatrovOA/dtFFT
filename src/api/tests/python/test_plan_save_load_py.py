"""Tests for saving and loading dtFFT plans through the Python API."""

import os
import uuid

import numpy as np
from mpi4py import MPI

import dtfft

comm = MPI.COMM_WORLD
comm_rank = comm.Get_rank()

dims = [32, 24, 16]
r2r_kinds = [dtfft.R2RKind.DCT_2, dtfft.R2RKind.DCT_3, dtfft.R2RKind.DCT_2]

if comm_rank == 0:
    print("---------------------------------------------------")
    print("| dtFFT test Python interface: plan_save_load     |")
    print("---------------------------------------------------")
    print(f" Number of processors: {comm.Get_size()}")


def roundtrip(label, plan):
    filename = comm.bcast(
        f"test_save_load_py_{uuid.uuid4().hex}.dtfft" if comm_rank == 0 else None,
        root=0,
    )
    loaded = None
    try:
        plan.save(filename)
        config = None
        if dtfft.is_cuda_enabled() and plan.platform == dtfft.Platform.CUDA:
            stream = 0 if plan.stream.ptr else None
            config = dtfft.Config(platform=plan.platform, stream=stream)
        loaded = type(plan)(filename=filename, config=config)
        if config is not None:
            assert loaded.stream.ptr != plan.stream.ptr, f"{label}: loading did not apply the configured stream"

        for attr in (
            "dims",
            "grid_dims",
            "precision",
            "executor",
            "dtype",
            "alloc_size",
            "alloc_bytes",
            "element_size",
            "local_sizes",
        ):
            actual = getattr(loaded, attr)
            expected = getattr(plan, attr)
            assert actual == expected, f"{label}: {attr} differs: {actual!r} != {expected!r}"

        if comm_rank == 0:
            print(f"  {label}: PASSED")
    finally:
        if loaded is not None:
            loaded.destroy()
        plan.destroy()
        comm.Barrier()
        if comm_rank == 0 and os.path.exists(filename):
            os.remove(filename)
        comm.Barrier()


roundtrip(
    "C2C",
    dtfft.PlanC2C(dims, executor=dtfft.Executor.NONE),
)

roundtrip(
    "R2R",
    dtfft.PlanR2R(dims, kinds=r2r_kinds, executor=dtfft.Executor.NONE),
)

mixed = dtfft.PlanMixed(
    dims,
    [dtfft.Transform.C2C, dtfft.Transform.C2C, dtfft.Transform.R2R],
    precision=dtfft.Precision.SINGLE,
)
assert mixed.dtype == np.complex64
buffer = mixed.get_ndarray(mixed.alloc_size)
assert buffer.nbytes == mixed.alloc_bytes
del buffer
roundtrip("Mixed", mixed)

if dtfft.is_fftw_enabled():
    roundtrip(
        "R2C",
        dtfft.PlanR2C(dims, executor=dtfft.Executor.FFTW3),
    )

if comm_rank == 0:
    print("-" * 51)
    print("Test 'plan_save_load_py' PASSED!")
    print("-" * 51)
