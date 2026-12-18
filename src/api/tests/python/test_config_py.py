"""Check that public Config options can be read and updated independently."""

from importlib import import_module
from inspect import signature

import dtfft


def expect_attribute_error(message, func, *args, **kwargs):
    try:
        func(*args, **kwargs)
    except AttributeError as error:
        assert str(error) == message, str(error)
        return
    raise AssertionError(f"Expected AttributeError: {message}")


defaults = dtfft.Config()
config = dtfft.Config()

unavailable = {}
if not dtfft.is_cuda_enabled():
    for name in ("platform", "stream", "enable_nccl_backends", "enable_nvshmem_backends"):
        unavailable[name] = "CUDA builds"
if not dtfft.is_compression_enabled():
    for name in (
        "enable_compressed_backends",
        "compression_config_transpose",
        "compression_config_reshape",
    ):
        unavailable[name] = "builds with compression support"

for name in signature(dtfft.Config).parameters:
    if name in unavailable:
        assert not hasattr(defaults, name), name
        assert name not in dir(defaults), name
        message = f"Property `{name}` is only available in {unavailable[name]}"
        expect_attribute_error(message, getattr, defaults, name)
        expect_attribute_error(message, setattr, config, name, 0)
        expect_attribute_error(message, dtfft.Config, **{name: 0})
        continue
    assert name in dir(defaults), name
    original = getattr(defaults, name)
    if name.startswith("enable_") or name == "interleaved_output":
        assert isinstance(original, bool), name
        updated = not original
        setattr(config, name, updated)
        assert getattr(config, name) is updated, name
        assert getattr(defaults, name) is original, name

message = "`Config` object has no attribute 'streem'"
expect_attribute_error(message, getattr, config, "streem")
expect_attribute_error(message, setattr, config, "streem", 0)

# Exercise both constructor arguments and subsequent assignments.
tile, threshold = 16, 512
config = dtfft.Config(
    block_size=tile, co_threshold=threshold, measure_iters=defaults.measure_iters + 1
)
assert (config.block_size, config.co_threshold) == (tile, threshold)
assert config.measure_iters == defaults.measure_iters + 1
config.block_size = defaults.block_size
config.co_threshold = defaults.co_threshold
assert (config.block_size, config.co_threshold) == (defaults.block_size, defaults.co_threshold)

assert isinstance(defaults.backend, dtfft.Backend)
config.backend = dtfft.Backend.MPI_P2P
assert config.backend == dtfft.Backend.MPI_P2P
assert config.reshape_backend == defaults.reshape_backend

if dtfft.is_cuda_enabled():
    cp = import_module("cupy")
    assert isinstance(defaults.platform, dtfft.Platform)
    assert defaults.stream is None
    config.stream = cp.cuda.Stream.null
    assert config.stream is cp.cuda.Stream.null
    config.stream = 0
    assert config.stream is cp.cuda.Stream.null

if dtfft.is_compression_enabled():
    compression = dtfft.CompressionConfig(
        compression_lib=dtfft.CompressionLib.ZFP,
        compression_mode=dtfft.CompressionMode.FIXED_RATE,
        rate=16.0,
    )
    config.compression_config_transpose = compression
    transpose = config.compression_config_transpose
    assert transpose.compression_lib == compression.compression_lib
    assert transpose.compression_mode == compression.compression_mode
    assert transpose.rate == compression.rate
    reshape = config.compression_config_reshape
    assert reshape.compression_lib == defaults.compression_config_reshape.compression_lib
