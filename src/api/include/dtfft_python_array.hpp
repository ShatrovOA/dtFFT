#pragma once

#include <dtfft.hpp>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

// dtFFT addresses a flat buffer. Either contiguous order is valid.
using PlanArray = nanobind::ndarray<nanobind::any_contig>;

inline void check_array_device(int device, bool cuda)
{
    namespace dev = nanobind::device;
    if (cuda) {
        if (device != dev::cuda::value && device != dev::cuda_managed::value)
            throw nanobind::value_error("Expected a CUDA array");
    } else if (device != dev::cpu::value && device != dev::cuda_host::value) {
        throw nanobind::value_error("Expected a host array");
    }
}
