#include "dtfft_config.h"
submodule (dtfft_kernel_host:dtfft_kernel_host_sm) dtfft_kernel_host_base_sm
!! Implements unblocked host kernels and benchmarks contiguous reads and writes for the selected kernel.
#include "_dtfft_private.h"
#include "_dtfft_profile.h"
#include "_dtfft_kernel_defines.inc"
contains

#define HOST_ROUTINES "_dtfft_kernel_host_base_routines.inc"
#include "_dtfft_kernel_host_precisions.inc"

end submodule dtfft_kernel_host_base_sm
