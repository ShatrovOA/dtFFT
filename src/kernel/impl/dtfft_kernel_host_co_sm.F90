#include "dtfft_config.h"
submodule (dtfft_kernel_host:dtfft_kernel_host_sm) dtfft_kernel_host_co_sm
!! Implements cache-oblivious host kernels that recursively split permutations into smaller blocks.
#include "_dtfft_private.h"
#include "_dtfft_kernel_defines.inc"
contains

#define HOST_ROUTINES "_dtfft_kernel_host_co_routines.inc"
#include "_dtfft_kernel_host_precisions.inc"

end submodule dtfft_kernel_host_co_sm
