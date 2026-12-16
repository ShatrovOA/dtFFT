#include "dtfft_config.h"
submodule (dtfft_kernel_host:dtfft_kernel_host_sm) dtfft_kernel_host_block_64_sm
!! Implements blocked host kernels with tiles of up to 64 elements along each tiled axis.
#include "_dtfft_private.h"
#include "_dtfft_kernel_defines.inc"
contains

#define BLOCK_SIZE 64

#define HOST_ROUTINES "_dtfft_kernel_host_block_routines.inc"
#include "_dtfft_kernel_host_precisions.inc"

end submodule dtfft_kernel_host_block_64_sm
