#include "dtfft_config.h"
submodule (dtfft_kernel_host:dtfft_kernel_host_sm) dtfft_kernel_host_block_32_p2p_sm
!! Implements the `block_32` host kernels for the `p2p` layout pair in single and double precision.
!! The layout code gives the input and output formats: `r` is real, `c` is interleaved complex, and `p` is planar complex.
#include "_dtfft_private.h"
#include "_dtfft_kernel_defines.inc"
contains

#define MIXED_FORMAT
#define P2P
#define BLOCK_SIZE 32

#define BUFFER_TYPE real32
#define PREC _p2p_f32
#include "_dtfft_kernel_host_block_routines.inc"
#undef PREC
#undef BUFFER_TYPE

#define BUFFER_TYPE real64
#define PREC _p2p_f64
#include "_dtfft_kernel_host_block_routines.inc"

end submodule dtfft_kernel_host_block_32_p2p_sm
