#include "dtfft_config.h"
submodule (dtfft_kernel_host:dtfft_kernel_host_sm) dtfft_kernel_host_block_64_p2c_sm
!! Implements the `block_64` host kernels for the `p2c` layout pair in single and double precision.
!! The layout code gives the input and output formats: `r` is real, `c` is interleaved complex, and `p` is planar complex.
#include "_dtfft_private.h"
#include "_dtfft_kernel_defines.inc"
contains

#define MIXED_FORMAT
#define P2C
#define BLOCK_SIZE 64

#define BUFFER_TYPE real32
#define PREC _p2c_f32
#include "_dtfft_kernel_host_block_routines.inc"
#undef PREC
#undef BUFFER_TYPE

#define BUFFER_TYPE real64
#define PREC _p2c_f64
#include "_dtfft_kernel_host_block_routines.inc"

end submodule dtfft_kernel_host_block_64_p2c_sm
