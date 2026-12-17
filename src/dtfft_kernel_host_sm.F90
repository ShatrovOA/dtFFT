#include "dtfft_config.h"
submodule (dtfft_kernel_host) dtfft_kernel_host_sm
!! Selects the host kernel procedure for the requested algorithm, element size, and buffer formats.
#include "_dtfft_private.h"
#include "_dtfft_profile.h"
#include "_dtfft_kernel_defines.inc"
implicit none

    interface
#define HOST_INTERFACES
#define HOST_ROUTINES "_dtfft_kernel_host_interface.inc"
#define MACRO_NAME GET_SUB_NAME
#include "_dtfft_kernel_host_precisions.inc"
#undef MACRO_NAME
#define BLOCK_SIZE 4
#define MACRO_NAME GET_BLOCK_KERNEL_NAME
#include "_dtfft_kernel_host_precisions.inc"
#undef MACRO_NAME
#undef BLOCK_SIZE
#define BLOCK_SIZE 8
#define MACRO_NAME GET_BLOCK_KERNEL_NAME
#include "_dtfft_kernel_host_precisions.inc"
#undef MACRO_NAME
#undef BLOCK_SIZE
#define BLOCK_SIZE 16
#define MACRO_NAME GET_BLOCK_KERNEL_NAME
#include "_dtfft_kernel_host_precisions.inc"
#undef MACRO_NAME
#undef BLOCK_SIZE
#define BLOCK_SIZE 32
#define MACRO_NAME GET_BLOCK_KERNEL_NAME
#include "_dtfft_kernel_host_precisions.inc"
#undef MACRO_NAME
#undef BLOCK_SIZE
#define BLOCK_SIZE 64
#define MACRO_NAME GET_BLOCK_KERNEL_NAME
#include "_dtfft_kernel_host_precisions.inc"
#undef MACRO_NAME
#undef BLOCK_SIZE
#define MACRO_NAME GET_CO_SUB_NAME
#include "_dtfft_kernel_host_precisions.inc"
#undef MACRO_NAME
#undef HOST_ROUTINES
#undef HOST_INTERFACES
    end interface

contains

    module procedure select_kernel
        procedure(execute_host_interface), pointer :: single, double

        select case (kernel%val)
        case (HOST_KERNEL_BASE%val)
#define MACRO_NAME(name) name
#include "_dtfft_kernel_host_select.inc"
#undef MACRO_NAME
        case (HOST_KERNEL_BLOCK_4%val)
#define MACRO_NAME(name) CONCAT(name,_block_4)
#include "_dtfft_kernel_host_select.inc"
#undef MACRO_NAME
        case (HOST_KERNEL_BLOCK_8%val)
#define MACRO_NAME(name) CONCAT(name,_block_8)
#include "_dtfft_kernel_host_select.inc"
#undef MACRO_NAME
        case (HOST_KERNEL_BLOCK_16%val)
#define MACRO_NAME(name) CONCAT(name,_block_16)
#include "_dtfft_kernel_host_select.inc"
#undef MACRO_NAME
        case (HOST_KERNEL_BLOCK_32%val)
#define MACRO_NAME(name) CONCAT(name,_block_32)
#include "_dtfft_kernel_host_select.inc"
#undef MACRO_NAME
        case (HOST_KERNEL_BLOCK_64%val)
#define MACRO_NAME(name) CONCAT(name,_block_64)
#include "_dtfft_kernel_host_select.inc"
#undef MACRO_NAME
        case (HOST_KERNEL_CACHE_OBLIVIOUS%val)
#define MACRO_NAME(name) CONCAT(name,_co)
#include "_dtfft_kernel_host_select.inc"
#undef MACRO_NAME
        case default
            INTERNAL_ERROR("select_kernel: Unknown kernel "//to_str(kernel%val)//" "//to_str(base_storage))
        end select
    end procedure select_kernel
end submodule dtfft_kernel_host_sm
