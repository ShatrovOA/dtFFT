#ifndef MACRO_NAME
#error "MACRO_NAME not defined"
#endif

module subroutine MACRO_NAME(execute)(self, in, out, neighbor)
!! Executes the configured host kernel on the input and output buffers.
    class(kernel_host),         intent(in)  :: self         !! Kernel configuration and local pencil dimensions.
    type(c_ptr),                intent(in)  :: in           !! Address of the source buffer in host memory.
    type(c_ptr),                intent(in)  :: out          !! Address of the destination buffer in host memory.
    integer(int32),   optional, intent(in)  :: neighbor     !! Column of the neighbor metadata for a single-peer operation.
end subroutine MACRO_NAME(execute)
