#include "dtfft_config.h"
module test_kernel_datatype
    use iso_fortran_env, only: int8, int32, int64
    use iso_c_binding, only: c_ptr, c_loc, c_f_pointer, c_null_ptr
    use dtfft_abstract_kernel, only: kernel_type_t, KERNEL_COPY, KERNEL_PERMUTE_FORWARD, KERNEL_PERMUTE_BACKWARD
    use dtfft_abstract_reshape_handle, only: create_args, execute_args
    use dtfft_reshape_handle_datatype, only: reshape_handle_datatype
    use dtfft_pencil
    use dtfft_parameters
    use dtfft_errors, only: DTFFT_SUCCESS
#include "_dtfft_mpi.h"
    implicit none
    private
    public :: compare_datatype
contains
    subroutine compare_datatype(name, operation, dims, src_format, dst_format, base_storage, access_mode, input, gold)
        character(*), intent(in) :: name
        type(kernel_type_t), intent(in) :: operation
        integer(int32), intent(in) :: dims(:)
        type(dtfft_format_t), intent(in) :: src_format, dst_format
        integer(int64), intent(in) :: base_storage
        type(dtfft_access_mode_t), intent(in) :: access_mode
        type(c_ptr), intent(in) :: input, gold
        type(pencil), target :: layouts(2)
        type(reshape_handle_datatype) :: handle
        type(create_args) :: args
        type(execute_args) :: exec
        TYPE_MPI_COMM :: comms(3)
        integer(int8) :: ndims, src_axis, dst_axis
        integer(int32) :: recv_dims(size(dims)), ierr
        integer(int64) :: nbytes, mismatch
        integer(int8), pointer :: gold_bytes(:)
        integer(int8), allocatable, target :: handle_bytes(:)

        if (any(dims == 0)) return
        src_axis = 1
        dst_axis = 1
        select case (operation%val)
        case (KERNEL_COPY%val)
            ! Copy has no transpose mode, so check the handle once.
            if (access_mode /= DTFFT_ACCESS_MODE_WRITE) return
            recv_dims = dims
        case (KERNEL_PERMUTE_FORWARD%val)
            dst_axis = 2
            recv_dims = cshift(dims,1)
        case (KERNEL_PERMUTE_BACKWARD%val)
            src_axis = 2
            recv_dims = cshift(dims,-1)
        case default
            return
        end select
        select case (access_mode%val)
        case (DTFFT_ACCESS_MODE_WRITE%val)
            args%transpose_mode = DTFFT_TRANSPOSE_MODE_PACK
        case (DTFFT_ACCESS_MODE_READ%val)
            args%transpose_mode = DTFFT_TRANSPOSE_MODE_UNPACK
        case default
            return
        end select

        comms = MPI_COMM_SELF
        ndims = int(size(dims),int8)
        call layouts(1)%create(ndims, src_axis, dims, comms, format=src_format)
        call layouts(2)%create(ndims, dst_axis, recv_dims, comms, format=dst_format)
        args%platform = DTFFT_PLATFORM_HOST
        args%backend = DTFFT_BACKEND_MPI_DATATYPE
        args%effort = DTFFT_ESTIMATE
        args%force_effort = .false.
        args%base_storage = base_storage
        select case (base_storage)
        case (FLOAT_STORAGE_SIZE)
            args%base_type = MPI_REAL
        case (COMPLEX_STORAGE_SIZE)
            args%base_type = MPI_COMPLEX
            if (src_format == DTFFT_FORMAT_DEFAULT) args%base_type = MPI_DOUBLE_PRECISION
        case (DOUBLE_COMPLEX_STORAGE_SIZE)
            args%base_type = MPI_DOUBLE_COMPLEX
        end select
        call args%helper%create(args%platform, MPI_COMM_SELF, comms, .false., layouts)
        exec = execute_args(NULL_STREAM, EXEC_BLOCKING, c_null_ptr, c_null_ptr, c_null_ptr)

        nbytes = product(int(dims,int64)) * base_storage
        if (dst_format == DTFFT_FORMAT_REAL) nbytes = nbytes/2
        call c_f_pointer(gold, gold_bytes, [nbytes])
        allocate(handle_bytes(nbytes))
        handle_bytes = not(gold_bytes)
        call handle%create(layouts(1), layouts(2), .false., args)
        if (handle%is_transpose) then
            print *, trim(name), " created datatype mode = ", trim(TRANSPOSE_MODE_NAMES(args%transpose_mode%val))
        else
            print *, trim(name), " created datatype reshape = ", trim(RESHAPE_NAMES(args%helper%reshape_type%val))
        endif
        call handle%execute(input, c_loc(handle_bytes), exec, ierr)
        if (ierr /= DTFFT_SUCCESS) error stop "MPI datatype execution failed: "//name
        do mismatch = 1, nbytes
            if (handle_bytes(mismatch) == gold_bytes(mismatch)) cycle
            print *, trim(name), " first differing byte=", mismatch, " actual=", handle_bytes(mismatch), " gold=", gold_bytes(mismatch)
            error stop "MPI datatype result differs from gold"
        enddo
        print *, trim(name), " MPI datatype matches gold"
        call handle%destroy()
        deallocate(handle_bytes)
        call args%helper%destroy()
        call layouts(1)%destroy()
        call layouts(2)%destroy()
    end subroutine compare_datatype
end module test_kernel_datatype
