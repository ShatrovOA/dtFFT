module procedure HOST_KERNEL_NAME(execute)
#ifdef CO_KERNEL
!! Dispatches the configured cache-oblivious permutation, pack, or unpack operation using the kernel's leaf threshold.
    integer(int32) :: threshold
#endif
    INPUT_TYPE, pointer, contiguous :: inbuf(:)
    OUTPUT_TYPE, pointer, contiguous :: outbuf(:)
    integer(int64) :: n

    n = product(int(self%dims, int64))
    call c_f_pointer(in,inbuf,[INPUT_PLANES*n])
    call c_f_pointer(out, outbuf, [OUTPUT_PLANES*n])

#ifdef CO_KERNEL
    threshold = max(1, self%co_threshold)
    select case( self%kernel_type%val )
    case( KERNEL_PERMUTE_FORWARD%val )
        call GET_SUB_NAME(permute_forward_co)(inbuf, outbuf, self%dims, threshold)
    case( KERNEL_PERMUTE_BACKWARD%val )
        call GET_SUB_NAME(permute_backward_co)(inbuf, outbuf, self%dims, threshold)
    case( KERNEL_PERMUTE_BACKWARD_START%val )
        call GET_SUB_NAME(permute_backward_start_co)(inbuf, outbuf, self%dims, threshold)
    case ( KERNEL_PERMUTE_BACKWARD_END%val )
        call GET_SUB_NAME(permute_backward_end_co)(inbuf, outbuf, self%dims, self%neighbor_data, threshold)
    case ( KERNEL_PERMUTE_BACKWARD_END_PIPELINED%val )
        call GET_SUB_NAME(permute_backward_end_pipelined_co)(inbuf, outbuf, self%dims, self%neighbor_data(:, neighbor), threshold)
    case ( KERNEL_UNPACK_FORWARD%val )
        call GET_SUB_NAME(unpack_forward_co)(inbuf, outbuf, self%dims, self%neighbor_data, threshold)
    case ( KERNEL_UNPACK_FORWARD_PIPELINED%val )
        call GET_SUB_NAME(unpack_forward_pipelined_co)(inbuf, outbuf, self%dims, self%neighbor_data(:, neighbor), threshold)
    case ( KERNEL_UNPACK_BACKWARD%val )
        call GET_SUB_NAME(unpack_backward_co)(inbuf, outbuf, self%dims, self%neighbor_data, threshold)
    case ( KERNEL_UNPACK_BACKWARD_PIPELINED%val )
        call GET_SUB_NAME(unpack_backward_pipelined_co)(inbuf, outbuf, self%dims, self%neighbor_data(:, neighbor), threshold)
    case ( KERNEL_PACK_FORWARD%val )
        call GET_SUB_NAME(pack_forward_co)(inbuf, outbuf, self%dims, self%neighbor_data(:, neighbor), threshold)
    case ( KERNEL_PACK_BACKWARD%val )
        call GET_SUB_NAME(pack_backward_co)(inbuf, outbuf, self%dims, self%neighbor_data(:, neighbor), threshold)
    case default
        INTERNAL_ERROR("CO_ROUTINE invalid kernel type")
    endselect
#else

    select case (self%kernel_type%val)
    case (KERNEL_UNPACK%val)
        call HOST_KERNEL_NAME(unpack)(inbuf, outbuf, self%dims, self%neighbor_data)
        return
    case (KERNEL_UNPACK_PIPELINED%val)
        call HOST_KERNEL_NAME(unpack_pipelined)(inbuf, outbuf, self%dims, self%neighbor_data(:, neighbor))
        return
    case (KERNEL_PACK%val)
        call HOST_KERNEL_NAME(pack)(inbuf, outbuf, self%dims, self%neighbor_data)
        return
    case (KERNEL_PACK_PIPELINED%val)
        call HOST_KERNEL_NAME(pack_pipelined)(inbuf, outbuf, self%dims, self%neighbor_data(:, neighbor))
        return
#if !defined(BLOCK_SIZE) && !defined(R2C) && !defined(C2R)
    case (KERNEL_COPY%val)
        call HOST_KERNEL_NAME(copy)(inbuf, outbuf, self%dims, 0_int32, 0_int32)
        return
    case (KERNEL_COPY_PIPELINED%val)
        call HOST_KERNEL_NAME(copy)(inbuf, outbuf, self%neighbor_data(1:3, neighbor), &
            self%neighbor_data(4, neighbor), self%neighbor_data(5, neighbor))
        return
#endif
    end select

    if ( self%access_mode == DTFFT_ACCESS_MODE_WRITE ) then
        select case( self%kernel_type%val )
    case( KERNEL_PERMUTE_FORWARD%val )
            call HOST_KERNEL_NAME(permute_forward_write)(inbuf, outbuf, self%dims)
        case( KERNEL_PERMUTE_BACKWARD%val )
            call HOST_KERNEL_NAME(permute_backward_write)(inbuf, outbuf, self%dims)
        case( KERNEL_PERMUTE_BACKWARD_START%val )
            call HOST_KERNEL_NAME(permute_backward_start_write)(inbuf, outbuf, self%dims)
        case ( KERNEL_PERMUTE_BACKWARD_END%val )
            call HOST_KERNEL_NAME(permute_backward_end_write)(inbuf, outbuf, self%dims, self%neighbor_data)
        case ( KERNEL_PERMUTE_BACKWARD_END_PIPELINED%val )
            call HOST_KERNEL_NAME(permute_backward_end_pipelined_write)(inbuf, outbuf, self%dims, self%neighbor_data(:, neighbor))
        case ( KERNEL_UNPACK_FORWARD%val )
            call HOST_KERNEL_NAME(unpack_forward_write)(inbuf, outbuf, self%dims, self%neighbor_data)
        case ( KERNEL_UNPACK_FORWARD_PIPELINED%val )
            call HOST_KERNEL_NAME(unpack_forward_pipelined_write)(inbuf, outbuf, self%dims, self%neighbor_data(:, neighbor))
        case ( KERNEL_UNPACK_BACKWARD%val )
            call HOST_KERNEL_NAME(unpack_backward_write)(inbuf, outbuf, self%dims, self%neighbor_data)
        case ( KERNEL_UNPACK_BACKWARD_PIPELINED%val )
            call HOST_KERNEL_NAME(unpack_backward_pipelined_write)(inbuf, outbuf, self%dims, self%neighbor_data(:, neighbor))
    case ( KERNEL_PACK_FORWARD%val )
            call HOST_KERNEL_NAME(pack_forward_write)(inbuf, outbuf, self%dims, self%neighbor_data(:, neighbor))
        case ( KERNEL_PACK_BACKWARD%val )
            call HOST_KERNEL_NAME(pack_backward_write)(inbuf, outbuf, self%dims, self%neighbor_data(:, neighbor))
        endselect
    else if ( self%access_mode == DTFFT_ACCESS_MODE_READ ) then
        select case( self%kernel_type%val )
        case( KERNEL_PERMUTE_FORWARD%val )
            call HOST_KERNEL_NAME(permute_forward_read)(inbuf, outbuf, self%dims)
        case( KERNEL_PERMUTE_BACKWARD%val )
            call HOST_KERNEL_NAME(permute_backward_read)(inbuf, outbuf, self%dims)
        case( KERNEL_PERMUTE_BACKWARD_START%val )
            call HOST_KERNEL_NAME(permute_backward_start_read)(inbuf, outbuf, self%dims)
        case ( KERNEL_PERMUTE_BACKWARD_END%val )
            call HOST_KERNEL_NAME(permute_backward_end_read)(inbuf, outbuf, self%dims, self%neighbor_data)
        case ( KERNEL_PERMUTE_BACKWARD_END_PIPELINED%val )
            call HOST_KERNEL_NAME(permute_backward_end_pipelined_read)(inbuf, outbuf, self%dims, self%neighbor_data(:, neighbor))
        case ( KERNEL_UNPACK_FORWARD%val )
            call HOST_KERNEL_NAME(unpack_forward_read)(inbuf, outbuf, self%dims, self%neighbor_data)
        case ( KERNEL_UNPACK_FORWARD_PIPELINED%val )
            call HOST_KERNEL_NAME(unpack_forward_pipelined_read)(inbuf, outbuf, self%dims, self%neighbor_data(:, neighbor))
        case ( KERNEL_UNPACK_BACKWARD%val )
            call HOST_KERNEL_NAME(unpack_backward_read)(inbuf, outbuf, self%dims, self%neighbor_data)
        case ( KERNEL_UNPACK_BACKWARD_PIPELINED%val )
            call HOST_KERNEL_NAME(unpack_backward_pipelined_read)(inbuf, outbuf, self%dims, self%neighbor_data(:, neighbor))
        case ( KERNEL_PACK_FORWARD%val )
            call HOST_KERNEL_NAME(pack_forward_read)(inbuf, outbuf, self%dims, self%neighbor_data(:, neighbor))
        case ( KERNEL_PACK_BACKWARD%val )
            call HOST_KERNEL_NAME(pack_backward_read)(inbuf, outbuf, self%dims, self%neighbor_data(:, neighbor))
        endselect
    else
        INTERNAL_ERROR("basic execute invalid access_mode")
    endif
#endif
end procedure HOST_KERNEL_NAME(execute)
