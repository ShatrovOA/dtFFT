#ifndef BLOCK_SIZE
#error "BLOCK_SIZE not defined"
#endif


#include "_dtfft_kernel_host_format.inc"
#define HOST_KERNEL_NAME GET_BLOCK_KERNEL_NAME
#include "_dtfft_kernel_host_execute.inc"
#undef HOST_KERNEL_NAME

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_BLOCK_KERNEL_NAME(permute_forward_write)(in, out, dims)
!! Forward permutation of a 2D and 3D arrays
!!
!! Forward permutation is defined as:
!!
!!   out(x,y,z) = in(z,x,y) for 3D arrays
!!
!!   out(x,y)   = in(y,x)   for 2D arrays
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)        !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)       !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)                !! Dimensions of the array
    integer(int32) :: x,y,z,nx,ny,nz,iidx,oidx,xb,yb,zb
    integer(int32) :: nx_ny, ny_nz

    nx = dims(1); ny = dims(2)

    if ( size(dims) == 2 ) then
    !$omp parallel do collapse(2) private(xb,yb,x,y,iidx,oidx)
        do xb = 0, nx - 1, BLOCK_SIZE
            do yb = 0, ny - 1, BLOCK_SIZE
                do x = xb, min(xb + BLOCK_SIZE - 1, nx - 1)
                    do y = yb, min(yb + BLOCK_SIZE - 1, ny - 1)
                        iidx = y * nx + x + 1
                        oidx = x * ny + y + 1
                        STORE_LOCAL(oidx,iidx,y,x,ny,nx)
                    enddo
                enddo
            enddo
        enddo
    !$omp end parallel do
        return
    endif

    nz = dims(3)
    nx_ny = nx * ny
    ny_nz = ny * nz
!$omp parallel do collapse(2) private(xb,zb,yb,x,z,y,iidx,oidx)
    do zb = 0, nz - 1, BLOCK_SIZE
        do xb = 0, nx - 1, BLOCK_SIZE
            do yb = 0, ny - 1, BLOCK_SIZE
                do z = zb, min(zb + BLOCK_SIZE - 1, nz - 1)
                    do x = xb, min(xb + BLOCK_SIZE - 1, nx - 1)
                        do y = yb, min(yb + BLOCK_SIZE - 1, ny - 1)
                            iidx = z * nx_ny + y * nx + x + 1
                            oidx = x * ny_nz + z * ny + y + 1
                            STORE_LOCAL(oidx, iidx, y, x, ny, nx)
                        enddo
                    enddo
                enddo
            enddo
        enddo
    enddo
!$omp end parallel do
end subroutine GET_BLOCK_KERNEL_NAME(permute_forward_write)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_BLOCK_KERNEL_NAME(permute_forward_read)(in, out, dims)
!! Forward permutation of a 2D and 3D arrays
!!
!! Forward permutation is defined as:
!!
!!   out(x,y,z) = in(z,x,y) for 3D arrays
!!
!!   out(x,y)   = in(y,x)   for 2D arrays
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)        !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)       !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)                !! Dimensions of the array
    integer(int32) :: x,y,z,nx,ny,nz,iidx,oidx,xb,yb,zb
    integer(int32) :: nx_ny, ny_nz

    nx = dims(1); ny = dims(2)

    if ( size(dims) == 2 ) then
    !$omp parallel do collapse(2) private(yb,xb,y,x,iidx,oidx)
        do yb = 0, ny - 1, BLOCK_SIZE
            do xb = 0, nx - 1, BLOCK_SIZE
                do y = yb, min(yb + BLOCK_SIZE - 1, ny - 1)
                    do x = xb, min(xb + BLOCK_SIZE - 1, nx - 1)
                        iidx = y * nx + x + 1
                        oidx = x * ny + y + 1
                        STORE_LOCAL(oidx,iidx,y,x,ny,nx)
                    enddo
                enddo
            enddo
        enddo
    !$omp end parallel do
        return
    endif

    nz = dims(3)
    nx_ny = nx * ny
    ny_nz = ny * nz
!$omp parallel do collapse(3) private(zb,yb,xb,z,y,x,iidx,oidx)
    do zb = 0, nz - 1, BLOCK_SIZE
        do yb = 0, ny - 1, BLOCK_SIZE
            do xb = 0, nx - 1, BLOCK_SIZE
                do z = zb, min(zb + BLOCK_SIZE - 1, nz - 1)
                    do y = yb, min(yb + BLOCK_SIZE - 1, ny - 1)
                        do x = xb, min(xb + BLOCK_SIZE - 1, nx - 1)
                            iidx = z * nx_ny + y * nx + x + 1
                            oidx = x * ny_nz + z * ny + y + 1
                            STORE_LOCAL(oidx,iidx,y,x,ny,nx)
                        enddo
                    enddo
                enddo
            enddo
        enddo
    enddo
!$omp end parallel do
end subroutine GET_BLOCK_KERNEL_NAME(permute_forward_read)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_BLOCK_KERNEL_NAME(permute_backward_write)(in, out, dims)
!! Backward permutation of a 2D and 3D arrays
!!
!! Backward permutation is defined as:
!!
!!   out(x,y,z) = in(y,z,x) for 3D arrays
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)        !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)       !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)                !! Dimensions of the array
    integer(int32) :: x,y,z,nx,ny,nz,iidx,oidx,xb,yb,zb
    integer(int32) :: nx_ny, nz_nx

    nx = dims(1); ny = dims(2); nz = dims(3)
    nx_ny = nx * ny
    nz_nx = nz * nx
!$omp parallel do collapse(3) private(yb,xb,zb,y,x,z,iidx,oidx)
    do yb = 0, ny - 1, BLOCK_SIZE
        do xb = 0, nx - 1, BLOCK_SIZE
            do zb = 0, nz - 1, BLOCK_SIZE
                do y = yb, min(yb + BLOCK_SIZE - 1, ny - 1)
                    do x = xb, min(xb + BLOCK_SIZE - 1, nx - 1)
                        do z = zb, min(zb + BLOCK_SIZE - 1, nz - 1)
                            iidx = z * nx_ny + y * nx + x + 1
                            oidx = y * nz_nx + x * nz + z + 1
                            STORE_LOCAL(oidx,iidx,z,x,nz,nx)
                        enddo
                    enddo
                enddo
            enddo
        enddo
    enddo
!$omp end parallel do
end subroutine GET_BLOCK_KERNEL_NAME(permute_backward_write)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_BLOCK_KERNEL_NAME(permute_backward_read)(in, out, dims)
!! Backward permutation of a 2D and 3D arrays
!!
!! Backward permutation is defined as:
!!
!!   out(x,y,z) = in(y,z,x) for 3D arrays
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)        !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)       !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)                !! Dimensions of the array
    integer(int32) :: x,y,z,nx,ny,nz,iidx,oidx,xb,yb,zb
    integer(int32) :: nx_ny, nz_nx

    nx = dims(1); ny = dims(2); nz = dims(3)
    nx_ny = nx * ny
    nz_nx = nz * nx
!$omp parallel do collapse(3) private(zb,yb,xb,z,y,x,iidx,oidx)
    do zb = 0, nz - 1, BLOCK_SIZE
        do yb = 0, ny - 1, BLOCK_SIZE
            do xb = 0, nx - 1, BLOCK_SIZE
                do z = zb, min(zb + BLOCK_SIZE - 1, nz - 1)
                    do y = yb, min(yb + BLOCK_SIZE - 1, ny - 1)
                        do x = xb, min(xb + BLOCK_SIZE - 1, nx - 1)
                            iidx = z * nx_ny + y * nx + x + 1
                            oidx = y * nz_nx + x * nz + z + 1
                            STORE_LOCAL(oidx,iidx,z,x,nz,nx)
                        enddo
                    enddo
                enddo
            enddo
        enddo
    enddo
!$omp end parallel do
end subroutine GET_BLOCK_KERNEL_NAME(permute_backward_read)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_BLOCK_KERNEL_NAME(permute_backward_start_write)(in, out, dims)
!! Backward permutation start of a 3D array
!!
!! Backward permutation start is defined as:
!!
!!   out(x,y,z) = in(z,y,x) for 3D arrays
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)        !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)       !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)                !! Dimensions of the array
    integer(int32) :: x,y,z,nx,ny,nz,iidx,oidx,xb,yb,zb
    integer(int32) :: nx_ny, nz_ny


    nx = dims(1); ny = dims(2); nz = dims(3)
    nx_ny = nx * ny
    nz_ny = nz * ny
!$omp parallel do collapse(3) private(xb,yb,zb,x,y,z,iidx,oidx)
    do xb = 0, nx - 1, BLOCK_SIZE
        do yb = 0, ny - 1, BLOCK_SIZE
            do zb = 0, nz - 1, BLOCK_SIZE
                do x = xb, min(xb + BLOCK_SIZE - 1, nx - 1)
                    do y = yb, min(yb + BLOCK_SIZE - 1, ny - 1)
                        do z = zb, min(zb + BLOCK_SIZE - 1, nz - 1)
                            iidx = z * nx_ny + y * nx + x + 1
                            oidx = x * nz_ny + y * nz + z + 1
                            STORE_LOCAL(oidx,iidx,z,x,nz,nx)
                        enddo
                    enddo
                enddo
            enddo
        enddo
    enddo
!$omp end parallel do
end subroutine GET_BLOCK_KERNEL_NAME(permute_backward_start_write)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_BLOCK_KERNEL_NAME(permute_backward_start_read)(in, out, dims)
!! Backward permutation start of a 3D array
!!
!! Backward permutation start is defined as:
!!
!!   out(x,y,z) = in(z,y,x) for 3D arrays
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)        !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)       !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)                !! Dimensions of the array
    integer(int32) :: x,y,z,nx,ny,nz,iidx,oidx,xb,yb,zb
    integer(int32) :: nx_ny, nz_ny


    nx = dims(1); ny = dims(2); nz = dims(3)
    nx_ny = nx * ny
    nz_ny = nz * ny
!$omp parallel do collapse(3) private(zb,yb,xb,z,y,x,iidx,oidx)
    do zb = 0, nz - 1, BLOCK_SIZE
        do yb = 0, ny - 1, BLOCK_SIZE
            do xb = 0, nx - 1, BLOCK_SIZE
                do z = zb, min(zb + BLOCK_SIZE - 1, nz - 1)
                    do y = yb, min(yb + BLOCK_SIZE - 1, ny - 1)
                        do x = xb, min(xb + BLOCK_SIZE - 1, nx - 1)
                            iidx = z * nx_ny + y * nx + x + 1
                            oidx = x * nz_ny + y * nz + z + 1
                            STORE_LOCAL(oidx,iidx,z,x,nz,nx)
                        enddo
                    enddo
                enddo
            enddo
        enddo
    enddo
!$omp end parallel do
end subroutine GET_BLOCK_KERNEL_NAME(permute_backward_start_read)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_BLOCK_KERNEL_NAME(permute_backward_end_pipelined_write)(in, out, dims, locals)
!! Backward permutation end of a 3D array for a single neighbor
!!
!! Backward permutation end is defined as:
!!
!!   out(x,y,z) = in(x,z,y) for 3D arrays
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)        !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)       !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)                !! Dimensions of the array
    integer(int32), intent(in)    :: locals(BUFFER_SPEC)    !! Neighbor data
    integer(int32) :: x,y,z,nx,ny,nz,nxx,nyy,nzz,iidx,oidx,din,dout,yb,zb
    integer(int32) :: nx_ny, nzz_nxx

    integer(int32) :: message_pitch
    DECLARE_PLANE_GAPS
    nx = dims(1); ny = dims(2); nz = dims(3)
    nxx = locals(1); nyy = locals(2); nzz = locals(3)
    UNPACK_LAYOUT(locals(1))
    nx_ny = nx * ny
    nzz_nxx = nzz * message_pitch

!$omp parallel do collapse(2) private(zb,yb,z,y,x,iidx,oidx)
    do zb = 0, nzz - 1, BLOCK_SIZE
        do yb = 0, nyy - 1, BLOCK_SIZE
            do z = zb, min(zb + BLOCK_SIZE - 1, nzz - 1)
                do y = yb, min(yb + BLOCK_SIZE - 1, nyy - 1)
                    iidx = din + y * nzz_nxx + z * message_pitch + 1
                    oidx = dout + y * nx + z * nx_ny + 1
                    do x = 0, nxx - 1
                        STORE(oidx + x,iidx + x)
                    enddo
                enddo
            enddo
        enddo
    enddo
!$omp end parallel do
end subroutine GET_BLOCK_KERNEL_NAME(permute_backward_end_pipelined_write)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_BLOCK_KERNEL_NAME(permute_backward_end_write)(in, out, dims, locals)
!! Backward permutation end of a 3D array for all neighbors
!!
!! Backward permutation end is defined as:
!!
!!   out(z,x,y) = in(z,y,x) for 3D arrays
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)    !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)   !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)            !! Dimensions of the array
    integer(int32), intent(in)    :: locals(:,:)        !! Neighbor data
    integer(int32)  :: neighbor                         !! Neighbor index

    do neighbor = 1, size(locals, dim=2)
        call GET_BLOCK_KERNEL_NAME(permute_backward_end_pipelined_write)(in, out, dims, locals(:, neighbor))
    enddo
end subroutine GET_BLOCK_KERNEL_NAME(permute_backward_end_write)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_BLOCK_KERNEL_NAME(permute_backward_end_pipelined_read)(in, out, dims, locals)
!! Backward permutation end of a 3D array for a single neighbor
!!
!! Backward permutation end is defined as:
!!
!!   out(x,y,z) = in(x,z,y) for 3D arrays
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)        !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)       !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)                !! Dimensions of the array
    integer(int32), intent(in)    :: locals(BUFFER_SPEC)    !! Neighbor data
    integer(int32) :: x,y,z,nx,ny,nz,nxx,nyy,nzz,iidx,oidx,din,dout,yb,zb
    integer(int32) :: nx_ny, nzz_nxx

    integer(int32) :: message_pitch
    DECLARE_PLANE_GAPS
    nx = dims(1); ny = dims(2); nz = dims(3)
    nxx = locals(1); nyy = locals(2); nzz = locals(3)
    UNPACK_LAYOUT(locals(1))
    nx_ny = nx * ny
    nzz_nxx = nzz * message_pitch

!$omp parallel do collapse(2) private(yb,zb,y,z,x,iidx,oidx)
    do yb = 0, nyy - 1, BLOCK_SIZE
        do zb = 0, nzz - 1, BLOCK_SIZE
            do y = yb, min(yb + BLOCK_SIZE - 1, nyy - 1)
                do z = zb, min(zb + BLOCK_SIZE - 1, nzz - 1)
                    iidx = din + y * nzz_nxx + z * message_pitch + 1
                    oidx = dout + y * nx + z * nx_ny + 1
                    do x = 0, nxx - 1
                        STORE(oidx + x,iidx + x)
                    enddo
                enddo
            enddo
        enddo
    enddo
!$omp end parallel do
end subroutine GET_BLOCK_KERNEL_NAME(permute_backward_end_pipelined_read)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_BLOCK_KERNEL_NAME(permute_backward_end_read)(in, out, dims, locals)
!! Backward permutation end of a 3D array for all neighbors
!!
!! Backward permutation end is defined as:
!!
!!   out(z,x,y) = in(z,y,x) for 3D arrays
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)    !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)   !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)            !! Dimensions of the array
    integer(int32), intent(in)    :: locals(:,:)        !! Neighbor data
    integer(int32)  :: neighbor                         !! Neighbor index

    do neighbor = 1, size(locals, dim=2)
        call GET_BLOCK_KERNEL_NAME(permute_backward_end_pipelined_read)(in, out, dims, locals(:, neighbor))
    enddo
end subroutine GET_BLOCK_KERNEL_NAME(permute_backward_end_read)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_BLOCK_KERNEL_NAME(unpack_pipelined)(in, out, dims, locals)
!! Unpacks part of contiguous buffer recieved from a single rank.
!!
!! For 3D arrays:
!!
!!  out(x + in_displacement, y, z) = in(out_displacement + z * nxx * nyy + y * nxx + x)
!!
!! where `out` buffer x,y,z are full slab indices, while `in` buffer x,y,z are indices that were sent from neighbor rank.
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)        !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)       !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)                !! Dimensions of the array
    integer(int32), intent(in)    :: locals(BUFFER_SPEC)    !! Neighbor data
    integer(int32) :: x,y,z,nx,ny, nxx,nyy,nzz,iidx,oidx,din,dout,yb,zb
    integer(int32) :: nx_ny, nxx_nyy

    integer(int32) :: message_pitch
    DECLARE_PLANE_GAPS
    nx = dims(1); ny = dims(2)
    nxx = locals(1); nyy = locals(2)
    UNPACK_LAYOUT(locals(1))

    if ( size(dims) == 2 ) then
    !$omp parallel do private(y,x,iidx,oidx)
        do y = 0, nyy - 1
            iidx = din  + y * message_pitch + 1
            oidx = dout + y * nx  + 1
        !$omp simd
            do x = 0, nxx - 1
                STORE(oidx + x,iidx + x)
            enddo
        !$omp end simd
        enddo
    !$omp end parallel do
        return
    endif
    nzz = locals(3)
    nx_ny = nx * ny
    nxx_nyy = message_pitch * nyy
!$omp parallel do collapse(2) private(zb,yb,z,y,x,iidx,oidx)
    do zb = 0, nzz - 1, BLOCK_SIZE
        do yb = 0, nyy - 1, BLOCK_SIZE
            do z = zb, min(zb + BLOCK_SIZE - 1, nzz - 1)
                do y = yb, min(yb + BLOCK_SIZE - 1, nyy - 1)
                    iidx = din  + z * nxx_nyy + y * message_pitch + 1
                    oidx = dout + z * nx_ny   + y * nx  + 1
                !$omp simd
                    do x = 0, nxx - 1
                        STORE(oidx + x,iidx + x)
                    enddo
                !$omp end simd
                enddo
            enddo
        enddo
    enddo
!$omp end parallel do
end subroutine GET_BLOCK_KERNEL_NAME(unpack_pipelined)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_BLOCK_KERNEL_NAME(unpack)(in, out, dims, locals)
!! Unpacks part of contiguous buffer recieved from all ranks.
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)    !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)   !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)            !! Dimensions of the array
    integer(int32), intent(in)    :: locals(:,:)        !! Neighbor data
    integer(int32)  :: neighbor                         !! Neighbor index

    do neighbor = 1, size(locals, dim=2)
        call GET_BLOCK_KERNEL_NAME(unpack_pipelined)(in, out, dims, locals(:, neighbor))
    enddo
end subroutine GET_BLOCK_KERNEL_NAME(unpack)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_BLOCK_KERNEL_NAME(pack_pipelined)(in, out, dims, locals)
!! Pack part `in` buffer into contiguous buffer in order to send to a single rank, BUFFER_TYPE version.
!!
!! For 3D arrays:
!!
!!  out(out_displacement + z * nxx * nyy + y * nxx + x) = in(x + in_displacement, y, z)
!!
!! where `in` buffer x,y,z are full slab indices, while `out` buffer x,y,z are indices that are to be send to neighbor rank.
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)            !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)           !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)                    !! Dimensions of the array
    integer(int32), intent(in)    :: locals(BUFFER_SPEC)        !! Neighbor data
    integer(int32) :: yb,zb,x,y,z,nx,ny, nxx,nyy,nzz,iidx,oidx,din,dout
    integer(int32) :: nx_ny, nxx_nyy

    integer(int32) :: message_pitch
    DECLARE_PLANE_GAPS
    nx = dims(1); ny = dims(2)
    nxx = locals(1); nyy = locals(2)
    PACK_LAYOUT(locals(1))

    if ( size(dims) == 2 ) then
    !$omp parallel do private(y,x,iidx,oidx)
        do y = 0, nyy - 1
            iidx = din + y * nx + 1
            oidx = dout + y * message_pitch + 1
        !$omp simd
            do x = 0, nxx - 1
                STORE(oidx + x,iidx + x)
            enddo
        !$omp end simd
        enddo
    !$omp end parallel do
        return
    endif

    nzz = locals(3)
    nx_ny = nx * ny
    nxx_nyy = message_pitch * nyy
!$omp parallel do collapse(2) private(zb,yb,z,y,x,iidx,oidx)
    do zb = 0, nzz - 1, BLOCK_SIZE
        do yb = 0, nyy - 1, BLOCK_SIZE
            do z = zb, min(zb + BLOCK_SIZE - 1, nzz - 1)
                do y = yb, min(yb + BLOCK_SIZE - 1, nyy - 1)
                    iidx = din + z * nx_ny + y * nx + 1
                    oidx = dout + z * nxx_nyy + y * message_pitch + 1
                !$omp simd
                    do x = 0, nxx - 1
                        STORE(oidx + x,iidx + x)
                    enddo
                !$omp end simd
                enddo
            enddo
        enddo
    enddo
!$omp end parallel do
end subroutine GET_BLOCK_KERNEL_NAME(pack_pipelined)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_BLOCK_KERNEL_NAME(pack)(in, out, dims, locals)
!! Packs data into contiguous buffer ready to send to all ranks, BUFFER_TYPE version.
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)    !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)   !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)            !! Dimensions of the array
    integer(int32), intent(in)    :: locals(:,:)        !! Neighbor data
    integer(int32)  :: neighbor                         !! Neighbor index

    do neighbor = 1, size(locals, dim=2)
        call GET_BLOCK_KERNEL_NAME(pack_pipelined)(in, out, dims, locals(:, neighbor))
    enddo
end subroutine GET_BLOCK_KERNEL_NAME(pack)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_BLOCK_KERNEL_NAME(unpack_forward_pipelined_write)(in, out, dims, locals)
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)            !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)           !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)                    !! Dimensions of the array
    integer(int32), intent(in)    :: locals(BUFFER_SPEC)        !! Neighbor data
    integer(int32) :: x,y,z,nx,ny,nz,nxx,nyy,nzz,iidx,oidx,din,dout
    integer(int32) :: ny_nx,nzz_nxx,xb,yb,zb

    integer(int32) :: message_pitch
    DECLARE_PLANE_GAPS
    nx = dims(1); ny = dims(2)
    nxx = locals(1); nyy = locals(2)
    UNPACK_LAYOUT(locals(size(dims)))

    if ( size(dims) == 2 ) then
    !$omp parallel do collapse(2) private(yb,xb,y,x,iidx,oidx)
        do yb = 0, nyy - 1, BLOCK_SIZE
            do xb = 0, nxx - 1, BLOCK_SIZE
                do y = yb, min(yb + BLOCK_SIZE - 1, nyy - 1)
                    do x = xb, min(xb + BLOCK_SIZE - 1, nxx - 1)
                        iidx = din + x * message_pitch + y + 1
                        oidx = dout + y * nx + x + 1
                        STORE(oidx,iidx)
                    enddo
                enddo
            enddo
        enddo
    !$omp end parallel do
        return
    endif

    nz = dims(3)
    nzz = locals(3)
    nzz_nxx = message_pitch * nxx
    ny_nx = ny * nx

!$omp parallel do collapse(3) private(zb,yb,xb,z,y,x,iidx,oidx)
    do yb = 0, nyy - 1, BLOCK_SIZE
        do zb = 0, nzz - 1, BLOCK_SIZE
            do xb = 0, nxx - 1, BLOCK_SIZE
                do y = yb, min(yb + BLOCK_SIZE - 1, nyy - 1)
                    do z = zb, min(zb + BLOCK_SIZE - 1, nzz - 1)
                        do x = xb, min(xb + BLOCK_SIZE - 1, nxx - 1)
                            iidx = din + z + 1 + y * nzz_nxx + x * message_pitch
                            oidx = dout + z * ny_nx + 1 + y * nx + x
                            STORE(oidx,iidx)
                        enddo
                    enddo
                enddo
            enddo
        enddo
    enddo
!$omp end parallel do
end subroutine GET_BLOCK_KERNEL_NAME(unpack_forward_pipelined_write)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_BLOCK_KERNEL_NAME(unpack_forward_pipelined_read)(in, out, dims, locals)
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)            !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)           !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)                    !! Dimensions of the array
    integer(int32), intent(in)    :: locals(BUFFER_SPEC)        !! Neighbor data
    integer(int32) :: x,y,z,nx,ny,nz,nxx,nyy,nzz,iidx,oidx,din,dout
    integer(int32) :: nx_ny,nxx_nzz,xb,yb,zb

    integer(int32) :: message_pitch
    DECLARE_PLANE_GAPS
    nx = dims(1); ny = dims(2)
    nxx = locals(1); nyy = locals(2)
    UNPACK_LAYOUT(locals(size(dims)))

    if ( size(dims) == 2 ) then
    !$omp parallel do collapse(2) private(xb,yb,x,y,iidx,oidx)
        do xb = 0, nxx - 1, BLOCK_SIZE
            do yb = 0, nyy - 1, BLOCK_SIZE
                do x = xb, min(xb + BLOCK_SIZE - 1, nxx - 1)
                    do y = yb, min(yb + BLOCK_SIZE - 1, nyy - 1)
                        iidx = din + x * message_pitch + y + 1
                        oidx = dout + y * nx + x + 1
                        STORE(oidx,iidx)
                    enddo
                enddo
            enddo
        enddo
    !$omp end parallel do
        return
    endif

    nz = dims(3)
    nzz = locals(3)
    nxx_nzz = nxx * message_pitch
    nx_ny = nx * ny

!$omp parallel do collapse(3) private(yb,xb,zb,y,x,z,iidx,oidx)
    do yb = 0, nyy - 1, BLOCK_SIZE
        do xb = 0, nxx - 1, BLOCK_SIZE
            do zb = 0, nzz - 1, BLOCK_SIZE
                do y = yb, min(yb + BLOCK_SIZE - 1, nyy - 1)
                    do x = xb, min(xb + BLOCK_SIZE - 1, nxx - 1)
                        do z = zb, min(zb + BLOCK_SIZE - 1, nzz - 1)
                            iidx = din + 1 + y * nxx_nzz + x * message_pitch + z
                            oidx = dout + 1 + y * nx + x + z * nx_ny
                            STORE(oidx,iidx)
                        enddo
                    enddo
                enddo
            enddo
        enddo
    enddo
!$omp end parallel do
end subroutine GET_BLOCK_KERNEL_NAME(unpack_forward_pipelined_read)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_BLOCK_KERNEL_NAME(unpack_forward_write)(in, out, dims, locals)
!! Unpacks pack of contiguous buffer recieved from all ranks, BUFFER_TYPE version.
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)    !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)   !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)            !! Dimensions of the array
    integer(int32), intent(in)    :: locals(:,:)        !! Neighbor data
    integer(int32)  :: neighbor                         !! Neighbor index

    do neighbor = 1, size(locals, dim=2)
        call GET_BLOCK_KERNEL_NAME(unpack_forward_pipelined_write)(in, out, dims, locals(:, neighbor))
    enddo
end subroutine GET_BLOCK_KERNEL_NAME(unpack_forward_write)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_BLOCK_KERNEL_NAME(unpack_forward_read)(in, out, dims, locals)
!! Unpacks pack of contiguous buffer recieved from all ranks, BUFFER_TYPE version.
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)    !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)   !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)            !! Dimensions of the array
    integer(int32), intent(in)    :: locals(:,:)        !! Neighbor data
    integer(int32)  :: neighbor                         !! Neighbor index

    do neighbor = 1, size(locals, dim=2)
        call GET_BLOCK_KERNEL_NAME(unpack_forward_pipelined_read)(in, out, dims, locals(:, neighbor))
    enddo
end subroutine GET_BLOCK_KERNEL_NAME(unpack_forward_read)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_BLOCK_KERNEL_NAME(unpack_backward_pipelined_write)(in, out, dims, locals)
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)            !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)           !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)                    !! Dimensions of the array
    integer(int32), intent(in)    :: locals(BUFFER_SPEC)        !! Neighbor data
    integer(int32) :: x,y,z,nx,ny,nz,nxx,nyy,nzz,iidx,oidx,din,dout
    integer(int32) :: ny_nx, nzz_nyy,xb,yb,zb

    integer(int32) :: message_pitch
    DECLARE_PLANE_GAPS
    nx = dims(1); ny = dims(2); nz = dims(3)
    nxx = locals(1); nyy = locals(2); nzz = locals(3)
    UNPACK_LAYOUT(locals(2))

    nzz_nyy = nzz * message_pitch
    ny_nx = ny * nx

!$omp parallel do collapse(3) private(zb,yb,xb,z,y,x,iidx,oidx)
    do zb = 0, nzz - 1, BLOCK_SIZE
        do yb = 0, nyy - 1, BLOCK_SIZE
            do xb = 0, nxx - 1, BLOCK_SIZE
                do z = zb, min(zb + BLOCK_SIZE - 1, nzz - 1)
                    do y = yb, min(yb + BLOCK_SIZE - 1, nyy - 1)
                        do x = xb, min(xb + BLOCK_SIZE - 1, nxx - 1)
                            iidx = din + 1 + z * message_pitch + y + x * nzz_nyy
                            oidx = dout + 1 + z * ny_nx + y * nx + x
                            STORE(oidx,iidx)
                        enddo
                    enddo
                enddo
            enddo
        enddo
    enddo
!$omp end parallel do
end subroutine GET_BLOCK_KERNEL_NAME(unpack_backward_pipelined_write)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_BLOCK_KERNEL_NAME(unpack_backward_pipelined_read)(in, out, dims, locals)
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)            !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)           !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)                    !! Dimensions of the array
    integer(int32), intent(in)    :: locals(BUFFER_SPEC)        !! Neighbor data
    integer(int32) :: x,y,z,nx,ny,nz,nxx,nyy,nzz,iidx,oidx,din,dout
    integer(int32) :: nx_ny, nzz_nyy,xb,yb,zb

    integer(int32) :: message_pitch
    DECLARE_PLANE_GAPS
    nx = dims(1); ny = dims(2); nz = dims(3)
    nxx = locals(1); nyy = locals(2); nzz = locals(3)
    UNPACK_LAYOUT(locals(2))
    nzz_nyy = nzz * message_pitch
    nx_ny = nx * ny

!$omp parallel do collapse(3) private(xb,zb,yb,x,z,y,iidx,oidx)
    do xb = 0, nxx - 1, BLOCK_SIZE
        do zb = 0, nzz - 1, BLOCK_SIZE
            do yb = 0, nyy - 1, BLOCK_SIZE
                do x = xb, min(xb + BLOCK_SIZE - 1, nxx - 1)
                    do z = zb, min(zb + BLOCK_SIZE - 1, nzz - 1)
                        do y = yb, min(yb + BLOCK_SIZE - 1, nyy - 1)
                            iidx = din + 1 + x * nzz_nyy + z * message_pitch + y
                            oidx = dout + 1 + x + z * nx_ny + y * nx
                            STORE(oidx,iidx)
                        enddo
                    enddo
                enddo
            enddo
        enddo
    enddo
!$omp end parallel do
end subroutine GET_BLOCK_KERNEL_NAME(unpack_backward_pipelined_read)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_BLOCK_KERNEL_NAME(unpack_backward_write)(in, out, dims, locals)
!! Unpacks pack of contiguous buffer recieved from all ranks, BUFFER_TYPE version.
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)    !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)   !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)            !! Dimensions of the array
    integer(int32), intent(in)    :: locals(:,:)        !! Neighbor data
    integer(int32)  :: neighbor                         !! Neighbor index

    do neighbor = 1, size(locals, dim=2)
        call GET_BLOCK_KERNEL_NAME(unpack_backward_pipelined_write)(in, out, dims, locals(:, neighbor))
    enddo
end subroutine GET_BLOCK_KERNEL_NAME(unpack_backward_write)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_BLOCK_KERNEL_NAME(unpack_backward_read)(in, out, dims, locals)
!! Unpacks pack of contiguous buffer recieved from all ranks, BUFFER_TYPE version.
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)    !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)   !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)            !! Dimensions of the array
    integer(int32), intent(in)    :: locals(:,:)        !! Neighbor data
    integer(int32)  :: neighbor                         !! Neighbor index

    do neighbor = 1, size(locals, dim=2)
        call GET_BLOCK_KERNEL_NAME(unpack_backward_pipelined_read)(in, out, dims, locals(:, neighbor))
    enddo
end subroutine GET_BLOCK_KERNEL_NAME(unpack_backward_read)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_BLOCK_KERNEL_NAME(pack_forward_write)(in, out, dims, locals)
!! Forward permutation of a 2D and 3D arrays, contiguous writing, BUFFER_TYPE version
!!
!! Forward permutation is defined as:
!!
!!   out(x,y,z) = in(z,x,y) for 3D arrays
!!
!!   out(x,y)   = in(y,x)   for 2D arrays
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)        !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)       !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)                !! Dimensions of the array
    integer(int32), intent(in)    :: locals(BUFFER_SPEC)    !! Neighbor data
    integer(int32) :: x,y,z,nx,ny,nz,iidx,oidx,din,dout,nxx,nyy,nzz
    integer(int32) :: nx_ny, nyy_nzz,xb,yb,zb

    integer(int32) :: message_pitch
    DECLARE_PLANE_GAPS
    if (any(locals(1:3) == 0)) return

    nx = dims(1); ny = dims(2)
    nxx = locals(1); nyy = locals(2)
    PACK_LAYOUT(locals(2))

    if ( size(dims) == 2 ) then
    !$omp parallel do collapse(2) private(xb,yb,x,y,iidx,oidx)
        do xb = 0, nxx - 1, BLOCK_SIZE
            do yb = 0, nyy - 1, BLOCK_SIZE
                do x = xb, min(xb + BLOCK_SIZE - 1, nxx - 1)
                    do y = yb, min(yb + BLOCK_SIZE - 1, nyy - 1)
                        iidx = din + y * nx + x + 1
                        oidx = dout + x * message_pitch + y + 1
                        STORE(oidx,iidx)
                    enddo
                enddo
            enddo
        enddo
    !$omp end parallel do
        return
    endif

    nz = dims(3)
    nzz = locals(3)
    nx_ny = nx * ny
    nyy_nzz = message_pitch * nzz
!$omp parallel do collapse(3) private(xb,zb,yb,x,z,y,iidx,oidx)
    do xb = 0, nxx - 1, BLOCK_SIZE
        do zb = 0, nzz - 1, BLOCK_SIZE
            do yb = 0, nyy - 1, BLOCK_SIZE
                do x = xb, min(xb + BLOCK_SIZE - 1, nxx - 1)
                    do z = zb, min(zb + BLOCK_SIZE - 1, nzz - 1)
                        do y = yb, min(yb + BLOCK_SIZE - 1, nyy - 1)
                            iidx = din + z * nx_ny + 1 + x + y * nx
                            oidx = dout + x * nyy_nzz + 1 + z * message_pitch + y
                            STORE(oidx,iidx)
                        enddo
                    enddo
                enddo
            enddo
        enddo
    enddo
!$omp end parallel do
end subroutine GET_BLOCK_KERNEL_NAME(pack_forward_write)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_BLOCK_KERNEL_NAME(pack_forward_read)(in, out, dims, locals)
!! Forward permutation of a 2D and 3D arrays, contiguous reading, BUFFER_TYPE version
!!
!! Forward permutation is defined as:
!!
!!   out(x,y,z) = in(z,x,y) for 3D arrays
!!
!!   out(x,y)   = in(y,x)   for 2D arrays
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)        !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)       !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)                !! Dimensions of the array
    integer(int32), intent(in)    :: locals(BUFFER_SPEC)    !! Neighbor data
    integer(int32) :: x,y,z,nx,ny,nz,iidx,oidx,din,dout,nxx,nyy,nzz
    integer(int32) :: nx_ny, nyy_nzz,xb,yb,zb

    integer(int32) :: message_pitch
    DECLARE_PLANE_GAPS
    if (any(locals(1:3) == 0)) return

    nx = dims(1); ny = dims(2)
    nxx = locals(1); nyy = locals(2)
    PACK_LAYOUT(locals(2))
    if ( size(dims) == 2 ) then
    !$omp parallel do collapse(2) private(yb,xb,y,x,iidx,oidx)
        do yb = 0, nyy - 1, BLOCK_SIZE
            do xb = 0, nxx - 1, BLOCK_SIZE
                do y = yb, min(yb + BLOCK_SIZE - 1, nyy - 1)
                    do x = xb, min(xb + BLOCK_SIZE - 1, nxx - 1)
                        iidx = din + y * nx + x + 1
                        oidx = dout + x * message_pitch + y + 1
                        STORE(oidx,iidx)
                    enddo
                enddo
            enddo
        enddo
    !$omp end parallel do
        return
    endif

    nz = dims(3)
    nzz = locals(3)
    nx_ny = nx * ny
    nyy_nzz = message_pitch * nzz
!$omp parallel do collapse(3) private(zb,yb,xb,z,y,x,iidx,oidx)
    do zb = 0, nzz - 1, BLOCK_SIZE
        do yb = 0, nyy - 1, BLOCK_SIZE
            do xb = 0, nxx - 1, BLOCK_SIZE
                do z = zb, min(zb + BLOCK_SIZE - 1, nzz - 1)
                    do y = yb, min(yb + BLOCK_SIZE - 1, nyy - 1)
                        do x = xb, min(xb + BLOCK_SIZE - 1, nxx - 1)
                            iidx = din + z * nx_ny + 1 + y * nx + x
                            oidx = dout + z * message_pitch + 1 + x * nyy_nzz + y
                            STORE(oidx,iidx)
                        enddo
                    enddo
                enddo
            enddo
        enddo
    enddo
!$omp end parallel do
end subroutine GET_BLOCK_KERNEL_NAME(pack_forward_read)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_BLOCK_KERNEL_NAME(pack_backward_write)(in, out, dims, locals)
!! Backward permutation of a 2D and 3D arrays, contiguous writing, BUFFER_TYPE version
!!
!! Backward permutation is defined as:
!!
!!   out(x,y,z) = in(y,z,x) for 3D arrays
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)        !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)       !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)                !! Dimensions of the array
    integer(int32), intent(in)    :: locals(BUFFER_SPEC)    !! Neighbor data
    integer(int32) :: x,y,z,nx,ny,nz,iidx,oidx,din,dout,nxx,nyy,nzz
    integer(int32) :: nx_ny, nzz_nxx,xb,yb,zb

    integer(int32) :: message_pitch
    DECLARE_PLANE_GAPS
    if (any(locals(1:3) == 0)) return

    nx = dims(1); ny = dims(2); nz = dims(3)
    nxx = locals(1); nyy = locals(2); nzz = locals(3)
    PACK_LAYOUT(locals(3))
    nx_ny = nx * ny
    nzz_nxx = message_pitch * nxx

!$omp parallel do collapse(3) private(yb,xb,zb,y,x,z,iidx,oidx)
    do yb = 0, nyy - 1, BLOCK_SIZE
        do xb = 0, nxx - 1, BLOCK_SIZE
            do zb = 0, nzz - 1, BLOCK_SIZE
                do y = yb, min(yb + BLOCK_SIZE - 1, nyy - 1)
                    do x = xb, min(xb + BLOCK_SIZE - 1, nxx - 1)
                        do z = zb, min(zb + BLOCK_SIZE - 1, nzz - 1)
                            iidx = din + y * nx + 1 + x + z * nx_ny
                            oidx = dout + y * nzz_nxx + 1 + x * message_pitch + z
                            STORE(oidx,iidx)
                        enddo
                    enddo
                enddo
            enddo
        enddo
    enddo
!$omp end parallel do
end subroutine GET_BLOCK_KERNEL_NAME(pack_backward_write)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_BLOCK_KERNEL_NAME(pack_backward_read)(in, out, dims, locals)
!! Backward permutation of a 2D and 3D arrays, contiguous reading, BUFFER_TYPE version
!!
!! Backward permutation is defined as:
!!
!!   out(x,y,z) = in(y,z,x) for 3D arrays
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)        !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)       !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)                !! Dimensions of the array
    integer(int32), intent(in)    :: locals(BUFFER_SPEC)    !! Neighbor data
    integer(int32) :: x,y,z,nx,ny,nz,iidx,oidx,din,dout,nxx,nyy,nzz
    integer(int32) :: nx_ny, nzz_nxx,xb,yb,zb

    integer(int32) :: message_pitch
    DECLARE_PLANE_GAPS
    if (any(locals(1:3) == 0)) return

    nx = dims(1); ny = dims(2); nz = dims(3)
    nxx = locals(1); nyy = locals(2); nzz = locals(3)
    PACK_LAYOUT(locals(3))
    nx_ny = nx * ny
    nzz_nxx = message_pitch * nxx
!$omp parallel do collapse(3) private(zb,yb,xb,z,y,x,iidx,oidx)
    do zb = 0, nzz - 1, BLOCK_SIZE
        do yb = 0, nyy - 1, BLOCK_SIZE
            do xb = 0, nxx - 1, BLOCK_SIZE
                do z = zb, min(zb + BLOCK_SIZE - 1, nzz - 1)
                    do y = yb, min(yb + BLOCK_SIZE - 1, nyy - 1)
                        do x = xb, min(xb + BLOCK_SIZE - 1, nxx - 1)
                            iidx = din + z * nx_ny + 1 + y * nx + x
                            oidx = dout + y * nzz_nxx + z + 1 + x * message_pitch
                            STORE(oidx,iidx)
                        enddo
                    enddo
                enddo
            enddo
        enddo
    enddo
!$omp end parallel do
end subroutine GET_BLOCK_KERNEL_NAME(pack_backward_read)
