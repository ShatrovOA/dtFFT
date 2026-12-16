! #ifndef STORAGE_BYTES
! #error "STORAGE_BYTES not defined"
! #endif
#ifndef BUFFER_TYPE
#error "BUFFER_TYPE not defined"
#endif
#ifndef PREC
#error "PREC not defined"
#endif

#include "_dtfft_kernel_host_format.inc"
#define HOST_KERNEL_NAME GET_SUB_NAME
#include "_dtfft_kernel_host_execute.inc"
#undef HOST_KERNEL_NAME

#ifndef MIXED_FORMAT
module procedure GET_SUB_NAME(select_access_mode)
    real(real64) :: write_time, read_time

    REGION_BEGIN("WRITE", COLOR_LAVENDER)
    self%access_mode = DTFFT_ACCESS_MODE_WRITE
    call execute_benchmark(self, in, out, neighbor, n_warmup_iters, n_iters, write_time)
    REGION_END("WRITE")

    REGION_BEGIN("READ", COLOR_PEACH)
    self%access_mode = DTFFT_ACCESS_MODE_READ
    call execute_benchmark(self, in, out, neighbor, n_warmup_iters, n_iters, read_time)
    REGION_END("READ")

    if ( write_time < read_time ) then
        self%access_mode = DTFFT_ACCESS_MODE_WRITE
        execution_time = write_time
        if ( write_time > 0._real64 ) then
            WRITE_INFO("      Selected WRITE access mode, which is "//to_str(real(read_time / write_time, real32))//"x times faster")
        else
            WRITE_INFO("      Selected WRITE access mode")
        endif
    else
        self%access_mode = DTFFT_ACCESS_MODE_READ
        execution_time = read_time
        if ( read_time > 0._real64 ) then
            WRITE_INFO("      Selected READ access mode, which is "//to_str(real(write_time / read_time, real32))//"x times faster")
        else
            WRITE_INFO("      Selected READ access mode")
        endif
    endif
end procedure GET_SUB_NAME(select_access_mode)
#endif


#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_SUB_NAME(permute_forward_write)(in, out, dims)
!! Forward permutation of a 2D and 3D arrays, contiguous writing, BUFFER_TYPE version
!!
!! Forward permutation is defined as:
!!
!!   out(x,y,z) = in(z,x,y) for 3D arrays
!!
!!   out(x,y)   = in(y,x)   for 2D arrays
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)            !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)           !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)                    !! Dimensions of the array
    integer(int32) :: x,y,z,nx,ny,nz,iidx,oidx
    integer(int32) :: nx_ny, ny_nz
    DECLARE_PLANE_GAPS
#ifndef DTFFT_WITH_OPENMP
    integer(int32) :: obase, ibase
#endif

    nx = dims(1); ny = dims(2)
#ifdef SRC_PLANAR
    src_gap = nx
#endif
#ifdef DST_PLANAR
    dst_gap = ny
#endif

    if ( size(dims) == 2 ) then
    !$omp parallel do collapse(2) private(x,y,iidx,oidx) schedule(static)
        do x = 0, nx - 1
            do y = 0, ny - 1
                iidx = INPUT_PLANES * y * nx + x + 1
                oidx = OUTPUT_PLANES * x * ny + y + 1
                STORE(oidx,iidx)
            enddo
        enddo
    !$omp end parallel do
        return
    endif

    nz = dims(3)
    nx_ny = nx * ny
    ny_nz = ny * nz
    ! Reuse input cache lines across adjacent x values within each z slice.
#ifdef DTFFT_WITH_OPENMP
!$omp parallel do collapse(3) private(x,y,z,iidx,oidx) schedule(static)
    do z = 0, nz - 1
        do x = 0, nx - 1
            do y = 0, ny - 1
                iidx = INPUT_PLANES * z * nx_ny + 1 + x + INPUT_PLANES * y * nx
                oidx = OUTPUT_PLANES * x * ny_nz + 1 + OUTPUT_PLANES * z * ny + y
                STORE(oidx,iidx)
            enddo
        enddo
    enddo
!$omp end parallel do
#else
    do z = 0, nz - 1
        ibase = INPUT_PLANES * z * nx_ny + 1
        obase = OUTPUT_PLANES * z * ny + 1
        do x = 0, nx - 1
            iidx = ibase + x
            oidx = obase + OUTPUT_PLANES * x * ny_nz
            do y = 0, ny - 1
                STORE(oidx + y,iidx + INPUT_PLANES * y * nx)
            enddo
        enddo
    enddo
#endif
end subroutine GET_SUB_NAME(permute_forward_write)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_SUB_NAME(permute_forward_read)(in, out, dims)
!! Forward permutation of a 2D and 3D arrays, contiguous reading, BUFFER_TYPE version
!!
!! Forward permutation is defined as:
!!
!!   out(x,y,z) = in(z,x,y) for 3D arrays
!!
!!   out(x,y)   = in(y,x)   for 2D arrays
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)            !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)           !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)                    !! Dimensions of the array
    integer(int32) :: x,y,z,nx,ny,nz,iidx,oidx
    integer(int32) :: nx_ny, ny_nz
    DECLARE_PLANE_GAPS
#ifndef DTFFT_WITH_OPENMP
    integer(int32) :: obase, ibase
#endif

    nx = dims(1); ny = dims(2)
#ifdef SRC_PLANAR
    src_gap = nx
#endif
#ifdef DST_PLANAR
    dst_gap = ny
#endif

    if ( size(dims) == 2 ) then
    !$omp parallel do collapse(2) private(x,y,iidx,oidx) schedule(static)
        do y = 0, ny - 1
            do x = 0, nx - 1
                iidx = INPUT_PLANES * y * nx + x + 1
                oidx = OUTPUT_PLANES * x * ny + y + 1
                STORE(oidx,iidx)
            enddo
        enddo
    !$omp end parallel do
        return
    endif

    nz = dims(3)
    nx_ny = nx * ny
    ny_nz = ny * nz
#ifdef DTFFT_WITH_OPENMP
!$omp parallel do collapse(3) private(x,y,z,iidx,oidx) schedule(static)
    do z = 0, nz - 1
        do y = 0, ny - 1
            do x = 0, nx - 1
                iidx = INPUT_PLANES * z * nx_ny + 1 + x + INPUT_PLANES * y * nx
                oidx = OUTPUT_PLANES * z * ny + 1 + OUTPUT_PLANES * x * ny_nz + y
                STORE(oidx,iidx)
            enddo
        enddo
    enddo
!$omp end parallel do
#else
    do z = 0, nz - 1
        ibase = INPUT_PLANES * z * nx_ny + 1
        obase = OUTPUT_PLANES * z * ny + 1
        do y = 0, ny - 1
            iidx = ibase + INPUT_PLANES * y * nx
            do x = 0, nx - 1
                STORE(obase + OUTPUT_PLANES * x * ny_nz + y,iidx + x)
            enddo
        enddo
    enddo
#endif
end subroutine GET_SUB_NAME(permute_forward_read)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_SUB_NAME(permute_backward_write)(in, out, dims)
!! Backward permutation of a 2D and 3D arrays, contiguous writing, BUFFER_TYPE version
!!
!! Backward permutation is defined as:
!!
!!   out(x,y,z) = in(y,z,x) for 3D arrays
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)            !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)           !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)                    !! Dimensions of the array
    integer(int32) :: x,y,z,nx,ny,nz,iidx,oidx
    integer(int32) :: nx_ny, nz_nx
    DECLARE_PLANE_GAPS
#ifndef DTFFT_WITH_OPENMP
    integer(int32) :: obase, ibase
#endif

    nx = dims(1); ny = dims(2); nz = dims(3)
#ifdef SRC_PLANAR
    src_gap = nx
#endif
#ifdef DST_PLANAR
    dst_gap = nz
#endif
    nx_ny = nx * ny
    nz_nx = nz * nx
#ifdef DTFFT_WITH_OPENMP
!$omp parallel do collapse(3) private(x,y,z,iidx,oidx) schedule(static)
    do y = 0, ny - 1
        do x = 0, nx - 1
            do z = 0, nz - 1
                iidx = INPUT_PLANES * y * nx + 1 + x + INPUT_PLANES * z * nx_ny
                oidx = OUTPUT_PLANES * y * nz_nx + 1 + OUTPUT_PLANES * x * nz + z
                STORE(oidx,iidx)
            enddo
        enddo
    enddo
!$omp end parallel do
#else
    do y = 0, ny - 1
        obase = OUTPUT_PLANES * y * nz_nx + 1
        ibase = INPUT_PLANES * y * nx + 1
        do x = 0, nx - 1
            oidx = obase + OUTPUT_PLANES * x * nz
            iidx = ibase + x
            do z = 0, nz - 1
                STORE(oidx + z,iidx + INPUT_PLANES * z * nx_ny)
            enddo
        enddo
    enddo
#endif
end subroutine GET_SUB_NAME(permute_backward_write)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_SUB_NAME(permute_backward_read)(in, out, dims)
!! Backward permutation of a 2D and 3D arrays, contiguous reading, BUFFER_TYPE version
!!
!! Backward permutation is defined as:
!!
!!   out(x,y,z) = in(y,z,x) for 3D arrays
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)            !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)           !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)                    !! Dimensions of the array
    integer(int32) :: x,y,z,nx,ny,nz,iidx
    integer(int32) :: nx_ny, nz_nx
    DECLARE_PLANE_GAPS
#ifndef DTFFT_WITH_OPENMP
    integer(int32) :: obase, ibase
#else
    integer(int32) :: oidx
#endif

    nx = dims(1); ny = dims(2); nz = dims(3)
#ifdef SRC_PLANAR
    src_gap = nx
#endif
#ifdef DST_PLANAR
    dst_gap = nz
#endif
    nx_ny = nx * ny
    nz_nx = nz * nx
#ifdef DTFFT_WITH_OPENMP
!$omp parallel do collapse(3) private(x,y,z,iidx,oidx) schedule(static)
    do z = 0, nz - 1
        do y = 0, ny - 1
            do x = 0, nx - 1
                iidx = INPUT_PLANES * z * nx_ny + 1 + INPUT_PLANES * y * nx + x
                oidx = OUTPUT_PLANES * y * nz_nx + z + 1 + OUTPUT_PLANES * x * nz
                STORE(oidx,iidx)
            enddo
        enddo
    enddo
!$omp end parallel do
#else
    do z = 0, nz - 1
        ibase = INPUT_PLANES * z * nx_ny + 1
        do y = 0, ny - 1
            obase = OUTPUT_PLANES * y * nz_nx + z + 1
            iidx = ibase + INPUT_PLANES * y * nx
            do x = 0, nx - 1
                STORE(obase + OUTPUT_PLANES * x * nz,iidx + x)
            enddo
        enddo
    enddo
#endif
end subroutine GET_SUB_NAME(permute_backward_read)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_SUB_NAME(permute_backward_start_write)(in, out, dims)
!! Backward permutation start of a 3D array, contiguous writing, BUFFER_TYPE version
!!
!! Backward permutation start is defined as:
!!
!!   out(x,y,z) = in(z,y,x) for 3D arrays
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)            !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)           !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)                    !! Dimensions of the array
    integer(int32) :: x,y,z,nx,ny,nz,oidx
    integer(int32) :: nx_ny, nz_ny
    DECLARE_PLANE_GAPS
#ifndef DTFFT_WITH_OPENMP
    integer(int32) :: obase, ibase
#else
    integer(int32) :: iidx
#endif

    nx = dims(1); ny = dims(2); nz = dims(3)
#ifdef SRC_PLANAR
    src_gap = nx
#endif
#ifdef DST_PLANAR
    dst_gap = nz
#endif
    nx_ny = nx * ny
    nz_ny = nz * ny
#ifdef DTFFT_WITH_OPENMP
!$omp parallel do collapse(3) private(x,y,z,iidx,oidx) schedule(static)
    do y = 0, ny - 1
        do x = 0, nx - 1
            do z = 0, nz - 1
                iidx = INPUT_PLANES * y * nx + 1 + x + INPUT_PLANES * z * nx_ny
                oidx = OUTPUT_PLANES * x * nz_ny + 1 + OUTPUT_PLANES * y * nz + z
                STORE(oidx,iidx)
            enddo
        enddo
    enddo
!$omp end parallel do
#else
    do y = 0, ny - 1
        ibase = INPUT_PLANES * y * nx + 1
        obase = OUTPUT_PLANES * y * nz + 1
        do x = 0, nx - 1
            oidx = obase + OUTPUT_PLANES * x * nz_ny 
            do z = 0, nz - 1
                STORE(oidx + z,ibase + INPUT_PLANES * z * nx_ny + x)
            enddo
        enddo
    enddo
#endif
end subroutine GET_SUB_NAME(permute_backward_start_write)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_SUB_NAME(permute_backward_start_read)(in, out, dims)
!! Backward permutation start of a 3D array, contiguous reading, BUFFER_TYPE version
!!
!! Backward permutation start is defined as:
!!
!!   out(x,y,z) = in(z,y,x) for 3D arrays
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)            !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)           !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)                    !! Dimensions of the array
    integer(int32) :: x,y,z,nx,ny,nz,iidx
    integer(int32) :: nx_ny, nz_ny
    DECLARE_PLANE_GAPS
#ifndef DTFFT_WITH_OPENMP
    integer(int32) :: obase, ibase
#else
    integer(int32) :: oidx
#endif

    nx = dims(1); ny = dims(2); nz = dims(3)
#ifdef SRC_PLANAR
    src_gap = nx
#endif
#ifdef DST_PLANAR
    dst_gap = nz
#endif
    nx_ny = nx * ny
    nz_ny = nz * ny
#ifdef DTFFT_WITH_OPENMP
!$omp parallel do collapse(3) private(x,y,z,iidx,oidx) schedule(static)
    do z = 0, nz - 1
        do y = 0, ny - 1
            do x = 0, nx - 1
                iidx = INPUT_PLANES * z * nx_ny + 1 + INPUT_PLANES * y * nx + x
                oidx = OUTPUT_PLANES * y * nz + z + 1 + OUTPUT_PLANES * x * nz_ny
                STORE(oidx,iidx)
            enddo
        enddo
    enddo
!$omp end parallel do
#else
    do z = 0, nz - 1
        ibase = INPUT_PLANES * z * nx_ny + 1
        do y = 0, ny - 1
            obase = OUTPUT_PLANES * y * nz + z + 1
            iidx = ibase + INPUT_PLANES * y * nx
            do x = 0, nx - 1
                STORE(obase + OUTPUT_PLANES * x * nz_ny,iidx + x)
            enddo
        enddo
    enddo
#endif
end subroutine GET_SUB_NAME(permute_backward_start_read)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_SUB_NAME(permute_backward_end_pipelined_write)(in, out, dims, locals)
!! Backward permutation end of a 3D array for a single neighbor, contiguous writing, BUFFER_TYPE version
!!
!! Backward permutation end is defined as:
!!
!!   out(x,y,z) = in(x,z,y) for 3D arrays
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)            !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)           !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)                    !! Dimensions of the array
    integer(int32), intent(in)    :: locals(BUFFER_SPEC)        !! Neighbor data
    integer(int32) :: x,y,z,nx,ny,nz,nxx,nyy,nzz,iidx,oidx,din,dout
    integer(int32) :: nx_ny, nzz_nxx
    integer(int32) :: message_pitch
    DECLARE_PLANE_GAPS
#ifndef DTFFT_WITH_OPENMP
    integer(int32) :: obase, ibase
#endif

    nx = dims(1); ny = dims(2); nz = dims(3)
    nxx = locals(1); nyy = locals(2); nzz = locals(3)
    UNPACK_LAYOUT(locals(1))
    nx_ny = nx * ny
    nzz_nxx = nzz * message_pitch
#ifdef DTFFT_WITH_OPENMP
!$omp parallel do collapse(3) private(x,y,z,iidx,oidx) schedule(static)
    do z = 0, nzz - 1
        do y = 0, nyy - 1
            do x = 0, nxx - 1
                iidx = din + z * message_pitch + 1 + y * nzz_nxx + x
                oidx = dout + z * nx_ny + 1 + y * nx + x
                STORE(oidx,iidx)
            enddo
        enddo
    enddo
!$omp end parallel do
#else
    do z = 0, nzz - 1
        ibase = din + z * message_pitch + 1
        obase = dout + z * nx_ny + 1
        do y = 0, nyy - 1
            iidx = ibase + y * nzz_nxx
            oidx = obase + y * nx
            do x = 0, nxx - 1
                STORE(oidx + x,iidx + x)
            enddo
        enddo
    enddo
#endif
end subroutine GET_SUB_NAME(permute_backward_end_pipelined_write)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_SUB_NAME(permute_backward_end_write)(in, out, dims, locals)
!! Backward permutation end of a 3D array for all neighbors, contiguous writing, BUFFER_TYPE version
!!
!! Backward permutation end is defined as:
!!
!!   out(z,x,y) = in(z,y,x) for 3D arrays
    INPUT_TYPE,    intent(in)     :: in(BUFFER_SPEC)            !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)           !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)                    !! Dimensions of the array
    integer(int32), intent(in)    :: locals(:,:)                !! Neighbor data
    integer(int32)  :: neighbor                                 !! Neighbor index

    do neighbor = 1, size(locals, dim=2)
        call GET_SUB_NAME(permute_backward_end_pipelined_write)(in, out, dims, locals(:, neighbor))
    enddo
end subroutine GET_SUB_NAME(permute_backward_end_write)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_SUB_NAME(permute_backward_end_pipelined_read)(in, out, dims, locals)
!! Backward permutation end of a 3D array for a single neighbor, contiguous reading, BUFFER_TYPE version
!!
!! Backward permutation end is defined as:
!!
!!   out(x,y,z) = in(x,z,y) for 3D arrays
    INPUT_TYPE,    intent(in)     :: in(BUFFER_SPEC)            !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)           !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)                    !! Dimensions of the array
    integer(int32), intent(in)    :: locals(BUFFER_SPEC)        !! Neighbor data
    integer(int32) :: x,y,z,nx,ny,nz,nxx,nyy,nzz,iidx,oidx,din,dout
    integer(int32) :: nx_ny, nzz_nxx
    integer(int32) :: message_pitch
    DECLARE_PLANE_GAPS
#ifndef DTFFT_WITH_OPENMP
    integer(int32) :: obase, ibase
#endif

    nx = dims(1); ny = dims(2); nz = dims(3)
    nxx = locals(1); nyy = locals(2); nzz = locals(3)
    UNPACK_LAYOUT(locals(1))
    nx_ny = nx * ny
    nzz_nxx = nzz * message_pitch
#ifdef DTFFT_WITH_OPENMP
!$omp parallel do collapse(3) private(x,y,z,iidx,oidx) schedule(static)
    do y = 0, nyy - 1
        do z = 0, nzz - 1
            do x = 0, nxx - 1
                iidx = din + y * nzz_nxx + 1 + z * message_pitch + x
                oidx = dout + y * nx + 1 + z * nx_ny + x
                STORE(oidx,iidx)
            enddo
        enddo
    enddo
!$omp end parallel do
#else
    do y = 0, nyy - 1
        ibase = din + y * nzz_nxx + 1
        obase = dout + y * nx + 1
        do z = 0, nzz - 1
            iidx = ibase + z * message_pitch
            oidx = obase + z * nx_ny
            do x = 0, nxx - 1
                STORE(oidx + x,iidx + x)
            enddo
        enddo
    enddo
#endif
end subroutine GET_SUB_NAME(permute_backward_end_pipelined_read)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_SUB_NAME(permute_backward_end_read)(in, out, dims, locals)
!! Backward permutation end of a 3D array for all neighbors, contiguous reading, BUFFER_TYPE version
!!
!! Backward permutation end is defined as:
!!
!!   out(z,x,y) = in(z,y,x) for 3D arrays
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)            !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)           !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)                    !! Dimensions of the array
    integer(int32), intent(in)    :: locals(:,:)                !! Neighbor data
    integer(int32)  :: neighbor                                 !! Neighbor index

    do neighbor = 1, size(locals, dim=2)
        call GET_SUB_NAME(permute_backward_end_pipelined_read)(in, out, dims, locals(:, neighbor))
    enddo
end subroutine GET_SUB_NAME(permute_backward_end_read)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_SUB_NAME(unpack_pipelined)(in, out, dims, locals)
!! Unpacks part of contiguous buffer recieved from a single rank, BUFFER_TYPE version.
!!
!! For 3D arrays:
!!
!!  out(x + out_displacement, y, z) = in(in_displacement + z * nxx * nyy + y * nxx + x)
!!
!! where `out` buffer x,y,z are full slab indices, while `in` buffer x,y,z are indices that were sent from neighbor rank.
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)            !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)           !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)                    !! Dimensions of the array
    integer(int32), intent(in)    :: locals(BUFFER_SPEC)        !! Neighbor data
    integer(int32) :: x,y,z,nx,ny, nxx,nyy,nzz,iidx,oidx,din,dout
    integer(int32) :: nx_ny, nxx_nyy
    integer(int32) :: message_pitch
    DECLARE_PLANE_GAPS
#ifndef DTFFT_WITH_OPENMP
    integer(int32) :: obase, ibase
#endif

    nx = dims(1); ny = dims(2)
    nxx = locals(1); nyy = locals(2)
    UNPACK_LAYOUT(locals(1))

    if ( size(dims) == 2 ) then
    !$omp parallel do collapse(2) private(x,y,iidx,oidx) schedule(static)
        do y = 0, nyy - 1
            do x = 0, nxx - 1
                iidx = din + y * message_pitch + 1 + x
                oidx = dout + y * nx + 1 + x
                STORE(oidx,iidx)
            enddo
        enddo
    !$omp end parallel do
        return
    endif
    nzz = locals(3)
    nx_ny = nx * ny
    nxx_nyy = message_pitch * nyy
#ifdef DTFFT_WITH_OPENMP
!$omp parallel do collapse(2) private(x,y,z,iidx,oidx) schedule(static)
    do z = 0, nzz - 1
        do y = 0, nyy - 1
            iidx = din + z * nxx_nyy + 1 + y * message_pitch
            oidx = dout + z * nx_ny + 1 + y * nx
        !$omp simd
            do x = 0, nxx - 1
                STORE(oidx + x,iidx + x)
            enddo
        !$omp end simd
        enddo
    enddo
!$omp end parallel do
#else
    do z = 0, nzz - 1
        ibase = din + z * nxx_nyy + 1
        obase = dout + z * nx_ny + 1
        do y = 0, nyy - 1
            iidx = ibase + y * message_pitch
            oidx = obase + y * nx
            do x = 0, nxx - 1
                STORE(oidx + x,iidx + x)
            enddo
        enddo
    enddo
#endif
end subroutine GET_SUB_NAME(unpack_pipelined)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_SUB_NAME(unpack)(in, out, dims, locals)
!! Unpacks contiguous buffer recieved from all ranks, BUFFER_TYPE version.
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)            !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)           !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)                    !! Dimensions of the array
    integer(int32), intent(in)    :: locals(:,:)                !! Neighbor data
    integer(int32)  :: neighbor                                 !! Neighbor index

    do neighbor = 1, size(locals, dim=2)
        call GET_SUB_NAME(unpack_pipelined)(in, out, dims, locals(:, neighbor))
    enddo
end subroutine GET_SUB_NAME(unpack)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_SUB_NAME(pack_pipelined)(in, out, dims, locals)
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
    integer(int32) :: x,y,z,nx,ny, nxx,nyy,nzz,iidx,oidx,din,dout
    integer(int32) :: nx_ny, nxx_nyy
    integer(int32) :: message_pitch
    DECLARE_PLANE_GAPS
#ifndef DTFFT_WITH_OPENMP
    integer(int32) :: obase, ibase
#endif

    nx = dims(1); ny = dims(2)
    nxx = locals(1); nyy = locals(2)
    PACK_LAYOUT(locals(1))

    if ( size(dims) == 2 ) then
    !$omp parallel do private(x,y,iidx,oidx) schedule(static)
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
#ifdef DTFFT_WITH_OPENMP
!$omp parallel do collapse(2) private(x,y,z,iidx,oidx) schedule(static)
    do z = 0, nzz - 1
        do y = 0, nyy - 1
            iidx = din + z * nx_ny + 1 + y * nx
            oidx = dout + z * nxx_nyy + 1 + y * message_pitch
        !$omp simd
            do x = 0, nxx - 1
                STORE(oidx + x,iidx + x)
            enddo
        !$omp end simd
        enddo
    enddo
!$omp end parallel do
#else
    do z = 0, nzz - 1
        ibase = din + z * nx_ny + 1
        obase = dout + z * nxx_nyy + 1
        do y = 0, nyy - 1
            iidx = ibase + y * nx
            oidx = obase + y * message_pitch
            do x = 0, nxx - 1
                STORE(oidx + x,iidx + x)
            enddo
        enddo
    enddo
#endif
end subroutine GET_SUB_NAME(pack_pipelined)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_SUB_NAME(pack)(in, out, dims, locals)
!! Packs local buffer to contiguous memory, making it ready to send to all ranks, BUFFER_TYPE version.
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)            !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)           !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)                    !! Dimensions of the array
    integer(int32), intent(in)    :: locals(:,:)                !! Neighbor data
    integer(int32)  :: neighbor                                 !! Neighbor index

    do neighbor = 1, size(locals, dim=2)
        call GET_SUB_NAME(pack_pipelined)(in, out, dims, locals(:, neighbor))
    enddo
end subroutine GET_SUB_NAME(pack)

#if !defined(R2C) && !defined(C2R)
#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_SUB_NAME(copy)(in, out, dims, din, dout)
    INPUT_TYPE,     intent(in)    :: in(BUFFER_SPEC)
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)
    integer(int32), intent(in)    :: dims(:), din, dout
#if defined(P2C) || defined(C2P)
    integer(int32) :: nx, row, x, ibase, obase

    nx = dims(1)
    !$omp parallel do private(ibase,obase,x) schedule(static)
    do row = 0, product(dims(2:)) - 1
        ibase = INPUT_PLANES * (din + row*nx)
        obase = OUTPUT_PLANES * (dout + row*nx)
        !$omp simd
        do x = 1, nx
            STORE_ELEMENT(obase+x,ibase+x,nx,nx)
        enddo
    enddo
    !$omp end parallel do
#else
    integer(int64) :: i, n, ibase, obase

    n = INPUT_PLANES * product(int(dims, int64))
    ibase = INPUT_PLANES * int(din, int64)
    obase = OUTPUT_PLANES * int(dout, int64)
    !$omp parallel do simd schedule(static)
    do i = 1, n
        out(obase+i) = in(ibase+i)
    enddo
    !$omp end parallel do simd
#endif
end subroutine GET_SUB_NAME(copy)
#endif

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_SUB_NAME(unpack_forward_pipelined_write)(in, out, dims, locals)
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)            !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)           !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)                    !! Dimensions of the array
    integer(int32), intent(in)    :: locals(BUFFER_SPEC)        !! Neighbor data
    integer(int32) :: x,y,z,nx,ny,nz,nxx,nyy,nzz,iidx,oidx,din,dout
    integer(int32) :: ny_nx,nzz_nxx
    integer(int32) :: message_pitch
    DECLARE_PLANE_GAPS
#ifndef DTFFT_WITH_OPENMP
    integer(int32) :: obase, ibase
#endif

    nx = dims(1); ny = dims(2)
    nxx = locals(1); nyy = locals(2)
    UNPACK_LAYOUT(locals(size(dims)))

    if ( size(dims) == 2 ) then
    !$omp parallel do collapse(2) private(x,y,iidx,oidx) schedule(static)
        do y = 0, nyy - 1
            do x = 0, nxx - 1
                iidx = din + x * message_pitch + y + 1
                oidx = dout + y * nx + x + 1
                STORE(oidx,iidx)
            enddo
        enddo
    !$omp end parallel do
        return
    endif

    nz = dims(3)
    nzz = locals(3)
    nzz_nxx = message_pitch * nxx
    ny_nx = ny * nx
    ! Adjacent z values are contiguous in the packed input.
#ifdef DTFFT_WITH_OPENMP
!$omp parallel do collapse(3) private(x,y,z,iidx,oidx) schedule(static)
    do y = 0, nyy - 1
        do z = 0, nzz - 1
            do x = 0, nxx - 1
                iidx = din + z + 1 + y * nzz_nxx + x * message_pitch
                oidx = dout + z * ny_nx + 1 + y * nx + x
                STORE(oidx,iidx)
            enddo
        enddo
    enddo
!$omp end parallel do
#else
    do y = 0, nyy - 1
        ibase = din + y * nzz_nxx + 1
        obase = dout + y * nx + 1
        do z = 0, nzz - 1
            iidx = ibase + z
            oidx = obase + z * ny_nx
            do x = 0, nxx - 1
                STORE(oidx + x,iidx + x * message_pitch)
            enddo
        enddo
    enddo
#endif
end subroutine GET_SUB_NAME(unpack_forward_pipelined_write)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_SUB_NAME(unpack_forward_pipelined_read)(in, out, dims, locals)
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)            !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)           !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)                    !! Dimensions of the array
    integer(int32), intent(in)    :: locals(BUFFER_SPEC)        !! Neighbor data
    integer(int32) :: x,y,z,nx,ny,nz,nxx,nyy,nzz,iidx,oidx,din,dout
    integer(int32) :: nx_ny, nxx_nzz
    integer(int32) :: message_pitch
    DECLARE_PLANE_GAPS
#ifndef DTFFT_WITH_OPENMP
    integer(int32) :: obase, ibase
#endif

    nx = dims(1); ny = dims(2)
    nxx = locals(1); nyy = locals(2)
    UNPACK_LAYOUT(locals(size(dims)))

    if ( size(dims) == 2 ) then
    !$omp parallel do collapse(2) private(x,y,iidx,oidx) schedule(static)
        do x = 0, nxx - 1
            do y = 0, nyy - 1
                iidx = din + x * message_pitch + y + 1
                oidx = dout + y * nx + x + 1
                STORE(oidx,iidx)
            enddo
        enddo
    !$omp end parallel do
        return
    endif

    nz = dims(3)
    nzz = locals(3)
    nxx_nzz = nxx * message_pitch
    nx_ny = nx * ny
#ifdef DTFFT_WITH_OPENMP
!$omp parallel do collapse(3) private(x,y,z,iidx,oidx) schedule(static)
    do y = 0, nyy - 1
        do x = 0, nxx - 1
            do z = 0, nzz - 1
                iidx = din + 1 + y * nxx_nzz + x * message_pitch + z
                oidx = dout + 1 + y * nx + x + z * nx_ny
                STORE(oidx,iidx)
            enddo
        enddo
    enddo
!$omp end parallel do
#else
    do y = 0, nyy - 1
        ibase = din + 1 + y * nxx_nzz
        obase = dout + 1 + y * nx
        do x = 0, nxx - 1
            iidx = ibase + x * message_pitch
            oidx = obase + x
            do z = 0, nzz - 1
                STORE(oidx + z * nx_ny,iidx + z)
            enddo
        enddo
    enddo
#endif
end subroutine GET_SUB_NAME(unpack_forward_pipelined_read)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_SUB_NAME(unpack_forward_write)(in, out, dims, locals)
!! Unpacks contiguous buffer recieved from all ranks and performs forward permutation using contiguous write access, BUFFER_TYPE version.
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)            !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)           !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)                    !! Dimensions of the array
    integer(int32), intent(in)    :: locals(:,:)                !! Neighbor data
    integer(int32)  :: neighbor                                 !! Neighbor index

    do neighbor = 1, size(locals, dim=2)
        call GET_SUB_NAME(unpack_forward_pipelined_write)(in, out, dims, locals(:, neighbor))
    enddo
end subroutine GET_SUB_NAME(unpack_forward_write)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_SUB_NAME(unpack_forward_read)(in, out, dims, locals)
!! Unpacks contiguous buffer recieved from all ranks and performs forward permutation using contiguous read access, BUFFER_TYPE version.
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)            !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)           !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)                    !! Dimensions of the array
    integer(int32), intent(in)    :: locals(:,:)                !! Neighbor data
    integer(int32)  :: neighbor                                 !! Neighbor index

    do neighbor = 1, size(locals, dim=2)
        call GET_SUB_NAME(unpack_forward_pipelined_read)(in, out, dims, locals(:, neighbor))
    enddo
end subroutine GET_SUB_NAME(unpack_forward_read)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_SUB_NAME(unpack_backward_pipelined_write)(in, out, dims, locals)
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)            !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)           !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)                    !! Dimensions of the array
    integer(int32), intent(in)    :: locals(BUFFER_SPEC)        !! Neighbor data
    integer(int32) :: x,y,z,nx,ny,nz,nxx,nyy,nzz,iidx,oidx,din,dout
    integer(int32) :: ny_nx, nzz_nyy
    integer(int32) :: message_pitch
    DECLARE_PLANE_GAPS
#ifndef DTFFT_WITH_OPENMP
    integer(int32) :: obase, ibase
#endif

    nx = dims(1); ny = dims(2); nz = dims(3)
    nxx = locals(1); nyy = locals(2); nzz = locals(3)
    UNPACK_LAYOUT(locals(2))

    nzz_nyy = nzz * message_pitch
    ny_nx = ny * nx
#ifdef DTFFT_WITH_OPENMP
!$omp parallel do collapse(3) private(x,y,z,iidx,oidx) schedule(static)
    do z = 0, nzz - 1
        do y = 0, nyy - 1
            do x = 0, nxx - 1
                iidx = din + 1 + z * message_pitch + y + x * nzz_nyy
                oidx = dout + 1 + z * ny_nx + y * nx + x
                STORE(oidx,iidx)
            enddo
        enddo
    enddo
!$omp end parallel do
#else
    do z = 0, nzz - 1
        ibase = din + 1 + z * message_pitch
        obase = dout + 1 + z * ny_nx
        do y = 0, nyy - 1
            iidx = ibase + y
            oidx = obase + y * nx
            do x = 0, nxx - 1
                STORE(oidx + x,iidx + x * nzz_nyy)
            enddo
        enddo
    enddo
#endif
end subroutine GET_SUB_NAME(unpack_backward_pipelined_write)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_SUB_NAME(unpack_backward_pipelined_read)(in, out, dims, locals)
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)            !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)           !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)                    !! Dimensions of the array
    integer(int32), intent(in)    :: locals(BUFFER_SPEC)        !! Neighbor data
    integer(int32) :: x,y,z,nx,ny,nz,nxx,nyy,nzz,iidx,oidx,din,dout
    integer(int32) :: nx_ny, nzz_nyy
    integer(int32) :: message_pitch
    DECLARE_PLANE_GAPS
#ifndef DTFFT_WITH_OPENMP
    integer(int32) :: obase, ibase
#endif

    nx = dims(1); ny = dims(2); nz = dims(3)
    nxx = locals(1); nyy = locals(2); nzz = locals(3)
    UNPACK_LAYOUT(locals(2))
    nzz_nyy = nzz * message_pitch
    nx_ny = nx * ny
#ifdef DTFFT_WITH_OPENMP
!$omp parallel do collapse(3) private(x,y,z,iidx,oidx) schedule(static)
    do z = 0, nzz - 1
        do x = 0, nxx - 1
            do y = 0, nyy - 1
                iidx = din + 1 + x * nzz_nyy + z * message_pitch + y
                oidx = dout + 1 + x + z * nx_ny + y * nx
                STORE(oidx,iidx)
            enddo
        enddo
    enddo
!$omp end parallel do
#else
    do z = 0, nzz - 1
        ibase = din + 1 + z * message_pitch 
        obase = dout + 1 + z * nx_ny 
            do x = 0, nxx - 1
            iidx = ibase + x * nzz_nyy
            oidx = obase + x
            do y = 0, nyy - 1
                STORE(oidx + y * nx,iidx + y)
            enddo
        enddo
    enddo
#endif
end subroutine GET_SUB_NAME(unpack_backward_pipelined_read)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_SUB_NAME(unpack_backward_write)(in, out, dims, locals)
!! Unpacks contiguous buffer recieved from all ranks and performs backward permutation using contiguous write access, BUFFER_TYPE version.
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)            !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)           !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)                    !! Dimensions of the array
    integer(int32), intent(in)    :: locals(:,:)                !! Neighbor data
    integer(int32)  :: neighbor                                 !! Neighbor index

    do neighbor = 1, size(locals, dim=2)
        call GET_SUB_NAME(unpack_backward_pipelined_write)(in, out, dims, locals(:, neighbor))
    enddo
end subroutine GET_SUB_NAME(unpack_backward_write)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_SUB_NAME(unpack_backward_read)(in, out, dims, locals)
!! Unpacks contiguous buffer recieved from all ranks and performs backward permutation using contiguous read access, BUFFER_TYPE version.
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)            !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)           !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)                    !! Dimensions of the array
    integer(int32), intent(in)    :: locals(:,:)                !! Neighbor data
    integer(int32)  :: neighbor                                 !! Neighbor index

    do neighbor = 1, size(locals, dim=2)
        call GET_SUB_NAME(unpack_backward_pipelined_read)(in, out, dims, locals(:, neighbor))
    enddo
end subroutine GET_SUB_NAME(unpack_backward_read)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_SUB_NAME(pack_forward_write)(in, out, dims, locals)
!! Forward permutation of a 2D and 3D arrays, contiguous writing, BUFFER_TYPE version
!!
!! Forward permutation is defined as:
!!
!!   out(x,y,z) = in(z,x,y) for 3D arrays
!!
!!   out(x,y)   = in(y,x)   for 2D arrays
    INPUT_TYPE,    intent(in)     :: in(BUFFER_SPEC)        !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)       !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)                !! Dimensions of the array
    integer(int32), intent(in)    :: locals(BUFFER_SPEC)    !! Neighbor data
    integer(int32) :: x,y,z,nx,ny,nz,iidx,oidx,din,dout,nxx,nyy,nzz
    integer(int32) :: nx_ny, nyy_nzz
    integer(int32) :: message_pitch
    DECLARE_PLANE_GAPS
#ifndef DTFFT_WITH_OPENMP
    integer(int32) :: obase, ibase
#endif

    if (any(locals(1:3) == 0)) return

    nx = dims(1); ny = dims(2)
    nxx = locals(1); nyy = locals(2)
    PACK_LAYOUT(locals(2))

    if ( size(dims) == 2 ) then
    !$omp parallel do collapse(2) private(x,y,iidx,oidx) schedule(static)
        do x = 0, nxx - 1
            do y = 0, nyy - 1
                iidx = din + y * nx + x + 1
                oidx = dout + x * message_pitch + y + 1
                STORE(oidx,iidx)
            enddo
        enddo
    !$omp end parallel do
        return
    endif

    nz = dims(3)
    nzz = locals(3)
    nx_ny = nx * ny
    nyy_nzz = message_pitch * nzz
#ifdef DTFFT_WITH_OPENMP
!$omp parallel do collapse(3) private(x,y,z,iidx,oidx) schedule(static)
    do z = 0, nzz - 1
        do x = 0, nxx - 1
            do y = 0, nyy - 1
                iidx = din + z * nx_ny + 1 + x + y * nx
                oidx = dout + x * nyy_nzz + 1 + z * message_pitch + y
                STORE(oidx,iidx)
            enddo
        enddo
    enddo
!$omp end parallel do
#else
    do z = 0, nzz - 1
        ibase = din + z * nx_ny + 1
        obase = dout + z * message_pitch + 1
        do x = 0, nxx - 1
            iidx = ibase + x
            oidx = obase + x * nyy_nzz
            do y = 0, nyy - 1
                STORE(oidx + y,iidx + y * nx)
            enddo
        enddo
    enddo
#endif
end subroutine GET_SUB_NAME(pack_forward_write)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_SUB_NAME(pack_forward_read)(in, out, dims, locals)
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
    integer(int32) :: nx_ny, nyy_nzz
    integer(int32) :: message_pitch
    DECLARE_PLANE_GAPS
#ifndef DTFFT_WITH_OPENMP
    integer(int32) :: obase, ibase
#endif

    if (any(locals(1:3) == 0)) return

    nx = dims(1); ny = dims(2)
    nxx = locals(1); nyy = locals(2)
    PACK_LAYOUT(locals(2))
    if ( size(dims) == 2 ) then
    !$omp parallel do collapse(2) private(x,y,iidx,oidx) schedule(static)
        do y = 0, nyy - 1
            do x = 0, nxx - 1
                iidx = din + y * nx + x + 1
                oidx = dout + x * message_pitch + y + 1
                STORE(oidx,iidx)
            enddo
        enddo
    !$omp end parallel do
        return
    endif

    nz = dims(3)
    nzz = locals(3)
    nx_ny = nx * ny
    nyy_nzz = message_pitch * nzz
#ifdef DTFFT_WITH_OPENMP
!$omp parallel do collapse(3) private(x,y,z,iidx,oidx) schedule(static)
    do z = 0, nzz - 1
        do y = 0, nyy - 1
            do x = 0, nxx - 1
                iidx = din + z * nx_ny + 1 + y * nx + x
                oidx = dout + z * message_pitch + 1 + x * nyy_nzz + y
                STORE(oidx,iidx)
            enddo
        enddo
    enddo
!$omp end parallel do
#else
    do z = 0, nzz - 1
        ibase = din + z * nx_ny + 1
        obase = dout + z * message_pitch + 1
        do y = 0, nyy - 1
            iidx = ibase + y * nx
            do x = 0, nxx - 1
                STORE(obase + x * nyy_nzz + y,iidx + x)
            enddo
        enddo
    enddo
#endif
end subroutine GET_SUB_NAME(pack_forward_read)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_SUB_NAME(pack_backward_write)(in, out, dims, locals)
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
    integer(int32) :: nx_ny, nzz_nxx
    integer(int32) :: message_pitch
    DECLARE_PLANE_GAPS
#ifndef DTFFT_WITH_OPENMP
    integer(int32) :: obase, ibase
#endif

    if (any(locals(1:3) == 0)) return

    nx = dims(1); ny = dims(2); nz = dims(3)
    nxx = locals(1); nyy = locals(2); nzz = locals(3)
    PACK_LAYOUT(locals(3))
    nx_ny = nx * ny
    nzz_nxx = message_pitch * nxx
#ifdef DTFFT_WITH_OPENMP
!$omp parallel do collapse(3) private(x,y,z,iidx,oidx) schedule(static)
    do y = 0, nyy - 1
        do x = 0, nxx - 1
            do z = 0, nzz - 1
                iidx = din + y * nx + 1 + x + z * nx_ny
                oidx = dout + y * nzz_nxx + 1 + x * message_pitch + z
                STORE(oidx,iidx)
            enddo
        enddo
    enddo
!$omp end parallel do
#else
    do y = 0, nyy - 1
        obase = dout + y * nzz_nxx + 1
        ibase = din + y * nx + 1
        do x = 0, nxx - 1
            oidx = obase + x * message_pitch
            iidx = ibase + x
            do z = 0, nzz - 1
                STORE(oidx + z,iidx + z * nx_ny)
            enddo
        enddo
    enddo
#endif
end subroutine GET_SUB_NAME(pack_backward_write)

#ifndef DTFFT_WITH_OPENMP
pure &
#endif
subroutine GET_SUB_NAME(pack_backward_read)(in, out, dims, locals)
!! Backward permutation of 3D arrays, contiguous reading, BUFFER_TYPE version
!!
!! Backward permutation is defined as:
!!
!!   out(x,y,z) = in(y,z,x) for 3D arrays
    INPUT_TYPE,    intent(in)    :: in(BUFFER_SPEC)        !! Source host-allocated buffer
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)       !! Target host-allocated buffer
    integer(int32), intent(in)    :: dims(:)                !! Dimensions of the array
    integer(int32), intent(in)    :: locals(BUFFER_SPEC)    !! Neighbor data
    integer(int32) :: x,y,z,nx,ny,nz,iidx,oidx,din,dout,nxx,nyy,nzz
    integer(int32) :: nx_ny, nzz_nxx
    integer(int32) :: message_pitch
    DECLARE_PLANE_GAPS
#ifndef DTFFT_WITH_OPENMP
    integer(int32) :: obase, ibase
#endif

    if (any(locals(1:3) == 0)) return

    nx = dims(1); ny = dims(2); nz = dims(3)
    nxx = locals(1); nyy = locals(2); nzz = locals(3)
    PACK_LAYOUT(locals(3))
    nx_ny = nx * ny
    nzz_nxx = message_pitch * nxx
#ifdef DTFFT_WITH_OPENMP
!$omp parallel do collapse(3) private(x,y,z,iidx,oidx) schedule(static)
    do y = 0, nyy - 1
        do z = 0, nzz - 1
            do x = 0, nxx - 1
                iidx = din + z * nx_ny + 1 + y * nx + x
                oidx = dout + y * nzz_nxx + z + 1 + x * message_pitch
                STORE(oidx,iidx)
            enddo
        enddo
    enddo
!$omp end parallel do
#else
    do y = 0, nyy - 1
        ibase = din + y * nx + 1
        obase = dout + y * nzz_nxx + 1
        do z = 0, nzz - 1
            oidx = obase + z
            iidx = ibase + z * nx_ny
            do x = 0, nxx - 1
                STORE(oidx + x * message_pitch,iidx + x)
            enddo
        enddo
    enddo
#endif
end subroutine GET_SUB_NAME(pack_backward_read)
