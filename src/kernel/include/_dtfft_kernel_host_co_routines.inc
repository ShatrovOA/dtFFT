! #ifndef STORAGE_BYTES
! #error "STORAGE_BYTES not defined"
! #endif
#ifndef BUFFER_TYPE
#error "BUFFER_TYPE not defined"
#endif
#ifndef PREC
#error "PREC not defined"
#endif

#define MAX_TASKS 128
#include "_dtfft_kernel_host_format.inc"
#if defined(SRC_PLANAR) && defined(DST_PLANAR)
#define PLANE_GAPS , src_gap, dst_gap
#elif defined(SRC_PLANAR)
#define PLANE_GAPS , src_gap
#elif defined(DST_PLANAR)
#define PLANE_GAPS , dst_gap
#else
#define PLANE_GAPS
#endif
#define HOST_KERNEL_NAME GET_CO_SUB_NAME
#define CO_KERNEL
#include "_dtfft_kernel_host_execute.inc"
#undef CO_KERNEL
#undef HOST_KERNEL_NAME

subroutine GET_SUB_NAME(permute_backward_co)(in, out, dims, threshold)
!! Permutes a 3D pencil from (x, y, z) to (z, x, y) by recursive subdivision.
    INPUT_TYPE,    intent(in) :: in(BUFFER_SPEC)  !! Source pencil in its original axis order.
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)  !! Destination pencil in permuted axis order.
    integer(int32), intent(in) :: dims(:)  !! Logical extents of the source pencil in Fortran order.
    integer(int32), intent(in) :: threshold  !! Maximum number of logical elements copied directly in a recursion leaf.
    integer(int32) :: gran

    gran = max(threshold, product(dims) / MAX_TASKS)
!$omp parallel
!$omp single
    call GET_SUB_NAME(co_permute_backward)(in, out, dims(1), dims(2), dims(3), 0, 0, 0, dims(1), dims(2), dims(3), threshold, gran)
!$omp end single
!$omp end parallel
end subroutine GET_SUB_NAME(permute_backward_co)

recursive subroutine GET_SUB_NAME(co_permute_backward)(in, out, nx, ny, nz, x0, y0, z0, fnx, fny, fnz, threshold, gran)
!! Splits the longest block axis and writes each leaf in (z, x, y) order.
    INPUT_TYPE,    intent(in) :: in(BUFFER_SPEC)  !! Source pencil in its original axis order.
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)  !! Destination pencil in permuted axis order.
    integer(int32), intent(in) :: nx  !! Extent of the current block along x.
    integer(int32), intent(in) :: ny  !! Extent of the current block along y.
    integer(int32), intent(in) :: nz  !! Extent of the current block along z.
    integer(int32), intent(in) :: x0  !! Zero-based x offset of the current block.
    integer(int32), intent(in) :: y0  !! Zero-based y offset of the current block.
    integer(int32), intent(in) :: z0  !! Zero-based z offset of the current block.
    integer(int32), intent(in) :: fnx  !! Full source pencil extent along x.
    integer(int32), intent(in) :: fny  !! Full source pencil extent along y.
    integer(int32), intent(in) :: fnz  !! Full source pencil extent along z.
    integer(int32), intent(in) :: threshold  !! Maximum number of logical elements copied directly in a recursion leaf.
    integer(int32), intent(in) :: gran  !! Maximum number of logical elements in a final OpenMP task.
    integer(int32) :: x, y, z, half, ibase, obase, iidx, fnx_fny, fnz_fnx

    if (nx * ny * nz <= threshold) then
        fnx_fny = fnx * fny
        fnz_fnx = fnz * fnx
        do z = z0, z0 + nz - 1
            ibase = z * fnx_fny + 1
            do y = y0, y0 + ny - 1
                obase = y * fnz_fnx + z + 1
                iidx = ibase + y * fnx
                do x = x0, x0 + nx - 1
                    STORE_LOCAL(obase + x * fnz,iidx + x,z,x,fnz,fnx)
                end do
            end do
        end do
    else if (nx >= ny .and. nx >= nz) then
        half = nx / 2
        !$omp task shared(in, out) final(half * ny * nz <= gran) mergeable
        call GET_SUB_NAME(co_permute_backward)(in, out, half,      ny, nz, x0,        y0, z0, fnx, fny, fnz, threshold, gran)
        !$omp end task
        !$omp task shared(in, out) final((nx - half) * ny * nz <= gran) mergeable
        call GET_SUB_NAME(co_permute_backward)(in, out, nx - half, ny, nz, x0 + half, y0, z0, fnx, fny, fnz, threshold, gran)
        !$omp end task
        !$omp taskwait
    else if (ny >= nz) then
        half = ny / 2
        !$omp task shared(in, out) final(nx * half * nz <= gran) mergeable
        call GET_SUB_NAME(co_permute_backward)(in, out, nx, half,      nz, x0, y0,        z0, fnx, fny, fnz, threshold, gran)
        !$omp end task
        !$omp task shared(in, out) final(nx * (ny - half) * nz <= gran) mergeable
        call GET_SUB_NAME(co_permute_backward)(in, out, nx, ny - half, nz, x0, y0 + half, z0, fnx, fny, fnz, threshold, gran)
        !$omp end task
        !$omp taskwait
    else
        half = nz / 2
        !$omp task shared(in, out) final(nx * ny * half <= gran) mergeable
        call GET_SUB_NAME(co_permute_backward)(in, out, nx, ny, half,      x0, y0, z0,        fnx, fny, fnz, threshold, gran)
        !$omp end task
        !$omp task shared(in, out) final(nx * ny * (nz - half) <= gran) mergeable
        call GET_SUB_NAME(co_permute_backward)(in, out, nx, ny, nz - half, x0, y0, z0 + half, fnx, fny, fnz, threshold, gran)
        !$omp end task
        !$omp taskwait
    end if
end subroutine GET_SUB_NAME(co_permute_backward)

subroutine GET_SUB_NAME(permute_forward_co)(in, out, dims, threshold)
!! Transposes a 2D pencil or permutes a 3D pencil from (x, y, z) to (y, z, x).
    INPUT_TYPE,    intent(in) :: in(BUFFER_SPEC)  !! Source pencil in its original axis order.
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)  !! Destination pencil in permuted axis order.
    integer(int32), intent(in) :: dims(:)  !! Logical extents of the source pencil in Fortran order.
    integer(int32), intent(in) :: threshold  !! Maximum number of logical elements copied directly in a recursion leaf.
    integer(int32) :: gran

    gran = max(threshold, product(dims) / MAX_TASKS)
    if ( size(dims) == 2 ) then
    !$omp parallel
    !$omp single
        call GET_SUB_NAME(co_permute_forward_2d)(in, out, dims(1), dims(2), 0, 0, dims(1), dims(2), threshold, gran)
    !$omp end single
    !$omp end parallel
    else
    !$omp parallel
    !$omp single
        call GET_SUB_NAME(co_permute_forward)(in, out, dims(1), dims(2), dims(3), 0, 0, 0, dims(1), dims(2), dims(3), threshold, gran)
    !$omp end single
    !$omp end parallel
    endif
end subroutine GET_SUB_NAME(permute_forward_co)

recursive subroutine GET_SUB_NAME(co_permute_forward_2d)(in, out, nx, ny, x0, y0, fnx, fny, threshold, gran)
!! Recursively transposes a rectangular block from (x, y) to (y, x).
    INPUT_TYPE,    intent(in) :: in(BUFFER_SPEC)  !! Source pencil in its original axis order.
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)  !! Destination pencil in permuted axis order.
    integer(int32), intent(in) :: nx  !! Extent of the current block along x.
    integer(int32), intent(in) :: ny  !! Extent of the current block along y.
    integer(int32), intent(in) :: x0  !! Zero-based x offset of the current block.
    integer(int32), intent(in) :: y0  !! Zero-based y offset of the current block.
    integer(int32), intent(in) :: fnx  !! Full source pencil extent along x.
    integer(int32), intent(in) :: fny  !! Full source pencil extent along y.
    integer(int32), intent(in) :: threshold  !! Maximum number of logical elements copied directly in a recursion leaf.
    integer(int32), intent(in) :: gran  !! Maximum number of logical elements in a final OpenMP task.
    integer(int32) :: x, y, half, iidx, oidx

    if (nx * ny <= threshold) then
        do y = y0, y0 + ny - 1
            do x = x0, x0 + nx - 1
                iidx = y * fnx + x + 1
                oidx = x * fny + y + 1
                STORE_LOCAL(oidx,iidx,y,x,fny,fnx)
            end do
        end do
    else if (nx >= ny) then
        half = nx / 2
        !$omp task shared(in, out) final(half * ny <= gran) mergeable
        call GET_SUB_NAME(co_permute_forward_2d)(in, out, half,      ny, x0,        y0, fnx, fny, threshold, gran)
        !$omp end task
        !$omp task shared(in, out) final((nx - half) * ny <= gran) mergeable
        call GET_SUB_NAME(co_permute_forward_2d)(in, out, nx - half, ny, x0 + half, y0, fnx, fny, threshold, gran)
        !$omp end task
        !$omp taskwait
    else
        half = ny / 2
        !$omp task shared(in, out) final(nx * half <= gran) mergeable
        call GET_SUB_NAME(co_permute_forward_2d)(in, out, nx, half,      x0, y0,        fnx, fny, threshold, gran)
        !$omp end task
        !$omp task shared(in, out) final(nx * (ny - half) <= gran) mergeable
        call GET_SUB_NAME(co_permute_forward_2d)(in, out, nx, ny - half, x0, y0 + half, fnx, fny, threshold, gran)
        !$omp end task
        !$omp taskwait
    end if
end subroutine GET_SUB_NAME(co_permute_forward_2d)

recursive subroutine GET_SUB_NAME(co_permute_forward)(in, out, nx, ny, nz, x0, y0, z0, fnx, fny, fnz, threshold, gran)
!! Splits the longest block axis and writes each leaf in (y, z, x) order.
    INPUT_TYPE,    intent(in) :: in(BUFFER_SPEC)  !! Source pencil in its original axis order.
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)  !! Destination pencil in permuted axis order.
    integer(int32), intent(in) :: nx  !! Extent of the current block along x.
    integer(int32), intent(in) :: ny  !! Extent of the current block along y.
    integer(int32), intent(in) :: nz  !! Extent of the current block along z.
    integer(int32), intent(in) :: x0  !! Zero-based x offset of the current block.
    integer(int32), intent(in) :: y0  !! Zero-based y offset of the current block.
    integer(int32), intent(in) :: z0  !! Zero-based z offset of the current block.
    integer(int32), intent(in) :: fnx  !! Full source pencil extent along x.
    integer(int32), intent(in) :: fny  !! Full source pencil extent along y.
    integer(int32), intent(in) :: fnz  !! Full source pencil extent along z.
    integer(int32), intent(in) :: threshold  !! Maximum number of logical elements copied directly in a recursion leaf.
    integer(int32), intent(in) :: gran  !! Maximum number of logical elements in a final OpenMP task.
    integer(int32) :: x, y, z, half, ibase, obase, iidx, oidx, nx_ny, ny_nz

    if (nx * ny * nz <= threshold) then
        nx_ny = fnx * fny
        ny_nz = fny * fnz
        do z = z0, z0 + nz - 1
            ibase = z * nx_ny + 1
            obase = z * fny + 1
            do x = x0, x0 + nx - 1
                iidx = ibase + x
                oidx = obase + x * ny_nz
                do y = y0, y0 + ny - 1
                    STORE_LOCAL(oidx + y,iidx + y * fnx,y,x,fny,fnx)
                enddo
            enddo
        enddo
    else if (nx >= ny .and. nx >= nz) then
        half = nx / 2
        !$omp task shared(in, out) final(half * ny * nz <= gran) mergeable
        call GET_SUB_NAME(co_permute_forward)(in, out, half,      ny, nz, x0,        y0, z0, fnx, fny, fnz, threshold, gran)
        !$omp end task
        !$omp task shared(in, out) final((nx - half) * ny * nz <= gran) mergeable
        call GET_SUB_NAME(co_permute_forward)(in, out, nx - half, ny, nz, x0 + half, y0, z0, fnx, fny, fnz, threshold, gran)
        !$omp end task
        !$omp taskwait
    else if (ny >= nz) then
        half = ny / 2
        !$omp task shared(in, out) final(nx * half * nz <= gran) mergeable
        call GET_SUB_NAME(co_permute_forward)(in, out, nx, half,      nz, x0, y0,        z0, fnx, fny, fnz, threshold, gran)
        !$omp end task
        !$omp task shared(in, out) final(nx * (ny - half) * nz <= gran) mergeable
        call GET_SUB_NAME(co_permute_forward)(in, out, nx, ny - half, nz, x0, y0 + half, z0, fnx, fny, fnz, threshold, gran)
        !$omp end task
        !$omp taskwait
    else
        half = nz / 2
        !$omp task shared(in, out) final(nx * ny * half <= gran) mergeable
        call GET_SUB_NAME(co_permute_forward)(in, out, nx, ny, half,      x0, y0, z0,        fnx, fny, fnz, threshold, gran)
        !$omp end task
        !$omp task shared(in, out) final(nx * ny * (nz - half) <= gran) mergeable
        call GET_SUB_NAME(co_permute_forward)(in, out, nx, ny, nz - half, x0, y0, z0 + half, fnx, fny, fnz, threshold, gran)
        !$omp end task
        !$omp taskwait
    end if
end subroutine GET_SUB_NAME(co_permute_forward)

subroutine GET_SUB_NAME(permute_backward_start_co)(in, out, dims, threshold)
!! Reorders a 3D pencil from (x, y, z) to (z, y, x) at the start of a backward transpose.
    INPUT_TYPE,    intent(in) :: in(BUFFER_SPEC)  !! Source pencil in its original axis order.
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)  !! Destination pencil in permuted axis order.
    integer(int32), intent(in) :: dims(:)  !! Logical extents of the source pencil in Fortran order.
    integer(int32), intent(in) :: threshold  !! Maximum number of logical elements copied directly in a recursion leaf.
    integer(int32) :: gran

    gran = max(threshold, product(dims) / MAX_TASKS)

!$omp parallel
!$omp single
    call GET_SUB_NAME(co_permute_backward_start)(in, out, dims(1), dims(2), dims(3), 0, 0, 0, dims(1), dims(2), dims(3), threshold, gran)
!$omp end single
!$omp end parallel
end subroutine GET_SUB_NAME(permute_backward_start_co)

recursive subroutine GET_SUB_NAME(co_permute_backward_start)(in, out, nx, ny, nz, x0, y0, z0, fnx, fny, fnz, threshold, gran)
!! Recursively exchanges the x and z axes of a block while preserving its y coordinate.
    INPUT_TYPE,    intent(in) :: in(BUFFER_SPEC)  !! Source pencil in its original axis order.
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)  !! Destination pencil in permuted axis order.
    integer(int32), intent(in) :: nx  !! Extent of the current block along x.
    integer(int32), intent(in) :: ny  !! Extent of the current block along y.
    integer(int32), intent(in) :: nz  !! Extent of the current block along z.
    integer(int32), intent(in) :: x0  !! Zero-based x offset of the current block.
    integer(int32), intent(in) :: y0  !! Zero-based y offset of the current block.
    integer(int32), intent(in) :: z0  !! Zero-based z offset of the current block.
    integer(int32), intent(in) :: fnx  !! Full source pencil extent along x.
    integer(int32), intent(in) :: fny  !! Full source pencil extent along y.
    integer(int32), intent(in) :: fnz  !! Full source pencil extent along z.
    integer(int32), intent(in) :: threshold  !! Maximum number of logical elements copied directly in a recursion leaf.
    integer(int32), intent(in) :: gran  !! Maximum number of logical elements in a final OpenMP task.
    integer(int32) :: x, y, z, half, in_base, out_base, fnx_fny, fnz_fny

    if (nx * ny * nz <= threshold) then
        fnx_fny = fnx * fny
        fnz_fny = fnz * fny
        do y = y0, y0 + ny - 1
            do x = x0, x0 + nx - 1
                in_base  = 1 + y * fnx + x
                out_base = 1 + x * fnz_fny + y * fnz
                do z = z0, z0 + nz - 1
                    STORE_LOCAL(out_base + z,in_base + z * fnx_fny,z,x,fnz,fnx)
                end do
            end do
        end do
    else if (nx >= ny .and. nx >= nz) then
        half = nx / 2
        !$omp task shared(in, out) final(half * ny * nz <= gran) mergeable
        call GET_SUB_NAME(co_permute_backward_start)(in, out, half,      ny, nz, x0,        y0, z0, fnx, fny, fnz, threshold, gran)
        !$omp end task
        !$omp task shared(in, out) final((nx - half) * ny * nz <= gran) mergeable
        call GET_SUB_NAME(co_permute_backward_start)(in, out, nx - half, ny, nz, x0 + half, y0, z0, fnx, fny, fnz, threshold, gran)
        !$omp end task
        !$omp taskwait
    else if (ny >= nz) then
        half = ny / 2
        !$omp task shared(in, out) final(nx * half * nz <= gran) mergeable
        call GET_SUB_NAME(co_permute_backward_start)(in, out, nx, half,      nz, x0, y0,        z0, fnx, fny, fnz, threshold, gran)
        !$omp end task
        !$omp task shared(in, out) final(nx * (ny - half) * nz <= gran) mergeable
        call GET_SUB_NAME(co_permute_backward_start)(in, out, nx, ny - half, nz, x0, y0 + half, z0, fnx, fny, fnz, threshold, gran)
        !$omp end task
        !$omp taskwait
    else
        half = nz / 2
        !$omp task shared(in, out) final(nx * ny * half <= gran) mergeable
        call GET_SUB_NAME(co_permute_backward_start)(in, out, nx, ny, half,      x0, y0, z0,        fnx, fny, fnz, threshold, gran)
        !$omp end task
        !$omp task shared(in, out) final(nx * ny * (nz - half) <= gran) mergeable
        call GET_SUB_NAME(co_permute_backward_start)(in, out, nx, ny, nz - half, x0, y0, z0 + half, fnx, fny, fnz, threshold, gran)
        !$omp end task
        !$omp taskwait
    end if
end subroutine GET_SUB_NAME(co_permute_backward_start)

subroutine GET_SUB_NAME(permute_backward_end_pipelined_co)(in, out, dims, locals, threshold)
!! Completes a backward transpose for one neighbor by copying received x rows into the destination pencil.
    INPUT_TYPE,    intent(in) :: in(BUFFER_SPEC)  !! Receive buffer containing the packed data.
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)  !! Destination pencil receiving the unpacked region.
    integer(int32), intent(in) :: dims(:)  !! Logical extents of the destination pencil in Fortran order.
    integer(int32), intent(in) :: locals(BUFFER_SPEC)  !! Neighbor's x, y, z extents followed by zero-based input and output displacements.
    integer(int32), intent(in) :: threshold  !! Maximum number of logical elements copied directly in a recursion leaf.
    integer(int32) :: gran
    integer(int32) :: nx, din, dout, row, slab
    integer(int32) :: message_pitch
    DECLARE_PLANE_GAPS

    nx = dims(1)
    UNPACK_LAYOUT(locals(1))
    row = message_pitch
    slab = row*locals(3)

    gran = max(threshold, product([locals(1), locals(2), locals(3)]) / MAX_TASKS)
!$omp parallel
!$omp single
    call GET_SUB_NAME(co_copy_rows)(in, out, slab, row, nx, nx*dims(2), 0, 0, 0, &
        locals(1), locals(2), locals(3), din, dout, threshold, gran PLANE_GAPS)
!$omp end single
!$omp end parallel
end subroutine GET_SUB_NAME(permute_backward_end_pipelined_co)

recursive subroutine GET_SUB_NAME(co_copy_rows)(in, out, in_y, in_z, out_y, out_z, x0, y0, z0, &
    nxx, nyy, nzz, din, dout, threshold, gran PLANE_GAPS)
!! Recursively copies a block of contiguous x rows using independent source and destination strides.
    INPUT_TYPE,    intent(in) :: in(BUFFER_SPEC)  !! Receive buffer containing the packed data.
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)  !! Destination pencil receiving the unpacked region.
    integer(int32), intent(in) :: in_y  !! Source stride along y in storage elements.
    integer(int32), intent(in) :: in_z  !! Source stride along z in storage elements.
    integer(int32), intent(in) :: out_y  !! Destination stride along y in storage elements.
    integer(int32), intent(in) :: out_z  !! Destination stride along z in storage elements.
    integer(int32), intent(in) :: x0  !! Zero-based x offset of the current block.
    integer(int32), intent(in) :: y0  !! Zero-based y offset of the current block.
    integer(int32), intent(in) :: z0  !! Zero-based z offset of the current block.
    integer(int32), intent(in) :: nxx  !! Extent of the current block along x.
    integer(int32), intent(in) :: nyy  !! Extent of the current block along y.
    integer(int32), intent(in) :: nzz  !! Extent of the current block along z.
    integer(int32), intent(in) :: din  !! Zero-based displacement in the source buffer, in storage elements.
    integer(int32), intent(in) :: dout  !! Zero-based displacement in the destination buffer, in storage elements.
#ifdef SRC_PLANAR
    integer(int32), intent(in) :: src_gap  !! Distance in real elements from the real to the imaginary component in a source row.
#endif
#ifdef DST_PLANAR
    integer(int32), intent(in) :: dst_gap  !! Distance in real elements from the real to the imaginary component in a destination row.
#endif
    integer(int32), intent(in) :: threshold  !! Maximum number of logical elements copied directly in a recursion leaf.
    integer(int32), intent(in) :: gran  !! Maximum number of logical elements in a final OpenMP task.
    integer(int32) :: x, y, z, half
    integer(int32) :: ibase, obase, iidx, oidx

    if (nxx * nyy * nzz <= threshold) then
        do z = z0, z0 + nzz - 1
            ibase = din + z * in_z + 1
            obase = dout + z * out_z + 1
            do y = y0, y0 + nyy - 1
                iidx = ibase + y * in_y
                oidx = obase + y * out_y
                do x = x0, x0 + nxx - 1
                    STORE(oidx + x,iidx + x)
                end do
            end do
        end do
    else if (nxx >= nyy .and. nxx >= nzz) then
        half = nxx / 2
        !$omp task shared(in, out) final(half * nyy * nzz <= gran) mergeable
        call GET_SUB_NAME(co_copy_rows)(in, out, in_y, in_z, out_y, out_z, x0,        y0, z0, &
            half,       nyy, nzz, din, dout, threshold, gran PLANE_GAPS)
        !$omp end task
        !$omp task shared(in, out) final((nxx - half) * nyy * nzz <= gran) mergeable
        call GET_SUB_NAME(co_copy_rows)(in, out, in_y, in_z, out_y, out_z, x0 + half, y0, z0, &
            nxx - half, nyy, nzz, din, dout, threshold, gran PLANE_GAPS)
        !$omp end task
        !$omp taskwait
    else if (nyy >= nzz) then
        half = nyy / 2
        !$omp task shared(in, out) final(nxx * half * nzz <= gran) mergeable
        call GET_SUB_NAME(co_copy_rows)(in, out, in_y, in_z, out_y, out_z, x0, y0,        z0, &
            nxx, half,       nzz, din, dout, threshold, gran PLANE_GAPS)
        !$omp end task
        !$omp task shared(in, out) final(nxx * (nyy - half) * nzz <= gran) mergeable
        call GET_SUB_NAME(co_copy_rows)(in, out, in_y, in_z, out_y, out_z, x0, y0 + half, z0, &
            nxx, nyy - half, nzz, din, dout, threshold, gran PLANE_GAPS)
        !$omp end task
        !$omp taskwait
    else
        half = nzz / 2
        !$omp task shared(in, out) final(nxx * nyy * half <= gran) mergeable
        call GET_SUB_NAME(co_copy_rows)(in, out, in_y, in_z, out_y, out_z, x0, y0, z0,        &
            nxx, nyy, half,       din, dout, threshold, gran PLANE_GAPS)
        !$omp end task
        !$omp task shared(in, out) final(nxx * nyy * (nzz - half) <= gran) mergeable
        call GET_SUB_NAME(co_copy_rows)(in, out, in_y, in_z, out_y, out_z, x0, y0, z0 + half, &
            nxx, nyy, nzz - half, din, dout, threshold, gran PLANE_GAPS)
        !$omp end task
        !$omp taskwait
    end if
end subroutine GET_SUB_NAME(co_copy_rows)

subroutine GET_SUB_NAME(permute_backward_end_co)(in, out, dims, locals, threshold)
!! Completes a backward transpose by placing each neighbor's received rows in the destination pencil.
    INPUT_TYPE,    intent(in) :: in(BUFFER_SPEC)  !! Receive buffer containing the packed data.
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)  !! Destination pencil receiving the unpacked region.
    integer(int32), intent(in) :: dims(:)  !! Logical extents of the destination pencil in Fortran order.
    integer(int32), intent(in) :: locals(:,:)  !! One column per neighbor with x, y, z extents and zero-based input and output displacements.
    integer(int32), intent(in) :: threshold  !! Maximum number of logical elements copied directly in a recursion leaf.
    integer(int32) :: neighbor

    do neighbor = 1, size(locals, dim=2)
        call GET_SUB_NAME(permute_backward_end_pipelined_co)(in, out, dims, locals(:, neighbor), threshold)
    enddo
end subroutine GET_SUB_NAME(permute_backward_end_co)

subroutine GET_SUB_NAME(unpack_forward_pipelined_co)(in, out, dims, locals, threshold)
!! Unpacks one neighbor's message into its region of the destination pencil for a forward transpose.
    INPUT_TYPE,    intent(in) :: in(BUFFER_SPEC)  !! Receive buffer containing the packed data.
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)  !! Destination pencil receiving the unpacked region.
    integer(int32), intent(in) :: dims(:)  !! Logical extents of the destination pencil in Fortran order.
    integer(int32), intent(in) :: locals(BUFFER_SPEC)  !! Neighbor's x, y, z extents followed by zero-based input and output displacements.
    integer(int32), intent(in) :: threshold  !! Maximum number of logical elements copied directly in a recursion leaf.
    integer(int32) :: gran
    integer(int32) :: nx, din, dout
    integer(int32) :: message_pitch
    DECLARE_PLANE_GAPS

    nx = dims(1)
    UNPACK_LAYOUT(locals(size(dims)))

    if ( size(dims) == 2 ) then
        gran = max(threshold, product([locals(1), locals(2)]) / MAX_TASKS)
    !$omp parallel
    !$omp single
        call GET_SUB_NAME(co_unpack_forward_pipelined_2d)(in, out, nx, dims(2), 0, 0, &
            locals(1), locals(2), din, dout, message_pitch, threshold, gran PLANE_GAPS)
    !$omp end single
    !$omp end parallel
    else
        gran = max(threshold, product([locals(1), locals(2), locals(3)]) / MAX_TASKS)
    !$omp parallel
    !$omp single
        call GET_SUB_NAME(co_unpack_forward_pipelined)(in, out, nx, dims(2), dims(3), 0, 0, 0, &
            locals(1), locals(2), locals(3), din, dout, locals(1), message_pitch, threshold, gran PLANE_GAPS)
    !$omp end single
    !$omp end parallel
    endif
end subroutine GET_SUB_NAME(unpack_forward_pipelined_co)

recursive subroutine GET_SUB_NAME(co_unpack_forward_pipelined_2d)(in, out, nx, ny, x0, y0, &
    nxx, nyy, din, dout, fnyy, threshold, gran PLANE_GAPS)
!! Recursively unpacks a 2D message block from (y, x) order into the (x, y) pencil.
    INPUT_TYPE,    intent(in) :: in(BUFFER_SPEC)  !! Receive buffer containing the packed data.
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)  !! Destination pencil receiving the unpacked region.
    integer(int32), intent(in) :: nx  !! Row pitch of the destination pencil in storage elements.
    integer(int32), intent(in) :: ny  !! Full destination pencil extent along y.
    integer(int32), intent(in) :: x0  !! Zero-based x offset of the current block.
    integer(int32), intent(in) :: y0  !! Zero-based y offset of the current block.
    integer(int32), intent(in) :: nxx  !! Extent of the current block along x.
    integer(int32), intent(in) :: nyy  !! Extent of the current block along y.
    integer(int32), intent(in) :: fnyy  !! Pitch of a packed y row in storage elements.
    integer(int32), intent(in) :: din  !! Zero-based displacement in the source buffer, in storage elements.
    integer(int32), intent(in) :: dout  !! Zero-based displacement in the destination buffer, in storage elements.
#ifdef SRC_PLANAR
    integer(int32), intent(in) :: src_gap  !! Distance in real elements from the real to the imaginary component in a source row.
#endif
#ifdef DST_PLANAR
    integer(int32), intent(in) :: dst_gap  !! Distance in real elements from the real to the imaginary component in a destination row.
#endif
    integer(int32), intent(in) :: threshold  !! Maximum number of logical elements copied directly in a recursion leaf.
    integer(int32), intent(in) :: gran  !! Maximum number of logical elements in a final OpenMP task.
    integer(int32) :: x, y, half
    integer(int32) :: iidx, oidx

    if (nxx * nyy <= threshold) then
        do y = y0, y0 + nyy - 1
            do x = x0, x0 + nxx - 1
                iidx = din + x * fnyy + y + 1
                oidx = dout + y * nx + x + 1
                STORE(oidx,iidx)
            end do
        end do
    else if (nxx >= nyy) then
        half = nxx / 2
        !$omp task shared(in, out) final(half * nyy <= gran) mergeable
        call GET_SUB_NAME(co_unpack_forward_pipelined_2d)(in, out, nx, ny, x0,        y0, half,       nyy, din, dout, fnyy, threshold, gran PLANE_GAPS)
        !$omp end task
        !$omp task shared(in, out) final((nxx - half) * nyy <= gran) mergeable
        call GET_SUB_NAME(co_unpack_forward_pipelined_2d)(in, out, nx, ny, x0 + half, y0, nxx - half, nyy, din, dout, fnyy, threshold, gran PLANE_GAPS)
        !$omp end task
        !$omp taskwait
    else
        half = nyy / 2
        !$omp task shared(in, out) final(nxx * half <= gran) mergeable
        call GET_SUB_NAME(co_unpack_forward_pipelined_2d)(in, out, nx, ny, x0, y0,        nxx, half,       din, dout, fnyy, threshold, gran PLANE_GAPS)
        !$omp end task
        !$omp task shared(in, out) final(nxx * (nyy - half) <= gran) mergeable
        call GET_SUB_NAME(co_unpack_forward_pipelined_2d)(in, out, nx, ny, x0, y0 + half, nxx, nyy - half, din, dout, fnyy, threshold, gran PLANE_GAPS)
        !$omp end task
        !$omp taskwait
    end if
end subroutine GET_SUB_NAME(co_unpack_forward_pipelined_2d)

recursive subroutine GET_SUB_NAME(co_unpack_forward_pipelined)(in, out, nx, ny, nz, x0, y0, z0, &
    nxx, nyy, nzz, din, dout, fnxx, fnzz, threshold, gran PLANE_GAPS)
!! Recursively unpacks a 3D message block from (z, x, y) order into the (x, y, z) pencil.
    INPUT_TYPE,    intent(in) :: in(BUFFER_SPEC)  !! Receive buffer containing the packed data.
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)  !! Destination pencil receiving the unpacked region.
    integer(int32), intent(in) :: nx  !! Row pitch of the destination pencil in storage elements.
    integer(int32), intent(in) :: ny  !! Full destination pencil extent along y.
    integer(int32), intent(in) :: nz  !! Full destination pencil extent along z.
    integer(int32), intent(in) :: x0  !! Zero-based x offset of the current block.
    integer(int32), intent(in) :: y0  !! Zero-based y offset of the current block.
    integer(int32), intent(in) :: z0  !! Zero-based z offset of the current block.
    integer(int32), intent(in) :: nxx  !! Extent of the current block along x.
    integer(int32), intent(in) :: nyy  !! Extent of the current block along y.
    integer(int32), intent(in) :: nzz  !! Extent of the current block along z.
    integer(int32), intent(in) :: fnxx  !! Full x extent of the neighbor's message block.
    integer(int32), intent(in) :: fnzz  !! Pitch of a packed z row in storage elements.
    integer(int32), intent(in) :: din  !! Zero-based displacement in the source buffer, in storage elements.
    integer(int32), intent(in) :: dout  !! Zero-based displacement in the destination buffer, in storage elements.
#ifdef SRC_PLANAR
    integer(int32), intent(in) :: src_gap  !! Distance in real elements from the real to the imaginary component in a source row.
#endif
#ifdef DST_PLANAR
    integer(int32), intent(in) :: dst_gap  !! Distance in real elements from the real to the imaginary component in a destination row.
#endif
    integer(int32), intent(in) :: threshold  !! Maximum number of logical elements copied directly in a recursion leaf.
    integer(int32), intent(in) :: gran  !! Maximum number of logical elements in a final OpenMP task.
    integer(int32) :: x, y, z, half
    integer(int32) :: ibase, obase, iidx, oidx, ny_nx, nzz_nxx

    if (nxx * nyy * nzz <= threshold) then
        ny_nx = ny * nx
        nzz_nxx = fnzz * fnxx
        do y = y0, y0 + nyy - 1
            ibase = din + y * nzz_nxx + 1
            obase = dout + y * nx + 1
            do z = z0, z0 + nzz - 1
                iidx = ibase + z
                oidx = obase + z * ny_nx
                do x = x0, x0 + nxx - 1
                    STORE(oidx + x,iidx + x * fnzz)
                end do
            end do
        end do
    else if (nxx >= nyy .and. nxx >= nzz) then
        half = nxx / 2
        !$omp task shared(in, out) final(half * nyy * nzz <= gran) mergeable
        call GET_SUB_NAME(co_unpack_forward_pipelined)(in, out, nx, ny, nz, x0,        y0, z0, &
            half,       nyy, nzz, din, dout, fnxx, fnzz, threshold, gran PLANE_GAPS)
        !$omp end task
        !$omp task shared(in, out) final((nxx - half) * nyy * nzz <= gran) mergeable
        call GET_SUB_NAME(co_unpack_forward_pipelined)(in, out, nx, ny, nz, x0 + half, y0, z0, &
            nxx - half, nyy, nzz, din, dout, fnxx, fnzz, threshold, gran PLANE_GAPS)
        !$omp end task
        !$omp taskwait
    else if (nyy >= nzz) then
        half = nyy / 2
        !$omp task shared(in, out) final(nxx * half * nzz <= gran) mergeable
        call GET_SUB_NAME(co_unpack_forward_pipelined)(in, out, nx, ny, nz, x0, y0,        z0, &
            nxx, half,       nzz, din, dout, fnxx, fnzz, threshold, gran PLANE_GAPS)
        !$omp end task
        !$omp task shared(in, out) final(nxx * (nyy - half) * nzz <= gran) mergeable
        call GET_SUB_NAME(co_unpack_forward_pipelined)(in, out, nx, ny, nz, x0, y0 + half, z0, &
            nxx, nyy - half, nzz, din, dout, fnxx, fnzz, threshold, gran PLANE_GAPS)
        !$omp end task
        !$omp taskwait
    else
        half = nzz / 2
        !$omp task shared(in, out) final(nxx * nyy * half <= gran) mergeable
        call GET_SUB_NAME(co_unpack_forward_pipelined)(in, out, nx, ny, nz, x0, y0, z0,        &
            nxx, nyy, half,       din, dout, fnxx, fnzz, threshold, gran PLANE_GAPS)
        !$omp end task
        !$omp task shared(in, out) final(nxx * nyy * (nzz - half) <= gran) mergeable
        call GET_SUB_NAME(co_unpack_forward_pipelined)(in, out, nx, ny, nz, x0, y0, z0 + half, &
            nxx, nyy, nzz - half, din, dout, fnxx, fnzz, threshold, gran PLANE_GAPS)
        !$omp end task
        !$omp taskwait
    end if
end subroutine GET_SUB_NAME(co_unpack_forward_pipelined)

subroutine GET_SUB_NAME(unpack_forward_co)(in, out, dims, locals, threshold)
!! Unpacks all received messages into the destination pencil for a forward transpose.
    INPUT_TYPE,    intent(in) :: in(BUFFER_SPEC)  !! Receive buffer containing the packed data.
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)  !! Destination pencil receiving the unpacked region.
    integer(int32), intent(in) :: dims(:)  !! Logical extents of the destination pencil in Fortran order.
    integer(int32), intent(in) :: locals(:,:)  !! One column per neighbor with x, y, z extents and zero-based input and output displacements.
    integer(int32), intent(in) :: threshold  !! Maximum number of logical elements copied directly in a recursion leaf.
    integer(int32) :: neighbor

    do neighbor = 1, size(locals, dim=2)
        call GET_SUB_NAME(unpack_forward_pipelined_co)(in, out, dims, locals(:, neighbor), threshold)
    enddo
end subroutine GET_SUB_NAME(unpack_forward_co)

subroutine GET_SUB_NAME(unpack_backward_pipelined_co)(in, out, dims, locals, threshold)
!! Unpacks one neighbor's 3D message into the destination pencil for a backward transpose.
    INPUT_TYPE,    intent(in) :: in(BUFFER_SPEC)  !! Receive buffer containing the packed data.
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)  !! Destination pencil receiving the unpacked region.
    integer(int32), intent(in) :: dims(:)  !! Logical extents of the destination pencil in Fortran order.
    integer(int32), intent(in) :: locals(BUFFER_SPEC)  !! Neighbor's x, y, z extents followed by zero-based input and output displacements.
    integer(int32), intent(in) :: threshold  !! Maximum number of logical elements copied directly in a recursion leaf.
    integer(int32) :: gran
    integer(int32) :: nx, din, dout
    integer(int32) :: message_pitch
    DECLARE_PLANE_GAPS

    nx = dims(1)
    UNPACK_LAYOUT(locals(2))

    gran = max(threshold, product([locals(1), locals(2), locals(3)]) / MAX_TASKS)
!$omp parallel
!$omp single
    call GET_SUB_NAME(co_unpack_backward_pipelined)(in, out, nx, dims(2), dims(3), 0, 0, 0, &
        locals(1), locals(2), locals(3), din, dout, message_pitch, locals(3), threshold, gran PLANE_GAPS)
!$omp end single
!$omp end parallel
end subroutine GET_SUB_NAME(unpack_backward_pipelined_co)

recursive subroutine GET_SUB_NAME(co_unpack_backward_pipelined)(in, out, nx, ny, nz, x0, y0, z0, &
    nxx, nyy, nzz, din, dout, fnyy, fnzz, threshold, gran PLANE_GAPS)
!! Recursively unpacks a 3D message block from (y, z, x) order into the (x, y, z) pencil.
    INPUT_TYPE,    intent(in) :: in(BUFFER_SPEC)  !! Receive buffer containing the packed data.
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)  !! Destination pencil receiving the unpacked region.
    integer(int32), intent(in) :: nx  !! Row pitch of the destination pencil in storage elements.
    integer(int32), intent(in) :: ny  !! Full destination pencil extent along y.
    integer(int32), intent(in) :: nz  !! Full destination pencil extent along z.
    integer(int32), intent(in) :: x0  !! Zero-based x offset of the current block.
    integer(int32), intent(in) :: y0  !! Zero-based y offset of the current block.
    integer(int32), intent(in) :: z0  !! Zero-based z offset of the current block.
    integer(int32), intent(in) :: nxx  !! Extent of the current block along x.
    integer(int32), intent(in) :: nyy  !! Extent of the current block along y.
    integer(int32), intent(in) :: nzz  !! Extent of the current block along z.
    integer(int32), intent(in) :: fnyy  !! Pitch of a packed y row in storage elements.
    integer(int32), intent(in) :: fnzz  !! Full z extent of the neighbor's message block.
    integer(int32), intent(in) :: din  !! Zero-based displacement in the source buffer, in storage elements.
    integer(int32), intent(in) :: dout  !! Zero-based displacement in the destination buffer, in storage elements.
#ifdef SRC_PLANAR
    integer(int32), intent(in) :: src_gap  !! Distance in real elements from the real to the imaginary component in a source row.
#endif
#ifdef DST_PLANAR
    integer(int32), intent(in) :: dst_gap  !! Distance in real elements from the real to the imaginary component in a destination row.
#endif
    integer(int32), intent(in) :: threshold  !! Maximum number of logical elements copied directly in a recursion leaf.
    integer(int32), intent(in) :: gran  !! Maximum number of logical elements in a final OpenMP task.
    integer(int32) :: x, y, z, half
    integer(int32) :: ibase, obase, iidx, oidx, ny_nx, nzz_nyy

    if (nxx * nyy * nzz <= threshold) then
        ny_nx = ny * nx
        nzz_nyy = fnzz * fnyy
        do z = z0, z0 + nzz - 1
            ibase = din + 1 + z * fnyy
            obase = dout + 1 + z * ny_nx
            do y = y0, y0 + nyy - 1
                iidx = ibase + y
                oidx = obase + y * nx
                do x = x0, x0 + nxx - 1
                    STORE(oidx + x,iidx + x * nzz_nyy)
                end do
            end do
        end do
    else if (nxx >= nyy .and. nxx >= nzz) then
        half = nxx / 2
        !$omp task shared(in, out) final(half * nyy * nzz <= gran) mergeable
        call GET_SUB_NAME(co_unpack_backward_pipelined)(in, out, nx, ny, nz, x0,        y0, z0, &
            half,       nyy, nzz, din, dout, fnyy, fnzz, threshold, gran PLANE_GAPS)
        !$omp end task
        !$omp task shared(in, out) final((nxx - half) * nyy * nzz <= gran) mergeable
        call GET_SUB_NAME(co_unpack_backward_pipelined)(in, out, nx, ny, nz, x0 + half, y0, z0, &
            nxx - half, nyy, nzz, din, dout, fnyy, fnzz, threshold, gran PLANE_GAPS)
        !$omp end task
        !$omp taskwait
    else if (nyy >= nzz) then
        half = nyy / 2
        !$omp task shared(in, out) final(nxx * half * nzz <= gran) mergeable
        call GET_SUB_NAME(co_unpack_backward_pipelined)(in, out, nx, ny, nz, x0, y0,        z0, &
            nxx, half,       nzz, din, dout, fnyy, fnzz, threshold, gran PLANE_GAPS)
        !$omp end task
        !$omp task shared(in, out) final(nxx * (nyy - half) * nzz <= gran) mergeable
        call GET_SUB_NAME(co_unpack_backward_pipelined)(in, out, nx, ny, nz, x0, y0 + half, z0, &
            nxx, nyy - half, nzz, din, dout, fnyy, fnzz, threshold, gran PLANE_GAPS)
        !$omp end task
        !$omp taskwait
    else
        half = nzz / 2
        !$omp task shared(in, out) final(nxx * nyy * half <= gran) mergeable
        call GET_SUB_NAME(co_unpack_backward_pipelined)(in, out, nx, ny, nz, x0, y0, z0,        &
            nxx, nyy, half,       din, dout, fnyy, fnzz, threshold, gran PLANE_GAPS)
        !$omp end task
        !$omp task shared(in, out) final(nxx * nyy * (nzz - half) <= gran) mergeable
        call GET_SUB_NAME(co_unpack_backward_pipelined)(in, out, nx, ny, nz, x0, y0, z0 + half, &
            nxx, nyy, nzz - half, din, dout, fnyy, fnzz, threshold, gran PLANE_GAPS)
        !$omp end task
        !$omp taskwait
    end if
end subroutine GET_SUB_NAME(co_unpack_backward_pipelined)

subroutine GET_SUB_NAME(unpack_backward_co)(in, out, dims, locals, threshold)
!! Unpacks all received messages into the destination pencil for a backward transpose.
    INPUT_TYPE,    intent(in) :: in(BUFFER_SPEC)  !! Receive buffer containing the packed data.
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)  !! Destination pencil receiving the unpacked region.
    integer(int32), intent(in) :: dims(:)  !! Logical extents of the destination pencil in Fortran order.
    integer(int32), intent(in) :: locals(:,:)  !! One column per neighbor with x, y, z extents and zero-based input and output displacements.
    integer(int32), intent(in) :: threshold  !! Maximum number of logical elements copied directly in a recursion leaf.
    integer(int32) :: neighbor

    do neighbor = 1, size(locals, dim=2)
        call GET_SUB_NAME(unpack_backward_pipelined_co)(in, out, dims, locals(:, neighbor), threshold)
    enddo
end subroutine GET_SUB_NAME(unpack_backward_co)

subroutine GET_SUB_NAME(pack_forward_co)(in, out, dims, locals, threshold)
!! Packs one neighbor's region of a 2D or 3D pencil in forward transpose order.
    INPUT_TYPE,    intent(in) :: in(BUFFER_SPEC)  !! Source pencil containing the region to send.
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)  !! Send buffer for the packed region.
    integer(int32), intent(in) :: dims(:)  !! Logical extents of the source pencil in Fortran order.
    integer(int32), intent(in) :: locals(BUFFER_SPEC)  !! Neighbor's x, y, z extents followed by zero-based input and output displacements.
    integer(int32), intent(in) :: threshold  !! Maximum number of logical elements copied directly in a recursion leaf.
    integer(int32) :: gran
    integer(int32) :: nx, din, dout
    integer(int32) :: message_pitch
    DECLARE_PLANE_GAPS

    if (any(locals(1:3) == 0)) return

    nx = dims(1)
    PACK_LAYOUT(locals(2))

    if ( size(dims) == 2 ) then
        gran = max(threshold, product([locals(1), locals(2)]) / MAX_TASKS)
    !$omp parallel
    !$omp single
        call GET_SUB_NAME(co_pack_forward_2d)(in, out, nx, dims(2), 0, 0, &
            locals(1), locals(2), din, dout, message_pitch, threshold, gran PLANE_GAPS)
    !$omp end single
    !$omp end parallel
    else
        gran = max(threshold, product([locals(1), locals(2), locals(3)]) / MAX_TASKS)
    !$omp parallel
    !$omp single
        call GET_SUB_NAME(co_pack_forward)(in, out, nx, dims(2), dims(3), 0, 0, 0, &
            locals(1), locals(2), locals(3), din, dout, message_pitch, locals(3), threshold, gran PLANE_GAPS)
    !$omp end single
    !$omp end parallel
    endif
end subroutine GET_SUB_NAME(pack_forward_co)

recursive subroutine GET_SUB_NAME(co_pack_forward_2d)(in, out, nx, ny, x0, y0, &
    nxx, nyy, din, dout, fnyy, threshold, gran PLANE_GAPS)
!! Recursively packs a rectangular pencil block in (y, x) message order.
    INPUT_TYPE,    intent(in) :: in(BUFFER_SPEC)  !! Source pencil containing the region to send.
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)  !! Send buffer for the packed region.
    integer(int32), intent(in) :: nx  !! Row pitch of the source pencil in storage elements.
    integer(int32), intent(in) :: ny  !! Full source pencil extent along y.
    integer(int32), intent(in) :: x0  !! Zero-based x offset of the current block.
    integer(int32), intent(in) :: y0  !! Zero-based y offset of the current block.
    integer(int32), intent(in) :: nxx  !! Extent of the current block along x.
    integer(int32), intent(in) :: nyy  !! Extent of the current block along y.
    integer(int32), intent(in) :: fnyy  !! Pitch of a packed y row in storage elements.
    integer(int32), intent(in) :: din  !! Zero-based displacement in the source buffer, in storage elements.
    integer(int32), intent(in) :: dout  !! Zero-based displacement in the destination buffer, in storage elements.
#ifdef SRC_PLANAR
    integer(int32), intent(in) :: src_gap  !! Distance in real elements from the real to the imaginary component in a source row.
#endif
#ifdef DST_PLANAR
    integer(int32), intent(in) :: dst_gap  !! Distance in real elements from the real to the imaginary component in a destination row.
#endif
    integer(int32), intent(in) :: threshold  !! Maximum number of logical elements copied directly in a recursion leaf.
    integer(int32), intent(in) :: gran  !! Maximum number of logical elements in a final OpenMP task.
    integer(int32) :: x, y, half
    integer(int32) :: iidx, oidx

    if (nxx * nyy <= threshold) then
        do x = x0, x0 + nxx - 1
            do y = y0, y0 + nyy - 1
                iidx = din + y * nx + x + 1
                oidx = dout + x * fnyy + y + 1
                STORE(oidx,iidx)
            end do
        end do
    else if (nxx >= nyy) then
        half = nxx / 2
        !$omp task shared(in, out) final(half * nyy <= gran) mergeable
        call GET_SUB_NAME(co_pack_forward_2d)(in, out, nx, ny, x0,        y0, half,       nyy, din, dout, fnyy, threshold, gran PLANE_GAPS)
        !$omp end task
        !$omp task shared(in, out) final((nxx - half) * nyy <= gran) mergeable
        call GET_SUB_NAME(co_pack_forward_2d)(in, out, nx, ny, x0 + half, y0, nxx - half, nyy, din, dout, fnyy, threshold, gran PLANE_GAPS)
        !$omp end task
        !$omp taskwait
    else
        half = nyy / 2
        !$omp task shared(in, out) final(nxx * half <= gran) mergeable
        call GET_SUB_NAME(co_pack_forward_2d)(in, out, nx, ny, x0, y0,        nxx, half,       din, dout, fnyy, threshold, gran PLANE_GAPS)
        !$omp end task
        !$omp task shared(in, out) final(nxx * (nyy - half) <= gran) mergeable
        call GET_SUB_NAME(co_pack_forward_2d)(in, out, nx, ny, x0, y0 + half, nxx, nyy - half, din, dout, fnyy, threshold, gran PLANE_GAPS)
        !$omp end task
        !$omp taskwait
    end if
end subroutine GET_SUB_NAME(co_pack_forward_2d)

recursive subroutine GET_SUB_NAME(co_pack_forward)(in, out, nx, ny, nz, x0, y0, z0, &
    nxx, nyy, nzz, din, dout, fnyy, fnzz, threshold, gran PLANE_GAPS)
!! Recursively packs a 3D pencil block in (y, z, x) message order.
    INPUT_TYPE,    intent(in) :: in(BUFFER_SPEC)  !! Source pencil containing the region to send.
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)  !! Send buffer for the packed region.
    integer(int32), intent(in) :: nx  !! Row pitch of the source pencil in storage elements.
    integer(int32), intent(in) :: ny  !! Full source pencil extent along y.
    integer(int32), intent(in) :: nz  !! Full source pencil extent along z.
    integer(int32), intent(in) :: x0  !! Zero-based x offset of the current block.
    integer(int32), intent(in) :: y0  !! Zero-based y offset of the current block.
    integer(int32), intent(in) :: z0  !! Zero-based z offset of the current block.
    integer(int32), intent(in) :: nxx  !! Extent of the current block along x.
    integer(int32), intent(in) :: nyy  !! Extent of the current block along y.
    integer(int32), intent(in) :: nzz  !! Extent of the current block along z.
    integer(int32), intent(in) :: fnyy  !! Pitch of a packed y row in storage elements.
    integer(int32), intent(in) :: fnzz  !! Full z extent of the neighbor's message block.
    integer(int32), intent(in) :: din  !! Zero-based displacement in the source buffer, in storage elements.
    integer(int32), intent(in) :: dout  !! Zero-based displacement in the destination buffer, in storage elements.
#ifdef SRC_PLANAR
    integer(int32), intent(in) :: src_gap  !! Distance in real elements from the real to the imaginary component in a source row.
#endif
#ifdef DST_PLANAR
    integer(int32), intent(in) :: dst_gap  !! Distance in real elements from the real to the imaginary component in a destination row.
#endif
    integer(int32), intent(in) :: threshold  !! Maximum number of logical elements copied directly in a recursion leaf.
    integer(int32), intent(in) :: gran  !! Maximum number of logical elements in a final OpenMP task.
    integer(int32) :: x, y, z, half
    integer(int32) :: ibase, obase, iidx, oidx, nx_ny, nyy_nzz

    if (nxx * nyy * nzz <= threshold) then
        ! Base case: pack forward with write access
        nx_ny = nx * ny
        nyy_nzz = fnyy * fnzz
        do z = z0, z0 + nzz - 1
            obase = dout + z * fnyy + 1
            ibase = din + z * nx_ny + 1
            do x = x0, x0 + nxx - 1
                iidx = ibase + x
                oidx = obase + x * nyy_nzz
                do y = y0, y0 + nyy - 1
                    STORE(oidx + y,iidx + y * nx)
                end do
            end do
        end do
    else if (nxx >= nyy .and. nxx >= nzz) then
        half = nxx / 2
        !$omp task shared(in, out) final(half * nyy * nzz <= gran) mergeable
        call GET_SUB_NAME(co_pack_forward)(in, out, nx, ny, nz, x0,        y0, z0, &
            half,       nyy, nzz, din, dout, fnyy, fnzz, threshold, gran PLANE_GAPS)
        !$omp end task
        !$omp task shared(in, out) final((nxx - half) * nyy * nzz <= gran) mergeable
        call GET_SUB_NAME(co_pack_forward)(in, out, nx, ny, nz, x0 + half, y0, z0, &
            nxx - half, nyy, nzz, din, dout, fnyy, fnzz, threshold, gran PLANE_GAPS)
        !$omp end task
        !$omp taskwait
    else if (nyy >= nzz) then
        half = nyy / 2
        !$omp task shared(in, out) final(nxx * half * nzz <= gran) mergeable
        call GET_SUB_NAME(co_pack_forward)(in, out, nx, ny, nz, x0, y0,        z0, &
            nxx, half,       nzz, din, dout, fnyy, fnzz, threshold, gran PLANE_GAPS)
        !$omp end task
        !$omp task shared(in, out) final(nxx * (nyy - half) * nzz <= gran) mergeable
        call GET_SUB_NAME(co_pack_forward)(in, out, nx, ny, nz, x0, y0 + half, z0, &
            nxx, nyy - half, nzz, din, dout, fnyy, fnzz, threshold, gran PLANE_GAPS)
        !$omp end task
        !$omp taskwait
    else
        half = nzz / 2
        !$omp task shared(in, out) final(nxx * nyy * half <= gran) mergeable
        call GET_SUB_NAME(co_pack_forward)(in, out, nx, ny, nz, x0, y0, z0,        &
            nxx, nyy, half,       din, dout, fnyy, fnzz, threshold, gran PLANE_GAPS)
        !$omp end task
        !$omp task shared(in, out) final(nxx * nyy * (nzz - half) <= gran) mergeable
        call GET_SUB_NAME(co_pack_forward)(in, out, nx, ny, nz, x0, y0, z0 + half, &
            nxx, nyy, nzz - half, din, dout, fnyy, fnzz, threshold, gran PLANE_GAPS)
        !$omp end task
        !$omp taskwait
    end if
end subroutine GET_SUB_NAME(co_pack_forward)

subroutine GET_SUB_NAME(pack_backward_co)(in, out, dims, locals, threshold)
!! Packs one neighbor's region of a 3D pencil in backward transpose order.
    INPUT_TYPE,    intent(in) :: in(BUFFER_SPEC)  !! Source pencil containing the region to send.
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)  !! Send buffer for the packed region.
    integer(int32), intent(in) :: dims(:)  !! Logical extents of the source pencil in Fortran order.
    integer(int32), intent(in) :: locals(BUFFER_SPEC)  !! Neighbor's x, y, z extents followed by zero-based input and output displacements.
    integer(int32), intent(in) :: threshold  !! Maximum number of logical elements copied directly in a recursion leaf.
    integer(int32) :: gran
    integer(int32) :: nx, din, dout
    integer(int32) :: message_pitch
    DECLARE_PLANE_GAPS

    if (any(locals(1:3) == 0)) return

    nx = dims(1)
    PACK_LAYOUT(locals(3))

    gran = max(threshold, product([locals(1), locals(2), locals(3)]) / MAX_TASKS)
!$omp parallel
!$omp single
    call GET_SUB_NAME(co_pack_backward)(in, out, nx, dims(2), dims(3), 0, 0, 0, &
        locals(1), locals(2), locals(3), din, dout, locals(1), message_pitch, threshold, gran PLANE_GAPS)
!$omp end single
!$omp end parallel
end subroutine GET_SUB_NAME(pack_backward_co)

recursive subroutine GET_SUB_NAME(co_pack_backward)(in, out, nx, ny, nz, x0, y0, z0, &
    nxx, nyy, nzz, din, dout, fnxx, fnzz, threshold, gran PLANE_GAPS)
!! Recursively packs a 3D pencil block in (z, x, y) message order.
    INPUT_TYPE,    intent(in) :: in(BUFFER_SPEC)  !! Source pencil containing the region to send.
    OUTPUT_TYPE,    intent(inout) :: out(BUFFER_SPEC)  !! Send buffer for the packed region.
    integer(int32), intent(in) :: nx  !! Row pitch of the source pencil in storage elements.
    integer(int32), intent(in) :: ny  !! Full source pencil extent along y.
    integer(int32), intent(in) :: nz  !! Full source pencil extent along z.
    integer(int32), intent(in) :: x0  !! Zero-based x offset of the current block.
    integer(int32), intent(in) :: y0  !! Zero-based y offset of the current block.
    integer(int32), intent(in) :: z0  !! Zero-based z offset of the current block.
    integer(int32), intent(in) :: nxx  !! Extent of the current block along x.
    integer(int32), intent(in) :: nyy  !! Extent of the current block along y.
    integer(int32), intent(in) :: nzz  !! Extent of the current block along z.
    integer(int32), intent(in) :: fnxx  !! Full x extent of the neighbor's message block.
    integer(int32), intent(in) :: fnzz  !! Pitch of a packed z row in storage elements.
    integer(int32), intent(in) :: din  !! Zero-based displacement in the source buffer, in storage elements.
    integer(int32), intent(in) :: dout  !! Zero-based displacement in the destination buffer, in storage elements.
#ifdef SRC_PLANAR
    integer(int32), intent(in) :: src_gap  !! Distance in real elements from the real to the imaginary component in a source row.
#endif
#ifdef DST_PLANAR
    integer(int32), intent(in) :: dst_gap  !! Distance in real elements from the real to the imaginary component in a destination row.
#endif
    integer(int32), intent(in) :: threshold  !! Maximum number of logical elements copied directly in a recursion leaf.
    integer(int32), intent(in) :: gran  !! Maximum number of logical elements in a final OpenMP task.
    integer(int32) :: x, y, z, half
    integer(int32) :: ibase, obase, nx_ny, nzz_nxx, iidx, oidx

    if (nxx * nyy * nzz <= threshold) then
        ! Base case: pack backward with write access
        nx_ny = nx * ny
        nzz_nxx = fnzz * fnxx
        do y = y0, y0 + nyy - 1
            obase = dout + y * nzz_nxx + 1
            ibase = din + y * nx + 1
            do x = x0, x0 + nxx - 1
                oidx = obase + x * fnzz
                iidx = ibase + x
                do z = z0, z0 + nzz - 1
                    STORE(oidx + z,iidx + z * nx_ny)
                end do
            end do
        end do
    else if (nxx >= nyy .and. nxx >= nzz) then
        half = nxx / 2
        !$omp task shared(in, out) final(half * nyy * nzz <= gran) mergeable
        call GET_SUB_NAME(co_pack_backward)(in, out, nx, ny, nz, x0,        y0, z0, &
            half,      nyy, nzz, din, dout, fnxx, fnzz, threshold, gran PLANE_GAPS)
        !$omp end task
        !$omp task shared(in, out) final((nxx - half) * nyy * nzz <= gran) mergeable
        call GET_SUB_NAME(co_pack_backward)(in, out, nx, ny, nz, x0 + half, y0, z0, &
            nxx - half, nyy, nzz, din, dout, fnxx, fnzz, threshold, gran PLANE_GAPS)
        !$omp end task
        !$omp taskwait
    else if (nyy >= nzz) then
        half = nyy / 2
        !$omp task shared(in, out) final(nxx * half * nzz <= gran) mergeable
        call GET_SUB_NAME(co_pack_backward)(in, out, nx, ny, nz, x0, y0,        z0, &
            nxx, half,      nzz, din, dout, fnxx, fnzz, threshold, gran PLANE_GAPS)
        !$omp end task
        !$omp task shared(in, out) final(nxx * (nyy - half) * nzz <= gran) mergeable
        call GET_SUB_NAME(co_pack_backward)(in, out, nx, ny, nz, x0, y0 + half, z0, &
            nxx, nyy - half, nzz, din, dout, fnxx, fnzz, threshold, gran PLANE_GAPS)
        !$omp end task
        !$omp taskwait
    else
        half = nzz / 2
        !$omp task shared(in, out) final(nxx * nyy * half <= gran) mergeable
        call GET_SUB_NAME(co_pack_backward)(in, out, nx, ny, nz, x0, y0, z0,        &
            nxx, nyy, half,      din, dout, fnxx, fnzz, threshold, gran PLANE_GAPS)
        !$omp end task
        !$omp task shared(in, out) final(nxx * nyy * (nzz - half) <= gran) mergeable
        call GET_SUB_NAME(co_pack_backward)(in, out, nx, ny, nz, x0, y0, z0 + half, &
            nxx, nyy, nzz - half, din, dout, fnxx, fnzz, threshold, gran PLANE_GAPS)
        !$omp end task
        !$omp taskwait
    end if
end subroutine GET_SUB_NAME(co_pack_backward)


#undef PLANE_GAPS
#undef MAX_TASKS
