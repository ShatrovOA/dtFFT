!------------------------------------------------------------------------------------------------
! Copyright (c) 2021 - 2025, Oleg Shatrov
! All rights reserved.
! This file is part of dtFFT library.

! dtFFT is free software: you can redistribute it and/or modify
! it under the terms of the GNU General Public License as published by
! the Free Software Foundation, either version 3 of the License, or
! (at your option) any later version.

! dtFFT is distributed in the hope that it will be useful,
! but WITHOUT ANY WARRANTY; without even the implied warranty of
! MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
! GNU General Public License for more details.

! You should have received a copy of the GNU General Public License
! along with this program.  If not, see <https://www.gnu.org/licenses/>.
!------------------------------------------------------------------------------------------------
#include "dtfft_config.h"
program test_r2r_2d
use iso_fortran_env
use dtfft
use test_suite, only: test_suite_t, check_r2r_transpose_roundtrip
#include "_dtfft_cuda.h"
#include "_dtfft_mpi.h"
#include "dtfft.f03"
implicit none
    integer(int32), parameter :: AXIS_X = 1, AXIS_Y = 2, AXIS_Z = 4
    character(len=1), parameter :: AXIS_NAMES(3) = ["X", "Y", "Z"]
    integer(int32), parameter :: PARTITION_CASES(8) = &
        [0, AXIS_X, AXIS_Y, AXIS_Z, AXIS_X + AXIS_Y, AXIS_X + AXIS_Z, &
         AXIS_Y + AXIS_Z, AXIS_X + AXIS_Y + AXIS_Z]
    character(len=4), parameter :: PARTITION_NAMES(8) = &
        [character(len=4) :: "none", "X", "Y", "Z", "XY", "XZ", "YZ", "XYZ"]
    integer(int32) :: comm_size, comm_rank, ierr, case_index, backend_id
    type(dtfft_plan_r2r_t) :: plan
    integer(int32) :: lbounds(3), sizes(3), global_dims(3), process_dims(3)
    integer(int32) :: starts_4d(4), counts_4d(4)
    type(dtfft_pencil_t) :: pencil
    integer(int32), pointer :: dims(:)
    type(test_suite_t) :: test
    type(dtfft_config_t) :: config
    type(dtfft_backend_t) :: backends(3)

    call test%create("Pencil plan creation")

    call MPI_Comm_size(MPI_COMM_WORLD, comm_size, ierr)
    call MPI_Comm_rank(MPI_COMM_WORLD, comm_rank, ierr)

    config = dtfft_config_t(enable_fourier_reshape=.true.)
    ! config%enable_fourier_reshape = .true.
    call dtfft_set_config(config)

    call plan%create(pencil, effort=DTFFT_PATIENT, error_code=ierr)
    call test%check("Pencil not created", ierr, DTFFT_ERROR_PENCIL_NOT_INITIALIZED)

    call test_invalid_array_shapes()
    do case_index = 1, size(PARTITION_CASES)
        call test_partition_case(PARTITION_CASES(case_index), trim(PARTITION_NAMES(case_index)))
    enddo
    call test_zero_sized_slabs()

    backends = [DTFFT_BACKEND_MPI_DATATYPE, DTFFT_BACKEND_MPI_P2P, DTFFT_BACKEND_MPI_P2P_FUSED]
    do backend_id = 1, size(backends)
        ! Exercise both transpose stages and the final reshape when the plan supports it.
        config = dtfft_config_t(enable_z_slab=.false., enable_fourier_reshape=.true., backend=backends(backend_id), reshape_backend=backends(backend_id))
        call dtfft_set_config(config)
        do case_index = 2, size(PARTITION_CASES)
            call test_weighted_transpose(PARTITION_CASES(case_index), "weighted "//trim(PARTITION_NAMES(case_index)))
        enddo
    enddo

    if ( comm_size == 6 ) call test_weighted_x_to_yz()

    call test%finalize()
contains
    subroutine test_invalid_array_shapes()
        call set_partition([1, 1, 1])
        pencil = dtfft_pencil_t(lbounds(1:2), sizes)
        call plan%create(pencil, effort=DTFFT_PATIENT, error_code=ierr)
        call test%check("Pencil arrays size mismatch", ierr, DTFFT_ERROR_PENCIL_ARRAYS_SIZE_MISMATCH)

        pencil = dtfft_pencil_t(lbounds(1:1), sizes(1:1))
        call plan%create(pencil, effort=DTFFT_PATIENT, error_code=ierr)
        call test%check("Pencil too few dimensions", ierr, DTFFT_ERROR_PENCIL_ARRAYS_INVALID_SIZES)

        starts_4d = 0
        counts_4d = 4
        pencil = dtfft_pencil_t(starts_4d, counts_4d)
        call plan%create(pencil, effort=DTFFT_PATIENT, error_code=ierr)
        call test%check("Pencil too many dimensions", ierr, DTFFT_ERROR_PENCIL_ARRAYS_INVALID_SIZES)
    end subroutine test_invalid_array_shapes

    subroutine test_partition_case(axis_mask, case_name)
        integer(int32), intent(in) :: axis_mask
        character(len=*), intent(in) :: case_name
        integer(int32) :: d, changed_axis, count_axis
        integer(int32) :: case_global_dims(3), case_process_dims(3)
        logical :: possible

        call make_process_grid(axis_mask, case_process_dims, possible)
        if ( .not. possible ) return
        if ( axis_mask == 0 .and. comm_size /= 1 ) return
        call set_partition(case_process_dims)
        case_global_dims = global_dims

        do d = 1, 3
            call set_partition(case_process_dims)
            if ( comm_rank == 0 ) lbounds(d) = -1
            pencil = dtfft_pencil_t(lbounds, sizes)
            call plan%create(pencil, effort=DTFFT_PATIENT, error_code=ierr)
            call test%check(trim(case_name)//": negative start", ierr, DTFFT_ERROR_PENCIL_INVALID_STARTS)

            call set_partition(case_process_dims)
            if ( comm_rank == 0 ) sizes(d) = -1
            pencil = dtfft_pencil_t(lbounds, sizes)
            call plan%create(pencil, effort=DTFFT_PATIENT, error_code=ierr)
            call test%check(trim(case_name)//": negative count", ierr, DTFFT_ERROR_PENCIL_INVALID_COUNTS)
        enddo

        if ( comm_size > 1 ) then
            call set_partition(case_process_dims)
            if ( comm_rank == 1 ) lbounds = 0
            pencil = dtfft_pencil_t(lbounds, sizes)
            call plan%create(pencil, effort=DTFFT_PATIENT, error_code=ierr)
            call test%check(trim(case_name)//": full overlap", ierr, DTFFT_ERROR_PENCIL_OVERLAP)

            call set_partition(case_process_dims)
            changed_axis = first_nonzero_coordinate(case_process_dims, 1)
            if ( comm_rank == 1 ) lbounds(changed_axis) = lbounds(changed_axis) - 1
            pencil = dtfft_pencil_t(lbounds, sizes)
            call plan%create(pencil, effort=DTFFT_PATIENT, error_code=ierr)
            call test%check(trim(case_name)//": partial overlap", ierr, DTFFT_ERROR_PENCIL_OVERLAP)

            call set_partition(case_process_dims)
            changed_axis = first_active_axis(case_process_dims)
            count_axis = 1
            if ( count_axis == changed_axis ) count_axis = 2
            if ( comm_rank == 0 ) sizes(count_axis) = sizes(count_axis) - 1
            pencil = dtfft_pencil_t(lbounds, sizes)
            call plan%create(pencil, effort=DTFFT_PATIENT, error_code=ierr)
            call test%check(trim(case_name)//": shape mismatch", ierr, DTFFT_ERROR_PENCIL_SHAPE_MISMATCH)

            call set_partition(case_process_dims)
            changed_axis = first_active_axis(case_process_dims)
            if ( coordinate(changed_axis, case_process_dims) >= 1 ) &
                lbounds(changed_axis) = lbounds(changed_axis) + 1
            pencil = dtfft_pencil_t(lbounds, sizes)
            call plan%create(pencil, effort=DTFFT_PATIENT, error_code=ierr)
            call test%check(trim(case_name)//": discontinuous", ierr, DTFFT_ERROR_PENCIL_NOT_CONTINUOUS)
        endif

        call set_partition(case_process_dims)
        pencil = dtfft_pencil_t(lbounds, sizes)
        call plan%create(pencil, effort=DTFFT_PATIENT, error_code=ierr)
        call test%check(trim(case_name)//": valid partition", ierr, DTFFT_SUCCESS)
        call plan%get_dims(dims, error_code=ierr)
        call test%check(trim(case_name)//": get_dims", ierr, DTFFT_SUCCESS)
        call test%assert_false(trim(case_name)//": global dimensions", any(dims /= case_global_dims))
        call check_r2r_transpose_roundtrip(test, plan, trim(case_name), case_global_dims)
        call plan%destroy()
    end subroutine test_partition_case

    subroutine test_zero_sized_slabs()
        integer(int32) :: d, global_size, base, remainder, rank
        integer(int32) :: expected_dims(3)

        if ( comm_size <= 1 ) return
        do d = 1, 3
            global_size = max(1, comm_size / 2)
            lbounds = 0
            sizes = [4, 4, 4]
            sizes(d) = 0
            base = global_size / comm_size
            remainder = mod(global_size, comm_size)
            do rank = 0, comm_rank - 1
                lbounds(d) = lbounds(d) + base + merge(1, 0, rank >= comm_size - remainder)
            enddo
            sizes(d) = base + merge(1, 0, comm_rank >= comm_size - remainder)
            expected_dims = [4, 4, 4]
            expected_dims(d) = global_size

            pencil = dtfft_pencil_t(lbounds, sizes)
            call plan%create(pencil, effort=DTFFT_PATIENT, error_code=ierr)
            call test%check("zero-sized slabs: plan", ierr, DTFFT_SUCCESS)
            call plan%get_dims(dims, error_code=ierr)
            call test%check("zero-sized slabs: get_dims", ierr, DTFFT_SUCCESS)
            call test%assert_false("zero-sized slabs: global dimensions", any(dims /= expected_dims))
            call check_r2r_transpose_roundtrip(test, plan, "zero-sized "//AXIS_NAMES(d)//" slabs", expected_dims)
            call plan%destroy()
        enddo
    end subroutine test_zero_sized_slabs

    subroutine test_weighted_transpose(axis_mask, case_name)
        integer(int32), intent(in) :: axis_mask
        character(len=*), intent(in) :: case_name
        type(dtfft_layout_t), parameter :: LAYOUTS(3) = &
            [DTFFT_LAYOUT_X_PENCILS, DTFFT_LAYOUT_Y_PENCILS, DTFFT_LAYOUT_Z_PENCILS]
        integer(int32) :: grid(3), weight_sum(3), case_dims(3), extent, min_extent
        integer(int32) :: axis, coord, unit_width, failures
        integer(int64) :: input_volume, tolerance
        logical :: possible
        type(dtfft_pencil_t) :: layout
        TYPE_MPI_COMM :: cart_comm

        call make_process_grid(axis_mask, grid, possible)
        if ( .not. possible ) return

        ! Use a 3:1 width ratio on each distributed axis. Choose lengths divisible by
        ! the weight sums so the layout can preserve volume even when X is folded into Z.
        weight_sum = merge(grid + 2, 1, grid > 1)
        extent = product(weight_sum)
        ! Keep the smallest Z slab wide enough to absorb the X ranks in the reshape.
        min_extent = max(16, 4 * grid(1) * weight_sum(3) + 1)
        extent = extent * ((min_extent + extent - 1) / extent)
        case_dims = extent
        if ( axis_mask == AXIS_Z ) case_dims(2) = extent + 1 ! Also exercise rounding.
        lbounds = 0
        sizes = case_dims
        do axis = 1, 3
            if ( grid(axis) == 1 ) cycle
            coord = coordinate(axis, grid)
            unit_width = case_dims(axis) / weight_sum(axis)
            sizes(axis) = merge(3, 1, coord == 0) * unit_width
            if ( coord > 0 ) lbounds(axis) = (coord + 2) * unit_width
        enddo
        input_volume = product(int(sizes, int64))

        pencil = dtfft_pencil_t(lbounds, sizes)
        ! Fold the X ranks into Z so the expected local volumes are independent of the platform's grid heuristic.
        call MPI_Cart_create(MPI_COMM_WORLD, 3, [1, grid(2), grid(1) * grid(3)], &
                             [.false., .false., .false.], .false., cart_comm, ierr)
        failures = test%failure_count()
        call plan%create(pencil, comm=cart_comm, precision=DTFFT_DOUBLE, effort=DTFFT_ESTIMATE, &
                         executor=DTFFT_EXECUTOR_NONE, error_code=ierr)
        call test%check(case_name//": create plan", ierr, DTFFT_SUCCESS)
        call MPI_Comm_free(cart_comm, ierr)
        if ( test%failure_count() /= failures ) return

        do axis = 1, 3
            failures = test%failure_count()
            layout = plan%get_pencil(LAYOUTS(axis), ierr)
            call test%check(case_name//": get "//AXIS_NAMES(axis)//" pencil", ierr, DTFFT_SUCCESS)
            if ( test%failure_count() /= failures ) cycle
            call test%check(case_name//": R2R pencil format", layout%format == DTFFT_FORMAT_REAL)

            tolerance = 0_int64
            if ( axis_mask == AXIS_Z .and. axis == 3 ) tolerance = int(case_dims(1), int64) * case_dims(3)
            call test%check(case_name//": "//AXIS_NAMES(axis)//" pencil preserves local volume", &
                            abs(layout%size - input_volume) <= tolerance)
        enddo
        call check_r2r_transpose_roundtrip(test, plan, case_name, case_dims)
        call plan%destroy()
    end subroutine test_weighted_transpose

    subroutine test_weighted_x_to_yz()
        integer(int32), parameter :: X_CUTS(0:6) = [0, 12, 24, 30, 42, 54, 60]
        integer(int32), parameter :: GRID(3) = [1, 3, 2]
        TYPE_MPI_COMM :: cart_comm
        integer(int32) :: case_dims(3)

        config = dtfft_config_t(enable_z_slab=.false., backend=DTFFT_BACKEND_MPI_P2P, reshape_backend=DTFFT_BACKEND_MPI_P2P)
        call dtfft_set_config(config)
        ! A 20 x 20 cross-section triggers a split along both Y and Z on HOST and CUDA.
        case_dims = [60, 20, 20]
        pencil = dtfft_pencil_t([X_CUTS(comm_rank), 0, 0], [X_CUTS(comm_rank + 1) - X_CUTS(comm_rank), case_dims(2:3)])
        call check_weighted_x_to_yz("weighted X to YZ automatic grid", case_dims, MPI_COMM_WORLD)

        call MPI_Cart_create(MPI_COMM_WORLD, 3, GRID, [.false., .false., .false.], .false., cart_comm, ierr)
        case_dims = [60, 36, 20]
        pencil = dtfft_pencil_t([X_CUTS(comm_rank), 0, 0], [X_CUTS(comm_rank + 1) - X_CUTS(comm_rank), case_dims(2:3)])
        call check_weighted_x_to_yz("weighted X to YZ Cartesian grid", case_dims, cart_comm, GRID)
        call MPI_Comm_free(cart_comm, ierr)
    end subroutine test_weighted_x_to_yz

    subroutine check_weighted_x_to_yz(tag, case_dims, comm, expected_grid)
        character(len=*), intent(in) :: tag
        integer(int32), intent(in) :: case_dims(3)
        TYPE_MPI_COMM, intent(in) :: comm
        integer(int32), intent(in), optional :: expected_grid(3)
        type(dtfft_layout_t), parameter :: LAYOUTS(3) = &
            [DTFFT_LAYOUT_X_PENCILS, DTFFT_LAYOUT_Y_PENCILS, DTFFT_LAYOUT_Z_PENCILS]
        type(dtfft_pencil_t) :: layout
        integer(int32), pointer :: grid(:)
        integer(int32) :: axis, failures

        failures = test%failure_count()
        call plan%create(pencil, comm=comm, precision=DTFFT_DOUBLE, executor=DTFFT_EXECUTOR_NONE, error_code=ierr)
        call test%check(tag//": create plan", ierr, DTFFT_SUCCESS)
        if ( test%failure_count() /= failures ) return
        call plan%get_grid_dims(grid, ierr)
        call test%check(tag//": get process grid", ierr, DTFFT_SUCCESS)
        if ( test%failure_count() == failures ) then
            if ( present(expected_grid) ) then
                call test%check(tag//": process grid", all(grid == expected_grid))
            else
                call test%check(tag//": split across Y and Z", grid(1) == 1 .and. all(grid(2:) > 1) .and. product(grid) == comm_size)
            endif
        endif

        do axis = 1, 3
            failures = test%failure_count()
            layout = plan%get_pencil(LAYOUTS(axis), ierr)
            call test%check(tag//": get "//AXIS_NAMES(axis)//" pencil", ierr, DTFFT_SUCCESS)
            if ( test%failure_count() /= failures ) cycle
            call check_pencil_coverage(tag//": "//AXIS_NAMES(axis)//" pencils", layout, cshift(case_dims, axis - 1))
        enddo
        call check_r2r_transpose_roundtrip(test, plan, tag, case_dims)
        call plan%destroy()
    end subroutine check_weighted_x_to_yz

    subroutine check_pencil_coverage(tag, layout, case_dims)
        character(len=*), intent(in) :: tag
        type(dtfft_pencil_t), intent(in) :: layout
        integer(int32), intent(in) :: case_dims(3)
        integer(int32) :: ranges(6, comm_size), lower(3, comm_size), upper(3, comm_size), i, j
        logical :: disjoint

        call MPI_Allgather([layout%starts, layout%counts], 6, MPI_INTEGER, ranges, 6, MPI_INTEGER, MPI_COMM_WORLD, ierr)
        lower = ranges(1:3, :)
        upper = lower + ranges(4:6, :)
        call test%check(tag//" in bounds", all(lower >= 0) .and. all(upper >= lower) .and. &
                        all(upper <= spread(case_dims, 2, comm_size)))
        disjoint = .true.
        do i = 1, comm_size
            do j = i + 1, comm_size
                if ( all(max(lower(:, i), lower(:, j)) < min(upper(:, i), upper(:, j))) ) disjoint = .false.
            enddo
        enddo
        call test%check(tag//" do not overlap", disjoint)
        call test%check(tag//" cover the full volume", &
            sum(product(int(ranges(4:6, :), int64), dim=1)) == product(int(case_dims, int64)))
    end subroutine check_pencil_coverage

    subroutine make_process_grid(axis_mask, grid, possible)
        integer(int32), intent(in) :: axis_mask
        integer(int32), intent(out) :: grid(3)
        logical, intent(out) :: possible
        integer(int32) :: remaining, factor, axis, active_count
        integer(int32) :: axes(3), n_axes

        grid = 1
        n_axes = 0
        do axis = 1, 3
            if ( btest(axis_mask, axis - 1) ) then
                n_axes = n_axes + 1
                axes(n_axes) = axis
            endif
        enddo

        if ( n_axes == 0 ) then
            possible = comm_size == 1
            return
        endif

        remaining = comm_size
        active_count = 0
        do factor = 2, remaining
            do while ( mod(remaining, factor) == 0 )
                axis = axes(mod(active_count, n_axes) + 1)
                grid(axis) = grid(axis) * factor
                active_count = active_count + 1
                remaining = remaining / factor
            enddo
        enddo
        possible = active_count >= n_axes
    end subroutine make_process_grid

    subroutine set_partition(grid)
        integer(int32), intent(in) :: grid(3)
        integer(int32) :: x, y, z

        process_dims = grid
        global_dims = 4 * grid
        x = comm_rank / (grid(2) * grid(3))
        y = mod(comm_rank / grid(3), grid(2))
        z = mod(comm_rank, grid(3))
        lbounds = [4 * x, 4 * y, 4 * z]
        sizes = 4
    end subroutine set_partition

    integer(int32) function coordinate(axis, grid, rank) result(value)
        integer(int32), intent(in) :: axis, grid(3)
        integer(int32), intent(in), optional :: rank
        integer(int32) :: rank_value

        rank_value = comm_rank
        if ( present(rank) ) rank_value = rank
        select case (axis)
        case (1)
            value = rank_value / (grid(2) * grid(3))
        case (2)
            value = mod(rank_value / grid(3), grid(2))
        case default
            value = mod(rank_value, grid(3))
        end select
    end function coordinate

    integer(int32) function first_active_axis(grid) result(axis)
        integer(int32), intent(in) :: grid(3)
        do axis = 1, 3
            if ( grid(axis) > 1 ) return
        enddo
    end function first_active_axis

    integer(int32) function first_nonzero_coordinate(grid, rank) result(axis)
        integer(int32), intent(in) :: grid(3)
        integer(int32), intent(in) :: rank
        do axis = 1, 3
            if ( coordinate(axis, grid, rank) > 0 ) return
        enddo
    end function first_nonzero_coordinate

end program test_r2r_2d
