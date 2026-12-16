#include "dtfft_config.h"
program test_mixed_plan
use iso_c_binding, only: c_ptr, c_loc, c_null_ptr
use iso_fortran_env
use dtfft
use dtfft_config, only: get_conf_fourier_reshape_enabled, get_conf_interleaved_output, get_conf_platform
use test_suite, only: test_suite_t, plan_platform, copy_to_platform, copy_from_platform
#include "_dtfft_mpi.h"
implicit none
    type(test_suite_t)                 :: test
    type(dtfft_plan_mixed_t)           :: plan
    type(dtfft_config_t)               :: conf
    type(dtfft_executor_t)             :: executor
    type(dtfft_transform_t), parameter :: c = DTFFT_TRANSFORM_C2C, r = DTFFT_TRANSFORM_R2R, h = DTFFT_TRANSFORM_R2C
    type(dtfft_transform_t), parameter :: n = DTFFT_TRANSFORM_NONE
    type(dtfft_backend_t), parameter   :: host_backends(*) = [DTFFT_BACKEND_MPI_A2A, DTFFT_BACKEND_MPI_DATATYPE, DTFFT_BACKEND_MPI_P2P_FUSED]
#ifdef DTFFT_WITH_MOCK_ENABLED
    type(dtfft_backend_t), parameter :: backends(*) = [host_backends, host_backends]
#elif defined(DTFFT_WITH_VKFFT) || defined(DTFFT_WITH_CUFFT)
    type(dtfft_backend_t), parameter :: backends(*) = [host_backends, DTFFT_BACKEND_MPI_A2A]
#else
    type(dtfft_backend_t), parameter :: backends(*) = host_backends
#endif
    integer           :: backend, ierr, rank, nranks, unit
    logical           :: ran_platform
    character(len=64) :: filename
    call test%create("Mixed Fourier and cosine transforms")
    call MPI_Comm_size(MPI_COMM_WORLD, nranks, ierr)
    call MPI_Comm_rank(MPI_COMM_WORLD, rank, ierr)
    write(filename, '("mixed-",i0,".dtfft")') nranks
    ran_platform = .false.
    do backend = 1, size(backends)
        conf = dtfft_config_t()
        conf%backend = backends(backend)
#ifdef DTFFT_WITH_CUDA
        conf%platform = DTFFT_PLATFORM_HOST
        if (backend > size(host_backends)) conf%platform = DTFFT_PLATFORM_CUDA
#endif
        conf%reshape_backend = conf%backend
        conf%enable_z_slab = .false.
        conf%enable_y_slab = .false.
        if (.not. use_platform_config(conf)) cycle
        ran_platform = .true.
        if (executor == DTFFT_EXECUTOR_CUFFT) then
            ! cuFFT supports the Fourier axes in a mixed plan.
            call check_axes([h, c, n])
            call check_axes([n, h, n])
            call check_axes([n, n, c])
            cycle
        endif
        call check_single_2d()
        call check_axes([h, c, n])
        call check_axes([h, r, n])
        call check_axes([c, n, r])
        call check_axes([r, n, c])
        call check_axes([n, n, c])
        call check_axes([n, h, n])
        call check_axes([n, n, h])
        call check_axes([r, n, r])
        call check_axes([r, r, n])
        call check_axes([c, r, r])
        call check_axes([r, c, c])
        call check_axes([r, c, r])
        call check_axes([c, r, c])
        call check_axes([r, r, c])
        call check_axes([h, r, r])
        call check_axes([r, h, r])
        call check_axes([r, r, h])
        call check_axes([c, c, c])
        call check_axes([r, r, r])
        call check_axes([h, c, c])
        conf%interleaved_output = .true.
        call dtfft_set_config(conf)
        if (get_conf_interleaved_output()) call check_interleaved_2d()
        call check_axes([h, r, n])
        call check_axes([c, r, r])
        call check_axes([r, h, r])
        conf%interleaved_output = .false.
        call dtfft_set_config(conf)
        if (nranks == 2 .and. backend <= size(host_backends)) then
            conf%enable_z_slab = .true.
            conf%enable_y_slab = .true.
            call dtfft_set_config(conf)
            call check_axes([h, c, n], slab="Z")
            call check_axes([n, c, c], slab="Y")
            call check_axes([n, n, c], slab="Z")
            call check_axes([n, n, h], slab="Z")
            call check_axes([h, n, n], slab="Y")
            call check_axes([r, n, n], slab="Y")
            call check_axes([r, r, h], slab="Z")
            call check_axes([c, c, r], slab="Z")
            call check_axes([h, c, r], slab="Z")
            call check_axes([r, h, c], slab="Y")
            call check_axes([r, c, c], slab="Y")
            call check_axes([c, r, r], slab="Y")
            call check_axes([h, r, r], slab="Y")
            call check_axes([r, c, r], slab="-")
            conf%interleaved_output = .true.
            call dtfft_set_config(conf)
            call check_axes([h, r, r], slab="Y")
            call check_axes([c, c, r], slab="Z")
            conf%interleaved_output = .false.
            conf%enable_z_slab = .false.
            conf%enable_y_slab = .false.
            call dtfft_set_config(conf)
        endif
        if (backend == 1) then
            conf%transpose_mode = DTFFT_TRANSPOSE_MODE_UNPACK
            conf%access_mode = DTFFT_ACCESS_MODE_READ
            conf%block_size = 4
            call dtfft_set_config(conf)
            call check_axes([c, r, r])
            call check_axes([r, c, c])
            call check_axes([r, h, r])
        endif
        if (nranks <= 5) then
            call check_axes([c, r, r], bricks=.true.)
            conf%enable_fourier_reshape = .true.
            call dtfft_set_config(conf)
            call check_axes([c, r, r], .true.)
            call check_axes([r, c, c], .true.)
            call check_axes([r, r, h], .true.)
            call check_axes([h, r, n], .true.)
            call check_axes([n, h, n], .true.)
            call check_axes([n, n, c], .true.)
            call check_axes([r, n, r], .true.)
            call check_axes([r, r, n], .true.)
            conf%interleaved_output = .true.
            call dtfft_set_config(conf)
            call check_axes([c, r, r], .true.)
            conf%interleaved_output = .false.
            call dtfft_set_config(conf)
        endif
        if (backend == 1) then
            conf%backend = DTFFT_BACKEND_MPI_P2P_PIPELINED
            conf%reshape_backend = conf%backend
            conf%enable_fourier_reshape = .false.
            call dtfft_set_config(conf)
            call check_axes([c, r, r])
            conf%transpose_mode = DTFFT_TRANSPOSE_MODE_PACK
            call dtfft_set_config(conf)
            call check_axes([r, c, c])
            if (nranks <= 2) then
                conf%enable_kernel_autotune = .true.
                conf%n_measure_warmup_iters = 0
                conf%n_measure_iters = 1
                call dtfft_set_config(conf)
                call check_axes([c, r, r])
            endif
            if (nranks == 2) then
                conf%enable_kernel_autotune = .false.
                conf%backend = DTFFT_BACKEND_MPI_A2A
                call dtfft_set_config(conf)
                call check_axes([r, h, r], effort=DTFFT_MEASURE)
                conf%backend = DTFFT_BACKEND_ADAPTIVE
                conf%reshape_backend = DTFFT_BACKEND_ADAPTIVE
                conf%enable_fourier_reshape = .true.
                call dtfft_set_config(conf)
                call check_axes([r, h, r], effort=DTFFT_PATIENT)
                call check_axes([r, r, h], bricks=.true., effort=DTFFT_EXHAUSTIVE)
            endif
        endif
    enddo
    if (.not. ran_platform) then
        if (rank == 0) print *, "Skipping mixed plan: no common platform with a supported FFT executor"
        call MPI_Finalize(ierr)
        stop 77
    endif
    call plan%create([5, 6, 7], [n, n, n], error_code=ierr)
    call test%check("reject all NONE axes", ierr, DTFFT_ERROR_INVALID_USAGE)
    call plan%create([5, 6, 7], [c, n, h], error_code=ierr)
    call test%check("reject R2C after C2C and NONE", ierr, DTFFT_ERROR_INVALID_USAGE)
    call plan%create([5, 6, 7], [c, h, r], error_code=ierr)
    call test%check("reject a second complex-domain entry", ierr, DTFFT_ERROR_INVALID_USAGE)
    if (nranks >= 2 .and. nranks <= 4) call check_nonfused_backends()
#ifdef DTFFT_WITH_ZFP
    if (nranks == 2 .or. nranks == 4) call check_compressed_backends()
#endif
    call MPI_Barrier(MPI_COMM_WORLD, ierr)
    if (rank == 0) then
        open(newunit=unit, file=filename, status="old", iostat=ierr)
        if (ierr == 0) close(unit, status="delete")
    endif
    call test%finalize()
contains
    logical function use_platform_config(config)
        type(dtfft_config_t), intent(in) :: config
        integer                          :: error_code

        call dtfft_set_config(config, error_code)
        if (error_code /= DTFFT_SUCCESS) error stop "Invalid mixed plan test configuration"
        executor = DTFFT_EXECUTOR_FFTW3
        use_platform_config = .true.
#ifdef DTFFT_WITH_CUDA
        ! DTFFT_PLATFORM takes precedence over the platform requested by this scenario.
        use_platform_config = get_conf_platform() == config%platform
#ifndef DTFFT_WITH_FFTW
        if (config%platform == DTFFT_PLATFORM_HOST) use_platform_config = .false.
#endif
#ifndef DTFFT_WITH_MOCK_ENABLED
        if (config%platform == DTFFT_PLATFORM_CUDA) then
#if defined(DTFFT_WITH_VKFFT)
            executor = DTFFT_EXECUTOR_VKFFT
#elif defined(DTFFT_WITH_CUFFT)
            executor = DTFFT_EXECUTOR_CUFFT
#else
            use_platform_config = .false.
#endif
        endif
#endif
        call MPI_Allreduce(MPI_IN_PLACE, use_platform_config, 1, MPI_LOGICAL, MPI_LAND, MPI_COMM_WORLD, error_code)
#endif
    end function

#ifdef DTFFT_WITH_ZFP
    subroutine check_compressed_backends()
        type(dtfft_backend_t), parameter :: compressed(*) = [DTFFT_BACKEND_MPI_P2P_COMPRESSED &
#ifdef DTFFT_WITH_RMA
            , DTFFT_BACKEND_MPI_RMA_COMPRESSED &
#endif
#if defined(DTFFT_WITH_MOCK_ENABLED) && defined(DTFFT_WITH_NCCL)
            , DTFFT_BACKEND_NCCL_COMPRESSED &
#endif
            ]
        integer :: i
        do i = 1, size(compressed)
            conf = dtfft_config_t(backend=compressed(i), reshape_backend=compressed(i), &
                enable_y_slab = .false., enable_z_slab = .false., enable_fourier_reshape = .true.)
#ifdef DTFFT_WITH_CUDA
            conf%platform = DTFFT_PLATFORM_HOST
            if (compressed(i) == DTFFT_BACKEND_NCCL_COMPRESSED) conf%platform = DTFFT_PLATFORM_CUDA
#endif
            conf%compression_config_transpose = dtfft_compression_config_t( &
                DTFFT_COMPRESSION_LIB_ZFP, DTFFT_COMPRESSION_MODE_FIXED_RATE, rate = 24.0_real64)
            conf%compression_config_reshape = conf%compression_config_transpose
            if (.not. use_platform_config(conf)) cycle
            call check_axes([r, h, r], bricks=.true., expected_backend=compressed(i), dims=[16, 30, 32], tol=1.e-4_real64)
            call check_axes([c, r, c], expected_backend=compressed(i), dims=[16, 30, 32], tol=1.e-4_real64)
            call check_axes([c, r, r], expected_backend=compressed(i), dims=[16, 30, 32], tol=1.e-4_real64)
            if (nranks == 2 .and. compressed(i) == DTFFT_BACKEND_MPI_P2P_COMPRESSED) then
                block
                    type(dtfft_config_t) :: saved_config
                    saved_config = conf
                    conf%backend = DTFFT_BACKEND_ADAPTIVE
                    conf%reshape_backend = DTFFT_BACKEND_ADAPTIVE
                    conf%enable_mpi_backends = .true.
                    conf%enable_compressed_backends = .true.
                    conf%n_measure_warmup_iters = 0
                    conf%n_measure_iters = 1
                    call dtfft_set_config(conf)
                    call check_axes([r, h, r], bricks=.true., effort=DTFFT_EXHAUSTIVE, dims=[16, 30, 32], tol=1.e-4_real64)
                    conf = saved_config
                endblock
            endif
            if (compressed(i) == DTFFT_BACKEND_MPI_P2P_COMPRESSED) then
                conf%transpose_mode = DTFFT_TRANSPOSE_MODE_UNPACK
                conf%interleaved_output = .true.
                conf%compression_config_transpose = dtfft_compression_config_t( &
                    DTFFT_COMPRESSION_LIB_ZFP, DTFFT_COMPRESSION_MODE_FIXED_ACCURACY, tolerance = 1.e-6_real64)
                conf%compression_config_reshape = conf%compression_config_transpose
                call dtfft_set_config(conf)
                call check_axes([r, c, r], bricks=.true., expected_backend=compressed(i), dims=[16, 30, 32], tol=1.e-5_real64)
                call check_single_2d([32, 32])
            endif
        enddo
    end subroutine
#endif

    subroutine check_nonfused_backends()
        type(dtfft_backend_t), parameter :: mpi_backends(*) = [DTFFT_BACKEND_MPI_A2A, DTFFT_BACKEND_MPI_P2P, &
            DTFFT_BACKEND_MPI_P2P_PIPELINED, DTFFT_BACKEND_MPI_P2P_SCHEDULED]
#if defined(DTFFT_WITH_MOCK_ENABLED) && defined(DTFFT_WITH_NCCL)
        type(dtfft_backend_t), parameter :: check_backends(*) = &
            [mpi_backends, mpi_backends, DTFFT_BACKEND_NCCL, DTFFT_BACKEND_NCCL_PIPELINED]
#else
        type(dtfft_backend_t), parameter :: check_backends(*) = mpi_backends
#endif
        integer :: i

        do i = 1, size(check_backends)
            conf = dtfft_config_t(backend=check_backends(i), transpose_mode=DTFFT_TRANSPOSE_MODE_PACK, &
                                  enable_y_slab = .false., enable_z_slab = .false.)
#ifdef DTFFT_WITH_CUDA
            conf%platform = DTFFT_PLATFORM_HOST
            if (i > size(mpi_backends)) conf%platform = DTFFT_PLATFORM_CUDA
#endif
            if (.not. use_platform_config(conf)) cycle
            call check_axes([c, r, r], expected_backend=check_backends(i))
            call check_axes([r, h, r], expected_backend=check_backends(i))
        enddo
    end subroutine check_nonfused_backends

    subroutine check_single_2d(dims)
        integer, optional, intent(in)     :: dims(2)
        integer                           :: nx, ny
        real(real32), allocatable, target :: a(:), b(:)
        type(c_ptr)                       :: input, output
        type(dtfft_pencil_t)              :: px, py
        integer                           :: i, j, k, offset
        integer(int64)                    :: bytes
        real(real32)                      :: tol
        complex(real32)                   :: expected
        ! A constant along X and a unit impulse at Y=1 have a closed-form
        ! spectrum for DCT-II(X), Fourier(Y). C2C here has the full Y extent.
        nx = 5
        ny = 7
        if (present(dims)) then
            nx = dims(1)
            ny = dims(2)
        endif
        call plan%create([nx, ny], [r, c], [DTFFT_DCT_2, DTFFT_DCT_2], precision=DTFFT_SINGLE, &
                         executor = executor, error_code = ierr)
        call test%check("2D single create", ierr, DTFFT_SUCCESS)
        if (ierr /= DTFFT_SUCCESS) return
        bytes = max(8_int64, plan%get_alloc_bytes())
        call test%check("real element size", plan%get_element_size() == 4)
        allocate(a(bytes/4), b(bytes/4))
        input = plan%mem_alloc_ptr(bytes)
        output = plan%mem_alloc_ptr(bytes)
        px = plan%get_pencil(DTFFT_LAYOUT_X_PENCILS)
        py = plan%get_pencil(DTFFT_LAYOUT_Y_PENCILS)
        a = 0
        do j = 0, px%counts(2)-1
            if (px%starts(2)+j == 1) a(1+nx*j:nx+nx*j) = 1
        enddo
        call copy_to_platform(plan_platform(plan), input, c_loc(a), bytes)
        call plan%execute_ptr(input, output, DTFFT_EXECUTE_FORWARD, aux=c_null_ptr, error_code=ierr)
        call copy_from_platform(plan_platform(plan), c_loc(b), output, bytes)
        tol = 0
        do i = 0, py%counts(2)-1
            do k = 0, ny-1
                expected = 0
                if (py%starts(2)+i == 0) expected = 2*nx*exp(cmplx(0., -2*acos(-1.)*k/ny, real32))
                offset = 1+2*(k+ny*i)
                tol = max(tol, abs(cmplx(b(offset), b(offset+1), real32)-expected))
                ! An imaginary DC perturbation must be discarded on the C2R projection.
                if (k == 0) b(offset+1) = b(offset+1)+7
            enddo
        enddo
        call test%check("2D single spectrum", tol < 2*nx*1.e-6_real32)
        call copy_to_platform(plan_platform(plan), output, c_loc(b), bytes)
        call plan%execute_ptr(output, input, DTFFT_EXECUTE_BACKWARD, aux=c_null_ptr, error_code=ierr)
        call copy_from_platform(plan_platform(plan), c_loc(a), input, bytes)
        tol = 0
        do j = 0, px%counts(2)-1
            tol = max(tol, maxval(abs(a(1+nx*j:nx+nx*j)-merge(2*nx*ny, 0, px%starts(2)+j == 1))))
        enddo
        call test%check("2D single inverse real projection", tol < 2*nx*ny*1.e-6_real32)
        call plan%mem_free_ptr(input)
        call plan%mem_free_ptr(output)
        call plan%destroy(ierr)
    end subroutine

    subroutine check_interleaved_2d()
        ! C2C(X) preserves the origin impulse amplitude; DCT-II(Y) gives a cosine profile.
        complex(real32), parameter           :: amplitude = (1.25_real32, -0.75_real32)
        complex(real32), allocatable, target :: field(:), spectrum(:)
        type(c_ptr)                          :: input, output
        integer                              :: starts(2), counts(2), out_counts(2)
        integer(int64)                       :: bytes
        integer                              :: n
        logical                              :: owns_origin
        type(dtfft_pencil_t)                 :: output_pencil

        call plan%create([5, 7], [c, r], [DTFFT_DCT_2, DTFFT_DCT_2], precision=DTFFT_SINGLE, &
                         executor = executor, error_code = ierr)
        call test%check("interleaved 2D create", ierr, DTFFT_SUCCESS)
        if (ierr /= DTFFT_SUCCESS) return
        output_pencil = plan%get_pencil(DTFFT_LAYOUT_Y_PENCILS)
        call test%check("interleaved 2D output format", output_pencil%format == DTFFT_FORMAT_COMPLEX_INTERLEAVED)
        call plan%get_local_sizes(in_starts=starts, in_counts=counts, out_counts=out_counts)
        bytes = max(8_int64, plan%get_alloc_bytes())
        allocate(field(bytes/8), spectrum(bytes/8))
        input = plan%mem_alloc_ptr(bytes)
        output = plan%mem_alloc_ptr(bytes)
        owns_origin = all(starts == 0) .and. all(counts > 0)
        field = 0
        if (owns_origin) field(1) = amplitude
        call copy_to_platform(plan_platform(plan), input, c_loc(field), bytes)
        call plan%execute_ptr(input, output, DTFFT_EXECUTE_FORWARD, aux=c_null_ptr, error_code=ierr)
        call copy_from_platform(plan_platform(plan), c_loc(spectrum), output, bytes)
        call test%check("interleaved 2D forward", ierr, DTFFT_SUCCESS)
        do n = 0, product(out_counts)-1
            if (abs(spectrum(n+1)-2*amplitude*cos(acos(-1.0_real32)*mod(n, 7)/14)) > 1.e-5_real32) exit
        enddo
        call test%check("interleaved 2D spectrum", n == product(out_counts))
        call plan%execute_ptr(output, input, DTFFT_EXECUTE_BACKWARD, aux=c_null_ptr, error_code=ierr)
        call copy_from_platform(plan_platform(plan), c_loc(field), input, bytes)
        call test%check("interleaved 2D backward", ierr, DTFFT_SUCCESS)
        if (owns_origin) field(1) = field(1)-70*amplitude
        call test%check("interleaved 2D inverse", all(abs(field(:product(counts))) < 1.e-4_real32))
        call plan%mem_free_ptr(input)
        call plan%mem_free_ptr(output)
        call plan%destroy(ierr)
    end subroutine

    subroutine check_axes(axes, bricks, effort, slab, expected_backend, dims, tol)
        character(len=1), optional,      intent(in) :: slab
        logical                                     :: y_slab, interleaved, complex_input, real_output, planar_output
        type(dtfft_config_t)                        :: reload_config
        logical, optional,               intent(in) :: bricks
        type(dtfft_effort_t), optional,  intent(in) :: effort
        type(dtfft_backend_t), optional, intent(in) :: expected_backend
        type(dtfft_pencil_t)                        :: pencil
        integer                                     :: xmin, xmax, zmin, zmax, x_parts, z_parts, x_coord, z_coord
        type(dtfft_transform_t),         intent(in) :: axes(3)
        integer, optional,               intent(in) :: dims(3)
        real(real64), optional,          intent(in) :: tol
        integer, parameter                          :: impulse(3) = [2, 1, 3]
        integer                                     :: global_dims(3)
        real(real64)                                :: tolerance
        real(real64), parameter                     :: pi = acos(-1.0_real64)
        type(dtfft_r2r_kind_t)                      :: kinds(3)
        type(dtfft_layout_t), parameter             :: layouts(3) = [DTFFT_LAYOUT_X_PENCILS, DTFFT_LAYOUT_Y_PENCILS, DTFFT_LAYOUT_Z_PENCILS]
        real(real64), allocatable, target           :: a(:), b(:)
        type(c_ptr)                                 :: input, output
        real(real64), allocatable                   :: original(:), spectrum(:)
        character(len=80)                           :: scenario
        real(real64)                                :: phase, scale, err
        complex(real64)                             :: expected, got, amplitude
        integer                                     :: starts(3), counts(3), os(3), oc(3), k(3), l, j, x, y, z, d, ninput
        integer(int64)                              :: bytes, expected_bytes, exchange_bytes

        complex_input = .false.
        do d = 1, size(axes)
            if (axes(d) == n) cycle
            complex_input = axes(d) == c
            exit
        enddo
        real_output = all(axes == r .or. axes == n)
        planar_output = .false.
        do d = size(axes), 1, -1
            if (axes(d) == n) cycle
            planar_output = .not. real_output .and. axes(d) == r
            exit
        enddo
        global_dims = [5, 6, 7]
        if (present(dims)) global_dims = dims
        tolerance = 1.e-10_real64
        if (present(tol)) tolerance = tol
        write(scenario, '(" axes=",3i2," backend=",i0," bricks=",l1)') axes%val, conf%backend%val, present(bricks)
        kinds = DTFFT_DCT_2
        if (present(slab) .or. all(axes == [r, r, n])) kinds(2) = DTFFT_DST_2
        if (present(bricks)) then
            ! Split Z as well as X on four ranks so the final reshape changes the layout.
            z_parts = merge(2, 1, nranks == 4)
            x_parts = nranks/z_parts
            x_coord = mod(rank, x_parts)
            z_coord = rank/x_parts
            xmin = global_dims(1)*x_coord/x_parts
            xmax = global_dims(1)*(x_coord+1)/x_parts
            zmin = global_dims(3)*z_coord/z_parts
            zmax = global_dims(3)*(z_coord+1)/z_parts
            pencil = dtfft_pencil_t([xmin, 0, zmin], [xmax-xmin, global_dims(2), zmax-zmin])
            call plan%create(pencil, axes, kinds, effort=effort, executor=executor, error_code=ierr)
        else
            call plan%create(global_dims, axes, kinds, effort=effort, executor=executor, error_code=ierr)
        endif
        call test%assert_true("create", ierr == DTFFT_SUCCESS)
        if (ierr /= DTFFT_SUCCESS) return
        if (conf%backend == DTFFT_BACKEND_ADAPTIVE) then
            call test%check("adaptive transpose backend", plan%get_backend() == DTFFT_BACKEND_ADAPTIVE)
            if (present(bricks)) call test%check("adaptive reshape backend", plan%get_reshape_backend() == DTFFT_BACKEND_ADAPTIVE)
        endif
        interleaved = get_conf_interleaved_output()
        call plan%save(trim(filename), ierr)
        call test%check("save", ierr, DTFFT_SUCCESS)
        call plan%destroy(ierr)
        reload_config = conf
        reload_config%interleaved_output = .not. interleaved
        call dtfft_set_config(reload_config)
        call plan%load(trim(filename), MPI_COMM_WORLD, ierr)
        call dtfft_set_config(conf)
        call test%check("load"//trim(scenario), ierr, DTFFT_SUCCESS)
        if (ierr /= DTFFT_SUCCESS) return
        if (present(expected_backend)) then
            call test%check("transpose backend"//trim(scenario), plan%get_backend() == expected_backend)
        endif
        ! call plan%report()
        y_slab = plan%get_y_slab_enabled()
        if (present(slab)) then
            call test%check("Z-slab"//trim(scenario), plan%get_z_slab_enabled() .eqv. (slab == "Z"))
            call test%check("Y-slab"//trim(scenario), y_slab .eqv. (slab == "Y"))
        endif
        call test%check("input element size"//trim(scenario), plan%get_element_size() == merge(16, 8, complex_input))
        bytes = max(8_int64, plan%get_alloc_bytes(ierr))
        call test%check("allocation size", ierr, DTFFT_SUCCESS)
        expected_bytes = plan%get_element_size()
        do d = 1, 3
            pencil = plan%get_pencil(layouts(d))
            if (axes(d) == h) then
                if (d == 1) pencil = plan%get_pencil(DTFFT_LAYOUT_X_PENCILS_FOURIER)
                expected_bytes = max(expected_bytes, 8_int64 * global_dims(d) * product(pencil%counts(2:)))
            endif
            expected_bytes = max(expected_bytes, pencil%size * merge(8, 16, pencil%format == DTFFT_FORMAT_REAL))
        enddo
        if (present(bricks) .and. nranks > 1) then
            pencil = plan%get_pencil(DTFFT_LAYOUT_X_BRICKS)
            expected_bytes = max(expected_bytes, pencil%size * merge(16, 8, complex_input))
            pencil = plan%get_pencil(DTFFT_LAYOUT_Z_BRICKS)
            expected_bytes = max(expected_bytes, pencil%size * merge(8, 16, real_output))
        endif
        call test%check("physical allocation in bytes"//trim(scenario), bytes == expected_bytes)
        if (real_output) then
            exchange_bytes = plan%get_aux_bytes_transpose()
            if (present(bricks) .and. nranks > 1) exchange_bytes = max(exchange_bytes, plan%get_aux_bytes_reshape())
            call test%check("real FFT and exchange workspace"//trim(scenario), &
                            plan%get_aux_bytes() == expected_bytes + exchange_bytes)
        endif
        allocate(a(bytes/8), b(bytes/8))
        input = plan%mem_alloc_ptr(bytes)
        output = plan%mem_alloc_ptr(bytes)
        allocate(original(size(a)))
        call plan%get_local_sizes(starts, counts, os, oc)
        if (present(bricks) .and. nranks == 4) then
            if (get_conf_fourier_reshape_enabled()) then
                pencil = plan%get_pencil(DTFFT_LAYOUT_Z_BRICKS)
            else
                pencil = plan%get_pencil(DTFFT_LAYOUT_Z_PENCILS)
            endif
            call test%check("Fourier output decomposition", all(os == pencil%starts) .and. all(oc == pencil%counts))
            call test%check("Fourier output format after load", pencil%format == &
                merge(DTFFT_FORMAT_REAL, merge(DTFFT_FORMAT_COMPLEX_PLANAR, DTFFT_FORMAT_COMPLEX_INTERLEAVED, &
                      planar_output .and. .not. interleaved), real_output))
        endif
        amplitude = (1.0_real64, 0.0_real64)
        if (complex_input) amplitude = (1.25_real64, -0.75_real64)
        a = 0
        k = impulse-starts
        if (all(k >= 0) .and. all(k < counts)) then
            j = k(1)+counts(1)*(k(2)+counts(2)*k(3))
            if (complex_input) then
                a(2*j+1:2*j+2) = [amplitude%re, amplitude%im]
            else
                a(j+1) = amplitude%re
            endif
        endif
        ninput = product(counts)*merge(2, 1, complex_input)
        original(:) = a
        call copy_to_platform(plan_platform(plan), input, c_loc(a), bytes)
        call plan%execute_ptr(input, output, DTFFT_EXECUTE_FORWARD, aux=c_null_ptr, error_code=ierr)
        call copy_from_platform(plan_platform(plan), c_loc(b), output, bytes)
        call test%check("forward", ierr, DTFFT_SUCCESS)
        err = 0
        do y = 0, oc(3)-1
            do x = 0, oc(2)-1
                do z = 0, oc(1)-1
                    k = [os(2)+x, os(3)+y, os(1)+z]
                    if (y_slab) k = [os(3)+y, os(1)+z, os(2)+x]
                    expected = amplitude
                    do d = 1, 3
                        if (axes(d) == n) then
                            if (k(d) /= impulse(d)) expected = 0
                        else if (axes(d) == r) then
                            if (kinds(d) == DTFFT_DST_2) then
                                expected = expected * 2*sin(pi*(impulse(d)+0.5_real64)*(k(d)+1)/global_dims(d))
                            else
                                expected = expected * 2*cos(pi*(impulse(d)+0.5_real64)*k(d)/global_dims(d))
                            endif
                        else
                            phase = -2*pi*impulse(d)*k(d)/global_dims(d)
                            expected = expected*exp(cmplx(0.0_real64, phase, real64))
                        endif
                    enddo
                    l = x+oc(2)*y
                    j = z+oc(1)*l
                    if (real_output) then
                        got = b(1+j)
                    else if (planar_output .and. .not. interleaved) then
                        j = z+2*oc(1)*l
                        got = cmplx(b(1+j), b(1+j+oc(1)), real64)
                    else
                        got = cmplx(b(2*j+1), b(2*j+2), real64)
                    endif
                    err = max(err, abs(got-expected))
                enddo
            enddo
        enddo
        call test%check("direct spectrum", err < tolerance)
        spectrum = b(:product(oc)*merge(1, 2, real_output))
        call plan%execute_ptr(output, output, DTFFT_EXECUTE_BACKWARD, aux=c_null_ptr, error_code=ierr)
        call copy_from_platform(plan_platform(plan), c_loc(b), output, bytes)
        scale = product(global_dims, mask=axes /= n)*2**count(axes == r)
        call test%check("inverse in-place", maxval(abs(b(:ninput)/scale-original(:ninput))) < tolerance)
        call plan%mem_free_ptr(input)
        call plan%mem_free_ptr(output)
        ! Persistent sends and receives bind the addresses used on first execution.
        call plan%destroy(ierr)
        call dtfft_set_config(reload_config)
        call plan%load(trim(filename), MPI_COMM_WORLD, ierr)
        call dtfft_set_config(conf)
        call test%assert_true("reload for new MPI buffer addresses", ierr == DTFFT_SUCCESS)
        if (ierr /= DTFFT_SUCCESS) return
        input = plan%mem_alloc_ptr(bytes)
        output = plan%mem_alloc_ptr(bytes)
        a = original
        call copy_to_platform(plan_platform(plan), input, c_loc(a), bytes)
        call plan%execute_ptr(input, input, DTFFT_EXECUTE_FORWARD, aux=c_null_ptr, error_code=ierr)
        call copy_from_platform(plan_platform(plan), c_loc(a), input, bytes)
        call test%check("forward in-place", ierr, DTFFT_SUCCESS)
        call test%check("in-place spectrum"//trim(scenario), maxval(abs(a(:size(spectrum))-spectrum)) < tolerance)
        call plan%execute_ptr(input, output, DTFFT_EXECUTE_BACKWARD, aux=c_null_ptr, error_code=ierr)
        call copy_from_platform(plan_platform(plan), c_loc(b), output, bytes)
        call test%check("inverse out-of-place"//trim(scenario), maxval(abs(b(:ninput)/scale-original(:ninput))) < tolerance)
        call plan%mem_free_ptr(input, ierr)
        call plan%mem_free_ptr(output, ierr)
        call plan%destroy(ierr)
        call test%check("destroy and reuse", ierr, DTFFT_SUCCESS)
    end subroutine
end program
