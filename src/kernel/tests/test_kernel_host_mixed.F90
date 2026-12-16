program test_kernel_host_mixed
    use, intrinsic :: iso_fortran_env, only: int32, int64, real32, real64, output_unit
    use, intrinsic :: iso_c_binding, only: c_ptr, c_loc
    use dtfft_parameters
    use dtfft_abstract_kernel
    use dtfft_kernel_host
    use dtfft_pencil, only: dtfft_format_t, DTFFT_FORMAT_REAL, DTFFT_FORMAT_COMPLEX_INTERLEAVED, DTFFT_FORMAT_COMPLEX_PLANAR
    use dtfft_utils, only: string
    use test_suite, only: test_suite_t
    use test_kernel_datatype, only: compare_datatype
    implicit none

    type(dtfft_format_t), parameter :: real_format = DTFFT_FORMAT_REAL, interleaved = DTFFT_FORMAT_COMPLEX_INTERLEAVED, &
                                        planar = DTFFT_FORMAT_COMPLEX_PLANAR
    real(real64), parameter          :: untouched = -real(huge(0.0_real32), real64)
    integer(int32), allocatable      :: dims2(:, :), dims3(:, :)
    integer(int32)                   :: d
    type(test_suite_t)               :: test
    type(host_kernel_t), allocatable :: variants(:)
    character(15), parameter :: variant_names(*) = [character(15) :: 'BASE', 'BLOCK_4', 'BLOCK_8', &
        'BLOCK_16', 'BLOCK_32', 'BLOCK_64', 'CACHE_OBLIVIOUS']

    call test%create("Mixed Host Kernels")

    allocate (dims2, source=reshape([integer(int32) :: 903, 574, 1, 77, 0, 13], [2, 3]))
    allocate (dims3, source=reshape([integer(int32) :: 3, 5, 7, 32, 32, 21, 111, 54, 32, 12, 14, 0], [3, 4]))
    allocate (variants, source=[HOST_KERNEL_BASE, HOST_KERNEL_BLOCK_4, HOST_KERNEL_BLOCK_8, &
                                HOST_KERNEL_BLOCK_16, HOST_KERNEL_BLOCK_32, HOST_KERNEL_BLOCK_64, HOST_KERNEL_CACHE_OBLIVIOUS])

    call check_copy_offsets()
    call check_real_message_sizes()
    do d = 1, size(dims2, 2)
        call run_copy(dims2(:, d))
        call run_permute_forward(dims2(:, d))
        if (dims2(1, d) > 1 .and. all(dims2(:, d) > 0)) then
            call run_copy_pipelined(dims2(:, d))
            call run_pack_unpack(dims2(:, d))
        end if
    end do

    do d = 1, size(dims3, 2)
        call run_copy(dims3(:, d))
        call run_permute_forward(dims3(:, d))
        call run_permute_backward(dims3(:, d))
        call run_permute_backward_end(dims3(:, d))
        if (dims3(1, d) > 1 .and. all(dims3(:, d) > 0)) then
            call run_copy_pipelined(dims3(:, d))
            call run_pack_unpack(dims3(:, d))
        end if
    end do

    deallocate (dims2, dims3, variants)
    call test%finalize()

contains

    subroutine check_real_message_sizes()
        type(kernel_host) :: kernel
        integer(int32), parameter :: dims(2) = [4,2]
        integer(int32) :: peers(5,2)
        integer(int64) :: bytes, sizes(2)
        complex(real32), target :: values(8)
        real(real32), target :: message(8)

        values = (1.0_real32, 2.0_real32)
        peers(:,1) = [3,2,1,0,0]
        peers(:,2) = [1,2,1,3,6]
        call kernel%create(dims, DTFFT_ESTIMATE, COMPLEX_STORAGE_SIZE, KERNEL_PACK_PIPELINED, peers, &
                           input_format=interleaved, output_format=real_format)
        call kernel%execute(c_loc(values), c_loc(message), NULL_STREAM, neighbor=1, csize=bytes)
        call test%check("C2R pack sends six real elements", bytes == 6*FLOAT_STORAGE_SIZE)
        call kernel%destroy()

        peers(4:5,:) = peers(5:4:-1,:)
        message = 1.0_real32
        call kernel%create(dims, DTFFT_ESTIMATE, COMPLEX_STORAGE_SIZE, KERNEL_UNPACK, peers, &
                           input_format=real_format, output_format=interleaved)
        call kernel%execute(c_loc(message), c_loc(values), NULL_STREAM, csizes=sizes)
        call test%check("R2C unpack receives real elements from both peers", all(sizes == [6,2]*FLOAT_STORAGE_SIZE))
        call kernel%destroy()
    end subroutine check_real_message_sizes

    subroutine fill_input(nx, input_r, input_c, input_p)
        integer(int32), intent(in)  :: nx
        real(real64),   intent(out) :: input_r(:), input_c(:), input_p(:)
        integer(int32)              :: i, x, row
        real(real64)                :: value

        do i = 1, size(input_r)
            x = mod(i - 1, nx) + 1
            row = (i - 1)/nx
            value = real(i, real64) * 0.25_real64
            input_r(i) = value
            input_c(2*i - 1:2*i) = [value, -value]
            input_p(2*nx*row + x) = value
            input_p(2*nx*row + x + nx) = -value
        end do
    end subroutine fill_input

    subroutine run_copy(dims)
        integer(int32), intent(in) :: dims(:)
        real(real64), allocatable  :: input_r(:), input_c(:), input_p(:), gold_c2p(:)
        integer(int32)             :: i, n, how_many, j, base, nx
        

        n = product(dims)
        allocate (input_r(n), input_c(2*n), input_p(2*n), gold_c2p(2*n))
        call fill_input(dims(1), input_r, input_c, input_p)
        how_many = product(dims(2:))
        nx = dims(1)
        do i = 1, how_many
            base = (i - 1) * 2 * nx
            do j = 1, nx
                gold_c2p(base + j)      = input_c(base + 2*j - 1)
                gold_c2p(base + j + nx) = input_c(base + 2*j)
            end do
        end do
        call execute_tests(KERNEL_COPY, dims, real_format, real_format, input_r, input_r)
        call execute_tests(KERNEL_COPY, dims, interleaved, interleaved, input_c, input_c)
        call execute_tests(KERNEL_COPY, dims, interleaved, planar, input_c, gold_c2p)
        call execute_tests(KERNEL_COPY, dims, planar, interleaved, input_p, input_c)
        call execute_tests(KERNEL_COPY, dims, planar, planar, input_p, input_p)
        deallocate (input_r, input_c, input_p, gold_c2p)
    end subroutine run_copy

    subroutine run_copy_pipelined(dims)
        integer(int32), intent(in)  :: dims(:)
        real(real64), allocatable   :: input(:), gold_first(:), gold_last(:)
        integer(int32), allocatable :: locals(:, :)
        integer(int32)              :: nx, n, split, remaining, i

        nx = dims(1)
        n = product(dims)
        split = nx/2
        remaining = n - split
        allocate (input(2*n), locals(5, 2))
        allocate (gold_first(2*n), gold_last(2*n), source=untouched)

        ! Split inside the first pencil row. The second chunk goes first in the output.
        input = [(real(i,real64), i=1,2*n)]
        gold_first(2*remaining+1:) = input(:2*split)
        gold_last(:2*remaining) = input(2*split+1:)

        ! Each column gives nx, ny, nz, input offset and output offset in logical elements.
        locals(:, 1) = [split, 1_int32, 1_int32, 0_int32, remaining]
        locals(:, 2) = [remaining, 1_int32, 1_int32, split, 0_int32]
        call execute_tests(KERNEL_COPY_PIPELINED, dims, planar, planar, input, gold_first, locals, peer=1_int32)
        call execute_tests(KERNEL_COPY_PIPELINED, dims, planar, planar, input, gold_last, locals, peer=2_int32)
        deallocate (input, locals, gold_first, gold_last)
    end subroutine run_copy_pipelined

    subroutine check_copy_offsets()
        integer(int32), parameter :: nx = 5, ny = 5, dims(2) = [nx,ny], count = 12
        integer(int32), parameter :: nscalars = 2*nx*ny
        integer(int32) :: peer, i, src, dst, src_c, dst_c, locals(5,3)
        real(real64) :: input(nscalars)
        real(real64) :: expected_c2p(nscalars), expected_p2c(nscalars)

        ! The peer buffer starts at a logical displacement and has its own row width.
        locals(:,1) = [3,2,2,3,1]
        locals(:,2) = [4,3,1,1,3]
        locals(:,3) = [count,1,1,2,7]
        input = [(real(i,real64), i=1,size(input))]
        do peer = 1,size(locals,2)
            expected_c2p = untouched
            expected_p2c = untouched
            do i = 0,count-1
                src = locals(4,peer) + i
                dst = locals(5,peer) + i
                src_c = 2*src + 1
                dst_c = 2*dst + 1
                src = src_c - mod(i,locals(1,peer))
                dst = dst_c - mod(i,locals(1,peer))
                expected_c2p(dst) = input(src_c)
                expected_c2p(dst+locals(1,peer)) = input(src_c+1)
                expected_p2c(dst_c:dst_c+1) = [input(src),input(src+locals(1,peer))]
            enddo
            call execute_tests(KERNEL_COPY_PIPELINED, dims, interleaved, planar, input, expected_c2p, locals, peer=peer)
            call execute_tests(KERNEL_COPY_PIPELINED, dims, planar, interleaved, input, expected_p2c, locals, peer=peer)
        enddo
    end subroutine check_copy_offsets

    subroutine run_permute_forward(dims)
        integer(int32), intent(in)  :: dims(:)
        real(real64), allocatable   :: input_r(:), input_c(:), input_p(:)
        real(real64), allocatable   :: gold_r(:), gold_c(:), gold_p(:), gold_r2c(:)
        integer(int32), allocatable :: locals(:, :)
        integer(int32)              :: nx, ny, nz, n, x, y, z, src, dst, dst_planar

        nx = dims(1)
        ny = dims(2)
        nz = 1
        if (size(dims) == 3) nz = dims(3)
        n = product(dims)
        allocate (input_r(n), input_c(2*n), input_p(2*n), locals(5, 1))
        allocate (gold_r(n), gold_c(2*n), gold_p(2*n), gold_r2c(2*n))
        call fill_input(nx, input_r, input_c, input_p)

        ! XYZ -> YZX, with one pair of planes per packed or local row.
        do x = 0, nx - 1
            do z = 0, nz - 1
                do y = 0, ny - 1
                    src = x + nx*(y + ny*z)
                    dst = y + ny*(z + nz*x)
                    dst_planar = y + 2*ny*(z + nz*x) + 1

                    gold_r(dst + 1) = input_r(src + 1)
                    gold_r2c(2*dst + 1:2*dst + 2) = [input_r(src + 1), 0.0_real64]
                    gold_c(2*dst + 1:2*dst + 2) = input_c(2*src + 1:2*src + 2)
                    gold_p(dst_planar) = input_c(2*src + 1)
                    gold_p(dst_planar + ny) = input_c(2*src + 2)
                end do
            end do
        end do

        call execute_tests(KERNEL_PERMUTE_FORWARD, dims, real_format, real_format, input_r, gold_r)
        call execute_tests(KERNEL_PERMUTE_FORWARD, dims, real_format, interleaved, input_r, gold_r2c)
        call execute_tests(KERNEL_PERMUTE_FORWARD, dims, interleaved, real_format, input_c, gold_r)
        call execute_tests(KERNEL_PERMUTE_FORWARD, dims, interleaved, interleaved, input_c, gold_c)
        call execute_tests(KERNEL_PERMUTE_FORWARD, dims, interleaved, planar, input_c, gold_p)
        call execute_tests(KERNEL_PERMUTE_FORWARD, dims, planar, interleaved, input_p, gold_c)
        call execute_tests(KERNEL_PERMUTE_FORWARD, dims, planar, planar, input_p, gold_p)

        locals(:, 1) = [nx, ny, nz, 0_int32, 0_int32]
        call execute_tests(KERNEL_PACK_FORWARD, dims, interleaved, planar, input_c, gold_p, locals, peer=1_int32)
        call execute_tests(KERNEL_PERMUTE_FORWARD, dims, interleaved, planar, input_c, gold_p, locals)
        call execute_tests(KERNEL_UNPACK_BACKWARD, dims, planar, interleaved, gold_p, input_c, locals)
        call execute_tests(KERNEL_UNPACK_BACKWARD_PIPELINED, dims, planar, interleaved, gold_p, input_c, locals, peer=1_int32)
        ! The forward outputs are inputs in YZX order for the inverse permutation.
        block
            integer(int32) :: recv_dims(size(dims))

            recv_dims = cshift(dims,1)
            call execute_tests(KERNEL_PERMUTE_BACKWARD, recv_dims, real_format, real_format, gold_r, input_r)
            call execute_tests(KERNEL_PERMUTE_BACKWARD, recv_dims, interleaved, real_format, gold_c, input_r)
            call execute_tests(KERNEL_PERMUTE_BACKWARD, recv_dims, interleaved, interleaved, gold_c, input_c)
            call execute_tests(KERNEL_PERMUTE_BACKWARD, recv_dims, interleaved, planar, gold_c, input_p)
            call execute_tests(KERNEL_PERMUTE_BACKWARD, recv_dims, planar, interleaved, gold_p, input_c)
            call execute_tests(KERNEL_PERMUTE_BACKWARD, recv_dims, planar, planar, gold_p, input_p)
            input_c(2::2) = 0
            call execute_tests(KERNEL_PERMUTE_BACKWARD, recv_dims, real_format, interleaved, gold_r, input_c)
        end block
        deallocate (input_r, input_c, input_p, locals, gold_r, gold_c, gold_p, gold_r2c)
    end subroutine run_permute_forward

    subroutine run_permute_backward(dims)
        integer(int32), intent(in)  :: dims(:)
        real(real64), allocatable   :: input(:), gold(:), gold_start(:)
        integer(int32), allocatable :: locals(:, :)
        integer(int32)              :: nx, ny, nz, n, x, y, z, i, src, dst_planar, dst_start
        real(real64)                :: value

        nx = dims(1)
        ny = dims(2)
        nz = dims(3)
        n = product(dims)
        allocate (input(2*n), gold(2*n), gold_start(2*n), locals(5, 1))
        do i = 1, n
            value = real(i, real64)*0.25_real64
            input(2*i - 1:2*i) = [value, -value]
        end do

        ! Backward permutation writes ZXY. Its first stage alone writes ZYX.
        do y = 0, ny - 1
            do x = 0, nx - 1
                do z = 0, nz - 1
                    src = x + nx*(y + ny*z)
                    dst_planar = z + 2*nz*(x + nx*y) + 1
                    dst_start = z + 2*nz*(y + ny*x) + 1

                    gold(dst_planar) = input(2*src + 1)
                    gold(dst_planar + nz) = input(2*src + 2)
                    gold_start(dst_start) = input(2*src + 1)
                    gold_start(dst_start + nz) = input(2*src + 2)
                end do
            end do
        end do

        call execute_tests(KERNEL_PERMUTE_BACKWARD, dims, interleaved, planar, input, gold)
        call execute_tests(KERNEL_PERMUTE_BACKWARD_START, dims, interleaved, planar, input, gold_start)

        locals(:, 1) = [nx, ny, nz, 0_int32, 0_int32]
        call execute_tests(KERNEL_PACK_BACKWARD, dims, interleaved, planar, input, gold, locals, peer=1_int32)
        call execute_tests(KERNEL_PERMUTE_BACKWARD, dims, interleaved, planar, input, gold, locals)
        call execute_tests(KERNEL_UNPACK_FORWARD, dims, planar, interleaved, gold, input, locals)
        call execute_tests(KERNEL_UNPACK_FORWARD_PIPELINED, dims, planar, interleaved, gold, input, locals, peer=1_int32)
        deallocate (input, gold, gold_start, locals)
    end subroutine run_permute_backward

    subroutine run_permute_backward_end(dims)
        integer(int32), intent(in)  :: dims(:)
        real(real64), allocatable   :: input(:), gold(:)
        integer(int32), allocatable :: locals(:, :)
        integer(int32)              :: nx, ny, nz, n, x, y, z, i, src, dst

        nx = dims(1)
        ny = dims(2)
        nz = dims(3)
        n = product(dims)
        allocate (input(2*n), gold(2*n), locals(5, 1))
        do i = 1, n
            src = i + ((i-1)/nx)*nx
            input(src) = real(i, real64)*0.25_real64
            input(src + nx) = -input(src)
        end do

        ! The packed message is ordered XZY. The output pencil is ordered XYZ.
        do z = 0, nz - 1
            do y = 0, ny - 1
                do x = 0, nx - 1
                    src = x + 2*nx*(z + nz*y) + 1
                    dst = x + nx*(y + ny*z)
                    gold(2*dst + 1:2*dst + 2) = [input(src), input(src + nx)]
                end do
            end do
        end do

        locals(:, 1) = [nx, ny, nz, 0_int32, 0_int32]
        call execute_tests(KERNEL_PERMUTE_BACKWARD_END, dims, planar, interleaved, input, gold, locals)
        call execute_tests(KERNEL_PERMUTE_BACKWARD_END_PIPELINED, dims, planar, interleaved, input, gold, locals, peer=1_int32)
        deallocate (input, gold, locals)
    end subroutine run_permute_backward_end

    subroutine run_pack_unpack(dims)
        integer(int32), intent(in)  :: dims(:)
        real(real64), allocatable   :: input(:), gold_pack(:, :), gold_unpack(:, :), gold_forward(:, :)
        integer(int32), allocatable :: pack_locals(:, :), unpack_locals(:, :)
        integer(int32)              :: nx, ny, nz, n, i, x, y, z, src, dst, peer, width, count, input_offset, output_offset
        real(real64)                :: value

        nx = dims(1)
        ny = dims(2)
        nz = 1
        if (size(dims) == 3) nz = dims(3)
        n = product(dims)
        allocate (input(2*n), pack_locals(5, 3), unpack_locals(5, 3))
        allocate (gold_pack(2*n, 0:3), gold_forward(2*n, 0:3), gold_unpack(2*n, 3), source=untouched)
        do i = 1, n
            value = real(i, real64)*0.25_real64
            input(2*i - 1:2*i) = [value, -value]
        end do

        ! Peer 1 gets the left columns. Peer 2 is empty. Peer 3 goes first in the buffer.
        width = nx/2
        pack_locals(:, 1) = [width, ny, nz, 0_int32, (nx - width)*ny*nz]
        pack_locals(:, 2) = 0_int32
        pack_locals(:, 3) = [nx - width, ny, nz, width, 0_int32]
        unpack_locals(1:3, :) = pack_locals(1:3, :)
        unpack_locals(4, :) = pack_locals(5, :)
        unpack_locals(5, :) = pack_locals(4, :)

        do peer = 1, 3, 2
            width = pack_locals(1, peer)
            count = width*ny*nz
            input_offset = pack_locals(4, peer)
            output_offset = 2*pack_locals(5, peer)

            do z = 0, nz - 1
                do y = 0, ny - 1
                    do x = 0, width - 1
                        src = input_offset + x + nx*(y + ny*z)
                        dst = output_offset + x + 2*width*(y + ny*z) + 1
                        gold_pack(dst, peer) = input(2*src + 1)
                        gold_pack(dst + width, peer) = input(2*src + 2)

                        dst = output_offset + y + 2*ny*(z + nz*x) + 1
                        gold_forward(dst, peer) = input(2*src + 1)
                        gold_forward(dst + ny, peer) = input(2*src + 2)

                        gold_unpack(2*src + 1:2*src + 2, peer) = input(2*src + 1:2*src + 2)
                    end do
                end do
            end do
            gold_pack(output_offset + 1:output_offset + 2*count, 0) = gold_pack(output_offset + 1:output_offset + 2*count, peer)
            gold_forward(output_offset + 1:output_offset + 2*count, 0) = gold_forward(output_offset + 1:output_offset + 2*count, peer)
        end do

        call execute_tests(KERNEL_PACK, dims, interleaved, planar, input, gold_pack(:, 0), pack_locals)
        call execute_tests(KERNEL_UNPACK, dims, planar, interleaved, gold_pack(:, 0), input, unpack_locals)
        call execute_tests(KERNEL_UNPACK_BACKWARD, dims, planar, interleaved, gold_forward(:, 0), input, unpack_locals)
        do peer = 1, 3
            call execute_tests(KERNEL_PACK_PIPELINED, dims, interleaved, planar, input, gold_pack(:, peer), pack_locals, peer)
            call execute_tests(KERNEL_UNPACK_PIPELINED, dims, planar, interleaved, gold_pack(:, 0), &
                               gold_unpack(:, peer), unpack_locals, peer)
            call execute_tests(KERNEL_PACK_FORWARD, dims, interleaved, planar, input, gold_forward(:, peer), pack_locals, peer)
            if (size(dims) == 2) then
                call execute_tests(KERNEL_PACK_BACKWARD, dims, interleaved, planar, input, &
                                   gold_forward(:, peer), pack_locals, peer)
            end if
        end do
        if (size(dims) == 2) then
            call execute_tests(KERNEL_UNPACK_FORWARD, dims, planar, interleaved, gold_forward(:, 0), input, unpack_locals)
        end if
        deallocate (input, pack_locals, unpack_locals, gold_pack, gold_forward, gold_unpack)
    end subroutine run_pack_unpack

    subroutine execute_tests(operation, dims, input_format, output_format, input, gold, locals, peer)
        type(kernel_type_t),      intent(in) :: operation
        integer(int32),           intent(in) :: dims(:)
        type(dtfft_format_t),    intent(in) :: input_format, output_format
        real(real64),             intent(in) :: input(:), gold(:)
        integer(int32), optional, intent(in) :: locals(:, :), peer
        real(real32), allocatable, target    :: in32(:), out32(:)
        real(real64), allocatable, target    :: in64(:), out64(:)
        real(real32), allocatable, target    :: expected32(:)
        real(real64), allocatable, target    :: expected64(:)
        integer(int32)                       :: variant, mode, precision, nvariants, nmodes, mismatch, peer_index
        integer(int64)                       :: storage_bytes
        real(real64)                         :: started, finished, actual_value, expected_value
        type(c_ptr)                          :: in_ptr, out_ptr, gold_ptr
        type(kernel_host)                    :: kernel
        type(kernel_options)                 :: options
        type(string)                         :: kernel_name
        character(5)                         :: access_name
        character(256)                       :: name

        allocate (in64(max(size(input), 1)), source=untouched)
        in64(:size(input)) = input
        allocate (in32, source=real(in64, real32))
        allocate (expected64, source=[gold, untouched])
        allocate (expected32, source=real(expected64, real32))
        allocate (out32(size(expected32)), out64(size(expected64)))

        kernel_name = get_kernel_string(operation)
        peer_index = 0_int32
        if (present(peer)) peer_index = peer
        nvariants = size(variants)
        if (any(operation == [KERNEL_COPY, KERNEL_COPY_PIPELINED])) nvariants = 1_int32

        options%slot_kind = KERNEL_SLOT_HOST
        options%co_threshold = 7_int32
        do precision = 32_int32, 64_int32, 32_int32
            if (precision == 32_int32) then
                storage_bytes = COMPLEX_STORAGE_SIZE
                in_ptr = c_loc(in32)
                out_ptr = c_loc(out32)
                gold_ptr = c_loc(expected32)
            else
                storage_bytes = DOUBLE_COMPLEX_STORAGE_SIZE
                in_ptr = c_loc(in64)
                out_ptr = c_loc(out64)
                gold_ptr = c_loc(expected64)
            end if

            do variant = 1, nvariants
                if (variants(variant)%val == HOST_KERNEL_CACHE_OBLIVIOUS%val .and. &
                    any(operation == [KERNEL_PACK, KERNEL_PACK_PIPELINED, KERNEL_UNPACK, KERNEL_UNPACK_PIPELINED])) cycle
                options%host_kernel = variants(variant)%val
                nmodes = 2_int32
                if (variants(variant)%val == HOST_KERNEL_CACHE_OBLIVIOUS%val) nmodes = 1_int32
                do mode = 1, nmodes
                    if (variants(variant)%val == HOST_KERNEL_CACHE_OBLIVIOUS%val) then
                        options%access_mode = DTFFT_ACCESS_MODE_CACHE_OBLIVIOUS
                        access_name = ''
                    else if (mode == 1) then
                        options%access_mode = DTFFT_ACCESS_MODE_READ
                        access_name = 'READ'
                    else
                        options%access_mode = DTFFT_ACCESS_MODE_WRITE
                        access_name = 'WRITE'
                    end if
                    write (name, '(a,1x,a,"->",a,1x,a,1x,a," f",i0," peer=",i0," dims=",*(1x,i0))') &
                       kernel_name%raw, trim(format_name(input_format)), trim(format_name(output_format)), &
                       trim(variant_names(variant)), trim(access_name), precision, peer_index, dims

                    if (variants(variant)%val == HOST_KERNEL_BASE%val .and. .not.present(locals)) &
                        call compare_datatype(trim(name), operation, dims, input_format, output_format, &
                                              storage_bytes, options%access_mode, in_ptr, gold_ptr)
                    call kernel%create(dims, DTFFT_ESTIMATE, storage_bytes, operation, locals, options=options, &
                                       input_format = input_format, output_format = output_format)
                    if (precision == 32_int32) then
                        out32 = real(untouched, real32)
                    else
                        out64 = untouched
                    end if
                    call cpu_time(started)
                    call kernel%execute(in_ptr, out_ptr, NULL_STREAM, peer)
                    call cpu_time(finished)
                    call kernel%destroy()

                    do mismatch = 1, size(expected64)
                        if (precision == 32_int32) then
                            if (out32(mismatch) /= expected32(mismatch)) exit
                        else
                            if (out64(mismatch) /= expected64(mismatch)) exit
                        end if
                    end do
                    call test%check(trim(name), mismatch > size(expected64))
                    if (mismatch <= size(expected64)) then
                        if (precision == 32_int32) then
                            actual_value = real(out32(mismatch), real64)
                            expected_value = real(expected32(mismatch), real64)
                        else
                            actual_value = out64(mismatch)
                            expected_value = expected64(mismatch)
                        end if
                        write (output_unit, '(a,i0,a,es16.8,a,es16.8)') &
                           '  Output element ', mismatch, ' = ', actual_value, ', expected ', expected_value
                    end if
                    if (test%failure_count() /= 0) then
                        call test%finalize()
                        error stop 1
                    end if
                    write (output_unit, '(a," SUCCESS ",es12.4," s")') trim(name), finished - started
                end do
            end do
        end do
        call kernel_name%destroy()
        deallocate (in32, out32, expected32, in64, out64, expected64)
    end subroutine execute_tests

    function format_name(format) result(name)
        type(dtfft_format_t), intent(in) :: format
        character(11)                     :: name

        select case (format%val)
        case (real_format%val)
            name = 'real'
        case (interleaved%val)
            name = 'interleaved'
        case (planar%val)
            name = 'planar'
        case default
            name = 'unknown'
        end select
    end function format_name
end program test_kernel_host_mixed
