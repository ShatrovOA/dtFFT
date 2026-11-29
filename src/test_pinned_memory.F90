program test_pinned_memory
    use iso_fortran_env, only: int32, int64
    use dtfft_pinned_memory, only: arena_allocated_bytes, arena_free_count
    use dtfft_pinned_memory, only: mpi_staging_group, mpi_staging_buffers, pinned_pool_scope, release_staging_buffers
    use test_suite, only: test_suite_t
    implicit none

    integer(int64), parameter :: small_bytes = 4096_int64, large_bytes = 1024_int64**2
    type(test_suite_t) :: test
    type(mpi_staging_group) :: small, large
    type(mpi_staging_buffers), pointer :: handle
    integer(int64) :: allocated_before
    integer(int32) :: frees_before

    call test%create("Pinned staging memory")

    allocated_before = arena_allocated_bytes
    call small%reserve(small_bytes)
    call large%reserve(large_bytes)
    call small%prepare()
    call test%check("only the prepared group allocates its pair", &
                    arena_allocated_bytes - allocated_before == 2 * small_bytes)
    call large%destroy()
    call small%destroy()

    call small%reserve(small_bytes)
    call small%prepare()
    call large%reserve(large_bytes)
    call large%acquire(handle)
    frees_before = arena_free_count
    call large%destroy()
    call test%check("handle keeps its arena alive", arena_free_count, frees_before)
    call release_staging_buffers(handle)
    call test%check("empty head arena freed while small group lives", arena_free_count, frees_before + 1)

    block
        type(pinned_pool_scope) :: scope
        call scope%open()
        call large%reserve(large_bytes)
        call large%prepare()
        allocated_before = arena_allocated_bytes
        frees_before = arena_free_count
        call large%destroy()
        call large%reserve(large_bytes)
        call large%prepare()
        call test%check("autotune reuses the cached arena", arena_allocated_bytes == allocated_before)
        call large%destroy()
        call test%check("autotune retains the empty head", arena_free_count, frees_before)
        call scope%close()
    end block
    call test%check("scope exit releases cached arena while small group lives", arena_free_count, frees_before + 1)
    call small%destroy()
    call test%check("last live arena freed", arena_free_count, frees_before + 2)

    block
        type(pinned_pool_scope) :: scope
        call scope%open()
        call large%reserve(large_bytes)
        call large%prepare()
        call large%destroy()
        allocated_before = arena_allocated_bytes
        frees_before = arena_free_count
        call small%reserve(small_bytes)
        call scope%close(small)
        call small%acquire(handle)
        call test%check("first exchange reuses autotune memory", arena_allocated_bytes == allocated_before)
        call test%check("selected group retains autotune memory", arena_free_count, frees_before)
        call release_staging_buffers(handle)
        call small%destroy()
        call test%check("selected group releases autotune memory", arena_free_count, frees_before + 1)
    end block
    call test%finalize()
end program test_pinned_memory
