#ifdef __GFORTRAN__
# define STRINGIFY_(X) "X"
#else /* default stringification */
# define STRINGIFY_(X) #X
#endif

#define GPU_CALL(func,getErrorString) \
block; \
integer(c_int32_t) :: gpu_ierr, mpi_err, pos; \
character(len=:), allocatable :: fname; \
    gpu_ierr = func; \
    if (gpu_ierr /= 0_c_int32_t) then; \
        allocate (fname, source=adjustl(STRINGIFY_(func))); \
        pos = index(fname, "("); \
        write(error_unit, '(a,i0)') "'"//fname(1:pos - 1)//"' returned non-zero error code: '"//trim(getErrorString(gpu_ierr))//"' at "//__FILE__//":",__LINE__; \
        deallocate (fname); \
        call MPI_Abort(MPI_COMM_WORLD, gpu_ierr, mpi_err); \
    end if; \
end block

#define GPU_CALL_NOCHECK(func) \
block; \
    integer(c_int32_t) :: gpu_ierr; \
    gpu_ierr = func; \
end block

#ifdef DEVICE_NO_ERROR_CHECK
# define CUFFT_CALL(func) GPU_CALL_NOCHECK(func)
# define CUDA_CALL(func) GPU_CALL_NOCHECK(func)
# define NVRTC_CALL(func) GPU_CALL_NOCHECK(func)
# define NVSHMEM_CALL(func) GPU_CALL_NOCHECK(func)
# define NCCL_CALL(func) GPU_CALL_NOCHECK(func)
#else
# define CUFFT_CALL(func) GPU_CALL(func, cufftGetErrorString)
# define CUDA_CALL(func) GPU_CALL(func, cudaGetErrorString)
# define NVRTC_CALL(func) GPU_CALL(func, nvrtcGetErrorString)
# define NVSHMEM_CALL(func) GPU_CALL(func, to_str)
# define NCCL_CALL(func) GPU_CALL(func, ncclGetErrorString)
#endif
