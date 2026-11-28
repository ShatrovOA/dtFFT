/*
 * Run on one node with one GPU rank and one CPU rank.
 *   mpiexec -n 2 ./build-hybrid/examples/hybrid_c
 */

#include <complex.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>

#include <dtfft.h>
#include "example_utils.h"

static double complex sample(int rank, size_t i)
{
    return (rank + 1) + ((double)(i % 13) - 6.0) / 13.0 * I;
}

int main(int argc, char **argv)
{
    // The row-major shape is [48][80]. dtFFT takes the fastest axis first.
    const int32_t dims[] = {80, 48};
    const int gpu_ranks = 1;
    int rank, comm_size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_size);
    if (comm_size <= gpu_ranks) {
        if (rank == 0) fprintf(stderr, "Launch more than %d MPI ranks.\n", gpu_ranks);
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    // The first gpu_ranks ranks use CUDA device IDs 0 through gpu_ranks - 1.
    const bool on_cuda = rank < gpu_ranks;
#ifndef DTFFT_WITH_MOCK_ENABLED
    if (on_cuda) { CUDA_SAFE_CALL(cudaSetDevice(rank)); }
#endif
    printf("Rank %d: %s\n", rank, on_cuda ? "CUDA" : "HOST");

    dtfft_config_t config;
    DTFFT_CALL(dtfft_create_config(&config));
    // MPI communication is shared by all ranks, while the platform is local.
    config.platform = on_cuda ? DTFFT_PLATFORM_CUDA : DTFFT_PLATFORM_HOST;
    config.backend = DTFFT_BACKEND_MPI_P2P;
    DTFFT_CALL(dtfft_set_config(&config));

    // Prefer MKL on HOST and cuFFT on CUDA when those executors are built.
#ifdef DTFFT_WITH_MKL
    const dtfft_executor_t host_executor = DTFFT_EXECUTOR_MKL;
#else
    const dtfft_executor_t host_executor = DTFFT_EXECUTOR_FFTW3;
#endif
#ifdef DTFFT_WITH_MOCK_ENABLED
    const dtfft_executor_t cuda_executor = host_executor;
#elif defined(DTFFT_WITH_CUFFT)
    const dtfft_executor_t cuda_executor = DTFFT_EXECUTOR_CUFFT;
#else
    const dtfft_executor_t cuda_executor = DTFFT_EXECUTOR_VKFFT;
#endif
    const dtfft_executor_t executor = on_cuda ? cuda_executor : host_executor;

    // Let dtFFT decompose the global dimensions and query this rank's share.
    dtfft_plan_t plan;
    DTFFT_CALL(dtfft_create_plan_c2c(2, dims, MPI_COMM_WORLD, DTFFT_DOUBLE, DTFFT_ESTIMATE, executor, &plan));
    DTFFT_CALL(dtfft_report(plan));
    dtfft_stream_t stream = NULL;
    if (on_cuda) { DTFFT_CALL(dtfft_get_stream(plan, &stream)); }

    size_t alloc_bytes, aux_bytes;
    int32_t counts[2];
    DTFFT_CALL(dtfft_get_local_sizes(plan, NULL, counts, NULL, NULL, NULL));
    DTFFT_CALL(dtfft_get_alloc_bytes(plan, &alloc_bytes));
    DTFFT_CALL(dtfft_get_aux_bytes(plan, &aux_bytes));

    // Buffers returned by the plan belong to the platform of this rank.
    void *input, *output, *aux = NULL;
    DTFFT_CALL(dtfft_mem_alloc(plan, alloc_bytes, &input));
    DTFFT_CALL(dtfft_mem_alloc(plan, alloc_bytes, &output));
    if (aux_bytes > 0) {
        DTFFT_CALL(dtfft_mem_alloc(plan, aux_bytes, &aux));
    }

    const size_t count = (size_t)counts[0] * counts[1];
    const size_t bytes = count * sizeof(double complex);
    double complex *host = malloc(bytes);
    if (host == NULL) MPI_Abort(MPI_COMM_WORLD, 1);
    for (size_t i = 0; i < count; ++i) host[i] = sample(rank, i);
    // The existing helper copies to device memory on CUDA and host memory on HOST.
    complexDoubleH2D(host, input, count, (int32_t)config.platform);
#ifndef DTFFT_WITH_MOCK_ENABLED
    if (on_cuda) { CUDA_SAFE_CALL(cudaDeviceSynchronize()); }
#endif

    // Every rank participates in both collective executions.
    const double forward_start = MPI_Wtime();
    DTFFT_CALL(dtfft_execute(plan, input, output, DTFFT_EXECUTE_FORWARD, aux));
    if (on_cuda) { CUDA_SAFE_CALL(cudaStreamSynchronize((cudaStream_t)stream)); }
    const double tf = MPI_Wtime() - forward_start;

    const double backward_start = MPI_Wtime();
    DTFFT_CALL(dtfft_execute(plan, output, input, DTFFT_EXECUTE_BACKWARD, aux));
    if (on_cuda) { CUDA_SAFE_CALL(cudaStreamSynchronize((cudaStream_t)stream)); }
    const double tb = MPI_Wtime() - backward_start;

    const size_t global_size = (size_t)dims[0] * dims[1];
    scaleComplexDouble((int32_t)executor, input, count, global_size, (int32_t)config.platform, stream);
    checkAndReportComplexDouble(global_size, tf, tb, input, count, host, (int32_t)config.platform);

    free(host);
    if (aux != NULL) {
        DTFFT_CALL(dtfft_mem_free(plan, aux));
    }
    DTFFT_CALL(dtfft_mem_free(plan, output));
    DTFFT_CALL(dtfft_mem_free(plan, input));
    DTFFT_CALL(dtfft_destroy(&plan));
    MPI_Finalize();
    return 0;
}
