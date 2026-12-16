/* Detect a single mode of a field with zero boundary values in X and periodic Y.
 *   mpiexec -n 2 ./build/examples/mixed_2d_c
 */
#include <complex.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "example_utils.h"

int main(int argc, char **argv)
{
    const int32_t nx = 31, ny = 24;
    const int32_t dims[] = {nx, ny};
    const dtfft_transform_t axes[] = {DTFFT_TRANSFORM_R2R, DTFFT_TRANSFORM_C2C};
    const dtfft_r2r_kind_t kinds[] = {DTFFT_DST_1, DTFFT_DST_1}; /* Only X uses a kind. */
    int rank;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    const dtfft_executor_t executor = mixed_example_executor();
    if (executor == DTFFT_EXECUTOR_NONE) {
        MPI_Finalize();
        return 77;
    }

    dtfft_plan_t plan;
    DTFFT_CALL(dtfft_create_plan_mixed(2, dims, axes, kinds, MPI_COMM_WORLD,
                                      DTFFT_DOUBLE, DTFFT_ESTIMATE, executor, &plan));
    int32_t starts[2], counts[2], out_starts[2], out_counts[2];
    size_t bytes;
    DTFFT_CALL(dtfft_get_local_sizes(plan, starts, counts, out_starts, out_counts, NULL));
    DTFFT_CALL(dtfft_get_alloc_bytes(plan, &bytes));
    void *field, *spectrum;
    DTFFT_CALL(dtfft_mem_alloc(plan, bytes, &field));
    DTFFT_CALL(dtfft_mem_alloc(plan, bytes, &spectrum));

    double *samples = malloc(bytes);
    double complex *modes = malloc(bytes);
    if (!samples || !modes) MPI_Abort(MPI_COMM_WORLD, 1);
    const double pi = acos(-1.0);
    for (int j = 0; j < counts[1]; ++j) {
        const double sign = (starts[1] + j) % 2 ? -1.0 : 1.0;
        for (int i = 0; i < counts[0]; ++i)
            samples[j * counts[0] + i] = sign * sin(3 * pi * (starts[0] + i + 1) / (nx + 1));
    }
    const size_t in_size = (size_t)counts[0] * counts[1];
    const size_t out_size = (size_t)out_counts[0] * out_counts[1];
#ifdef DTFFT_WITH_CUDA
    dtfft_platform_t platform;
    dtfft_stream_t stream = NULL;
    DTFFT_CALL(dtfft_get_platform(plan, &platform));
    if (platform == DTFFT_PLATFORM_CUDA) {
        DTFFT_CALL(dtfft_get_stream(plan, &stream));
    }
    doubleH2D(samples, field, in_size, platform);
    if (platform == DTFFT_PLATFORM_CUDA) { CUDA_SAFE_CALL(cudaDeviceSynchronize()); }
#else
    doubleH2D(samples, field, in_size);
#endif
    double tf = MPI_Wtime();
    DTFFT_CALL(dtfft_execute(plan, field, spectrum, DTFFT_EXECUTE_FORWARD, NULL));
#ifdef DTFFT_WITH_CUDA
    if (platform == DTFFT_PLATFORM_CUDA) { CUDA_SAFE_CALL(cudaStreamSynchronize((cudaStream_t)stream)); }
#endif
    tf = MPI_Wtime() - tf;

    /* In a Y pencil ky is contiguous. The third sine mode has index 2;
       the alternating sign along Y selects the Nyquist mode. */
    const size_t peak = (nx + 1) * ny;
    for (int i = 0; i < out_counts[1]; ++i) {
        for (int j = 0; j < out_counts[0]; ++j) {
            modes[i * out_counts[0] + j] = (out_starts[1] + i == 2 && out_starts[0] + j == ny / 2);
        }
    }
    if (rank == 0) printf("DST-I / Fourier spectrum: expected peak %zu at (2, %d)\n", peak, ny / 2);
#ifdef DTFFT_WITH_CUDA
    scaleComplexDouble(executor, spectrum, out_size, peak, platform, stream);
    checkAndReportComplexDouble(nx * ny, tf, -1.0, spectrum, out_size, modes, platform);
#else
    scaleComplexDouble(executor, spectrum, out_size, peak);
    checkAndReportComplexDouble(nx * ny, tf, -1.0, spectrum, out_size, modes);
#endif
    free(modes);
    free(samples);
    DTFFT_CALL(dtfft_mem_free(plan, spectrum));
    DTFFT_CALL(dtfft_mem_free(plan, field));
    DTFFT_CALL(dtfft_destroy(&plan));
    MPI_Finalize();
    return EXIT_SUCCESS;
}
