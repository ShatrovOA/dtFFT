/*
 * Cosine transforms along X and Y and a real-to-complex Fourier transform along Z.
 * Run with DTFFT_PLATFORM=host (FFTW) or DTFFT_PLATFORM=cuda (VkFFT).
 *   mpiexec -n 2 ./build/examples/mixed_3d_cxx
 */
#include "mpi.h"
#include <dtfft.hpp>
#include <complex>
#include <iostream>
#include <stdexcept>
#include <vector>
#include "example_utils.h"

int main(int argc, char** argv)
{
    using namespace dtfft;
    using Complex = std::complex<double>;

    MPI_Init(&argc, &argv);
    try {
        const auto executor = static_cast<Executor>(mixed_example_executor());
        if (executor == Executor::NONE) {
            MPI_Finalize();
            return 77;
        }
        auto conf = Config().set_enable_datatype_backend(false).set_enable_mpi_backends(true);
        set_config(conf);
        // For field[z][y][x], X is contiguous. All three lists start with X.
        constexpr int32_t nx = 16, ny = 15, nz = 14;
        PlanMixed plan({nx, ny, nz}, {Transform::R2R, Transform::R2R, Transform::R2C},
            {R2RKind::DCT_2, R2RKind::DCT_2, R2RKind::DCT_2}, executor,
            MPI_COMM_WORLD, Precision::DOUBLE, Effort::EXHAUSTIVE);
        // Only the X and Y entries in the R2R kinds are used.

        DTFFT_CXX_CALL(plan.report())
        int32_t starts[3], counts[3], out_starts[3], out_counts[3];
        size_t alloc_size;
        DTFFT_CXX_CALL(plan.get_local_sizes(starts, counts, out_starts, out_counts, &alloc_size))
        const size_t local_size = static_cast<size_t>(counts[0]) * counts[1] * counts[2];

        // alloc_size is measured in doubles. Each complex output occupies two doubles.
        auto field = plan.mem_alloc<double>(alloc_size);
        const size_t spectrum_size = alloc_size / 2 + alloc_size % 2;
        auto spectrum = plan.mem_alloc<Complex>(spectrum_size);
        std::vector<double> samples(local_size, 0.0);
        constexpr double amplitude = 1.0;
        const bool has_origin = local_size && starts[0] == 0 && starts[1] == 0 && starts[2] == 0;
        if (has_origin) samples[0] = amplitude;
#ifdef DTFFT_WITH_CUDA
        const auto platform = static_cast<int32_t>(plan.get_platform());
        const bool on_cuda = platform == DTFFT_PLATFORM_CUDA;
        const auto stream = on_cuda ? plan.get_stream() : nullptr;
        doubleH2D(samples.data(), field, local_size, platform);
        if (on_cuda) { CUDA_SAFE_CALL(cudaDeviceSynchronize()); }
#else
        doubleH2D(samples.data(), field, local_size);
#endif

        double tf = MPI_Wtime();
        DTFFT_CXX_CALL(plan.forward(field, spectrum, nullptr))
#ifdef DTFFT_WITH_CUDA
        if (on_cuda) { CUDA_SAFE_CALL(cudaStreamSynchronize(static_cast<cudaStream_t>(stream))); }
#endif
        tf = MPI_Wtime() - tf;
        if (out_starts[0] == 0 && out_starts[1] == 0 && out_starts[2] == 0 &&
            out_counts[0] && out_counts[1] && out_counts[2]) {
            Complex dc;
#if defined(DTFFT_WITH_CUDA) && !defined(DTFFT_WITH_MOCK_ENABLED)
            if (on_cuda) {
                CUDA_SAFE_CALL(cudaMemcpy(&dc, spectrum, sizeof(dc), cudaMemcpyDeviceToHost));
            } else
#endif
            {
                dc = spectrum[0];
            }
            std::cout << "DC coefficient = " << dc
                      << " (expected " << Complex(4.0 * amplitude, 0.0) << ")\n";
            if (!(std::abs(dc - 4.0 * amplitude) < 1.e-12))
                throw std::runtime_error("Incorrect DC coefficient");
        }

        double tb = MPI_Wtime();
        DTFFT_CXX_CALL(plan.backward(spectrum, field, nullptr))
#ifdef DTFFT_WITH_CUDA
        if (on_cuda) { CUDA_SAFE_CALL(cudaStreamSynchronize(static_cast<cudaStream_t>(stream))); }
#endif
        tb = MPI_Wtime() - tb;
        constexpr size_t scale = (2 * nx) * (2 * ny) * nz;
#ifdef DTFFT_WITH_CUDA
        scaleDouble(static_cast<int32_t>(executor), field, local_size, scale, platform, stream);
        checkAndReportDouble(nx * ny * nz, tf, tb, field, local_size, samples.data(), platform);
#else
        scaleDouble(static_cast<int32_t>(executor), field, local_size, scale);
        checkAndReportDouble(nx * ny * nz, tf, tb, field, local_size, samples.data());
#endif
        DTFFT_CXX_CALL(plan.mem_free(spectrum))
        DTFFT_CXX_CALL(plan.mem_free(field))
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Finalize();
    return 0;
}
