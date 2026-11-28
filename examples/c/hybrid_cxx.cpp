/*
 * Run on one node with one GPU rank and one CPU rank.
 *   mpiexec -n 2 ./build-hybrid/examples/hybrid_cxx
 */

#include <algorithm>
#include <complex>
#include <cstdio>
#include <cstdint>
#include <exception>
#include <vector>

#include <dtfft.hpp>
#include "example_utils.h"

int main(int argc, char **argv)
{
    using namespace dtfft;
    using Complex = std::complex<double>;

    constexpr int gpu_ranks = 1;
    int rank, comm_size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_size);
    if (comm_size <= gpu_ranks) {
        if (rank == 0) std::fprintf(stderr, "Launch more than %d MPI ranks.\n", gpu_ranks);
        MPI_Finalize();
        return 1;
    }

    const bool on_cuda = rank < gpu_ranks;
#ifndef DTFFT_WITH_MOCK_ENABLED
    if (on_cuda) { CUDA_SAFE_CALL(cudaSetDevice(rank)); }
#endif
    std::printf("Rank %d: %s\n", rank, on_cuda ? "CUDA" : "HOST");

    try {
        Config config;
        // User bricks add a reshape step, so give both exchanges an MPI backend.
        config.set_platform(on_cuda ? Platform::CUDA : Platform::HOST)
              .set_backend(Backend::MPI_P2P)
              .set_reshape_backend(Backend::MPI_P2P)
              .set_enable_z_slab(false);
        DTFFT_CXX_CALL(set_config(config));

        // Prefer FFTW on HOST and VkFFT on CUDA, with a fallback on each platform.
#ifdef DTFFT_WITH_FFTW
        const auto host_executor = Executor::FFTW3;
#else
        const auto host_executor = Executor::MKL;
#endif
#ifdef DTFFT_WITH_MOCK_ENABLED
        const auto cuda_executor = host_executor;
#elif defined(DTFFT_WITH_VKFFT)
        const auto cuda_executor = Executor::VKFFT;
#else
        const auto cuda_executor = Executor::CUFFT;
#endif
        const auto executor = on_cuda ? cuda_executor : host_executor;

        constexpr int32_t ny = 64;
        // Split X into contiguous bricks, with two units per CUDA rank and one per HOST rank.
        const int weight = on_cuda ? 2 : 1;
        const int total_weight = comm_size + gpu_ranks;
        const int weight_before = rank + std::min(rank, gpu_ranks);
        const int32_t nx = std::max(96, total_weight);
        const auto x_start = static_cast<int32_t>(static_cast<int64_t>(nx) * weight_before / total_weight);
        const auto x_end = static_cast<int32_t>(static_cast<int64_t>(nx) * (weight_before + weight) / total_weight);
        const Pencil input_brick({x_start, 0}, {x_end - x_start, ny});
        PlanC2C plan(input_brick, MPI_COMM_WORLD, Precision::DOUBLE, Effort::ESTIMATE, executor);
        DTFFT_CXX_CALL(plan.report());
        const auto platform = static_cast<int32_t>(plan.get_platform());
        const auto stream = on_cuda ? plan.get_stream() : nullptr;

        // The plan sizes and allocates buffers for all intermediate layouts.
        int32_t counts[2];
        DTFFT_CXX_CALL(plan.get_local_sizes(nullptr, counts));
        const auto alloc_bytes = plan.get_alloc_bytes();
        const auto aux_bytes = plan.get_aux_bytes();
        void *input = plan.mem_alloc(alloc_bytes);
        void *output = plan.mem_alloc(alloc_bytes);
        void *aux = aux_bytes > 0 ? plan.mem_alloc(aux_bytes) : nullptr;

        const size_t count = static_cast<size_t>(counts[0]) * counts[1];
        const auto sample = [rank](size_t i) {
            return Complex(rank + 1, (static_cast<double>(i % 13) - 6.0) / 13.0);
        };
        std::vector<Complex> host(count);
        for (size_t i = 0; i < count; ++i) host[i] = sample(i);
        complexDoubleH2D(host.data(), input, count, platform);
#ifndef DTFFT_WITH_MOCK_ENABLED
        if (on_cuda) { CUDA_SAFE_CALL(cudaDeviceSynchronize()); }
#endif

        // The plan reshapes the input bricks to pencils when executing the FFT.
        const double forward_start = MPI_Wtime();
        DTFFT_CXX_CALL(plan.execute(input, output, Execute::FORWARD, aux));
        if (on_cuda) { CUDA_SAFE_CALL(cudaStreamSynchronize(static_cast<cudaStream_t>(stream))); }
        const double tf = MPI_Wtime() - forward_start;

        const double backward_start = MPI_Wtime();
        DTFFT_CXX_CALL(plan.execute(output, input, Execute::BACKWARD, aux));
        if (on_cuda) { CUDA_SAFE_CALL(cudaStreamSynchronize(static_cast<cudaStream_t>(stream))); }
        const double tb = MPI_Wtime() - backward_start;

        const auto global_size = static_cast<size_t>(nx) * ny;
        scaleComplexDouble(static_cast<int32_t>(executor), input, count, global_size, platform, stream);
        checkAndReportComplexDouble(global_size, tf, tb, input, count, host.data(), platform);

        if (aux != nullptr) {
            DTFFT_CXX_CALL(plan.mem_free(aux));
        }
        DTFFT_CXX_CALL(plan.mem_free(output));
        DTFFT_CXX_CALL(plan.mem_free(input));
        DTFFT_CXX_CALL(plan.destroy());
    } catch (const std::exception &error) {
        fprintf(stderr, "Rank %d: %s\n", rank, error.what());
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Finalize();
    return 0;
}
