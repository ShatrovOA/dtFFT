/*
 * Poisson equation in a solid cylinder (CPU, MPI and FFTW)
 *
 * Find the real field u(r,phi,z) satisfying
 *
 *   -(1/r) d/dr (r du/dr) - (1/r^2) d^2u/dphi^2 - d^2u/dz^2 = f(r,phi,z)
 *
 * for 0 < r < R, 0 <= phi < 2*pi, 0 <= z < L. The field is smooth at the
 * axis, vanishes at r = R, and is periodic in phi (period 2*pi) and z (period L).
 *
 * For verification, choose the following exact solution with s = r/R and q = 2*pi/L.
 * Substitution into the equation gives the source used by the solver:
 *   u_exact = (1-s^2) + (s^2-s^4) cos(2*phi+q*z),
 *   f       = 4/R^2 + [12*s^2/R^2 + q^2*(s^2-s^4)] cos(2*phi+q*z).
 *
 * Solution algorithm
 *   1. Sample f on the physical grid, including r = 0 and R and using one
 *      period in phi and z. Each rank stores its part as field[z][phi][r].
 *   2. Use the transpose-only plan to redistribute the real field from
 *      r-pencils to phi-pencils. This gives the mixed plan complete azimuthal
 *      lines for its first FFT and lets it use r as its final pencil axis.
 *   3. Apply the mixed forward transform: R2C in phi, C2C in z, NONE in r.
 *      For a mode exp(i*(m*phi + k*z)), k = 2*pi*kz/L, the second derivatives
 *      in phi and z multiply by -m^2 and -k^2. The radial amplitudes U of u
 *      and F of f therefore satisfy
 *        -U'' - U'/r + (m^2/r^2 + k^2)*U = F.
 *   4. For each local (m,kz), discretize this equation on its complete radial
 *      line with second-order centered differences. Impose U(R) = 0 and
 *      regularity at the axis: U'(0) = 0 for m = 0, U(0) = 0 otherwise.
 *      Solve the tridiagonal system by forward elimination from the axis and
 *      back substitution from the wall. Each rank solves its modes locally.
 *   5. Apply the inverse FFTs, transpose the real solution back to r-pencils
 *      and divide by nphi*nz to normalize the FFT pair.
 *   6. Compare u with u_exact using the maximum error over all ranks. Repeat
 *      with half the radial spacing to measure the order of convergence.
 *
 * Run with an optional filename to save the fine-grid solution for ParaView:
 *   DTFFT_PLATFORM=host mpiexec -n 4 ./build/examples/poisson_cylinder_cxx cylinder.vts
 */
#include <dtfft.hpp>
#include <mpi.h>
#include "poisson_cylinder_vts.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using Complex = std::complex<double>;
const double pi = std::acos(-1.0);
constexpr double radius = 1.0, length = 3.0;
constexpr int nphi = 360, nz = 256;

struct Sample {
    double solution, rhs;
};

// Evaluate the manufactured solution and its continuous source at one grid node.
Sample sample(double r, double phi, double z)
{
    const double s2 = (r / radius) * (r / radius);
    const double q = 2 * pi / length;
    const double mode = std::cos(2 * phi + q * z);
    const double profile = s2 * (1 - s2);
    return {(1 - s2) + profile * mode,
            4 / (radius * radius) + (12 * s2 / (radius * radius) + q * q * profile) * mode};
}

// Thomas algorithm on r_i = i*dr, from the axis to the wall. m is the integer
// azimuthal mode and k is the axial wavenumber in radians per unit length.
// line holds the complex Fourier amplitudes F(r_i) on entry and U(r_i) on return.
// The radial differences and the multipliers m^2/r^2 and k^2 are all real.
// Thus A*U = F uses the same tridiagonal A in A*Re(U) = Re(F) and
// A*Im(U) = Im(F). Each real elimination factor is computed once and applied
// to both components by the complex arithmetic on line.
void solve_radial(Complex* line, std::vector<double>& upper, double dr, int m, double k)
{
    const int wall = static_cast<int>(upper.size());
    const double h2inv = 1 / (dr * dr);

    // At the axis, m = 0 is even in r and Laplace_r(u)(0) = 2*u''(0).
    // Reflecting U_1 across the axis gives U_{-1} = U_1, so the first row is
    // (4/dr^2 + k^2)*U_0 - (4/dr^2)*U_1 = F_0. For m != 0, regularity
    // gives the first row U_0 = 0: a value at the axis is independent of phi.
    if (m == 0) {
        const double diagonal = 4 * h2inv + k * k;
        upper[0] = -4 * h2inv / diagonal;
        line[0] /= diagonal;
    } else {
        upper[0] = 0;
        line[0] = 0;
    }

    for (int i = 1; i < wall; ++i) {
        const double r = i * dr;
        // Centered differences for -u'' - u'/r + (m^2/r^2 + k^2)*u.
        const double lower = -h2inv + 1 / (2 * r * dr);
        const double diagonal = 2 * h2inv + (m / r) * (m / r) + k * k;
        // Eliminate U_{i-1} using the previous row. After division by the
        // pivot, the current row reads U_i + upper[i]*U_{i+1} = line[i].
        const double pivot = diagonal - lower * upper[i - 1];
        upper[i] = (-h2inv - 1 / (2 * r * dr)) / pivot;
        line[i] = (line[i] - lower * line[i - 1]) / pivot;
    }
    // The Dirichlet value U(R) = 0 supplies the starting value for the backward sweep.
    line[wall] = 0;
    for (int i = wall - 1; i >= 0; --i)
        line[i] -= upper[i] * line[i + 1];
}

// Solve on a nodal radial grid including both endpoints. Optionally save the physical field.
// Return the global maximum error against the manufactured solution.
double solve(int intervals, const char* output = nullptr)
{
    using namespace dtfft;
    const int nr = intervals + 1;
    const double dr = radius / intervals;

    // X, Y, Z below are dtFFT axis names local to each plan. In a pencil,
    // the aligned axis is contiguous and each line along it belongs to one rank.
    // The application supplies field[z][phi][r], so its fastest axis is r.
    // The desired FFT order is phi first (real input), z second (complex),
    // and r last so that the tridiagonal solver receives radial pencils.
    //
    // The extra plan bridges these two layouts. This PlanR2R constructor
    // selects transpose-only execution. Its X_TO_Y transpose redistributes
    // real samples among ranks and puts phi first in local memory.
    //
    // Buffer       Pencil in layout   Pencil in fft   Axes, fastest first
    // field        X                                  r, phi, z
    // phi_field    Y                  X               phi, z, r
    // spectrum                        Z               r, m, kz
    PlanR2R layout({nr, nphi, nz}, Precision::DOUBLE);
    const auto physical = layout.get_pencil(Layout::X_PENCILS);
    const auto azimuthal = layout.get_pencil(Layout::Y_PENCILS);
    // Pass this rank's actual starts and counts to the next plan. Its input
    // then matches the first plan's output, and both can use phi_field directly.
    const Pencil fft_input(azimuthal.get_starts(), azimuthal.get_counts());
    PlanMixed fft(fft_input, 
        {Transform::R2C, Transform::C2C, Transform::NONE}, {}, 
        Executor::FFTW3, MPI_COMM_WORLD, Precision::DOUBLE, Effort::EXHAUSTIVE);
    fft.report();


    const auto counts = physical.get_counts();
    const auto starts = physical.get_starts();
    // NONE leaves r in physical space. The transposes in fft still deliver
    // its output in Z-pencils, where Z is the third axis of fft, namely r.
    const auto radial = fft.get_pencil(Layout::Z_PENCILS);
    const auto modes = radial.get_counts();
    const auto offsets = radial.get_starts();
    if (offsets[0] != 0 || modes[0] != nr)
        throw std::runtime_error("The spectral pencil must contain a complete radial line");

    // phi_field participates in both plans, so it needs the larger allocation.
    // fft_size counts doubles; each complex coefficient occupies two doubles.
    const auto fft_size = fft.get_alloc_size();
    auto* field = layout.mem_alloc<double>(layout.get_alloc_size());
    auto* phi_field = fft.mem_alloc<double>(std::max(layout.get_alloc_size(), fft_size));
    auto* spectrum = fft.mem_alloc<Complex>((fft_size + 1) / 2);
    // Both plans run sequentially on this rank. Size one workspace for the
    // standalone transposes and the full mixed FFT, and reuse it in both directions.
    const auto aux_bytes = std::max(layout.get_aux_bytes_transpose(), fft.get_aux_bytes());
    void* aux = fft.mem_alloc(aux_bytes);
    std::vector<double> exact(physical.get_size());
    // Sample the continuous RHS on this rank's physical pencil. Periodic
    // axes omit their repeated endpoints; r includes both the axis and wall.
    // Keep exact in this same order for comparison after the inverse transforms.
    size_t index = 0;
    for (int iz = 0; iz < counts[2]; ++iz) {
        const double z = length * (starts[2] + iz) / nz;
        for (int ip = 0; ip < counts[1]; ++ip) {
            const double phi = 2 * pi * (starts[1] + ip) / nphi;
            for (int i = 0; i < nr; ++i, ++index) {
                const auto value = sample(i * dr, phi, z);
                field[index] = value.rhs;
                exact[index] = value.solution;
            }
        }
    }
    std::vector<double> upper(intervals);
    // Measure the full solve from the prepared RHS to the normalized physical solution.
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    DTFFT_CXX_CALL(layout.transpose(field, phi_field, Transpose::X_TO_Y, aux))
    // R2C along phi keeps floor(nphi/2)+1 independent angular modes of the
    // real RHS. C2C along z retains all nz Fourier bins for each angular mode.
    DTFFT_CXX_CALL(fft.forward(phi_field, spectrum, aux))

    // Each local (im, iz) selects one contiguous line of nr complex values.
    // offsets supplies the global mode numbers needed by the radial operator:
    // the upper axial bins represent negative frequencies in FFT ordering.
    // Every rank solves its own set of modes without MPI calls in this loop.
    for (int iz = 0; iz < modes[2]; ++iz) {
        const int bin = offsets[2] + iz;
        const int kz = bin <= nz / 2 ? bin : bin - nz;
        for (int im = 0; im < modes[1]; ++im) {
            auto* line = spectrum + (static_cast<size_t>(iz) * modes[1] + im) * nr;
            solve_radial(line, upper, dr, offsets[1] + im, 2 * pi * kz / length);
        }
    }

    // Now spectrum contains U. The inverse FFT recovers real samples in
    // phi_field; the inverse layout transpose restores field[z][phi][r].
    DTFFT_CXX_CALL(fft.backward(spectrum, phi_field, aux))
    DTFFT_CXX_CALL(layout.transpose(phi_field, field, Transpose::Y_TO_X, aux))
    // dtFFT's forward/backward pair contributes one factor per transformed axis.
    for (size_t i = 0; i < exact.size(); ++i)
        field[i] /= nphi * nz;
    const double elapsed = MPI_Wtime() - start;
    double solve_time;
    MPI_Reduce(&elapsed, &solve_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0)
        std::cout << "Total solve time (" << nr << " x " << nphi << " x " << nz << "): "
                  << 1000 * solve_time << " ms\n";

    double local_error = 0;
    for (size_t i = 0; i < exact.size(); ++i) {
        const double error = std::abs(field[i] - exact[i]);
        if (!std::isfinite(error)) throw std::runtime_error("Non-finite Poisson solution");
        local_error = std::max(local_error, error);
    }
    double max_error;
    MPI_Allreduce(&local_error, &max_error, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    if (output) write_cylinder_vts(output, nr, nphi, nz, radius, length, physical, field, exact);
    DTFFT_CXX_CALL(fft.mem_free(aux))
    DTFFT_CXX_CALL(fft.mem_free(spectrum))
    DTFFT_CXX_CALL(fft.mem_free(phi_field))
    DTFFT_CXX_CALL(layout.mem_free(field))
    return max_error;
}
} // namespace

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    try {
        dtfft::Config config;
        config.set_enable_mpi_backends(true);
#ifdef DTFFT_WITH_CUDA
        config.set_platform(dtfft::Platform::HOST);
#endif
        DTFFT_CXX_CALL(dtfft::set_config(config))
        if (argc > 2) throw std::runtime_error("Usage: poisson_cylinder_cxx [output.vts]");
        // The chosen angular and axial modes are resolved on both grids.
        // Halving dr should reduce the second-order radial error by about four.
        constexpr int coarse_intervals = 63, fine_intervals = 127;
        const double coarse = solve(coarse_intervals), fine = solve(fine_intervals, argc == 2 ? argv[1] : nullptr);
        const double order = std::log2(coarse / fine);
        if (rank == 0)
            std::cout << "Max error (" << coarse_intervals << " radial intervals): " << coarse
                      << "\nMax error (" << fine_intervals << " radial intervals): " << fine
                      << "\nObserved radial order: " << order << '\n';
        if (!(fine < 1.e-3 && order > 1.8 && order < 2.2))
            throw std::runtime_error("Expected second-order radial convergence");
        if (rank == 0 && argc == 2) std::cout << "Wrote " << argv[1] << '\n';
    } catch (const std::exception& e) {
        std::cerr << "Rank " << rank << ": " << e.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Finalize();
    return 0;
}
