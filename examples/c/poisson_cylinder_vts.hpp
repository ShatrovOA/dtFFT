#pragma once

#include <dtfft.hpp>
#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// Write a ParaView structured grid from distributed physical (r, phi, z) pencils.
// Each rank writes its own normalized solution and signed error, u - exact.
inline void write_cylinder_vts(const char* filename, int nr, int nphi, int nz,
                               double radius, double length, const dtfft::Pencil& pencil,
                               const double* u, const std::vector<double>& exact)
{
    const auto starts = pencil.get_starts();
    const auto counts = pencil.get_counts();
    // Include a copy of phi=0 at 2*pi and a copy of z=0 at L to close the mesh.
    const auto points = std::uint64_t(nr) * (nphi + 1) * (nz + 1);
    const std::uint64_t scalar_bytes = points * sizeof(double);
    const std::uint64_t prefix = sizeof(std::uint64_t);
    const std::uint16_t one = 1;
    const bool little = *reinterpret_cast<const unsigned char*>(&one) == 1;
    std::ostringstream extent;
    extent << "0 " << nr - 1 << " 0 " << nphi << " 0 " << nz;
    std::ostringstream xml;
    xml << "<VTKFile type=\"StructuredGrid\" version=\"1.0\" header_type=\"UInt64\" byte_order=\""
        << (little ? "LittleEndian" : "BigEndian") << "\">\n"
        << "<StructuredGrid WholeExtent=\"" << extent.str() << "\"><Piece Extent=\"" << extent.str() << "\">\n"
        << "<PointData Scalars=\"u\">\n"
        << "<DataArray type=\"Float64\" Name=\"u\" format=\"appended\" offset=\"0\"/>\n"
        << "<DataArray type=\"Float64\" Name=\"error\" format=\"appended\" offset=\""
        << prefix + scalar_bytes << "\"/>\n</PointData>\n"
        << "<Points><DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"appended\" offset=\""
        << 2 * (prefix + scalar_bytes) << "\"/></Points>\n"
        << "</Piece></StructuredGrid>\n<AppendedData encoding=\"raw\">\n_";
    const auto header = xml.str();
    const std::string footer = "\n</AppendedData>\n</VTKFile>\n";

    // Each appended array starts with its UInt64 byte count.
    const MPI_Offset u_offset = header.size() + prefix;
    const MPI_Offset error_offset = u_offset + scalar_bytes + prefix;
    const MPI_Offset xyz_offset = error_offset + scalar_bytes + prefix;
    const std::uint64_t xyz_bytes = 3 * scalar_bytes;
    const MPI_Offset end = xyz_offset + xyz_bytes;
    MPI_File file;
    if (MPI_File_open(MPI_COMM_WORLD, filename, MPI_MODE_CREATE | MPI_MODE_WRONLY, MPI_INFO_NULL, &file) != MPI_SUCCESS)
        throw std::runtime_error(std::string("Cannot open VTK output: ") + filename);
    MPI_File_set_errhandler(file, MPI_ERRORS_ARE_FATAL);
    MPI_File_set_size(file, end + footer.size());
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
        MPI_File_write_at(file, 0, header.data(), static_cast<int>(header.size()), MPI_BYTE, MPI_STATUS_IGNORE);
        for (auto offset : {u_offset, error_offset})
            MPI_File_write_at(file, offset - prefix, &scalar_bytes, sizeof(scalar_bytes), MPI_BYTE, MPI_STATUS_IGNORE);
        MPI_File_write_at(file, xyz_offset - prefix, &xyz_bytes, sizeof(xyz_bytes), MPI_BYTE, MPI_STATUS_IGNORE);
        MPI_File_write_at(file, end, footer.data(), static_cast<int>(footer.size()), MPI_BYTE, MPI_STATUS_IGNORE);
    }

    // Offsets are bytes in the default MPI file view. Split large writes at the MPI count limit.
    auto write_values = [&](MPI_Offset offset, const double* data, size_t count) {
        while (count > 0) {
            const int chunk = static_cast<int>(std::min<size_t>(count, std::numeric_limits<int>::max()));
            MPI_File_write_at(file, offset, data, chunk, MPI_DOUBLE, MPI_STATUS_IGNORE);
            offset += MPI_Offset(chunk) * sizeof(double);
            data += chunk;
            count -= chunk;
        }
    };

    const double two_pi = 2 * std::acos(-1.0);
    std::vector<double> xyz, error;
    auto write_rows = [&](int z, int first_phi, int rows, size_t source) {
        const size_t count = size_t(nr) * rows;
        const MPI_Offset point = (MPI_Offset(z) * (nphi + 1) + first_phi) * nr;
        xyz.resize(3 * count);
        error.resize(count);
        for (int j = 0; j < rows; ++j) {
            const double phi = two_pi * ((first_phi + j) % nphi) / nphi;
            const double cs = std::cos(phi), sn = std::sin(phi);
            for (int i = 0; i < nr; ++i) {
                const size_t p = size_t(j) * nr + i;
                const double r = radius * i / (nr - 1);
                xyz[3*p] = r * cs;
                xyz[3*p + 1] = r * sn;
                xyz[3*p + 2] = length * z / nz;
                error[p] = u[source + p] - exact[source + p];
            }
        }
        write_values(u_offset + point * sizeof(double), u + source, count);
        write_values(error_offset + point * sizeof(double), error.data(), count);
        write_values(xyz_offset + 3 * point * sizeof(double), xyz.data(), xyz.size());
    };
    for (int k = 0; k < counts[2] && counts[1] > 0; ++k) {
        const int z = starts[2] + k;
        const size_t source = size_t(k) * counts[1] * nr;
        auto write_plane = [&](int output_z) {
            write_rows(output_z, starts[1], counts[1], source);
            if (starts[1] == 0) write_rows(output_z, nphi, 1, source);
        };
        write_plane(z);
        if (z == 0) write_plane(nz);
    }
    MPI_File_close(&file);
}
