#include "dtfft.h"
#include "cuSZp.h"
#include <vector>

static inline void 
prepare(int8_t ndims, int32_t *dims_, size_t storage_size, size_t *nbEle, uint3 *dims, cuszp_dim_t *dim, cuszp_type_t *type, cuszp_mode_t *mode)
{
    *dim = CUSZP_DIM_2D;
    dims->x = (unsigned int)dims_[0];
    dims->y = (unsigned int)dims_[1];
    dims->z = 1;
    if ( ndims == 3 )
    {
        dims->z = (unsigned int)dims_[2];
        *dim = CUSZP_DIM_3D;
    }
    *nbEle = dims->x * dims->y * dims->z;
    *type = storage_size == sizeof(float) ? CUSZP_TYPE_FLOAT : CUSZP_TYPE_DOUBLE;
    *mode = CUSZP_MODE_FIXED;
}

extern "C" {

size_t _dtfft_compress_cuszp(void *in, void *out, int8_t ndims, int32_t *dims, size_t storage_size, float errorBound, dtfft_stream_t stream)
{
    size_t cmpSize = 0;
    uint3 dims_;
    cuszp_dim_t dim;
    cuszp_type_t type;
    cuszp_mode_t mode;
    size_t nbEle;
    prepare(ndims, dims, storage_size, &nbEle, &dims_, &dim, &type, &mode);
    const auto cudaStream = static_cast<cudaStream_t>(stream);
    cuSZp_compress(in, static_cast<unsigned char *>(out), nbEle, &cmpSize, errorBound, dim, dims_, type, mode, cudaStream);

    // The fixed format stores one rate byte per 8x8 or 4x4x4 tile.
    const size_t tileWidth = ndims == 3 ? 4 : 8;
    const size_t tilesX = (dims_.x + tileWidth - 1) / tileWidth;
    const size_t tilesY = (dims_.y + tileWidth - 1) / tileWidth;
    const size_t tilesZ = ndims == 3 ? (dims_.z + tileWidth - 1) / tileWidth : 1;
    const size_t tileCount = tilesX * tilesY * tilesZ;
    if (cmpSize < tileCount)
        return 0;

    // cuSZp 3.0.0 can omit the rate array's alignment padding from its result.
    const size_t headerBytes = (tileCount + 3) / 4 * 4;
    cmpSize = (cmpSize + 3) / 4 * 4;
    if (cmpSize > headerBytes)
        return cmpSize;

    // With a single CUDA block, cuSZp may report only the rate array.
    // Recover the payload size from the rates already written by the kernel.
    std::vector<unsigned char> rates(tileCount);
    if (cudaStreamSynchronize(cudaStream) != cudaSuccess ||
        cudaMemcpy(rates.data(), out, rates.size(), cudaMemcpyDeviceToHost) != cudaSuccess)
        return 0;

    // Each nonzero tile stores an 8-byte sign mask and 8 bytes per bit plane.
    for (const auto rate : rates)
    {
        if (rate != 0)
            cmpSize += 8 * (1 + rate);
    }
    return cmpSize;
}

void _dtfft_decompress_cuszp(void *in, void *out, int8_t ndims, int32_t *dims, size_t cmpSize, size_t storage_size, float errorBound, dtfft_stream_t stream)
{
    uint3 dims_;
    cuszp_dim_t dim;
    cuszp_type_t type;
    cuszp_mode_t mode;
    size_t nbEle;
    prepare(ndims, dims, storage_size, &nbEle, &dims_, &dim, &type, &mode);
    cuSZp_decompress(out, reinterpret_cast<unsigned char *>(in), nbEle, cmpSize, errorBound, dim, dims_, type, mode, (cudaStream_t)stream);
}

}
