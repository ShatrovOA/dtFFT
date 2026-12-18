#include "include/dtfft_python_array.hpp"
#include <example_utils.h>
#include <complex>
#include <nanobind/stl/vector.h>

namespace py = nanobind;

template <typename T>
using Array = py::ndarray<T, py::any_contig>;

template <typename T>
using HostInput = py::ndarray<const T, py::any_contig, py::device::cpu>;

static void check_platform(int device, int32_t platform)
{
#ifdef DTFFT_WITH_CUDA
    check_array_device(device, platform == DTFFT_PLATFORM_CUDA);
#else
    (void)platform;
    check_array_device(device, false);
#endif
}

template <typename T, auto Scale, auto Copy, auto Report>
static void bind_array_utils(py::module_& m, const char* scale_name, const char* copy_name, const char* report_name)
{
    m.def(scale_name, [](int32_t executor, const Array<T>& buffer, size_t scale, int32_t platform, uintptr_t stream) {
        check_platform(buffer.device_type(), platform);
#ifdef DTFFT_WITH_CUDA
        Scale(executor, buffer.data(), buffer.size(), scale, platform, reinterpret_cast<dtfft_stream_t>(stream));
#else
        (void)stream;
        Scale(executor, buffer.data(), buffer.size(), scale);
#endif
    }, py::arg("executor"), py::arg("buffer").noconvert(), py::arg("scale"), py::arg("platform") = 0, py::arg("stream") = 0);

    m.def(copy_name, [](const HostInput<T>& src, const Array<T>& dst, int32_t platform) {
        check_platform(dst.device_type(), platform);
        if (src.size() > dst.size())
            throw py::value_error("Destination array is smaller than source");
#ifdef DTFFT_WITH_CUDA
        Copy(const_cast<T*>(src.data()), dst.data(), src.size(), platform);
#else
        Copy(const_cast<T*>(src.data()), dst.data(), src.size());
#endif
    }, py::arg("src").noconvert(), py::arg("dst").noconvert(), py::arg("platform") = 0);

    m.def(report_name, [](size_t n_global, double tf, double tb, const Array<const T>& buffer, const HostInput<T>& check, int32_t platform) {
        check_platform(buffer.device_type(), platform);
        if (check.size() > buffer.size())
            throw py::value_error("Buffer is smaller than reference array");
#ifdef DTFFT_WITH_CUDA
        Report(n_global, tf, tb, const_cast<T*>(buffer.data()), check.size(), const_cast<T*>(check.data()), platform);
#else
        Report(n_global, tf, tb, const_cast<T*>(buffer.data()), check.size(), const_cast<T*>(check.data()));
#endif
    }, py::arg("n_global"), py::arg("tf"), py::arg("tb"), py::arg("buffer").noconvert(), py::arg("check").noconvert(), py::arg("platform") = 0);
}

NB_MODULE(_dtfft_example_utils, m) {
    m.doc() = "Python bindings for dtFFT example and test support utilities";

    m.def("createGridDims", [](const std::vector<int32_t>& dims) {
            const int32_t ndims = static_cast<int32_t>(dims.size());
            std::vector<int32_t> dims_copy = dims;
            std::vector<int32_t> grid(ndims, 0), starts(ndims, 0), counts(ndims, 0);
            createGridDims(ndims, dims_copy.data(), grid.data(), starts.data(), counts.data());
            return py::make_tuple(grid, starts, counts);
    }, py::arg("dims"), "Returns tuple (grid, starts, counts) for provided global dimensions.");

    m.def("attach_gpu_to_process", []() {
            attach_gpu_to_process();
    }, "Binds process rank to GPU device for test execution.");

    bind_array_utils<float, scaleFloat, floatH2D, checkAndReportFloat>(
        m, "scaleFloat", "floatH2D", "checkAndReportFloat");
    bind_array_utils<double, scaleDouble, doubleH2D, checkAndReportDouble>(
        m, "scaleDouble", "doubleH2D", "checkAndReportDouble");
    bind_array_utils<std::complex<float>, scaleComplexFloat, complexFloatH2D, checkAndReportComplexFloat>(
        m, "scaleComplexFloat", "complexFloatH2D", "checkAndReportComplexFloat");
    bind_array_utils<std::complex<double>, scaleComplexDouble, complexDoubleH2D, checkAndReportComplexDouble>(
        m, "scaleComplexDouble", "complexDoubleH2D", "checkAndReportComplexDouble");
}
