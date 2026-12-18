#include "include/dtfft_python_array.hpp"
#include <mpi.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <new>

namespace py = nanobind;

namespace {

void* check_buffers(const dtfft::Plan& plan, const PlanArray& in,
                    const PlanArray& out, const PlanArray& aux)
{
#ifdef DTFFT_WITH_CUDA
    const bool cuda = plan.get_platform() == dtfft::Platform::CUDA;
#else
    (void)plan;
    constexpr bool cuda = false;
#endif
    check_array_device(in.device_type(), cuda);
    check_array_device(out.device_type(), cuda);
    if (!aux.is_valid())
        return nullptr;
    check_array_device(aux.device_type(), cuda);
    return aux.data();
}

// Keep the actual DLPack or buffer exports alive while dtFFT uses their pointers.
struct RequestHandle {
    dtfft_request_t value;
    PlanArray in, out, aux;
};

} // namespace

NB_MODULE(_dtfft, m)
{
    m.doc() = "Python bindings for the dtFFT library";

    m.def("is_fftw_enabled", []() {
#ifdef DTFFT_WITH_FFTW
        return py::bool_(true);
#else
        return py::bool_(false);
#endif
    }, "Check if FFTW3 is available.");


    m.def("is_mkl_enabled", []() {
#ifdef DTFFT_WITH_MKL
        return py::bool_(true);
#else
        return py::bool_(false);
#endif
    }, "Check if MKL is available.");


    m.def("is_cufft_enabled", []() {
#ifdef DTFFT_WITH_CUFFT
        return py::bool_(true);
#else
        return py::bool_(false);
#endif
    }, "Check if CUFFT is available.");


    m.def("is_vkfft_enabled", []() {
#ifdef DTFFT_WITH_VKFFT
        return py::bool_(true);
#else
        return py::bool_(false);
#endif
    }, "Check if VkFFT is available.");


    m.def("is_transpose_only_enabled", []() {
#ifdef DTFFT_TRANSPOSE_ONLY
        return py::bool_(true);
#else
        return py::bool_(false);
#endif
    }, "Check if dtFFT was built in transpose-only mode.");


    m.def("is_nccl_enabled", []() {
#ifdef DTFFT_WITH_NCCL
        return py::bool_(true);
#else
        return py::bool_(false);
#endif
    }, "Check if NCCL is available.");


    m.def("is_nvshmem_enabled", []() {
#ifdef DTFFT_WITH_NVSHMEM
        return py::bool_(true);
#else
        return py::bool_(false);
#endif
    }, "Check if NVSHMEM is available.");


#ifdef DTFFT_WITH_COMPRESSION
    m.def("is_compression_enabled", []() {
        return py::bool_(true);
    }, "Check if compression backends are available.");

    py::enum_<dtfft::CompressionMode>(m, "CompressionMode", "Compression mode")
        .value("LOSSLESS", dtfft::CompressionMode::LOSSLESS, "Lossless compression mode")
        .value("FIXED_RATE", dtfft::CompressionMode::FIXED_RATE, "Fixed rate compression mode")
        .value("FIXED_PRECISION", dtfft::CompressionMode::FIXED_PRECISION, "Fixed precision compression mode")
        .value("FIXED_ACCURACY", dtfft::CompressionMode::FIXED_ACCURACY, "Fixed accuracy compression mode");

    py::enum_<dtfft::CompressionLib>(m, "CompressionLib", "Compression library")
        .value("NONE", dtfft::CompressionLib::NONE, "No compression library selected")
        .value("ZFP", dtfft::CompressionLib::ZFP, "ZFP compression library")
        .value("SZ3", dtfft::CompressionLib::SZ3, "SZ3 compression library")
        .value("SZP", dtfft::CompressionLib::SZP, "SZp compression library")
        // .value("CUSZ", dtfft::CompressionLib::CUSZ, "cuSZ GPU compression library")
        .value("CUSZP", dtfft::CompressionLib::CUSZP, "cuSZp GPU compression library")
        .value("BITCOMP", dtfft::CompressionLib::BITCOMP, "bitcomp compression library");

    py::class_<dtfft::CompressionConfig>(m, "CompressionConfig", "Compression configuration")
        .def(py::init<dtfft::CompressionLib, dtfft::CompressionMode, double, int32_t, double>(),
            py::arg("compression_lib") = dtfft::CompressionLib::ZFP,
            py::arg("compression_mode") = dtfft::CompressionMode::LOSSLESS,
            py::arg("rate") = 0.0, py::arg("precision") = 0, py::arg("tolerance") = 0.0,
            "Creates CompressionConfig with specified parameters.")
        .def_ro("compression_lib", &dtfft::CompressionConfig::compression_lib)
        .def_ro("compression_mode", &dtfft::CompressionConfig::compression_mode)
        .def_ro("rate", &dtfft::CompressionConfig::rate)
        .def_ro("precision", &dtfft::CompressionConfig::precision)
        .def_ro("tolerance", &dtfft::CompressionConfig::tolerance)
        .def("__repr__", [](const dtfft::CompressionConfig& config) {
            std::string repr = "CompressionConfig(";
            switch (config.compression_lib) {
            case dtfft::CompressionLib::NONE:
                repr += "lib=NONE";
                break;
            case dtfft::CompressionLib::ZFP:
                repr += "lib=ZFP";
                break;
            case dtfft::CompressionLib::SZ3:
                repr += "lib=SZ3";
                break;
            case dtfft::CompressionLib::SZP:
                repr += "lib=SZp";
                break;
            // case dtfft::CompressionLib::CUSZ:
            //     repr += "lib=CUSZ";
            //     break;
            case dtfft::CompressionLib::CUSZP:
                repr += "lib=cuSZp";
                break;
            case dtfft::CompressionLib::BITCOMP:
                repr += "lib=bitcomp";
                break;
            default:
                break;
            }
            repr += ", ";
            switch (config.compression_mode) {
            case dtfft::CompressionMode::LOSSLESS:
                repr += "mode=LOSSLESS";
                break;
            case dtfft::CompressionMode::FIXED_RATE:
                repr += "mode=FIXED_RATE, rate=" + std::to_string(config.rate);
                break;
            case dtfft::CompressionMode::FIXED_PRECISION:
                if (config.compression_lib == dtfft::CompressionLib::ZFP) {
                    repr += "mode=FIXED_PRECISION, precision=" + std::to_string(config.precision);
                } else {
                    repr += "mode=FIXED_PRECISION, tolerance=" + std::to_string(config.tolerance);
                }
                // repr += "mode=FIXED_PRECISION, precision=" + std::to_string(config.precision);
                break;
            case dtfft::CompressionMode::FIXED_ACCURACY:
                repr += "mode=FIXED_ACCURACY, tolerance=" + std::to_string(config.tolerance);
                break;
            default:
                break;
            }
            return repr + ")";
        });
#else

    m.def("is_compression_enabled", []() {
        return py::bool_(false);
    }, "Check if compression backends are available.");
#endif


    m.def("is_sz3_enabled", []() {
#ifdef DTFFT_WITH_SZ3
        return py::bool_(true);
#else
        return py::bool_(false);
#endif
    }, "Check if SZ3 compression is available.");


    m.def("is_szp_enabled", []() {
#ifdef DTFFT_WITH_SZP
        return py::bool_(true);
#else
        return py::bool_(false);
#endif
    }, "Check if SZp compression is available.");


    m.def("is_zfp_enabled", []() {
#ifdef DTFFT_WITH_ZFP
        return py::bool_(true);
#else
        return py::bool_(false);
#endif
    }, "Check if ZFP compression is available.");


    m.def("is_cuszp_enabled", []() {
#ifdef DTFFT_WITH_CUSZP
        return py::bool_(true);
#else
        return py::bool_(false);
#endif
    }, "Check if cuSZp compression is available.");

    m.def("is_bitcomp_enabled", []() {
#ifdef DTFFT_WITH_BITCOMP
        return py::bool_(true);
#else
        return py::bool_(false);
#endif
    }, "Check if bitcomp compression is available.");


#ifdef DTFFT_WITH_CUDA
    m.def("is_cuda_enabled", []() { return py::bool_(true); }, "Check if CUDA is available.");

    py::enum_<dtfft::Platform>(m, "Platform", "Execution platform for dtFFT plans.")
        .value("HOST", dtfft::Platform::HOST, "Run on the CPU. This is the default even when dtFFT is built with CUDA support.")
        .value("CUDA", dtfft::Platform::CUDA, "Run on a CUDA-capable GPU.");
#else
    m.def("is_cuda_enabled", []() { return py::bool_(false); }, "Check if CUDA is available.");
#endif

    py::enum_<dtfft::Backend>(m, "Backend", "Various backends available in dtFFT.")
        .value("MPI_DATATYPE", dtfft::Backend::MPI_DATATYPE, "Backend that uses MPI datatypes.")
        .value("MPI_P2P", dtfft::Backend::MPI_P2P, "MPI peer-to-peer algorithm")
        .value("MPI_P2P_PIPELINED", dtfft::Backend::MPI_P2P_PIPELINED, "MPI peer-to-peer algorithm with overlapping data copying and unpacking")
        .value("MPI_A2A", dtfft::Backend::MPI_A2A, "MPI backend using MPI_Alltoall[v]")
        .value("MPI_RMA", dtfft::Backend::MPI_RMA, "MPI backend using one-sided communications")
        .value("MPI_RMA_PIPELINED", dtfft::Backend::MPI_RMA_PIPELINED, "MPI backend using pipelined one-sided communications")
        .value("MPI_P2P_SCHEDULED", dtfft::Backend::MPI_P2P_SCHEDULED, "MPI peer-to-peer algorithm with scheduled communication")
        .value("MPI_P2P_FUSED", dtfft::Backend::MPI_P2P_FUSED, "MPI peer-to-peer pipelined algorithm with overlapping packing, exchange and unpacking with scheduled communication")
        .value("MPI_RMA_FUSED", dtfft::Backend::MPI_RMA_FUSED, "MPI RMA pipelined algorithm with overlapping packing, exchange and unpacking with scheduled communication")
        .value("MPI_P2P_COMPRESSED", dtfft::Backend::MPI_P2P_COMPRESSED, "MPI peer-to-peer fused backend with compression")
        .value("MPI_RMA_COMPRESSED", dtfft::Backend::MPI_RMA_COMPRESSED, "MPI RMA fused backend with compression")
        .value("NCCL", dtfft::Backend::NCCL, "NCCL backend")
        .value("NCCL_PIPELINED", dtfft::Backend::NCCL_PIPELINED, "NCCL backend with overlapping data copying and unpacking")
        .value("NCCL_COMPRESSED", dtfft::Backend::NCCL_COMPRESSED, "NCCL backend with compression")
        .value("CUFFTMP", dtfft::Backend::CUFFTMP, "cuFFTMp backend")
        .value("CUFFTMP_PIPELINED", dtfft::Backend::CUFFTMP_PIPELINED, "cuFFTMp backend with an additional internal buffer")
        .value("ADAPTIVE", dtfft::Backend::ADAPTIVE, "Adaptive backend selection")
        .value("NONE", dtfft::Backend::NONE, "Backend is not defined");

    m.def("get_backend_string", &dtfft::get_backend_string, "Returns string with name of backend provided as argument.");

    //=========================================================================
    // Classes (former Enums)
    //=========================================================================
    py::enum_<dtfft::Execute>(m, "Execute", "This class lists valid `execute_type` parameters that can be passed to Plan.execute.")
        .value("FORWARD", dtfft::Execute::FORWARD, "Perform XYZ --> YZX --> ZXY plan execution (Forward)")
        .value("BACKWARD", dtfft::Execute::BACKWARD, "Perform ZXY --> YZX --> XYZ plan execution (Backward)");

    py::enum_<dtfft::Transpose>(m, "Transpose", "This class lists valid ``transpose_type`` parameters that can be passed to Plan.transpose.")
        .value("X_TO_Y", dtfft::Transpose::X_TO_Y, "Transpose from Fortran X aligned to Fortran Y aligned")
        .value("Y_TO_X", dtfft::Transpose::Y_TO_X, "Transpose from Fortran Y aligned to Fortran X aligned")
        .value("Y_TO_Z", dtfft::Transpose::Y_TO_Z, "Transpose from Fortran Y aligned to Fortran Z aligned")
        .value("Z_TO_Y", dtfft::Transpose::Z_TO_Y, "Transpose from Fortran Z aligned to Fortran Y aligned")
        .value("X_TO_Z", dtfft::Transpose::X_TO_Z, "Transpose from Fortran X aligned to Fortran Z aligned.\nNote: This value is valid to pass only in 3D Plan and value returned by Plan.get_z_slab_enabled must be `true`")
        .value("Z_TO_X", dtfft::Transpose::Z_TO_X, "Transpose from Fortran Z aligned to Fortran X aligned.\nNote: This value is valid to pass only in 3D Plan and value returned by Plan.get_z_slab_enabled must be `true`");

    py::enum_<dtfft::Layout>(m, "Layout", "This class lists valid layout parameters that can be passed to Plan.get_pencil.")
        .value("X_BRICKS", dtfft::Layout::X_BRICKS, "X-brick layout")
        .value("X_PENCILS", dtfft::Layout::X_PENCILS, "X-pencil layout")
        .value("X_PENCILS_FOURIER", dtfft::Layout::X_PENCILS_FOURIER, "X-pencil Fourier layout for R2C plans")
        .value("Y_PENCILS", dtfft::Layout::Y_PENCILS, "Y-pencil layout")
        .value("Z_PENCILS", dtfft::Layout::Z_PENCILS, "Z-pencil layout")
        .value("Z_BRICKS", dtfft::Layout::Z_BRICKS, "Z-brick layout");

    py::enum_<dtfft::Reshape> reshape(m, "Reshape", "This class lists valid reshape types that can be passed to Plan.reshape.");
    reshape
        .value("X_BRICKS_TO_PENCILS", dtfft::Reshape::X_BRICKS_TO_PENCILS, "Reshape from X bricks to X pencils")
        .value("X_PENCILS_TO_BRICKS", dtfft::Reshape::X_PENCILS_TO_BRICKS, "Reshape from X pencils to X bricks")
        .value("Z_BRICKS_TO_PENCILS", dtfft::Reshape::Z_BRICKS_TO_PENCILS, "Reshape from Z bricks to Z pencils in 3D or from Y bricks to Y pencils in 2D.")
        .value("Z_PENCILS_TO_BRICKS", dtfft::Reshape::Z_PENCILS_TO_BRICKS, "Reshape from Z pencils to Z bricks in 3D or from Y pencils to Y bricks in 2D.");
    // Duplicate enum values in nanobind create distinct objects. Keep Y as aliases of Z.
    auto add_reshape_alias = [&](const char* alias, const char* name) {
        py::object member = reshape.attr(name);
#if PY_VERSION_HEX >= 0x030D0000
        member.attr("_add_alias_")(alias);
#else
        reshape.attr(alias) = member;
        reshape.attr("_member_map_")[alias] = member;
#endif
    };
    add_reshape_alias("Y_BRICKS_TO_PENCILS", "Z_BRICKS_TO_PENCILS");
    add_reshape_alias("Y_PENCILS_TO_BRICKS", "Z_PENCILS_TO_BRICKS");

    py::enum_<dtfft::TransposeMode>(m, "TransposeMode", "This class lists possible local transposition modes for generic backends.")
        .value("PACK", dtfft::TransposeMode::PACK, "Perform transposition during packing")
        .value("UNPACK", dtfft::TransposeMode::UNPACK, "Perform transposition during unpacking");

    py::enum_<dtfft::AccessMode>(m, "AccessMode", "This class lists memory access modes for local transposition in generic backends.")
        .value("WRITE", dtfft::AccessMode::WRITE, "Write-aligned access")
        .value("READ", dtfft::AccessMode::READ, "Read-aligned access")
        .value("CACHE_OBLIVIOUS", dtfft::AccessMode::CACHE_OBLIVIOUS, "Cache oblivious approach");

    py::enum_<dtfft::Precision>(m, "Precision", "This class lists valid `precision` parameters that can be passed to Plan constructors.")
        .value("SINGLE", dtfft::Precision::SINGLE, "Use Single precision")
        .value("DOUBLE", dtfft::Precision::DOUBLE, "Use Double precision");

    py::enum_<dtfft::Effort>(m, "Effort", "This class lists valid `effort` parameters that can be passed to Plan constructors.")
        .value("ESTIMATE", dtfft::Effort::ESTIMATE, "Create plan as fast as possible")
        .value("MEASURE", dtfft::Effort::MEASURE, "Will attempt to find best MPI Grid decomposition.\nPassing this flag and MPI Communicator with cartesian topology to any Plan Constructor is same as Effort::ESTIMATE.")
        .value("PATIENT", dtfft::Effort::PATIENT, "Same as Effort::MEASURE plus cycle through various send and receive MPI_Datatypes.\nFor GPU Build this flag will run autotune procedure to find best backend")
        .value("EXHAUSTIVE", dtfft::Effort::EXHAUSTIVE, "Same as Effort::PATIENT plus autotune all possible kernels and reshape backends.");

    py::enum_<dtfft::Executor>(m, "Executor", "This class lists available FFT executors.")
        .value("NONE", dtfft::Executor::NONE, "Do not create any FFT plans. Creates transpose only plan.")
        .value("FFTW3", dtfft::Executor::FFTW3, "FFTW3 Executor (Host only)")
        .value("MKL", dtfft::Executor::MKL, "MKL DFTI Executor (Host only)")
        .value("CUFFT", dtfft::Executor::CUFFT, "CUFFT Executor (GPU Only)")
        .value("VKFFT", dtfft::Executor::VKFFT, "VkFFT Executor (GPU Only)");

    py::enum_<dtfft::R2RKind>(m, "R2RKind", "Real-to-Real FFT kinds available in dtFFT")
        .value("DCT_1", dtfft::R2RKind::DCT_1, "DCT-I (Logical N=2*(n-1), inverse is R2RKind::DCT_1)")
        .value("DCT_2", dtfft::R2RKind::DCT_2, "DCT-II (Logical N=2*n, inverse is R2RKind::DCT_3)")
        .value("DCT_3", dtfft::R2RKind::DCT_3, "DCT-III (Logical N=2*n, inverse is R2RKind::DCT_2)")
        .value("DCT_4", dtfft::R2RKind::DCT_4, "DCT-IV (Logical N=2*n, inverse is R2RKind::DCT_4)")
        .value("DST_1", dtfft::R2RKind::DST_1, "DST-I (Logical N=2*(n+1), inverse is R2RKind::DST_1)")
        .value("DST_2", dtfft::R2RKind::DST_2, "DST-II (Logical N=2*n, inverse is R2RKind::DST_3)")
        .value("DST_3", dtfft::R2RKind::DST_3, "DST-III (Logical N=2*n, inverse is R2RKind::DST_2)")
        .value("DST_4", dtfft::R2RKind::DST_4, "DST-IV (Logical N=2*n, inverse is R2RKind::DST_4)");

    py::enum_<dtfft::Transform>(m, "Transform", "Transform types for individual axes of a mixed plan.")
        .value("NONE", dtfft::Transform::NONE, "Preserve values along this axis during redistribution")
        .value("C2C", dtfft::Transform::C2C, "Complex-to-complex Fourier transform")
        .value("R2C", dtfft::Transform::R2C, "Real-to-complex Fourier transform")
        .value("R2R", dtfft::Transform::R2R, "Real-to-real transform selected by R2RKind");

    // Preserve the public error message for both throwing C++ calls and status codes.
    auto exception = py::steal<py::object>(PyErr_NewException("dtfft._dtfft.Exception", PyExc_RuntimeError, nullptr));
    if (!exception.is_valid())
        throw py::python_error();
    m.attr("Exception") = exception;
    py::register_exception_translator([](const std::exception_ptr& error, void* type) {
        try {
            std::rethrow_exception(error);
        } catch (const dtfft::Exception& ex) {
            PyErr_SetString(static_cast<PyObject*>(type),
                            dtfft_get_error_string(static_cast<dtfft_error_t>(ex.get_error_code())));
        }
    }, exception.ptr());

    //=========================================================================
    // Free Functions
    //=========================================================================
    // Expose the entire allocation so a smaller Fortran-order view also
    // retains its backing memory and the plan that owns it.
    m.def("_host_buffer", [](uintptr_t ptr, size_t bytes, py::handle owner) {
        return py::ndarray<py::numpy, uint8_t>(reinterpret_cast<void*>(ptr), {bytes}, owner);
    });

    m.def("set_config", [](const dtfft::Config& config) { DTFFT_CXX_CALL(dtfft::set_config(config)) }, "Sets configuration values to dtFFT. Must be called before plan creation to take effect.");

    //=========================================================================
    // Classes
    //=========================================================================
    py::class_<dtfft::Version>(m, "Version", "dtFFT version information")
        .def_prop_ro_static("MAJOR", [](py::object) { return dtfft::Version::MAJOR; }, "dtFFT Major Version")
        .def_prop_ro_static("MINOR", [](py::object) { return dtfft::Version::MINOR; }, "dtFFT Minor Version")
        .def_prop_ro_static("PATCH", [](py::object) { return dtfft::Version::PATCH; }, "dtFFT Patch Version")
        .def_prop_ro_static("CODE", [](py::object) { return dtfft::Version::CODE; }, "dtFFT Version Code. Can be used for version comparison")
        .def_static("get", static_cast<int32_t (*)() noexcept>(&dtfft::Version::get), "Get Version Code defined during compilation")
        .def_static("get", static_cast<int32_t (*)(int32_t, int32_t, int32_t) noexcept>(&dtfft::Version::get), "Get Version Code based on input parameters", py::arg("major"), py::arg("minor"), py::arg("patch"));

    py::enum_<dtfft::Format>(m, "Format", "Physical storage format of pencil elements.")
        .value("REAL", dtfft::Format::REAL, "One real scalar per element.")
        .value("COMPLEX_INTERLEAVED", dtfft::Format::COMPLEX_INTERLEAVED, "Alternating real and imaginary components.")
        .value("COMPLEX_PLANAR", dtfft::Format::COMPLEX_PLANAR, "Each row stores its real components followed by its imaginary components.");

    py::class_<dtfft::Pencil>(m, "Pencil", "Class to handle Pencils")
        .def(py::init<const std::vector<int32_t>&, const std::vector<int32_t>&>(),
            py::arg("starts"), py::arg("counts"), "Creates Pencil from local starts and counts in natural Fortran order.")
        .def("get_ndims", &dtfft::Pencil::get_ndims, "Number of dimensions in a pencil")
        .def("get_dim", &dtfft::Pencil::get_dim, "Aligned dimension id starting from 1")
        .def("get_starts", &dtfft::Pencil::get_starts, "Local starts in natural Fortran order")
        .def("get_counts", &dtfft::Pencil::get_counts, "Local counts in natural Fortran order")
        .def("get_format", &dtfft::Pencil::get_format, "Physical storage format of a pencil obtained from the plan.")
        .def("get_size", &dtfft::Pencil::get_size, "Total number of elements in a pencil");

    py::class_<dtfft::Config> config(m, "Config", "Class to set additional configuration parameters");
    config.def(py::init<>(), "Creates and sets default configuration values")
        .def_ro("enable_log", &dtfft::Config::enable_log)
        .def_ro("enable_z_slab", &dtfft::Config::enable_z_slab)
        .def_ro("enable_y_slab", &dtfft::Config::enable_y_slab)
        .def_ro("measure_warmup_iters", &dtfft::Config::n_measure_warmup_iters)
        .def_ro("measure_iters", &dtfft::Config::n_measure_iters)
        .def_ro("backend", &dtfft::Config::backend)
        .def_ro("reshape_backend", &dtfft::Config::reshape_backend)
        .def_ro("enable_datatype_backend", &dtfft::Config::enable_datatype_backend)
        .def_ro("enable_mpi_backends", &dtfft::Config::enable_mpi_backends)
        .def_ro("enable_pipelined_backends", &dtfft::Config::enable_pipelined_backends)
        .def_ro("enable_rma_backends", &dtfft::Config::enable_rma_backends)
        .def_ro("enable_fused_backends", &dtfft::Config::enable_fused_backends)
        .def_ro("enable_kernel_autotune", &dtfft::Config::enable_kernel_autotune)
        .def_ro("interleaved_output", &dtfft::Config::interleaved_output)
        .def_ro("enable_fourier_reshape", &dtfft::Config::enable_fourier_reshape)
        .def_ro("transpose_mode", &dtfft::Config::transpose_mode)
        .def_ro("access_mode", &dtfft::Config::access_mode)
        .def_ro("block_size", &dtfft::Config::block_size)
        .def_ro("co_threshold", &dtfft::Config::co_threshold)
        .def("set_enable_log", &dtfft::Config::set_enable_log, py::rv_policy::reference, "Sets whether dtFFT should print additional information or not (default: false).", py::arg("enable_log"))
        .def("set_enable_z_slab", &dtfft::Config::set_enable_z_slab, py::rv_policy::reference, "Sets whether dtFFT use Z-slab optimization or not (default: true).\nOne should consider disabling Z-slab optimization in order to resolve `Error::VKFFT_R2R_2D_PLAN` error OR when underlying FFT implementation of 2D plan is too slow.", py::arg("enable_z_slab"))
        .def("set_enable_y_slab", &dtfft::Config::set_enable_y_slab, py::rv_policy::reference, "Sets whether dtFFT should use Y-slab optimization or not (default: false).", py::arg("enable_y_slab"))
        .def("set_measure_warmup_iters", &dtfft::Config::set_measure_warmup_iters, py::rv_policy::reference, "Sets number of warmup iterations used during autotuning.", py::arg("n_measure_warmup_iters"))
        .def("set_measure_iters", &dtfft::Config::set_measure_iters, py::rv_policy::reference, "Sets number of iterations used during autotuning.", py::arg("n_measure_iters"))
        .def("set_backend", &dtfft::Config::set_backend, py::rv_policy::reference, "Sets Backend that will be used by dtFFT when `effort` is Effort::ESTIMATE or Effort::MEASURE.", py::arg("backend"))
        .def("set_reshape_backend", &dtfft::Config::set_reshape_backend, py::rv_policy::reference, "Sets backend used by dtFFT for reshape operations when `effort` is Effort::ESTIMATE or Effort::MEASURE.", py::arg("backend"))
        .def("set_enable_datatype_backend", &dtfft::Config::set_enable_datatype_backend, py::rv_policy::reference, "Sets whether MPI datatype backend is enabled for autotuning (default: true).", py::arg("enable_datatype_backend"))
        .def("set_enable_mpi_backends", &dtfft::Config::set_enable_mpi_backends, py::rv_policy::reference, "Sets whether MPI backends be enabled when `effort` is Effort::PATIENT or not (default: false).", py::arg("enable_mpi_backends"))
        .def("set_enable_pipelined_backends", &dtfft::Config::set_enable_pipelined_backends, py::rv_policy::reference, "Sets whether pipelined backends be enabled when `effort` is Effort::PATIENT or not (default: true).\nPipelined backends require an additional internal buffer.", py::arg("enable_pipelined_backends"))
        .def("set_enable_rma_backends", &dtfft::Config::set_enable_rma_backends, py::rv_policy::reference, "Sets whether RMA backends be enabled when `effort` is Effort::PATIENT or not (default: true).", py::arg("enable_rma_backends"))
        .def("set_enable_fused_backends", &dtfft::Config::set_enable_fused_backends, py::rv_policy::reference, "Sets whether fused backends be enabled when `effort` is Effort::PATIENT or not (default: true).", py::arg("enable_fused_backends"))
        .def("set_enable_kernel_autotune", &dtfft::Config::set_enable_kernel_autotune, py::rv_policy::reference, "Sets whether kernel launch parameter autotuning is enabled for effort levels below EXHAUSTIVE (default: false).", py::arg("enable_kernel_autotune"))
        .def("set_interleaved_output", &dtfft::Config::set_interleaved_output, py::rv_policy::reference, "Use interleaved complex output for mixed plans ending in R2R.", py::arg("interleaved_output"))
        .def("set_enable_fourier_reshape", &dtfft::Config::set_enable_fourier_reshape, py::rv_policy::reference, "Sets whether reshapes between pencils and bricks are also executed in Fourier space during Plan.execute (default: false).", py::arg("enable_fourier_reshape"))
        .def("set_transpose_mode", &dtfft::Config::set_transpose_mode, py::rv_policy::reference, "Sets at which stage local transposition is performed for generic backends.", py::arg("transpose_mode"))
        .def("set_access_mode", &dtfft::Config::set_access_mode, py::rv_policy::reference, "Sets memory access mode for local transposition in generic backends.", py::arg("access_mode"))
        .def("set_block_size", &dtfft::Config::set_block_size, py::rv_policy::reference, "Sets the tile size for blocked host kernels.", py::arg("block_size"))
        .def("set_co_threshold", &dtfft::Config::set_co_threshold, py::rv_policy::reference, "Sets the subdivision threshold for cache-oblivious host kernels.", py::arg("co_threshold"));
#ifdef DTFFT_WITH_COMPRESSION
    config.def_ro("enable_compressed_backends", &dtfft::Config::enable_compressed_backends)
        .def_ro("compression_config_transpose", &dtfft::Config::compression_config_transpose)
        .def_ro("compression_config_reshape", &dtfft::Config::compression_config_reshape);
    config.def("set_enable_compressed_backends", &dtfft::Config::set_enable_compressed_backends, py::rv_policy::reference, "Sets whether compressed backends are enabled for autotuning.", py::arg("enable_compressed_backends"))
        .def("set_compression_config_transpose", &dtfft::Config::set_compression_config_transpose, py::rv_policy::reference, "Sets compression configuration for transpose operations.", py::arg("compression_config"))
        .def("set_compression_config_reshape", &dtfft::Config::set_compression_config_reshape, py::rv_policy::reference, "Sets compression configuration for reshape operations.", py::arg("compression_config"));
#endif
#ifdef DTFFT_WITH_CUDA
    config.def_ro("platform", &dtfft::Config::platform)
        .def_ro("enable_nccl_backends", &dtfft::Config::enable_nccl_backends)
        .def_ro("enable_nvshmem_backends", &dtfft::Config::enable_nvshmem_backends)
        .def_prop_ro("stream", [](const dtfft::Config& c) -> py::object {
            // The default stream is an internal token distinct from CUDA stream 0.
            static const auto managed_stream = dtfft::Config{}.stream;
            if (c.stream == managed_stream)
                return py::none();
            return py::int_(reinterpret_cast<uintptr_t>(c.stream));
        });
    config.def("set_platform", &dtfft::Config::set_platform, py::rv_policy::reference,
        py::arg("platform"),
        "Sets platform to execute plan (default: Platform::HOST).")
        .def("set_stream", [](dtfft::Config& c, uintptr_t stream_ptr) -> dtfft::Config& {
            return c.set_stream(reinterpret_cast<dtfft_stream_t>(stream_ptr));
        }, py::rv_policy::reference, py::arg("stream_ptr"),
            "Sets Main CUDA stream that will be used in dtFFT. Stream must not be destroyed before plan destruction.")
        .def("set_enable_nccl_backends", &dtfft::Config::set_enable_nccl_backends, py::rv_policy::reference,
            py::arg("enable_nccl_backends"),
            "Sets whether NCCL Backends be enabled when `effort` is Effort::PATIENT or not (default: true).")
        .def("set_enable_nvshmem_backends", &dtfft::Config::set_enable_nvshmem_backends, py::rv_policy::reference,
            py::arg("enable_nvshmem_backends"),
            "Sets whether NVSHMEM Backends be enabled when `effort` is Effort::PATIENT or not (default: true).");
#endif

    py::class_<RequestHandle>(m, "_RequestHandle")
        .def_prop_ro("value", [](const RequestHandle& r) { return reinterpret_cast<uintptr_t>(r.value); });

    py::class_<dtfft::Plan> plan(m, "Plan", "Abstract base class for all dtFFT plans. This class does not have any public constructors.");
    plan.def("get_z_slab_enabled", [](const dtfft::Plan& p) {
            bool is_z_slab_enabled;
            DTFFT_CXX_CALL(p.get_z_slab_enabled(&is_z_slab_enabled));
            return is_z_slab_enabled;
        }, "Checks if plan is using Z-slab optimization. If true, Transpose.X_TO_Z and Transpose.Z_TO_X are valid.")
        .def("get_y_slab_enabled", [](const dtfft::Plan& p) {
            bool is_y_slab_enabled;
            DTFFT_CXX_CALL(p.get_y_slab_enabled(&is_y_slab_enabled));
            return is_y_slab_enabled;
        }, "Checks if plan is using Y-slab optimization.")
        .def("report", [](dtfft::Plan& p) {
            DTFFT_CXX_CALL(p.report());
        }, "Prints plan-related information to stdout")
#ifdef DTFFT_WITH_COMPRESSION
        .def("report_compression", [](dtfft::Plan& p) {
            DTFFT_CXX_CALL(p.report_compression());
        }, "Prints compression-related information to stdout")
#endif
        .def("get_pencil", [](const dtfft::Plan& p, dtfft::Layout layout) {
            dtfft::Pencil pencil;
            DTFFT_CXX_CALL(p.get_pencil(layout, pencil));
            return pencil;
        }, py::arg("layout"), "Obtains pencil information for a given layout.")
        .def("execute", [](dtfft::Plan& p, const PlanArray& in, const PlanArray& out, dtfft::Execute execute_type, const PlanArray& aux) {
            void* scratch = check_buffers(p, in, out, aux);
            DTFFT_CXX_CALL(p.execute(in.data(), out.data(), execute_type, scratch));
        }, py::arg("in").noconvert(), py::arg("out").noconvert(), py::arg("execute_type"), py::arg("aux").noconvert() = py::none(),
        "Execute a plan on contiguous arrays.")
        .def("transpose", [](dtfft::Plan& p, const PlanArray& in, const PlanArray& out, dtfft::Transpose transpose_type, const PlanArray& aux) {
            void* scratch = check_buffers(p, in, out, aux);
            DTFFT_CXX_CALL(p.transpose(in.data(), out.data(), transpose_type, scratch));
        }, py::arg("in").noconvert(), py::arg("out").noconvert(), py::arg("transpose_type"), py::arg("aux").noconvert() = py::none(),
        "Transpose data in a single dimension. `in` and `out` cannot be the same.")
        .def("transpose_start", [](dtfft::Plan& p, const PlanArray& in, const PlanArray& out, dtfft::Transpose type, const PlanArray& aux) {
            void* scratch = check_buffers(p, in, out, aux);
            return RequestHandle{p.transpose_start(in.data(), out.data(), type, scratch), in, out, aux};
        }, py::arg("in").noconvert(), py::arg("out").noconvert(), py::arg("transpose_type"), py::arg("aux").noconvert() = py::none(),
        "Start an asynchronous transpose and return its handle.")
        .def("transpose_end", [](dtfft::Plan& p, RequestHandle& request) {
            DTFFT_CXX_CALL(p.transpose_end(request.value));
            request = {};
        }, py::arg("request"), "End an asynchronous transpose.")
        .def("reshape", [](dtfft::Plan& p, const PlanArray& in, const PlanArray& out, dtfft::Reshape reshape_type, const PlanArray& aux) {
            void* scratch = check_buffers(p, in, out, aux);
            DTFFT_CXX_CALL(p.reshape(in.data(), out.data(), reshape_type, scratch));
        }, py::arg("in").noconvert(), py::arg("out").noconvert(), py::arg("reshape_type"), py::arg("aux").noconvert() = py::none(),
        "Reshape data between bricks and pencils.")
        .def("reshape_start", [](dtfft::Plan& p, const PlanArray& in, const PlanArray& out, dtfft::Reshape type, const PlanArray& aux) {
            void* scratch = check_buffers(p, in, out, aux);
            return RequestHandle{p.reshape_start(in.data(), out.data(), type, scratch), in, out, aux};
        }, py::arg("in").noconvert(), py::arg("out").noconvert(), py::arg("reshape_type"), py::arg("aux").noconvert() = py::none(),
        "Start an asynchronous reshape and return its handle.")
        .def("reshape_end", [](dtfft::Plan& p, RequestHandle& request) {
            DTFFT_CXX_CALL(p.reshape_end(request.value));
            request = {};
        }, py::arg("request"), "End an asynchronous reshape.")
        .def("get_alloc_size", [](const dtfft::Plan& p) {
            size_t alloc_size;
            DTFFT_CXX_CALL(p.get_alloc_size(&alloc_size));
            return alloc_size;
        }, "Capacity of each local input and output buffer in forward-input elements. "
           "R2R and R2C count real scalars. C2C counts complex elements. "
           "For mixed plans the first non-NONE forward transform selects the unit.")
        .def("get_aux_size", [](const dtfft::Plan& p) {
            size_t aux_size;
            DTFFT_CXX_CALL(p.get_aux_size(&aux_size));
            return aux_size;
        }, "Number of elements required for auxiliary buffer during execute operations.")
        .def("get_aux_bytes", [](const dtfft::Plan& p) {
            size_t aux_bytes;
            DTFFT_CXX_CALL(p.get_aux_bytes(&aux_bytes));
            return aux_bytes;
        }, "Number of bytes required for auxiliary buffer during execute operations.")
        .def("get_aux_size_reshape", [](const dtfft::Plan& p) {
            size_t aux_size;
            DTFFT_CXX_CALL(p.get_aux_size_reshape(&aux_size));
            return aux_size;
        }, "Number of elements required for auxiliary buffer during reshape operations.")
        .def("get_aux_bytes_reshape", [](const dtfft::Plan& p) {
            size_t aux_bytes;
            DTFFT_CXX_CALL(p.get_aux_bytes_reshape(&aux_bytes));
            return aux_bytes;
        }, "Number of bytes required for auxiliary buffer during reshape operations.")
        .def("get_aux_size_transpose", [](const dtfft::Plan& p) {
            size_t aux_size;
            DTFFT_CXX_CALL(p.get_aux_size_transpose(&aux_size));
            return aux_size;
        }, "Number of elements required for auxiliary buffer during transpose operations.")
        .def("get_aux_bytes_transpose", [](const dtfft::Plan& p) {
            size_t aux_bytes;
            DTFFT_CXX_CALL(p.get_aux_bytes_transpose(&aux_bytes));
            return aux_bytes;
        }, "Number of bytes required for auxiliary buffer during transpose operations.")
        .def("get_local_sizes", [](const dtfft::Plan& p) {
            int8_t ndims;
            const int32_t* dims_ptr;
            DTFFT_CXX_CALL(p.get_dims(&ndims, &dims_ptr));
            std::vector<int32_t> in_starts(ndims), in_counts(ndims), out_starts(ndims), out_counts(ndims);
            size_t alloc_size;
            DTFFT_CXX_CALL(p.get_local_sizes(in_starts, in_counts, out_starts, out_counts, &alloc_size));
            return py::make_tuple(in_starts, in_counts, out_starts, out_counts, alloc_size);
        }, "Get grid decomposition information. Returns (in_starts, in_counts, out_starts, out_counts, alloc_size).")
        .def("get_dims", [](const dtfft::Plan& p) {
            int8_t ndims;
            const int32_t* dims_ptr;
            DTFFT_CXX_CALL(p.get_dims(&ndims, &dims_ptr));
            return std::vector<int32_t>(dims_ptr, dims_ptr + ndims);
        }, "Returns global dimensions in natural Fortran order.")
        .def("get_grid_dims", [](const dtfft::Plan& p) {
            int8_t ndims;
            const int32_t* dims_ptr;
            DTFFT_CXX_CALL(p.get_grid_dims(&ndims, &dims_ptr));
            return std::vector<int32_t>(dims_ptr, dims_ptr + ndims);
        }, "Returns grid decomposition dimensions in natural Fortran order.")
        .def("get_element_size", [](const dtfft::Plan& p) {
            size_t element_size;
            DTFFT_CXX_CALL(p.get_element_size(&element_size));
            return element_size;
        }, "Obtains number of bytes required to store a single element.")
        .def("get_alloc_bytes", [](const dtfft::Plan& p) {
            size_t alloc_bytes;
            DTFFT_CXX_CALL(p.get_alloc_bytes(&alloc_bytes));
            return alloc_bytes;
        }, "Returns minimum number of bytes required to execute plan (alloc_size * element_size).")
        .def("get_executor", [](const dtfft::Plan& p) {
            dtfft::Executor executor;
            DTFFT_CXX_CALL(p.get_executor(&executor));
            return executor;
        }, "Returns executor used by this plan.")
        .def("get_precision", [](const dtfft::Plan& p) {
            dtfft::Precision precision;
            DTFFT_CXX_CALL(p.get_precision(&precision));
            return precision;
        }, "Returns precision of this plan.")
        .def("get_backend", [](const dtfft::Plan& p) {
            dtfft::Backend backend;
            DTFFT_CXX_CALL(p.get_backend(backend));
            return backend;
        }, "Returns selected backend.")
        .def("get_reshape_backend", [](const dtfft::Plan& p) {
            dtfft::Backend backend;
            DTFFT_CXX_CALL(p.get_reshape_backend(backend));
            return backend;
        }, "Returns backend used for reshape operations.")
        .def("alloc_ptr", [](const dtfft::Plan& p, size_t alloc_bytes) {
            void* ptr;
            DTFFT_CXX_CALL(p.mem_alloc(alloc_bytes, &ptr));
            return reinterpret_cast<uintptr_t>(ptr);
        }, py::arg("alloc_bytes"), "Allocates plan-specific memory and returns raw pointer as integer.")
        .def("free_ptr", [](const dtfft::Plan& p, uintptr_t ptr) {
            DTFFT_CXX_CALL(p.mem_free(reinterpret_cast<void*>(ptr)));
        }, py::arg("ptr"), "Frees plan-specific memory by raw pointer (integer).")
        .def("save", [](const dtfft::Plan& p, const std::string& filename) {
            DTFFT_CXX_CALL(p.save(filename));
        }, py::arg("filename"),
            "Saves the plan to a file, so that a later run can rebuild it without autotuning.")
        .def("destroy", [](dtfft::Plan& plan) {
            DTFFT_CXX_CALL(plan.destroy());
        }, "Plan Destructor. To fully clean all internal memory, this should be called before MPI_Finalize.");
#ifdef DTFFT_WITH_CUDA
    plan.def("get_stream", [](const dtfft::Plan& p) {
            dtfft_stream_t stream;
            DTFFT_CXX_CALL(p.get_stream(&stream));
            return reinterpret_cast<uintptr_t>(stream);
        }, "Returns the CUDA stream associated with the plan as a pointer (integer).")
        .def("get_platform", [](const dtfft::Plan& p) {
            dtfft::Platform platform;
            DTFFT_CXX_CALL(p.get_platform(platform));
            return platform;
        }, "Returns plan execution platform.");
#endif

    py::class_<dtfft::PlanC2C, dtfft::Plan>(m, "PlanC2C", "Complex-to-Complex Plan")
        .def("__init__", [](dtfft::PlanC2C* self, const std::vector<int32_t>& dims, intptr_t comm, dtfft::Precision precision, dtfft::Effort effort, dtfft::Executor executor) {
            new (self) dtfft::PlanC2C(dims, (MPI_Comm)comm, precision, effort, executor);
        },
            py::arg("dims"), py::arg("comm_handle"), py::arg("precision"), py::arg("effort"), py::arg("executor"),
            "Complex-to-Complex Plan constructor.")
        .def("__init__", [](dtfft::PlanC2C* self, const dtfft::Pencil& pencil, intptr_t comm, dtfft::Precision precision, dtfft::Effort effort, dtfft::Executor executor) {
            new (self) dtfft::PlanC2C(pencil, (MPI_Comm)comm, precision, effort, executor);
        },
            py::arg("pencil"), py::arg("comm_handle"), py::arg("precision"), py::arg("effort"), py::arg("executor"),
            "Complex-to-Complex Plan constructor from Pencil decomposition.")
        .def("__init__", [](dtfft::PlanC2C* self, const std::string filename, intptr_t comm) {
            new (self) dtfft::PlanC2C(filename, (MPI_Comm)comm);
        },
            py::arg("filename"), py::arg("comm_handle"),
            "Loads plan from file");

    py::class_<dtfft::PlanR2C, dtfft::Plan>(m, "PlanR2C", "Real-to-Complex Plan")
        .def("__init__", [](dtfft::PlanR2C* self, const std::vector<int32_t>& dims, intptr_t comm, dtfft::Precision precision, dtfft::Effort effort, dtfft::Executor executor) {
            new (self) dtfft::PlanR2C(dims, (MPI_Comm)comm, precision, effort, executor);
        },
            py::arg("dims"), py::arg("comm_handle"), py::arg("precision"), py::arg("effort"), py::arg("executor"),
            "Real-to-Complex Plan constructor. `executor` cannot be Executor::NONE.")
        .def("__init__", [](dtfft::PlanR2C* self, const dtfft::Pencil& pencil, intptr_t comm, dtfft::Precision precision, dtfft::Effort effort, dtfft::Executor executor) {
            new (self) dtfft::PlanR2C(pencil, (MPI_Comm)comm, precision, effort, executor);
        },
            py::arg("pencil"), py::arg("comm_handle"), py::arg("precision"), py::arg("effort"), py::arg("executor"),
            "Real-to-Complex Plan constructor from Pencil decomposition. `executor` cannot be Executor::NONE.")
        .def("__init__", [](dtfft::PlanR2C* self, const std::string filename, intptr_t comm) {
            new (self) dtfft::PlanR2C(filename, (MPI_Comm)comm);
        },
            py::arg("filename"), py::arg("comm_handle"),
            "Loads plan from file");

    py::class_<dtfft::PlanR2R, dtfft::Plan>(m, "PlanR2R", "Real-to-Real Plan")
        .def("__init__", [](dtfft::PlanR2R* self, const std::vector<int32_t>& dims, const std::vector<dtfft::R2RKind>& kinds, intptr_t comm, dtfft::Precision precision, dtfft::Effort effort, dtfft::Executor executor) {
            new (self) dtfft::PlanR2R(dims, kinds, (MPI_Comm)comm, precision, effort, executor);
        },
            py::arg("dims"), py::arg("kinds"), py::arg("comm_handle"), py::arg("precision"), py::arg("effort"), py::arg("executor"),
            "Real-to-Real Plan constructor.")
        .def("__init__", [](dtfft::PlanR2R* self, const dtfft::Pencil& pencil, const std::vector<dtfft::R2RKind>& kinds, intptr_t comm, dtfft::Precision precision, dtfft::Effort effort, dtfft::Executor executor) {
            new (self) dtfft::PlanR2R(pencil, kinds, (MPI_Comm)comm, precision, effort, executor);
        },
            py::arg("pencil"), py::arg("kinds"), py::arg("comm_handle"), py::arg("precision"), py::arg("effort"), py::arg("executor"),
            "Real-to-Real Plan constructor from Pencil decomposition.")
        .def("__init__", [](dtfft::PlanR2R* self, const std::string filename, intptr_t comm) {
            new (self) dtfft::PlanR2R(filename, (MPI_Comm)comm);
        },
            py::arg("filename"), py::arg("comm_handle"),
            "Loads plan from file");

    py::class_<dtfft::PlanMixed, dtfft::Plan>(m, "PlanMixed", "Mixed FFT Plan")
        .def("__init__", [](dtfft::PlanMixed* self, const std::vector<int32_t>& dims, const std::vector<dtfft::Transform>& transforms, const std::vector<dtfft::R2RKind>& kinds, intptr_t comm, dtfft::Precision precision, dtfft::Effort effort, dtfft::Executor executor) {
            new (self) dtfft::PlanMixed(dims, transforms, kinds, (MPI_Comm)comm, precision, effort, executor);
        },
            py::arg("dims"), py::arg("transforms"), py::arg("kinds"), py::arg("comm_handle"), py::arg("precision"), py::arg("effort"), py::arg("executor"),
            "Mixed FFT Plan constructor.")
        .def("__init__", [](dtfft::PlanMixed* self, const dtfft::Pencil& pencil, const std::vector<dtfft::Transform>& transforms, const std::vector<dtfft::R2RKind>& kinds, intptr_t comm, dtfft::Precision precision, dtfft::Effort effort, dtfft::Executor executor) {
            new (self) dtfft::PlanMixed(pencil, transforms, kinds, (MPI_Comm)comm, precision, effort, executor);
        },
            py::arg("pencil"), py::arg("transforms"), py::arg("kinds"), py::arg("comm_handle"), py::arg("precision"), py::arg("effort"), py::arg("executor"),
            "Mixed FFT Plan constructor from Pencil decomposition.")
        .def("__init__", [](dtfft::PlanMixed* self, const std::string filename, intptr_t comm) {
            new (self) dtfft::PlanMixed(filename, (MPI_Comm)comm);
        },
            py::arg("filename"), py::arg("comm_handle"),
            "Loads plan from file");
}
