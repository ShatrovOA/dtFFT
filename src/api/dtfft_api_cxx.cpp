#include "dtfft.h"
#include <cstdint>
#include <dtfft.hpp>
#include <stdexcept>
#include <dtfft_api.h>

#define CONVERT_ENUM(enum,value) static_cast<enum>(value)
#define CONVERT_ERROR(value) static_cast<Error>(value)

namespace dtfft {
    Exception::Exception(Error error_code, std::string msg, const char* file, int line)
        : _error_code(error_code)
        , _message(std::move(msg))
        , _file(file)
        , _line(line)
    {
    }

    /** Exception explanation */
    const char* Exception::what() const noexcept
    {
        if (_what_cache.empty()) {
            _what_cache = "dtFFT Exception: '" + _message + "' (code: " + std::to_string(static_cast<int>(_error_code)) + ") at " + _file + ":" + std::to_string(_line);
        }
        return _what_cache.c_str();
    }

    /** Returns error code of exception */
    Error Exception::get_error_code() const noexcept
    {
        return _error_code;
    }

    /** Returns error message of exception */
    const std::string& Exception::get_message() const noexcept
    {
        return _message;
    }

    /** Returns file name where exception occurred */
    const std::string& Exception::get_file() const noexcept
    {
        return _file;
    }

    /** Returns line number where exception occurred */
    int Exception::get_line() const noexcept
    {
        return _line;
    }

    namespace {

#ifdef DTFFT_WITH_COMPRESSION
        CompressionConfig from_c_compression_config(const dtfft_compression_config_t& config)
        {
            return {CONVERT_ENUM(CompressionLib, config.compression_lib),
                    CONVERT_ENUM(CompressionMode, config.compression_mode),
                    config.rate, config.precision, config.tolerance};
        }

        dtfft_compression_config_t to_c_compression_config(const CompressionConfig& config)
        {
            return {CONVERT_ENUM(dtfft_compression_lib_t, config.compression_lib),
                    CONVERT_ENUM(dtfft_compression_mode_t, config.compression_mode),
                    config.rate, config.precision, config.tolerance};
        }
#endif
        int8_t check_dims(size_t ndims)
        {
            if (ndims != 2 && ndims != 3)
                DTFFT_CXX_CALL(Error::INVALID_N_DIMENSIONS)
            return static_cast<int8_t>(ndims);
        }

        template <typename T>
        const T* checked_axis_data(size_t ndims, const std::vector<T>& values, const char* name)
        {
            check_dims(ndims);
            if (values.size() != ndims)
                throw std::invalid_argument(std::string(name) + " must contain one entry per axis");
            return values.data();
        }

        const R2RKind* checked_kinds(size_t ndims, const std::vector<R2RKind>& kinds)
        {
            return kinds.empty() ? nullptr : checked_axis_data(ndims, kinds, "kinds");
        }

        struct PlanAxes {
            dtfft_transform_t transforms[3];
            dtfft_r2r_kind_t kinds[3];

            PlanAxes(int ndims, const Transform* transforms, const R2RKind* kinds)
            {
                check_dims(ndims);

                for (int axis = 0; axis < ndims; ++axis) {
                    if (transforms)
                        this->transforms[axis] = CONVERT_ENUM(dtfft_transform_t, transforms[axis]);
                    if (kinds && (!transforms || transforms[axis] == Transform::R2R))
                        this->kinds[axis] = CONVERT_ENUM(dtfft_r2r_kind_t, kinds[axis]);
                }
            }
        };
    }

    Pencil::Pencil(dtfft_pencil_t& c_pencil)
        : is_created(true)
        , is_obtained(true)
        , pencil(c_pencil)
    {
    }

    Pencil::Pencil()
        : is_created(false)
        , is_obtained(false)
    {
    }

    Pencil::Pencil(const uint8_t n_dims, const int32_t* starts, const int32_t* counts)
    {
        if ( starts == nullptr || counts == nullptr ) {
            DTFFT_CXX_CALL(Error::INVALID_USAGE);
        }
        pencil.ndims = check_dims(n_dims);
        for (uint8_t i = 0; i < n_dims; ++i) {
            pencil.starts[i] = starts[i];
            pencil.counts[i] = counts[i];
        }
        is_created = true;
        is_obtained = false;
    }

    Pencil::Pencil(
        const std::vector<int32_t>& starts,
        const std::vector<int32_t>& counts)
        : Pencil(check_dims(starts.size()), starts.data(), checked_axis_data(starts.size(), counts, "counts"))
    {
    }

    uint8_t Pencil::get_ndims() const
    {
        if ( !is_created ) {
            DTFFT_CXX_CALL(Error::INVALID_USAGE);
        }
        return pencil.ndims;
    }

    uint8_t Pencil::get_dim() const
    {
        if ( !is_obtained ) {
            DTFFT_CXX_CALL(Error::INVALID_USAGE);
        }
        return pencil.dim;
    }

    std::vector<int32_t> Pencil::get_starts() const
    {
        if ( !is_obtained ) {
            DTFFT_CXX_CALL(Error::INVALID_USAGE);
        }
        return { pencil.starts, pencil.starts + pencil.ndims };
    }

    std::vector<int32_t> Pencil::get_counts() const
    {
        if ( !is_obtained ) {
            DTFFT_CXX_CALL(Error::INVALID_USAGE);
        }
        return { pencil.counts, pencil.counts + pencil.ndims };
    }

    size_t Pencil::get_size() const
    {
        if ( !is_obtained ) {
            DTFFT_CXX_CALL(Error::INVALID_USAGE);
        }
        return pencil.size;
    }

    Format Pencil::get_format() const
    {
        if ( !is_obtained ) {
            DTFFT_CXX_CALL(Error::INVALID_USAGE);
        }
        return static_cast<Format>(pencil.format);
    }

    const dtfft_pencil_t& Pencil::c_struct() const
    {
        if ( !is_created ) {
            DTFFT_CXX_CALL(Error::INVALID_USAGE);
        }
        return pencil;
    }

    std::string get_error_string(Error error_code) noexcept
    {
        const char* error_str = dtfft_get_error_string(CONVERT_ENUM(dtfft_error_t, error_code));
        return { error_str };
    }

    std::string get_precision_string(Precision precision) noexcept
    {
        const char* precision_str = dtfft_get_precision_string(static_cast<dtfft_precision_t>(precision));
        return { precision_str };
    }

    std::string get_executor_string(Executor executor) noexcept
    {
        const char* executor_str = dtfft_get_executor_string(static_cast<dtfft_executor_t>(executor));
        return { executor_str };
    }

    std::string get_backend_string(const Backend backend)
    {
        const char* backend_str = dtfft_get_backend_string(static_cast<dtfft_backend_t>(backend));
        return { backend_str };
    }

    bool get_backend_pipelined(const Backend backend)
    {
        bool flag;
        dtfft_get_backend_pipelined(static_cast<dtfft_backend_t>(backend), &flag);
        return flag;
    }

    Error Plan::get_z_slab_enabled(bool* is_z_slab_enabled) const noexcept
    {
        return CONVERT_ERROR(dtfft_get_z_slab_enabled(_plan, is_z_slab_enabled));
    }

    bool Plan::get_z_slab_enabled() const
    {
        bool is_z_slab_enabled;
        DTFFT_CXX_CALL(get_z_slab_enabled(&is_z_slab_enabled))
        return is_z_slab_enabled;
    }

    Error Plan::get_y_slab_enabled(bool* is_y_slab_enabled) const noexcept
    {
        return CONVERT_ERROR(dtfft_get_y_slab_enabled(_plan, is_y_slab_enabled));
    }

    bool Plan::get_y_slab_enabled() const
    {
        bool is_y_slab_enabled;
        DTFFT_CXX_CALL(get_y_slab_enabled(&is_y_slab_enabled))
        return is_y_slab_enabled;
    }

    Error Plan::report() const noexcept
    {
        return CONVERT_ERROR(dtfft_report(_plan));
    }

#ifdef DTFFT_WITH_COMPRESSION
    Error Plan::report_compression() const noexcept
    {
        return CONVERT_ERROR(dtfft_report_compression(_plan));
    }
#endif

    Error Plan::get_pencil(const Layout layout, Pencil& pencil) const noexcept
    {
        dtfft_pencil_t c_pencil;
        auto error_code = CONVERT_ERROR(dtfft_get_pencil(_plan, CONVERT_ENUM(dtfft_layout_t, layout), &c_pencil));
        if (error_code == Error::SUCCESS) {
            pencil = Pencil(c_pencil);
        }
        return error_code;
    }

    Pencil
    Plan::get_pencil(const Layout layout) const
    {
        Pencil pencil;
        DTFFT_CXX_CALL(get_pencil(layout, pencil))
        return pencil;
    }

    Error Plan::execute(void* in, void* out, const Execute execute_type, void* aux) const noexcept
    {
        return CONVERT_ERROR(dtfft_execute(_plan, in, out, static_cast<dtfft_execute_t>(execute_type), aux));
    }

    Error Plan::forward(void* in, void* out, void* aux) const noexcept
    {
        return execute(in, out, Execute::FORWARD, aux);
    }

    Error Plan::backward(void* in, void* out, void* aux) const noexcept
    {
        return execute(in, out, Execute::BACKWARD, aux);
    }

    Error Plan::transpose(void* in, void* out, const Transpose transpose_type, void* aux) const noexcept
    {
        return CONVERT_ERROR(dtfft_transpose(_plan, in, out, static_cast<dtfft_transpose_t>(transpose_type), aux));
    }

    Error Plan::transpose_start(void* in, void* out, const Transpose transpose_type, dtfft_request_t* request) const noexcept
    {
        return transpose_start(in, out, transpose_type, nullptr, request);
    }

    Error Plan::transpose_start(void* in, void* out, const Transpose transpose_type, void* aux, dtfft_request_t* request) const noexcept
    {
        return CONVERT_ERROR(dtfft_transpose_start(_plan, in, out, static_cast<dtfft_transpose_t>(transpose_type), aux, request));
    }

    Error Plan::transpose_end(dtfft_request_t request) const noexcept
    {
        return CONVERT_ERROR(dtfft_transpose_end(_plan, request));
    }

    dtfft_request_t Plan::transpose_start(void* in, void* out, const Transpose transpose_type, void* aux) const
    {
        dtfft_request_t request;
        DTFFT_CXX_CALL(transpose_start(in, out, transpose_type, aux, &request));
        return request;
    }

    Error Plan::reshape(void* in, void* out, Reshape reshape_type, void* aux) const noexcept
    {
        return CONVERT_ERROR(dtfft_reshape(_plan, in, out, static_cast<dtfft_reshape_t>(reshape_type), aux));
    }

    Error Plan::reshape_start(void* in, void* out, Reshape reshape_type, void* aux, dtfft_request_t* request) const noexcept
    {
        return CONVERT_ERROR(dtfft_reshape_start(_plan, in, out, static_cast<dtfft_reshape_t>(reshape_type), aux, request));
    }

    Error Plan::reshape_start(void* in, void* out, Reshape reshape_type, dtfft_request_t* request) const noexcept
    {
        return reshape_start(in, out, reshape_type, nullptr, request);
    }

    Error Plan::reshape_end(dtfft_request_t request) const noexcept
    {
        return CONVERT_ERROR(dtfft_reshape_end(_plan, request));
    }

    dtfft_request_t Plan::reshape_start(void* in, void* out, Reshape reshape_type, void* aux) const
    {
        dtfft_request_t request;
        DTFFT_CXX_CALL(reshape_start(in, out, reshape_type, aux, &request));
        return request;
    }

    Error Plan::get_alloc_size(size_t* alloc_size) const noexcept
    {
        return CONVERT_ERROR(dtfft_get_alloc_size(_plan, alloc_size));
    }

    size_t
    Plan::get_alloc_size() const
    {
        size_t alloc_size;
        DTFFT_CXX_CALL(get_alloc_size(&alloc_size))
        return alloc_size;
    }

    Error Plan::get_aux_size(size_t* aux_size) const noexcept
    {
        return CONVERT_ERROR(dtfft_get_aux_size(_plan, aux_size));
    }

    size_t
    Plan::get_aux_size() const
    {
        size_t aux_size;
        DTFFT_CXX_CALL(get_aux_size(&aux_size))
        return aux_size;
    }

    Error Plan::get_aux_bytes(size_t* aux_bytes) const noexcept
    {
        return CONVERT_ERROR(dtfft_get_aux_bytes(_plan, aux_bytes));
    }

    size_t
    Plan::get_aux_bytes() const
    {
        size_t aux_bytes;
        DTFFT_CXX_CALL(get_aux_bytes(&aux_bytes))
        return aux_bytes;
    }

    Error Plan::get_aux_size_reshape(size_t* aux_size) const noexcept
    {
        return CONVERT_ERROR(dtfft_get_aux_size_reshape(_plan, aux_size));
    }

    size_t
    Plan::get_aux_size_reshape() const
    {
        size_t aux_size;
        DTFFT_CXX_CALL(get_aux_size_reshape(&aux_size))
        return aux_size;
    }

    Error Plan::get_aux_bytes_reshape(size_t* aux_bytes) const noexcept
    {
        return CONVERT_ERROR(dtfft_get_aux_bytes_reshape(_plan, aux_bytes));
    }

    size_t
    Plan::get_aux_bytes_reshape() const
    {
        size_t aux_bytes;
        DTFFT_CXX_CALL(get_aux_bytes_reshape(&aux_bytes))
        return aux_bytes;
    }

    Error Plan::get_aux_size_transpose(size_t* aux_size) const noexcept
    {
        return CONVERT_ERROR(dtfft_get_aux_size_transpose(_plan, aux_size));
    }

    size_t
    Plan::get_aux_size_transpose() const
    {
        size_t aux_size;
        DTFFT_CXX_CALL(get_aux_size_transpose(&aux_size))
        return aux_size;
    }

    Error Plan::get_aux_bytes_transpose(size_t* aux_bytes) const noexcept
    {
        return CONVERT_ERROR(dtfft_get_aux_bytes_transpose(_plan, aux_bytes));
    }

    size_t
    Plan::get_aux_bytes_transpose() const
    {
        size_t aux_bytes;
        DTFFT_CXX_CALL(get_aux_bytes_transpose(&aux_bytes))
        return aux_bytes;
    }


    Error Plan::get_local_sizes(
        std::vector<int32_t>& in_starts,
        std::vector<int32_t>& in_counts,
        std::vector<int32_t>& out_starts,
        std::vector<int32_t>& out_counts,
        size_t* alloc_size) const noexcept
    {
        return get_local_sizes(in_starts.data(), in_counts.data(), out_starts.data(), out_counts.data(), alloc_size);
    }

    Error Plan::get_local_sizes(
        int32_t* in_starts,
        int32_t* in_counts,
        int32_t* out_starts,
        int32_t* out_counts,
        size_t* alloc_size) const noexcept
    {
        return CONVERT_ERROR(dtfft_get_local_sizes(_plan, in_starts, in_counts, out_starts, out_counts, alloc_size));
    }

    Error Plan::get_element_size(size_t* element_size) const noexcept
    {
        return CONVERT_ERROR(dtfft_get_element_size(_plan, element_size));
    }

    size_t
    Plan::get_element_size() const
    {
        size_t element_size;
        DTFFT_CXX_CALL(get_element_size(&element_size))
        return element_size;
    }

    Error Plan::get_alloc_bytes(size_t* alloc_bytes) const noexcept
    {
        return CONVERT_ERROR(dtfft_get_alloc_bytes(_plan, alloc_bytes));
    }

    size_t
    Plan::get_alloc_bytes() const
    {
        size_t alloc_bytes;
        DTFFT_CXX_CALL(get_alloc_bytes(&alloc_bytes))
        return alloc_bytes;
    }

    Error Plan::get_executor(Executor* executor) const noexcept
    {
        if (!executor) {
            return Error::INVALID_USAGE;
        }
        dtfft_executor_t executor_;
        const auto error_code = CONVERT_ERROR(dtfft_get_executor(_plan, &executor_));
        if (error_code == Error::SUCCESS) {
            *executor = static_cast<Executor>(executor_);
        }
        return error_code;
    }

    Executor
    Plan::get_executor() const
    {
        Executor executor;
        DTFFT_CXX_CALL(get_executor(&executor))
        return executor;
    }

    Error Plan::get_precision(Precision* precision) const noexcept
    {
        if (!precision) {
            return Error::INVALID_USAGE;
        }
        dtfft_precision_t precision_;
        const auto error_code = CONVERT_ERROR(dtfft_get_precision(_plan, &precision_));
        if (error_code == Error::SUCCESS) {
            *precision = static_cast<Precision>(precision_);
        }
        return error_code;
    }

    Precision
    Plan::get_precision() const
    {
        Precision precision;
        DTFFT_CXX_CALL(get_precision(&precision))
        return precision;
    }

    Error Plan::get_dims(int8_t* ndims, const int32_t* dims[]) const noexcept
    {
        return CONVERT_ERROR(dtfft_get_dims(_plan, ndims, dims));
    }

    std::vector<int32_t>
    Plan::get_dims() const
    {
        int8_t ndims;
        const int32_t* dims_ptr;
        DTFFT_CXX_CALL(get_dims(&ndims, &dims_ptr))
        return { dims_ptr, dims_ptr + ndims };
    }

    Error Plan::get_grid_dims(int8_t* ndims, const int32_t* grid_dims[]) const noexcept
    {
        return CONVERT_ERROR(dtfft_get_grid_dims(_plan, ndims, grid_dims));
    }

    std::vector<int32_t>
    Plan::get_grid_dims() const
    {
        int8_t ndims;
        const int32_t* dims_ptr;
        DTFFT_CXX_CALL(get_grid_dims(&ndims, &dims_ptr))
        return { dims_ptr, dims_ptr + ndims };
    }

    Error Plan::mem_alloc(size_t alloc_bytes, void** ptr) const noexcept
    {
        return CONVERT_ERROR(dtfft_mem_alloc(_plan, alloc_bytes, ptr));
    }

    void* Plan::mem_alloc(size_t alloc_bytes) const
    {
        void* ptr = nullptr;
        DTFFT_CXX_CALL(mem_alloc(alloc_bytes, &ptr))
        return ptr;
    }

    Error Plan::mem_free(void* ptr) const noexcept
    {
        return CONVERT_ERROR(dtfft_mem_free(_plan, ptr));
    }

    Error Plan::destroy() noexcept
    {
        return CONVERT_ERROR(dtfft_destroy(&_plan));
    }

    Error Plan::get_backend(Backend& backend) const noexcept
    {
        dtfft_backend_t backend_;
        auto error_code = CONVERT_ERROR(dtfft_get_backend(_plan, &backend_));
        if (error_code == Error::SUCCESS) {
            backend = CONVERT_ENUM(Backend, backend_);
        }
        return error_code;
    }

    Backend
    Plan::get_backend() const
    {
        Backend backend;
        DTFFT_CXX_CALL(get_backend(backend))
        return backend;
    }

    Error Plan::get_reshape_backend(Backend& backend) const noexcept
    {
        dtfft_backend_t backend_;
        auto error_code = CONVERT_ERROR(dtfft_get_reshape_backend(_plan, &backend_));
        if (error_code == Error::SUCCESS) {
            backend = CONVERT_ENUM(Backend, backend_);
        }
        return error_code;
    }

    Backend
    Plan::get_reshape_backend() const
    {
        Backend backend;
        DTFFT_CXX_CALL(get_reshape_backend(backend))
        return backend;
    }

    Config::Config()
    {
        dtfft_config_t defaults;
        dtfft_create_config(&defaults);
        this->enable_log = defaults.enable_log;
        this->enable_z_slab = defaults.enable_z_slab;
        this->enable_y_slab = defaults.enable_y_slab;
        this->n_measure_warmup_iters = defaults.n_measure_warmup_iters;
        this->n_measure_iters = defaults.n_measure_iters;
#ifdef DTFFT_WITH_CUDA
        this->platform = CONVERT_ENUM(Platform, defaults.platform);
        this->stream = defaults.stream;
#endif
        this->backend = CONVERT_ENUM(Backend, defaults.backend);
        this->reshape_backend = CONVERT_ENUM(Backend, defaults.reshape_backend);
        this->enable_datatype_backend = defaults.enable_datatype_backend;
        this->enable_mpi_backends = defaults.enable_mpi_backends;
        this->enable_pipelined_backends = defaults.enable_pipelined_backends;
        this->enable_rma_backends = defaults.enable_rma_backends;
        this->enable_fused_backends = defaults.enable_fused_backends;
#ifdef DTFFT_WITH_CUDA
        this->enable_nccl_backends = defaults.enable_nccl_backends;
        this->enable_nvshmem_backends = defaults.enable_nvshmem_backends;
#endif
        this->enable_kernel_autotune = defaults.enable_kernel_autotune;
        this->enable_fourier_reshape = defaults.enable_fourier_reshape;
        this->transpose_mode = CONVERT_ENUM(TransposeMode, defaults.transpose_mode);
        this->access_mode = CONVERT_ENUM(AccessMode, defaults.access_mode);
        this->block_size = defaults.block_size;
        this->co_threshold = defaults.co_threshold;
#ifdef DTFFT_WITH_COMPRESSION
        this->enable_compressed_backends = defaults.enable_compressed_backends;
        this->compression_config_transpose = from_c_compression_config(defaults.compression_config_transpose);
        this->compression_config_reshape = from_c_compression_config(defaults.compression_config_reshape);
#endif
        this->interleaved_output = defaults.interleaved_output;
    }

    dtfft_config_t Config::c_struct() const
    {
        dtfft_config_t result;
        result.enable_log = this->enable_log;
        result.enable_z_slab = this->enable_z_slab;
        result.enable_y_slab = this->enable_y_slab;
        result.n_measure_warmup_iters = this->n_measure_warmup_iters;
        result.n_measure_iters = this->n_measure_iters;
#ifdef DTFFT_WITH_CUDA
        result.platform = CONVERT_ENUM(dtfft_platform_t, this->platform);
        result.stream = this->stream;
#endif
        result.backend = CONVERT_ENUM(dtfft_backend_t, this->backend);
        result.reshape_backend = CONVERT_ENUM(dtfft_backend_t, this->reshape_backend);
        result.enable_datatype_backend = this->enable_datatype_backend;
        result.enable_mpi_backends = this->enable_mpi_backends;
        result.enable_pipelined_backends = this->enable_pipelined_backends;
        result.enable_rma_backends = this->enable_rma_backends;
        result.enable_fused_backends = this->enable_fused_backends;
#ifdef DTFFT_WITH_CUDA
        result.enable_nccl_backends = this->enable_nccl_backends;
        result.enable_nvshmem_backends = this->enable_nvshmem_backends;
#endif
        result.enable_kernel_autotune = this->enable_kernel_autotune;
        result.enable_fourier_reshape = this->enable_fourier_reshape;
        result.transpose_mode = CONVERT_ENUM(dtfft_transpose_mode_t, this->transpose_mode);
        result.access_mode = CONVERT_ENUM(dtfft_access_mode_t, this->access_mode);
        result.block_size = this->block_size;
        result.co_threshold = this->co_threshold;
#ifdef DTFFT_WITH_COMPRESSION
        result.enable_compressed_backends = this->enable_compressed_backends;
        result.compression_config_transpose = to_c_compression_config(this->compression_config_transpose);
        result.compression_config_reshape = to_c_compression_config(this->compression_config_reshape);
#endif
        result.interleaved_output = this->interleaved_output;
        return result;
    }

    Error set_config(const Config& config) noexcept
    {
        const auto c_config = config.c_struct(); // Store in variable
        return CONVERT_ERROR(dtfft_set_config(&c_config));
    }

#ifdef DTFFT_WITH_CUDA
    Error Plan::get_stream(dtfft_stream_t* stream) const noexcept
    {
        return CONVERT_ERROR(dtfft_get_stream(_plan, stream));
    }

    dtfft_stream_t
    Plan::get_stream() const
    {
        dtfft_stream_t stream = nullptr;
        DTFFT_CXX_CALL(get_stream(&stream))
        return stream;
    }

    Error Plan::get_platform(Platform& platform) const noexcept
    {
        dtfft_platform_t platform_;
        auto error_code = CONVERT_ERROR(dtfft_get_platform(_plan, &platform_));
        if (error_code == Error::SUCCESS) {
            platform = CONVERT_ENUM(Platform, platform_);
        }
        return error_code;
    }

    Platform
    Plan::get_platform() const
    {
        Platform platform;
        DTFFT_CXX_CALL(get_platform(platform))
        return platform;
    }
#endif

    Plan::Plan(const std::string& filename, MPI_Comm comm)
    {
        DTFFT_CXX_CALL(CONVERT_ERROR(dtfft_load_plan(filename.c_str(), comm, &_plan)));
    }

    Error
    Plan::save(const std::string& filename) const
    {
        return CONVERT_ERROR(dtfft_save_plan(_plan, filename.c_str()));
    }

    PlanC2C::PlanC2C(
        const std::vector<int32_t>& dims,
        MPI_Comm comm,
        const Precision precision,
        const Effort effort,
        const Executor executor)
        : PlanC2C(check_dims(dims.size()), dims.data(), comm, precision, effort, executor)
    {
    }

    PlanC2C::PlanC2C(
        const std::vector<int32_t>& dims,
        const Precision precision,
        const Effort effort)
        : PlanC2C(dims, MPI_COMM_WORLD, precision, effort)
    {
    }

    PlanC2C::PlanC2C(
        const int8_t ndims,
        const int32_t* dims,
        MPI_Comm comm,
        const Precision precision,
        const Effort effort,
        const Executor executor)
    {
        DTFFT_CXX_CALL(
            CONVERT_ERROR(dtfft_create_plan_c2c(ndims, dims, comm,
            CONVERT_ENUM(dtfft_precision_t, precision),
            CONVERT_ENUM(dtfft_effort_t, effort),
            CONVERT_ENUM(dtfft_executor_t, executor), &this->_plan))
        );
    }

    PlanC2C::PlanC2C(
        const Pencil& pencil,
        const Precision precision,
        const Effort effort)
        : PlanC2C(pencil, MPI_COMM_WORLD, precision, effort)
    {
    }

    PlanC2C::PlanC2C(
        const Pencil& pencil,
        MPI_Comm comm,
        const Precision precision,
        const Effort effort,
        const Executor executor)
    {
        const auto& c_pencil = pencil.c_struct();
        DTFFT_CXX_CALL(
            CONVERT_ERROR(dtfft_create_plan_c2c_pencil(&c_pencil, comm,
            static_cast<dtfft_precision_t>(precision),
            static_cast<dtfft_effort_t>(effort),
            static_cast<dtfft_executor_t>(executor), &_plan))
        );
    }

    PlanR2C::PlanR2C(
        const std::vector<int32_t>& dims,
        MPI_Comm comm,
        const Precision precision,
        const Effort effort,
        const Executor executor)
        : PlanR2C(check_dims(dims.size()), dims.data(), comm, precision, effort, executor)
    {
    }

    PlanR2C::PlanR2C(
        const std::vector<int32_t>& dims,
        const Precision precision,
        const Effort effort)
        : PlanR2C(dims, MPI_COMM_WORLD, precision, effort)
    {
    }

    PlanR2C::PlanR2C(
        const int8_t ndims,
        const int32_t* dims,
        MPI_Comm comm,
        const Precision precision,
        const Effort effort,
        const Executor executor)
    {
        DTFFT_CXX_CALL(
            CONVERT_ERROR(dtfft_create_plan_r2c(ndims, dims, comm,
            static_cast<dtfft_precision_t>(precision),
            static_cast<dtfft_effort_t>(effort),
            static_cast<dtfft_executor_t>(executor), &_plan))
        );
    }

    PlanR2C::PlanR2C(
        const Pencil& pencil,
        const Precision precision,
        const Effort effort)
        : PlanR2C(pencil, MPI_COMM_WORLD, precision, effort)
    {
    }

    PlanR2C::PlanR2C(
        const Pencil& pencil,
        MPI_Comm comm,
        const Precision precision,
        const Effort effort,
        const Executor executor)
    {
        const auto& c_pencil = pencil.c_struct();
        DTFFT_CXX_CALL(
            CONVERT_ERROR(dtfft_create_plan_r2c_pencil(&c_pencil, comm,
            static_cast<dtfft_precision_t>(precision),
            static_cast<dtfft_effort_t>(effort),
            static_cast<dtfft_executor_t>(executor), &_plan))
        );
    }

    PlanR2R::PlanR2R(
        const std::vector<int32_t>& dims,
        const std::vector<R2RKind>& kinds,
        MPI_Comm comm,
        const Precision precision,
        const Effort effort,
        const Executor executor)
        : PlanR2R(check_dims(dims.size()), dims.data(), checked_kinds(dims.size(), kinds),
                  comm, precision, effort, executor)
    {
    }

    PlanR2R::PlanR2R(
        const std::vector<int32_t>& dims,
        const Precision precision,
        const Effort effort)
        : PlanR2R(dims, {}, MPI_COMM_WORLD, precision, effort)
    {
    }

    PlanR2R::PlanR2R(
        const int8_t ndims,
        const int32_t* dims,
        const R2RKind* kinds,
        MPI_Comm comm,
        const Precision precision,
        const Effort effort,
        const Executor executor)
    {
        if (!dims)
            DTFFT_CXX_CALL(Error::INVALID_USAGE)
        const PlanAxes axes(ndims, nullptr, kinds);
        DTFFT_CXX_CALL(
            CONVERT_ERROR(dtfft_create_plan_r2r(ndims, dims, kinds ? axes.kinds : nullptr, comm,
            static_cast<dtfft_precision_t>(precision),
            static_cast<dtfft_effort_t>(effort),
            static_cast<dtfft_executor_t>(executor), &_plan))
        );
    }

    PlanR2R::PlanR2R(
        const Pencil& pencil,
        const Precision precision,
        const Effort effort)
        : PlanR2R(pencil, nullptr, MPI_COMM_WORLD, precision, effort)
    {
    }

    PlanR2R::PlanR2R(
        const Pencil& pencil,
        const std::vector<R2RKind>& kinds,
        MPI_Comm comm,
        const Precision precision,
        const Effort effort,
        const Executor executor)
        : PlanR2R(pencil, checked_kinds(pencil.get_ndims(), kinds), comm, precision, effort, executor)
    {
    }

    PlanR2R::PlanR2R(
        const Pencil& pencil,
        const R2RKind* kinds,
        MPI_Comm comm,
        const Precision precision,
        const Effort effort,
        const Executor executor)
    {
        const auto& c_pencil = pencil.c_struct();
        const PlanAxes axes(c_pencil.ndims, nullptr, kinds);
        DTFFT_CXX_CALL(CONVERT_ERROR(dtfft_create_plan_r2r_pencil(
            &c_pencil, kinds ? axes.kinds : nullptr,
            comm,
            static_cast<dtfft_precision_t>(precision),
            static_cast<dtfft_effort_t>(effort),
            static_cast<dtfft_executor_t>(executor), &_plan))
        );
    }

    PlanMixed::PlanMixed(
        const std::vector<int32_t>& dims,
        const std::vector<Transform>& transforms,
        const std::vector<R2RKind>& kinds,
        MPI_Comm comm,
        const Precision precision,
        const Effort effort,
        const Executor executor)
        : PlanMixed(check_dims(dims.size()), dims.data(), checked_axis_data(dims.size(), transforms, "transforms"),
                    checked_kinds(dims.size(), kinds), comm, precision, effort, executor)
    {
    }

    PlanMixed::PlanMixed(
        const std::vector<int32_t>& dims,
        const std::vector<Transform>& transforms,
        const Precision precision,
        const Effort effort)
        : PlanMixed(dims, transforms, {}, MPI_COMM_WORLD, precision, effort, Executor::NONE)
    {
    }

    PlanMixed::PlanMixed(
        const std::vector<int32_t>& dims,
        const std::vector<Transform>& transforms,
        const std::vector<R2RKind>& kinds,
        const Executor executor,
        MPI_Comm comm,
        const Precision precision,
        const Effort effort)
        : PlanMixed(dims, transforms, kinds, comm, precision, effort, executor)
    {
    }

    PlanMixed::PlanMixed(
        const int8_t ndims,
        const int32_t* dims,
        const Transform* transforms,
        const R2RKind* kinds,
        MPI_Comm comm,
        const Precision precision,
        const Effort effort,
        const Executor executor)
    {
        if (!dims || !transforms)
            DTFFT_CXX_CALL(Error::INVALID_USAGE)
        const PlanAxes axes(ndims, transforms, kinds);
        DTFFT_CXX_CALL(
            CONVERT_ERROR(dtfft_create_plan_mixed(
            ndims, dims, axes.transforms, kinds ? axes.kinds : nullptr,
            comm,
            static_cast<dtfft_precision_t>(precision),
            static_cast<dtfft_effort_t>(effort),
            static_cast<dtfft_executor_t>(executor), &_plan))
        );
    }

    PlanMixed::PlanMixed(
        const Pencil& pencil,
        const std::vector<Transform>& transforms,
        const std::vector<R2RKind>& kinds,
        MPI_Comm comm,
        const Precision precision,
        const Effort effort,
        const Executor executor)
        : PlanMixed(pencil, checked_axis_data(pencil.get_ndims(), transforms, "transforms"),
                    checked_kinds(pencil.get_ndims(), kinds), comm, precision, effort, executor)
    {
    }

    PlanMixed::PlanMixed(
        const Pencil& pencil,
        const std::vector<Transform>& transforms,
        const Precision precision,
        const Effort effort)
        : PlanMixed(pencil, transforms, {}, MPI_COMM_WORLD, precision, effort, Executor::NONE)
    {
    }

    PlanMixed::PlanMixed(
        const Pencil& pencil,
        const Transform* transforms,
        const R2RKind* kinds,
        MPI_Comm comm,
        const Precision precision,
        const Effort effort,
        const Executor executor)
    {
        const auto& c_pencil = pencil.c_struct();
        if (!transforms)
            DTFFT_CXX_CALL(Error::INVALID_USAGE)
        const PlanAxes axes(c_pencil.ndims, transforms, kinds);
        DTFFT_CXX_CALL(
            CONVERT_ERROR(dtfft_create_plan_mixed_pencil(
            &c_pencil, axes.transforms, kinds ? axes.kinds : nullptr,
            comm,
            static_cast<dtfft_precision_t>(precision),
            static_cast<dtfft_effort_t>(effort),
            static_cast<dtfft_executor_t>(executor), &_plan))
        );
    }

    PlanMixed::PlanMixed(
        const Pencil& pencil,
        const std::vector<Transform>& transforms,
        const std::vector<R2RKind>& kinds,
        const Executor executor,
        MPI_Comm comm,
        const Precision precision,
        const Effort effort)
        : PlanMixed(pencil, transforms, kinds, comm, precision, effort, executor)
    {
    }
}
