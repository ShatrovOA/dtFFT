/*
  Copyright (c) 2021 - 2025, Oleg Shatrov
  All rights reserved.
  This file is part of dtFFT library.

  dtFFT is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  dtFFT is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with this program.  If not, see <https://www.gnu.org/licenses/>.
*/

#include <mpi.h>
#include <stdlib.h>

#include <dtfft.h>
#include "include/dtfft_api.h"

int32_t
dtfft_get_version(void)
{
    return dtfft_get_version_current();
}

dtfft_error_t
dtfft_create_plan_c2c(const int8_t ndims, const int32_t* dims,
    MPI_Comm comm,
    const dtfft_precision_t precision,
    const dtfft_effort_t effort,
    const dtfft_executor_t executor,
    dtfft_plan_t* plan)
{
    if (!dims || !plan)
        return DTFFT_ERROR_INVALID_USAGE;
    CHECK_NDIMS(ndims);
    return (dtfft_error_t)dtfft_create_plan_c2c_c(&ndims, dims, MPI_Comm_c2f(comm), (int32_t*)&precision, (int32_t*)&effort, (int32_t*)&executor, plan);
}

dtfft_error_t
dtfft_create_plan_c2c_pencil(const dtfft_pencil_t* pencil,
    MPI_Comm comm,
    const dtfft_precision_t precision,
    const dtfft_effort_t effort,
    const dtfft_executor_t executor,
    dtfft_plan_t* plan)
{
    if (!pencil || !plan)
        return DTFFT_ERROR_INVALID_USAGE;
    CHECK_PENCIL(pencil);
    return (dtfft_error_t)dtfft_create_plan_c2c_pencil_c(pencil, MPI_Comm_c2f(comm), (int32_t*)&precision, (int32_t*)&effort, (int32_t*)&executor, plan);
}

dtfft_error_t
dtfft_create_plan_r2c(const int8_t ndims, const int32_t* dims,
    MPI_Comm comm,
    const dtfft_precision_t precision,
    const dtfft_effort_t effort,
    const dtfft_executor_t executor,
    dtfft_plan_t* plan)
{
    if (!dims || !plan)
        return DTFFT_ERROR_INVALID_USAGE;
    CHECK_NDIMS(ndims);
    return (dtfft_error_t)dtfft_create_plan_r2c_c(&ndims, dims, MPI_Comm_c2f(comm), (int32_t*)&precision, (int32_t*)&effort, (int32_t*)&executor, plan);
}

dtfft_error_t
dtfft_create_plan_r2c_pencil(const dtfft_pencil_t* pencil,
    MPI_Comm comm,
    const dtfft_precision_t precision,
    const dtfft_effort_t effort,
    const dtfft_executor_t executor,
    dtfft_plan_t* plan)
{
    if (!pencil || !plan)
        return DTFFT_ERROR_INVALID_USAGE;
    CHECK_PENCIL(pencil);
    return (dtfft_error_t)dtfft_create_plan_r2c_pencil_c(pencil, MPI_Comm_c2f(comm), (int32_t*)&precision, (int32_t*)&effort, (int32_t*)&executor, plan);
}

dtfft_error_t
dtfft_create_plan_mixed(const int8_t ndims, const int32_t* dims,
    const dtfft_transform_t* transforms,
    const dtfft_r2r_kind_t* kinds,
    MPI_Comm comm,
    const dtfft_precision_t precision,
    const dtfft_effort_t effort,
    const dtfft_executor_t executor,
    dtfft_plan_t* plan)
{
    if (!dims || !transforms || !plan)
        return DTFFT_ERROR_INVALID_USAGE;
    CHECK_NDIMS(ndims);
    return (dtfft_error_t)dtfft_create_plan_mixed_c(&ndims, dims, (const int32_t*)transforms,
        (const int32_t*)kinds, MPI_Comm_c2f(comm), (const int32_t*)&precision,
        (const int32_t*)&effort, (const int32_t*)&executor, plan);
}

dtfft_error_t
dtfft_create_plan_mixed_pencil(
    const dtfft_pencil_t* pencil,
    const dtfft_transform_t* transforms,
    const dtfft_r2r_kind_t* kinds,
    MPI_Comm comm,
    dtfft_precision_t precision,
    dtfft_effort_t effort,
    dtfft_executor_t executor,
    dtfft_plan_t* plan)
{
    if (!pencil || !transforms || !plan)
        return DTFFT_ERROR_INVALID_USAGE;
    CHECK_PENCIL(pencil);
    return (dtfft_error_t)dtfft_create_plan_mixed_pencil_c(pencil, (int32_t*)transforms, (int32_t*)kinds, 
        MPI_Comm_c2f(comm), (int32_t*)&precision, (int32_t*)&effort, (int32_t*)&executor, plan);
}

dtfft_error_t
dtfft_create_plan_r2r(const int8_t ndims, const int32_t* dims,
    const dtfft_r2r_kind_t* kinds,
    MPI_Comm comm,
    const dtfft_precision_t precision,
    const dtfft_effort_t effort,
    const dtfft_executor_t executor,
    dtfft_plan_t* plan)
{
    if (!dims || !plan)
        return DTFFT_ERROR_INVALID_USAGE;
    CHECK_NDIMS(ndims);
    return (dtfft_error_t)dtfft_create_plan_r2r_c(&ndims, dims, (int32_t*)kinds, 
        MPI_Comm_c2f(comm), (int32_t*)&precision, (int32_t*)&effort, (int32_t*)&executor, plan);
}

dtfft_error_t
dtfft_create_plan_r2r_pencil(const dtfft_pencil_t* pencil,
    const dtfft_r2r_kind_t* kinds,
    MPI_Comm comm,
    const dtfft_precision_t precision,
    const dtfft_effort_t effort,
    const dtfft_executor_t executor,
    dtfft_plan_t* plan)
{
    if (!pencil || !plan)
        return DTFFT_ERROR_INVALID_USAGE;
    CHECK_PENCIL(pencil);
    return (dtfft_error_t)dtfft_create_plan_r2r_pencil_c(pencil, (int32_t*)kinds, 
        MPI_Comm_c2f(comm), (int32_t*)&precision, (int32_t*)&effort, (int32_t*)&executor, plan);
}

dtfft_error_t
dtfft_save_plan(dtfft_plan_t plan, const char* filename)
{
    if (!filename)
        return DTFFT_ERROR_INVALID_USAGE;
    return (dtfft_error_t)dtfft_save_plan_c(plan, filename);
}

dtfft_error_t
dtfft_load_plan(const char* filename, MPI_Comm comm, dtfft_plan_t* plan)
{
    if (!filename || !plan)
        return DTFFT_ERROR_INVALID_USAGE;
    return (dtfft_error_t)dtfft_load_plan_c(filename, MPI_Comm_c2f(comm), plan);
}

dtfft_error_t
dtfft_get_z_slab_enabled(dtfft_plan_t plan, bool* is_z_slab_enabled)
{
    if (!is_z_slab_enabled)
        return DTFFT_ERROR_INVALID_USAGE;
    return (dtfft_error_t)dtfft_get_z_slab_enabled_c(plan, is_z_slab_enabled);
}

dtfft_error_t
dtfft_get_y_slab_enabled(dtfft_plan_t plan, bool* is_y_slab_enabled)
{
    if (!is_y_slab_enabled)
        return DTFFT_ERROR_INVALID_USAGE;
    return (dtfft_error_t)dtfft_get_y_slab_enabled_c(plan, is_y_slab_enabled);
}

dtfft_error_t
dtfft_execute(dtfft_plan_t plan, void* in, void* out, const dtfft_execute_t execute_type, void* aux)
{
    if (!in || !out)
        return DTFFT_ERROR_INVALID_USAGE;
    return (dtfft_error_t)dtfft_execute_c(plan, in, out, (int32_t*)&execute_type, aux);
}

dtfft_error_t
dtfft_transpose(dtfft_plan_t plan, void* in, void* out, const dtfft_transpose_t transpose_type, void* aux)
{
    if (!in || !out)
        return DTFFT_ERROR_INVALID_USAGE;
    return (dtfft_error_t)dtfft_transpose_c(plan, in, out, (int32_t*)&transpose_type, aux);
}

dtfft_error_t
dtfft_transpose_start(dtfft_plan_t plan, void* in, void* out, const dtfft_transpose_t transpose_type, void* aux, dtfft_request_t* request)
{
    if (!in || !out)
        return DTFFT_ERROR_INVALID_USAGE;
    if (!request)
        return DTFFT_ERROR_INVALID_USAGE;
    return (dtfft_error_t)dtfft_transpose_start_c(plan, in, out, (int32_t*)&transpose_type, aux, request);
}

dtfft_error_t
dtfft_transpose_end(dtfft_plan_t plan, dtfft_request_t request)
{
    if (!request)
        return DTFFT_ERROR_INVALID_USAGE;
    return (dtfft_error_t)dtfft_transpose_end_c(plan, &request);
}

dtfft_error_t
dtfft_reshape(dtfft_plan_t plan, void* in, void* out, dtfft_reshape_t reshape_type, void* aux)
{
    if (!in || !out)
        return DTFFT_ERROR_INVALID_USAGE;
    return (dtfft_error_t)dtfft_reshape_c(plan, in, out, (int32_t*)&reshape_type, aux);
}


dtfft_error_t
dtfft_reshape_start(dtfft_plan_t plan, void* in, void* out, dtfft_reshape_t reshape_type, void* aux, dtfft_request_t* request)
{
    if (!in || !out)
        return DTFFT_ERROR_INVALID_USAGE;
    if (!request)
        return DTFFT_ERROR_INVALID_USAGE;
    return (dtfft_error_t)dtfft_reshape_start_c(plan, in, out, (int32_t*)&reshape_type, aux, request);
}


dtfft_error_t
dtfft_reshape_end(dtfft_plan_t plan, dtfft_request_t request)
{
    if (!request)
        return DTFFT_ERROR_INVALID_USAGE;
    return (dtfft_error_t)dtfft_reshape_end_c(plan, &request);
}

dtfft_error_t
dtfft_destroy(dtfft_plan_t* plan)
{
    if (!plan || !*plan)
        return DTFFT_ERROR_PLAN_NOT_CREATED;
    int32_t error_code = dtfft_destroy_c(plan);
    *plan = NULL;
    return (dtfft_error_t)error_code;
}

dtfft_error_t
dtfft_get_local_sizes(dtfft_plan_t plan, int32_t* in_starts, int32_t* in_counts, int32_t* out_starts, int32_t* out_counts, size_t* alloc_size)
{
    return (dtfft_error_t)dtfft_get_local_sizes_c(plan, in_starts, in_counts, out_starts, out_counts, alloc_size);
}

dtfft_error_t
dtfft_get_alloc_size(dtfft_plan_t plan, size_t* alloc_size)
{
    if (!alloc_size)
        return DTFFT_ERROR_INVALID_USAGE;
    return (dtfft_error_t)dtfft_get_alloc_size_c(plan, alloc_size);
}

dtfft_error_t
dtfft_get_aux_size(dtfft_plan_t plan, size_t* aux_size)
{
    if (!aux_size)
        return DTFFT_ERROR_INVALID_USAGE;
    return (dtfft_error_t)dtfft_get_aux_size_c(plan, aux_size);
}

dtfft_error_t
dtfft_get_aux_bytes(dtfft_plan_t plan, size_t* aux_bytes)
{
    if (!aux_bytes)
        return DTFFT_ERROR_INVALID_USAGE;
    return (dtfft_error_t)dtfft_get_aux_bytes_c(plan, aux_bytes);
}

dtfft_error_t
dtfft_get_aux_size_reshape(dtfft_plan_t plan, size_t* aux_size)
{
    if (!aux_size)
        return DTFFT_ERROR_INVALID_USAGE;
    return (dtfft_error_t)dtfft_get_aux_size_reshape_c(plan, aux_size);
}

dtfft_error_t
dtfft_get_aux_bytes_reshape(dtfft_plan_t plan, size_t* aux_bytes)
{
    if (!aux_bytes)
        return DTFFT_ERROR_INVALID_USAGE;
    return (dtfft_error_t)dtfft_get_aux_bytes_reshape_c(plan, aux_bytes);
}

dtfft_error_t
dtfft_get_aux_size_transpose(dtfft_plan_t plan, size_t* aux_size)
{
    if (!aux_size)
        return DTFFT_ERROR_INVALID_USAGE;
    return (dtfft_error_t)dtfft_get_aux_size_transpose_c(plan, aux_size);
}

dtfft_error_t
dtfft_get_aux_bytes_transpose(dtfft_plan_t plan, size_t* aux_bytes)
{
    if (!aux_bytes)
        return DTFFT_ERROR_INVALID_USAGE;
    return (dtfft_error_t)dtfft_get_aux_bytes_transpose_c(plan, aux_bytes);
}

static const char*
get_string_helper(const int32_t value, size_t initial_size, void (*func)(const int32_t*, char*, size_t*))
{
    char* string = (char*)malloc(initial_size * sizeof(char));
    if (!string)
        return NULL;
    size_t final_size;
    func(&value, string, &final_size);
    char* resized_string = (char*)realloc(string, sizeof(char) * final_size);
    if (!resized_string) {
        free(string);
        return NULL;
    }
    return resized_string;
}

const char*
dtfft_get_error_string(const dtfft_error_t error_code)
{
    return get_string_helper((int32_t)error_code, 250, dtfft_get_error_string_c);
}

const char*
dtfft_get_precision_string(const dtfft_precision_t precision)
{
    return get_string_helper((int32_t)precision, 10, dtfft_get_precision_string_c);
}

const char*
dtfft_get_executor_string(const dtfft_executor_t executor)
{
    return get_string_helper((int32_t)executor, 10, dtfft_get_executor_string_c);
}

dtfft_error_t
dtfft_get_pencil(dtfft_plan_t plan, dtfft_layout_t layout, dtfft_pencil_t* pencil)
{
    if (!pencil)
        return DTFFT_ERROR_INVALID_USAGE;
    return (dtfft_error_t)dtfft_get_pencil_c(plan, (int32_t*)&layout, (void*)pencil);
}

dtfft_error_t
dtfft_get_element_size(dtfft_plan_t plan, size_t* element_size)
{
    if (!element_size)
        return DTFFT_ERROR_INVALID_USAGE;
    return (dtfft_error_t)dtfft_get_element_size_c(plan, element_size);
}

dtfft_error_t
dtfft_get_alloc_bytes(dtfft_plan_t plan, size_t* alloc_bytes)
{
    if (!alloc_bytes)
        return DTFFT_ERROR_INVALID_USAGE;
    return (dtfft_error_t)dtfft_get_alloc_bytes_c(plan, alloc_bytes);
}

dtfft_error_t
dtfft_mem_alloc(dtfft_plan_t plan, size_t alloc_bytes, void** ptr)
{
    if (!ptr)
        return DTFFT_ERROR_INVALID_USAGE;
    return (dtfft_error_t)dtfft_mem_alloc_c(plan, alloc_bytes, ptr);
}

dtfft_error_t
dtfft_mem_free(dtfft_plan_t plan, void* ptr)
{
    if (!ptr)
        return DTFFT_ERROR_INVALID_USAGE;
    return (dtfft_error_t)dtfft_mem_free_c(plan, ptr);
}

dtfft_error_t
dtfft_set_config(const dtfft_config_t* config)
{
    if (!config)
        return DTFFT_ERROR_INVALID_USAGE;
    return (dtfft_error_t)dtfft_set_config_c((void*)config);
}

dtfft_error_t
dtfft_report(dtfft_plan_t plan)
{
    return (dtfft_error_t)dtfft_report_c(plan);
}

#ifdef DTFFT_WITH_COMPRESSION
dtfft_error_t
dtfft_report_compression(dtfft_plan_t plan)
{
    return (dtfft_error_t)dtfft_report_compression_c(plan);
}
#endif

dtfft_error_t
dtfft_get_executor(dtfft_plan_t plan, dtfft_executor_t* executor)
{
    if (!executor)
        return DTFFT_ERROR_INVALID_USAGE;
    return (dtfft_error_t)dtfft_get_executor_c(plan, (int32_t*)executor);
}

dtfft_error_t
dtfft_get_precision(dtfft_plan_t plan, dtfft_precision_t* precision)
{
    if (!precision)
        return DTFFT_ERROR_INVALID_USAGE;
    return (dtfft_error_t)dtfft_get_precision_c(plan, (int32_t*)precision);
}

dtfft_error_t
dtfft_get_dims(dtfft_plan_t plan, int8_t* ndims, const int32_t* dims[])
{
    if (!ndims && !dims)
        return DTFFT_ERROR_INVALID_USAGE;
    int8_t ndims_;
    int32_t* dims_;
    int32_t error_code = dtfft_get_dims_c(plan, &ndims_, &dims_);
    if (ndims)
        *ndims = ndims_;
    if (dims)
        *dims = dims_;
    return (dtfft_error_t)error_code;
}

dtfft_error_t
dtfft_get_grid_dims(dtfft_plan_t plan, int8_t* ndims, const int32_t* grid_dims[])
{
    if (!ndims && !grid_dims)
        return DTFFT_ERROR_INVALID_USAGE;
    int8_t ndims_;
    int32_t* grid_dims_;
    int32_t error_code = dtfft_get_grid_dims_c(plan, &ndims_, &grid_dims_);
    if (ndims)
        *ndims = ndims_;
    if (grid_dims)
        *grid_dims = grid_dims_;
    return (dtfft_error_t)error_code;
}

dtfft_error_t
dtfft_create_config(dtfft_config_t* config)
{
    if (!config)
        return DTFFT_ERROR_INVALID_USAGE;
    dtfft_create_config_c((void*)config);
    return DTFFT_SUCCESS;
}

dtfft_error_t
dtfft_get_backend(dtfft_plan_t plan, dtfft_backend_t* backend)
{
    if (!backend)
        return DTFFT_ERROR_INVALID_USAGE;
    return (dtfft_error_t)dtfft_get_backend_c(plan, (int32_t*)backend);
}

dtfft_error_t
dtfft_get_reshape_backend(dtfft_plan_t plan, dtfft_backend_t* backend)
{
    if (!backend)
        return DTFFT_ERROR_INVALID_USAGE;
    return (dtfft_error_t)dtfft_get_reshape_backend_c(plan, (int32_t*)backend);
}

const char*
dtfft_get_backend_string(const dtfft_backend_t backend)
{
    return get_string_helper((int32_t)backend, 20, dtfft_get_backend_string_c);
}

dtfft_error_t
dtfft_get_backend_pipelined(const dtfft_backend_t backend, bool *is_pipe)
{
    if (!is_pipe)
        return DTFFT_ERROR_INVALID_USAGE;

    *is_pipe = dtfft_get_backend_pipelined_c((int32_t*)&backend);
    return DTFFT_SUCCESS;
}

#ifdef DTFFT_WITH_CUDA
dtfft_error_t
dtfft_get_stream(dtfft_plan_t plan, dtfft_stream_t* stream)
{
    if (!stream)
        return DTFFT_ERROR_INVALID_USAGE;
    return (dtfft_error_t)dtfft_get_stream_c(plan, stream);
}

dtfft_error_t
dtfft_get_platform(dtfft_plan_t plan, dtfft_platform_t* platform)
{
    if (!platform)
        return DTFFT_ERROR_INVALID_USAGE;
    return (dtfft_error_t)dtfft_get_platform_c(plan, (int32_t*)platform);
}
#endif
