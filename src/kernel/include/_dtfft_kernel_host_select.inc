            ! Mixed plans report the byte size of a complex element in either precision.
            ! The ordinary 8- and 16-byte kernels also copy interleaved complex data.
            single => MACRO_NAME(execute_f64)
            double => MACRO_NAME(execute_f128)
            select case (input_format%val)
            case (DTFFT_FORMAT_REAL%val)
                if (output_format == DTFFT_FORMAT_COMPLEX_INTERLEAVED) then
                    single => MACRO_NAME(execute_r2c_f32)
                    double => MACRO_NAME(execute_r2c_f64)
                else
                    single => MACRO_NAME(execute_f32)
                    double => MACRO_NAME(execute_f64)
                endif
            case (DTFFT_FORMAT_COMPLEX_INTERLEAVED%val)
                select case (output_format%val)
                case (DTFFT_FORMAT_REAL%val)
                    single => MACRO_NAME(execute_c2r_f32)
                    double => MACRO_NAME(execute_c2r_f64)
                case (DTFFT_FORMAT_COMPLEX_PLANAR%val)
                    single => MACRO_NAME(execute_c2p_f32)
                    double => MACRO_NAME(execute_c2p_f64)
                end select
            case (DTFFT_FORMAT_COMPLEX_PLANAR%val)
                if (output_format == DTFFT_FORMAT_COMPLEX_INTERLEAVED) then
                    single => MACRO_NAME(execute_p2c_f32)
                    double => MACRO_NAME(execute_p2c_f64)
                else
                    single => MACRO_NAME(execute_p2p_f32)
                    double => MACRO_NAME(execute_p2p_f64)
                endif
            end select
            select case (base_storage)
            case (FLOAT_STORAGE_SIZE)
                fun => MACRO_NAME(execute_f32)
            case (DOUBLE_STORAGE_SIZE)
                fun => single
            case (DOUBLE_COMPLEX_STORAGE_SIZE)
                fun => double
            case default
                INTERNAL_ERROR("select_kernel: Unknown element size "//to_str(base_storage))
            end select
