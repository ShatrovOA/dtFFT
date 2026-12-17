!------------------------------------------------------------------------------------------------
! Copyright (c) 2021 - 2025, Oleg Shatrov
! All rights reserved.
! This file is part of dtFFT library.

! dtFFT is free software: you can redistribute it and/or modify
! it under the terms of the GNU General Public License as published by
! the Free Software Foundation, either version 3 of the License, or
! (at your option) any later version.

! dtFFT is distributed in the hope that it will be useful,
! but WITHOUT ANY WARRANTY; without even the implied warranty of
! MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
! GNU General Public License for more details.

! You should have received a copy of the GNU General Public License
! along with this program.  If not, see <https://www.gnu.org/licenses/>.
!------------------------------------------------------------------------------------------------
module dtfft_interface_fftw
!! This module creates interface with fftw3 library
use, intrinsic :: iso_c_binding
use dtfft_interface_fftw_native,   only: C_FFTW_R2R_KIND, FFTW_MEASURE, FFTW_DESTROY_INPUT
use dtfft_interface_fftw_native,   only: fftw_destroy_plan, fftwf_destroy_plan
use dtfft_interface_fftw_native,   only: fftw_iodim
use dtfft_interface_fftw_native,   only: fftw_malloc, fftw_free
#ifdef DTFFT_WITH_OPENMP
use dtfft_interface_fftw_native,   only: fftw_init_threads, fftw_plan_with_nthreads
# ifdef FFTW_HAS_PLANNER_NTHREADS
use dtfft_interface_fftw_native,   only: fftw_planner_nthreads
# endif
#endif
implicit none
private
public :: C_FFTW_R2R_KIND, FFTW_MEASURE, FFTW_DESTROY_INPUT
public :: fftw_destroy_plan, fftwf_destroy_plan
public :: fftw_execute_dft, fftwf_execute_dft
public :: fftw_execute_dft_r2c, fftwf_execute_dft_r2c
public :: fftw_execute_dft_c2r, fftwf_execute_dft_c2r
public :: fftw_execute_r2r, fftwf_execute_r2r
public :: fftw_plan_many_dft, fftwf_plan_many_dft
public :: fftw_plan_many_dft_r2c, fftwf_plan_many_dft_r2c
public :: fftw_plan_many_dft_c2r, fftwf_plan_many_dft_c2r
public :: fftw_plan_many_r2r, fftwf_plan_many_r2r
public :: fftw_iodim, fftw_plan_guru_r2r, fftwf_plan_guru_r2r
public :: fftw_malloc, fftw_free
#ifdef DTFFT_WITH_OPENMP
public :: fftw_init_threads, fftw_plan_with_nthreads
# ifdef FFTW_HAS_PLANNER_NTHREADS
public :: fftw_planner_nthreads
# endif
#endif

  interface
    subroutine fftw_execute_dft(plan, in, out) bind(C)
    !! Executes C2C plan, double precision.
#include "fftw_args_execute.i90"
    end subroutine fftw_execute_dft

    subroutine fftwf_execute_dft(plan, in, out) bind(C)
    !! Executes C2C plan, single precision.
#include "fftw_args_execute.i90"
    end subroutine fftwf_execute_dft

    subroutine fftw_execute_dft_r2c(plan, in, out) bind(C)
    !! Executes R2C plan, double precision.
#include "fftw_args_execute.i90"
    end subroutine fftw_execute_dft_r2c

    subroutine fftwf_execute_dft_r2c(plan, in, out) bind(C)
    !! Executes R2C plan, single precision.
#include "fftw_args_execute.i90"
    end subroutine fftwf_execute_dft_r2c

    subroutine fftw_execute_dft_c2r(plan, in, out) bind(C)
    !! Executes C2R plan, double precision.
#include "fftw_args_execute.i90"
    end subroutine fftw_execute_dft_c2r

    subroutine fftwf_execute_dft_c2r(plan, in, out) bind(C)
    !! Executes C2R plan, single precision.
#include "fftw_args_execute.i90"
    end subroutine fftwf_execute_dft_c2r

    subroutine fftw_execute_r2r(plan, in, out) bind(C)
    !! Executes R2R plan, double precision.
#include "fftw_args_execute.i90"
    end subroutine fftw_execute_r2r

    subroutine fftwf_execute_r2r(plan, in, out) bind(C)
    !! Executes R2R plan, single precision.
#include "fftw_args_execute.i90"
    end subroutine fftwf_execute_r2r

    type(c_ptr) function fftw_plan_many_dft(rank,n,howmany,in,inembed,istride,idist,out,onembed,ostride,odist,sign,flags) bind(C)
    !! Creates C2C plan, double precision.
#include "fftw_args_create.i90"
      integer(C_INT), value :: sign !! Transform direction (FFTW_FORWARD or FFTW_BACKWARD)
    end function fftw_plan_many_dft

    type(c_ptr) function fftwf_plan_many_dft(rank,n,howmany,in,inembed,istride,idist,out,onembed,ostride,odist,sign,flags) bind(C)
    !! Creates C2C plan, single precision.
#include "fftw_args_create.i90"
      integer(C_INT), value :: sign !! Transform direction (FFTW_FORWARD or FFTW_BACKWARD)
    end function fftwf_plan_many_dft

    type(c_ptr) function fftw_plan_many_dft_r2c(rank,n,howmany,in,inembed,istride,idist,out,onembed,ostride,odist,flags) bind(C)
    !! Creates R2C plan, double precision.
#include "fftw_args_create.i90"
    end function fftw_plan_many_dft_r2c

    type(c_ptr) function fftwf_plan_many_dft_r2c(rank,n,howmany,in,inembed,istride,idist,out,onembed,ostride,odist,flags) bind(C)
    !! Creates R2C plan, single precision.
#include "fftw_args_create.i90"
    end function fftwf_plan_many_dft_r2c

    type(c_ptr) function fftw_plan_many_dft_c2r(rank,n,howmany,in,inembed,istride,idist,out,onembed,ostride,odist,flags) bind(C)
    !! Creates C2R plan, double precision.
#include "fftw_args_create.i90"
    end function fftw_plan_many_dft_c2r

    type(c_ptr) function fftwf_plan_many_dft_c2r(rank,n,howmany,in,inembed,istride,idist,out,onembed,ostride,odist,flags) bind(C)
    !! Creates C2R plan, single precision.
#include "fftw_args_create.i90"
    end function fftwf_plan_many_dft_c2r

    type(c_ptr) function fftw_plan_many_r2r(rank,n,howmany,in,inembed,istride,idist,out,onembed,ostride,odist,kind,flags) bind(C)
    !! Creates R2R plan, double precision.
#include "fftw_args_create.i90"
      integer(C_FFTW_R2R_KIND), intent(in) :: kind(*) !! R2R transform kind for each dimension in n
    end function fftw_plan_many_r2r

    type(c_ptr) function fftwf_plan_many_r2r(rank,n,howmany,in,inembed,istride,idist,out,onembed,ostride,odist,kind,flags) bind(C)
    !! Creates R2R plan, single precision.
#include "fftw_args_create.i90"
      integer(C_FFTW_R2R_KIND), intent(in) :: kind(*) !! R2R transform kind for each dimension in n
    end function fftwf_plan_many_r2r

    type(c_ptr) function fftw_plan_guru_r2r(rank,dims,batch_rank,batches,in,out,kind,flags) bind(C)
    !! Creates R2R guru plan, double precision.
#include "fftw_args_guru_r2r.i90"
    end function fftw_plan_guru_r2r

    type(c_ptr) function fftwf_plan_guru_r2r(rank,dims,batch_rank,batches,in,out,kind,flags) bind(C)
    !! Creates R2R guru plan, single precision.
#include "fftw_args_guru_r2r.i90"
    end function fftwf_plan_guru_r2r
  end interface
end module dtfft_interface_fftw
