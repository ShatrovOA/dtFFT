! Ordinary kernels use the element storage size. Mixed kernels use the component precision.
#ifndef MIXED_FORMAT
#define BUFFER_TYPE real(real32)
#define PREC _f32
#include HOST_ROUTINES
#undef PREC
#undef BUFFER_TYPE

#define BUFFER_TYPE real(real64)
#define PREC _f64
#include HOST_ROUTINES
#undef PREC
#undef BUFFER_TYPE

#define BUFFER_TYPE complex(real64)
#define PREC _f128
#include HOST_ROUTINES
#undef PREC
#undef BUFFER_TYPE
#endif

#if defined(MIXED_FORMAT) || defined(HOST_INTERFACES)
#define C2R
#define BUFFER_TYPE real32
#define PREC _c2r_f32
#include HOST_ROUTINES
#undef PREC
#undef BUFFER_TYPE
#define BUFFER_TYPE real64
#define PREC _c2r_f64
#include HOST_ROUTINES
#undef PREC
#undef BUFFER_TYPE
#undef C2R

#define R2C
#define BUFFER_TYPE real32
#define PREC _r2c_f32
#include HOST_ROUTINES
#undef PREC
#undef BUFFER_TYPE
#define BUFFER_TYPE real64
#define PREC _r2c_f64
#include HOST_ROUTINES
#undef PREC
#undef BUFFER_TYPE
#undef R2C

#define C2P
#define BUFFER_TYPE real32
#define PREC _c2p_f32
#include HOST_ROUTINES
#undef PREC
#undef BUFFER_TYPE
#define BUFFER_TYPE real64
#define PREC _c2p_f64
#include HOST_ROUTINES
#undef PREC
#undef BUFFER_TYPE
#undef C2P

#define P2C
#define BUFFER_TYPE real32
#define PREC _p2c_f32
#include HOST_ROUTINES
#undef PREC
#undef BUFFER_TYPE
#define BUFFER_TYPE real64
#define PREC _p2c_f64
#include HOST_ROUTINES
#undef PREC
#undef BUFFER_TYPE
#undef P2C

#define P2P
#define BUFFER_TYPE real32
#define PREC _p2p_f32
#include HOST_ROUTINES
#undef PREC
#undef BUFFER_TYPE
#define BUFFER_TYPE real64
#define PREC _p2p_f64
#include HOST_ROUTINES
#undef PREC
#undef BUFFER_TYPE
#undef P2P
#endif
