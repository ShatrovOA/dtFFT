#undef INPUT_TYPE
#undef OUTPUT_TYPE
#undef INPUT_PLANES
#undef OUTPUT_PLANES
#undef STORE_ELEMENT
#undef STORE
#undef SOURCE_INDEX
#undef TARGET_INDEX
#undef STORE_LOCAL
#undef SRC_PLANAR
#undef DST_PLANAR
#undef DECLARE_PLANE_GAPS
#undef PACK_LAYOUT
#undef UNPACK_LAYOUT
#undef PACK_INPUT
#undef PACK_OUTPUT
#undef UNPACK_INPUT
#undef UNPACK_OUTPUT

#if defined(C2R)
#define INPUT_TYPE complex(BUFFER_TYPE)
#define INPUT_PLANES 1
#define OUTPUT_TYPE real(BUFFER_TYPE)
#define OUTPUT_PLANES 1
#define STORE_ELEMENT(j,i,dst_gap,src_gap) out(j) = in(i)%re
#elif defined(R2C)
#define INPUT_TYPE real(BUFFER_TYPE)
#define INPUT_PLANES 1
#define OUTPUT_TYPE complex(BUFFER_TYPE)
#define OUTPUT_PLANES 1
#define STORE_ELEMENT(j,i,dst_gap,src_gap) out(j) = cmplx(in(i),0,kind=BUFFER_TYPE)
#elif defined(C2P)
#define INPUT_TYPE complex(BUFFER_TYPE)
#define INPUT_PLANES 1
#define OUTPUT_TYPE real(BUFFER_TYPE)
#define OUTPUT_PLANES 2
#define DST_PLANAR
#define STORE_ELEMENT(j,i,dst_gap,src_gap) out(j) = in(i)%re; out((j)+dst_gap) = in(i)%im
#elif defined(P2C)
#define INPUT_TYPE real(BUFFER_TYPE)
#define INPUT_PLANES 2
#define OUTPUT_TYPE complex(BUFFER_TYPE)
#define OUTPUT_PLANES 1
#define SRC_PLANAR
#define STORE_ELEMENT(j,i,dst_gap,src_gap) out(j) = cmplx(in(i),in((i)+src_gap),kind=BUFFER_TYPE)
#elif defined(P2P)
#define INPUT_TYPE real(BUFFER_TYPE)
#define INPUT_PLANES 2
#define OUTPUT_TYPE real(BUFFER_TYPE)
#define OUTPUT_PLANES 2
#define SRC_PLANAR
#define DST_PLANAR
#define STORE_ELEMENT(j,i,dst_gap,src_gap) out(j) = in(i); out((j)+dst_gap) = in((i)+src_gap)
#else
#define INPUT_TYPE BUFFER_TYPE
#define OUTPUT_TYPE BUFFER_TYPE
#define INPUT_PLANES 1
#define OUTPUT_PLANES 1
#define STORE_ELEMENT(j,i,dst_gap,src_gap) out(j) = in(i)
#endif

#define STORE(j,i) STORE_ELEMENT(j,i,dst_gap,src_gap)

! Map a logical pencil index to the real part within its planar row.
#ifdef SRC_PLANAR
#define SOURCE_INDEX(i,x) (2*((i)-1)-(x)+1)
#else
#define SOURCE_INDEX(i,x) i
#endif
#ifdef DST_PLANAR
#define TARGET_INDEX(j,y) (2*((j)-1)-(y)+1)
#else
#define TARGET_INDEX(j,y) j
#endif
#define STORE_LOCAL(j,i,y,x,dst_width,src_width) STORE_ELEMENT(TARGET_INDEX(j,y),SOURCE_INDEX(i,x),dst_width,src_width)

! A packed row uses the fastest dimension in message order, after any permutation.
#ifdef SRC_PLANAR
#define PACK_INPUT ; src_gap = nx; din = din + (din/nx)*nx; nx = 2*nx
#define UNPACK_INPUT(width) ; src_gap = width; din = 2*din
#else
#define PACK_INPUT
#define UNPACK_INPUT(width)
#endif
#ifdef DST_PLANAR
#define PACK_OUTPUT(width) ; dst_gap = width; dout = 2*dout
#define UNPACK_OUTPUT ; dst_gap = nx; dout = dout + (dout/nx)*nx; nx = 2*nx
#else
#define PACK_OUTPUT(width)
#define UNPACK_OUTPUT
#endif
#define PACK_LAYOUT(width) din = locals(4); dout = locals(5) PACK_INPUT PACK_OUTPUT(width); message_pitch = OUTPUT_PLANES * width
#define UNPACK_LAYOUT(width) din = locals(4); dout = locals(5) UNPACK_INPUT(width) UNPACK_OUTPUT; message_pitch = INPUT_PLANES * width

#if defined(SRC_PLANAR) && defined(DST_PLANAR)
#define DECLARE_PLANE_GAPS integer(int32) :: src_gap, dst_gap
#elif defined(SRC_PLANAR)
#define DECLARE_PLANE_GAPS integer(int32) :: src_gap
#elif defined(DST_PLANAR)
#define DECLARE_PLANE_GAPS integer(int32) :: dst_gap
#else
#define DECLARE_PLANE_GAPS
#endif
