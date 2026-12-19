
#define FR_UNROLL _Pragma("clang loop unroll(full)") for

struct few_row_args {
    int  n_rows;
    int  n_cols;
    int  batch;
    uint row_bytes;
};

// A lane of a tile: weight row fm of eight, activation rows fn and fn + 1.
struct few_row_tile {
    short fm;
    short fn;
    int   i01;
    int   i11;
};

static inline short few_row_fm(ushort l) { return ((l/4) & 4) + ((l/2) % 4); }
static inline short few_row_fn(ushort l) { return ((l/4) & 2)*2 + (l % 2)*2; }

template<short NT, short RT>
static inline few_row_tile few_row_tile_init(uint3 tgpig, ushort tiisg) {
    few_row_tile tile;
    tile.fm  = few_row_fm(tiisg);
    tile.fn  = few_row_fn(tiisg);
    tile.i01 = int(tgpig.x)*(8*NT);
    tile.i11 = int(tgpig.y)*(8*RT);
    return tile;
}

// Rows past the last are clamped to it and dropped at the store.
static inline device const uchar * few_row_src0(
        thread const few_row_tile & tile, thread const few_row_args & args, device const uchar * src0, short t) {
    const int r = min(tile.i01 + 8*t + tile.fm, args.n_rows - 1);
    return src0 + (ulong) r*args.row_bytes;
}

static inline device const float * few_row_src1(
        thread const few_row_tile & tile, thread const few_row_args & args, device const float * src1, short rt, short e) {
    const int r = min(tile.i11 + 8*rt + tile.fn + e, args.batch - 1);
    return src1 + (ulong) r*args.n_cols;
}

constexpr constant static ushort few_row_1024_bits = 0x6400;
constexpr constant static half   few_row_1024      = 1024.0h;

// The halves 1024 + q for q < 1024: exact normal values, unlike the
// subnormal q*2^-24 that Metal may flush to zero.
static inline half2 few_row_1024_plus(ushort2 q) {
    return as_type<half2>(ushort2(q | few_row_1024_bits));
}

// Adds up the simdgroups' K slices of an 8*NT x 8*RT output tile.
template<short NT, short RT>
static inline void few_row_store(
        thread float (&acc)[RT][NT][2],
        thread const few_row_args & args,
        device float * dst,
        threadgroup float * red,
        thread const few_row_tile & tile, ushort tiisg, ushort sgitg, short NSG) {
    FR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FR_UNROLL (short t = 0; t < NT; ++t) {
            red[((sgitg*RT + rt)*NT + t)*64 + 2*tiisg + 0] = acc[rt][t][0];
            red[((sgitg*RT + rt)*NT + t)*64 + 2*tiisg + 1] = acc[rt][t][1];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short idx = sgitg*32 + tiisg; idx < RT*NT*64; idx += NSG*32) {
        float sum = 0.0f;
        for (short sg = 0; sg < NSG; ++sg) {
            sum += red[sg*(RT*NT*64) + idx];
        }

        const short rt = idx/(NT*64);
        const short t  = (idx/64) % NT;
        const short l  = (idx % 64)/2;
        const short e  = idx % 2;

        const int r0 = tile.i01 + 8*t  + few_row_fm(l);
        const int r1 = tile.i11 + 8*rt + few_row_fn(l) + e;

        if (r0 < args.n_rows && r1 < args.batch) {
            dst[(ulong) r1*args.n_rows + r0] = sum;
        }
    }
}

// q4_0: lane (m, j) holds qs ushorts j and j + 1 (j even); a high nibble
// stays in place as 16*q, so b1 is divided by 16.
struct few_row_q4_0 {
    typedef ushort2 quants;

    enum { qk = 32, b1 = 8, us_blk = 9 };

    static short a_off(short fn) { return 1 + fn; }
    static short b_off(short fm) { return 2*fm; }

    static quants load(device const ushort * qs) { return ushort2(qs[0], qs[1]); }
    static quants prep(quants q) { return q; }
    static float2 prep_b1(float2 v) { return v*(1.0f/16); }

    static bool b1_step(short s) { return s % 2 != 0; }
    static bool y_step (short s) { return s >= 2; }

    static half2 frag(quants q, short s) {
        const ushort2 qq = s < 2 ? q : q >> 8;
        return s % 2 == 0
            ? few_row_1024_plus(qq & ushort(0x000F)) - (few_row_1024 + 8.0h)
            : few_row_1024_plus(qq & ushort(0x00F0)) - (few_row_1024 + 128.0h);
    }
};

// q8_0: lane (m, j) holds qs bytes 4*j .. 4*j + 7 (j even); flipping the
// sign bit of a byte gives the unsigned q + 128.
struct few_row_q8_0 {
    typedef ushort4 quants;

    enum { qk = 32, b1 = 2, us_blk = 17 };

    static short a_off(short fn) { return 1 + 2*fn; }
    static short b_off(short fm) { return 8*(fm/2) + 2*(fm%2); }

    static quants load(device const ushort * qs) { return ushort4(qs[0], qs[1], qs[2], qs[3]); }
    static quants prep(quants q) { return q ^ ushort4(0x8080); }
    static float2 prep_b1(float2 v) { return v; }

    static bool b1_step(short s) { return s >= 2; }
    static bool y_step (short s) { return s % 2 != 0; }

    static half2 frag(quants q, short s) {
        const ushort2 w  = s < 2 ? q.xy : q.zw;
        const ushort2 qq = s % 2 == 0 ? w : w >> 8;
        return few_row_1024_plus(qq & ushort(0x00FF)) - (few_row_1024 + 128.0h);
    }
};

template<typename Q, short NT>
static inline void few_row_blk_a(
        device const ushort * const thread * x, int off, short fn, thread typename Q::quants * q, thread float * d) {
    FR_UNROLL (short t = 0; t < NT; ++t) {
        device const ushort * qs = x[t] + off;
        q[t] = Q::load(qs);
        d[t] = as_type<half>(*(qs - Q::a_off(fn)));
    }
}

template<typename Q, short RT>
static inline void few_row_blk_b(
        thread device const float2 * const (&y)[RT][2], int ib, thread float2 (&b0)[RT][2], thread float2 (&b1)[RT][2]) {
    FR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FR_UNROLL (short e = 0; e < 2; ++e) {
            b0[rt][e] = y[rt][e][ib*(Q::qk/2)];
            b1[rt][e] = y[rt][e][ib*(Q::qk/2) + Q::b1];
        }
    }
}

// 32-weight blocks: the quants multiply as exact halves and the block
// scale goes into the f32 accumulation. The simdgroups split K.
template<short NT, short RT, typename Q>
static inline void few_row_blk(
        thread const few_row_args & args,
        device const uchar * src0,
        device const float * src1,
        device       float * dst,
        threadgroup  float * shmem,
        uint3 tgpig, ushort tiisg, ushort sgitg, ushort nsg) {
    const short NSG = nsg;

    const few_row_tile tile = few_row_tile_init<NT, RT>(tgpig, tiisg);

    device const ushort * x[NT];
    FR_UNROLL (short t = 0; t < NT; ++t) {
        x[t] = (device const ushort *) few_row_src0(tile, args, src0, t) + Q::a_off(tile.fn);
    }

    device const float2 * y[RT][2];
    FR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FR_UNROLL (short e = 0; e < 2; ++e) {
            y[rt][e] = (device const float2 *) (few_row_src1(tile, args, src1, rt, e) + Q::b_off(tile.fm));
        }
    }

    float acc[RT][NT][2] = {};

    const int nb = args.n_cols/Q::qk;

    typename Q::quants q[NT];
    float  d[NT];
    float2 b0[RT][2];
    float2 b1[RT][2];

    const int ib0 = min((int) sgitg, nb - 1);
    few_row_blk_a<Q, NT>(x, ib0*Q::us_blk, tile.fn, q, d);
    few_row_blk_b<Q, RT>(y, ib0, b0, b1);

    for (int ib = sgitg; ib < nb; ib += NSG) {
        typename Q::quants qc[NT];
        float  dc[NT];
        float2 b0c[RT][2];
        float2 b1c[RT][2];

        FR_UNROLL (short t = 0; t < NT; ++t) {
            qc[t] = Q::prep(q[t]);
            dc[t] = d[t];
        }
        FR_UNROLL (short rt = 0; rt < RT; ++rt) {
            FR_UNROLL (short e = 0; e < 2; ++e) {
                b0c[rt][e] = b0[rt][e];
                b1c[rt][e] = Q::prep_b1(b1[rt][e]);
            }
        }

        const int ibn = min(ib + NSG, nb - 1);
        few_row_blk_a<Q, NT>(x, ibn*Q::us_blk, tile.fn, q, d);
        few_row_blk_b<Q, RT>(y, ibn, b0, b1);

        simdgroup_float8x8 mp[RT][NT];
        FR_UNROLL (short rt = 0; rt < RT; ++rt) {
            FR_UNROLL (short t = 0; t < NT; ++t) {
                mp[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            }
        }

        FR_UNROLL (short s = 0; s < 4; ++s) {
            simdgroup_float8x8 mb[RT];
            FR_UNROLL (short rt = 0; rt < RT; ++rt) {
                const float2 v0 = Q::b1_step(s) ? b1c[rt][0] : b0c[rt][0];
                const float2 v1 = Q::b1_step(s) ? b1c[rt][1] : b0c[rt][1];
                mb[rt].thread_elements()[0] = Q::y_step(s) ? v0.y : v0.x;
                mb[rt].thread_elements()[1] = Q::y_step(s) ? v1.y : v1.x;
            }

            FR_UNROLL (short t = 0; t < NT; ++t) {
                const half2 h = Q::frag(qc[t], s);

                simdgroup_half8x8 ma;
                ma.thread_elements()[0] = h.x;
                ma.thread_elements()[1] = h.y;

                FR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    simdgroup_multiply_accumulate(mp[rt][t], ma, mb[rt], mp[rt][t]);
                }
            }
        }

        FR_UNROLL (short t = 0; t < NT; ++t) {
            FR_UNROLL (short rt = 0; rt < RT; ++rt) {
                acc[rt][t][0] = fma(dc[t], mp[rt][t].thread_elements()[0], acc[rt][t][0]);
                acc[rt][t][1] = fma(dc[t], mp[rt][t].thread_elements()[1], acc[rt][t][1]);
            }
        }
    }

    few_row_store<NT, RT>(acc, args, dst, shmem, tile, tiisg, sgitg, NSG);
}

// Scale and min of q5_K sub-block j from the 12 packed bytes as 3 words.
static inline float2 few_row_q5_k_scale_min(thread const uint * w, short j) {
    if (j < 4) {
        return float2((w[0] >> 8*j) & 63, (w[1] >> 8*j) & 63);
    }
    const short k = 8*(j - 4);
    return float2(((w[2] >> k) & 0xF) | (((w[0] >> (k + 6)) & 3) << 4),
                  ((w[2] >> (k + 4)) & 0xF) | (((w[1] >> (k + 6)) & 3) << 4));
}

// The quants of one qs/qh word: lo holds the 5-bit quants of a pair's
// low-nibble sub-block, hi 16*q of its high-nibble one.
static inline void few_row_q5_k_frags(uint q, uint hs, thread half2 * lo, thread half2 * hi) {
    const ushort2 qw = as_type<ushort2>(q);
    const ushort2 hw = as_type<ushort2>(hs);

    lo[0] = few_row_1024_plus((qw        & ushort(0x000F)) | ((hw << 4) & ushort(0x0010))) - few_row_1024;
    lo[1] = few_row_1024_plus(((qw >> 8) & ushort(0x000F)) | ((hw >> 4) & ushort(0x0010))) - few_row_1024;
    hi[0] = few_row_1024_plus((qw        & ushort(0x00F0)) | ((hw << 7) & ushort(0x0100))) - few_row_1024;
    hi[1] = few_row_1024_plus(((qw >> 8) & ushort(0x00F0)) | ((hw >> 1) & ushort(0x0100))) - few_row_1024;
}

struct few_row_q5_k_a {
    uint2 q;
    uint2 h;
    uint  sc[3];
    uint  dm;
};

// GGUF q5_K: half d, half dmin, scales[12], qh[32], qs[128].
template<short NT>
static inline void few_row_q5_k_load_a(
        device const uchar * const thread * x, int ip, short fn, thread few_row_q5_k_a * a) {
    FR_UNROLL (short t = 0; t < NT; ++t) {
        device const uchar * xb = x[t] + 176*(ip/4);
        device const uint * sp = (device const uint *) (xb + 4);

        a[t].q     = *((device const uint2 *) (xb + 48 + 32*(ip%4)) + fn/2);
        a[t].h     = *((device const uint2 *) (xb + 16) + fn/2);
        a[t].sc[0] = sp[0];
        a[t].sc[1] = sp[1];
        a[t].sc[2] = sp[2];
        a[t].dm    = *((device const uint *) xb);
    }
}

// Pairs of 32-weight sub-blocks; the mins come off with the activation
// sums.
template<short NT, short RT>
static inline void few_row_q5_k(
        thread const few_row_args & args,
        device const uchar * src0,
        device const float * src1,
        device       float * dst,
        threadgroup  float * shmem,
        uint3 tgpig, ushort tiisg, ushort sgitg, ushort nsg) {
    const short NSG = nsg;

    const few_row_tile tile = few_row_tile_init<NT, RT>(tgpig, tiisg);

    device const uchar * x[NT];
    FR_UNROLL (short t = 0; t < NT; ++t) {
        x[t] = few_row_src0(tile, args, src0, t);
    }

    device const float2 * y[RT][2];
    FR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FR_UNROLL (short e = 0; e < 2; ++e) {
            y[rt][e] = (device const float2 *) (few_row_src1(tile, args, src1, rt, e) + 8*(tile.fm/2) + 2*(tile.fm%2));
        }
    }

    float acc[RT][NT][2] = {};

    const int np = args.n_cols/64;

    for (int ip = sgitg; ip < np; ip += NSG) {
        const short p = ip%4;

        few_row_q5_k_a ac[NT];
        few_row_q5_k_load_a<NT>(x, ip, tile.fn, ac);

        // values of sub-block h for the steps (b, b + 1) and (b + 4, b + 5)
        float2 xs[RT][2][2][2];
        float  c[RT][2][2];
        FR_UNROLL (short rt = 0; rt < RT; ++rt) {
            FR_UNROLL (short e = 0; e < 2; ++e) {
                FR_UNROLL (short h = 0; h < 2; ++h) {
                    xs[rt][e][h][0] = y[rt][e][ip*32 + h*16 + 0];
                    xs[rt][e][h][1] = y[rt][e][ip*32 + h*16 + 2];
                    float u = xs[rt][e][h][0].x + xs[rt][e][h][0].y + xs[rt][e][h][1].x + xs[rt][e][h][1].y;
                    u += simd_shuffle_xor(u, 2);
                    u += simd_shuffle_xor(u, 4);
                    u += simd_shuffle_xor(u, 16);
                    c[rt][e][h] = u;
                }
            }
        }

        FR_UNROLL (short t = 0; t < NT; ++t) {
            const float2 dm  = float2(as_type<half2>(ac[t].dm));
            const float2 sm0 = few_row_q5_k_scale_min(ac[t].sc, 2*p + 0);
            const float2 sm1 = few_row_q5_k_scale_min(ac[t].sc, 2*p + 1);

            half2 a[2][2][2];
            few_row_q5_k_frags(ac[t].q.x, ac[t].h.x >> 2*p, a[0][0], a[1][0]);
            few_row_q5_k_frags(ac[t].q.y, ac[t].h.y >> 2*p, a[0][1], a[1][1]);

            FR_UNROLL (short hh = 0; hh < 2; ++hh) {
                simdgroup_float8x8 mp[RT];
                FR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    mp[rt] = make_filled_simdgroup_matrix<float, 8>(0.0f);
                }

                FR_UNROLL (short s = 0; s < 4; ++s) {
                    simdgroup_half8x8 ma;
                    ma.thread_elements()[0] = a[hh][s/2][s%2].x;
                    ma.thread_elements()[1] = a[hh][s/2][s%2].y;

                    FR_UNROLL (short rt = 0; rt < RT; ++rt) {
                        simdgroup_float8x8 mb;
                        mb.thread_elements()[0] = s % 2 == 0 ? xs[rt][0][hh][s/2].x : xs[rt][0][hh][s/2].y;
                        mb.thread_elements()[1] = s % 2 == 0 ? xs[rt][1][hh][s/2].x : xs[rt][1][hh][s/2].y;

                        simdgroup_multiply_accumulate(mp[rt], ma, mb, mp[rt]);
                    }
                }

                const float2 smh = hh == 0 ? sm0 : sm1;
                const float  dsc = dm.x*smh.x*(hh == 0 ? 1.0f : 1.0f/16);
                const float  dmn = dm.y*smh.y;

                FR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    acc[rt][t][0] = fma(dsc, mp[rt].thread_elements()[0], fma(-dmn, c[rt][0][hh], acc[rt][t][0]));
                    acc[rt][t][1] = fma(dsc, mp[rt].thread_elements()[1], fma(-dmn, c[rt][1][hh], acc[rt][t][1]));
                }
            }
        }
    }

    few_row_store<NT, RT>(acc, args, dst, shmem, tile, tiisg, sgitg, NSG);
}

// Any kind with a 16-weight functor: a lane dequantizes 16 consecutive
// weights of a 64-weight chunk once for all activation rows.
template<short NT, short RT, typename DQ>
static inline void few_row_gen(
        thread const few_row_args & args,
        device const uchar * src0,
        device const float * src1,
        device       float * dst,
        threadgroup  float * shmem,
        uint3 tgpig, ushort tiisg, ushort sgitg, ushort nsg) {
    const short NSG = nsg;

    const few_row_tile tile = few_row_tile_init<NT, RT>(tgpig, tiisg);

    device const uchar * x[NT];
    FR_UNROLL (short t = 0; t < NT; ++t) {
        x[t] = few_row_src0(tile, args, src0, t);
    }

    device const float4 * y[RT][2];
    FR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FR_UNROLL (short e = 0; e < 2; ++e) {
            y[rt][e] = (device const float4 *) few_row_src1(tile, args, src1, rt, e) + 4*(tile.fm/2) + 2*(tile.fm%2);
        }
    }

    simdgroup_float8x8 mc[RT][NT];
    FR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FR_UNROLL (short t = 0; t < NT; ++t) {
            mc[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
    }

    const int nch = args.n_cols/64;

    for (int g = sgitg; g < nch; g += NSG) {
        simdgroup_float8x8 mb[RT][8];
        FR_UNROLL (short rt = 0; rt < RT; ++rt) {
            const float4 a0 = y[rt][0][16*g + 0];
            const float4 a1 = y[rt][0][16*g + 1];
            const float4 b0 = y[rt][1][16*g + 0];
            const float4 b1 = y[rt][1][16*g + 1];
            FR_UNROLL (short s = 0; s < 4; ++s) {
                mb[rt][s    ].thread_elements()[0] = a0[s];
                mb[rt][s    ].thread_elements()[1] = b0[s];
                mb[rt][s + 4].thread_elements()[0] = a1[s];
                mb[rt][s + 4].thread_elements()[1] = b1[s];
            }
        }

        const int ci = 4*g + tile.fn/2;

        FR_UNROLL (short t = 0; t < NT; ++t) {
            float4x4 w;
            DQ::get(x[t] + (ci/DQ::NL)*DQ::BLOCK_BYTES, ci%DQ::NL, w);

            FR_UNROLL (short s = 0; s < 8; ++s) {
                simdgroup_float8x8 ma;
                ma.thread_elements()[0] = w[s/4    ][s%4];
                ma.thread_elements()[1] = w[s/4 + 2][s%4];

                FR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    simdgroup_multiply_accumulate(mc[rt][t], ma, mb[rt][s], mc[rt][t]);
                }
            }
        }
    }

    float acc[RT][NT][2];
    FR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FR_UNROLL (short t = 0; t < NT; ++t) {
            acc[rt][t][0] = mc[rt][t].thread_elements()[0];
            acc[rt][t][1] = mc[rt][t].thread_elements()[1];
        }
    }

    few_row_store<NT, RT>(acc, args, dst, shmem, tile, tiisg, sgitg, NSG);
}

#define FEW_ROW_CALL(...) __VA_ARGS__
#define FEW_ROW_ENTRY(NAME, CALL)                                           \
kernel void NAME(                                                           \
    device const uchar * src0 [[buffer(0)]],                                \
    device const float * src1 [[buffer(1)]],                                \
    device       float * dst  [[buffer(2)]],                                \
    constant uint & n_rows    [[buffer(3)]],                                \
    constant uint & n_cols    [[buffer(4)]],                                \
    constant uint & batch     [[buffer(5)]],                                \
    constant uint & row_bytes [[buffer(6)]],                                \
    threadgroup float * shmem [[threadgroup(0)]],                           \
    uint3  tgpig [[threadgroup_position_in_grid]],                          \
    ushort tiisg [[thread_index_in_simdgroup]],                             \
    ushort sgitg [[simdgroup_index_in_threadgroup]],                        \
    ushort nsg   [[simdgroups_per_threadgroup]]                             \
) {                                                                         \
    const few_row_args args = { int(n_rows), int(n_cols), int(batch), row_bytes }; \
    FEW_ROW_CALL CALL(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg, nsg); \
}
