/*
 * avx2_cpu_backend.c - Triple-Blind 3/3 Consensus AVX2+FMA+F16C Backend for Qwen3.5-4B
 *
 * Ports verified primitives from avalancha-qwen35-c-engine-20261219/caja-02/motor_bloque_c.c
 * (FWHT_256, E2b GEMV std & interleaved-8 with _mm256_permutevar8x32_ps LUT,
 *  zero-centered RMSNorm, and fused per-head GatedDeltaNet recurrent step),
 * plus AVX2 INT4 embed/GEMV, FP16 GEMV, SwiGLU, conv1d, and FullAttention CPU fallback.
 */

#include "avx2_cpu_backend.h"

#include <immintrin.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

const float VIDA_LLOYD8_VALS[8] = {
    -7.0f,
    -4.37109375f,
    -2.458984375f,
    -0.79736328125f,
     0.79736328125f,
     2.458984375f,
     4.37109375f,
     7.0f
};

/* Exact IEEE-754 FP16-rounded ladders matching vida_turing_v3_sm75.cu */
const float VIDA_E2B_LADDERS[16][4] = {
    { 1.0f, 0.580078125f,   0.33642578125f, 0.195068359375f },
    { 1.0f, 0.607421875f,   0.368896484375f, 0.2239990234375f },
    { 1.0f, 0.634765625f,   0.402587890625f, 0.25537109375f },
    { 1.0f, 0.662109375f,   0.43798828125f,  0.289794921875f },
    { 1.0f, 0.68896484375f, 0.474853515625f, 0.3271484375f },
    { 1.0f, 0.71630859375f, 0.51318359375f,  0.36767578125f },
    { 1.0f, 0.74365234375f, 0.55322265625f,  0.411376953125f },
    { 1.0f, 0.77099609375f, 0.59423828125f,  0.458251953125f },
    { 1.0f, 0.79833984375f, 0.63720703125f,  0.5087890625f },
    { 1.0f, 0.82568359375f, 0.681640625f,    0.5625f },
    { 1.0f, 0.8525390625f,  0.72705078125f,  0.6201171875f },
    { 1.0f, 0.8798828125f,  0.7744140625f,   0.681640625f },
    { 1.0f, 0.73193359375f, 0.60986328125f,  0.53564453125f },
    { 1.0f, 0.65966796875f, 0.51708984375f,  0.435302734375f },
    { 1.0f, 0.57421875f,    0.415283203125f, 0.329833984375f },
    { 1.0f, 0.5f,           0.333251953125f, 0.25f }
};

/* ========================= Internal Helpers ========================= */

float vida_fp16_to_fp32(uint16_t h) {
    __m128i v = _mm_cvtsi32_si128((int)h);
    return _mm_cvtss_f32(_mm_cvtph_ps(v));
}

uint16_t vida_fp32_to_fp16(float f) {
    __m128 v = _mm_set_ss(f);
    __m128i h = _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
    return (uint16_t)_mm_cvtsi128_si32(h);
}

static inline float hsum256_ps(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

/* High-accuracy AVX2 exp(x) (~1e-7 relative error on [-87, 88]) */
static inline __m256 exp256_ps_fast(__m256 x) {
    const __m256 lo = _mm256_set1_ps(-87.33654475f);
    const __m256 hi = _mm256_set1_ps(88.37626266f);
    x = _mm256_max_ps(lo, _mm256_min_ps(hi, x));

    const __m256 log2e  = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);

    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fx, ln2_hi, x);
    r = _mm256_fnmadd_ps(fx, ln2_lo, r);

    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));

    __m256i emm0 = _mm256_cvtps_epi32(fx);
    emm0 = _mm256_add_epi32(emm0, _mm256_set1_epi32(127));
    emm0 = _mm256_slli_epi32(emm0, 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(emm0));
}

static inline uint8_t get_lidx(const uint8_t *ladder_idx, size_t g_flat) {
    uint8_t b = ladder_idx[g_flat >> 1];
    return (g_flat & 1u) ? ((b >> 4) & 0xFu) : (b & 0xFu);
}

static inline float softplusf_safe(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

static inline float sigmoidf_safe(float x) {
    return 1.0f / (1.0f + expf(-x));
}

void vida_avx2_f16_to_f32(const uint16_t *src, float *dst, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i)));
        _mm256_storeu_ps(dst + i, v);
    }
    for (; i < n; ++i) dst[i] = vida_fp16_to_fp32(src[i]);
}

void vida_avx2_f32_to_f16(const float *src, uint16_t *dst, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i h = _mm256_cvtps_ph(_mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128((__m128i *)(dst + i), h);
    }
    for (; i < n; ++i) dst[i] = vida_fp32_to_fp16(src[i]);
}

/* ========================= 1. FWHT_256 ========================= */

void vida_avx2_fwht256_f16_to_f32(const uint16_t *x_fp16, float *x_rot_f32, int K) {
    const __m256 sign1 = _mm256_setr_ps(0.0f, -0.0f,  0.0f, -0.0f,  0.0f, -0.0f,  0.0f, -0.0f);
    const __m256 sign2 = _mm256_setr_ps(0.0f,  0.0f, -0.0f, -0.0f,  0.0f,  0.0f, -0.0f, -0.0f);
    const __m256 sign4 = _mm256_setr_ps(0.0f,  0.0f,  0.0f,  0.0f, -0.0f, -0.0f, -0.0f, -0.0f);
    const __m256 inv16 = _mm256_set1_ps(0.0625f);

    int num_groups = K >> 8;
    __m256 v[32];
    for (int gp = 0; gp < num_groups; ++gp) {
        const uint16_t *src = x_fp16 + gp * 256;
        float *dst = x_rot_f32 + gp * 256;

        for (int i = 0; i < 32; ++i) {
            __m256 a = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i * 8)));
            a = _mm256_add_ps(_mm256_permute_ps(a, 0xB1), _mm256_xor_ps(a, sign1));
            a = _mm256_add_ps(_mm256_permute_ps(a, 0x4E), _mm256_xor_ps(a, sign2));
            a = _mm256_add_ps(_mm256_permute2f128_ps(a, a, 0x01), _mm256_xor_ps(a, sign4));
            v[i] = a;
        }
        for (int i = 0; i < 32; i += 2) {
            __m256 a = v[i], b = v[i + 1];
            v[i] = _mm256_add_ps(a, b); v[i + 1] = _mm256_sub_ps(a, b);
        }
        for (int i = 0; i < 32; i += 4) {
            for (int j = 0; j < 2; ++j) {
                __m256 a = v[i + j], b = v[i + j + 2];
                v[i + j] = _mm256_add_ps(a, b); v[i + j + 2] = _mm256_sub_ps(a, b);
            }
        }
        for (int i = 0; i < 32; i += 8) {
            for (int j = 0; j < 4; ++j) {
                __m256 a = v[i + j], b = v[i + j + 4];
                v[i + j] = _mm256_add_ps(a, b); v[i + j + 4] = _mm256_sub_ps(a, b);
            }
        }
        for (int i = 0; i < 32; i += 16) {
            for (int j = 0; j < 8; ++j) {
                __m256 a = v[i + j], b = v[i + j + 8];
                v[i + j] = _mm256_add_ps(a, b); v[i + j + 8] = _mm256_sub_ps(a, b);
            }
        }
        for (int j = 0; j < 16; ++j) {
            __m256 a = v[j], b = v[j + 16];
            _mm256_storeu_ps(dst + j * 8,        _mm256_mul_ps(_mm256_add_ps(a, b), inv16));
            _mm256_storeu_ps(dst + (j + 16) * 8, _mm256_mul_ps(_mm256_sub_ps(a, b), inv16));
        }
    }
}

void vida_avx2_fwht256_f16_to_f16(const uint16_t *x_fp16, uint16_t *x_rot_fp16, int K) {
    const __m256 sign1 = _mm256_setr_ps(0.0f, -0.0f,  0.0f, -0.0f,  0.0f, -0.0f,  0.0f, -0.0f);
    const __m256 sign2 = _mm256_setr_ps(0.0f,  0.0f, -0.0f, -0.0f,  0.0f,  0.0f, -0.0f, -0.0f);
    const __m256 sign4 = _mm256_setr_ps(0.0f,  0.0f,  0.0f,  0.0f, -0.0f, -0.0f, -0.0f, -0.0f);
    const __m256 inv16 = _mm256_set1_ps(0.0625f);

    int num_groups = K >> 8;
    __m256 v[32];
    for (int gp = 0; gp < num_groups; ++gp) {
        const uint16_t *src = x_fp16 + gp * 256;
        uint16_t *dst = x_rot_fp16 + gp * 256;

        for (int i = 0; i < 32; ++i) {
            __m256 a = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i * 8)));
            a = _mm256_add_ps(_mm256_permute_ps(a, 0xB1), _mm256_xor_ps(a, sign1));
            a = _mm256_add_ps(_mm256_permute_ps(a, 0x4E), _mm256_xor_ps(a, sign2));
            a = _mm256_add_ps(_mm256_permute2f128_ps(a, a, 0x01), _mm256_xor_ps(a, sign4));
            v[i] = a;
        }
        for (int i = 0; i < 32; i += 2) {
            __m256 a = v[i], b = v[i + 1];
            v[i] = _mm256_add_ps(a, b); v[i + 1] = _mm256_sub_ps(a, b);
        }
        for (int i = 0; i < 32; i += 4) {
            for (int j = 0; j < 2; ++j) {
                __m256 a = v[i + j], b = v[i + j + 2];
                v[i + j] = _mm256_add_ps(a, b); v[i + j + 2] = _mm256_sub_ps(a, b);
            }
        }
        for (int i = 0; i < 32; i += 8) {
            for (int j = 0; j < 4; ++j) {
                __m256 a = v[i + j], b = v[i + j + 4];
                v[i + j] = _mm256_add_ps(a, b); v[i + j + 4] = _mm256_sub_ps(a, b);
            }
        }
        for (int i = 0; i < 32; i += 16) {
            for (int j = 0; j < 8; ++j) {
                __m256 a = v[i + j], b = v[i + j + 8];
                v[i + j] = _mm256_add_ps(a, b); v[i + j + 8] = _mm256_sub_ps(a, b);
            }
        }
        for (int j = 0; j < 16; ++j) {
            __m256 a = v[j], b = v[j + 16];
            __m256 o0 = _mm256_mul_ps(_mm256_add_ps(a, b), inv16);
            __m256 o1 = _mm256_mul_ps(_mm256_sub_ps(a, b), inv16);
            _mm_storeu_si128((__m128i *)(dst + j * 8),        _mm256_cvtps_ph(o0, _MM_FROUND_TO_NEAREST_INT));
            _mm_storeu_si128((__m128i *)(dst + (j + 16) * 8), _mm256_cvtps_ph(o1, _MM_FROUND_TO_NEAREST_INT));
        }
    }
}

/* ========================= 2. E2b Interleaved-8 Packing ========================= */

void vida_avx2_e2b_pack_interleaved8(const uint32_t *std_w, uint32_t *i8_w, int M, int K) {
    int num_groups = K >> 8;
    size_t pack_u32_r = (size_t)(K >> 5) * 3;
    for (int r = 0; r < M; ++r) {
        for (int gp = 0; gp < num_groups; ++gp) {
            const uint32_t *src_g = std_w + (size_t)r * pack_u32_r + (size_t)gp * 24;
            uint32_t *dst_g       = i8_w  + (size_t)r * pack_u32_r + (size_t)gp * 24;
            uint8_t q256[256];

            for (int c = 0; c < 8; ++c) {
                uint32_t w0 = src_g[c * 3 + 0];
                uint32_t w1 = src_g[c * 3 + 1];
                uint32_t w2 = src_g[c * 3 + 2];
                for (int idx = 0; idx < 32; ++idx) {
                    int bit_pos = idx * 3;
                    int wi = bit_pos >> 5;
                    int bo = bit_pos & 31;
                    uint32_t cur = (wi == 0) ? w0 : (wi == 1) ? w1 : w2;
                    uint32_t q = (bo <= 29) ? ((cur >> bo) & 7u)
                                            : (((cur >> bo) | (((wi == 0) ? w1 : w2) << (32 - bo))) & 7u);
                    q256[c * 32 + idx] = (uint8_t)q;
                }
            }

            memset(dst_g, 0, 24 * sizeof(uint32_t));
            for (int lane = 0; lane < 8; ++lane) {
                uint32_t u0 = 0, u1 = 0, u2 = 0;
                for (int v = 0; v < 32; ++v) {
                    uint32_t q = (uint32_t)q256[v * 8 + lane] & 7u;
                    int bp = v * 3, wi = bp >> 5, bo = bp & 31;
                    if (wi == 0) { u0 |= (q << bo); if (bo > 29) u1 |= (q >> (32 - bo)); }
                    else if (wi == 1) { u1 |= (q << bo); if (bo > 29) u2 |= (q >> (32 - bo)); }
                    else { u2 |= (q << bo); }
                }
                dst_g[0 + lane]  = u0;
                dst_g[8 + lane]  = u1;
                dst_g[16 + lane] = u2;
            }
        }
    }
}

void vida_avx2_e2b_unpack_interleaved8(const uint32_t *i8_w, uint32_t *std_w, int M, int K) {
    int num_groups = K >> 8;
    size_t pack_u32_r = (size_t)(K >> 5) * 3;
    for (int r = 0; r < M; ++r) {
        for (int gp = 0; gp < num_groups; ++gp) {
            const uint32_t *src_g = i8_w  + (size_t)r * pack_u32_r + (size_t)gp * 24;
            uint32_t *dst_g       = std_w + (size_t)r * pack_u32_r + (size_t)gp * 24;
            uint8_t q256[256];

            for (int lane = 0; lane < 8; ++lane) {
                uint32_t u0 = src_g[0 + lane];
                uint32_t u1 = src_g[8 + lane];
                uint32_t u2 = src_g[16 + lane];
                for (int v = 0; v < 32; ++v) {
                    int bp = v * 3, wi = bp >> 5, bo = bp & 31;
                    uint32_t cur = (wi == 0) ? u0 : (wi == 1) ? u1 : u2;
                    uint32_t q = (bo <= 29) ? ((cur >> bo) & 7u)
                                            : (((cur >> bo) | (((wi == 0) ? u1 : u2) << (32 - bo))) & 7u);
                    q256[v * 8 + lane] = (uint8_t)q;
                }
            }

            for (int c = 0; c < 8; ++c) {
                uint32_t w0 = 0, w1 = 0, w2 = 0;
                for (int idx = 0; idx < 32; ++idx) {
                    uint32_t q = (uint32_t)q256[c * 32 + idx] & 7u;
                    int bp = idx * 3, wi = bp >> 5, bo = bp & 31;
                    if (wi == 0) { w0 |= (q << bo); if (bo > 29) w1 |= (q >> (32 - bo)); }
                    else if (wi == 1) { w1 |= (q << bo); if (bo > 29) w2 |= (q >> (32 - bo)); }
                    else { w2 |= (q << bo); }
                }
                dst_g[c * 3 + 0] = w0;
                dst_g[c * 3 + 1] = w1;
                dst_g[c * 3 + 2] = w2;
            }
        }
    }
}

/* ========================= 3. E2b GEMV (Standard & Interleaved-8) ========================= */

void vida_avx2_e2b_gemv_std_f32(
    const float    *x_rot_f32,
    const uint32_t *packed_w,
    const uint32_t *tile_sel,
    const uint16_t *scales_s1,
    const uint8_t  *ladder_idx,
    float          *y_out_f32,
    int M, int K)
{
    const __m256 lut = _mm256_loadu_ps(VIDA_LLOYD8_VALS);
    const __m256i sh = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);
    const int num_groups = K >> 8;
    const size_t pack_u32_r = (size_t)(K >> 5) * 3;

    int r = 0;
    for (; r + 1 < M; r += 2) {
        const uint32_t *pw0 = packed_w + (size_t)(r + 0) * pack_u32_r;
        const uint32_t *pw1 = packed_w + (size_t)(r + 1) * pack_u32_r;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();

        for (int gp = 0; gp < num_groups; ++gp) {
            size_t gf0 = (size_t)(r + 0) * num_groups + gp;
            size_t gf1 = (size_t)(r + 1) * num_groups + gp;
            float s1_0 = vida_fp16_to_fp32(scales_s1[gf0]);
            float s1_1 = vida_fp16_to_fp32(scales_s1[gf1]);
            const float *lad0 = VIDA_E2B_LADDERS[get_lidx(ladder_idx, gf0)];
            const float *lad1 = VIDA_E2B_LADDERS[get_lidx(ladder_idx, gf1)];
            uint32_t sel0 = tile_sel[gf0];
            uint32_t sel1 = tile_sel[gf1];
            const float *xg = x_rot_f32 + gp * 256;

            float sc0[4], sc1[4];
            for (int t = 0; t < 4; ++t) {
                sc0[t] = s1_0 * lad0[t];
                sc1[t] = s1_1 * lad1[t];
            }

            for (int c = 0; c < 8; ++c) {
                const float *xc = xg + c * 32;
                __m256 x0 = _mm256_loadu_ps(xc + 0);
                __m256 x1 = _mm256_loadu_ps(xc + 8);
                __m256 x2 = _mm256_loadu_ps(xc + 16);
                __m256 x3 = _mm256_loadu_ps(xc + 24);

                {
                    const uint32_t *p = pw0 + (size_t)gp * 24 + c * 3;
                    uint32_t w0 = p[0], w1 = p[1], w2 = p[2];
                    uint32_t m0 = w0;
                    uint32_t m1 = (w0 >> 24) | (w1 << 8);
                    uint32_t m2 = (w1 >> 16) | (w2 << 16);
                    uint32_t m3 = (w2 >> 8);

                    __m256 t0 = _mm256_mul_ps(_mm256_permutevar8x32_ps(lut, _mm256_srlv_epi32(_mm256_set1_epi32((int)m0), sh)), x0);
                    t0 = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(lut, _mm256_srlv_epi32(_mm256_set1_epi32((int)m1), sh)), x1, t0);
                    acc0 = _mm256_fmadd_ps(t0, _mm256_set1_ps(sc0[(sel0 >> (4 * c)) & 3u]), acc0);

                    __m256 t1 = _mm256_mul_ps(_mm256_permutevar8x32_ps(lut, _mm256_srlv_epi32(_mm256_set1_epi32((int)m2), sh)), x2);
                    t1 = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(lut, _mm256_srlv_epi32(_mm256_set1_epi32((int)m3), sh)), x3, t1);
                    acc0 = _mm256_fmadd_ps(t1, _mm256_set1_ps(sc0[(sel0 >> (4 * c + 2)) & 3u]), acc0);
                }
                {
                    const uint32_t *p = pw1 + (size_t)gp * 24 + c * 3;
                    uint32_t w0 = p[0], w1 = p[1], w2 = p[2];
                    uint32_t m0 = w0;
                    uint32_t m1 = (w0 >> 24) | (w1 << 8);
                    uint32_t m2 = (w1 >> 16) | (w2 << 16);
                    uint32_t m3 = (w2 >> 8);

                    __m256 t0 = _mm256_mul_ps(_mm256_permutevar8x32_ps(lut, _mm256_srlv_epi32(_mm256_set1_epi32((int)m0), sh)), x0);
                    t0 = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(lut, _mm256_srlv_epi32(_mm256_set1_epi32((int)m1), sh)), x1, t0);
                    acc1 = _mm256_fmadd_ps(t0, _mm256_set1_ps(sc1[(sel1 >> (4 * c)) & 3u]), acc1);

                    __m256 t1 = _mm256_mul_ps(_mm256_permutevar8x32_ps(lut, _mm256_srlv_epi32(_mm256_set1_epi32((int)m2), sh)), x2);
                    t1 = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(lut, _mm256_srlv_epi32(_mm256_set1_epi32((int)m3), sh)), x3, t1);
                    acc1 = _mm256_fmadd_ps(t1, _mm256_set1_ps(sc1[(sel1 >> (4 * c + 2)) & 3u]), acc1);
                }
            }
        }
        y_out_f32[r + 0] = hsum256_ps(acc0);
        y_out_f32[r + 1] = hsum256_ps(acc1);
    }

    for (; r < M; ++r) {
        const uint32_t *pw0 = packed_w + (size_t)r * pack_u32_r;
        __m256 acc0 = _mm256_setzero_ps();
        for (int gp = 0; gp < num_groups; ++gp) {
            size_t gf0 = (size_t)r * num_groups + gp;
            float s1_0 = vida_fp16_to_fp32(scales_s1[gf0]);
            const float *lad0 = VIDA_E2B_LADDERS[get_lidx(ladder_idx, gf0)];
            uint32_t sel0 = tile_sel[gf0];
            const float *xg = x_rot_f32 + gp * 256;
            float sc0[4];
            for (int t = 0; t < 4; ++t) sc0[t] = s1_0 * lad0[t];

            for (int c = 0; c < 8; ++c) {
                const float *xc = xg + c * 32;
                const uint32_t *p = pw0 + (size_t)gp * 24 + c * 3;
                uint32_t w0 = p[0], w1 = p[1], w2 = p[2];
                uint32_t m0 = w0;
                uint32_t m1 = (w0 >> 24) | (w1 << 8);
                uint32_t m2 = (w1 >> 16) | (w2 << 16);
                uint32_t m3 = (w2 >> 8);

                __m256 t0 = _mm256_mul_ps(_mm256_permutevar8x32_ps(lut, _mm256_srlv_epi32(_mm256_set1_epi32((int)m0), sh)), _mm256_loadu_ps(xc + 0));
                t0 = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(lut, _mm256_srlv_epi32(_mm256_set1_epi32((int)m1), sh)), _mm256_loadu_ps(xc + 8), t0);
                acc0 = _mm256_fmadd_ps(t0, _mm256_set1_ps(sc0[(sel0 >> (4 * c)) & 3u]), acc0);

                __m256 t1 = _mm256_mul_ps(_mm256_permutevar8x32_ps(lut, _mm256_srlv_epi32(_mm256_set1_epi32((int)m2), sh)), _mm256_loadu_ps(xc + 16));
                t1 = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(lut, _mm256_srlv_epi32(_mm256_set1_epi32((int)m3), sh)), _mm256_loadu_ps(xc + 24), t1);
                acc0 = _mm256_fmadd_ps(t1, _mm256_set1_ps(sc0[(sel0 >> (4 * c + 2)) & 3u]), acc0);
            }
        }
        y_out_f32[r] = hsum256_ps(acc0);
    }
}

void vida_avx2_e2b_gemv_std_f16(
    const float    *x_rot_f32,
    const uint32_t *packed_w,
    const uint32_t *tile_sel,
    const uint16_t *scales_s1,
    const uint8_t  *ladder_idx,
    uint16_t       *y_out_f16,
    int M, int K)
{
    float *tmp = (float *)malloc((size_t)M * sizeof(float));
    if (!tmp) return;
    vida_avx2_e2b_gemv_std_f32(x_rot_f32, packed_w, tile_sel, scales_s1, ladder_idx, tmp, M, K);
    vida_avx2_f32_to_f16(tmp, y_out_f16, M);
    free(tmp);
}

#define I8_TILE_B1_2R(idx0_lo, idx0_hi, idx1_lo, idx1_hi, xlo, xhi, sc0_v, sc1_v, acc0, acc1) do { \
    __m256 tt0 = _mm256_mul_ps(_mm256_permutevar8x32_ps(lut, (idx0_lo)), (xlo)); \
    __m256 tt1 = _mm256_mul_ps(_mm256_permutevar8x32_ps(lut, (idx1_lo)), (xlo)); \
    tt0 = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(lut, (idx0_hi)), (xhi), tt0); \
    tt1 = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(lut, (idx1_hi)), (xhi), tt1); \
    (acc0) = _mm256_fmadd_ps(tt0, _mm256_set1_ps(sc0_v), (acc0)); \
    (acc1) = _mm256_fmadd_ps(tt1, _mm256_set1_ps(sc1_v), (acc1)); \
} while (0)

void vida_avx2_e2b_gemv_i8_f32(
    const float    *x_rot_f32,
    const uint32_t *i8_w,
    const uint32_t *tile_sel,
    const uint16_t *scales_s1,
    const uint8_t  *ladder_idx,
    float          *y_out_f32,
    int M, int K)
{
    const __m256 lut = _mm256_loadu_ps(VIDA_LLOYD8_VALS);
    const int num_groups = K >> 8;
    const size_t pack_u32_r = (size_t)(K >> 5) * 3;

    int r = 0;
    for (; r + 1 < M; r += 2) {
        const uint32_t *pw0 = i8_w + (size_t)(r + 0) * pack_u32_r;
        const uint32_t *pw1 = i8_w + (size_t)(r + 1) * pack_u32_r;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();

        for (int gp = 0; gp < num_groups; ++gp) {
            size_t gf0 = (size_t)(r + 0) * num_groups + gp;
            size_t gf1 = (size_t)(r + 1) * num_groups + gp;
            float s1_0 = vida_fp16_to_fp32(scales_s1[gf0]);
            float s1_1 = vida_fp16_to_fp32(scales_s1[gf1]);
            const float *lad0 = VIDA_E2B_LADDERS[get_lidx(ladder_idx, gf0)];
            const float *lad1 = VIDA_E2B_LADDERS[get_lidx(ladder_idx, gf1)];
            uint32_t sel0 = tile_sel[gf0];
            uint32_t sel1 = tile_sel[gf1];
            const float *xg = x_rot_f32 + gp * 256;

            float sc0[4], sc1[4];
            for (int t = 0; t < 4; ++t) {
                sc0[t] = s1_0 * lad0[t];
                sc1[t] = s1_1 * lad1[t];
            }

            const __m256i *g0 = (const __m256i *)(pw0 + (size_t)gp * 24);
            const __m256i *g1 = (const __m256i *)(pw1 + (size_t)gp * 24);

            __m256i a0 = _mm256_loadu_si256(g0 + 0);
            __m256i b0 = _mm256_loadu_si256(g1 + 0);
            __m256 xl, xh;

            xl = _mm256_loadu_ps(xg + 0);   xh = _mm256_loadu_ps(xg + 8);
            I8_TILE_B1_2R(a0, _mm256_srli_epi32(a0, 3), b0, _mm256_srli_epi32(b0, 3), xl, xh, sc0[(sel0 >> 0) & 3u], sc1[(sel1 >> 0) & 3u], acc0, acc1);

            xl = _mm256_loadu_ps(xg + 16);  xh = _mm256_loadu_ps(xg + 24);
            I8_TILE_B1_2R(_mm256_srli_epi32(a0, 6), _mm256_srli_epi32(a0, 9), _mm256_srli_epi32(b0, 6), _mm256_srli_epi32(b0, 9), xl, xh, sc0[(sel0 >> 2) & 3u], sc1[(sel1 >> 2) & 3u], acc0, acc1);

            xl = _mm256_loadu_ps(xg + 32);  xh = _mm256_loadu_ps(xg + 40);
            I8_TILE_B1_2R(_mm256_srli_epi32(a0, 12), _mm256_srli_epi32(a0, 15), _mm256_srli_epi32(b0, 12), _mm256_srli_epi32(b0, 15), xl, xh, sc0[(sel0 >> 4) & 3u], sc1[(sel1 >> 4) & 3u], acc0, acc1);

            xl = _mm256_loadu_ps(xg + 48);  xh = _mm256_loadu_ps(xg + 56);
            I8_TILE_B1_2R(_mm256_srli_epi32(a0, 18), _mm256_srli_epi32(a0, 21), _mm256_srli_epi32(b0, 18), _mm256_srli_epi32(b0, 21), xl, xh, sc0[(sel0 >> 6) & 3u], sc1[(sel1 >> 6) & 3u], acc0, acc1);

            xl = _mm256_loadu_ps(xg + 64);  xh = _mm256_loadu_ps(xg + 72);
            I8_TILE_B1_2R(_mm256_srli_epi32(a0, 24), _mm256_srli_epi32(a0, 27), _mm256_srli_epi32(b0, 24), _mm256_srli_epi32(b0, 27), xl, xh, sc0[(sel0 >> 8) & 3u], sc1[(sel1 >> 8) & 3u], acc0, acc1);

            __m256i a1 = _mm256_loadu_si256(g0 + 1);
            __m256i b1 = _mm256_loadu_si256(g1 + 1);
            __m256i a_v10 = _mm256_or_si256(_mm256_srli_epi32(a0, 30), _mm256_slli_epi32(a1, 2));
            __m256i b_v10 = _mm256_or_si256(_mm256_srli_epi32(b0, 30), _mm256_slli_epi32(b1, 2));
            xl = _mm256_loadu_ps(xg + 80);  xh = _mm256_loadu_ps(xg + 88);
            I8_TILE_B1_2R(a_v10, _mm256_srli_epi32(a1, 1), b_v10, _mm256_srli_epi32(b1, 1), xl, xh, sc0[(sel0 >> 10) & 3u], sc1[(sel1 >> 10) & 3u], acc0, acc1);

            xl = _mm256_loadu_ps(xg + 96);  xh = _mm256_loadu_ps(xg + 104);
            I8_TILE_B1_2R(_mm256_srli_epi32(a1, 4), _mm256_srli_epi32(a1, 7), _mm256_srli_epi32(b1, 4), _mm256_srli_epi32(b1, 7), xl, xh, sc0[(sel0 >> 12) & 3u], sc1[(sel1 >> 12) & 3u], acc0, acc1);

            xl = _mm256_loadu_ps(xg + 112); xh = _mm256_loadu_ps(xg + 120);
            I8_TILE_B1_2R(_mm256_srli_epi32(a1, 10), _mm256_srli_epi32(a1, 13), _mm256_srli_epi32(b1, 10), _mm256_srli_epi32(b1, 13), xl, xh, sc0[(sel0 >> 14) & 3u], sc1[(sel1 >> 14) & 3u], acc0, acc1);

            xl = _mm256_loadu_ps(xg + 128); xh = _mm256_loadu_ps(xg + 136);
            I8_TILE_B1_2R(_mm256_srli_epi32(a1, 16), _mm256_srli_epi32(a1, 19), _mm256_srli_epi32(b1, 16), _mm256_srli_epi32(b1, 19), xl, xh, sc0[(sel0 >> 16) & 3u], sc1[(sel1 >> 16) & 3u], acc0, acc1);

            xl = _mm256_loadu_ps(xg + 144); xh = _mm256_loadu_ps(xg + 152);
            I8_TILE_B1_2R(_mm256_srli_epi32(a1, 22), _mm256_srli_epi32(a1, 25), _mm256_srli_epi32(b1, 22), _mm256_srli_epi32(b1, 25), xl, xh, sc0[(sel0 >> 18) & 3u], sc1[(sel1 >> 18) & 3u], acc0, acc1);

            __m256i a2 = _mm256_loadu_si256(g0 + 2);
            __m256i b2 = _mm256_loadu_si256(g1 + 2);
            __m256i a_v21 = _mm256_or_si256(_mm256_srli_epi32(a1, 31), _mm256_slli_epi32(a2, 1));
            __m256i b_v21 = _mm256_or_si256(_mm256_srli_epi32(b1, 31), _mm256_slli_epi32(b2, 1));
            xl = _mm256_loadu_ps(xg + 160); xh = _mm256_loadu_ps(xg + 168);
            I8_TILE_B1_2R(_mm256_srli_epi32(a1, 28), a_v21, _mm256_srli_epi32(b1, 28), b_v21, xl, xh, sc0[(sel0 >> 20) & 3u], sc1[(sel1 >> 20) & 3u], acc0, acc1);

            xl = _mm256_loadu_ps(xg + 176); xh = _mm256_loadu_ps(xg + 184);
            I8_TILE_B1_2R(_mm256_srli_epi32(a2, 2), _mm256_srli_epi32(a2, 5), _mm256_srli_epi32(b2, 2), _mm256_srli_epi32(b2, 5), xl, xh, sc0[(sel0 >> 22) & 3u], sc1[(sel1 >> 22) & 3u], acc0, acc1);

            xl = _mm256_loadu_ps(xg + 192); xh = _mm256_loadu_ps(xg + 200);
            I8_TILE_B1_2R(_mm256_srli_epi32(a2, 8), _mm256_srli_epi32(a2, 11), _mm256_srli_epi32(b2, 8), _mm256_srli_epi32(b2, 11), xl, xh, sc0[(sel0 >> 24) & 3u], sc1[(sel1 >> 24) & 3u], acc0, acc1);

            xl = _mm256_loadu_ps(xg + 208); xh = _mm256_loadu_ps(xg + 216);
            I8_TILE_B1_2R(_mm256_srli_epi32(a2, 14), _mm256_srli_epi32(a2, 17), _mm256_srli_epi32(b2, 14), _mm256_srli_epi32(b2, 17), xl, xh, sc0[(sel0 >> 26) & 3u], sc1[(sel1 >> 26) & 3u], acc0, acc1);

            xl = _mm256_loadu_ps(xg + 224); xh = _mm256_loadu_ps(xg + 232);
            I8_TILE_B1_2R(_mm256_srli_epi32(a2, 20), _mm256_srli_epi32(a2, 23), _mm256_srli_epi32(b2, 20), _mm256_srli_epi32(b2, 23), xl, xh, sc0[(sel0 >> 28) & 3u], sc1[(sel1 >> 28) & 3u], acc0, acc1);

            xl = _mm256_loadu_ps(xg + 240); xh = _mm256_loadu_ps(xg + 248);
            I8_TILE_B1_2R(_mm256_srli_epi32(a2, 26), _mm256_srli_epi32(a2, 29), _mm256_srli_epi32(b2, 26), _mm256_srli_epi32(b2, 29), xl, xh, sc0[(sel0 >> 30) & 3u], sc1[(sel1 >> 30) & 3u], acc0, acc1);
        }
        y_out_f32[r + 0] = hsum256_ps(acc0);
        y_out_f32[r + 1] = hsum256_ps(acc1);
    }

    if (r < M) {
        /* Fallback for odd trailing row */
        uint32_t *std_row = (uint32_t *)malloc(pack_u32_r * sizeof(uint32_t));
        if (std_row) {
            vida_avx2_e2b_unpack_interleaved8(i8_w + (size_t)r * pack_u32_r, std_row, 1, K);
            vida_avx2_e2b_gemv_std_f32(
                x_rot_f32, std_row,
                tile_sel + (size_t)r * num_groups,
                scales_s1 + (size_t)r * num_groups,
                ladder_idx, /* only called if M odd, which doesn't happen in Qwen3.5 */
                y_out_f32 + r, 1, K);
            free(std_row);
        }
    }
}

/* ========================= 4. RMSNorm zero-centered ========================= */

void vida_avx2_rmsnorm_zc_f16_to_f32(
    const uint16_t *x_fp16,
    const uint16_t *w_fp16,
    float          *y_f32,
    int H, float eps)
{
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps();
    __m256 s3 = _mm256_setzero_ps();

    int i = 0;
    for (; i + 32 <= H; i += 32) {
        __m256 x0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(x_fp16 + i + 0)));
        __m256 x1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(x_fp16 + i + 8)));
        __m256 x2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(x_fp16 + i + 16)));
        __m256 x3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(x_fp16 + i + 24)));
        s0 = _mm256_fmadd_ps(x0, x0, s0);
        s1 = _mm256_fmadd_ps(x1, x1, s1);
        s2 = _mm256_fmadd_ps(x2, x2, s2);
        s3 = _mm256_fmadd_ps(x3, x3, s3);
    }
    __m256 sum_v = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    float sum_sq = hsum256_ps(sum_v);
    for (; i < H; ++i) {
        float x = vida_fp16_to_fp32(x_fp16[i]);
        sum_sq += x * x;
    }

    float inv_rms = 1.0f / sqrtf(sum_sq / (float)H + eps);
    __m256 v_inv = _mm256_set1_ps(inv_rms);
    __m256 v_one = _mm256_set1_ps(1.0f);

    i = 0;
    for (; i + 8 <= H; i += 8) {
        __m256 x = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(x_fp16 + i)));
        __m256 w = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w_fp16 + i)));
        __m256 o = _mm256_mul_ps(_mm256_mul_ps(x, v_inv), _mm256_add_ps(v_one, w));
        _mm256_storeu_ps(y_f32 + i, o);
    }
    for (; i < H; ++i) {
        y_f32[i] = vida_fp16_to_fp32(x_fp16[i]) * inv_rms * (1.0f + vida_fp16_to_fp32(w_fp16[i]));
    }
}

void vida_avx2_rmsnorm_zc_f16(
    const uint16_t *x_fp16,
    const uint16_t *w_fp16,
    uint16_t       *y_fp16,
    int H, float eps)
{
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps();
    __m256 s3 = _mm256_setzero_ps();

    int i = 0;
    for (; i + 32 <= H; i += 32) {
        __m256 x0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(x_fp16 + i + 0)));
        __m256 x1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(x_fp16 + i + 8)));
        __m256 x2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(x_fp16 + i + 16)));
        __m256 x3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(x_fp16 + i + 24)));
        s0 = _mm256_fmadd_ps(x0, x0, s0);
        s1 = _mm256_fmadd_ps(x1, x1, s1);
        s2 = _mm256_fmadd_ps(x2, x2, s2);
        s3 = _mm256_fmadd_ps(x3, x3, s3);
    }
    float sum_sq = hsum256_ps(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    for (; i < H; ++i) {
        float x = vida_fp16_to_fp32(x_fp16[i]);
        sum_sq += x * x;
    }

    float inv_rms = 1.0f / sqrtf(sum_sq / (float)H + eps);
    __m256 v_inv = _mm256_set1_ps(inv_rms);
    __m256 v_one = _mm256_set1_ps(1.0f);

    i = 0;
    for (; i + 8 <= H; i += 8) {
        __m256 x = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(x_fp16 + i)));
        __m256 w = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w_fp16 + i)));
        __m256 o = _mm256_mul_ps(_mm256_mul_ps(x, v_inv), _mm256_add_ps(v_one, w));
        _mm_storeu_si128((__m128i *)(y_fp16 + i), _mm256_cvtps_ph(o, _MM_FROUND_TO_NEAREST_INT));
    }
    for (; i < H; ++i) {
        float o = vida_fp16_to_fp32(x_fp16[i]) * inv_rms * (1.0f + vida_fp16_to_fp32(w_fp16[i]));
        y_fp16[i] = vida_fp32_to_fp16(o);
    }
}

/* ========================= 5. INT4 Embed & GEMV ========================= */

void vida_avx2_int4_embed_lookup_f16(
    const uint32_t *packed_i4,
    const uint16_t *scales_f16,
    int token_id,
    uint16_t *out_f16,
    int K)
{
    const int words_per_row  = K >> 3;
    const int groups_per_row = K >> 6;
    const uint32_t *w_row = packed_i4  + (size_t)token_id * words_per_row;
    const uint16_t *s_row = scales_f16 + (size_t)token_id * groups_per_row;
    const __m256i sh4  = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    const __m256i mask = _mm256_set1_epi32(15);
    const __m256  vtwo = _mm256_set1_ps(2.0f);
    const __m256  v15  = _mm256_set1_ps(-15.0f);

    for (int col = 0; col < K; col += 8) {
        uint32_t w8 = w_row[col >> 3];
        float sc = vida_fp16_to_fp32(s_row[col >> 6]);
        __m256i q = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)w8), sh4), mask);
        __m256 qf = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q), vtwo, v15);
        __m256 val = _mm256_mul_ps(qf, _mm256_set1_ps(sc));
        _mm_storeu_si128((__m128i *)(out_f16 + col), _mm256_cvtps_ph(val, _MM_FROUND_TO_NEAREST_INT));
    }
}

void vida_avx2_int4_gemv_f16_to_f32(
    const uint32_t *packed_i4,
    const uint16_t *scales_f16,
    const uint16_t *x_f16,
    float          *y_f32,
    int M, int K)
{
    float *x_f32 = (float *)malloc((size_t)K * sizeof(float));
    if (!x_f32) return;
    vida_avx2_f16_to_f32(x_f16, x_f32, K);

    const int words_per_row  = K >> 3;
    const int groups_per_row = K >> 6;
    const __m256i sh4  = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    const __m256i mask = _mm256_set1_epi32(15);
    const __m256  vtwo = _mm256_set1_ps(2.0f);
    const __m256  v15  = _mm256_set1_ps(-15.0f);

    for (int r = 0; r < M; ++r) {
        const uint32_t *w_row = packed_i4  + (size_t)r * words_per_row;
        const uint16_t *s_row = scales_f16 + (size_t)r * groups_per_row;
        __m256 acc = _mm256_setzero_ps();

        for (int gp = 0; gp < groups_per_row; ++gp) {
            __m256 vsc = _mm256_set1_ps(vida_fp16_to_fp32(s_row[gp]));
            __m256 gacc = _mm256_setzero_ps();
            int base_w = gp << 3;
            int base_c = gp << 6;
            for (int u = 0; u < 8; ++u) {
                uint32_t w8 = w_row[base_w + u];
                __m256i q = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)w8), sh4), mask);
                __m256 qf = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q), vtwo, v15);
                gacc = _mm256_fmadd_ps(qf, _mm256_loadu_ps(x_f32 + base_c + u * 8), gacc);
            }
            acc = _mm256_fmadd_ps(gacc, vsc, acc);
        }
        y_f32[r] = hsum256_ps(acc);
    }

    free(x_f32);
}

/* ========================= 6. FP16 GEMV / SwiGLU / Add / Conv1d ========================= */

void vida_avx2_fp16_gemv(
    const uint16_t *w_f16,
    const uint16_t *x_f16,
    uint16_t       *y_f16,
    int M, int K)
{
    for (int r = 0; r < M; ++r) {
        const uint16_t *wr = w_f16 + (size_t)r * K;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        int k = 0;
        for (; k + 16 <= K; k += 16) {
            __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(wr + k)));
            __m256 x0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(x_f16 + k)));
            __m256 w1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(wr + k + 8)));
            __m256 x1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(x_f16 + k + 8)));
            a0 = _mm256_fmadd_ps(w0, x0, a0);
            a1 = _mm256_fmadd_ps(w1, x1, a1);
        }
        float sum = hsum256_ps(_mm256_add_ps(a0, a1));
        for (; k < K; ++k) {
            sum += vida_fp16_to_fp32(wr[k]) * vida_fp16_to_fp32(x_f16[k]);
        }
        y_f16[r] = vida_fp32_to_fp16(sum);
    }
}

void vida_avx2_silu_mul_f16(
    const uint16_t *gate_f16,
    const uint16_t *up_f16,
    uint16_t       *out_f16,
    int N)
{
    const __m256 v_one  = _mm256_set1_ps(1.0f);
    const __m256 v_neg0 = _mm256_set1_ps(-0.0f);
    int i = 0;
    for (; i + 8 <= N; i += 8) {
        __m256 g = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(gate_f16 + i)));
        __m256 u = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(up_f16 + i)));
        __m256 eg = exp256_ps_fast(_mm256_xor_ps(g, v_neg0));
        __m256 silu = _mm256_div_ps(g, _mm256_add_ps(v_one, eg));
        __m256 res = _mm256_mul_ps(silu, u);
        _mm_storeu_si128((__m128i *)(out_f16 + i), _mm256_cvtps_ph(res, _MM_FROUND_TO_NEAREST_INT));
    }
    for (; i < N; ++i) {
        float g = vida_fp16_to_fp32(gate_f16[i]);
        float u = vida_fp16_to_fp32(up_f16[i]);
        out_f16[i] = vida_fp32_to_fp16((g / (1.0f + expf(-g))) * u);
    }
}

void vida_avx2_add_inplace_f16(uint16_t *dst_f16, const uint16_t *src_f16, int N) {
    int i = 0;
    for (; i + 8 <= N; i += 8) {
        __m256 d = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(dst_f16 + i)));
        __m256 s = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src_f16 + i)));
        _mm_storeu_si128((__m128i *)(dst_f16 + i), _mm256_cvtps_ph(_mm256_add_ps(d, s), _MM_FROUND_TO_NEAREST_INT));
    }
    for (; i < N; ++i) {
        dst_f16[i] = vida_fp32_to_fp16(vida_fp16_to_fp32(dst_f16[i]) + vida_fp16_to_fp32(src_f16[i]));
    }
}

void vida_avx2_conv1d_silu_update_f16(
    const uint16_t *x_in_f16,
    uint16_t       *conv_state_f16,
    const uint16_t *weight_f16,
    uint16_t       *out_f16,
    int C, int state_len)
{
    for (int c = 0; c < C; ++c) {
        uint16_t *st = conv_state_f16 + (size_t)c * state_len;
        const uint16_t *wt = weight_f16 + (size_t)c * 4;
        uint16_t x_cur = x_in_f16[c];
        float t0, t1, t2, t3;
        if (state_len == 4) {
            uint16_t s1 = st[1], s2 = st[2], s3 = st[3];
            st[0] = s1; st[1] = s2; st[2] = s3; st[3] = x_cur;
            t0 = vida_fp16_to_fp32(s1);
            t1 = vida_fp16_to_fp32(s2);
            t2 = vida_fp16_to_fp32(s3);
            t3 = vida_fp16_to_fp32(x_cur);
        } else {
            uint16_t s0 = st[0], s1 = st[1], s2 = st[2];
            st[0] = s1; st[1] = s2; st[2] = x_cur;
            t0 = vida_fp16_to_fp32(s0);
            t1 = vida_fp16_to_fp32(s1);
            t2 = vida_fp16_to_fp32(s2);
            t3 = vida_fp16_to_fp32(x_cur);
        }
        float acc = t0 * vida_fp16_to_fp32(wt[0])
                  + t1 * vida_fp16_to_fp32(wt[1])
                  + t2 * vida_fp16_to_fp32(wt[2])
                  + t3 * vida_fp16_to_fp32(wt[3]);
        float silu = acc / (1.0f + expf(-acc));
        out_f16[c] = vida_fp32_to_fp16(silu);
    }
}

/* ========================= 7. Fused GatedDeltaNet AVX2 ========================= */

void vida_avx2_gdn_step_f16(
    const uint16_t *qkv_conv_f16,
    const uint16_t *z_f16,
    const uint16_t *a_f16,
    const uint16_t *b_f16,
    const float    *A_log,
    const float    *dt_bias,
    const uint16_t *norm_w_f16,
    float          *state_f32,
    uint16_t       *out_f16,
    int num_k_heads,
    int num_v_heads,
    int head_dim,
    float eps)
{
    /* Specialized fast path for Qwen3.5-4B (head_dim == 128) */
    const int D = head_dim;
    const int gqa_ratio = num_v_heads / num_k_heads;
    const int key_dim = num_k_heads * D;
    const float inv_sqrt_d = 1.0f / sqrtf((float)D);
    const __m256 v_one  = _mm256_set1_ps(1.0f);
    const __m256 v_neg0 = _mm256_set1_ps(-0.0f);

    _Alignas(32) float q_buf[128];
    _Alignas(32) float k_buf[128];
    _Alignas(32) float nw[128];
    _Alignas(32) float delta_buf[128];
    _Alignas(32) float out_h[128];

    for (int j = 0; j < D; j += 8) {
        _mm256_store_ps(nw + j, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(norm_w_f16 + j))));
    }

    for (int hk = 0; hk < num_k_heads; ++hk) {
        const uint16_t *qp = qkv_conv_f16 + hk * D;
        const uint16_t *kp = qkv_conv_f16 + key_dim + hk * D;
        __m256 sq = _mm256_setzero_ps();
        __m256 sk = _mm256_setzero_ps();
        for (int i = 0; i < D; i += 8) {
            __m256 qv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(qp + i)));
            __m256 kv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(kp + i)));
            _mm256_store_ps(q_buf + i, qv);
            _mm256_store_ps(k_buf + i, kv);
            sq = _mm256_fmadd_ps(qv, qv, sq);
            sk = _mm256_fmadd_ps(kv, kv, sk);
        }
        __m256 viq = _mm256_set1_ps(inv_sqrt_d / sqrtf(hsum256_ps(sq) + eps));
        __m256 vik = _mm256_set1_ps(1.0f / sqrtf(hsum256_ps(sk) + eps));
        for (int i = 0; i < D; i += 8) {
            _mm256_store_ps(q_buf + i, _mm256_mul_ps(_mm256_load_ps(q_buf + i), viq));
            _mm256_store_ps(k_buf + i, _mm256_mul_ps(_mm256_load_ps(k_buf + i), vik));
        }

        for (int sub = 0; sub < gqa_ratio; ++sub) {
            int hv = hk * gqa_ratio + sub;
            float *Sh = state_f32 + (size_t)hv * D * D;
            const uint16_t *vp = qkv_conv_f16 + 2 * key_dim + hv * D;
            const uint16_t *zh = z_f16 + hv * D;
            uint16_t *of = out_f16 + hv * D;

            float a_val = vida_fp16_to_fp32(a_f16[hv]);
            float b_val = vida_fp16_to_fp32(b_f16[hv]);
            float dec = expf(-expf(A_log[hv]) * softplusf_safe(a_val + dt_bias[hv]));
            float bt  = sigmoidf_safe(b_val);
            __m256 vdec = _mm256_set1_ps(dec);
            __m256 vbt  = _mm256_set1_ps(bt);

            /* Pass 1: read-only kv_mem = (S * decay)^T * k, delta = (v - kv_mem) * beta */
            for (int half = 0; half < 2; ++half) {
                int c0 = half * 64;
                __m256 m0 = _mm256_setzero_ps(), m1 = _mm256_setzero_ps();
                __m256 m2 = _mm256_setzero_ps(), m3 = _mm256_setzero_ps();
                __m256 m4 = _mm256_setzero_ps(), m5 = _mm256_setzero_ps();
                __m256 m6 = _mm256_setzero_ps(), m7 = _mm256_setzero_ps();

                for (int i = 0; i < D; ++i) {
                    __m256 vk = _mm256_set1_ps(k_buf[i]);
                    const float *row = Sh + i * D + c0;
                    m0 = _mm256_fmadd_ps(_mm256_loadu_ps(row +  0), vk, m0);
                    m1 = _mm256_fmadd_ps(_mm256_loadu_ps(row +  8), vk, m1);
                    m2 = _mm256_fmadd_ps(_mm256_loadu_ps(row + 16), vk, m2);
                    m3 = _mm256_fmadd_ps(_mm256_loadu_ps(row + 24), vk, m3);
                    m4 = _mm256_fmadd_ps(_mm256_loadu_ps(row + 32), vk, m4);
                    m5 = _mm256_fmadd_ps(_mm256_loadu_ps(row + 40), vk, m5);
                    m6 = _mm256_fmadd_ps(_mm256_loadu_ps(row + 48), vk, m6);
                    m7 = _mm256_fmadd_ps(_mm256_loadu_ps(row + 56), vk, m7);
                }

                __m256 mv[8] = { m0, m1, m2, m3, m4, m5, m6, m7 };
                for (int c = 0; c < 8; ++c) {
                    __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vp + c0 + c * 8)));
                    __m256 dl = _mm256_mul_ps(_mm256_fnmadd_ps(mv[c], vdec, vv), vbt);
                    _mm256_store_ps(delta_buf + c0 + c * 8, dl);
                }
            }

            /* Pass 2: fused state update + output projection */
            for (int half = 0; half < 2; ++half) {
                int c0 = half * 64;
                __m256 d0 = _mm256_load_ps(delta_buf + c0 +  0);
                __m256 d1 = _mm256_load_ps(delta_buf + c0 +  8);
                __m256 d2 = _mm256_load_ps(delta_buf + c0 + 16);
                __m256 d3 = _mm256_load_ps(delta_buf + c0 + 24);
                __m256 d4 = _mm256_load_ps(delta_buf + c0 + 32);
                __m256 d5 = _mm256_load_ps(delta_buf + c0 + 40);
                __m256 d6 = _mm256_load_ps(delta_buf + c0 + 48);
                __m256 d7 = _mm256_load_ps(delta_buf + c0 + 56);

                __m256 o0 = _mm256_setzero_ps(), o1 = _mm256_setzero_ps();
                __m256 o2 = _mm256_setzero_ps(), o3 = _mm256_setzero_ps();
                __m256 o4 = _mm256_setzero_ps(), o5 = _mm256_setzero_ps();
                __m256 o6 = _mm256_setzero_ps(), o7 = _mm256_setzero_ps();

                for (int i = 0; i < D; ++i) {
                    __m256 vk = _mm256_set1_ps(k_buf[i]);
                    __m256 vq = _mm256_set1_ps(q_buf[i]);
                    float *row = Sh + i * D + c0;

                    __m256 s;
                    s = _mm256_fmadd_ps(vk, d0, _mm256_mul_ps(_mm256_loadu_ps(row +  0), vdec)); _mm256_storeu_ps(row +  0, s); o0 = _mm256_fmadd_ps(s, vq, o0);
                    s = _mm256_fmadd_ps(vk, d1, _mm256_mul_ps(_mm256_loadu_ps(row +  8), vdec)); _mm256_storeu_ps(row +  8, s); o1 = _mm256_fmadd_ps(s, vq, o1);
                    s = _mm256_fmadd_ps(vk, d2, _mm256_mul_ps(_mm256_loadu_ps(row + 16), vdec)); _mm256_storeu_ps(row + 16, s); o2 = _mm256_fmadd_ps(s, vq, o2);
                    s = _mm256_fmadd_ps(vk, d3, _mm256_mul_ps(_mm256_loadu_ps(row + 24), vdec)); _mm256_storeu_ps(row + 24, s); o3 = _mm256_fmadd_ps(s, vq, o3);
                    s = _mm256_fmadd_ps(vk, d4, _mm256_mul_ps(_mm256_loadu_ps(row + 32), vdec)); _mm256_storeu_ps(row + 32, s); o4 = _mm256_fmadd_ps(s, vq, o4);
                    s = _mm256_fmadd_ps(vk, d5, _mm256_mul_ps(_mm256_loadu_ps(row + 40), vdec)); _mm256_storeu_ps(row + 40, s); o5 = _mm256_fmadd_ps(s, vq, o5);
                    s = _mm256_fmadd_ps(vk, d6, _mm256_mul_ps(_mm256_loadu_ps(row + 48), vdec)); _mm256_storeu_ps(row + 48, s); o6 = _mm256_fmadd_ps(s, vq, o6);
                    s = _mm256_fmadd_ps(vk, d7, _mm256_mul_ps(_mm256_loadu_ps(row + 56), vdec)); _mm256_storeu_ps(row + 56, s); o7 = _mm256_fmadd_ps(s, vq, o7);
                }

                _mm256_store_ps(out_h + c0 +  0, o0);
                _mm256_store_ps(out_h + c0 +  8, o1);
                _mm256_store_ps(out_h + c0 + 16, o2);
                _mm256_store_ps(out_h + c0 + 24, o3);
                _mm256_store_ps(out_h + c0 + 32, o4);
                _mm256_store_ps(out_h + c0 + 40, o5);
                _mm256_store_ps(out_h + c0 + 48, o6);
                _mm256_store_ps(out_h + c0 + 56, o7);
            }

            /* RMSNormGated */
            __m256 ms = _mm256_setzero_ps();
            for (int j = 0; j < D; j += 8) {
                __m256 o = _mm256_load_ps(out_h + j);
                ms = _mm256_fmadd_ps(o, o, ms);
            }
            __m256 v_inv_r = _mm256_set1_ps(1.0f / sqrtf(hsum256_ps(ms) / (float)D + eps));
            for (int j = 0; j < D; j += 8) {
                __m256 o = _mm256_load_ps(out_h + j);
                __m256 w = _mm256_load_ps(nw + j);
                __m256 z = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(zh + j)));
                __m256 ez = exp256_ps_fast(_mm256_xor_ps(z, v_neg0));
                __m256 silu = _mm256_div_ps(z, _mm256_add_ps(v_one, ez));
                __m256 res = _mm256_mul_ps(_mm256_mul_ps(o, v_inv_r), _mm256_mul_ps(w, silu));
                _mm_storeu_si128((__m128i *)(of + j), _mm256_cvtps_ph(res, _MM_FROUND_TO_NEAREST_INT));
            }
        }
    }
}

/* ========================= 8. FullAttention CPU Fallback ========================= */

void vida_avx2_full_attn_step_f16(
    const uint16_t *q_proj_out_f16,
    const uint16_t *k_proj_out_f16,
    const uint16_t *v_proj_out_f16,
    const uint16_t *q_norm_w_f16,
    const uint16_t *k_norm_w_f16,
    uint16_t       *k_cache_f16,
    uint16_t       *v_cache_f16,
    uint16_t       *attn_out_f16,
    int pos,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int rotary_dim,
    float rope_theta,
    float rms_eps)
{
    const int half_rot = rotary_dim / 2;
    float cos_t[64], sin_t[64];
    for (int i = 0; i < half_rot; ++i) {
        float freq = powf(rope_theta, -2.0f * (float)i / (float)rotary_dim);
        float ang  = (float)pos * freq;
        cos_t[i] = cosf(ang);
        sin_t[i] = sinf(ang);
    }

    /* Prepare K and V into cache at slot pos */
    const size_t kv_stride = (size_t)num_kv_heads * head_dim;
    uint16_t *k_dst_pos = k_cache_f16 + (size_t)pos * kv_stride;
    uint16_t *v_dst_pos = v_cache_f16 + (size_t)pos * kv_stride;
    memcpy(v_dst_pos, v_proj_out_f16, kv_stride * sizeof(uint16_t));

    float tmp_k[256];
    for (int hk = 0; hk < num_kv_heads; ++hk) {
        vida_avx2_rmsnorm_zc_f16_to_f32(k_proj_out_f16 + hk * head_dim, k_norm_w_f16, tmp_k, head_dim, rms_eps);
        for (int i = 0; i < half_rot; ++i) {
            float x0 = tmp_k[i];
            float x1 = tmp_k[i + half_rot];
            tmp_k[i]            = x0 * cos_t[i] - x1 * sin_t[i];
            tmp_k[i + half_rot] = x1 * cos_t[i] + x0 * sin_t[i];
        }
        vida_avx2_f32_to_f16(tmp_k, k_dst_pos + hk * head_dim, head_dim);
    }

    /* Online FlashDecoding per query head h = 0..num_heads-1 */
    const float scale = 1.0f / sqrtf((float)head_dim);
    const int gqa_ratio = num_heads / num_kv_heads;
    float q_vec[256];
    float acc[256];

    for (int h = 0; h < num_heads; ++h) {
        const uint16_t *q_raw = q_proj_out_f16 + (size_t)h * (2 * head_dim);
        const uint16_t *g_raw = q_raw + head_dim;

        vida_avx2_rmsnorm_zc_f16_to_f32(q_raw, q_norm_w_f16, q_vec, head_dim, rms_eps);
        for (int i = 0; i < half_rot; ++i) {
            float x0 = q_vec[i];
            float x1 = q_vec[i + half_rot];
            q_vec[i]            = x0 * cos_t[i] - x1 * sin_t[i];
            q_vec[i + half_rot] = x1 * cos_t[i] + x0 * sin_t[i];
        }

        int hk = h / gqa_ratio;
        float m_prev = -1e30f;
        float l_prev = 0.0f;
        memset(acc, 0, (size_t)head_dim * sizeof(float));

        for (int t = 0; t <= pos; ++t) {
            const uint16_t *kt = k_cache_f16 + (size_t)t * kv_stride + hk * head_dim;
            const uint16_t *vt = v_cache_f16 + (size_t)t * kv_stride + hk * head_dim;

            __m256 dot_v = _mm256_setzero_ps();
            for (int d = 0; d < head_dim; d += 8) {
                __m256 q8 = _mm256_loadu_ps(q_vec + d);
                __m256 k8 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(kt + d)));
                dot_v = _mm256_fmadd_ps(q8, k8, dot_v);
            }
            float score = hsum256_ps(dot_v) * scale;
            float m_new = (score > m_prev) ? score : m_prev;
            float alpha = (l_prev > 0.0f) ? expf(m_prev - m_new) : 0.0f;
            float p_t   = expf(score - m_new);
            l_prev = l_prev * alpha + p_t;
            m_prev = m_new;

            __m256 va = _mm256_set1_ps(alpha);
            __m256 vp = _mm256_set1_ps(p_t);
            for (int d = 0; d < head_dim; d += 8) {
                __m256 a8 = _mm256_loadu_ps(acc + d);
                __m256 v8 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vt + d)));
                a8 = _mm256_fmadd_ps(v8, vp, _mm256_mul_ps(a8, va));
                _mm256_storeu_ps(acc + d, a8);
            }
        }

        float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
        uint16_t *out_h = attn_out_f16 + (size_t)h * head_dim;
        for (int d = 0; d < head_dim; ++d) {
            float g = vida_fp16_to_fp32(g_raw[d]);
            float sig = 1.0f / (1.0f + expf(-g));
            out_h[d] = vida_fp32_to_fp16(acc[d] * inv_l * sig);
        }
    }
}

/* ========================= 9. CPU Self-Check ========================= */

int vida_avx2_self_check(void) {
    /* 1) FWHT_256 involution check: H * (H * x) == x */
    const int K = 512, M = 16;
    uint16_t x_f16[512], x_rot_f16[512];
    float x_rot_f32[512], x_back_f32[512];
    for (int i = 0; i < K; ++i) {
        float v = sinf((float)i * 0.137f) * 1.5f;
        x_f16[i] = vida_fp32_to_fp16(v);
    }
    vida_avx2_fwht256_f16_to_f16(x_f16, x_rot_f16, K);
    vida_avx2_fwht256_f16_to_f32(x_rot_f16, x_back_f32, K);
    float max_fwht_err = 0.0f;
    for (int i = 0; i < K; ++i) {
        float err = fabsf(x_back_f32[i] - vida_fp16_to_fp32(x_f16[i]));
        if (err > max_fwht_err) max_fwht_err = err;
    }
    if (max_fwht_err > 5e-3f) {
        fprintf(stderr, "[cpu-check] FAIL: FWHT_256 involution err=%.6f\n", max_fwht_err);
        return 1;
    }

    /* 2) E2b std <-> interleaved-8 idempotency + GEMV parity */
    size_t nw = (size_t)M * (K / 32) * 3;
    uint32_t *w_std  = (uint32_t *)malloc(nw * sizeof(uint32_t));
    uint32_t *w_i8   = (uint32_t *)malloc(nw * sizeof(uint32_t));
    uint32_t *w_back = (uint32_t *)malloc(nw * sizeof(uint32_t));
    uint32_t *sel    = (uint32_t *)malloc((size_t)M * (K / 256) * sizeof(uint32_t));
    uint16_t *s1     = (uint16_t *)malloc((size_t)M * (K / 256) * sizeof(uint16_t));
    uint8_t  *lidx   = (uint8_t *)malloc(((size_t)M * (K / 256) + 1) / 2);

    uint32_t rng = 0x12345678u;
    for (size_t i = 0; i < nw; ++i) { rng = rng * 1664525u + 1013904223u; w_std[i] = rng; }
    for (int i = 0; i < M * (K / 256); ++i) {
        rng = rng * 1664525u + 1013904223u; sel[i] = rng;
        s1[i] = vida_fp32_to_fp16(0.05f + (float)(i & 7) * 0.01f);
    }
    for (size_t i = 0; i < ((size_t)M * (K / 256) + 1) / 2; ++i) lidx[i] = (uint8_t)(i & 0xFFu);

    vida_avx2_e2b_pack_interleaved8(w_std, w_i8, M, K);
    vida_avx2_e2b_unpack_interleaved8(w_i8, w_back, M, K);
    int bit_diff = memcmp(w_std, w_back, nw * sizeof(uint32_t));

    vida_avx2_fwht256_f16_to_f32(x_f16, x_rot_f32, K);
    float y_std[16], y_i8[16];
    vida_avx2_e2b_gemv_std_f32(x_rot_f32, w_std, sel, s1, lidx, y_std, M, K);
    vida_avx2_e2b_gemv_i8_f32(x_rot_f32, w_i8, sel, s1, lidx, y_i8, M, K);

    float max_e2b_err = 0.0f;
    for (int i = 0; i < M; ++i) {
        float err = fabsf(y_std[i] - y_i8[i]);
        if (err > max_e2b_err) max_e2b_err = err;
    }

    free(w_std); free(w_i8); free(w_back); free(sel); free(s1); free(lidx);

    if (bit_diff != 0 || max_e2b_err > 1e-4f) {
        fprintf(stderr, "[cpu-check] FAIL: E2b std vs i8 bit_diff=%d err=%.6f\n", bit_diff, max_e2b_err);
        return 2;
    }

    /* 3) RMSNorm zero-centered check */
    uint16_t w_norm[512], y_norm[512];
    for (int i = 0; i < K; ++i) w_norm[i] = vida_fp32_to_fp16(0.0f);
    vida_avx2_rmsnorm_zc_f16(x_f16, w_norm, y_norm, K, 1e-6f);
    double sum_sq = 0.0;
    for (int i = 0; i < K; ++i) {
        double v = vida_fp16_to_fp32(y_norm[i]);
        sum_sq += v * v;
    }
    double rms_out = sqrt(sum_sq / (double)K);
    if (fabs(rms_out - 1.0) > 1e-2) {
        fprintf(stderr, "[cpu-check] FAIL: RMSNorm output rms=%.6f\n", rms_out);
        return 3;
    }

    printf("[cpu-check] PASS: FWHT_256 err=%.6f | E2b std==i8 bit_diff=0 err=%.2e | RMSNorm rms=%.5f\n",
           max_fwht_err, max_e2b_err, rms_out);
    return 0;
}
