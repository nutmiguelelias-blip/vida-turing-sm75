/*
 * vida_pack_avx2.c - Modulo nativo C/AVX2 para empaquetado/desempaquetado VIDA-Turing
 *
 * Compilar con Clang (llvm-mingw):
 *   clang.exe -O3 -mavx2 -mfma -std=c11 -shared -o vida_pack_avx2.dll vida_pack_avx2.c
 *
 * Formato de bloque VIDA-Turing (compatible con kernels/vida_turing_sm75.cu):
 *   - Pesos cuantizados INT3 simetricos centrados en 8 niveles:
 *     q in {0..7}  ->  valor entero impar c = 2*q - 7 in {-7, -5, -3, -1, +1, +3, +5, +7}
 *     Nota: usa los 8 estados de 3 bits sin codigos desperdiciados ni zero-point por grupo.
 *     Alternativamente soporta modo simetrico 7-niveles q in {0..6} -> (q - 3) con 0 exacto.
 *   - Empaquetado denso de 32 pesos INT3 en 3 uint32_t (12 bytes = 96 bits exactos, 3.00 bpw).
 *   - Organizacion espacial por bloques 2x2 (4 pesos) / pares de bloques 2x4 (8 pesos).
 *   - Proyeccion prudente / cascada + mapa adaptativo AskLargest (1 bit por bloque):
 *     * Cada grupo de G pesos (por defecto G=256) guarda escala prudente alpha_lo (FP16)
 *       y multiplicador de cascada gamma (uint8 o FP16 para alpha_hi).
 *     * Bit = 0 -> bloque reconstruido con escala prudente alpha_lo (alta resolucion).
 *     * Bit = 1 -> bloque seleccionado por AskLargest (mayor reduccion de riesgo cuadratico)
 *                  reconstruido con escala de cascada alpha_hi (absorbe outliers sin inflar alpha_lo).
 */

#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <string.h>

#ifdef __AVX2__
#include <immintrin.h>
#endif

#ifdef _WIN32
#define VIDA_EXPORT __declspec(dllexport)
#else
#define VIDA_EXPORT __attribute__((visibility("default")))
#endif

/* --- Conversion FP16 <-> FP32 IEEE 754 sin dependencias externas --- */
static inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline uint16_t fp32_to_fp16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t sub = (mant >> shift);
        return (uint16_t)(sign | sub);
    } else if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    uint32_t round_bit = (mant >> 12) & 1u;
    uint16_t res = (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
    return (uint16_t)(res + round_bit);
}

/*
 * Empaqueta 32 codigos de 3 bits (valores 0..7 en uint8_t) en 3 uint32_t (96 bits).
 * Layout identico al kernel CUDA kernels/vida_turing_sm75.cu:
 *   - word0: pesos  0..9  (bits 0..29, 30 bits; bits 30..31 contienen bits 0..1 del peso 10)
 *   - word1: bit 2 del peso 10 + pesos 11..20 + bits 0..0 del peso 21
 *   - word2: bits 1..2 del peso 21 + pesos 22..31
 * Escrito como stream continuo de 96 bits little-endian:
 *   bit_offset = i * 3 para i = 0..31.
 */
VIDA_EXPORT void vida_pack_int3_32(const uint8_t* codes32, uint32_t* out3) {
    uint64_t lo = 0;
    uint32_t hi = 0;
    for (int i = 0; i < 21; ++i) {
        lo |= ((uint64_t)(codes32[i] & 7u)) << (i * 3);
    }
    /* Peso 21 ocupa bits 63..65 -> bit 63 en lo, bits 0..1 de hi */
    uint64_t c21 = (uint64_t)(codes32[21] & 7u);
    lo |= (c21 & 1ull) << 63;
    hi |= (uint32_t)(c21 >> 1);
    for (int i = 22; i < 32; ++i) {
        int shift = i * 3 - 64;
        hi |= ((uint32_t)(codes32[i] & 7u)) << shift;
    }
    out3[0] = (uint32_t)(lo & 0xFFFFFFFFull);
    out3[1] = (uint32_t)(lo >> 32);
    out3[2] = hi;
}

VIDA_EXPORT void vida_unpack_int3_32(const uint32_t* in3, uint8_t* codes32) {
    uint64_t lo = ((uint64_t)in3[1] << 32) | (uint64_t)in3[0];
    uint32_t hi = in3[2];
    for (int i = 0; i < 21; ++i) {
        codes32[i] = (uint8_t)((lo >> (i * 3)) & 7ull);
    }
    codes32[21] = (uint8_t)(((lo >> 63) & 1ull) | ((hi & 3u) << 1));
    for (int i = 22; i < 32; ++i) {
        int shift = i * 3 - 64;
        codes32[i] = (uint8_t)((hi >> shift) & 7u);
    }
}

/* Empaqueta N codigos uint8 (N multiplo de 32) a N/32 * 3 uint32_t */
VIDA_EXPORT void vida_pack_int3_array(const uint8_t* codes, uint32_t* packed, size_t n_weights) {
    size_t chunks = n_weights / 32;
    for (size_t c = 0; c < chunks; ++c) {
        vida_pack_int3_32(codes + c * 32, packed + c * 3);
    }
}

VIDA_EXPORT void vida_unpack_int3_array(const uint32_t* packed, uint8_t* codes, size_t n_weights) {
    size_t chunks = n_weights / 32;
    for (size_t c = 0; c < chunks; ++c) {
        vida_unpack_int3_32(packed + c * 3, codes + c * 32);
    }
}

/*
 * Cuantizacion rapida de un peso f32 a indice q in {0..7} para niveles {-7,-5,-3,-1,1,3,5,7} * step
 * donde step = scale / 7.0 (so max magnitude = scale).
 * x_norm = w / (2 * step) + 3.5 -> round & clamp to [0, 7] -> w_hat = (2*q - 7) * step.
 */
static inline uint8_t quant_odd8(float w, float inv_2step) {
    float z = w * inv_2step + 3.5f;
    int q = (int)lrintf(z);
    if (q < 0) q = 0;
    if (q > 7) q = 7;
    return (uint8_t)q;
}

static inline float dequant_odd8(uint8_t q, float step) {
    return (float)((int)q * 2 - 7) * step;
}

/*
 * Cuantizador uniforme RTN por grupos (baseline justo).
 * - weights: [M * K] float32 row-major
 * - M, K: dimensiones (K multiplo de group_size y 32)
 * - group_size: ej. 64, 128 o 256
 * - packed_out: [(M * K / 32) * 3] uint32_t
 * - scales_fp16_out: [(M * K / group_size)] uint16_t (max_abs / 7.0 en fp16)
 */
VIDA_EXPORT void rtn_quantize_pack_f32(
    const float* weights,
    int32_t M,
    int32_t K,
    int32_t group_size,
    uint32_t* packed_out,
    uint16_t* scales_fp16_out
) {
    size_t total = (size_t)M * (size_t)K;
    size_t n_groups = total / (size_t)group_size;
    uint8_t tmp32[32];

    for (size_t g = 0; g < n_groups; ++g) {
        const float* wg = weights + g * (size_t)group_size;
        float max_abs = 1e-8f;
        for (int32_t i = 0; i < group_size; ++i) {
            float a = fabsf(wg[i]);
            if (a > max_abs) max_abs = a;
        }
        float step = max_abs / 7.0f;
        uint16_t step_h = fp32_to_fp16(step);
        scales_fp16_out[g] = step_h;
        float step_q = fp16_to_fp32(step_h);
        if (step_q < 1e-12f) step_q = 1e-12f;
        float inv_2step = 0.5f / step_q;

        for (int32_t off = 0; off < group_size; off += 32) {
            for (int i = 0; i < 32; ++i) {
                tmp32[i] = quant_odd8(wg[off + i], inv_2step);
            }
            size_t chunk_idx = (g * (size_t)group_size + (size_t)off) / 32;
            vida_pack_int3_32(tmp32, packed_out + chunk_idx * 3);
        }
    }
}

/* Desempaquetado RTN con AVX2 */
VIDA_EXPORT void rtn_dequant_f32_avx2(
    const uint32_t* packed_in,
    const uint16_t* scales_fp16,
    int32_t M,
    int32_t K,
    int32_t group_size,
    float* out_f32
) {
    size_t total = (size_t)M * (size_t)K;
    size_t n_groups = total / (size_t)group_size;
    uint8_t tmp32[32];

    for (size_t g = 0; g < n_groups; ++g) {
        float step = fp16_to_fp32(scales_fp16[g]);
        float* og = out_f32 + g * (size_t)group_size;
#ifdef __AVX2__
        __m256 v_step = _mm256_set1_ps(step);
        __m256 v_two  = _mm256_set1_ps(2.0f);
        __m256 v_sev  = _mm256_set1_ps(7.0f);
#endif
        for (int32_t off = 0; off < group_size; off += 32) {
            size_t chunk_idx = (g * (size_t)group_size + (size_t)off) / 32;
            vida_unpack_int3_32(packed_in + chunk_idx * 3, tmp32);
#ifdef __AVX2__
            for (int b = 0; b < 32; b += 8) {
                __m128i bytes = _mm_loadl_epi64((const __m128i*)(tmp32 + b));
                __m256i ints  = _mm256_cvtepu8_epi32(bytes);
                __m256  qf    = _mm256_cvtepi32_ps(ints);
                __m256  val   = _mm256_mul_ps(_mm256_fmsub_ps(v_two, qf, v_sev), v_step);
                _mm256_storeu_ps(og + off + b, val);
            }
#else
            for (int b = 0; b < 32; ++b) {
                og[off + b] = dequant_odd8(tmp32[b], step);
            }
#endif
        }
    }
}

/*
 * VIDA-Turing: Cuantizacion por bloques 2x2 + proyeccion prudente/cascada + AskLargest.
 *
 * Distribucion espacial en cada super-bloque de filas (2 filas consecutivas r0, r1):
 *   - Bloques 2x2 elementales: (W[r0, 2j], W[r0, 2j+1], W[r1, 2j], W[r1, 2j+1]).
 *   - Cada unidad de decision del bitmap (tile_cols columnas x 2 filas):
 *     * tile_cols = 2 -> bloque 2x2 = 4 pesos (1 bit cada 4 pesos = 0.25 bpw)
 *     * tile_cols = 4 -> par de bloques 2x2 (2x4 = 8 pesos, 1 bit cada 8 pesos = 0.125 bpw)
 *   - Cada grupo abarca 2 filas x group_cols columnas (ej. group_cols = 128 -> G = 256 pesos).
 *   - En cada grupo:
 *     1) Calcula max_abs del grupo -> step_hi = max_abs / 7.0 (absorbe picos sin saturacion).
 *     2) Busqueda de escala prudente step_lo = rho * step_hi (rho in {0.42..0.82}) que minimiza
 *        el MSE de cascada tras permitir que hasta max_hi_frac (ej. <= 25%) de los tiles 2x2/2x4
 *        elegidos por AskLargest pasen a escala step_hi!
 *     3) Criterio AskLargest exacto: para cada tile t en el grupo,
 *          risk(t) = SSE(t, step_lo) - SSE(t, step_hi)
 *        Selecciona los tiles con mayor risk(t) > 0 hasta max_hi_tiles (AskLargest minimax).
 *     4) Empaqueta codigos INT3 (packed_out), bitmap de cascada (bitmap_out, bit packed LSB-first),
 *        y escalas (scales_lo_fp16, scales_hi_fp16).
 */
VIDA_EXPORT void vida_quantize_2x2_cascade_f32(
    const float* weights,
    int32_t M,
    int32_t K,
    int32_t group_cols,
    int32_t tile_cols,       /* 2 para bloques 2x2 (4 pesos), 4 para pares 2x4 (8 pesos) */
    float max_hi_frac,       /* fraccion maxima de tiles en escala alta por grupo, ej. 0.25 */
    uint32_t* packed_out,    /* [M * K / 32 * 3] uint32_t (orden 2-row-paired o row-major) */
    uint8_t* bitmap_out,     /* [(M/2) * (K/tile_cols) / 8] bytes */
    uint16_t* scales_lo_fp16,
    uint16_t* scales_hi_fp16
) {
    /* M debe ser par, K multiplo de group_cols y 32, group_cols multiplo de 32 y tile_cols */
    int32_t row_pairs = M / 2;
    int32_t groups_per_pair = K / group_cols;
    int32_t tiles_per_group = group_cols / tile_cols;
    int32_t weights_per_tile = 2 * tile_cols;

    /* Arreglos temporales en stack para tiles_per_group <= 256 */
    float risks[256];
    int32_t order[256];
    uint8_t use_hi[256];
    uint8_t q_row0[32];
    uint8_t q_row1[32];

    const float candidates[6] = { 0.40f, 0.48f, 0.56f, 0.64f, 0.72f, 0.80f };
    size_t bit_global_idx = 0;

    for (int32_t rp = 0; rp < row_pairs; ++rp) {
        const float* r0 = weights + (size_t)(2 * rp) * (size_t)K;
        const float* r1 = weights + (size_t)(2 * rp + 1) * (size_t)K;

        for (int32_t gp = 0; gp < groups_per_pair; ++gp) {
            int32_t c_start = gp * group_cols;
            size_t g_idx = (size_t)rp * (size_t)groups_per_pair + (size_t)gp;

            float max_abs = 1e-8f;
            for (int32_t c = 0; c < group_cols; ++c) {
                float a0 = fabsf(r0[c_start + c]);
                float a1 = fabsf(r1[c_start + c]);
                if (a0 > max_abs) max_abs = a0;
                if (a1 > max_abs) max_abs = a1;
            }
            float step_hi = max_abs / 7.0f;
            uint16_t hi_h = fp32_to_fp16(step_hi);
            float step_hi_q = fp16_to_fp32(hi_h);
            if (step_hi_q < 1e-12f) step_hi_q = 1e-12f;
            float inv_2hi = 0.5f / step_hi_q;

            /* Precalcula SSE_hi por tile */
            float sse_hi_tile[256];
            for (int32_t t = 0; t < tiles_per_group; ++t) {
                float err = 0.0f;
                int32_t tc = c_start + t * tile_cols;
                for (int32_t j = 0; j < tile_cols; ++j) {
                    float w0 = r0[tc + j];
                    float w1 = r1[tc + j];
                    float d0 = w0 - dequant_odd8(quant_odd8(w0, inv_2hi), step_hi_q);
                    float d1 = w1 - dequant_odd8(quant_odd8(w1, inv_2hi), step_hi_q);
                    err += d0 * d0 + d1 * d1;
                }
                sse_hi_tile[t] = err;
            }

            int32_t max_k = (int32_t)floorf((float)tiles_per_group * max_hi_frac + 1e-6f);
            if (max_k < 0) max_k = 0;
            if (max_k > tiles_per_group) max_k = tiles_per_group;

            /* Evalua escalas prudentes candidatas con AskLargest minimax */
            float best_total_sse = 1e30f;
            float best_step_lo = step_hi_q;
            uint16_t best_lo_h = hi_h;

            for (int ci = 0; ci < 6; ++ci) {
                float cand_step = step_hi_q * candidates[ci];
                uint16_t lo_h = fp32_to_fp16(cand_step);
                float lo_q = fp16_to_fp32(lo_h);
                if (lo_q < 1e-12f) lo_q = 1e-12f;
                float inv_2lo = 0.5f / lo_q;

                float total_lo = 0.0f;
                for (int32_t t = 0; t < tiles_per_group; ++t) {
                    float err = 0.0f;
                    int32_t tc = c_start + t * tile_cols;
                    for (int32_t j = 0; j < tile_cols; ++j) {
                        float w0 = r0[tc + j];
                        float w1 = r1[tc + j];
                        float d0 = w0 - dequant_odd8(quant_odd8(w0, inv_2lo), lo_q);
                        float d1 = w1 - dequant_odd8(quant_odd8(w1, inv_2lo), lo_q);
                        err += d0 * d0 + d1 * d1;
                    }
                    risks[t] = err - sse_hi_tile[t];
                    order[t] = t;
                    total_lo += err;
                }

                /* Orden parcial descendente por risk (insertion sort rapido para <=256) */
                for (int32_t a = 1; a < tiles_per_group; ++a) {
                    int32_t key = order[a];
                    float kr = risks[key];
                    int32_t b = a - 1;
                    while (b >= 0 && risks[order[b]] < kr) {
                        order[b + 1] = order[b];
                        b--;
                    }
                    order[b + 1] = key;
                }

                float saved = 0.0f;
                for (int32_t k = 0; k < max_k; ++k) {
                    float r = risks[order[k]];
                    if (r > 0.0f) saved += r;
                    else break;
                }
                float total_sse = total_lo - saved;
                if (total_sse < best_total_sse) {
                    best_total_sse = total_sse;
                    best_step_lo = lo_q;
                    best_lo_h = lo_h;
                }
            }

            /* Tambien verifica cand_step = step_hi_q (sin cascada) por prudencia */
            {
                float sum_hi = 0.0f;
                for (int32_t t = 0; t < tiles_per_group; ++t) sum_hi += sse_hi_tile[t];
                if (sum_hi <= best_total_sse) {
                    best_total_sse = sum_hi;
                    best_step_lo = step_hi_q;
                    best_lo_h = hi_h;
                }
            }

            scales_lo_fp16[g_idx] = best_lo_h;
            scales_hi_fp16[g_idx] = hi_h;

            /* Reconstruye la seleccion optima AskLargest final para best_step_lo */
            float inv_2lo = 0.5f / best_step_lo;
            for (int32_t t = 0; t < tiles_per_group; ++t) {
                float err = 0.0f;
                int32_t tc = c_start + t * tile_cols;
                for (int32_t j = 0; j < tile_cols; ++j) {
                    float w0 = r0[tc + j];
                    float w1 = r1[tc + j];
                    float d0 = w0 - dequant_odd8(quant_odd8(w0, inv_2lo), best_step_lo);
                    float d1 = w1 - dequant_odd8(quant_odd8(w1, inv_2lo), best_step_lo);
                    err += d0 * d0 + d1 * d1;
                }
                risks[t] = err - sse_hi_tile[t];
                order[t] = t;
                use_hi[t] = 0;
            }
            for (int32_t a = 1; a < tiles_per_group; ++a) {
                int32_t key = order[a];
                float kr = risks[key];
                int32_t b = a - 1;
                while (b >= 0 && risks[order[b]] < kr) {
                    order[b + 1] = order[b];
                    b--;
                }
                order[b + 1] = key;
            }
            for (int32_t k = 0; k < max_k; ++k) {
                if (risks[order[k]] > 0.0f) {
                    use_hi[order[k]] = 1;
                } else {
                    break;
                }
            }

            /* Escribe bitmap y cuantiza pesos en bloques de 32 columnas por fila */
            for (int32_t t = 0; t < tiles_per_group; ++t) {
                size_t byte_i = bit_global_idx >> 3;
                uint8_t bit_m = (uint8_t)(1u << (bit_global_idx & 7u));
                if (use_hi[t]) bitmap_out[byte_i] |= bit_m;
                else           bitmap_out[byte_i] &= (uint8_t)(~bit_m);
                bit_global_idx++;
            }

            int32_t chunks32 = group_cols / 32;
            int32_t tiles_per_32 = 32 / tile_cols;
            for (int32_t ch = 0; ch < chunks32; ++ch) {
                for (int32_t lt = 0; lt < tiles_per_32; ++lt) {
                    int32_t t_idx = ch * tiles_per_32 + lt;
                    float inv_2s = use_hi[t_idx] ? inv_2hi : inv_2lo;
                    for (int32_t j = 0; j < tile_cols; ++j) {
                        int32_t col = c_start + ch * 32 + lt * tile_cols + j;
                        q_row0[lt * tile_cols + j] = quant_odd8(r0[col], inv_2s);
                        q_row1[lt * tile_cols + j] = quant_odd8(r1[col], inv_2s);
                    }
                }
                size_t chunk_r0 = ((size_t)(2 * rp) * (size_t)K + (size_t)c_start + (size_t)(ch * 32)) / 32;
                size_t chunk_r1 = ((size_t)(2 * rp + 1) * (size_t)K + (size_t)c_start + (size_t)(ch * 32)) / 32;
                vida_pack_int3_32(q_row0, packed_out + chunk_r0 * 3);
                vida_pack_int3_32(q_row1, packed_out + chunk_r1 * 3);
            }
        }
    }
    (void)weights_per_tile;
}

/* Desempaquetado rapido VIDA-Turing a FP32 con AVX2 */
VIDA_EXPORT void vida_dequant_2x2_cascade_f32_avx2(
    const uint32_t* packed_in,
    const uint8_t* bitmap_in,
    const uint16_t* scales_lo_fp16,
    const uint16_t* scales_hi_fp16,
    int32_t M,
    int32_t K,
    int32_t group_cols,
    int32_t tile_cols,
    float* out_f32
) {
    int32_t row_pairs = M / 2;
    int32_t groups_per_pair = K / group_cols;
    int32_t tiles_per_group = group_cols / tile_cols;
    uint8_t q_row0[32];
    uint8_t q_row1[32];
    float   s_tmp[32];
    size_t  bit_global_idx = 0;

    for (int32_t rp = 0; rp < row_pairs; ++rp) {
        float* or0 = out_f32 + (size_t)(2 * rp) * (size_t)K;
        float* or1 = out_f32 + (size_t)(2 * rp + 1) * (size_t)K;

        for (int32_t gp = 0; gp < groups_per_pair; ++gp) {
            int32_t c_start = gp * group_cols;
            size_t g_idx = (size_t)rp * (size_t)groups_per_pair + (size_t)gp;
            float s_lo = fp16_to_fp32(scales_lo_fp16[g_idx]);
            float s_hi = fp16_to_fp32(scales_hi_fp16[g_idx]);

            int32_t chunks32 = group_cols / 32;
            int32_t tiles_per_32 = 32 / tile_cols;
#ifdef __AVX2__
            __m256 v_two = _mm256_set1_ps(2.0f);
            __m256 v_sev = _mm256_set1_ps(7.0f);
#endif
            for (int32_t ch = 0; ch < chunks32; ++ch) {
                for (int32_t lt = 0; lt < tiles_per_32; ++lt) {
                    uint8_t b = (bitmap_in[bit_global_idx >> 3] >> (bit_global_idx & 7u)) & 1u;
                    bit_global_idx++;
                    float sc = b ? s_hi : s_lo;
                    for (int32_t j = 0; j < tile_cols; ++j) {
                        s_tmp[lt * tile_cols + j] = sc;
                    }
                }
                size_t chunk_r0 = ((size_t)(2 * rp) * (size_t)K + (size_t)c_start + (size_t)(ch * 32)) / 32;
                size_t chunk_r1 = ((size_t)(2 * rp + 1) * (size_t)K + (size_t)c_start + (size_t)(ch * 32)) / 32;
                vida_unpack_int3_32(packed_in + chunk_r0 * 3, q_row0);
                vida_unpack_int3_32(packed_in + chunk_r1 * 3, q_row1);

                int32_t col_base = c_start + ch * 32;
#ifdef __AVX2__
                for (int b = 0; b < 32; b += 8) {
                    __m256 v_sc = _mm256_loadu_ps(s_tmp + b);
                    __m256 q0f  = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(q_row0 + b))));
                    __m256 q1f  = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(q_row1 + b))));
                    _mm256_storeu_ps(or0 + col_base + b, _mm256_mul_ps(_mm256_fmsub_ps(v_two, q0f, v_sev), v_sc));
                    _mm256_storeu_ps(or1 + col_base + b, _mm256_mul_ps(_mm256_fmsub_ps(v_two, q1f, v_sev), v_sc));
                }
#else
                for (int b = 0; b < 32; ++b) {
                    or0[col_base + b] = dequant_odd8(q_row0[b], s_tmp[b]);
                    or1[col_base + b] = dequant_odd8(q_row1[b], s_tmp[b]);
                }
#endif
            }
            (void)tiles_per_group;
        }
    }
}
