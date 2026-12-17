/*
 * vida_turing_v3_sm75.cu - Kernels CUDA v3 (arquitectura E2b ganadora de Protocolo Fe)
 * para NVIDIA Turing (GTX 1650, TU117, sm_75):
 *
 *   1. fwht_256_sm75:
 *      - Transformada rapida ortogonal Walsh-Hadamard por bloques de 256 (H_256, 1/16 exacta).
 *      - 100% en registros + __shfl_xor_sync (0 shared memory, 0 barreras, LDG.128/STG.128).
 *   2. vida_e2b_gemv_v3_sm75:
 *      - GEMV fusionado 1x256 (fila unica desacoplada), 16 tiles de 1x16 con selector fijo 2-bit,
 *        4 escalas geometricas/Bose calibradas (16 escaleras globales) y codebook LloydMax_Gauss
 *        de 8 niveles en registros sin saltos ni conflictos de banco (3.203125 bpw/grupo).
 *      - 4 warps/bloque (128 hilos), 2 filas por warp compartiendo la carga LDG.128 de X_rot.
 *   3. vida_e2b_unpack_to_half_sm75:
 *      - Desempaquetado rapido a __half para prefill (B > 4) con paridad bit-a-bit contra GEMV.
 */

#ifndef __CUDACC_RTC__
#include <cuda_runtime.h>
#include <stdint.h>
#else
typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long size_t;
#endif
#include <cuda_fp16.h>

/*
 * 16 escaleras globales de 4 niveles (1.0, r2, r3, r4), pre-redondeadas exactamente a IEEE-754 FP16:
 *   0..11 : 12 escaleras geometricas r_k = g^(k-1) con g en linspace(0.58, 0.88, 12)
 *   12..15: 4 escaleras de ley de potencia Bose r_k = k^(-a) con a in {0.45, 0.60, 0.80, 1.00}
 */
__constant__ float c_e2b_ladders[16][4] = {
    {1.0f, 0.580078125f, 0.33642578125f, 0.195068359375f},   // 0: g=0.5800
    {1.0f, 0.607421875f, 0.368896484375f, 0.2239990234375f}, // 1: g=0.6073
    {1.0f, 0.634765625f, 0.402587890625f, 0.25537109375f},   // 2: g=0.6345
    {1.0f, 0.662109375f, 0.43798828125f, 0.289794921875f},   // 3: g=0.6618
    {1.0f, 0.68896484375f, 0.474853515625f, 0.3271484375f},  // 4: g=0.6891
    {1.0f, 0.71630859375f, 0.51318359375f, 0.36767578125f},  // 5: g=0.7164
    {1.0f, 0.74365234375f, 0.55322265625f, 0.411376953125f}, // 6: g=0.7436
    {1.0f, 0.77099609375f, 0.59423828125f, 0.458251953125f}, // 7: g=0.7709
    {1.0f, 0.79833984375f, 0.63720703125f, 0.5087890625f},   // 8: g=0.7982
    {1.0f, 0.82568359375f, 0.681640625f, 0.5625f},           // 9: g=0.8255
    {1.0f, 0.8525390625f, 0.72705078125f, 0.6201171875f},    // 10: g=0.8527
    {1.0f, 0.8798828125f, 0.7744140625f, 0.681640625f},      // 11: g=0.8800
    {1.0f, 0.73193359375f, 0.60986328125f, 0.53564453125f},  // 12: Bose a=0.45
    {1.0f, 0.65966796875f, 0.51708984375f, 0.435302734375f}, // 13: Bose a=0.60
    {1.0f, 0.57421875f, 0.415283203125f, 0.329833984375f},   // 14: Bose a=0.80
    {1.0f, 0.5f, 0.333251953125f, 0.25f}                     // 15: Bose a=1.00 (1/m)
};

__device__ __forceinline__ float warp_reduce_sum_f32(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__constant__ float c_lloyd8_lut[8] = {
    -7.0f, -4.37109375f, -2.458984375f, -0.79736328125f,
    0.79736328125f, 2.458984375f, 4.37109375f, 7.0f
};

__device__ __forceinline__ float select_ladder_ratio(uint32_t tier, float r1, float r2, float r3) {
    float r01 = (tier & 1u) ? r1 : 1.0f;
    float r23 = (tier & 1u) ? r3 : r2;
    return (tier & 2u) ? r23 : r01;
}

/*
 * Lookup de 1 instruccion en registros del warp (SHFL.IDX):
 * Cada lane carga my_lut = c_lloyd8_lut[lane & 7] UNA sola vez antes del bucle.
 * __shfl_sync(0xFFFFFFFFu, my_lut, q3, 8) lee el nivel exacto en 1 ciclo sin shared mem ni ramas!
 */
__device__ __forceinline__ float dot8_lloyd8_shfl(
    uint32_t bits24,
    float my_lut,
    float x0, float x1, float x2, float x3,
    float x4, float x5, float x6, float x7
) {
    float d = 0.0f;
    d = fmaf(x0, __shfl_sync(0xFFFFFFFFu, my_lut, (int)(bits24 & 7u), 8), d);
    d = fmaf(x1, __shfl_sync(0xFFFFFFFFu, my_lut, (int)((bits24 >> 3) & 7u), 8), d);
    d = fmaf(x2, __shfl_sync(0xFFFFFFFFu, my_lut, (int)((bits24 >> 6) & 7u), 8), d);
    d = fmaf(x3, __shfl_sync(0xFFFFFFFFu, my_lut, (int)((bits24 >> 9) & 7u), 8), d);
    d = fmaf(x4, __shfl_sync(0xFFFFFFFFu, my_lut, (int)((bits24 >> 12) & 7u), 8), d);
    d = fmaf(x5, __shfl_sync(0xFFFFFFFFu, my_lut, (int)((bits24 >> 15) & 7u), 8), d);
    d = fmaf(x6, __shfl_sync(0xFFFFFFFFu, my_lut, (int)((bits24 >> 18) & 7u), 8), d);
    d = fmaf(x7, __shfl_sync(0xFFFFFFFFu, my_lut, (int)((bits24 >> 21) & 7u), 8), d);
    return d;
}

/*
 * Kernel 1: FWHT_256 ortonormal exacta en registros + warp shuffles (0 shared mem, 0 barreras).
 *   X, Y: [N_rows, K] __half (K multiplo de 256; permite in-place X == Y)
 *   Grid:  (((K / 256) + 3) / 4, N_rows, 1)
 *   Block: (128, 1, 1)  [4 warps -> 4 bloques de 256 elementos por bloque CUDA]
 */
extern "C" __global__ void fwht_256_sm75(
    const __half* __restrict__ X,
    __half*       __restrict__ Y,
    int N_rows,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int blk256  = blockIdx.x * 4 + warp_id;
    int row     = blockIdx.y;
    int n_blks  = K >> 8;

    if (row >= N_rows || blk256 >= n_blks) return;

    size_t offset = (size_t)row * K + (blk256 << 8) + (lane << 3);
    uint4 raw = __ldg(reinterpret_cast<const uint4*>(X + offset));
    __half2 h0 = *reinterpret_cast<const __half2*>(&raw.x);
    __half2 h1 = *reinterpret_cast<const __half2*>(&raw.y);
    __half2 h2 = *reinterpret_cast<const __half2*>(&raw.z);
    __half2 h3 = *reinterpret_cast<const __half2*>(&raw.w);

    float v[8];
    v[0] = __low2float(h0); v[1] = __high2float(h0);
    v[2] = __low2float(h1); v[3] = __high2float(h1);
    v[4] = __low2float(h2); v[5] = __high2float(h2);
    v[6] = __low2float(h3); v[7] = __high2float(h3);

    // Etapa 0 (stride 1, en registros)
    float a, b;
    a = v[0]; b = v[1]; v[0] = a + b; v[1] = a - b;
    a = v[2]; b = v[3]; v[2] = a + b; v[3] = a - b;
    a = v[4]; b = v[5]; v[4] = a + b; v[5] = a - b;
    a = v[6]; b = v[7]; v[6] = a + b; v[7] = a - b;

    // Etapa 1 (stride 2, en registros)
    a = v[0]; b = v[2]; v[0] = a + b; v[2] = a - b;
    a = v[1]; b = v[3]; v[1] = a + b; v[3] = a - b;
    a = v[4]; b = v[6]; v[4] = a + b; v[6] = a - b;
    a = v[5]; b = v[7]; v[5] = a + b; v[7] = a - b;

    // Etapa 2 (stride 4, en registros)
    a = v[0]; b = v[4]; v[0] = a + b; v[4] = a - b;
    a = v[1]; b = v[5]; v[1] = a + b; v[5] = a - b;
    a = v[2]; b = v[6]; v[2] = a + b; v[6] = a - b;
    a = v[3]; b = v[7]; v[3] = a + b; v[7] = a - b;

    // Etapas 3..7 (strides 8, 16, 32, 64, 128 via warp shuffle XOR)
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        int is_hi = (lane & mask);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float other = __shfl_xor_sync(0xFFFFFFFFu, v[i], mask);
            v[i] = is_hi ? (other - v[i]) : (v[i] + other);
        }
    }

    // Normalizacion exacta 1/sqrt(256) = 0.0625f y escritura vectorizada STG.128
    const float inv16 = 0.0625f;
    __half2 o0 = __floats2half2_rn(v[0] * inv16, v[1] * inv16);
    __half2 o1 = __floats2half2_rn(v[2] * inv16, v[3] * inv16);
    __half2 o2 = __floats2half2_rn(v[4] * inv16, v[5] * inv16);
    __half2 o3 = __floats2half2_rn(v[6] * inv16, v[7] * inv16);

    uint4 out_raw;
    out_raw.x = *reinterpret_cast<const uint32_t*>(&o0);
    out_raw.y = *reinterpret_cast<const uint32_t*>(&o1);
    out_raw.z = *reinterpret_cast<const uint32_t*>(&o2);
    out_raw.w = *reinterpret_cast<const uint32_t*>(&o3);
    *reinterpret_cast<uint4*>(Y + offset) = out_raw;
}

/*
 * Kernel 2: VIDA-Turing v3 E2b GEMV coalesced (1x256 fila unica, 1x16 tiles, 4 escalas + LloydMax_Gauss)
 *   - packed_w:          [M, K/32 * 3] uint32_t (96 B por grupo de 256 pesos, igual a v2)
 *   - tile_sel:          [M * (K/256)] uint32_t (16 tiles x 2 bits = 32 bits/grupo)
 *   - scales_s1:         [M * (K/256)] __half   (escala tope s1 de cada grupo 1x256)
 *   - ladder_idx_packed: [(M * (K/256) + 1) / 2] uint8_t (4 bits por grupo, nibble bajo = par)
 *   - X_rot:             [B, K] __half (ya transformado con fwht_256_sm75!)
 *   - Y:                 [B, M] __half
 * Grid:  (((M + 1) / 2 + 3) / 4, B, 1)
 * Block: (128, 1, 1)  [4 warps -> 8 filas por bloque; cada warp comparte X_rot entre 2 filas independientes]
 */
extern "C" __global__ void vida_e2b_gemv_v3_sm75(
    const uint32_t* __restrict__ packed_w,
    const uint32_t* __restrict__ tile_sel,
    const __half*   __restrict__ scales_s1,
    const uint8_t*  __restrict__ ladder_idx_packed,
    const __half*   __restrict__ X_rot,
    __half*         __restrict__ Y,
    int M,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int rp      = blockIdx.x * 4 + warp_id;
    int b       = blockIdx.y;

    int row0 = rp * 2;
    if (row0 >= M) return;
    int row1 = row0 + 1;
    bool has_r1 = (row1 < M);

    int chunks_per_row = K >> 5;
    int groups_per_row = K >> 8;

    const uint32_t* w_r0 = packed_w + (size_t)row0 * chunks_per_row * 3;
    const uint32_t* w_r1 = packed_w + (size_t)(has_r1 ? row1 : row0) * chunks_per_row * 3;
    const __half*   x_b  = X_rot + (size_t)b * K;

    int ch   = lane >> 2;         // 0..7 chunk dentro del grupo de 256
    int sub8 = lane & 3;          // 0..3 bloque de 8 pesos dentro del chunk de 32
    int tile_shift = (lane >> 1) * 2; // tile 0..15 (16 pesos = 2 lanes consecutivos)
    float my_lut = c_lloyd8_lut[lane & 7];

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int gp = 0; gp < groups_per_row; ++gp) {
        // Carga LDG.128 compartida de X_rot (8 halfs = 16 B)
        int col0 = (gp << 8) + (lane << 3);
        uint4 x_raw = __ldg(reinterpret_cast<const uint4*>(x_b + col0));
        __half2 h0 = *reinterpret_cast<const __half2*>(&x_raw.x);
        __half2 h1 = *reinterpret_cast<const __half2*>(&x_raw.y);
        __half2 h2 = *reinterpret_cast<const __half2*>(&x_raw.z);
        __half2 h3 = *reinterpret_cast<const __half2*>(&x_raw.w);

        float x0 = __low2float(h0), x1 = __high2float(h0);
        float x2 = __low2float(h1), x3 = __high2float(h1);
        float x4 = __low2float(h2), x5 = __high2float(h2);
        float x6 = __low2float(h3), x7 = __high2float(h3);

        // Metadatos independientes de row0 (broadcast uniforme dentro del warp!)
        size_t g0 = (size_t)row0 * groups_per_row + gp;
        float s1_0 = __half2float(__ldg(scales_s1 + g0));
        uint32_t sel0 = __ldg(tile_sel + g0);
        uint32_t lidx0 = ((uint32_t)__ldg(ladder_idx_packed + (g0 >> 1)) >> ((g0 & 1u) << 2)) & 15u;
        uint32_t tier0 = (sel0 >> tile_shift) & 3u;
        float sc0 = s1_0 * select_ladder_ratio(
            tier0, c_e2b_ladders[lidx0][1], c_e2b_ladders[lidx0][2], c_e2b_ladders[lidx0][3]
        );

        // Carga coalesced de 96 B/grupo de row0 y row1
        int chunk_idx = (gp << 3) + ch;
        const uint32_t* cw0 = w_r0 + chunk_idx * 3;
        const uint32_t* cw1 = w_r1 + chunk_idx * 3;

        uint32_t v0, v1;
        if (sub8 == 0) {
            v0 = __ldg(cw0 + 0);
            v1 = __ldg(cw1 + 0);
        } else if (sub8 == 1) {
            v0 = (__ldg(cw0 + 0) >> 24) | (__ldg(cw0 + 1) << 8);
            v1 = (__ldg(cw1 + 0) >> 24) | (__ldg(cw1 + 1) << 8);
        } else if (sub8 == 2) {
            v0 = (__ldg(cw0 + 1) >> 16) | (__ldg(cw0 + 2) << 16);
            v1 = (__ldg(cw1 + 1) >> 16) | (__ldg(cw1 + 2) << 16);
        } else {
            v0 = __ldg(cw0 + 2) >> 8;
            v1 = __ldg(cw1 + 2) >> 8;
        }

        acc0 = fmaf(dot8_lloyd8_shfl(v0, my_lut, x0, x1, x2, x3, x4, x5, x6, x7), sc0, acc0);

        if (has_r1) {
            size_t g1 = (size_t)row1 * groups_per_row + gp;
            float s1_1 = __half2float(__ldg(scales_s1 + g1));
            uint32_t sel1 = __ldg(tile_sel + g1);
            uint32_t lidx1 = ((uint32_t)__ldg(ladder_idx_packed + (g1 >> 1)) >> ((g1 & 1u) << 2)) & 15u;
            uint32_t tier1 = (sel1 >> tile_shift) & 3u;
            float sc1 = s1_1 * select_ladder_ratio(
                tier1, c_e2b_ladders[lidx1][1], c_e2b_ladders[lidx1][2], c_e2b_ladders[lidx1][3]
            );
            acc1 = fmaf(dot8_lloyd8_shfl(v1, my_lut, x0, x1, x2, x3, x4, x5, x6, x7), sc1, acc1);
        }
    }

    acc0 = warp_reduce_sum_f32(acc0);
    if (has_r1) acc1 = warp_reduce_sum_f32(acc1);

    if (lane == 0) {
        Y[(size_t)b * M + row0] = __float2half(acc0);
        if (has_r1) {
            Y[(size_t)b * M + row1] = __float2half(acc1);
        }
    }
}

/*
 * Kernel 3: Desempaquetado rapido E2b -> W_rot_hat [M, K] __half para prefill (B > 4).
 *   Grid:  (K / 256, (M + 3) / 4, 1)
 *   Block: (128, 1, 1)  [4 warps -> 4 filas x 256 columnas por bloque]
 */
extern "C" __global__ void vida_e2b_unpack_to_half_sm75(
    const uint32_t* __restrict__ packed_w,
    const uint32_t* __restrict__ tile_sel,
    const __half*   __restrict__ scales_s1,
    const uint8_t*  __restrict__ ladder_idx_packed,
    __half*         __restrict__ W_out,
    int M,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int gp      = blockIdx.x;
    int row     = blockIdx.y * 4 + warp_id;
    int groups_per_row = K >> 8;

    if (row >= M || gp >= groups_per_row) return;

    int chunks_per_row = K >> 5;
    int ch   = lane >> 2;
    int sub8 = lane & 3;
    int tile_shift = (lane >> 1) * 2;

    size_t g_idx = (size_t)row * groups_per_row + gp;
    float s1 = __half2float(__ldg(scales_s1 + g_idx));
    uint32_t sel = __ldg(tile_sel + g_idx);
    uint32_t lidx = ((uint32_t)__ldg(ladder_idx_packed + (g_idx >> 1)) >> ((g_idx & 1u) << 2)) & 15u;
    uint32_t tier = (sel >> tile_shift) & 3u;
    float sc = s1 * select_ladder_ratio(
        tier, c_e2b_ladders[lidx][1], c_e2b_ladders[lidx][2], c_e2b_ladders[lidx][3]
    );

    int chunk_idx = (gp << 3) + ch;
    const uint32_t* cw = packed_w + (size_t)row * chunks_per_row * 3 + chunk_idx * 3;

    uint32_t v;
    if (sub8 == 0) {
        v = __ldg(cw + 0);
    } else if (sub8 == 1) {
        v = (__ldg(cw + 0) >> 24) | (__ldg(cw + 1) << 8);
    } else if (sub8 == 2) {
        v = (__ldg(cw + 1) >> 16) | (__ldg(cw + 2) << 16);
    } else {
        v = __ldg(cw + 2) >> 8;
    }

    float my_lut = c_lloyd8_lut[lane & 7];
    __half2 o0 = __floats2half2_rn(__shfl_sync(0xFFFFFFFFu, my_lut, (int)(v & 7u), 8) * sc,         __shfl_sync(0xFFFFFFFFu, my_lut, (int)((v >> 3) & 7u), 8) * sc);
    __half2 o1 = __floats2half2_rn(__shfl_sync(0xFFFFFFFFu, my_lut, (int)((v >> 6) & 7u), 8) * sc,  __shfl_sync(0xFFFFFFFFu, my_lut, (int)((v >> 9) & 7u), 8) * sc);
    __half2 o2 = __floats2half2_rn(__shfl_sync(0xFFFFFFFFu, my_lut, (int)((v >> 12) & 7u), 8) * sc, __shfl_sync(0xFFFFFFFFu, my_lut, (int)((v >> 15) & 7u), 8) * sc);
    __half2 o3 = __floats2half2_rn(__shfl_sync(0xFFFFFFFFu, my_lut, (int)((v >> 18) & 7u), 8) * sc, __shfl_sync(0xFFFFFFFFu, my_lut, (int)((v >> 21) & 7u), 8) * sc);

    uint4 out_raw;
    out_raw.x = *reinterpret_cast<const uint32_t*>(&o0);
    out_raw.y = *reinterpret_cast<const uint32_t*>(&o1);
    out_raw.z = *reinterpret_cast<const uint32_t*>(&o2);
    out_raw.w = *reinterpret_cast<const uint32_t*>(&o3);

    size_t col0 = (size_t)row * K + (gp << 8) + (lane << 3);
    *reinterpret_cast<uint4*>(W_out + col0) = out_raw;
}
