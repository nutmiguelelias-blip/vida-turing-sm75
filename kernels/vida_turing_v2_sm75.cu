/*
 * vida_turing_v2_sm75.cu - Kernels CUDA optimizados v2 para NVIDIA Turing (GTX 1650, TU117, sm_75)
 *
 * Incluye 6 kernels fusionados de alto ancho de banda (0 spills, 100% coalesced):
 *   1. vida_gemv_v2_sm75:
 *      - 4 warps/bloque (128 hilos -> 100% ocupacion TU117), 8 filas/bloque.
 *      - Cada warp lee 1 grupo completo de 256 pesos (8 chunks = 96 B contiguos por fila)
 *        en transacciones coalesced + LDG.128 (uint4) para X (__half x 8).
 *      - Desempaquetado INT3 sin saltos ni divisiones (ventana de 24 bits en 1 uint32_t).
 *      - Acumulacion FP32 nativa con escalado prudente/cascada sin roundtrip __half2.
 *   2. vida_int4_gemv_v2_sm75:
 *      - Kernel fusionado INT4 simetrico impar {-15,-13,...,-1,+1,...,+15} (4.25 bpw, g=64)
 *        para embed_tokens / lm_head (248,320 vocabulario): 128 B exactos coalesced/warp.
 *   3. qwen35_rmsnorm_sm75:
 *      - RMSNorm zero-centered (1.0 + w) fusionado en 1 bloque (256 hilos + warp shuffle).
 *   4. qwen35_silu_mul_sm75:
 *      - SiLU(gate) * up fusionado en 1 kernel.
 *   5. qwen35_conv1d_silu_update_sm75:
 *      - Actualizacion in-place de conv_state + conv1d depthwise (k=4) + SiLU para decode B=1.
 *   6. qwen35_gated_delta_norm_decode_sm75:
 *      - Paso recurrente completo de Qwen3.5 GatedDeltaNet (L2-norm Q/K + decay exp(g) +
 *        beta sigmoid + actualizacion coalesced S[128,128] + lectura out + RMSNormGated)
 *        fusionado en 1 solo kernel CUDA (32 bloques x 128 hilos).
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

__device__ __forceinline__ float warp_reduce_sum_f32(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float dot4_int3_odd(uint32_t bits12, float x0, float x1, float x2, float x3) {
    float d = 0.0f;
    d = fmaf(x0, (float)(((int)(bits12 & 7u)) * 2 - 7), d);
    d = fmaf(x1, (float)(((int)((bits12 >> 3) & 7u)) * 2 - 7), d);
    d = fmaf(x2, (float)(((int)((bits12 >> 6) & 7u)) * 2 - 7), d);
    d = fmaf(x3, (float)(((int)((bits12 >> 9) & 7u)) * 2 - 7), d);
    return d;
}

/*
 * Kernel 1: VIDA-Turing v2 Coalesced GEMV (group_cols=256, tile_cols=4, B>=1, M par, K%256==0)
 * Grid:  ((M/2 + 3) / 4, B, 1)
 * Block: (128, 1, 1)  [4 warps -> 4 pares de filas = 8 filas por bloque]
 */
extern "C" __global__ void vida_gemv_v2_sm75(
    const uint32_t* __restrict__ packed_w,   // [M, K/32 * 3]
    const uint8_t*  __restrict__ bitmap,     // [(M/2) * (K/4) / 8]
    const __half*   __restrict__ scales_lo,  // [(M/2) * (K/256)]
    const __half*   __restrict__ scales_hi,  // [(M/2) * (K/256)]
    const __half*   __restrict__ X,          // [B, K]
    __half*         __restrict__ Y,          // [B, M]
    int M,
    int K
) {
    int warp_id = threadIdx.x >> 5;  // 0..3
    int lane    = threadIdx.x & 31;  // 0..31
    int rp      = blockIdx.x * 4 + warp_id;
    int b       = blockIdx.y;

    if (rp * 2 >= M) return;

    int row0 = rp * 2;
    int row1 = row0 + 1;
    int chunks_per_row  = K >> 5;
    int groups_per_pair = K >> 8;  // K / 256

    const uint32_t* w_r0 = packed_w + (size_t)row0 * chunks_per_row * 3;
    const uint32_t* w_r1 = packed_w + (size_t)row1 * chunks_per_row * 3;
    const __half*   x_b  = X + (size_t)b * K;

    int ch   = lane >> 2;  // 0..7 (chunk dentro del grupo de 256)
    int sub8 = lane & 3;   // 0..3 (bloque de 8 pesos dentro del chunk de 32)
    int bm_bit_shift = sub8 * 2;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int gp = 0; gp < groups_per_pair; ++gp) {
        size_t g_idx = (size_t)rp * groups_per_pair + gp;
        float s_lo = __half2float(__ldg(scales_lo + g_idx));
        float s_hi = __half2float(__ldg(scales_hi + g_idx));

        // 1 byte del bitmap cubre los 8 tiles de 1 chunk (ch=0..7)
        uint8_t bm_byte = __ldg(bitmap + g_idx * 8 + ch);
        uint32_t is_hi_a = (bm_byte >> bm_bit_shift) & 1u;
        uint32_t is_hi_b = (bm_byte >> (bm_bit_shift + 1)) & 1u;
        float sc_a = is_hi_a ? s_hi : s_lo;
        float sc_b = is_hi_b ? s_hi : s_lo;

        // Carga vectorizada LDG.128 de 8 activaciones __half (16 bytes)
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

        // Carga coalesced de los 8 chunks (96 B contiguos) de row0 y row1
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

        float d0_a = dot4_int3_odd(v0, x0, x1, x2, x3);
        float d0_b = dot4_int3_odd(v0 >> 12, x4, x5, x6, x7);
        acc0 = fmaf(d0_a, sc_a, acc0);
        acc0 = fmaf(d0_b, sc_b, acc0);

        float d1_a = dot4_int3_odd(v1, x0, x1, x2, x3);
        float d1_b = dot4_int3_odd(v1 >> 12, x4, x5, x6, x7);
        acc1 = fmaf(d1_a, sc_a, acc1);
        acc1 = fmaf(d1_b, sc_b, acc1);
    }

    acc0 = warp_reduce_sum_f32(acc0);
    acc1 = warp_reduce_sum_f32(acc1);

    if (lane == 0) {
        Y[(size_t)b * M + row0] = __float2half(acc0);
        if (row1 < M) {
            Y[(size_t)b * M + row1] = __float2half(acc1);
        }
    }
}

/*
 * Kernel 2: VIDA-Turing INT4 Coalesced GEMV (4.25 bpw, g=64, 16 niveles impares {-15..+15})
 * Disenado para embed_tokens / lm_head [248320, 2560]: 128 B exactos coalesced por warp!
 *   - packed_i4: [M, K/8] uint32_t (8 nibbles de 4 bits por uint32_t, LSB first)
 *   - scales:    [M, K/64] __half (step = max_abs / 15.0)
 * Grid:  ((M + 3) / 4, B, 1)
 * Block: (128, 1, 1)  [4 warps -> 4 filas por bloque]
 */
extern "C" __global__ void vida_int4_gemv_v2_sm75(
    const uint32_t* __restrict__ packed_i4,  // [M, K/8]
    const __half*   __restrict__ scales,     // [M, K/64]
    const __half*   __restrict__ X,          // [B, K]
    __half*         __restrict__ Y,          // [B, M]
    int M,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * 4 + warp_id;
    int b       = blockIdx.y;

    if (row >= M) return;

    int words_per_row  = K >> 3;  // K / 8
    int groups_per_row = K >> 6;  // K / 64
    const uint32_t* w_row = packed_i4 + (size_t)row * words_per_row;
    const __half*   s_row = scales + (size_t)row * groups_per_row;
    const __half*   x_b   = X + (size_t)b * K;

    float acc = 0.0f;
    // Cada paso procesa 256 columnas (32 hilos x 8 pesos = 128 B exactos de pesos coalesced)
    for (int col_base = 0; col_base < K; col_base += 256) {
        int col0 = col_base + (lane << 3);
        uint32_t w8 = __ldg(w_row + (col0 >> 3));
        float sc = __half2float(__ldg(s_row + (col0 >> 6)));

        uint4 x_raw = __ldg(reinterpret_cast<const uint4*>(x_b + col0));
        __half2 h0 = *reinterpret_cast<const __half2*>(&x_raw.x);
        __half2 h1 = *reinterpret_cast<const __half2*>(&x_raw.y);
        __half2 h2 = *reinterpret_cast<const __half2*>(&x_raw.z);
        __half2 h3 = *reinterpret_cast<const __half2*>(&x_raw.w);

        float d = 0.0f;
        d = fmaf(__low2float(h0),  (float)(((int)(w8 & 15u)) * 2 - 15), d);
        d = fmaf(__high2float(h0), (float)(((int)((w8 >> 4) & 15u)) * 2 - 15), d);
        d = fmaf(__low2float(h1),  (float)(((int)((w8 >> 8) & 15u)) * 2 - 15), d);
        d = fmaf(__high2float(h1), (float)(((int)((w8 >> 12) & 15u)) * 2 - 15), d);
        d = fmaf(__low2float(h2),  (float)(((int)((w8 >> 16) & 15u)) * 2 - 15), d);
        d = fmaf(__high2float(h2), (float)(((int)((w8 >> 20) & 15u)) * 2 - 15), d);
        d = fmaf(__low2float(h3),  (float)(((int)((w8 >> 24) & 15u)) * 2 - 15), d);
        d = fmaf(__high2float(h3), (float)(((int)((w8 >> 28) & 15u)) * 2 - 15), d);

        acc = fmaf(d, sc, acc);
    }

    acc = warp_reduce_sum_f32(acc);
    if (lane == 0) {
        Y[(size_t)b * M + row] = __float2half(acc);
    }
}

/*
 * Kernel 3: Qwen3_5RMSNorm zero-centered fusionado: out = (x / rms(x)) * (1.0 + w)
 * Grid:  (N_tokens, 1, 1)
 * Block: (256, 1, 1)
 */
extern "C" __global__ void qwen35_rmsnorm_sm75(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    __half*       __restrict__ Y,
    int H,
    float eps
) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    const __half* x_row = X + (size_t)tok * H;
    __half*       y_row = Y + (size_t)tok * H;

    float sum_sq = 0.0f;
    for (int i = tid; i < H; i += blockDim.x) {
        float v = __half2float(__ldg(x_row + i));
        sum_sq = fmaf(v, v, sum_sq);
    }

    __shared__ float warp_sums[8];
    int lane = tid & 31;
    int wid  = tid >> 5;
    sum_sq = warp_reduce_sum_f32(sum_sq);
    if (lane == 0) warp_sums[wid] = sum_sq;
    __syncthreads();

    float total = 0.0f;
    if (wid == 0) {
        total = (lane < 8) ? warp_sums[lane] : 0.0f;
        total = warp_reduce_sum_f32(total);
        if (lane == 0) warp_sums[0] = rsqrtf(total / (float)H + eps);
    }
    __syncthreads();
    float inv_rms = warp_sums[0];

    for (int i = tid; i < H; i += blockDim.x) {
        float v = __half2float(__ldg(x_row + i));
        float w = 1.0f + __half2float(__ldg(W + i));
        y_row[i] = __float2half(v * inv_rms * w);
    }
}

/*
 * Kernel 4: SiLU(gate) * up fusionado en __half (calculo en FP32 estable)
 * Grid:  ((N + 255) / 256, 1, 1)
 * Block: (256, 1, 1)
 */
extern "C" __global__ void qwen35_silu_mul_sm75(
    const __half* __restrict__ gate,
    const __half* __restrict__ up,
    __half*       __restrict__ out,
    int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float g = __half2float(__ldg(gate + idx));
    float u = __half2float(__ldg(up + idx));
    float silu_g = g / (1.0f + expf(-g));
    out[idx] = __float2half(silu_g * u);
}

/*
 * Kernel 5: causal_conv1d_update (k=4, activation=silu) in-place para decode B=1.
 *   - x_in:       [C] __half (token actual)
 *   - conv_state: [C, state_len] __half (actualizado in-place; state_len tipicamente 4 o 3)
 *   - weight:     [C, 4] __half (squeeze(1) de conv1d.weight)
 *   - out:        [C] __half
 * Grid:  ((C + 255) / 256, 1, 1)
 * Block: (256, 1, 1)
 */
extern "C" __global__ void qwen35_conv1d_silu_update_sm75(
    const __half* __restrict__ x_in,
    __half*       __restrict__ conv_state,
    const __half* __restrict__ weight,
    __half*       __restrict__ out,
    int C,
    int state_len
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    __half* st = conv_state + (size_t)c * state_len;
    const __half* wt = weight + (size_t)c * 4;
    __half x_cur = x_in[c];

    // Desplazar conv_state a la izquierda 1 posicion e insertar x_cur al final.
    // Ventana de 4 taps: ultimos 3 elementos previos + x_cur.
    float t0, t1, t2, t3;
    if (state_len == 4) {
        __half s1 = st[1], s2 = st[2], s3 = st[3];
        st[0] = s1; st[1] = s2; st[2] = s3; st[3] = x_cur;
        t0 = __half2float(s1);
        t1 = __half2float(s2);
        t2 = __half2float(s3);
        t3 = __half2float(x_cur);
    } else {
        // Caso generico state_len == 3
        __half s0 = st[0], s1 = st[1], s2 = st[2];
        st[0] = s1; st[1] = s2; st[2] = x_cur;
        t0 = __half2float(s0);
        t1 = __half2float(s1);
        t2 = __half2float(s2);
        t3 = __half2float(x_cur);
    }

    float acc = 0.0f;
    acc = fmaf(t0, __half2float(wt[0]), acc);
    acc = fmaf(t1, __half2float(wt[1]), acc);
    acc = fmaf(t2, __half2float(wt[2]), acc);
    acc = fmaf(t3, __half2float(wt[3]), acc);

    float silu = acc / (1.0f + expf(-acc));
    out[c] = __float2half(silu);
}

/*
 * Kernel 6: Qwen3.5 GatedDeltaNet decode paso unico + RMSNormGated fusionados!
 *
 * Para Qwen3.5-4B: num_k_heads=16, num_v_heads=32, head_k_dim=128, head_v_dim=128.
 *   - qkv_conv: [key_dim*2 + value_dim] __half = [2048 + 2048 + 4096 = 8192]
 *   - z_in:     [4096] __half ([32, 128])
 *   - a_in:     [32] __half
 *   - b_in:     [32] __half
 *   - A_log:    [32] float32
 *   - dt_bias:  [32] float32
 *   - norm_w:   [128] __half (Qwen3_5RMSNormGated.weight)
 *   - state:    [32, 128, 128] float32 (actualizado in-place!)
 *   - out:      [4096] __half ([32, 128], entrada directa a out_proj!)
 *
 * Grid:  (32, 1, 1)   [1 bloque por cabeza de valor hv = 0..31]
 * Block: (128, 1, 1)  [1 hilo j = 0..127 por dimension de cabeza]
 */
extern "C" __global__ void qwen35_gated_delta_norm_decode_sm75(
    const __half* __restrict__ qkv_conv,
    const __half* __restrict__ z_in,
    const __half* __restrict__ a_in,
    const __half* __restrict__ b_in,
    const float*  __restrict__ A_log,
    const float*  __restrict__ dt_bias,
    const __half* __restrict__ norm_w,
    float*        __restrict__ state,
    __half*       __restrict__ out,
    int key_dim,
    int num_k_heads,
    int num_v_heads,
    float eps
) {
    int hv = blockIdx.x;
    int j  = threadIdx.x;  // 0..127
    if (hv >= num_v_heads || j >= 128) return;

    int gqa_ratio = num_v_heads / num_k_heads;
    int hk = hv / gqa_ratio;

    const __half* q_ptr = qkv_conv + hk * 128;
    const __half* k_ptr = qkv_conv + key_dim + hk * 128;
    const __half* v_ptr = qkv_conv + key_dim * 2 + hv * 128;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float warp_tmp[4];
    __shared__ float s_decay;
    __shared__ float s_beta;

    float qj = __half2float(q_ptr[j]);
    float kj = __half2float(k_ptr[j]);
    float vj = __half2float(v_ptr[j]);

    // L2-norm(q) / sqrt(128) y L2-norm(k) en FP32 exacto (igual a FLA / modeling_qwen3_5.py)
    int lane = j & 31;
    int wid  = j >> 5;

    float q2 = warp_reduce_sum_f32(qj * qj);
    if (lane == 0) warp_tmp[wid] = q2;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 4) ? warp_tmp[lane] : 0.0f;
        t = warp_reduce_sum_f32(t);
        if (lane == 0) warp_tmp[0] = rsqrtf(t + 1e-6f) * 0.08838834764831845f; // 1/sqrt(128)
    }
    __syncthreads();
    s_q[j] = qj * warp_tmp[0];

    float k2 = warp_reduce_sum_f32(kj * kj);
    if (lane == 0) warp_tmp[wid] = k2;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 4) ? warp_tmp[lane] : 0.0f;
        t = warp_reduce_sum_f32(t);
        if (lane == 0) warp_tmp[0] = rsqrtf(t + 1e-6f);
    }
    __syncthreads();
    s_k[j] = kj * warp_tmp[0];

    if (j == 0) {
        float a_v = __half2float(a_in[hv]) + dt_bias[hv];
        float sp  = (a_v > 20.0f) ? a_v : log1pf(expf(a_v));
        float g   = -expf(A_log[hv]) * sp;
        s_decay   = expf(g);
        float b_v = __half2float(b_in[hv]);
        s_beta    = 1.0f / (1.0f + expf(-b_v));
    }
    __syncthreads();

    float decay = s_decay;
    float beta  = s_beta;
    float* S_hv = state + (size_t)hv * 16384; // 128 * 128

    // Pasada 1 (solo lectura coalesced): kv_mem = decay * sum_i S[i, j] * k[i]
    float kv_mem = 0.0f;
    #pragma unroll 4
    for (int i = 0; i < 128; ++i) {
        kv_mem = fmaf(S_hv[i * 128 + j], s_k[i], kv_mem);
    }
    kv_mem *= decay;

    float delta_j = (vj - kv_mem) * beta;

    // Pasada 2 (actualizacion coalesced S[i, j] + acumulacion de salida out_j)
    float out_j = 0.0f;
    #pragma unroll 4
    for (int i = 0; i < 128; ++i) {
        float s_new = fmaf(S_hv[i * 128 + j], decay, s_k[i] * delta_j);
        S_hv[i * 128 + j] = s_new;
        out_j = fmaf(s_new, s_q[i], out_j);
    }

    // Qwen3_5RMSNormGated fusionado sobre las 128 componentes de esta cabeza
    float o2 = warp_reduce_sum_f32(out_j * out_j);
    if (lane == 0) warp_tmp[wid] = o2;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 4) ? warp_tmp[lane] : 0.0f;
        t = warp_reduce_sum_f32(t);
        if (lane == 0) warp_tmp[0] = rsqrtf(t * (1.0f / 128.0f) + eps);
    }
    __syncthreads();

    float out_norm = out_j * warp_tmp[0] * __half2float(norm_w[j]);
    float zj = __half2float(z_in[hv * 128 + j]);
    float gate_silu = zj / (1.0f + expf(-zj));
    out[hv * 128 + j] = __float2half(out_norm * gate_silu);
}
