/*
 * vida_qwen35_c_sm75.cu - Unified zero-spill CUDA sm_75 kernel module for
 * pure-C Qwen/Qwen3.5-4B inference on NVIDIA GeForce GTX 1650 (TU117, sm_75).
 *
 * Executes 100% of all 32 layers (24 GatedDeltaNet + 8 FullAttention + 32 SwiGLU
 * + INT4 embed_tokens/lm_head + greedy argmax) via nvcuda.dll with ZERO PyTorch
 * and ZERO cuBLAS.
 *
 * Kernels (13 entry points, ALL verified 0 stack frame / 0 spill stores / 0 spill loads):
 *   1.  fwht_256_sm75
 *   2.  vida_e2b_gemv_v3_sm75
 *   3.  vida_int4_gemv_v2_sm75
 *   4.  qwen35_rmsnorm_sm75
 *   5.  qwen35_silu_mul_sm75
 *   6.  qwen35_conv1d_silu_update_sm75
 *   7.  qwen35_gated_delta_norm_decode_sm75
 *   8.  qwen35_int4_embed_lookup_sm75
 *   9.  qwen35_fp16_gemv_sm75
 *   10. qwen35_add_inplace_f16_sm75
 *   11. qwen35_full_attn_prep_rope_kv_sm75
 *   12. qwen35_full_attn_gqa_gate_sm75
 *   13. qwen35_argmax_f16_sm75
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

/* ============================================================================
 * Constant tables & device helpers (exact from vida_turing_v3_sm75.cu)
 * ============================================================================ */

__constant__ float4 c_e2b_ladders_f4[16] = {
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

__constant__ float c_lloyd8_lut[8] = {
    -7.0f, -4.37109375f, -2.458984375f, -0.79736328125f,
    0.79736328125f, 2.458984375f, 4.37109375f, 7.0f
};

__device__ __forceinline__ float warp_reduce_sum_f32(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float select_ladder_ratio_f4(uint32_t tier, float4 lad) {
    float r01 = (tier & 1u) ? lad.y : 1.0f;
    float r23 = (tier & 1u) ? lad.w : lad.z;
    return (tier & 2u) ? r23 : r01;
}

/* ============================================================================
 * Kernel 1: fwht_256_sm75 (exact from vida_turing_v3_sm75.cu)
 *   Grid:  (((K / 256) + 3) / 4, N_rows, 1)
 *   Block: (128, 1, 1)
 * ============================================================================ */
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

    float a, b;
    a = v[0]; b = v[1]; v[0] = a + b; v[1] = a - b;
    a = v[2]; b = v[3]; v[2] = a + b; v[3] = a - b;
    a = v[4]; b = v[5]; v[4] = a + b; v[5] = a - b;
    a = v[6]; b = v[7]; v[6] = a + b; v[7] = a - b;

    a = v[0]; b = v[2]; v[0] = a + b; v[2] = a - b;
    a = v[1]; b = v[3]; v[1] = a + b; v[3] = a - b;
    a = v[4]; b = v[6]; v[4] = a + b; v[6] = a - b;
    a = v[5]; b = v[7]; v[5] = a + b; v[7] = a - b;

    a = v[0]; b = v[4]; v[0] = a + b; v[4] = a - b;
    a = v[1]; b = v[5]; v[1] = a + b; v[5] = a - b;
    a = v[2]; b = v[6]; v[2] = a + b; v[6] = a - b;
    a = v[3]; b = v[7]; v[3] = a + b; v[7] = a - b;

    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        int is_hi = (lane & mask);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float other = __shfl_xor_sync(0xFFFFFFFFu, v[i], mask);
            v[i] = is_hi ? (other - v[i]) : (v[i] + other);
        }
    }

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

/* ============================================================================
 * Kernel 2: vida_e2b_gemv_v3_sm75 (bit-exact optimized for TU117 sm_75)
 *   - 256B shared __half2 pair-LUT (6-bit -> 2 Lloyd8 weights per LDS.32, 0.000 diff)
 *   - Branchless coalesced lane<24 LDG.32 + __shfl_sync + __funnelshift_r
 *   - Uniform LDC.128 float4 ladder load, 46 regs, 0 spills, ~65-74 GB/s on GTX 1650
 *   Grid:  (((M + 1) / 2 + 3) / 4, B, 1)
 *   Block: (128, 1, 1)
 * ============================================================================ */
extern "C" __global__ __launch_bounds__(128, 8) void vida_e2b_gemv_v3_sm75(
    const uint32_t* __restrict__ packed_w,
    const uint32_t* __restrict__ tile_sel,
    const __half*   __restrict__ scales_s1,
    const uint8_t*  __restrict__ ladder_idx_packed,
    const __half*   __restrict__ X_rot,
    __half*         __restrict__ Y,
    int M,
    int K
) {
    __shared__ __half2 s_lut2[64];
    if (threadIdx.x < 64) {
        s_lut2[threadIdx.x] = __floats2half2_rn(
            c_lloyd8_lut[threadIdx.x & 7],
            c_lloyd8_lut[(threadIdx.x >> 3) & 7]
        );
    }
    __syncthreads();

    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int rp      = blockIdx.x * 4 + warp_id;
    int b       = blockIdx.y;

    int row0 = rp * 2;
    if (row0 >= M) return;
    int row1 = row0 + 1;
    bool has_r1 = (row1 < M);
    int r1_safe = has_r1 ? row1 : row0;

    int groups_per_row = K >> 8;

    const uint32_t* w_r0 = packed_w + (size_t)row0 * groups_per_row * 24;
    const uint32_t* w_r1 = packed_w + (size_t)r1_safe * groups_per_row * 24;
    const __half*   x_b  = X_rot + (size_t)b * K;

    int tile_shift = (lane >> 1) * 2;
    int w_idx      = (lane * 3) >> 2;
    int w_hi       = (w_idx < 23) ? (w_idx + 1) : 23;
    int bit_shift  = ((lane * 3) & 3) << 3;

    size_t g0_base = (size_t)row0 * groups_per_row;
    size_t g1_base = (size_t)r1_safe * groups_per_row;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    #pragma unroll 2
    for (int gp = 0; gp < groups_per_row; ++gp) {
        uint32_t raw0 = (lane < 24) ? __ldg(w_r0 + gp * 24 + lane) : 0u;
        uint32_t raw1 = (lane < 24) ? __ldg(w_r1 + gp * 24 + lane) : 0u;
        uint4 x_raw = __ldg(reinterpret_cast<const uint4*>(x_b + (gp << 8) + (lane << 3)));

        size_t g0 = g0_base + gp;
        size_t g1 = g1_base + gp;

        float s1_0 = __half2float(__ldg(scales_s1 + g0));
        uint32_t sel0 = __ldg(tile_sel + g0);
        uint32_t lidx0 = ((uint32_t)__ldg(ladder_idx_packed + (g0 >> 1)) >> ((g0 & 1u) << 2)) & 15u;
        float sc0 = s1_0 * select_ladder_ratio_f4((sel0 >> tile_shift) & 3u, c_e2b_ladders_f4[lidx0]);

        float s1_1 = __half2float(__ldg(scales_s1 + g1));
        uint32_t sel1 = __ldg(tile_sel + g1);
        uint32_t lidx1 = ((uint32_t)__ldg(ladder_idx_packed + (g1 >> 1)) >> ((g1 & 1u) << 2)) & 15u;
        float sc1 = s1_1 * select_ladder_ratio_f4((sel1 >> tile_shift) & 3u, c_e2b_ladders_f4[lidx1]);

        uint32_t v0 = __funnelshift_r(
            __shfl_sync(0xFFFFFFFFu, raw0, w_idx),
            __shfl_sync(0xFFFFFFFFu, raw0, w_hi),
            bit_shift
        );
        uint32_t v1 = __funnelshift_r(
            __shfl_sync(0xFFFFFFFFu, raw1, w_idx),
            __shfl_sync(0xFFFFFFFFu, raw1, w_hi),
            bit_shift
        );

        __half2 h0 = *reinterpret_cast<const __half2*>(&x_raw.x);
        __half2 h1 = *reinterpret_cast<const __half2*>(&x_raw.y);
        __half2 h2 = *reinterpret_cast<const __half2*>(&x_raw.z);
        __half2 h3 = *reinterpret_cast<const __half2*>(&x_raw.w);

        float x0 = __low2float(h0), x1 = __high2float(h0);
        float x2 = __low2float(h1), x3 = __high2float(h1);
        float x4 = __low2float(h2), x5 = __high2float(h2);
        float x6 = __low2float(h3), x7 = __high2float(h3);

        __half2 a0 = s_lut2[v0 & 63u];
        __half2 a1 = s_lut2[(v0 >> 6) & 63u];
        __half2 a2 = s_lut2[(v0 >> 12) & 63u];
        __half2 a3 = s_lut2[(v0 >> 18) & 63u];
        float d0 = x0 * __low2float(a0);
        d0 = fmaf(x1, __high2float(a0), d0);
        d0 = fmaf(x2, __low2float(a1), d0);
        d0 = fmaf(x3, __high2float(a1), d0);
        d0 = fmaf(x4, __low2float(a2), d0);
        d0 = fmaf(x5, __high2float(a2), d0);
        d0 = fmaf(x6, __low2float(a3), d0);
        d0 = fmaf(x7, __high2float(a3), d0);
        acc0 = fmaf(d0, sc0, acc0);

        __half2 b0 = s_lut2[v1 & 63u];
        __half2 b1 = s_lut2[(v1 >> 6) & 63u];
        __half2 b2 = s_lut2[(v1 >> 12) & 63u];
        __half2 b3 = s_lut2[(v1 >> 18) & 63u];
        float d1 = x0 * __low2float(b0);
        d1 = fmaf(x1, __high2float(b0), d1);
        d1 = fmaf(x2, __low2float(b1), d1);
        d1 = fmaf(x3, __high2float(b1), d1);
        d1 = fmaf(x4, __low2float(b2), d1);
        d1 = fmaf(x5, __high2float(b2), d1);
        d1 = fmaf(x6, __low2float(b3), d1);
        d1 = fmaf(x7, __high2float(b3), d1);
        acc1 = fmaf(d1, sc1, acc1);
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

/* ============================================================================
 * Kernel 3: vida_int4_gemv_v2_sm75 (exact from vida_turing_v2_sm75.cu)
 *   Grid:  ((M + 3) / 4, B, 1)
 *   Block: (128, 1, 1)
 * ============================================================================ */
extern "C" __global__ void vida_int4_gemv_v2_sm75(
    const uint32_t* __restrict__ packed_i4,
    const __half*   __restrict__ scales,
    const __half*   __restrict__ X,
    __half*         __restrict__ Y,
    int M,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * 4 + warp_id;
    int b       = blockIdx.y;

    if (row >= M) return;

    int words_per_row  = K >> 3;
    int groups_per_row = K >> 6;
    const uint32_t* w_row = packed_i4 + (size_t)row * words_per_row;
    const __half*   s_row = scales + (size_t)row * groups_per_row;
    const __half*   x_b   = X + (size_t)b * K;

    float acc = 0.0f;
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

/* ============================================================================
 * Kernel 4: qwen35_rmsnorm_sm75 (exact from vida_turing_v2_sm75.cu)
 *   Grid:  (N_tokens, 1, 1)
 *   Block: (256, 1, 1)
 * ============================================================================ */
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

/* ============================================================================
 * Kernel 5: qwen35_silu_mul_sm75 (exact from vida_turing_v2_sm75.cu)
 *   Grid:  ((N + 255) / 256, 1, 1)
 *   Block: (256, 1, 1)
 * ============================================================================ */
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

/* ============================================================================
 * Kernel 6: qwen35_conv1d_silu_update_sm75 (exact from vida_turing_v2_sm75.cu)
 *   Grid:  ((C + 255) / 256, 1, 1)
 *   Block: (256, 1, 1)
 * ============================================================================ */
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

    float t0, t1, t2, t3;
    if (state_len == 4) {
        __half s1 = st[1], s2 = st[2], s3 = st[3];
        st[0] = s1; st[1] = s2; st[2] = s3; st[3] = x_cur;
        t0 = __half2float(s1);
        t1 = __half2float(s2);
        t2 = __half2float(s3);
        t3 = __half2float(x_cur);
    } else {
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

/* ============================================================================
 * Kernel 7: qwen35_gated_delta_norm_decode_sm75 (exact from vida_turing_v2_sm75.cu)
 *   Grid:  (num_v_heads, 1, 1)  [32]
 *   Block: (128, 1, 1)
 * ============================================================================ */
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
    int j  = threadIdx.x;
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

    int lane = j & 31;
    int wid  = j >> 5;

    float q2 = warp_reduce_sum_f32(qj * qj);
    if (lane == 0) warp_tmp[wid] = q2;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 4) ? warp_tmp[lane] : 0.0f;
        t = warp_reduce_sum_f32(t);
        if (lane == 0) warp_tmp[0] = rsqrtf(t + 1e-6f) * 0.08838834764831845f;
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
    float* S_hv = state + (size_t)hv * 16384;

    float kv_mem = 0.0f;
    #pragma unroll 4
    for (int i = 0; i < 128; ++i) {
        kv_mem = fmaf(S_hv[i * 128 + j], s_k[i], kv_mem);
    }
    kv_mem *= decay;

    float delta_j = (vj - kv_mem) * beta;

    float out_j = 0.0f;
    #pragma unroll 4
    for (int i = 0; i < 128; ++i) {
        float s_new = fmaf(S_hv[i * 128 + j], decay, s_k[i] * delta_j);
        S_hv[i * 128 + j] = s_new;
        out_j = fmaf(s_new, s_q[i], out_j);
    }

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

/* ============================================================================
 * Kernel 8: qwen35_int4_embed_lookup_sm75
 *   Dequantizes a single row `token_id` of INT4 odd-symmetric {-15..+15} (g=64)
 *   directly to `out [K] __half` on GPU using vectorized STG.128.
 *   Grid:  (((K / 8) + 255) / 256, 1, 1)
 *   Block: (256, 1, 1)
 * ============================================================================ */
extern "C" __global__ void qwen35_int4_embed_lookup_sm75(
    const uint32_t* __restrict__ packed_i4,
    const __half*   __restrict__ scales,
    int token_id,
    __half*         __restrict__ out,
    int K
) {
    int w_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int words_per_row = K >> 3;
    if (w_idx >= words_per_row) return;

    int groups_per_row = K >> 6;
    uint32_t w8 = __ldg(packed_i4 + (size_t)token_id * words_per_row + w_idx);
    float sc = __half2float(__ldg(scales + (size_t)token_id * groups_per_row + (w_idx >> 3)));

    float v0 = (float)(((int)(w8 & 15u)) * 2 - 15) * sc;
    float v1 = (float)(((int)((w8 >> 4) & 15u)) * 2 - 15) * sc;
    float v2 = (float)(((int)((w8 >> 8) & 15u)) * 2 - 15) * sc;
    float v3 = (float)(((int)((w8 >> 12) & 15u)) * 2 - 15) * sc;
    float v4 = (float)(((int)((w8 >> 16) & 15u)) * 2 - 15) * sc;
    float v5 = (float)(((int)((w8 >> 20) & 15u)) * 2 - 15) * sc;
    float v6 = (float)(((int)((w8 >> 24) & 15u)) * 2 - 15) * sc;
    float v7 = (float)(((int)((w8 >> 28) & 15u)) * 2 - 15) * sc;

    __half2 o0 = __floats2half2_rn(v0, v1);
    __half2 o1 = __floats2half2_rn(v2, v3);
    __half2 o2 = __floats2half2_rn(v4, v5);
    __half2 o3 = __floats2half2_rn(v6, v7);

    uint4 out_raw;
    out_raw.x = *reinterpret_cast<const uint32_t*>(&o0);
    out_raw.y = *reinterpret_cast<const uint32_t*>(&o1);
    out_raw.z = *reinterpret_cast<const uint32_t*>(&o2);
    out_raw.w = *reinterpret_cast<const uint32_t*>(&o3);
    *reinterpret_cast<uint4*>(out + ((size_t)w_idx << 3)) = out_raw;
}

/* ============================================================================
 * Kernel 9: qwen35_fp16_gemv_sm75
 *   Warp-reduced FP16 GEMV with FP32 accumulation (for small raw FP16 layers
 *   such as in_proj_a [32, 2560] and in_proj_b [32, 2560]).
 *   Grid:  ((M + 3) / 4, B, 1)  [B = 1 for decode]
 *   Block: (128, 1, 1)          [4 warps -> 4 rows per block]
 * ============================================================================ */
extern "C" __global__ void qwen35_fp16_gemv_sm75(
    const __half* __restrict__ W,
    const __half* __restrict__ X,
    __half*       __restrict__ Y,
    int M,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * 4 + warp_id;
    int b       = blockIdx.y;

    if (row >= M) return;

    const __half* w_row = W + (size_t)row * K;
    const __half* x_b   = X + (size_t)b * K;

    float acc = 0.0f;
    if ((K & 7) == 0) {
        for (int col = lane << 3; col < K; col += 256) {
            uint4 w_raw = __ldg(reinterpret_cast<const uint4*>(w_row + col));
            uint4 x_raw = __ldg(reinterpret_cast<const uint4*>(x_b + col));

            __half2 w0 = *reinterpret_cast<const __half2*>(&w_raw.x);
            __half2 w1 = *reinterpret_cast<const __half2*>(&w_raw.y);
            __half2 w2 = *reinterpret_cast<const __half2*>(&w_raw.z);
            __half2 w3 = *reinterpret_cast<const __half2*>(&w_raw.w);

            __half2 x0 = *reinterpret_cast<const __half2*>(&x_raw.x);
            __half2 x1 = *reinterpret_cast<const __half2*>(&x_raw.y);
            __half2 x2 = *reinterpret_cast<const __half2*>(&x_raw.z);
            __half2 x3 = *reinterpret_cast<const __half2*>(&x_raw.w);

            acc = fmaf(__low2float(w0),  __low2float(x0),  acc);
            acc = fmaf(__high2float(w0), __high2float(x0), acc);
            acc = fmaf(__low2float(w1),  __low2float(x1),  acc);
            acc = fmaf(__high2float(w1), __high2float(x1), acc);
            acc = fmaf(__low2float(w2),  __low2float(x2),  acc);
            acc = fmaf(__high2float(w2), __high2float(x2), acc);
            acc = fmaf(__low2float(w3),  __low2float(x3),  acc);
            acc = fmaf(__high2float(w3), __high2float(x3), acc);
        }
    } else {
        for (int col = lane; col < K; col += 32) {
            acc = fmaf(__half2float(__ldg(w_row + col)), __half2float(__ldg(x_b + col)), acc);
        }
    }

    acc = warp_reduce_sum_f32(acc);
    if (lane == 0) {
        Y[(size_t)b * M + row] = __float2half(acc);
    }
}

/* ============================================================================
 * Kernel 10: qwen35_add_inplace_f16_sm75
 *   dst[i] = fp16(fp32(dst[i]) + fp32(src[i]))
 *   Grid:  ((N + 255) / 256, 1, 1)
 *   Block: (256, 1, 1)
 * ============================================================================ */
extern "C" __global__ void qwen35_add_inplace_f16_sm75(
    __half*       __restrict__ dst,
    const __half* __restrict__ src,
    int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float a = __half2float(dst[idx]);
    float b = __half2float(__ldg(src + idx));
    dst[idx] = __float2half(a + b);
}

/* ============================================================================
 * Kernel 11: qwen35_full_attn_prep_rope_kv_sm75
 *   Matches Qwen3_5Attention.forward (B=1 at sequence position `pos`):
 *     - Splits q_proj_out [num_heads, head_dim*2] into q_raw and gate_h
 *     - Applies zero-centered RMSNorm (1.0 + q_norm_w / k_norm_w) over head_dim
 *     - Applies partial RoPE on dims [0 .. rotary_dim-1] (dims >= rotary_dim pass through)
 *     - Writes q_out [num_heads, head_dim], gate_out [num_heads, head_dim],
 *       k_cache[pos, num_kv_heads, head_dim], v_cache[pos, num_kv_heads, head_dim]
 *   Grid:  (num_heads + num_kv_heads, 1, 1)  [20 for Qwen3.5-4B]
 *   Block: (256, 1, 1)                       [head_dim = 256]
 * ============================================================================ */
extern "C" __global__ void qwen35_full_attn_prep_rope_kv_sm75(
    const __half* __restrict__ q_proj_out,
    const __half* __restrict__ k_proj_out,
    const __half* __restrict__ v_proj_out,
    const __half* __restrict__ q_norm_w,
    const __half* __restrict__ k_norm_w,
    __half*       __restrict__ q_out,
    __half*       __restrict__ gate_out,
    __half*       __restrict__ k_cache,
    __half*       __restrict__ v_cache,
    int pos,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int rotary_dim,
    float rope_theta,
    float eps
) {
    int bid = blockIdx.x;
    int d   = threadIdx.x;
    if (bid >= num_heads + num_kv_heads || d >= head_dim) return;

    bool is_q = (bid < num_heads);
    int h_idx = is_q ? bid : (bid - num_heads);

    float x_d;
    const __half* norm_w;
    __half* dst_vec;

    if (is_q) {
        size_t q_base = (size_t)h_idx * (head_dim * 2);
        x_d = __half2float(__ldg(q_proj_out + q_base + d));
        gate_out[(size_t)h_idx * head_dim + d] = __ldg(q_proj_out + q_base + head_dim + d);
        norm_w  = q_norm_w;
        dst_vec = q_out + (size_t)h_idx * head_dim;
    } else {
        size_t kv_src = (size_t)h_idx * head_dim + d;
        size_t kv_dst = ((size_t)pos * num_kv_heads + h_idx) * head_dim;
        x_d = __half2float(__ldg(k_proj_out + kv_src));
        v_cache[kv_dst + d] = __ldg(v_proj_out + kv_src);
        norm_w  = k_norm_w;
        dst_vec = k_cache + kv_dst;
    }

    __shared__ float warp_sums[8];
    __shared__ float s_vec[256];

    int lane = d & 31;
    int wid  = d >> 5;
    float sq = warp_reduce_sum_f32(x_d * x_d);
    if (lane == 0) warp_sums[wid] = sq;
    __syncthreads();

    if (wid == 0) {
        int n_warps = (head_dim + 31) >> 5;
        float tot = (lane < n_warps) ? warp_sums[lane] : 0.0f;
        tot = warp_reduce_sum_f32(tot);
        if (lane == 0) warp_sums[0] = rsqrtf(tot / (float)head_dim + eps);
    }
    __syncthreads();

    float inv_rms = warp_sums[0];
    float w_d = 1.0f + __half2float(__ldg(norm_w + d));
    s_vec[d] = x_d * inv_rms * w_d;
    __syncthreads();

    int half_rot = rotary_dim >> 1;
    if (d < half_rot) {
        float exp_val = (-2.0f * (float)d / (float)rotary_dim) * log2f(rope_theta);
        float freq = exp2f(exp_val);
        float ang  = (float)pos * freq;
        float s_ang, c_ang;
        sincosf(ang, &s_ang, &c_ang);

        float x0 = s_vec[d];
        float x1 = s_vec[d + half_rot];
        dst_vec[d]            = __float2half(fmaf(x0, c_ang, -x1 * s_ang));
        dst_vec[d + half_rot] = __float2half(fmaf(x1, c_ang,  x0 * s_ang));
    } else if (d >= rotary_dim) {
        dst_vec[d] = __float2half(s_vec[d]);
    }
}

/* ============================================================================
 * Kernel 12: qwen35_full_attn_gqa_gate_sm75
 *   Online FlashDecoding GQA attention (FP32 softmax) across t = 0..pos (inclusive)
 *   fused with output sigmoid gate: attn_out = (softmax(Q K^T * scale) V) * sigmoid(gate).
 *   0 dynamic shared memory, 0 register spills, arbitrary max_seq.
 *   Grid:  (num_heads, 1, 1)  [16 for Qwen3.5-4B]
 *   Block: (256, 1, 1)        [head_dim = 256]
 * ============================================================================ */
extern "C" __global__ void qwen35_full_attn_gqa_gate_sm75(
    const __half* __restrict__ q_in,
    const __half* __restrict__ gate_in,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    __half*       __restrict__ attn_out,
    int pos,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    float scale
) {
    int h = blockIdx.x;
    int d = threadIdx.x;
    if (h >= num_heads || d >= head_dim) return;

    int gqa_ratio = num_heads / num_kv_heads;
    int hk = h / gqa_ratio;

    float q_d = __half2float(__ldg(q_in + (size_t)h * head_dim + d));

    __shared__ float warp_sums[8];
    __shared__ float s_score;

    int lane = d & 31;
    int wid  = d >> 5;
    int n_warps = (head_dim + 31) >> 5;

    size_t kv_stride = (size_t)num_kv_heads * head_dim;
    const __half* k_base = k_cache + (size_t)hk * head_dim + d;
    const __half* v_base = v_cache + (size_t)hk * head_dim + d;

    float m_prev = -3.402823466e+38f;
    float l_prev = 0.0f;
    float acc_d  = 0.0f;

    for (int t = 0; t <= pos; ++t) {
        size_t off = (size_t)t * kv_stride;
        float k_d = __half2float(__ldg(k_base + off));
        float prod = warp_reduce_sum_f32(q_d * k_d);
        if (lane == 0) warp_sums[wid] = prod;
        __syncthreads();

        if (wid == 0) {
            float tot = (lane < n_warps) ? warp_sums[lane] : 0.0f;
            tot = warp_reduce_sum_f32(tot);
            if (lane == 0) s_score = tot * scale;
        }
        __syncthreads();

        float score = s_score;
        float v_d   = __half2float(__ldg(v_base + off));

        float m_new = fmaxf(m_prev, score);
        float alpha = (t == 0) ? 0.0f : expf(m_prev - m_new);
        float p     = expf(score - m_new);
        l_prev = fmaf(l_prev, alpha, p);
        acc_d  = fmaf(acc_d,  alpha, p * v_d);
        m_prev = m_new;
    }

    float o_d   = acc_d / l_prev;
    float g_d   = __half2float(__ldg(gate_in + (size_t)h * head_dim + d));
    float sig_g = 1.0f / (1.0f + expf(-g_d));
    attn_out[(size_t)h * head_dim + d] = __float2half(o_d * sig_g);
}

/* ============================================================================
 * Kernel 13: qwen35_argmax_f16_sm75
 *   Single-block 256-thread argmax over V __half logits (0 global scratch).
 *   Tie-breaker: lowest index wins (matches torch.argmax).
 *   Grid:  (1, 1, 1)
 *   Block: (256, 1, 1)
 * ============================================================================ */
extern "C" __global__ void qwen35_argmax_f16_sm75(
    const __half* __restrict__ logits,
    int*          __restrict__ out_idx,
    float*        __restrict__ out_max_val,
    int V
) {
    int tid  = threadIdx.x;
    int lane = tid & 31;
    int wid  = tid >> 5;

    float best_val = -3.402823466e+38f;
    int   best_idx = 0;

    for (int i = tid; i < V; i += 256) {
        float v = __half2float(__ldg(logits + i));
        if (v > best_val) {
            best_val = v;
            best_idx = i;
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float o_val = __shfl_down_sync(0xFFFFFFFFu, best_val, offset);
        int   o_idx = __shfl_down_sync(0xFFFFFFFFu, best_idx, offset);
        if (o_val > best_val || (o_val == best_val && o_idx < best_idx)) {
            best_val = o_val;
            best_idx = o_idx;
        }
    }

    __shared__ float s_val[8];
    __shared__ int   s_idx[8];
    if (lane == 0) {
        s_val[wid] = best_val;
        s_idx[wid] = best_idx;
    }
    __syncthreads();

    if (wid == 0) {
        best_val = (lane < 8) ? s_val[lane] : -3.402823466e+38f;
        best_idx = (lane < 8) ? s_idx[lane] : V;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            float o_val = __shfl_down_sync(0xFFFFFFFFu, best_val, offset);
            int   o_idx = __shfl_down_sync(0xFFFFFFFFu, best_idx, offset);
            if (o_val > best_val || (o_val == best_val && o_idx < best_idx)) {
                best_val = o_val;
                best_idx = o_idx;
            }
        }
        if (lane == 0) {
            out_idx[0] = best_idx;
            if (out_max_val != nullptr) {
                out_max_val[0] = best_val;
            }
        }
    }
}
