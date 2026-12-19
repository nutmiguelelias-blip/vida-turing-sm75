/*
 * cuda_kernels_c.h - Exact CUDA Driver API (cuLaunchKernel) contract for
 * native_c/vida_qwen35_c_sm75.cubin (Qwen/Qwen3.5-4B pure-C sm_75 engine).
 *
 * All 13 kernels are compiled with NVRTC + ptxas --gpu-name=sm_75 -O3 -v
 * and verified to have 0 bytes stack frame, 0 spill stores, 0 spill loads.
 *
 * Conventions:
 *   - All CUdeviceptr arguments are passed to cuLaunchKernel as &ptr (void*).
 *   - All scalar int/float arguments are passed as &val (void*).
 *   - Shared memory bytes parameter in cuLaunchKernel is ALWAYS 0 (all shared
 *     memory is statically allocated inside each kernel).
 *   - Default CUDA stream (0 / NULL) executes kernels in strict FIFO order.
 */

#ifndef VIDA_CUDA_KERNELS_C_H
#define VIDA_CUDA_KERNELS_C_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Kernel symbol names (exact extern "C" entry points in vida_qwen35_c_sm75.cubin)
 * ========================================================================= */
#define VIDA_CUBIN_DEFAULT_RELPATH       "native_c\\vida_qwen35_c_sm75.cubin"
#define VIDA_PTX_DEFAULT_RELPATH         "native_c\\vida_qwen35_c_sm75.ptx"
#define VIDA_NUM_KERNELS                 13

#define KNAME_FWHT_256                   "fwht_256_sm75"
#define KNAME_VIDA_E2B_GEMV_V3           "vida_e2b_gemv_v3_sm75"
#define KNAME_VIDA_INT4_GEMV_V2          "vida_int4_gemv_v2_sm75"
#define KNAME_QWEN35_RMSNORM             "qwen35_rmsnorm_sm75"
#define KNAME_QWEN35_SILU_MUL            "qwen35_silu_mul_sm75"
#define KNAME_QWEN35_CONV1D_SILU_UPDATE  "qwen35_conv1d_silu_update_sm75"
#define KNAME_QWEN35_GATED_DELTA_DECODE  "qwen35_gated_delta_norm_decode_sm75"
#define KNAME_QWEN35_INT4_EMBED_LOOKUP   "qwen35_int4_embed_lookup_sm75"
#define KNAME_QWEN35_FP16_GEMV           "qwen35_fp16_gemv_sm75"
#define KNAME_QWEN35_ADD_INPLACE_F16     "qwen35_add_inplace_f16_sm75"
#define KNAME_QWEN35_FA_PREP_ROPE_KV     "qwen35_full_attn_prep_rope_kv_sm75"
#define KNAME_QWEN35_FA_GQA_GATE         "qwen35_full_attn_gqa_gate_sm75"
#define KNAME_QWEN35_ARGMAX_F16          "qwen35_argmax_f16_sm75"

/* =========================================================================
 * Grid / Block dimension helpers for cuLaunchKernel
 * ========================================================================= */

/* 1. fwht_256_sm75
 *    Params (4): (CUdeviceptr X, CUdeviceptr Y, int32_t N_rows, int32_t K)
 *    X, Y: [N_rows, K] fp16 (K % 256 == 0; in-place X == Y is supported)
 */
#define GRID_X_FWHT_256(K)               ((((uint32_t)(K) / 256u) + 3u) / 4u)
#define GRID_Y_FWHT_256(N_rows)          ((uint32_t)(N_rows))
#define BLOCK_X_FWHT_256                 128u

/* 2. vida_e2b_gemv_v3_sm75
 *    Params (8): (CUdeviceptr packed_w, CUdeviceptr tile_sel,
 *                 CUdeviceptr scales_s1, CUdeviceptr ladder_idx_packed,
 *                 CUdeviceptr X_rot, CUdeviceptr Y, int32_t M, int32_t K)
 *    packed_w:          [M, (K/32)*3] uint32_t
 *    tile_sel:          [M * (K/256)] uint32_t
 *    scales_s1:         [M * (K/256)] fp16
 *    ladder_idx_packed: [(M * (K/256) + 1) / 2] uint8_t
 *    X_rot:             [B, K] fp16 (MUST be pre-rotated with fwht_256_sm75)
 *    Y:                 [B, M] fp16
 */
#define GRID_X_E2B_GEMV(M)               (((((uint32_t)(M) + 1u) / 2u) + 3u) / 4u)
#define GRID_Y_E2B_GEMV(B)               ((uint32_t)(B))
#define BLOCK_X_E2B_GEMV                 128u

/* 3. vida_int4_gemv_v2_sm75
 *    Params (6): (CUdeviceptr packed_i4, CUdeviceptr scales,
 *                 CUdeviceptr X, CUdeviceptr Y, int32_t M, int32_t K)
 *    packed_i4: [M, K/8] uint32_t (odd-symmetric {-15..+15}, 8 nibbles LSB first)
 *    scales:    [M, K/64] fp16
 *    X:         [B, K] fp16 (unrotated!)
 *    Y:         [B, M] fp16
 */
#define GRID_X_INT4_GEMV(M)              (((uint32_t)(M) + 3u) / 4u)
#define GRID_Y_INT4_GEMV(B)              ((uint32_t)(B))
#define BLOCK_X_INT4_GEMV                128u

/* 4. qwen35_rmsnorm_sm75
 *    Params (5): (CUdeviceptr X, CUdeviceptr W, CUdeviceptr Y,
 *                 int32_t H, float eps)
 *    Zero-centered Qwen3.5 RMSNorm: Y[i] = (X[i] / rms(X)) * (1.0f + W[i])
 *    X, Y: [N_tokens, H] fp16 (in-place X == Y is supported); W: [H] fp16
 */
#define GRID_X_RMSNORM(N_tokens)         ((uint32_t)(N_tokens))
#define BLOCK_X_RMSNORM                  256u

/* 5. qwen35_silu_mul_sm75
 *    Params (4): (CUdeviceptr gate, CUdeviceptr up, CUdeviceptr out, int32_t N)
 *    out[i] = silu(gate[i]) * up[i]  (fp16 -> fp32 -> fp16)
 */
#define GRID_X_SILU_MUL(N)               (((uint32_t)(N) + 255u) / 256u)
#define BLOCK_X_SILU_MUL                 256u

/* 6. qwen35_conv1d_silu_update_sm75
 *    Params (6): (CUdeviceptr x_in, CUdeviceptr conv_state,
 *                 CUdeviceptr weight, CUdeviceptr out,
 *                 int32_t C, int32_t state_len)
 *    x_in:       [C] fp16 (C = 8192 for Qwen3.5-4B)
 *    conv_state: [C, state_len] fp16 (updated in-place; state_len = 4)
 *    weight:     [C, 4] fp16 (contiguous squeezed conv1d.weight)
 *    out:        [C] fp16
 */
#define GRID_X_CONV1D_SILU(C)            (((uint32_t)(C) + 255u) / 256u)
#define BLOCK_X_CONV1D_SILU              256u

/* 7. qwen35_gated_delta_norm_decode_sm75
 *    Params (13): (CUdeviceptr qkv_conv, CUdeviceptr z_in,
 *                  CUdeviceptr a_in, CUdeviceptr b_in,
 *                  CUdeviceptr A_log, CUdeviceptr dt_bias,
 *                  CUdeviceptr norm_w, CUdeviceptr state, CUdeviceptr out,
 *                  int32_t key_dim, int32_t num_k_heads,
 *                  int32_t num_v_heads, float eps)
 *    qkv_conv: [key_dim*2 + value_dim] fp16 ([8192])
 *    z_in:     [4096] fp16
 *    a_in:     [32] fp16
 *    b_in:     [32] fp16
 *    A_log:    [32] float32
 *    dt_bias:  [32] float32
 *    norm_w:   [128] fp16 (RMSNormGated weight, NOT zero-centered!)
 *    state:    [32, 128, 128] float32 (updated in-place)
 *    out:      [4096] fp16 (input to fwht_256 + out_proj)
 *    For Qwen3.5-4B: key_dim=2048, num_k_heads=16, num_v_heads=32, eps=1e-6f
 */
#define GRID_X_GATED_DELTA(num_v_heads)  ((uint32_t)(num_v_heads))
#define BLOCK_X_GATED_DELTA              128u

/* 8. qwen35_int4_embed_lookup_sm75
 *    Params (5): (CUdeviceptr packed_i4, CUdeviceptr scales,
 *                 int32_t token_id, CUdeviceptr out, int32_t K)
 *    Dequantizes row `token_id` of INT4 odd-symmetric {-15..+15} (g=64) to fp16.
 *    packed_i4: [V, K/8] uint32_t
 *    scales:    [V, K/64] fp16
 *    out:       [K] fp16 (K must be multiple of 64; 2560 for Qwen3.5-4B)
 */
#define GRID_X_INT4_EMBED(K)             ((((uint32_t)(K) / 8u) + 255u) / 256u)
#define BLOCK_X_INT4_EMBED               256u

/* 9. qwen35_fp16_gemv_sm75
 *    Params (5): (CUdeviceptr W, CUdeviceptr X, CUdeviceptr Y,
 *                 int32_t M, int32_t K)
 *    Warp-reduced FP16 GEMV with FP32 accumulation (for in_proj_a/b [32, 2560]).
 *    W: [M, K] fp16 row-major; X: [B, K] fp16; Y: [B, M] fp16 (B = gridDim.y)
 */
#define GRID_X_FP16_GEMV(M)              (((uint32_t)(M) + 3u) / 4u)
#define GRID_Y_FP16_GEMV(B)              ((uint32_t)(B))
#define BLOCK_X_FP16_GEMV                128u

/* 10. qwen35_add_inplace_f16_sm75
 *     Params (3): (CUdeviceptr dst, CUdeviceptr src, int32_t N)
 *     dst[i] = fp16(fp32(dst[i]) + fp32(src[i]))
 */
#define GRID_X_ADD_INPLACE(N)            (((uint32_t)(N) + 255u) / 256u)
#define BLOCK_X_ADD_INPLACE              256u

/* 11. qwen35_full_attn_prep_rope_kv_sm75
 *     Params (16): (CUdeviceptr q_proj_out, CUdeviceptr k_proj_out,
 *                   CUdeviceptr v_proj_out, CUdeviceptr q_norm_w,
 *                   CUdeviceptr k_norm_w, CUdeviceptr q_out,
 *                   CUdeviceptr gate_out, CUdeviceptr k_cache,
 *                   CUdeviceptr v_cache, int32_t pos,
 *                   int32_t num_heads, int32_t num_kv_heads,
 *                   int32_t head_dim, int32_t rotary_dim,
 *                   float rope_theta, float eps)
 *     q_proj_out: [num_heads, head_dim * 2] fp16 = [16, 512] -> chunk(2, -1)
 *     k_proj_out: [num_kv_heads, head_dim] fp16  = [4, 256]
 *     v_proj_out: [num_kv_heads, head_dim] fp16  = [4, 256]
 *     q_norm_w:   [head_dim] fp16 (zero-centered 1.0f + w)
 *     k_norm_w:   [head_dim] fp16 (zero-centered 1.0f + w)
 *     q_out:      [num_heads, head_dim] fp16     = [16, 256]
 *     gate_out:   [num_heads, head_dim] fp16     = [16, 256]
 *     k_cache:    [max_seq, num_kv_heads, head_dim] fp16 (writes slice at `pos`)
 *     v_cache:    [max_seq, num_kv_heads, head_dim] fp16 (writes slice at `pos`)
 *     For Qwen3.5-4B: num_heads=16, num_kv_heads=4, head_dim=256,
 *                     rotary_dim=64, rope_theta=10000000.0f, eps=1e-6f
 */
#define GRID_X_FA_PREP(nh, nkv)          ((uint32_t)((nh) + (nkv)))
#define BLOCK_X_FA_PREP                  256u

/* 12. qwen35_full_attn_gqa_gate_sm75
 *     Params (10): (CUdeviceptr q_in, CUdeviceptr gate_in,
 *                   CUdeviceptr k_cache, CUdeviceptr v_cache,
 *                   CUdeviceptr attn_out, int32_t pos,
 *                   int32_t num_heads, int32_t num_kv_heads,
 *                   int32_t head_dim, float scale)
 *     Online FlashDecoding softmax in FP32 across t = 0..pos (inclusive),
 *     multiplied by sigmoid(gate_in), writing attn_out [num_heads, head_dim] fp16.
 *     For Qwen3.5-4B: num_heads=16, num_kv_heads=4, head_dim=256, scale=0.0625f
 */
#define GRID_X_FA_GQA_GATE(nh)           ((uint32_t)(nh))
#define BLOCK_X_FA_GQA_GATE              256u

/* 13. qwen35_argmax_f16_sm75
 *     Params (4): (CUdeviceptr logits, CUdeviceptr out_idx,
 *                  CUdeviceptr out_max_val, int32_t V)
 *     Single-block 256-thread argmax over V fp16 logits (lowest index wins ties).
 *     out_idx:     [1] int32_t (device ptr)
 *     out_max_val: [1] float32 (device ptr, or 0/NULL if not needed)
 */
#define GRID_X_ARGMAX_F16                1u
#define BLOCK_X_ARGMAX_F16               256u

#ifdef __cplusplus
}
#endif

#endif /* VIDA_CUDA_KERNELS_C_H */
