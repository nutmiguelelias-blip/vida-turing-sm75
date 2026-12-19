#ifndef VIDA_AVX2_CPU_BACKEND_H
#define VIDA_AVX2_CPU_BACKEND_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Exact Lloyd-Max 8-level Gaussian codebook and 16 E2b ladders (matching vida_turing_v3_sm75.cu) */
extern const float VIDA_LLOYD8_VALS[8];
extern const float VIDA_E2B_LADDERS[16][4];

/* F16C scalar conversions */
float    vida_fp16_to_fp32(uint16_t h);
uint16_t vida_fp32_to_fp16(float f);

/* Fast vector conversions */
void vida_avx2_f16_to_f32(const uint16_t *src, float *dst, int n);
void vida_avx2_f32_to_f16(const float *src, uint16_t *dst, int n);

/* Orthonormal block-256 Walsh-Hadamard transform (K must be multiple of 256) */
void vida_avx2_fwht256_f16_to_f32(const uint16_t *x_fp16, float *x_rot_f32, int K);
void vida_avx2_fwht256_f16_to_f16(const uint16_t *x_fp16, uint16_t *x_rot_fp16, int K);

/* Zero-extra-byte bit-exact E2b <-> interleaved-8 packing transform */
void vida_avx2_e2b_pack_interleaved8(const uint32_t *std_w, uint32_t *i8_w, int M, int K);
void vida_avx2_e2b_unpack_interleaved8(const uint32_t *i8_w, uint32_t *std_w, int M, int K);

/* E2b GEMV (standard layout, register LUT via _mm256_permutevar8x32_ps) */
void vida_avx2_e2b_gemv_std_f32(
    const float    *x_rot_f32,
    const uint32_t *packed_w,
    const uint32_t *tile_sel,
    const uint16_t *scales_s1,
    const uint8_t  *ladder_idx,
    float          *y_out_f32,
    int M, int K);

void vida_avx2_e2b_gemv_std_f16(
    const float    *x_rot_f32,
    const uint32_t *packed_w,
    const uint32_t *tile_sel,
    const uint16_t *scales_s1,
    const uint8_t  *ladder_idx,
    uint16_t       *y_out_f16,
    int M, int K);

/* E2b GEMV (interleaved-8 layout, register LUT via _mm256_permutevar8x32_ps) */
void vida_avx2_e2b_gemv_i8_f32(
    const float    *x_rot_f32,
    const uint32_t *i8_w,
    const uint32_t *tile_sel,
    const uint16_t *scales_s1,
    const uint8_t  *ladder_idx,
    float          *y_out_f32,
    int M, int K);

/* Zero-centered RMSNorm: out = (x / rms(x)) * (1.0 + w) */
void vida_avx2_rmsnorm_zc_f16_to_f32(
    const uint16_t *x_fp16,
    const uint16_t *w_fp16,
    float          *y_f32,
    int H, float eps);

void vida_avx2_rmsnorm_zc_f16(
    const uint16_t *x_fp16,
    const uint16_t *w_fp16,
    uint16_t       *y_fp16,
    int H, float eps);

/* INT4 odd-symmetric {-15,-13,...,+15} (g=64) embed lookup and GEMV */
void vida_avx2_int4_embed_lookup_f16(
    const uint32_t *packed_i4,
    const uint16_t *scales_f16,
    int token_id,
    uint16_t *out_f16,
    int K);

void vida_avx2_int4_gemv_f16_to_f32(
    const uint32_t *packed_i4,
    const uint16_t *scales_f16,
    const uint16_t *x_f16,
    float          *y_f32,
    int M, int K);

/* Raw FP16 GEMV (for small projections like in_proj_a / in_proj_b) */
void vida_avx2_fp16_gemv(
    const uint16_t *w_f16,
    const uint16_t *x_f16,
    uint16_t       *y_f16,
    int M, int K);

/* Elementwise SwiGLU (silu(gate) * up) and residual add in-place */
void vida_avx2_silu_mul_f16(
    const uint16_t *gate_f16,
    const uint16_t *up_f16,
    uint16_t       *out_f16,
    int N);

void vida_avx2_add_inplace_f16(
    uint16_t       *dst_f16,
    const uint16_t *src_f16,
    int N);

/* Causal depthwise conv1d (k=4, state_len=4) + SiLU in-place update */
void vida_avx2_conv1d_silu_update_f16(
    const uint16_t *x_in_f16,
    uint16_t       *conv_state_f16, /* [C, state_len] */
    const uint16_t *weight_f16,     /* [C, 4] */
    uint16_t       *out_f16,        /* [C] */
    int C, int state_len);

/* Fused per-head GatedDeltaNet recurrent step + RMSNormGated (16 K heads, 32 V heads, D=128) */
void vida_avx2_gdn_step_f16(
    const uint16_t *qkv_conv_f16,   /* [8192] */
    const uint16_t *z_f16,          /* [4096] */
    const uint16_t *a_f16,          /* [32] */
    const uint16_t *b_f16,          /* [32] */
    const float    *A_log,          /* [32] */
    const float    *dt_bias,        /* [32] */
    const uint16_t *norm_w_f16,     /* [128] */
    float          *state_f32,      /* [32, 128, 128] updated in-place */
    uint16_t       *out_f16,        /* [4096] */
    int num_k_heads,
    int num_v_heads,
    int head_dim,
    float eps);

/* FullAttention B=1 step (Qwen3.5 GQA + partial RoPE + sigmoid output gate) */
void vida_avx2_full_attn_step_f16(
    const uint16_t *q_proj_out_f16, /* [num_heads * 2 * head_dim] = [8192] */
    const uint16_t *k_proj_out_f16, /* [num_kv_heads * head_dim] = [1024] */
    const uint16_t *v_proj_out_f16, /* [num_kv_heads * head_dim] = [1024] */
    const uint16_t *q_norm_w_f16,   /* [head_dim] = [256] */
    const uint16_t *k_norm_w_f16,   /* [head_dim] = [256] */
    uint16_t       *k_cache_f16,    /* [max_seq, num_kv_heads, head_dim] */
    uint16_t       *v_cache_f16,    /* [max_seq, num_kv_heads, head_dim] */
    uint16_t       *attn_out_f16,   /* [num_heads * head_dim] = [4096] */
    int pos,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int rotary_dim,
    float rope_theta,
    float rms_eps);

/* Self-check routine verifying AVX2 FWHT, E2b std vs i8 idempotency, RMSNorm, and GDN */
int vida_avx2_self_check(void);

#ifdef __cplusplus
}
#endif

#endif /* VIDA_AVX2_CPU_BACKEND_H */
