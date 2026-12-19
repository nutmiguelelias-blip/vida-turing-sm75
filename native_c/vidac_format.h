#ifndef VIDAC_FORMAT_H
#define VIDAC_FORMAT_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 1. VIDA-Turing v0.4.2 Binary Checkpoint Format (.vidac)
 *    Single 64-byte-aligned mmap-ready binary file for Qwen3.5-4B.
 * ============================================================================ */

#define VIDAC_MAGIC         0x56494443U /* "VIDC" */
#define VIDAC_VERSION       402U
#define VIDAC_ALIGN         64U
#define VIDAC_MAX_LAYERS    32U

typedef enum VidacKind {
    VIDAC_E2B  = 1U, /* off[0]=packed_int3 [M,(K/32)*3] u32, off[1]=tile_sel [M,K/256] u32,
                      * off[2]=scales_s1 [M,K/256] u16(fp16), off[3]=ladder_idx [(M*(K/256)+1)/2] u8 */
    VIDAC_INT4 = 2U, /* off[0]=packed_int4 [M,K/8] u32, off[1]=scales [M,K/64] u16(fp16) */
    VIDAC_FP16 = 3U, /* off[0]=raw fp16 [M*K] u16 */
    VIDAC_FP32 = 4U  /* off[0]=raw fp32 [M*K] f32 */
} VidacKind;

typedef enum VidacRole {
    ROLE_EMBED_INT4     = 0U,  /* layer_idx=-1, VIDAC_INT4, M=248320, K=2560 (tied lm_head) */
    ROLE_FINAL_NORM     = 1U,  /* layer_idx=-1, VIDAC_FP16, M=2560,   K=1    */
    ROLE_INPUT_NORM     = 2U,  /* layer 0..31,  VIDAC_FP16, M=2560,   K=1    */
    ROLE_POST_ATTN_NORM = 3U,  /* layer 0..31,  VIDAC_FP16, M=2560,   K=1    */
    ROLE_MLP_GATE       = 4U,  /* layer 0..31,  VIDAC_E2B,  M=9216,   K=2560 */
    ROLE_MLP_UP         = 5U,  /* layer 0..31,  VIDAC_E2B,  M=9216,   K=2560 */
    ROLE_MLP_DOWN       = 6U,  /* layer 0..31,  VIDAC_E2B,  M=2560,   K=9216 */
    ROLE_LIN_IN_QKV     = 7U,  /* linear layer, VIDAC_E2B,  M=8192,   K=2560 */
    ROLE_LIN_IN_Z       = 8U,  /* linear layer, VIDAC_E2B,  M=4096,   K=2560 */
    ROLE_LIN_IN_A       = 9U,  /* linear layer, VIDAC_FP16, M=32,     K=2560 */
    ROLE_LIN_IN_B       = 10U, /* linear layer, VIDAC_FP16, M=32,     K=2560 */
    ROLE_LIN_CONV1D     = 11U, /* linear layer, VIDAC_FP16, M=8192,   K=4    (squeezed [8192,1,4]->[8192,4]) */
    ROLE_LIN_ALOG       = 12U, /* linear layer, VIDAC_FP32, M=32,     K=1    */
    ROLE_LIN_DTBIAS     = 13U, /* linear layer, VIDAC_FP32, M=32,     K=1    */
    ROLE_LIN_NORM       = 14U, /* linear layer, VIDAC_FP16, M=128,    K=1    */
    ROLE_LIN_OUT        = 15U, /* linear layer, VIDAC_E2B,  M=2560,   K=4096 */
    ROLE_FA_Q           = 16U, /* full-attn,    VIDAC_E2B,  M=8192,   K=2560 ([16, 2*256] Q+gate) */
    ROLE_FA_K           = 17U, /* full-attn,    VIDAC_E2B,  M=1024,   K=2560 */
    ROLE_FA_V           = 18U, /* full-attn,    VIDAC_E2B,  M=1024,   K=2560 */
    ROLE_FA_O           = 19U, /* full-attn,    VIDAC_E2B,  M=2560,   K=4096 */
    ROLE_FA_QNORM       = 20U, /* full-attn,    VIDAC_FP16, M=256,    K=1    */
    ROLE_FA_KNORM       = 21U, /* full-attn,    VIDAC_FP16, M=256,    K=1    */
    ROLE_COUNT          = 22U
} VidacRole;

#pragma pack(push, 1)

typedef struct VidacHeader {
    uint32_t magic;                             /* 0x56494443 ("VIDC") */
    uint32_t version;                           /* 402 */
    uint32_t vocab_size;                        /* 248320 */
    uint32_t hidden_size;                       /* 2560 */
    uint32_t intermediate_size;                 /* 9216 */
    uint32_t num_layers;                        /* 32 */
    uint32_t num_attn_heads;                    /* 16 */
    uint32_t num_kv_heads;                      /* 4 */
    uint32_t attn_head_dim;                     /* 256 */
    uint32_t rotary_dim;                        /* 64 */
    uint32_t lin_k_heads;                       /* 16 */
    uint32_t lin_v_heads;                       /* 32 */
    uint32_t lin_head_dim;                      /* 128 */
    uint32_t conv_kernel;                       /* 4 */
    uint32_t eos_token_id;                      /* 248044 */
    uint32_t im_start_id;                       /* 248045 */
    uint32_t im_end_id;                         /* 248046 */
    uint32_t think_start_id;                    /* 248068 */
    uint32_t think_end_id;                      /* 248069 */
    float    rms_eps;                           /* 1e-6f */
    float    rope_theta;                        /* 10000000.0f */
    uint32_t num_tensors;                       /* 426 for 32-layer Qwen3.5-4B */
    uint64_t desc_offset;                       /* byte offset of VidacTensorDesc[num_tensors] (256) */
    uint64_t data_offset;                       /* 64-byte aligned start of tensor payloads */
    uint64_t total_file_bytes;                  /* exact expected file size in bytes */
    uint8_t  layer_is_full_attn[VIDAC_MAX_LAYERS]; /* 1 if full_attention (3,7,11,15,19,23,27,31), 0 if linear */
    uint8_t  reserved[112];                     /* zero-padded to exact 256 bytes */
} VidacHeader;

typedef struct VidacTensorDesc {
    int32_t  layer_idx; /* -1 for global (embed_tokens / final_norm), 0..31 for layers */
    uint32_t role_id;   /* VidacRole */
    uint32_t kind;      /* VidacKind */
    uint32_t M;         /* rows (or vector length) */
    uint32_t K;         /* cols (or 1 for 1D vectors) */
    uint32_t pad0;      /* 0 */
    uint64_t off[4];    /* absolute 64-byte-aligned file offsets for sub-buffers (0 if unused) */
    uint64_t sz[4];     /* exact byte sizes for sub-buffers (0 if unused) */
    uint64_t reserved;  /* 0 (pads struct to 96 bytes) */
} VidacTensorDesc;

/* ============================================================================
 * 2. Qwen3.5 Pure-C Byte-Level BPE Tokenizer Format (.vidatok)
 *
 * Pre-tokenization & Normalization notes from Qwen3.5 tokenizer.json:
 *   - Normalizer: NFC
 *   - Special/Added tokens (26 entries, sorted longest-first in added_tokens):
 *     Must be matched and split literally BEFORE regex pre-tokenization.
 *     IDs 248044..248057 have special=1, IDs 248058..248069 (including <think>,
 *     </think>, <tool_call>, etc.) have special=0 but are still added_tokens
 *     matched verbatim before BPE.
 *   - Pre-tokenizer regex (Split, Isolated):
 *     (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
 *   - Byte-Level encoding:
 *     For each pre-tokenized UTF-8 chunk of raw bytes b[0..n-1]:
 *       1) Initialize token sequence: seq[i] = byte_to_token_id[b[i]].
 *       2) Repeatedly merge adjacent pair (seq[i], seq[i+1]) with minimum
 *          merge rank from `merges` table until no pair is mergeable.
 *   - Decoding:
 *     For ANY token id in 0..vocab_size-1, its exact decoded raw UTF-8 bytes
 *     (with GPT-2 byte-level unicode ALREADY translated back to raw 0..255 bytes!)
 *     are at:
 *       ptr = raw_bytes_blob + raw_tok_offsets[id]
 *       len = raw_tok_offsets[id + 1] - raw_tok_offsets[id]
 * ============================================================================ */

#define VIDATOK_MAGIC       0x56544F4BU /* "VTOK" */
#define VIDATOK_VERSION     1U

#define VIDATOK_FLAG_SPECIAL    (1U << 0)
#define VIDATOK_FLAG_LSTRIP     (1U << 1)
#define VIDATOK_FLAG_RSTRIP     (1U << 2)
#define VIDATOK_FLAG_NORMALIZED (1U << 3)

typedef struct VidatokHeader {
    uint32_t magic;                 /* 0x56544F4B ("VTOK") */
    uint32_t version;               /* 1 */
    uint32_t vocab_size;            /* 248320 (model embedding vocab size) */
    uint32_t num_base_vocab;        /* 248044 (base BPE tokens 0..248043) */
    uint32_t num_merges;            /* 247587 */
    uint32_t num_added_tokens;      /* 26 (sorted longest-first by byte length) */
    uint32_t eos_token_id;          /* 248044 */
    uint32_t im_start_id;           /* 248045 */
    uint32_t im_end_id;             /* 248046 */
    uint32_t think_start_id;        /* 248068 */
    uint32_t think_end_id;          /* 248069 */
    uint32_t pad0;                  /* 0 */
    uint64_t raw_tok_offsets_off;   /* uint32_t[vocab_size + 1] offsets into raw_bytes_blob */
    uint64_t raw_bytes_blob_off;    /* contiguous raw decoded UTF-8 bytes for all tokens */
    uint64_t raw_bytes_blob_sz;     /* byte size of raw_bytes_blob */
    uint64_t byte_to_token_id_off;  /* uint32_t[256] single raw byte (0..255) -> base token ID */
    uint64_t merges_off;            /* VidatokMerge[num_merges] */
    uint64_t added_tokens_off;      /* VidatokAddedToken[num_added_tokens] (sorted longest-first) */
    uint64_t total_file_bytes;      /* exact expected file size */
    uint8_t  reserved[24];          /* zero-padded to exact 128 bytes */
} VidatokHeader;

typedef struct VidatokMerge {
    uint32_t id_a;
    uint32_t id_b;
    uint32_t merged_id;
    uint32_t rank;                  /* 0 .. num_merges-1 (lower rank = higher priority) */
} VidatokMerge;

typedef struct VidatokAddedToken {
    uint32_t token_id;
    uint32_t raw_offset;            /* byte offset into raw_bytes_blob */
    uint32_t len;                   /* byte length of literal UTF-8 token text */
    uint32_t flags;                 /* VIDATOK_FLAG_* */
} VidatokAddedToken;

/* ============================================================================
 * 3. Golden Parity Reference Format (golden_parity.bin)
 *    Exact HF AutoTokenizer IDs for 16 prompts (4 TEST-A + 12 TEST-B)
 *    plus Python v0.4.2 32-layer TEST-A NLL/PPL and last-token FP32 logits.
 * ============================================================================ */

#define VIDAGOLD_MAGIC      0x56474C44U /* "VGLD" */
#define VIDAGOLD_VERSION    1U
#define VIDAGOLD_NUM_TEST_A 4U

typedef struct VidacGoldenPromptDesc {
    uint32_t prompt_idx;            /* 0..15 */
    uint32_t group_id;              /* 0 = TEST_A, 1 = TEST_B */
    uint32_t text_offset;           /* offset into utf8_text_blob */
    uint32_t text_len;              /* byte length of UTF-8 prompt text */
    uint32_t ids_offset;            /* index into int32_t token_ids_blob */
    uint32_t num_tokens;            /* number of HF token IDs for this prompt */
    int32_t  ref_last_argmax;       /* Python v0.4.2 argmax on last token (-1 if not evaluated) */
    uint32_t ref_pred_tokens;       /* num_tokens - 1 for TEST_A, else 0 */
    double   ref_prompt_nll;        /* Python v0.4.2 mean NLL on this prompt (0.0 if TEST_B) */
} VidacGoldenPromptDesc;

typedef struct VidacGoldenHeader {
    uint32_t magic;                 /* 0x56474C44 ("VGLD") */
    uint32_t version;               /* 1 */
    uint32_t num_prompts;           /* 16 (4 TEST_A + 12 TEST_B) */
    uint32_t num_test_a;            /* 4 */
    uint32_t num_logit_prompts;     /* 4 (last-token FP32 logits for TEST_A[0..3]) */
    uint32_t vocab_size;            /* 248320 */
    uint32_t ref_total_pred_tokens; /* sum of (len-1) over TEST_A prompts */
    uint32_t pad0;                  /* 0 */
    double   ref_test_a_mean_nll;   /* exact Python v0.4.2 mean NLL on TEST_A */
    double   ref_test_a_ppl;        /* exact Python v0.4.2 PPL = exp(mean_nll) on TEST_A */
    uint64_t prompt_descs_off;      /* VidacGoldenPromptDesc[num_prompts] */
    uint64_t utf8_text_blob_off;    /* contiguous UTF-8 prompt strings */
    uint64_t utf8_text_blob_sz;     /* byte size of utf8_text_blob */
    uint64_t token_ids_blob_off;    /* contiguous int32_t token IDs */
    uint64_t token_ids_blob_count;  /* total count of int32_t elements */
    uint64_t logits_fp32_off;       /* 64-byte aligned float[num_logit_prompts * vocab_size] */
    uint64_t total_file_bytes;      /* exact expected file size */
    uint8_t  reserved[24];          /* zero-padded to exact 128 bytes */
} VidacGoldenHeader;

#pragma pack(pop)

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(VidacHeader) == 256, "VidacHeader must be 256 bytes");
_Static_assert(sizeof(VidacTensorDesc) == 96, "VidacTensorDesc must be 96 bytes");
_Static_assert(sizeof(VidatokHeader) == 128, "VidatokHeader must be 128 bytes");
_Static_assert(sizeof(VidatokMerge) == 16, "VidatokMerge must be 16 bytes");
_Static_assert(sizeof(VidatokAddedToken) == 16, "VidatokAddedToken must be 16 bytes");
_Static_assert(sizeof(VidacGoldenHeader) == 128, "VidacGoldenHeader must be 128 bytes");
_Static_assert(sizeof(VidacGoldenPromptDesc) == 40, "VidacGoldenPromptDesc must be 40 bytes");
#endif

#ifdef __cplusplus
}
#endif

#endif /* VIDAC_FORMAT_H */
