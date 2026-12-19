#ifndef VIDA_BPE_TOKENIZER_H
#define VIDA_BPE_TOKENIZER_H

#include <stdint.h>
#include <stddef.h>
#include "vidac_format.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct VidaMergeSlot {
    uint64_t key;       /* ((uint64_t)id_a << 32) | id_b */
    uint32_t merged_id;
    uint32_t rank;      /* UINT32_MAX means empty slot */
} VidaMergeSlot;

typedef struct VidaTokenizer {
    VidatokHeader      hdr;
    uint8_t           *file_buf;         /* Owned heap buffer holding entire .vidatok */
    size_t             file_size;

    const uint32_t          *raw_tok_offsets;  /* [vocab_size + 1] */
    const uint8_t           *raw_bytes_blob;
    const uint32_t          *byte_to_token_id; /* [256] */
    const VidatokMerge      *merges;           /* [num_merges] */
    const VidatokAddedToken *added_tokens;     /* [num_added_tokens], sorted longest-first */

    /* Fast O(1) open-addressed merge hash table */
    VidaMergeSlot     *merge_ht;
    uint32_t           merge_ht_mask;

    /* Fast first-byte filter for added/special tokens */
    uint8_t            added_first_byte[256];
    /* Fast lookup for whether token_id is a special token */
    uint8_t           *is_special_lut;   /* [vocab_size] */
} VidaTokenizer;

/* Load .vidatok from disk and construct O(1) BPE merge hash table. Returns 0 on success. */
int vidatok_load(VidaTokenizer *tok, const char *path);

/* Free all memory owned by VidaTokenizer. */
void vidatok_free(VidaTokenizer *tok);

/* Encode UTF-8 text[0..text_len) into out_ids[0..max_ids).
 * Returns number of tokens written, or -1 on error/overflow. */
int vidatok_encode(
    const VidaTokenizer *tok,
    const char          *text,
    size_t               text_len,
    int32_t             *out_ids,
    int                  max_ids);

/* Return pointer and byte length of raw decoded UTF-8 bytes for token_id. */
const uint8_t *vidatok_token_bytes(
    const VidaTokenizer *tok,
    int32_t              token_id,
    size_t              *out_len);

/* Return 1 if token_id is marked VIDATOK_FLAG_SPECIAL, else 0. */
int vidatok_is_special(const VidaTokenizer *tok, int32_t token_id);

/* Decode a sequence of token IDs into a newly allocated NUL-terminated UTF-8 string (caller frees). */
char *vidatok_decode_alloc(
    const VidaTokenizer *tok,
    const int32_t       *ids,
    int                  num_ids,
    int                  skip_special);

#ifdef __cplusplus
}
#endif

#endif /* VIDA_BPE_TOKENIZER_H */
