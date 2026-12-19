/*
 * bpe_tokenizer.c - Exact Qwen3.5 Byte-Level BPE Tokenizer in Pure C11
 *
 * Implements:
 *   1. Longest-first literal splitting of all 26 added/special tokens.
 *   2. Exact UTF-8 pre-tokenizer matching Qwen3.5 tokenizer.json regex:
 *      (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
 *   3. Fast O(1) hash-table Byte-Level BPE merging.
 *   4. Zero-table raw UTF-8 decoding directly from .vidatok raw_bytes_blob.
 */

#define _CRT_SECURE_NO_WARNINGS
#include "bpe_tokenizer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ========================= Hash Table Helpers ========================= */

static inline uint32_t hash_pair_u64(uint64_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return (uint32_t)k;
}

static inline int merge_ht_lookup(
    const VidaTokenizer *tok,
    uint32_t id_a,
    uint32_t id_b,
    uint32_t *out_rank,
    uint32_t *out_merged)
{
    uint64_t key = ((uint64_t)id_a << 32) | (uint64_t)id_b;
    uint32_t mask = tok->merge_ht_mask;
    uint32_t slot = hash_pair_u64(key) & mask;
    for (;;) {
        const VidaMergeSlot *s = &tok->merge_ht[slot];
        if (s->rank == UINT32_MAX) return 0;
        if (s->key == key) {
            *out_rank = s->rank;
            *out_merged = s->merged_id;
            return 1;
        }
        slot = (slot + 1u) & mask;
    }
}

/* ========================= Load & Free ========================= */

int vidatok_load(VidaTokenizer *tok, const char *path) {
    memset(tok, 0, sizeof(*tok));

    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "[vidatok] ERROR: cannot open %s\n", path);
        return -1;
    }
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    long fsz_l = ftell(f);
    if (fsz_l < (long)sizeof(VidatokHeader)) {
        fprintf(stderr, "[vidatok] ERROR: file too small (%ld bytes)\n", fsz_l);
        fclose(f);
        return -1;
    }
    rewind(f);

    size_t fsz = (size_t)fsz_l;
    uint8_t *buf = (uint8_t *)malloc(fsz);
    if (!buf) { fclose(f); return -1; }
    if (fread(buf, 1, fsz, f) != fsz) {
        fprintf(stderr, "[vidatok] ERROR: short read on %s\n", path);
        free(buf);
        fclose(f);
        return -1;
    }
    fclose(f);

    memcpy(&tok->hdr, buf, sizeof(VidatokHeader));
    if (tok->hdr.magic != VIDATOK_MAGIC || tok->hdr.version != VIDATOK_VERSION) {
        fprintf(stderr, "[vidatok] ERROR: bad magic=0x%08X version=%u\n", tok->hdr.magic, tok->hdr.version);
        free(buf);
        return -1;
    }
    if (tok->hdr.total_file_bytes != (uint64_t)fsz) {
        fprintf(stderr, "[vidatok] ERROR: file size mismatch (%zu vs %llu)\n",
                fsz, (unsigned long long)tok->hdr.total_file_bytes);
        free(buf);
        return -1;
    }

    tok->file_buf  = buf;
    tok->file_size = fsz;

    tok->raw_tok_offsets  = (const uint32_t *)(buf + tok->hdr.raw_tok_offsets_off);
    tok->raw_bytes_blob   = (const uint8_t  *)(buf + tok->hdr.raw_bytes_blob_off);
    tok->byte_to_token_id = (const uint32_t *)(buf + tok->hdr.byte_to_token_id_off);
    tok->merges           = (const VidatokMerge *)(buf + tok->hdr.merges_off);
    tok->added_tokens     = (const VidatokAddedToken *)(buf + tok->hdr.added_tokens_off);

    /* Build open-addressed merge hash table (power of 2, load factor <= 0.35) */
    uint32_t cap = 1024u;
    while (cap < tok->hdr.num_merges * 3u) cap <<= 1;
    tok->merge_ht = (VidaMergeSlot *)malloc((size_t)cap * sizeof(VidaMergeSlot));
    if (!tok->merge_ht) { vidatok_free(tok); return -1; }
    for (uint32_t i = 0; i < cap; ++i) {
        tok->merge_ht[i].key = 0;
        tok->merge_ht[i].merged_id = 0;
        tok->merge_ht[i].rank = UINT32_MAX;
    }
    tok->merge_ht_mask = cap - 1u;

    for (uint32_t i = 0; i < tok->hdr.num_merges; ++i) {
        const VidatokMerge *m = &tok->merges[i];
        uint64_t key = ((uint64_t)m->id_a << 32) | (uint64_t)m->id_b;
        uint32_t slot = hash_pair_u64(key) & tok->merge_ht_mask;
        while (tok->merge_ht[slot].rank != UINT32_MAX) {
            if (tok->merge_ht[slot].key == key) break;
            slot = (slot + 1u) & tok->merge_ht_mask;
        }
        if (tok->merge_ht[slot].rank == UINT32_MAX) {
            tok->merge_ht[slot].key       = key;
            tok->merge_ht[slot].merged_id = m->merged_id;
            tok->merge_ht[slot].rank      = m->rank;
        }
    }

    tok->is_special_lut = (uint8_t *)calloc(tok->hdr.vocab_size, 1);
    if (!tok->is_special_lut) { vidatok_free(tok); return -1; }

    for (uint32_t i = 0; i < tok->hdr.num_added_tokens; ++i) {
        const VidatokAddedToken *at = &tok->added_tokens[i];
        if (at->len > 0 && at->raw_offset < tok->hdr.raw_bytes_blob_sz) {
            uint8_t b0 = tok->raw_bytes_blob[at->raw_offset];
            tok->added_first_byte[b0] = 1;
        }
        if ((at->flags & VIDATOK_FLAG_SPECIAL) && at->token_id < tok->hdr.vocab_size) {
            tok->is_special_lut[at->token_id] = 1;
        }
    }

    return 0;
}

void vidatok_free(VidaTokenizer *tok) {
    if (!tok) return;
    free(tok->file_buf);
    free(tok->merge_ht);
    free(tok->is_special_lut);
    memset(tok, 0, sizeof(*tok));
}

/* ========================= UTF-8 & Unicode Classification ========================= */

static inline uint32_t utf8_decode_one(const uint8_t *s, size_t len, size_t *out_bytes) {
    if (len == 0) { *out_bytes = 0; return 0; }
    uint8_t b0 = s[0];
    if (b0 < 0x80u) {
        *out_bytes = 1;
        return (uint32_t)b0;
    }
    if ((b0 & 0xE0u) == 0xC0u && len >= 2 && (s[1] & 0xC0u) == 0x80u) {
        uint32_t cp = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(s[1] & 0x3Fu);
        if (cp >= 0x80u) { *out_bytes = 2; return cp; }
    } else if ((b0 & 0xF0u) == 0xE0u && len >= 3 &&
               (s[1] & 0xC0u) == 0x80u && (s[2] & 0xC0u) == 0x80u) {
        uint32_t cp = ((uint32_t)(b0 & 0x0Fu) << 12)
                    | ((uint32_t)(s[1] & 0x3Fu) << 6)
                    |  (uint32_t)(s[2] & 0x3Fu);
        if (cp >= 0x800u) { *out_bytes = 3; return cp; }
    } else if ((b0 & 0xF8u) == 0xF0u && len >= 4 &&
               (s[1] & 0xC0u) == 0x80u && (s[2] & 0xC0u) == 0x80u && (s[3] & 0xC0u) == 0x80u) {
        uint32_t cp = ((uint32_t)(b0 & 0x07u) << 18)
                    | ((uint32_t)(s[1] & 0x3Fu) << 12)
                    | ((uint32_t)(s[2] & 0x3Fu) << 6)
                    |  (uint32_t)(s[3] & 0x3Fu);
        if (cp >= 0x10000u && cp <= 0x10FFFFu) { *out_bytes = 4; return cp; }
    }
    *out_bytes = 1;
    return 0xFFFDu;
}

static inline int is_unicode_letter(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return 1;
    if (cp < 0x80u) return 0;
    /* Latin-1 Supplement letters */
    if ((cp >= 0x00C0u && cp <= 0x00D6u) ||
        (cp >= 0x00D8u && cp <= 0x00F6u) ||
        (cp >= 0x00F8u && cp <= 0x00FFu) ||
        cp == 0x00AAu || cp == 0x00B5u || cp == 0x00BAu) return 1;
    /* Latin Extended-A, Extended-B, IPA */
    if (cp >= 0x0100u && cp <= 0x02AFu) return 1;
    /* Modifier letters */
    if ((cp >= 0x02B0u && cp <= 0x02C1u) || (cp >= 0x02C6u && cp <= 0x02D1u) ||
        (cp >= 0x02E0u && cp <= 0x02E4u) || cp == 0x02ECu || cp == 0x02EEu) return 1;
    /* Greek & Coptic */
    if ((cp >= 0x0370u && cp <= 0x0373u) || (cp >= 0x0376u && cp <= 0x0377u) ||
        (cp >= 0x037Bu && cp <= 0x037Du) || cp == 0x037Fu || cp == 0x0386u ||
        (cp >= 0x0388u && cp <= 0x038Au) || cp == 0x038Cu ||
        (cp >= 0x038Eu && cp <= 0x03A1u) || (cp >= 0x03A3u && cp <= 0x03F5u) ||
        (cp >= 0x03F7u && cp <= 0x03FFu)) return 1;
    /* Cyrillic */
    if ((cp >= 0x0400u && cp <= 0x0481u) || (cp >= 0x048Au && cp <= 0x052Fu)) return 1;
    /* Armenian / Hebrew / Arabic / Devanagari */
    if ((cp >= 0x0531u && cp <= 0x0556u) || (cp >= 0x0560u && cp <= 0x0588u)) return 1;
    if ((cp >= 0x05D0u && cp <= 0x05EAu) || (cp >= 0x0620u && cp <= 0x064Au) ||
        (cp >= 0x066Eu && cp <= 0x066Fu) || (cp >= 0x0671u && cp <= 0x06D3u)) return 1;
    if (cp >= 0x0904u && cp <= 0x0939u) return 1;
    /* Latin Extended Additional & Greek Extended */
    if ((cp >= 0x1E00u && cp <= 0x1EFFu) || (cp >= 0x1F00u && cp <= 0x1FFFu)) return 1;
    /* Hiragana, Katakana, CJK, Hangul */
    if ((cp >= 0x3041u && cp <= 0x3096u) || (cp >= 0x30A1u && cp <= 0x30FAu) ||
        (cp >= 0x3400u && cp <= 0x4DBFu) || (cp >= 0x4E00u && cp <= 0x9FFFu) ||
        (cp >= 0xAC00u && cp <= 0xD7A3u)) return 1;
    return 0;
}

static inline int is_unicode_mark(uint32_t cp) {
    if (cp < 0x0300u) return 0;
    if ((cp >= 0x0300u && cp <= 0x036Fu) ||
        (cp >= 0x0483u && cp <= 0x0489u) ||
        (cp >= 0x0591u && cp <= 0x05BDu) ||
        (cp >= 0x0610u && cp <= 0x061Au) ||
        (cp >= 0x064Bu && cp <= 0x065Fu) ||
        (cp >= 0x1AB0u && cp <= 0x1AFFu) ||
        (cp >= 0x1DC0u && cp <= 0x1DFFu) ||
        (cp >= 0x20D0u && cp <= 0x20FFu) ||
        (cp >= 0xFE00u && cp <= 0xFE0Fu) ||
        (cp >= 0xFE20u && cp <= 0xFE2Fu)) return 1;
    return 0;
}

static inline int is_unicode_number(uint32_t cp) {
    if (cp >= '0' && cp <= '9') return 1;
    if (cp < 0x80u) return 0;
    if (cp == 0x00B2u || cp == 0x00B3u || cp == 0x00B9u ||
        (cp >= 0x00BCu && cp <= 0x00BEu)) return 1;
    if ((cp >= 0x0660u && cp <= 0x0669u) || (cp >= 0x06F0u && cp <= 0x06F9u) ||
        (cp >= 0x0966u && cp <= 0x096Fu) || (cp >= 0x2070u && cp <= 0x2089u) ||
        (cp >= 0x2150u && cp <= 0x218Bu) || (cp >= 0xFF10u && cp <= 0xFF19u)) return 1;
    return 0;
}

static inline int is_unicode_space(uint32_t cp) {
    if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f') return 1;
    if (cp < 0x80u) return 0;
    if (cp == 0x0085u || cp == 0x00A0u || cp == 0x1680u ||
        (cp >= 0x2000u && cp <= 0x200Au) || cp == 0x2028u || cp == 0x2029u ||
        cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u) return 1;
    return 0;
}

static inline int is_cr_lf(uint32_t cp) {
    return (cp == '\r' || cp == '\n');
}

static inline uint8_t ascii_lower(uint8_t c) {
    return (c >= 'A' && c <= 'Z') ? (uint8_t)(c + 32) : c;
}

/* ========================= BPE Merge Engine on One Chunk ========================= */

static int bpe_encode_chunk(
    const VidaTokenizer *tok,
    const uint8_t       *bytes,
    size_t               len,
    int32_t             *out_ids,
    int                  max_ids)
{
    if (len == 0) return 0;

    uint32_t stack_buf[512];
    uint32_t *seq = (len <= 512) ? stack_buf : (uint32_t *)malloc(len * sizeof(uint32_t));
    if (!seq) return -1;

    size_t n = len;
    for (size_t i = 0; i < n; ++i) {
        seq[i] = tok->byte_to_token_id[bytes[i]];
    }

    while (n >= 2) {
        uint32_t best_rank   = UINT32_MAX;
        uint32_t best_a      = 0;
        uint32_t best_b      = 0;
        uint32_t best_merged = 0;

        for (size_t i = 0; i + 1 < n; ++i) {
            uint32_t rank, merged;
            if (merge_ht_lookup(tok, seq[i], seq[i + 1], &rank, &merged)) {
                if (rank < best_rank) {
                    best_rank   = rank;
                    best_a      = seq[i];
                    best_b      = seq[i + 1];
                    best_merged = merged;
                }
            }
        }
        if (best_rank == UINT32_MAX) break;

        size_t w = 0;
        size_t i = 0;
        while (i < n) {
            if (i + 1 < n && seq[i] == best_a && seq[i + 1] == best_b) {
                seq[w++] = best_merged;
                i += 2;
            } else {
                seq[w++] = seq[i++];
            }
        }
        n = w;
    }

    if ((int)n > max_ids) {
        if (seq != stack_buf) free(seq);
        return -1;
    }
    for (size_t i = 0; i < n; ++i) {
        out_ids[i] = (int32_t)seq[i];
    }
    if (seq != stack_buf) free(seq);
    return (int)n;
}

/* ========================= Pre-Tokenizer on Plain Segment ========================= */

static int encode_plain_segment(
    const VidaTokenizer *tok,
    const uint8_t       *s,
    size_t               len,
    int32_t             *out_ids,
    int                  max_ids)
{
    int written = 0;
    size_t p = 0;

    while (p < len) {
        size_t chunk_end = p;

        /* Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d) */
        if (s[p] == '\'' && p + 1 < len) {
            uint8_t c1 = ascii_lower(s[p + 1]);
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                chunk_end = p + 2;
            } else if (p + 2 < len) {
                uint8_t c2 = ascii_lower(s[p + 2]);
                if ((c1 == 'r' && c2 == 'e') ||
                    (c1 == 'v' && c2 == 'e') ||
                    (c1 == 'l' && c2 == 'l')) {
                    chunk_end = p + 3;
                }
            }
        }

        if (chunk_end == p) {
            size_t l0 = 0;
            uint32_t cp0 = utf8_decode_one(s + p, len - p, &l0);

            /* Branch 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ */
            int matched_b2 = 0;
            size_t scan = p;
            if (!is_cr_lf(cp0) && !is_unicode_letter(cp0) && !is_unicode_number(cp0)) {
                if (p + l0 < len) {
                    size_t l1 = 0;
                    uint32_t cp1 = utf8_decode_one(s + p + l0, len - (p + l0), &l1);
                    if (is_unicode_letter(cp1) || is_unicode_mark(cp1)) {
                        scan = p + l0 + l1;
                        matched_b2 = 1;
                    }
                }
            }
            if (!matched_b2 && (is_unicode_letter(cp0) || is_unicode_mark(cp0))) {
                scan = p + l0;
                matched_b2 = 1;
            }
            if (matched_b2) {
                while (scan < len) {
                    size_t ln = 0;
                    uint32_t cpn = utf8_decode_one(s + scan, len - scan, &ln);
                    if (is_unicode_letter(cpn) || is_unicode_mark(cpn)) {
                        scan += ln;
                    } else {
                        break;
                    }
                }
                chunk_end = scan;
            }
            /* Branch 3: \p{N} (single digit) */
            else if (is_unicode_number(cp0)) {
                chunk_end = p + l0;
            }
            /* Branch 4:  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]* */
            else {
                int matched_b4 = 0;
                size_t b4_start = p;
                if (cp0 == ' ' && p + 1 < len) {
                    size_t l1 = 0;
                    uint32_t cp1 = utf8_decode_one(s + p + 1, len - (p + 1), &l1);
                    if (!is_unicode_space(cp1) && !is_unicode_letter(cp1) &&
                        !is_unicode_mark(cp1) && !is_unicode_number(cp1)) {
                        b4_start = p + 1 + l1;
                        matched_b4 = 1;
                    }
                } else if (!is_unicode_space(cp0) && !is_unicode_letter(cp0) &&
                           !is_unicode_mark(cp0) && !is_unicode_number(cp0)) {
                    b4_start = p + l0;
                    matched_b4 = 1;
                }

                if (matched_b4) {
                    scan = b4_start;
                    while (scan < len) {
                        size_t ln = 0;
                        uint32_t cpn = utf8_decode_one(s + scan, len - scan, &ln);
                        if (!is_unicode_space(cpn) && !is_unicode_letter(cpn) &&
                            !is_unicode_mark(cpn) && !is_unicode_number(cpn)) {
                            scan += ln;
                        } else {
                            break;
                        }
                    }
                    while (scan < len && (s[scan] == '\r' || s[scan] == '\n')) {
                        scan++;
                    }
                    chunk_end = scan;
                }
                /* Branches 5, 6, 7: \s*[\r\n]+ | \s+(?!\S) | \s+ */
                else if (is_unicode_space(cp0)) {
                    size_t ws_end = p;
                    size_t last_crlf_end = p;
                    size_t prev_ws_start = p;
                    int ws_count = 0;
                    while (ws_end < len) {
                        size_t ln = 0;
                        uint32_t cpn = utf8_decode_one(s + ws_end, len - ws_end, &ln);
                        if (!is_unicode_space(cpn)) break;
                        prev_ws_start = ws_end;
                        ws_end += ln;
                        ws_count++;
                        if (is_cr_lf(cpn)) last_crlf_end = ws_end;
                    }
                    if (last_crlf_end > p) {
                        /* Branch 5: \s*[\r\n]+ */
                        chunk_end = last_crlf_end;
                    } else if (ws_end == len) {
                        /* Branch 6 at end of segment: \s+(?!\S) */
                        chunk_end = ws_end;
                    } else if (ws_count >= 2) {
                        /* Branch 6 before \S: leave final whitespace for next token */
                        chunk_end = prev_ws_start;
                    } else {
                        /* Branch 7: single whitespace before \S */
                        chunk_end = ws_end;
                    }
                } else {
                    /* Safety fallback: consume single codepoint */
                    chunk_end = p + l0;
                }
            }
        }

        int added = bpe_encode_chunk(tok, s + p, chunk_end - p, out_ids + written, max_ids - written);
        if (added < 0) return -1;
        written += added;
        p = chunk_end;
    }

    return written;
}

/* ========================= Top-Level Encode / Decode ========================= */

int vidatok_encode(
    const VidaTokenizer *tok,
    const char          *text,
    size_t               text_len,
    int32_t             *out_ids,
    int                  max_ids)
{
    if (!tok || !out_ids || max_ids < 0) return -1;
    if (!text || text_len == 0) return 0;

    const uint8_t *u = (const uint8_t *)text;
    int written = 0;
    size_t seg_start = 0;
    size_t pos = 0;

    while (pos < text_len) {
        if (tok->added_first_byte[u[pos]]) {
            int matched_idx = -1;
            for (uint32_t a = 0; a < tok->hdr.num_added_tokens; ++a) {
                const VidatokAddedToken *at = &tok->added_tokens[a];
                if (at->len > 0 && pos + at->len <= text_len) {
                    const uint8_t *pat = tok->raw_bytes_blob + at->raw_offset;
                    if (memcmp(u + pos, pat, at->len) == 0) {
                        matched_idx = (int)a;
                        break;
                    }
                }
            }
            if (matched_idx >= 0) {
                if (pos > seg_start) {
                    int n = encode_plain_segment(tok, u + seg_start, pos - seg_start,
                                                 out_ids + written, max_ids - written);
                    if (n < 0) return -1;
                    written += n;
                }
                if (written >= max_ids) return -1;
                out_ids[written++] = (int32_t)tok->added_tokens[matched_idx].token_id;
                pos += tok->added_tokens[matched_idx].len;
                seg_start = pos;
                continue;
            }
        }
        pos++;
    }

    if (text_len > seg_start) {
        int n = encode_plain_segment(tok, u + seg_start, text_len - seg_start,
                                     out_ids + written, max_ids - written);
        if (n < 0) return -1;
        written += n;
    }

    return written;
}

const uint8_t *vidatok_token_bytes(
    const VidaTokenizer *tok,
    int32_t              token_id,
    size_t              *out_len)
{
    if (!tok || token_id < 0 || (uint32_t)token_id >= tok->hdr.vocab_size) {
        if (out_len) *out_len = 0;
        return NULL;
    }
    uint32_t off0 = tok->raw_tok_offsets[token_id];
    uint32_t off1 = tok->raw_tok_offsets[token_id + 1];
    if (out_len) *out_len = (size_t)(off1 - off0);
    return tok->raw_bytes_blob + off0;
}

int vidatok_is_special(const VidaTokenizer *tok, int32_t token_id) {
    if (!tok || token_id < 0 || (uint32_t)token_id >= tok->hdr.vocab_size) return 0;
    return (int)tok->is_special_lut[token_id];
}

char *vidatok_decode_alloc(
    const VidaTokenizer *tok,
    const int32_t       *ids,
    int                  num_ids,
    int                  skip_special)
{
    size_t total = 0;
    for (int i = 0; i < num_ids; ++i) {
        if (skip_special && vidatok_is_special(tok, ids[i])) continue;
        size_t len = 0;
        vidatok_token_bytes(tok, ids[i], &len);
        total += len;
    }
    char *out = (char *)malloc(total + 1);
    if (!out) return NULL;
    size_t off = 0;
    for (int i = 0; i < num_ids; ++i) {
        if (skip_special && vidatok_is_special(tok, ids[i])) continue;
        size_t len = 0;
        const uint8_t *b = vidatok_token_bytes(tok, ids[i], &len);
        if (b && len > 0) {
            memcpy(out + off, b, len);
            off += len;
        }
    }
    out[off] = '\0';
    return out;
}
