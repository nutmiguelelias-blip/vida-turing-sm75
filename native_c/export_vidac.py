"""
export_vidac.py - Pure-C Exporter for VIDA-Turing v0.4.2 (Qwen3.5-4B)

Generates in native_c/ or the selected destination.
  1. qwen35_4b_v4.vidac   (~1.66 GiB single 64-byte-aligned mmap-ready binary checkpoint)
  2. qwen35_bpe.vidatok   (compact binary BPE vocab + merges + added tokens for pure-C)
  3. golden_parity.bin    (16 prompts HF token IDs + Python v0.4.2 32-layer TEST-A NLL/PPL & logits)
  4. golden_parity.json   (human-readable parity summary & token IDs)

NEVER modifies existing checkpoints or Python files outside native_c\\.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import struct
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if WORKSPACE_DIR not in sys.path:
    sys.path.insert(0, WORKSPACE_DIR)

DEFAULT_OUT = os.path.join(WORKSPACE_DIR, "native_c")
DEFAULT_CKPT = os.path.join(WORKSPACE_DIR, "compressed_qwen35_4b", "vida_v4_cal_v2")
HF_ROOT = os.environ.get("HF_HOME", os.path.join(WORKSPACE_DIR, ".cache", "hf"))
DEFAULT_SNAPSHOT = os.path.join(
    os.environ.get("HF_HUB_CACHE", os.path.join(HF_ROOT, "hub")),
    "models--Qwen--Qwen3.5-4B", "snapshots", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
)


def configure_paths(checkpoint: str, snapshot: str, out_dir: str) -> None:
    """Calcula las rutas una sola vez para las tres etapas de exportación."""
    global CKPT_DIR, EMBED_PT_PATH, SNAPSHOT_DIR, TOKENIZER_JSON_PATH, CONFIG_JSON_PATH
    global NATIVE_C_DIR, VIDAC_PATH, VIDATOK_PATH, GOLDEN_BIN_PATH, GOLDEN_JSON_PATH
    CKPT_DIR = os.path.abspath(checkpoint)
    EMBED_PT_PATH = os.path.join(CKPT_DIR, "embed_and_norm_int4_v4.pt")
    SNAPSHOT_DIR = os.path.abspath(snapshot)
    TOKENIZER_JSON_PATH = os.path.join(SNAPSHOT_DIR, "tokenizer.json")
    CONFIG_JSON_PATH = os.path.join(SNAPSHOT_DIR, "config.json")
    NATIVE_C_DIR = os.path.abspath(out_dir)
    VIDAC_PATH = os.path.join(NATIVE_C_DIR, "qwen35_4b_v4.vidac")
    VIDATOK_PATH = os.path.join(NATIVE_C_DIR, "qwen35_bpe.vidatok")
    GOLDEN_BIN_PATH = os.path.join(NATIVE_C_DIR, "golden_parity.bin")
    GOLDEN_JSON_PATH = os.path.join(NATIVE_C_DIR, "golden_parity.json")


configure_paths(DEFAULT_CKPT, DEFAULT_SNAPSHOT, DEFAULT_OUT)

# Constants matching vidac_format.h EXACTLY
VIDAC_MAGIC = 0x56494443
VIDAC_VERSION = 402
VIDAC_ALIGN = 64

VIDAC_E2B = 1
VIDAC_INT4 = 2
VIDAC_FP16 = 3
VIDAC_FP32 = 4

ROLE_EMBED_INT4 = 0
ROLE_FINAL_NORM = 1
ROLE_INPUT_NORM = 2
ROLE_POST_ATTN_NORM = 3
ROLE_MLP_GATE = 4
ROLE_MLP_UP = 5
ROLE_MLP_DOWN = 6
ROLE_LIN_IN_QKV = 7
ROLE_LIN_IN_Z = 8
ROLE_LIN_IN_A = 9
ROLE_LIN_IN_B = 10
ROLE_LIN_CONV1D = 11
ROLE_LIN_ALOG = 12
ROLE_LIN_DTBIAS = 13
ROLE_LIN_NORM = 14
ROLE_LIN_OUT = 15
ROLE_FA_Q = 16
ROLE_FA_K = 17
ROLE_FA_V = 18
ROLE_FA_O = 19
ROLE_FA_QNORM = 20
ROLE_FA_KNORM = 21

VIDATOK_MAGIC = 0x56544F4B
VIDATOK_VERSION = 1
VIDATOK_FLAG_SPECIAL = 1 << 0
VIDATOK_FLAG_LSTRIP = 1 << 1
VIDATOK_FLAG_RSTRIP = 1 << 2
VIDATOK_FLAG_NORMALIZED = 1 << 3

VIDAGOLD_MAGIC = 0x56474C44
VIDAGOLD_VERSION = 1

# Struct pack formats (little-endian, packed, matching #pragma pack(push, 1))
VIDAC_HEADER_FMT = "<19I2fI3Q32B112x"
VIDAC_DESC_FMT = "<i5I4Q4QQ"
VIDATOK_HEADER_FMT = "<12I7Q24x"
VIDATOK_MERGE_FMT = "<4I"
VIDATOK_ADDED_FMT = "<4I"
VIDAGOLD_HEADER_FMT = "<8I2d7Q24x"
VIDAGOLD_PROMPT_FMT = "<6IiId"

assert struct.calcsize(VIDAC_HEADER_FMT) == 256
assert struct.calcsize(VIDAC_DESC_FMT) == 96
assert struct.calcsize(VIDATOK_HEADER_FMT) == 128
assert struct.calcsize(VIDATOK_MERGE_FMT) == 16
assert struct.calcsize(VIDATOK_ADDED_FMT) == 16
assert struct.calcsize(VIDAGOLD_HEADER_FMT) == 128
assert struct.calcsize(VIDAGOLD_PROMPT_FMT) == 40


def align_up(x: int, align: int = VIDAC_ALIGN) -> int:
    return (x + align - 1) & ~(align - 1)


def bytes_to_unicode_gpt2() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def tensor_to_bytes(t: torch.Tensor, expected_dtype: torch.dtype) -> bytes:
    assert t.dtype == expected_dtype, f"Expected dtype {expected_dtype}, got {t.dtype}"
    arr = t.detach().cpu().contiguous().numpy()
    return arr.tobytes(order="C")


def check_export_paths(inference_only: bool) -> None:
    # Proteger archivos existentes y comprobar todos los insumos antes de escribir.
    targets = [VIDAC_PATH, VIDATOK_PATH]
    if not inference_only:
        targets.extend([GOLDEN_BIN_PATH, GOLDEN_JSON_PATH])
    for target in targets:
        if os.path.lexists(target):
            raise FileExistsError(f"Preserving {target}. Choose a fresh --out-dir.")
    inputs = [CONFIG_JSON_PATH, TOKENIZER_JSON_PATH, EMBED_PT_PATH]
    inputs.extend(os.path.join(CKPT_DIR, f"layer_{lid:02d}.pt") for lid in range(32))
    for source in inputs:
        if not os.path.isfile(source):
            raise FileNotFoundError(f"Missing {source}. See native_c/README.md.")
    os.makedirs(NATIVE_C_DIR, exist_ok=True)
    free_gb = shutil.disk_usage(NATIVE_C_DIR).free / (1024 ** 3)
    print(f"[disk] {NATIVE_C_DIR} | {free_gb:.3f} GiB free", flush=True)
    if free_gb < 2.2:
        raise RuntimeError("The export directory needs at least 2.2 GiB free.")


# =============================================================================
# 1. Export .vidac single 64-byte-aligned checkpoint
# =============================================================================


def export_vidac_checkpoint() -> dict[str, Any]:
    t0 = time.perf_counter()
    print("\n=== [1/3] Exporting qwen35_4b_v4.vidac ===", flush=True)

    with open(CONFIG_JSON_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    tc = cfg["text_config"]

    num_layers = int(tc["num_hidden_layers"])
    assert num_layers == 32
    layer_types = tc["layer_types"]
    layer_is_full_attn = [1 if lt == "full_attention" else 0 for lt in layer_types]
    assert sum(layer_is_full_attn) == 8

    # Count expected tensors: 2 global + 24*14 linear + 8*11 full_attn = 426
    num_tensors = 2 + sum(11 if is_fa else 14 for is_fa in layer_is_full_attn)
    assert num_tensors == 426, f"Unexpected num_tensors={num_tensors}"

    desc_offset = 256
    desc_table_bytes = num_tensors * 96
    data_offset = align_up(desc_offset + desc_table_bytes, VIDAC_ALIGN)

    # First, reserve space for header + descriptor table, then stream payloads cleanly
    descs: list[tuple[int, int, int, int, int, list[int], list[int]]] = []
    total_payload_bytes = 0

    os.makedirs(NATIVE_C_DIR, exist_ok=True)
    with open(VIDAC_PATH, "xb") as f:
        # Write zeroed header + descriptor table + alignment padding up to data_offset
        f.write(b"\x00" * data_offset)
        cur_off = data_offset

        def write_aligned_blob(blob: bytes) -> tuple[int, int]:
            nonlocal cur_off, total_payload_bytes
            pad = align_up(cur_off, VIDAC_ALIGN) - cur_off
            if pad:
                f.write(b"\x00" * pad)
                cur_off += pad
            assert cur_off % VIDAC_ALIGN == 0
            start_off = cur_off
            f.write(blob)
            sz = len(blob)
            cur_off += sz
            total_payload_bytes += sz
            return start_off, sz

        def add_e2b(layer_idx: int, role_id: int, entry: dict[str, Any], exp_m: int, exp_k: int) -> None:
            assert entry["format"] == "vida_e2b", f"Expected vida_e2b, got {entry['format']}"
            assert entry.get("U") is None and entry.get("V") is None, "Unexpected LoRA U/V present"
            M = int(entry["M_orig"])
            K = int(entry["K_orig"])
            assert M == exp_m and K == exp_k, f"Shape mismatch: ({M},{K}) != ({exp_m},{exp_k})"
            assert int(entry["M_pad"]) == M and int(entry["K_pad"]) == K

            p_i3 = entry["packed_int3"]
            t_sel = entry["tile_sel"]
            s_s1 = entry["scales_s1"]
            l_idx = entry["ladder_idx"]

            assert tuple(p_i3.shape) == (M, K // 32, 3), f"packed_int3 shape {p_i3.shape}"
            assert tuple(t_sel.shape) == (M, K // 256), f"tile_sel shape {t_sel.shape}"
            assert tuple(s_s1.shape) == (M, K // 256), f"scales_s1 shape {s_s1.shape}"
            exp_lidx = (M * (K // 256) + 1) // 2
            assert tuple(l_idx.shape) == (exp_lidx,), f"ladder_idx shape {l_idx.shape} != ({exp_lidx},)"

            b0 = tensor_to_bytes(p_i3, torch.int32)
            b1 = tensor_to_bytes(t_sel, torch.int32)
            b2 = tensor_to_bytes(s_s1, torch.float16)
            b3 = tensor_to_bytes(l_idx, torch.uint8)

            o0, z0 = write_aligned_blob(b0)
            o1, z1 = write_aligned_blob(b1)
            o2, z2 = write_aligned_blob(b2)
            o3, z3 = write_aligned_blob(b3)
            descs.append((layer_idx, role_id, VIDAC_E2B, M, K, [o0, o1, o2, o3], [z0, z1, z2, z3]))

        def add_int4(layer_idx: int, role_id: int, entry: dict[str, Any], exp_m: int, exp_k: int) -> None:
            assert entry["format"] == "vida_int4", f"Expected vida_int4, got {entry['format']}"
            M = int(entry["M_orig"])
            K = int(entry["K_orig"])
            assert M == exp_m and K == exp_k, f"Shape mismatch: ({M},{K}) != ({exp_m},{exp_k})"
            assert int(entry["group_size"]) == 64

            p_i4 = entry["packed_int4"]
            sc = entry["scales"]
            assert tuple(p_i4.shape) == (M, K // 8), f"packed_int4 shape {p_i4.shape}"
            assert tuple(sc.shape) == (M, K // 64), f"scales shape {sc.shape}"

            b0 = tensor_to_bytes(p_i4, torch.int32)
            b1 = tensor_to_bytes(sc, torch.float16)
            o0, z0 = write_aligned_blob(b0)
            o1, z1 = write_aligned_blob(b1)
            descs.append((layer_idx, role_id, VIDAC_INT4, M, K, [o0, o1, 0, 0], [z0, z1, 0, 0]))

        def add_raw(
            layer_idx: int,
            role_id: int,
            entry: dict[str, Any],
            kind: int,
            exp_m: int,
            exp_k: int,
            squeeze_conv: bool = False,
        ) -> None:
            assert entry["format"] == "raw", f"Expected raw, got {entry['format']}"
            t = entry["tensor"]
            if squeeze_conv:
                assert tuple(t.shape) == (exp_m, 1, exp_k), f"conv1d shape {t.shape}"
                t = t.squeeze(1).contiguous()
            if exp_k == 1:
                assert tuple(t.shape) == (exp_m,), f"1D shape {t.shape} != ({exp_m},)"
            else:
                assert tuple(t.shape) == (exp_m, exp_k), f"2D shape {t.shape} != ({exp_m},{exp_k})"

            exp_dt = torch.float16 if kind == VIDAC_FP16 else torch.float32
            b0 = tensor_to_bytes(t, exp_dt)
            o0, z0 = write_aligned_blob(b0)
            descs.append((layer_idx, role_id, kind, exp_m, exp_k, [o0, 0, 0, 0], [z0, 0, 0, 0]))

        # Global: embed_tokens + final_norm
        print(f"  Packing global tensors from {os.path.basename(EMBED_PT_PATH)}...", flush=True)
        emb_dict = torch.load(EMBED_PT_PATH, map_location="cpu", weights_only=True)
        expected_emb_keys = {
            "model.language_model.embed_tokens.weight",
            "model.language_model.norm.weight",
        }
        assert set(emb_dict.keys()) == expected_emb_keys, f"Unexpected keys in embed pt: {emb_dict.keys()}"
        add_int4(-1, ROLE_EMBED_INT4, emb_dict["model.language_model.embed_tokens.weight"], 248320, 2560)
        add_raw(-1, ROLE_FINAL_NORM, emb_dict["model.language_model.norm.weight"], VIDAC_FP16, 2560, 1)
        del emb_dict
        gc.collect()

        # Layers 0..31
        for lid in range(num_layers):
            lp = os.path.join(CKPT_DIR, f"layer_{lid:02d}.pt")
            ld = torch.load(lp, map_location="cpu", weights_only=True)
            pfx = f"model.language_model.layers.{lid}."
            used_keys: set[str] = set()

            def pop_key(suffix: str) -> dict[str, Any]:
                full = pfx + suffix
                assert full in ld, f"Missing key {full} in layer_{lid:02d}.pt"
                used_keys.add(full)
                return ld[full]

            add_raw(lid, ROLE_INPUT_NORM, pop_key("input_layernorm.weight"), VIDAC_FP16, 2560, 1)
            add_raw(lid, ROLE_POST_ATTN_NORM, pop_key("post_attention_layernorm.weight"), VIDAC_FP16, 2560, 1)
            add_e2b(lid, ROLE_MLP_GATE, pop_key("mlp.gate_proj.weight"), 9216, 2560)
            add_e2b(lid, ROLE_MLP_UP, pop_key("mlp.up_proj.weight"), 9216, 2560)
            add_e2b(lid, ROLE_MLP_DOWN, pop_key("mlp.down_proj.weight"), 2560, 9216)

            if layer_is_full_attn[lid]:
                add_e2b(lid, ROLE_FA_Q, pop_key("self_attn.q_proj.weight"), 8192, 2560)
                add_e2b(lid, ROLE_FA_K, pop_key("self_attn.k_proj.weight"), 1024, 2560)
                add_e2b(lid, ROLE_FA_V, pop_key("self_attn.v_proj.weight"), 1024, 2560)
                add_e2b(lid, ROLE_FA_O, pop_key("self_attn.o_proj.weight"), 2560, 4096)
                add_raw(lid, ROLE_FA_QNORM, pop_key("self_attn.q_norm.weight"), VIDAC_FP16, 256, 1)
                add_raw(lid, ROLE_FA_KNORM, pop_key("self_attn.k_norm.weight"), VIDAC_FP16, 256, 1)
            else:
                add_e2b(lid, ROLE_LIN_IN_QKV, pop_key("linear_attn.in_proj_qkv.weight"), 8192, 2560)
                add_e2b(lid, ROLE_LIN_IN_Z, pop_key("linear_attn.in_proj_z.weight"), 4096, 2560)
                add_raw(lid, ROLE_LIN_IN_A, pop_key("linear_attn.in_proj_a.weight"), VIDAC_FP16, 32, 2560)
                add_raw(lid, ROLE_LIN_IN_B, pop_key("linear_attn.in_proj_b.weight"), VIDAC_FP16, 32, 2560)
                add_raw(lid, ROLE_LIN_CONV1D, pop_key("linear_attn.conv1d.weight"), VIDAC_FP16, 8192, 4, squeeze_conv=True)
                add_raw(lid, ROLE_LIN_ALOG, pop_key("linear_attn.A_log"), VIDAC_FP32, 32, 1)
                add_raw(lid, ROLE_LIN_DTBIAS, pop_key("linear_attn.dt_bias"), VIDAC_FP32, 32, 1)
                add_raw(lid, ROLE_LIN_NORM, pop_key("linear_attn.norm.weight"), VIDAC_FP16, 128, 1)
                add_e2b(lid, ROLE_LIN_OUT, pop_key("linear_attn.out_proj.weight"), 2560, 4096)

            unused = set(ld.keys()) - used_keys
            assert not unused, f"Unused keys in layer_{lid:02d}.pt: {unused}"
            del ld
            if (lid + 1) % 8 == 0:
                print(f"  Packed layers 0..{lid:02d} ({cur_off / (1024**3):.3f} GiB written)...", flush=True)

        # Pad end of file to 64 bytes
        end_pad = align_up(cur_off, VIDAC_ALIGN) - cur_off
        if end_pad:
            f.write(b"\x00" * end_pad)
            cur_off += end_pad

        assert len(descs) == num_tensors, f"len(descs)={len(descs)} != {num_tensors}"
        total_file_bytes = cur_off

        # Write final header + descriptor table at offset 0
        header_bytes = struct.pack(
            VIDAC_HEADER_FMT,
            VIDAC_MAGIC,
            VIDAC_VERSION,
            int(tc["vocab_size"]),           # 248320
            int(tc["hidden_size"]),          # 2560
            int(tc["intermediate_size"]),    # 9216
            num_layers,                      # 32
            int(tc["num_attention_heads"]),  # 16
            int(tc["num_key_value_heads"]),  # 4
            int(tc["head_dim"]),             # 256
            int(tc["head_dim"] * tc["rope_parameters"]["partial_rotary_factor"]),  # 64
            int(tc["linear_num_key_heads"]),   # 16
            int(tc["linear_num_value_heads"]), # 32
            int(tc["linear_key_head_dim"]),    # 128
            int(tc["linear_conv_kernel_dim"]), # 4
            int(tc["eos_token_id"]),         # 248044
            248045,                          # im_start_id
            248046,                          # im_end_id
            248068,                          # think_start_id
            248069,                          # think_end_id
            float(tc["rms_norm_eps"]),       # 1e-6f
            float(tc["rope_parameters"]["rope_theta"]),  # 10000000.0f
            num_tensors,
            desc_offset,
            data_offset,
            total_file_bytes,
            *layer_is_full_attn,
        )
        assert len(header_bytes) == 256

        f.seek(0)
        f.write(header_bytes)
        f.seek(desc_offset)
        for layer_idx, role_id, kind, M, K, offs, szs in descs:
            db = struct.pack(
                VIDAC_DESC_FMT,
                layer_idx,
                role_id,
                kind,
                M,
                K,
                0,
                offs[0], offs[1], offs[2], offs[3],
                szs[0], szs[1], szs[2], szs[3],
                0,
            )
            f.write(db)

    actual_sz = os.path.getsize(VIDAC_PATH)
    assert actual_sz == total_file_bytes
    elapsed = time.perf_counter() - t0
    print(
        f"  OK: {VIDAC_PATH} | {actual_sz:,} bytes ({actual_sz / (1024**3):.4f} GiB) | "
        f"payload={total_payload_bytes:,} B | tensors={num_tensors} | {elapsed:.2f}s",
        flush=True,
    )
    return {
        "path": VIDAC_PATH,
        "file_bytes": actual_sz,
        "payload_bytes": total_payload_bytes,
        "num_tensors": num_tensors,
        "elapsed_s": round(elapsed, 2),
    }


# =============================================================================
# 2. Export .vidatok Pure-C Byte-Level BPE Tokenizer
# =============================================================================


def export_vidatok() -> dict[str, Any]:
    t0 = time.perf_counter()
    print("\n=== [2/3] Exporting qwen35_bpe.vidatok ===", flush=True)

    with open(TOKENIZER_JSON_PATH, "r", encoding="utf-8") as f:
        tj = json.load(f)

    vocab_size = 248320
    model_vocab: dict[str, int] = tj["model"]["vocab"]
    num_base_vocab = len(model_vocab)
    assert num_base_vocab == 248044, f"Expected 248044 base vocab, got {num_base_vocab}"

    b2u = bytes_to_unicode_gpt2()
    u2b = {v: k for k, v in b2u.items()}

    # Build decoded raw bytes for every token ID 0..vocab_size-1
    tok_raw_bytes: list[bytes] = [b""] * vocab_size
    seen_base = 0
    for tok_str, tid in model_vocab.items():
        assert 0 <= tid < num_base_vocab
        raw = bytes(u2b[ch] for ch in tok_str)
        tok_raw_bytes[tid] = raw
        seen_base += 1
    assert seen_base == num_base_vocab

    # Direct single-byte (0..255) -> base token ID lookup table
    byte_to_token_id = [0] * 256
    for b in range(256):
        ch = b2u[b]
        assert ch in model_vocab, f"Byte {b} ({ch!r}) missing from model vocab!"
        tid = model_vocab[ch]
        assert tok_raw_bytes[tid] == bytes([b])
        byte_to_token_id[b] = tid

    # Added / special tokens
    added_list_raw = tj["added_tokens"]
    added_entries: list[tuple[int, bytes, int]] = []
    special_ids: dict[str, int] = {}
    for at in added_list_raw:
        tid = int(at["id"])
        content = at["content"]
        raw = content.encode("utf-8")
        assert num_base_vocab <= tid < vocab_size, f"Unexpected added token id {tid}"
        tok_raw_bytes[tid] = raw
        flags = 0
        if at.get("special", False):
            flags |= VIDATOK_FLAG_SPECIAL
        if at.get("lstrip", False):
            flags |= VIDATOK_FLAG_LSTRIP
        if at.get("rstrip", False):
            flags |= VIDATOK_FLAG_RSTRIP
        if at.get("normalized", False):
            flags |= VIDATOK_FLAG_NORMALIZED
        added_entries.append((tid, raw, flags))
        special_ids[content] = tid

    assert special_ids["<|endoftext|>"] == 248044
    assert special_ids["<|im_start|>"] == 248045
    assert special_ids["<|im_end|>"] == 248046
    assert special_ids["<think>"] == 248068
    assert special_ids["</think>"] == 248069

    # Build contiguous raw_bytes_blob + raw_tok_offsets[vocab_size + 1]
    raw_tok_offsets = np.zeros(vocab_size + 1, dtype=np.uint32)
    chunks: list[bytes] = []
    cur = 0
    for tid in range(vocab_size):
        raw_tok_offsets[tid] = cur
        b = tok_raw_bytes[tid]
        chunks.append(b)
        cur += len(b)
    raw_tok_offsets[vocab_size] = cur
    raw_bytes_blob = b"".join(chunks)
    assert len(raw_bytes_blob) == cur

    # Build merges table (id_a, id_b, merged_id, rank) and verify 100% byte concatenation consistency!
    raw_merges = tj["model"]["merges"]
    num_merges = len(raw_merges)
    merges_buf = bytearray(num_merges * 16)
    for rank, m in enumerate(raw_merges):
        if isinstance(m, str):
            parts = m.split(" ")
            assert len(parts) == 2, f"Bad merge at rank {rank}: {m!r}"
            a_str, b_str = parts[0], parts[1]
        else:
            assert len(m) == 2, f"Bad merge tuple at rank {rank}: {m!r}"
            a_str, b_str = m[0], m[1]
        id_a = model_vocab[a_str]
        id_b = model_vocab[b_str]
        merged_id = model_vocab[a_str + b_str]
        assert tok_raw_bytes[id_a] + tok_raw_bytes[id_b] == tok_raw_bytes[merged_id], (
            f"Merge raw-byte mismatch at rank {rank}: {id_a}+{id_b}->{merged_id}"
        )
        struct.pack_into(VIDATOK_MERGE_FMT, merges_buf, rank * 16, id_a, id_b, merged_id, rank)

    # Sort added tokens longest-first (descending byte length, tie-break by token_id)
    added_entries.sort(key=lambda x: (-len(x[1]), x[0]))
    added_buf = bytearray(len(added_entries) * 16)
    for idx, (tid, raw, flags) in enumerate(added_entries):
        raw_off = int(raw_tok_offsets[tid])
        assert raw_bytes_blob[raw_off : raw_off + len(raw)] == raw
        struct.pack_into(VIDATOK_ADDED_FMT, added_buf, idx * 16, tid, raw_off, len(raw), flags)

    # Compute section offsets (64-byte aligned for clean mmap access)
    raw_tok_offsets_bytes = raw_tok_offsets.tobytes(order="C")
    byte_to_tid_bytes = np.array(byte_to_token_id, dtype=np.uint32).tobytes(order="C")

    off_offsets = 128
    off_blob = align_up(off_offsets + len(raw_tok_offsets_bytes), VIDAC_ALIGN)
    off_b2t = align_up(off_blob + len(raw_bytes_blob), VIDAC_ALIGN)
    off_merges = align_up(off_b2t + len(byte_to_tid_bytes), VIDAC_ALIGN)
    off_added = align_up(off_merges + len(merges_buf), VIDAC_ALIGN)
    total_file_bytes = align_up(off_added + len(added_buf), VIDAC_ALIGN)

    header_bytes = struct.pack(
        VIDATOK_HEADER_FMT,
        VIDATOK_MAGIC,
        VIDATOK_VERSION,
        vocab_size,
        num_base_vocab,
        num_merges,
        len(added_entries),
        248044,  # eos_token_id
        248045,  # im_start_id
        248046,  # im_end_id
        248068,  # think_start_id
        248069,  # think_end_id
        0,
        off_offsets,
        off_blob,
        len(raw_bytes_blob),
        off_b2t,
        off_merges,
        off_added,
        total_file_bytes,
    )
    assert len(header_bytes) == 128

    with open(VIDATOK_PATH, "xb") as f:
        def write_at(offset: int, data: bytes | bytearray) -> None:
            pos = f.tell()
            assert offset >= pos
            if offset > pos:
                f.write(b"\x00" * (offset - pos))
            f.write(data)

        write_at(0, header_bytes)
        write_at(off_offsets, raw_tok_offsets_bytes)
        write_at(off_blob, raw_bytes_blob)
        write_at(off_b2t, byte_to_tid_bytes)
        write_at(off_merges, merges_buf)
        write_at(off_added, added_buf)
        if f.tell() < total_file_bytes:
            f.write(b"\x00" * (total_file_bytes - f.tell()))

    actual_sz = os.path.getsize(VIDATOK_PATH)
    assert actual_sz == total_file_bytes
    elapsed = time.perf_counter() - t0
    print(
        f"  OK: {VIDATOK_PATH} | {actual_sz:,} bytes ({actual_sz / (1024**2):.2f} MiB) | "
        f"base_vocab={num_base_vocab} merges={num_merges} added={len(added_entries)} | {elapsed:.2f}s",
        flush=True,
    )
    return {
        "path": VIDATOK_PATH,
        "file_bytes": actual_sz,
        "vocab_size": vocab_size,
        "num_base_vocab": num_base_vocab,
        "num_merges": num_merges,
        "num_added_tokens": len(added_entries),
        "raw_bytes_blob_sz": len(raw_bytes_blob),
        "tok_raw_bytes": tok_raw_bytes,
        "elapsed_s": round(elapsed, 2),
    }


# =============================================================================
# 3. Export golden_parity.bin + golden_parity.json (HF IDs + Python v0.4.2 eval)
# =============================================================================


def export_golden_parity(tok_raw_bytes: list[bytes]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("\n=== [3/3] Exporting golden_parity.bin & golden_parity.json ===", flush=True)

    from transformers import AutoTokenizer, Qwen3_5TextConfig
    from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5DecoderLayer,
        Qwen3_5TextRotaryEmbedding,
    )
    from gpu_guard import init_guarded_cuda
    from vida_turing_v2 import FastQwen35RMSNorm, int4_dequant_gpu, int4_dequant_rows
    from vida_turing_v3 import _release_layer_v3_vram, load_layer_v3_to_gpu
    from vida_turing_v4 import TEST_A_PROMPTS, TEST_B_PROMPTS

    all_prompts: list[tuple[int, str]] = []
    for p in TEST_A_PROMPTS:
        all_prompts.append((0, p))
    for p in TEST_B_PROMPTS:
        all_prompts.append((1, p))
    assert len(all_prompts) == 16

    tok = AutoTokenizer.from_pretrained(SNAPSHOT_DIR, local_files_only=True)
    all_ids: list[list[int]] = []
    for idx, (grp, text) in enumerate(all_prompts):
        ids_default = tok(text, return_tensors="pt").input_ids.squeeze(0).tolist()
        ids_nospec = tok(text, add_special_tokens=False, return_tensors="pt").input_ids.squeeze(0).tolist()
        assert ids_default == ids_nospec, f"Prompt {idx}: add_special_tokens differs!"
        # Verify 100% lossless roundtrip decode using our exported .vidatok raw_bytes!
        decoded_bytes = b"".join(tok_raw_bytes[tid] for tid in ids_default)
        assert decoded_bytes.decode("utf-8") == text, (
            f"Vidatok raw-byte decode mismatch on prompt {idx}!"
        )
        all_ids.append(ids_default)
    print(
        f"  HF AutoTokenizer verified on 16/16 prompts (TEST_A total={sum(len(x) for x in all_ids[:4])} tok, "
        f"TEST_B total={sum(len(x) for x in all_ids[4:])} tok; 16/16 exact .vidatok decode roundtrip)",
        flush=True,
    )

    # Run exact Python v0.4.2 32-layer evaluation on TEST_A_PROMPTS (guarded streaming mode)
    with open(CONFIG_JSON_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    text_cfg = Qwen3_5TextConfig(**cfg["text_config"])
    text_cfg._attn_implementation = "sdpa"
    n_layers = int(text_cfg.num_hidden_layers)
    vocab_size = int(text_cfg.vocab_size)

    guard = init_guarded_cuda(free_threshold_mib=999999, verbose=True)
    dev = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats(dev)

    emb_dict = torch.load(EMBED_PT_PATH, map_location="cpu", weights_only=True)
    embed_mod_cpu = emb_dict["model.language_model.embed_tokens.weight"]
    norm_w_gpu = emb_dict["model.language_model.norm.weight"]["tensor"].to(device=dev, dtype=torch.float16).contiguous()
    del emb_dict

    final_norm = FastQwen35RMSNorm(norm_w_gpu, eps=text_cfg.rms_norm_eps)
    rotary = Qwen3_5TextRotaryEmbedding(text_cfg).to(dev)

    test_a_ids_t = [torch.tensor([ids], dtype=torch.long) for ids in all_ids[:4]]

    t_eval0 = time.perf_counter()
    with torch.no_grad():
        h_list, p0_list, pe_list, masks_list = [], [], [], []
        for ids_t in test_a_ids_t:
            h = int4_dequant_rows(embed_mod_cpu, ids_t, out_dtype=torch.float16).to(dev)
            T_seq = h.shape[1]
            p_ids = torch.arange(T_seq, device=dev).view(1, 1, -1).expand(4, 1, -1)
            mkw = {
                "config": text_cfg,
                "inputs_embeds": h,
                "attention_mask": None,
                "cache": None,
                "position_ids": p_ids[0],
            }
            c_masks = {
                "full_attention": create_causal_mask(**mkw),
                "linear_attention": create_recurrent_attention_mask(**mkw),
            }
            h_list.append(h)
            p0_list.append(p_ids[0])
            pe_list.append(rotary(h, p_ids[1:]))
            masks_list.append(c_masks)

        for lid in range(n_layers):
            ld = torch.load(os.path.join(CKPT_DIR, f"layer_{lid:02d}.pt"), map_location="cpu", weights_only=True)
            with torch.device("meta"):
                dl = Qwen3_5DecoderLayer(text_cfg, lid)
            load_layer_v3_to_gpu(dl, ld, dev, fuse_ops=True)
            dl.eval()
            b_type = text_cfg.layer_types[lid]
            for pi in range(len(h_list)):
                h_list[pi] = dl(
                    h_list[pi],
                    position_embeddings=pe_list[pi],
                    attention_mask=masks_list[pi][b_type],
                    position_ids=p0_list[pi],
                    cache=None,
                    use_cache=False,
                )
            _release_layer_v3_vram(dl)
            del dl, ld
            torch.cuda.empty_cache()

        per_prompt_nll: list[float] = []
        per_prompt_pred_cnt: list[int] = []
        per_prompt_argmax: list[int] = []
        per_prompt_top5: list[list[dict[str, Any]]] = []
        last_logits_list: list[np.ndarray] = []

        for pi, ids_t in enumerate(test_a_ids_t):
            h_final = final_norm(h_list[pi]).to(torch.float32)
            T_seq = h_final.shape[1]
            logits_chunks = []
            for v0 in range(0, vocab_size, 16384):
                v1 = min(vocab_size, v0 + 16384)
                sub_i4 = {
                    "packed_int4": embed_mod_cpu["packed_int4"][v0:v1].to(dev),
                    "scales": embed_mod_cpu["scales"][v0:v1].to(dev),
                    "K_orig": embed_mod_cpu["K_orig"],
                    "group_size": embed_mod_cpu["group_size"],
                }
                w_sub = int4_dequant_gpu(sub_i4, out_dtype=torch.float32)
                del sub_i4
                logits_chunks.append(F.linear(h_final, w_sub).cpu())
                del w_sub
                torch.cuda.empty_cache()
            logits = torch.cat(logits_chunks, dim=-1).squeeze(0)  # [T, V]
            last_lg = logits[-1].contiguous().numpy().astype(np.float32)
            assert last_lg.shape == (vocab_size,)
            last_logits_list.append(last_lg)

            am = int(np.argmax(last_lg))
            per_prompt_argmax.append(am)
            top5_vals, top5_idx = torch.topk(logits[-1], 5)
            per_prompt_top5.append(
                [
                    {
                        "id": int(ti),
                        "logit": round(float(tv), 5),
                        "text": tok_raw_bytes[int(ti)].decode("utf-8", errors="replace"),
                    }
                    for tv, ti in zip(top5_vals.tolist(), top5_idx.tolist())
                ]
            )

            tgt = ids_t.squeeze(0)[1:].cpu()
            nll_mean = float(F.cross_entropy(logits[:-1, :], tgt, reduction="mean").item())
            per_prompt_nll.append(nll_mean)
            per_prompt_pred_cnt.append(T_seq - 1)
            del logits, logits_chunks

    eval_s = time.perf_counter() - t_eval0
    del h_list, p0_list, pe_list, masks_list, final_norm, rotary, embed_mod_cpu
    gc.collect()
    torch.cuda.empty_cache()

    ref_mean_nll = float(np.mean(per_prompt_nll))
    ref_ppl = float(math.exp(ref_mean_nll))
    ref_total_pred_tokens = int(sum(per_prompt_pred_cnt))
    tok_weighted_nll = sum(n * c for n, c in zip(per_prompt_nll, per_prompt_pred_cnt)) / ref_total_pred_tokens
    tok_weighted_ppl = float(math.exp(tok_weighted_nll))

    print(
        f"  Python v0.4.2 32-layer TEST_A eval ({eval_s:.2f}s): "
        f"mean_nll={ref_mean_nll:.5f} | PPL={ref_ppl:.4f} | "
        f"tok_weighted_PPL={tok_weighted_ppl:.4f} | argmax={per_prompt_argmax}",
        flush=True,
    )
    assert abs(ref_ppl - 41.2135) < 0.05, f"Unexpected PPL {ref_ppl:.4f} (expected ~41.2135)"

    # Build golden_parity.bin blobs
    utf8_chunks: list[bytes] = []
    text_offsets: list[int] = []
    text_lens: list[int] = []
    cur_txt = 0
    ids_flat: list[int] = []
    ids_offsets: list[int] = []
    for grp, text in all_prompts:
        tb = text.encode("utf-8")
        text_offsets.append(cur_txt)
        text_lens.append(len(tb))
        utf8_chunks.append(tb)
        cur_txt += len(tb)
    for ids in all_ids:
        ids_offsets.append(len(ids_flat))
        ids_flat.extend(ids)

    utf8_blob = b"".join(utf8_chunks)
    ids_blob = np.array(ids_flat, dtype=np.int32).tobytes(order="C")
    logits_blob = np.stack(last_logits_list, axis=0).astype(np.float32).tobytes(order="C")
    assert len(logits_blob) == 4 * vocab_size * 4

    prompt_descs_buf = bytearray(len(all_prompts) * 40)
    for idx, (grp, _) in enumerate(all_prompts):
        am = per_prompt_argmax[idx] if idx < 4 else -1
        pc = per_prompt_pred_cnt[idx] if idx < 4 else 0
        pn = per_prompt_nll[idx] if idx < 4 else 0.0
        struct.pack_into(
            VIDAGOLD_PROMPT_FMT,
            prompt_descs_buf,
            idx * 40,
            idx,
            grp,
            text_offsets[idx],
            text_lens[idx],
            ids_offsets[idx],
            len(all_ids[idx]),
            am,
            pc,
            pn,
        )

    off_descs = 128
    off_text = align_up(off_descs + len(prompt_descs_buf), VIDAC_ALIGN)
    off_ids = align_up(off_text + len(utf8_blob), VIDAC_ALIGN)
    off_logits = align_up(off_ids + len(ids_blob), VIDAC_ALIGN)
    total_file_bytes = align_up(off_logits + len(logits_blob), VIDAC_ALIGN)

    header_bytes = struct.pack(
        VIDAGOLD_HEADER_FMT,
        VIDAGOLD_MAGIC,
        VIDAGOLD_VERSION,
        len(all_prompts),
        4,
        4,
        vocab_size,
        ref_total_pred_tokens,
        0,
        ref_mean_nll,
        ref_ppl,
        off_descs,
        off_text,
        len(utf8_blob),
        off_ids,
        len(ids_flat),
        off_logits,
        total_file_bytes,
    )
    assert len(header_bytes) == 128

    with open(GOLDEN_BIN_PATH, "xb") as f:
        def write_at(offset: int, data: bytes | bytearray) -> None:
            pos = f.tell()
            assert offset >= pos
            if offset > pos:
                f.write(b"\x00" * (offset - pos))
            f.write(data)

        write_at(0, header_bytes)
        write_at(off_descs, prompt_descs_buf)
        write_at(off_text, utf8_blob)
        write_at(off_ids, ids_blob)
        write_at(off_logits, logits_blob)
        if f.tell() < total_file_bytes:
            f.write(b"\x00" * (total_file_bytes - f.tell()))

    actual_sz = os.path.getsize(GOLDEN_BIN_PATH)
    assert actual_sz == total_file_bytes

    meta = {
        "checkpoint": CKPT_DIR,
        "embed_checkpoint": EMBED_PT_PATH,
        "guard": guard,
        "ref_test_a_mean_nll": round(ref_mean_nll, 6),
        "ref_test_a_ppl": round(ref_ppl, 4),
        "ref_test_a_token_weighted_nll": round(tok_weighted_nll, 6),
        "ref_test_a_token_weighted_ppl": round(tok_weighted_ppl, 4),
        "ref_test_a_total_tokens": sum(len(x) for x in all_ids[:4]),
        "ref_test_a_total_pred_tokens": ref_total_pred_tokens,
        "eval_elapsed_s": round(eval_s, 2),
        "prompts": [
            {
                "idx": idx,
                "group": "TEST_A" if grp == 0 else "TEST_B",
                "text": text,
                "num_tokens": len(all_ids[idx]),
                "input_ids": all_ids[idx],
                "ref_prompt_nll": round(per_prompt_nll[idx], 6) if idx < 4 else None,
                "ref_last_argmax": per_prompt_argmax[idx] if idx < 4 else None,
                "ref_last_top5": per_prompt_top5[idx] if idx < 4 else None,
            }
            for idx, (grp, text) in enumerate(all_prompts)
        ],
        "golden_bin_bytes": actual_sz,
    }
    with open(GOLDEN_JSON_PATH, "x", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    elapsed = time.perf_counter() - t0
    print(
        f"  OK: {GOLDEN_BIN_PATH} ({actual_sz:,} bytes) + {GOLDEN_JSON_PATH} | {elapsed:.2f}s",
        flush=True,
    )
    return meta


def verify_exports_on_disk(check_golden: bool = True) -> None:
    print("\n=== Verifying exported binary headers on disk ===", flush=True)
    with open(VIDAC_PATH, "rb") as f:
        hdr = struct.unpack(VIDAC_HEADER_FMT, f.read(256))
        assert hdr[0] == VIDAC_MAGIC and hdr[1] == VIDAC_VERSION
        assert hdr[21] == 426
        assert hdr[24] == os.path.getsize(VIDAC_PATH)
        f.seek(hdr[22])
        for i in range(hdr[21]):
            d = struct.unpack(VIDAC_DESC_FMT, f.read(96))
            for k in range(4):
                off_k, sz_k = d[6 + k], d[10 + k]
                if sz_k > 0:
                    assert off_k % VIDAC_ALIGN == 0, f"Tensor {i} sub {k} unaligned: {off_k}"
                    assert off_k + sz_k <= hdr[24]
    print("  .vidac header & 426 descriptors 64B-alignment verified OK!", flush=True)

    with open(VIDATOK_PATH, "rb") as f:
        thdr = struct.unpack(VIDATOK_HEADER_FMT, f.read(128))
        assert thdr[0] == VIDATOK_MAGIC and thdr[1] == VIDATOK_VERSION
        assert thdr[18] == os.path.getsize(VIDATOK_PATH)
    print("  .vidatok header verified OK!", flush=True)

    if not check_golden:
        return
    with open(GOLDEN_BIN_PATH, "rb") as f:
        ghdr = struct.unpack(VIDAGOLD_HEADER_FMT, f.read(128))
        assert ghdr[0] == VIDAGOLD_MAGIC and ghdr[1] == VIDAGOLD_VERSION
        assert ghdr[16] == os.path.getsize(GOLDEN_BIN_PATH)
    print("  golden_parity.bin header verified OK!", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Qwen3.5-4B VIDA v0.4.2 weights for the C11 engine.")
    parser.add_argument("--checkpoint", default=DEFAULT_CKPT, help="Local directory with 32 layers and INT4 embedding")
    parser.add_argument("--snapshot", default=DEFAULT_SNAPSHOT, help="Qwen3.5-4B snapshot directory")
    parser.add_argument("--out-dir", default=DEFAULT_OUT, help="Output directory for new runtime data")
    parser.add_argument("--inference-only", action="store_true", help="Export weights and tokenizer on CPU and skip reference logits")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to enable format checks.")
    configure_paths(args.checkpoint, args.snapshot, args.out_dir)
    try:
        check_export_paths(args.inference_only)
    except (OSError, RuntimeError) as error:
        parser.error(str(error))
    t_all = time.perf_counter()
    vidac_info = export_vidac_checkpoint()
    tok_info = export_vidatok()
    golden_info = None if args.inference_only else export_golden_parity(tok_info["tok_raw_bytes"])
    verify_exports_on_disk(check_golden=not args.inference_only)

    free_after_gb = shutil.disk_usage(NATIVE_C_DIR).free / (1024 ** 3)
    print("\n=== EXPORT COMPLETE ===", flush=True)
    print(f"  qwen35_4b_v4.vidac : {vidac_info['file_bytes']:,} B ({vidac_info['file_bytes']/(1024**3):.4f} GiB)", flush=True)
    print(f"  qwen35_bpe.vidatok : {tok_info['file_bytes']:,} B ({tok_info['file_bytes']/(1024**2):.2f} MiB)", flush=True)
    if golden_info is not None:
        print(f"  golden_parity.bin  : {golden_info['golden_bin_bytes']:,} B ({golden_info['golden_bin_bytes']/(1024**2):.2f} MiB)", flush=True)
        print(f"  TEST_A ref PPL     : {golden_info['ref_test_a_ppl']:.4f} (mean_nll={golden_info['ref_test_a_mean_nll']:.6f})", flush=True)
    print(f"  Destination free space after: {free_after_gb:.3f} GiB", flush=True)
    print(f"  Total elapsed      : {time.perf_counter() - t_all:.2f}s", flush=True)


if __name__ == "__main__":
    main()
