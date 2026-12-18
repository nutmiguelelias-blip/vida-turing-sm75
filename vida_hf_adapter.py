"""
vida_hf_adapter.py - Model-Agnostic HuggingFace AutoModelForCausalLM Adapter for VIDA-Turing v0.4+.

Supports any HuggingFace CausalLM architecture (Llama, Qwen2, Qwen3, Qwen3.5, Gemma, Gemma2,
Mistral, Nemotron, Phi / Phi3, etc.) without hardcoding model-specific layer names in the core engine.

Key features:
  1. VidaLinearGeneric(nn.Module):
     - E2b (3.203125 bpw, 1x256 groups, 1x16 tiles, 16 calibrated ladders, LloydMax_Gauss 8-level) + FWHT_256.
     - Handles ARBITRARY in_features (K_orig) and out_features (M_orig): transparently zero-pads inputs
       to K_pad = ceil(K_orig / 256) * 256 before FWHT_256 (0 accuracy loss, full CUDA kernel speed).
     - Preserves optional bias and optional low-rank FP16 residual (lora_rank >= 0).
     - Activation-weighted calibration hook (`h_rot`) ready for Paso 1 diagonal Hessian integration.
     - Execution paths:
         * B == 1 CUDA: pre-bound ctypes fwht_256_sm75 + vida_e2b_gemv_v3_sm75
         * 1 < B <= 4 CUDA: fwht_256_sm75 + vida_e2b_gemv_v3_sm75 (grid_y = B)
         * B > 4 CUDA (prefill): fwht_256_sm75 + vida_e2b_unpack_to_half_sm75 + GEMM (FP16/FP32)
         * CPU fallback: exact PyTorch reference path
  2. FastInt4LmHead(nn.Module) & VidaInt4Embedding(nn.Module):
     - Generalized INT4 odd-symmetric {-15..+15} (4.25 bpw, g=64) lm_head with arbitrary K_orig (auto-padded
       to multiple of 256 for vida_int4_gemv_v2_sm75), optional bias, chunked prefill, and clean tied-embedding handling.
  3. Generic Model Compression, Checkpointing & Streaming:
     - quantize_hf_model_in_place(model, ...)
     - save_vida_hf_checkpoint(model, out_dir) / load_vida_hf_checkpoint(out_dir, device="cuda")
     - stream_compress_hf_safetensors(model_dir, out_dir, ...) for >4 GB VRAM models under gpu_guard.py
     - Optional architecture plugin registry (detects Qwen3.5 modules dynamically if present).

CLI:
  python vida_hf_adapter.py compress --model-dir <dir> --out-dir <dir>
  python vida_hf_adapter.py verify-architectures --device cuda --out artifacts/vida_v4_hf_adapter_verify.json
"""

from __future__ import annotations

import argparse
import ctypes
import fnmatch
import gc
import json
import math
import os
import pathlib
import shutil
import time
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file as safetensors_save_file

from vida_compiler import VidaCubinRuntime, get_vida_runtime


# =============================================================================
# 1. Exact E2b / Lloyd8 / FWHT_256 / INT4 constants & primitives (CPU + CUDA)
# =============================================================================

# Exact FP16-representable 8-level LloydMax_Gauss codebook (matches c_lloyd8_lut in vida_turing_v3_sm75.cu)
LLOYD8_LEVELS: tuple[float, ...] = (
    -7.0,
    -4.37109375,
    -2.458984375,
    -0.79736328125,
    0.79736328125,
    2.458984375,
    4.37109375,
    7.0,
)

# Exact midpoints of positive magnitudes {0.79736328125, 2.458984375, 4.37109375, 7.0}
_LLOYD8_POS_THRESH: tuple[float, float, float] = (
    1.628173828125,
    3.4150390625,
    5.685546875,
)

# Exact 16x4 FP16-rounded ladders (matches c_e2b_ladders[16][4] in vida_turing_v3_sm75.cu)
E2B_LADDERS: tuple[tuple[float, float, float, float], ...] = (
    (1.0, 0.580078125, 0.33642578125, 0.195068359375),   # 0: g=0.5800
    (1.0, 0.607421875, 0.368896484375, 0.2239990234375), # 1: g=0.6073
    (1.0, 0.634765625, 0.402587890625, 0.25537109375),   # 2: g=0.6345
    (1.0, 0.662109375, 0.43798828125, 0.289794921875),   # 3: g=0.6618
    (1.0, 0.68896484375, 0.474853515625, 0.3271484375),  # 4: g=0.6891
    (1.0, 0.71630859375, 0.51318359375, 0.36767578125),  # 5: g=0.7164
    (1.0, 0.74365234375, 0.55322265625, 0.411376953125), # 6: g=0.7436
    (1.0, 0.77099609375, 0.59423828125, 0.458251953125), # 7: g=0.7709
    (1.0, 0.79833984375, 0.63720703125, 0.5087890625),   # 8: g=0.7982
    (1.0, 0.82568359375, 0.681640625, 0.5625),           # 9: g=0.8255
    (1.0, 0.8525390625, 0.72705078125, 0.6201171875),    # 10: g=0.8527
    (1.0, 0.8798828125, 0.7744140625, 0.681640625),      # 11: g=0.8800
    (1.0, 0.73193359375, 0.60986328125, 0.53564453125),  # 12: Bose a=0.45
    (1.0, 0.65966796875, 0.51708984375, 0.435302734375), # 13: Bose a=0.60
    (1.0, 0.57421875, 0.415283203125, 0.329833984375),   # 14: Bose a=0.80
    (1.0, 0.5, 0.333251953125, 0.25),                    # 15: Bose a=1.00
)

_SHIFTS_0_20 = [i * 3 for i in range(21)]
_SHIFTS_22_31 = [i * 3 - 64 for i in range(22, 32)]
_INT4_SHIFTS = [i * 4 for i in range(8)]
_TILE_SEL_SHIFTS = [i * 2 for i in range(16)]

_H256_CACHE: dict[tuple[str, torch.dtype], torch.Tensor] = {}
_LLOYD8_CACHE: dict[tuple[str, torch.dtype], torch.Tensor] = {}
_LADDERS_CACHE: dict[tuple[str, torch.dtype], torch.Tensor] = {}


def pad_k_256(k: int) -> int:
    return ((int(k) + 255) // 256) * 256


def get_h256_matrix(device: torch.device | str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    dev = torch.device(device)
    key = (str(dev), dtype)
    mat = _H256_CACHE.get(key)
    if mat is None:
        h = torch.tensor([[1.0]], dtype=torch.float64)
        for _ in range(8):
            h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        mat = (h / 16.0).to(device=dev, dtype=dtype).contiguous()
        _H256_CACHE[key] = mat
    return mat


def get_lloyd8_tensor(device: torch.device | str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    dev = torch.device(device)
    key = (str(dev), dtype)
    t = _LLOYD8_CACHE.get(key)
    if t is None:
        t = torch.tensor(LLOYD8_LEVELS, device=dev, dtype=dtype)
        _LLOYD8_CACHE[key] = t
    return t


def get_e2b_ladders_tensor(device: torch.device | str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    dev = torch.device(device)
    key = (str(dev), dtype)
    t = _LADDERS_CACHE.get(key)
    if t is None:
        t = torch.tensor(E2B_LADDERS, device=dev, dtype=dtype)
        _LADDERS_CACHE[key] = t
    return t


def fwht_256_torch(x: torch.Tensor) -> torch.Tensor:
    """Exact orthonormal block-256 Walsh-Hadamard transform along last dimension (CPU or CUDA)."""
    K = x.shape[-1]
    assert K % 256 == 0, f"FWHT_256 requires K % 256 == 0, got K={K}"
    h = get_h256_matrix(x.device, dtype=torch.float32)
    orig_dtype = x.dtype
    y = torch.matmul(x.to(torch.float32).reshape(-1, K // 256, 256), h)
    return y.reshape(x.shape).to(orig_dtype)


def pack_int3(q_codes: torch.Tensor) -> torch.Tensor:
    """Pack uint8 [M, K] (values 0..7, K % 32 == 0) into int32 [M, K // 32, 3] (CPU or CUDA)."""
    dev = q_codes.device
    M, K = q_codes.shape
    assert K % 32 == 0
    chunks = K // 32
    out = torch.empty((M, chunks, 3), device=dev, dtype=torch.int32)
    s0 = torch.tensor(_SHIFTS_0_20, device=dev, dtype=torch.int64).view(1, 1, 21)
    s22 = torch.tensor(_SHIFTS_22_31, device=dev, dtype=torch.int64).view(1, 1, 10)

    row_step = 2048
    for r0 in range(0, M, row_step):
        r1 = min(M, r0 + row_step)
        q = q_codes[r0:r1].reshape(r1 - r0, chunks, 32).to(torch.int64) & 7
        lo = torch.sum(q[..., :21] << s0, dim=-1)
        q21 = q[..., 21]
        lo = lo | ((q21 & 1) << 63)
        hi = (q21 >> 1) | torch.sum(q[..., 22:] << s22, dim=-1)

        w0 = lo & 0xFFFFFFFF
        w1 = (lo >> 32) & 0xFFFFFFFF
        w2 = hi & 0xFFFFFFFF
        p64 = torch.stack([w0, w1, w2], dim=-1)
        out[r0:r1] = torch.where(p64 >= 0x80000000, p64 - 0x100000000, p64).to(torch.int32)
    return out


def unpack_int3(packed_i32: torch.Tensor, M: int, K: int) -> torch.Tensor:
    """Unpack int32 [M, K // 32, 3] -> int64 [M, K] in {0..7} (CPU or CUDA)."""
    dev = packed_i32.device
    out = torch.empty((M, K), device=dev, dtype=torch.int64)
    s0 = torch.tensor(_SHIFTS_0_20, device=dev, dtype=torch.int64).view(1, 1, 21)
    s22 = torch.tensor(_SHIFTS_22_31, device=dev, dtype=torch.int64).view(1, 1, 10)

    row_step = 2048
    for r0 in range(0, M, row_step):
        r1 = min(M, r0 + row_step)
        sub = packed_i32[r0:r1]
        p0 = sub[..., 0].to(torch.int64) & 0xFFFFFFFF
        p1 = sub[..., 1].to(torch.int64) & 0xFFFFFFFF
        p2 = sub[..., 2].to(torch.int64) & 0xFFFFFFFF
        lo = p0 | (p1 << 32)
        q0_20 = (lo.unsqueeze(-1) >> s0) & 7
        q21 = (((lo >> 63) & 1) | ((p2 & 3) << 1)).unsqueeze(-1)
        q22_31 = (p2.unsqueeze(-1) >> s22) & 7
        out[r0:r1] = torch.cat([q0_20, q21, q22_31], dim=-1).reshape(r1 - r0, K)
    return out


def pack_tile_sel(tiers: torch.Tensor) -> torch.Tensor:
    """Pack [M, n_grp, 16] tier indices (0..3) into [M, n_grp] int32 bitmask."""
    dev = tiers.device
    shifts = torch.tensor(_TILE_SEL_SHIFTS, device=dev, dtype=torch.int64).view(1, 1, 16)
    sel_i64 = torch.sum((tiers.to(torch.int64) & 3) << shifts, dim=-1)
    return torch.where(sel_i64 >= 0x80000000, sel_i64 - 0x100000000, sel_i64).to(torch.int32).contiguous()


def unpack_tile_sel(tile_sel: torch.Tensor) -> torch.Tensor:
    """Unpack [M, n_grp] int32 bitmask -> [M, n_grp, 16] int64 tiers in {0..3}."""
    dev = tile_sel.device
    shifts = torch.tensor(_TILE_SEL_SHIFTS, device=dev, dtype=torch.int64).view(1, 1, 16)
    sel_u64 = tile_sel.to(torch.int64) & 0xFFFFFFFF
    return (sel_u64.unsqueeze(-1) >> shifts) & 3


def pack_ladder_idx(lidx: torch.Tensor) -> torch.Tensor:
    """Pack [M, n_grp] ladder indices (0..15) into [(M * n_grp + 1) // 2] uint8 (low nibble even, high nibble odd)."""
    flat = (lidx.reshape(-1).to(torch.uint8) & 15)
    if flat.numel() % 2 == 1:
        flat = torch.cat([flat, torch.zeros(1, device=flat.device, dtype=torch.uint8)])
    return (flat[0::2] | (flat[1::2] << 4)).contiguous()


def unpack_ladder_idx(lidx_packed: torch.Tensor, M: int, n_grp: int) -> torch.Tensor:
    """Unpack [(M * n_grp + 1) // 2] uint8 -> [M, n_grp] int64 ladder indices in {0..15}."""
    lo = (lidx_packed & 15).to(torch.int64)
    hi = ((lidx_packed >> 4) & 15).to(torch.int64)
    inter = torch.stack([lo, hi], dim=-1).reshape(-1)[: M * n_grp]
    return inter.view(M, n_grp)


def _quant_lloyd8(w: torch.Tensor, scale: torch.Tensor, lut: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Nearest-centroid LloydMax_Gauss 8-level quantization: returns (q_int64 in 0..7, w_hat)."""
    z = w / scale.clamp(min=1e-12)
    az = z.abs()
    t0, t1, t2 = _LLOYD8_POS_THRESH
    mag = (az >= t0).to(torch.int64) + (az >= t1).to(torch.int64) + (az >= t2).to(torch.int64)
    q = torch.where(z >= 0.0, 4 + mag, 3 - mag)
    w_hat = lut[q] * scale
    return q, w_hat


def _randomized_svd_fp16(R: torch.Tensor, rank: int, niter: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic low-rank residual factorization R ~= U @ V (U: [M, r] fp16, V: [r, K] fp16)."""
    M, K = R.shape
    eff_rank = min(rank, M, K)
    oversample = min(eff_rank + 6, min(M, K))
    gen = torch.Generator(device=R.device).manual_seed(20261217)
    if M >= K:
        omega = torch.randn((K, oversample), device=R.device, dtype=torch.float32, generator=gen)
        Y = R @ omega
        for _ in range(niter):
            Y = R @ (R.t() @ Y)
        Q, _ = torch.linalg.qr(Y, mode="reduced")
        B = Q.t() @ R
        U_b, S, Vh = torch.linalg.svd(B, full_matrices=False)
        U_full = Q @ U_b[:, :eff_rank]
        V_full = Vh[:eff_rank, :]
    else:
        omega = torch.randn((M, oversample), device=R.device, dtype=torch.float32, generator=gen)
        Y = R.t() @ omega
        for _ in range(niter):
            Y = R.t() @ (R @ Y)
        Q, _ = torch.linalg.qr(Y, mode="reduced")
        B = R @ Q
        U_b, S, Vh = torch.linalg.svd(B, full_matrices=False)
        U_full = U_b[:, :eff_rank]
        V_full = Vh[:eff_rank, :] @ Q.t()

    s_sqrt = torch.sqrt(S[:eff_rank].clamp(min=0.0))
    U = (U_full * s_sqrt.unsqueeze(0)).to(torch.float16).contiguous()
    V = (s_sqrt.unsqueeze(1) * V_full).to(torch.float16).contiguous()
    return U, V


# =============================================================================
# 2. E2b Compression & Dequantization (arbitrary M, K + optional h_rot calibration)
# =============================================================================


def _e2b_quant_core(
    W_rot: torch.Tensor,
    h_rot_w: Optional[torch.Tensor] = None,
    alphas: tuple[float, ...] = (0.76, 0.84, 0.92, 1.00, 1.08),
    refine_s1: bool = True,
    chunk_rows: int = 256,
    need_w_hat: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """
    Core E2b 1x256 quantization on rotated matrix W_rot [M, K_pad] (K_pad % 256 == 0).
    Supports optional post-Hadamard diagonal Hessian weights h_rot_w [K_pad] (0 extra bytes!).
    Runs row-chunked to keep peak VRAM low under gpu_guard.py.
    """
    dev = W_rot.device
    M, K_pad = W_rot.shape
    assert K_pad % 256 == 0
    n_grp = K_pad // 256

    lut = get_lloyd8_tensor(dev, dtype=torch.float32)
    ladders = get_e2b_ladders_tensor(dev, dtype=torch.float32)  # [16, 4]

    h_4d: Optional[torch.Tensor] = None
    if h_rot_w is not None:
        hw = h_rot_w.to(device=dev, dtype=torch.float32).reshape(-1)
        if hw.numel() < K_pad:
            hw = F.pad(hw, (0, K_pad - hw.numel()), value=0.0)
        elif hw.numel() > K_pad:
            hw = hw[:K_pad]
        hw = hw.clamp(min=0.0)
        mean_hw = float(hw.mean().item())
        if mean_hw > 0.0:
            hw = hw / mean_hw
            # Add tiny floor so zero-activity columns remain well-conditioned
            hw = hw + 1e-6
            h_4d = hw.view(1, n_grp, 16, 16)

    q_all = torch.empty((M, K_pad), device=dev, dtype=torch.uint8)
    tiers_all = torch.empty((M, n_grp, 16), device=dev, dtype=torch.int64)
    scales_s1_all = torch.empty((M, n_grp), device=dev, dtype=torch.float16)
    lidx_all = torch.empty((M, n_grp), device=dev, dtype=torch.int64)
    w_hat_all = torch.empty((M, K_pad), device=dev, dtype=torch.float32) if need_w_hat else None

    for r0 in range(0, M, chunk_rows):
        r1 = min(M, r0 + chunk_rows)
        mc = r1 - r0
        Wt = W_rot[r0:r1].to(torch.float32).view(mc, n_grp, 16, 16)
        max_abs = Wt.abs().amax(dim=(-2, -1))  # [mc, n_grp]
        base_s1 = (max_abs / 7.0).clamp(min=1e-8)

        best_grp_sse = torch.full((mc, n_grp), float("inf"), device=dev, dtype=torch.float32)
        best_s1 = base_s1.to(torch.float16)
        best_lidx = torch.zeros((mc, n_grp), device=dev, dtype=torch.int64)
        best_tiers = torch.zeros((mc, n_grp, 16), device=dev, dtype=torch.int64)

        for alpha in alphas:
            s1_fp16 = (base_s1 * alpha).clamp(min=1e-8).to(torch.float16)
            s1_f = s1_fp16.to(torch.float32).view(mc, n_grp, 1, 1)

            # Precompute |Wt| / s1 and positive LUT once per alpha (avoids 48x divisions/abs!)
            w_abs = Wt.abs()
            az_base = w_abs / s1_f.clamp(min=1e-12)
            t0, t1, t2 = _LLOYD8_POS_THRESH
            pos_lut = lut[4:]  # (0.79736328125, 2.458984375, 4.37109375, 7.0)

            # Tier 0 (ratio = 1.0) is identical across all 16 ladders for this alpha
            mag0 = (az_base >= t0).to(torch.int64) + (az_base >= t1).to(torch.int64) + (az_base >= t2).to(torch.int64)
            err0 = (w_abs - pos_lut[mag0] * s1_f) ** 2
            if h_4d is not None:
                err0 = err0 * h_4d
            sse_t0 = err0.sum(dim=-1)  # [mc, n_grp, 16]
            del mag0, err0

            for lidx in range(16):
                r1_v = float(ladders[lidx, 1].item())
                r2_v = float(ladders[lidx, 2].item())
                r3_v = float(ladders[lidx, 3].item())

                best_t_sse = sse_t0
                best_t_idx = torch.zeros((mc, n_grp, 16), device=dev, dtype=torch.int64)

                for tier_i, r_val in ((1, r1_v), (2, r2_v), (3, r3_v)):
                    mag_t = (
                        (az_base >= (t0 * r_val)).to(torch.int64)
                        + (az_base >= (t1 * r_val)).to(torch.int64)
                        + (az_base >= (t2 * r_val)).to(torch.int64)
                    )
                    errt = (w_abs - pos_lut[mag_t] * (s1_f * r_val)) ** 2
                    if h_4d is not None:
                        errt = errt * h_4d
                    sse_t = errt.sum(dim=-1)
                    better_t = sse_t < best_t_sse
                    best_t_sse = torch.where(better_t, sse_t, best_t_sse)
                    best_t_idx = torch.where(better_t, tier_i, best_t_idx)
                    del mag_t, errt, sse_t

                grp_sse = best_t_sse.sum(dim=-1)  # [mc, n_grp]
                better_g = grp_sse < best_grp_sse
                best_grp_sse = torch.where(better_g, grp_sse, best_grp_sse)
                best_s1 = torch.where(better_g, s1_fp16, best_s1)
                best_lidx = torch.where(better_g, lidx, best_lidx)
                best_tiers = torch.where(better_g.unsqueeze(-1), best_t_idx, best_tiers)

            del w_abs, az_base

        # Finalize codes using best (s1, lidx, tiers)
        ratios = ladders[best_lidx.unsqueeze(-1), best_tiers]  # [mc, n_grp, 16]
        sc_full = (best_s1.to(torch.float32).unsqueeze(-1) * ratios).unsqueeze(-1)  # [mc, n_grp, 16, 1]
        q_ch, wh_ch = _quant_lloyd8(Wt, sc_full, lut)

        # Optional 1-step closed-form weighted least-squares s1 refinement (0 extra bytes)
        if refine_s1:
            rc_mat = lut[q_ch] * ratios.unsqueeze(-1)  # [mc, n_grp, 16, 16]
            if h_4d is not None:
                num = (h_4d * Wt * rc_mat).sum(dim=(-2, -1))
                den = (h_4d * rc_mat * rc_mat).sum(dim=(-2, -1)).clamp(min=1e-12)
            else:
                num = (Wt * rc_mat).sum(dim=(-2, -1))
                den = (rc_mat * rc_mat).sum(dim=(-2, -1)).clamp(min=1e-12)
            s1_ref = (num / den).clamp(min=1e-8).to(torch.float16)
            sc_ref = (s1_ref.to(torch.float32).unsqueeze(-1) * ratios).unsqueeze(-1)
            q_ref, wh_ref = _quant_lloyd8(Wt, sc_ref, lut)

            e_old = (Wt - wh_ch) ** 2
            e_new = (Wt - wh_ref) ** 2
            if h_4d is not None:
                e_old = e_old * h_4d
                e_new = e_new * h_4d
            imp = e_new.sum(dim=(-2, -1)) < e_old.sum(dim=(-2, -1))
            best_s1 = torch.where(imp, s1_ref, best_s1)
            imp4 = imp.unsqueeze(-1).unsqueeze(-1)
            q_ch = torch.where(imp4, q_ref, q_ch)
            wh_ch = torch.where(imp4, wh_ref, wh_ch)
            del rc_mat, s1_ref, sc_ref, q_ref, wh_ref, e_old, e_new

        # Zero out genuinely all-zero groups cleanly
        is_zero_grp = max_abs == 0.0
        if is_zero_grp.any():
            best_s1 = torch.where(is_zero_grp, torch.zeros_like(best_s1), best_s1)
            if need_w_hat:
                wh_ch = torch.where(is_zero_grp.unsqueeze(-1).unsqueeze(-1), torch.zeros_like(wh_ch), wh_ch)

        q_all[r0:r1] = q_ch.reshape(mc, K_pad).to(torch.uint8)
        tiers_all[r0:r1] = best_tiers
        scales_s1_all[r0:r1] = best_s1
        lidx_all[r0:r1] = best_lidx
        if need_w_hat and w_hat_all is not None:
            w_hat_all[r0:r1] = wh_ch.reshape(mc, K_pad)

        del Wt, q_ch, wh_ch, ratios, sc_full

    return q_all, tiers_all, scales_s1_all, lidx_all, w_hat_all


def e2b_compress_matrix(
    W: torch.Tensor,
    h_rot: Optional[torch.Tensor] = None,
    lora_rank: int = 0,
    n_alt_iters: int = 2,
    alphas: tuple[float, ...] = (0.76, 0.84, 0.92, 1.00, 1.08),
    refine_s1: bool = True,
    chunk_rows: int = 256,
) -> dict[str, Any]:
    """
    Compress any 2D weight matrix W [M_orig, K_orig] into VIDA-Turing v3/v4 E2b + FWHT_256 format.
    - Transparently zero-pads K_orig to K_pad = ceil(K_orig / 256) * 256 before FWHT_256.
    - Supports optional post-Hadamard diagonal Hessian `h_rot` (ready for Paso 1 calibration).
    - Supports optional low-rank FP16 residual (`lora_rank > 0`) in rotated domain.
    """
    assert W.ndim == 2, f"Expected 2D weight tensor, got shape {tuple(W.shape)}"
    M_orig, K_orig = int(W.shape[0]), int(W.shape[1])
    K_pad = pad_k_256(K_orig)
    dev = W.device

    if K_pad != K_orig:
        W_pad = torch.zeros((M_orig, K_pad), device=dev, dtype=torch.float32)
        W_pad[:, :K_orig] = W.to(torch.float32)
    else:
        W_pad = W.to(torch.float32)

    W_rot = fwht_256_torch(W_pad)
    if W_pad is not W:
        del W_pad

    U: Optional[torch.Tensor] = None
    V: Optional[torch.Tensor] = None
    eff_lora = min(int(lora_rank), M_orig, K_pad) if lora_rank > 0 else 0
    n_iters = max(1, n_alt_iters) if eff_lora > 0 else 1

    W_target = W_rot
    for it in range(n_iters):
        need_w = eff_lora > 0
        q_u8, tiers, s1, lidx, W_q = _e2b_quant_core(
            W_target,
            h_rot_w=h_rot,
            alphas=alphas,
            refine_s1=refine_s1,
            chunk_rows=chunk_rows,
            need_w_hat=need_w,
        )
        if W_target is not W_rot:
            del W_target
        if eff_lora > 0:
            assert W_q is not None
            W_q.neg_().add_(W_rot)
            U, V = _randomized_svd_fp16(W_q, rank=eff_lora, niter=2)
            del W_q
            if it + 1 < n_iters:
                W_target = W_rot - (U.to(torch.float32) @ V.to(torch.float32))
        else:
            break

    del W_rot

    packed_w = pack_int3(q_u8).contiguous()
    del q_u8
    tile_sel = pack_tile_sel(tiers)
    del tiers
    scales_s1 = s1.contiguous()
    ladder_idx_packed = pack_ladder_idx(lidx)
    del lidx

    codes_bytes = packed_w.numel() * 4
    sel_bytes = tile_sel.numel() * 4
    scales_bytes = scales_s1.numel() * 2
    ladder_bytes = ladder_idx_packed.numel()
    lora_bytes = ((U.numel() + V.numel()) * 2) if (U is not None and V is not None) else 0
    total_bytes = codes_bytes + sel_bytes + scales_bytes + ladder_bytes + lora_bytes

    return {
        "format": "vida_e2b",
        "packed_w": packed_w,
        "tile_sel": tile_sel,
        "scales_s1": scales_s1,
        "ladder_idx_packed": ladder_idx_packed,
        "U": U,
        "V": V,
        "M_orig": M_orig,
        "K_orig": K_orig,
        "M_pad": M_orig,
        "K_pad": K_pad,
        "group_cols": 256,
        "tile_cols": 16,
        "lora_rank": eff_lora,
        "codes_bytes": codes_bytes,
        "sel_bytes": sel_bytes,
        "scales_bytes": scales_bytes,
        "ladder_bytes": ladder_bytes,
        "lora_bytes": lora_bytes,
        "total_bytes": total_bytes,
        "bpw": (total_bytes * 8.0) / max(1, M_orig * K_orig),
    }


def e2b_dequant_rot(
    packed_w: torch.Tensor,
    tile_sel: torch.Tensor,
    scales_s1: torch.Tensor,
    ladder_idx_packed: torch.Tensor,
    M: int,
    K_pad: int,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Pure PyTorch E2b unpack to rotated weight matrix W_rot_hat [M, K_pad] (CPU or CUDA)."""
    dev = packed_w.device
    n_grp = K_pad // 256
    lut = get_lloyd8_tensor(dev, dtype=out_dtype)
    ladders = get_e2b_ladders_tensor(dev, dtype=torch.float32)
    lidx_all = unpack_ladder_idx(ladder_idx_packed, M, n_grp)

    out = torch.empty((M, K_pad), device=dev, dtype=out_dtype)
    row_step = 1024
    for r0 in range(0, M, row_step):
        r1 = min(M, r0 + row_step)
        mc = r1 - r0
        q = unpack_int3(packed_w[r0:r1], mc, K_pad).view(mc, n_grp, 16, 16)
        tiers = unpack_tile_sel(tile_sel[r0:r1])  # [mc, n_grp, 16]
        lidx = lidx_all[r0:r1]  # [mc, n_grp]
        ratios = ladders[lidx.unsqueeze(-1), tiers]  # [mc, n_grp, 16]
        sc = (scales_s1[r0:r1].to(torch.float32).unsqueeze(-1) * ratios).to(out_dtype).unsqueeze(-1)
        out[r0:r1] = (lut[q] * sc).reshape(mc, K_pad)
    return out


# =============================================================================
# 2b. Activation-Aware Rotated-GPTQ (Cholesky in H_256 domain, 0 extra bytes!)
# =============================================================================

_M1_GPTQ = 1.628173828125
_M2_GPTQ = 3.4150390625
_M3_GPTQ = 5.685546875
_V0_GPTQ = 0.79736328125
_V1_GPTQ = 2.458984375
_V2_GPTQ = 4.37109375
_V3_GPTQ = 7.0


def _fast_symmetric_lloyd8_wsse(
    abs_wt: torch.Tensor,
    sc: torch.Tensor,
    h_wt: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Weighted SSE per 16-element tile for symmetric LloydMax_Gauss-8 without bucketize overhead."""
    inv_sc = 1.0 / sc.clamp(min=1e-12)
    a = abs_wt * inv_sc
    c_pos = torch.where(
        a <= _M2_GPTQ,
        torch.where(a <= _M1_GPTQ, _V0_GPTQ, _V1_GPTQ),
        torch.where(a <= _M3_GPTQ, _V2_GPTQ, _V3_GPTQ),
    )
    diff2 = (abs_wt - c_pos * sc).square()
    if h_wt is not None:
        diff2 = diff2 * h_wt
    return diff2.sum(dim=-1)


def _fit_e2b_group_params(
    Wt: torch.Tensor,
    h_grp: Optional[torch.Tensor] = None,
    alphas: tuple[float, ...] = (1.00, 0.90, 0.81, 0.73),
    wls_iters: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Find optimal (best_s1 [mc, n_grp] fp16, best_lidx [mc, n_grp] int64, best_tiers [mc, n_grp, 16] int64)
    for Wt [mc, n_grp, 16, 16] FP32 minimizing h_grp-weighted SSE + closed-form WLS s1 refinement.
    Works identically on CPU and CUDA.
    """
    mc, n_grp, _, _ = Wt.shape
    dev = Wt.device
    lut = get_lloyd8_tensor(dev, dtype=torch.float32)
    lads = get_e2b_ladders_tensor(dev, dtype=torch.float32)

    abs_wt = Wt.abs()
    max_abs = abs_wt.amax(dim=(-2, -1))
    max_abs_safe = max_abs.clamp(min=1e-8)

    best_grp_sse = torch.full((mc, n_grp), float("inf"), device=dev, dtype=torch.float32)
    best_s1 = (max_abs_safe / 7.0).to(torch.float16)
    best_lidx = torch.zeros((mc, n_grp), device=dev, dtype=torch.int64)
    best_tiers = torch.zeros((mc, n_grp, 16), device=dev, dtype=torch.int64)
    h_exp = h_grp.unsqueeze(0) if h_grp is not None else None

    for alpha in alphas:
        s1_fp16 = (max_abs_safe * (alpha / 7.0)).clamp(min=1e-8).to(torch.float16)
        s1_f32 = s1_fp16.to(torch.float32)
        sse_t0 = _fast_symmetric_lloyd8_wsse(abs_wt, s1_f32.view(mc, n_grp, 1, 1), h_grp)

        for li in range(16):
            r_sub = lads[li, 1:].view(3, 1, 1, 1, 1)
            sc_sub = s1_f32.view(1, mc, n_grp, 1, 1) * r_sub
            sse_sub = _fast_symmetric_lloyd8_wsse(abs_wt.unsqueeze(0), sc_sub, h_exp)
            sse4 = torch.cat([sse_t0.unsqueeze(0), sse_sub], dim=0)
            min_sse, tier_idx = sse4.min(dim=0)
            grp_sse = min_sse.sum(dim=-1)

            better = grp_sse < best_grp_sse
            best_grp_sse = torch.where(better, grp_sse, best_grp_sse)
            best_s1 = torch.where(better, s1_fp16, best_s1)
            best_lidx = torch.where(better, li, best_lidx)
            best_tiers = torch.where(better.unsqueeze(-1), tier_idx, best_tiers)

    if wls_iters > 0:
        lads_chosen = lads[best_lidx]  # [mc, n_grp, 4]
        for _ in range(wls_iters):
            ratios = lads[best_lidx.unsqueeze(-1), best_tiers]  # [mc, n_grp, 16]
            sc_cur = (best_s1.to(torch.float32).unsqueeze(-1) * ratios).unsqueeze(-1)
            q_cur, _ = _quant_lloyd8(Wt, sc_cur, lut)
            u_val = ratios.unsqueeze(-1) * lut[q_cur]
            if h_grp is not None:
                hw = h_grp * u_val
                num = (hw * Wt).sum(dim=(-2, -1))
                den = (hw * u_val).sum(dim=(-2, -1)).clamp(min=1e-12)
            else:
                num = (u_val * Wt).sum(dim=(-2, -1))
                den = (u_val * u_val).sum(dim=(-2, -1)).clamp(min=1e-12)
            s1_cand = (num / den).clamp(min=1e-8).to(torch.float16)
            s1_cand_f32 = s1_cand.to(torch.float32)

            sc4 = (s1_cand_f32.unsqueeze(-1) * lads_chosen).permute(2, 0, 1).unsqueeze(-1).unsqueeze(-1)
            sse4 = _fast_symmetric_lloyd8_wsse(abs_wt.unsqueeze(0), sc4, h_exp)
            min_sse, cand_tiers = sse4.min(dim=0)
            cand_grp_sse = min_sse.sum(dim=-1)

            better = cand_grp_sse < best_grp_sse
            if not bool(better.any().item()):
                break
            best_grp_sse = torch.where(better, cand_grp_sse, best_grp_sse)
            best_s1 = torch.where(better, s1_cand, best_s1)
            best_tiers = torch.where(better.unsqueeze(-1), cand_tiers, best_tiers)

    is_zero = max_abs == 0.0
    if is_zero.any():
        best_s1 = torch.where(is_zero, torch.zeros_like(best_s1), best_s1)
    return best_s1, best_lidx, best_tiers


def compute_hessian_rot(
    X: torch.Tensor,
    device: Optional[str | torch.device] = None,
    batch_toks: int = 512,
    max_k_gpu: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute rotated Hessian H_rot = (2 / N) * (X_rot^T @ X_rot) [K_pad, K_pad] and diagonal h_rot = E[X_rot^2].
    Transparently zero-pads X along K from K_orig to K_pad = ceil(K_orig / 256) * 256 before FWHT_256.
    Works on both CPU and CUDA (keeps K_pad <= max_k_gpu on GPU, spills larger K to CPU to stay VRAM-safe).
    """
    x2d = X.reshape(-1, X.shape[-1])
    N, K_orig = int(x2d.shape[0]), int(x2d.shape[1])
    K_pad = pad_k_256(K_orig)
    comp_dev = torch.device(device) if device is not None else x2d.device
    keep_on_dev = (comp_dev.type == "cpu") or (K_pad <= max_k_gpu)

    H = torch.zeros((K_pad, K_pad), device=comp_dev, dtype=torch.float32)
    for i0 in range(0, N, batch_toks):
        i1 = min(N, i0 + batch_toks)
        xb = x2d[i0:i1].to(device=comp_dev, dtype=torch.float32)
        if K_pad != K_orig:
            xb = F.pad(xb, (0, K_pad - K_orig))
        x_rot = fwht_256_torch(xb)
        del xb
        H.addmm_(x_rot.t(), x_rot)
        del x_rot

    H.mul_(2.0 / float(max(N, 1)))
    h_rot = (torch.diagonal(H).clone() * 0.5).clamp(min=1e-12)
    if keep_on_dev:
        return H, h_rot
    H_cpu = H.cpu()
    h_cpu = h_rot.cpu()
    del H, h_rot
    if comp_dev.type == "cuda":
        torch.cuda.empty_cache()
    return H_cpu, h_cpu


def compute_gptq_hinv(H_rot: torch.Tensor, damp: float = 0.50) -> tuple[torch.Tensor, float]:
    """
    Compute upper-triangular Cholesky inverse factor Hinv such that H_d^{-1} = Hinv^T @ Hinv
    via reverse Cholesky (P H_d P = L_rev L_rev^T => Hinv = P L_rev^{-1} P) with ridge damping.
    """
    K = int(H_rot.shape[0])
    dev = H_rot.device
    diag = torch.diagonal(H_rot)
    mean_diag = float(diag.mean().clamp(min=1e-6).item())

    used_damp = float(damp)
    for _ in range(8):
        H_d = H_rot.to(torch.float32).clone()
        H_d.diagonal().add_(used_damp * mean_diag)
        try:
            H_rev = H_d.flip(0, 1)
            L_rev = torch.linalg.cholesky(H_rev)
            del H_rev, H_d
            I_eye = torch.eye(K, device=dev, dtype=torch.float32)
            L_inv = torch.linalg.solve_triangular(L_rev, I_eye, upper=False)
            del L_rev, I_eye
            Hinv = L_inv.flip(0, 1).contiguous()
            del L_inv
            return Hinv, used_damp
        except RuntimeError:
            del H_d
            used_damp = max(used_damp * 2.0, 0.01)
    raise RuntimeError(f"Cholesky factorization failed even with damp={used_damp}")


def compute_block256_hinv(
    X: torch.Tensor,
    device: Optional[str | torch.device] = None,
    damp: float = 0.05,
    batch_toks: int = 512,
) -> tuple[torch.Tensor, float]:
    """Compute block-diagonal [n_grp, 256, 256] Cholesky inverse factors in H_256 domain (low-memory mode)."""
    x2d = X.reshape(-1, X.shape[-1])
    N, K_orig = int(x2d.shape[0]), int(x2d.shape[1])
    K_pad = pad_k_256(K_orig)
    n_grp = K_pad // 256
    comp_dev = torch.device(device) if device is not None else x2d.device

    H_blk = torch.zeros((n_grp, 256, 256), device=comp_dev, dtype=torch.float32)
    for i0 in range(0, N, batch_toks):
        i1 = min(N, i0 + batch_toks)
        xb = x2d[i0:i1].to(device=comp_dev, dtype=torch.float32)
        if K_pad != K_orig:
            xb = F.pad(xb, (0, K_pad - K_orig))
        xr = fwht_256_torch(xb).reshape(i1 - i0, n_grp, 256).permute(1, 0, 2)
        del xb
        H_blk.baddbmm_(xr.transpose(1, 2), xr)
        del xr

    H_blk.mul_(2.0 / float(max(N, 1)))
    mean_d = torch.diagonal(H_blk, dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).clamp(min=1e-6)
    eye256 = torch.eye(256, device=comp_dev, dtype=torch.float32).unsqueeze(0).expand(n_grp, 256, 256)

    used_damp = float(damp)
    for _ in range(8):
        Hd = H_blk + (used_damp * mean_d).unsqueeze(-1) * eye256
        try:
            L_rev = torch.linalg.cholesky(Hd.flip(1, 2))
            L_inv = torch.linalg.solve_triangular(L_rev, eye256, upper=False)
            return L_inv.flip(1, 2).contiguous(), used_damp
        except RuntimeError:
            del Hd
            used_damp = max(used_damp * 2.0, 0.01)
    raise RuntimeError(f"Block-256 Cholesky failed even with damp={used_damp}")


def e2b_compress_matrix_rotated_gptq(
    W: torch.Tensor,
    Hinv: Optional[torch.Tensor] = None,
    H_rot: Optional[torch.Tensor] = None,
    gptq_damp: float = 0.50,
    lora_rank: int = 0,
    alphas: tuple[float, ...] = (1.00, 0.90, 0.81, 0.73),
    wls_iters: int = 2,
    dynamic_tile_tier: bool = True,
    block_diag_only: bool = False,
) -> dict[str, Any]:
    """
    Compress W [M_orig, K_orig] into exact VIDA-Turing v3/v4 E2b + FWHT_256 format (0 extra bytes!)
    using Paso 1's winning Rotated-GPTQ Cholesky error compensator in the H_256 domain.
    - Transparently handles arbitrary M_orig and K_orig (pads K_orig -> K_pad = ceil(K_orig / 256) * 256).
    - Accepts either precomputed `Hinv` ([K_pad, K_pad] or [n_grp, 256, 256]) or raw `H_rot` ([K_pad, K_pad]).
    - Works on both CPU and CUDA.
    """
    assert W.ndim == 2, f"Expected 2D weight tensor, got shape {tuple(W.shape)}"
    M_orig, K_orig = int(W.shape[0]), int(W.shape[1])
    K_pad = pad_k_256(K_orig)
    n_grp = K_pad // 256
    dev = W.device

    if Hinv is None:
        if H_rot is None:
            raise ValueError("e2b_compress_matrix_rotated_gptq requires either Hinv or H_rot.")
        H_use = H_rot.to(torch.float32)
        if H_use.ndim == 2 and H_use.shape[0] != K_pad:
            H_pad = torch.eye(K_pad, device=H_use.device, dtype=torch.float32) * 1e-6
            k_copy = min(int(H_use.shape[0]), K_pad)
            H_pad[:k_copy, :k_copy] = H_use[:k_copy, :k_copy]
            H_use = H_pad
        if block_diag_only and H_use.ndim == 2:
            # Extract block-diagonal [n_grp, 256, 256] and factorize each block
            blks = torch.stack([H_use[g * 256 : (g + 1) * 256, g * 256 : (g + 1) * 256] for g in range(n_grp)], dim=0)
            mean_d = torch.diagonal(blks, dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).clamp(min=1e-6)
            eye256 = torch.eye(256, device=blks.device, dtype=torch.float32).unsqueeze(0).expand(n_grp, 256, 256)
            Hd = blks + (float(gptq_damp) * mean_d).unsqueeze(-1) * eye256
            L_rev = torch.linalg.cholesky(Hd.flip(1, 2))
            Hinv = torch.linalg.solve_triangular(L_rev, eye256, upper=False).flip(1, 2).contiguous()
        else:
            Hinv, _ = compute_gptq_hinv(H_use, damp=gptq_damp)
    else:
        if Hinv.ndim == 3:
            block_diag_only = True

    if K_pad != K_orig:
        W_pad = torch.zeros((M_orig, K_pad), device=dev, dtype=torch.float32)
        W_pad[:, :K_orig] = W.to(torch.float32)
    else:
        W_pad = W.to(torch.float32)

    W_rot = fwht_256_torch(W_pad)
    if W_pad is not W:
        del W_pad

    eff_lora = min(int(lora_rank), M_orig, K_pad) if lora_rank > 0 else 0
    W_rot_orig = W_rot.clone() if eff_lora > 0 else None

    lut = get_lloyd8_tensor(dev, dtype=torch.float32)
    lads = get_e2b_ladders_tensor(dev, dtype=torch.float32)
    shifts_sel = torch.tensor(_TILE_SEL_SHIFTS, device=dev, dtype=torch.int64).view(1, 16)

    q_final = torch.empty((M_orig, K_pad), device=dev, dtype=torch.uint8)
    tile_sel_all = torch.empty((M_orig, n_grp), device=dev, dtype=torch.int32)
    scales_s1_all = torch.empty((M_orig, n_grp), device=dev, dtype=torch.float16)
    lidx_all = torch.empty((M_orig, n_grp), device=dev, dtype=torch.int64)
    W_hat_rot = torch.empty((M_orig, K_pad), device=dev, dtype=torch.float32) if eff_lora > 0 else None

    fit_chunk = 1024
    for g in range(n_grp):
        c0 = g * 256
        c1 = c0 + 256
        W_blk = W_rot[:, c0:c1].clone()  # [M, 256]
        if block_diag_only:
            Hinv_row = None
            Hinv_blk = Hinv[g].to(device=dev, dtype=torch.float32)
        else:
            Hinv_row = Hinv[c0:c1, c0:].to(device=dev, dtype=torch.float32)
            Hinv_blk = Hinv_row[:, :256]

        hinv_diag = Hinv_blk.diagonal().clamp(min=1e-12)
        h_curv = (1.0 / hinv_diag.square()).reshape(1, 1, 16, 16)

        g_s1 = torch.empty((M_orig,), device=dev, dtype=torch.float16)
        g_lidx = torch.empty((M_orig,), device=dev, dtype=torch.int64)
        g_tiers = torch.empty((M_orig, 16), device=dev, dtype=torch.int64)
        for r0 in range(0, M_orig, fit_chunk):
            r1 = min(M_orig, r0 + fit_chunk)
            Wt = W_blk[r0:r1].reshape(r1 - r0, 1, 16, 16)
            bs1, blidx, btiers = _fit_e2b_group_params(
                Wt, h_grp=h_curv, alphas=alphas, wls_iters=wls_iters
            )
            g_s1[r0:r1] = bs1.squeeze(1)
            g_lidx[r0:r1] = blidx.squeeze(1)
            g_tiers[r0:r1] = btiers.squeeze(1)

        s1_f32 = g_s1.to(torch.float32)
        lads_row = lads[g_lidx]  # [M, 4]
        sc_all4 = s1_f32.unsqueeze(1) * lads_row  # [M, 4]
        Err_blk = torch.empty((M_orig, 256), device=dev, dtype=torch.float32)
        h_curv_tiles = h_curv.reshape(16, 16)

        for t in range(16):
            t0 = t * 16
            t1 = t0 + 16
            if dynamic_tile_tier:
                abs_tile = W_blk[:, t0:t1].abs().unsqueeze(0)  # [1, M, 16]
                sc4_t = sc_all4.t().unsqueeze(-1)  # [4, M, 1]
                sse4 = _fast_symmetric_lloyd8_wsse(abs_tile, sc4_t, h_curv_tiles[t].view(1, 1, 16))
                tier_t = sse4.argmin(dim=0)
                g_tiers[:, t] = tier_t
            else:
                tier_t = g_tiers[:, t]

            sc_t = sc_all4.gather(1, tier_t.unsqueeze(1)).squeeze(1)
            is_zero_sc = sc_t == 0.0
            for j in range(t0, t1):
                w_col = W_blk[:, j]
                q_col, w_hat_col = _quant_lloyd8(w_col, sc_t, lut)
                if is_zero_sc.any():
                    w_hat_col = torch.where(is_zero_sc, torch.zeros_like(w_hat_col), w_hat_col)
                q_final[:, c0 + j] = q_col.to(torch.uint8)
                if W_hat_rot is not None:
                    W_hat_rot[:, c0 + j] = w_hat_col

                err_col = (w_col - w_hat_col) / hinv_diag[j]
                Err_blk[:, j] = err_col
                if j + 1 < t1:
                    W_blk[:, j + 1 : t1].addr_(err_col, Hinv_blk[j, j + 1 : t1], alpha=-1.0)

            if t1 < 256:
                W_blk[:, t1:256].addmm_(Err_blk[:, t0:t1], Hinv_blk[t0:t1, t1:256], alpha=-1.0)

        if (not block_diag_only) and (c1 < K_pad):
            assert Hinv_row is not None
            W_rot[:, c1:].addmm_(Err_blk, Hinv_row[:, 256:], alpha=-1.0)

        sel64 = torch.sum((g_tiers & 3) << shifts_sel, dim=-1)
        tile_sel_all[:, g] = torch.where(sel64 >= 0x80000000, sel64 - 0x100000000, sel64).to(torch.int32)
        scales_s1_all[:, g] = g_s1
        lidx_all[:, g] = g_lidx
        del W_blk, Hinv_row, Hinv_blk, Err_blk

    del W_rot
    U: Optional[torch.Tensor] = None
    V: Optional[torch.Tensor] = None
    if eff_lora > 0 and W_rot_orig is not None and W_hat_rot is not None:
        res_rot = W_rot_orig - W_hat_rot
        U, V = _randomized_svd_fp16(res_rot, rank=eff_lora, niter=2)
        del res_rot, W_rot_orig, W_hat_rot

    packed_w = pack_int3(q_final).contiguous()
    del q_final
    ladder_idx_packed = pack_ladder_idx(lidx_all)
    del lidx_all

    codes_bytes = packed_w.numel() * 4
    sel_bytes = tile_sel_all.numel() * 4
    scales_bytes = scales_s1_all.numel() * 2
    ladder_bytes = ladder_idx_packed.numel()
    lora_bytes = ((U.numel() + V.numel()) * 2) if (U is not None and V is not None) else 0
    total_bytes = codes_bytes + sel_bytes + scales_bytes + ladder_bytes + lora_bytes

    return {
        "format": "vida_e2b",
        "packed_w": packed_w,
        "tile_sel": tile_sel_all.contiguous(),
        "scales_s1": scales_s1_all.contiguous(),
        "ladder_idx_packed": ladder_idx_packed,
        "U": U,
        "V": V,
        "M_orig": M_orig,
        "K_orig": K_orig,
        "M_pad": M_orig,
        "K_pad": K_pad,
        "group_cols": 256,
        "tile_cols": 16,
        "lora_rank": eff_lora,
        "codes_bytes": codes_bytes,
        "sel_bytes": sel_bytes,
        "scales_bytes": scales_bytes,
        "ladder_bytes": ladder_bytes,
        "lora_bytes": lora_bytes,
        "total_bytes": total_bytes,
        "bpw": (total_bytes * 8.0) / max(1, M_orig * K_orig),
        "calibrated_method": "rotated_gptq",
    }


def collect_model_hessians_rot(
    model: nn.Module,
    calibration_inputs: Any,
    min_params: int = 65536,
    skip_modules: tuple[str, ...] = ("lm_head",),
    device: Optional[str | torch.device] = None,
    max_k_gpu: int = 4096,
) -> dict[str, torch.Tensor]:
    """
    Collect streaming post-Hadamard Hessians H_rot = (2/N) * (X_rot^T @ X_rot) for every eligible nn.Linear
    in ANY HuggingFace model via lightweight forward hooks (never stores raw activation sequences!).
    `calibration_inputs` can be a 2D tensor [N_seq, seq_len], a list/iterable of input_ids tensors,
    or a list of keyword dicts passed directly to model(**batch).
    """
    model_dev = next(model.parameters()).device if any(True for _ in model.parameters()) else torch.device("cpu")
    run_dev = torch.device(device) if device is not None else model_dev

    h_acc: dict[str, torch.Tensor] = {}
    n_acc: dict[str, int] = {}
    hooks = []

    def _make_hook(mod_name: str, k_orig: int):
        k_pad = pad_k_256(k_orig)
        acc_dev = run_dev if (run_dev.type == "cpu" or k_pad <= max_k_gpu) else torch.device("cpu")

        def _hook(_mod, inputs):
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                return
            x = inputs[0].detach().reshape(-1, k_orig).to(device=run_dev, dtype=torch.float32)
            if x.shape[0] == 0:
                return
            if k_pad != k_orig:
                x = F.pad(x, (0, k_pad - k_orig))
            x_rot = fwht_256_torch(x)
            gram = x_rot.t() @ x_rot
            if gram.device != acc_dev:
                gram = gram.to(acc_dev)
            if mod_name not in h_acc:
                h_acc[mod_name] = gram
                n_acc[mod_name] = int(x_rot.shape[0])
            else:
                h_acc[mod_name].add_(gram)
                n_acc[mod_name] += int(x_rot.shape[0])

        return _hook

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            if _matches_skip(name, skip_modules):
                continue
            if int(mod.in_features) * int(mod.out_features) < min_params:
                continue
            hooks.append(mod.register_forward_pre_hook(_make_hook(name, int(mod.in_features))))

    if isinstance(calibration_inputs, torch.Tensor):
        batches = [calibration_inputs[i : i + 1] for i in range(calibration_inputs.shape[0])] if calibration_inputs.ndim == 2 else [calibration_inputs]
    else:
        batches = list(calibration_inputs)

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for batch in batches:
                if isinstance(batch, dict):
                    b_dev = {k: (v.to(run_dev) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
                    model(**b_dev, use_cache=False)
                else:
                    model(input_ids=batch.to(run_dev), use_cache=False)
    finally:
        for h in hooks:
            h.remove()
        if was_training:
            model.train()

    out: dict[str, torch.Tensor] = {}
    for name, gram in h_acc.items():
        cnt = max(n_acc.get(name, 1), 1)
        out[name] = gram.mul_(2.0 / float(cnt))
    return out


# =============================================================================
# 3. Generalized INT4 odd-symmetric compression & dequantization (arbitrary K)
# =============================================================================


def int4_compress_pack(W: torch.Tensor, group_size: int = 64) -> dict[str, Any]:
    """
    Quantize W [M_orig, K_orig] to odd-symmetric INT4 {-15,-13,...,+15} (4.25 bpw for K%256==0, g=64).
    Transparently zero-pads K_orig to K_pad = ceil(K_orig / 256) * 256 so vida_int4_gemv_v2_sm75
    works on ANY hidden_size!
    """
    assert W.ndim == 2
    M_orig, K_orig = int(W.shape[0]), int(W.shape[1])
    K_pad = pad_k_256(K_orig)
    assert K_pad % group_size == 0 and K_pad % 8 == 0
    dev = W.device

    packed_out = torch.empty((M_orig, K_pad // 8), device=dev, dtype=torch.int32)
    scales_out = torch.empty((M_orig, K_pad // group_size), device=dev, dtype=torch.float16)
    shifts = torch.tensor(_INT4_SHIFTS, device=dev, dtype=torch.int64).view(1, 1, 8)

    row_step = 4096
    for r0 in range(0, M_orig, row_step):
        r1 = min(M_orig, r0 + row_step)
        mc = r1 - r0
        if K_pad != K_orig:
            w_blk = torch.zeros((mc, K_pad), device=dev, dtype=torch.float32)
            w_blk[:, :K_orig] = W[r0:r1].to(torch.float32)
        else:
            w_blk = W[r0:r1].to(torch.float32)

        wg = w_blk.view(mc, K_pad // group_size, group_size)
        amax = wg.abs().amax(dim=-1, keepdim=True)
        sc = (amax / 15.0).clamp(min=1e-8).to(torch.float16)
        sf = sc.to(torch.float32)
        q = torch.round(wg / (2.0 * sf) + 7.5).clamp(0, 15).to(torch.int64).view(mc, K_pad // 8, 8)
        p64 = torch.sum(q << shifts, dim=-1)
        p32 = torch.where(p64 >= 0x80000000, p64 - 0x100000000, p64).to(torch.int32)
        sc_sq = sc.squeeze(-1)
        zero_grp = amax.squeeze(-1) == 0.0
        if zero_grp.any():
            sc_sq = torch.where(zero_grp, torch.zeros_like(sc_sq), sc_sq)
        packed_out[r0:r1] = p32
        scales_out[r0:r1] = sc_sq
        del w_blk, wg, amax, sc, sf, q, p64, p32

    codes_bytes = packed_out.numel() * 4
    scales_bytes = scales_out.numel() * 2
    total_bytes = codes_bytes + scales_bytes
    return {
        "format": "vida_int4",
        "packed_int4": packed_out.contiguous(),
        "scales": scales_out.contiguous(),
        "M_orig": M_orig,
        "K_orig": K_orig,
        "M_pad": M_orig,
        "K_pad": K_pad,
        "group_size": group_size,
        "codes_bytes": codes_bytes,
        "scales_bytes": scales_bytes,
        "total_bytes": total_bytes,
        "bpw": (total_bytes * 8.0) / max(1, M_orig * K_orig),
    }


def int4_dequant_slice(
    packed_int4: torch.Tensor,
    scales: torch.Tensor,
    K_orig: int,
    group_size: int = 64,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize a slice of INT4 packed rows [mc, K_pad // 8] -> [mc, K_orig]."""
    dev = packed_int4.device
    mc, wpr = packed_int4.shape
    K_pad = wpr * 8
    shifts = torch.tensor(_INT4_SHIFTS, device=dev, dtype=torch.int64).view(1, 1, 8)
    p64 = packed_int4.to(torch.int64) & 0xFFFFFFFF
    q = ((p64.unsqueeze(-1) >> shifts) & 15).reshape(mc, K_pad // group_size, group_size)
    c = 2.0 * q.to(out_dtype) - 15.0
    sc = scales.to(out_dtype).unsqueeze(-1)
    w = (c * sc).reshape(mc, K_pad)
    return w[:, :K_orig] if K_pad != K_orig else w


# =============================================================================
# 4. Generalized nn.Module layers: VidaLinearGeneric, FastInt4LmHead, VidaInt4Embedding
# =============================================================================


class VidaLinearGeneric(nn.Module):
    """
    Model-agnostic VIDA-Turing E2b + FWHT_256 Linear module.

    Handles arbitrary (in_features, out_features) including K_orig % 256 != 0 via transparent
    zero-padding to K_pad = ceil(K_orig / 256) * 256 prior to FWHT_256, optional bias,
    optional low-rank FP16 residual, and CUDA (B=1, B<=4, B>4 prefill) + CPU execution paths.
    """

    def __init__(
        self,
        mod: dict[str, Any],
        bias: Optional[torch.Tensor] = None,
        runtime: Optional[VidaCubinRuntime] = None,
        reuse_b1_buffer: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = int(mod["K_orig"])
        self.out_features = int(mod["M_orig"])
        self.K_pad = int(mod["K_pad"])
        self.M_pad = int(mod["M_pad"])
        self.lora_rank = int(mod.get("lora_rank", 0))
        self.bpw = float(mod.get("bpw", 0.0))
        self.total_bytes = int(mod.get("total_bytes", 0))
        self.needs_k_pad = self.K_pad != self.in_features
        self.reuse_b1_buffer = bool(reuse_b1_buffer)
        self._runtime = runtime

        self.register_buffer("packed_w", mod["packed_w"].contiguous())
        self.register_buffer("tile_sel", mod["tile_sel"].contiguous())
        self.register_buffer("scales_s1", mod["scales_s1"].to(torch.float16).contiguous())
        self.register_buffer("ladder_idx_packed", mod["ladder_idx_packed"].contiguous())

        U = mod.get("U")
        V = mod.get("V")
        if U is not None and V is not None and self.lora_rank > 0:
            self.register_buffer("lora_u", U.to(torch.float16).contiguous())
            self.register_buffer("lora_v", V.to(torch.float16).contiguous())
        else:
            self.register_buffer("lora_u", None)
            self.register_buffer("lora_v", None)

        if bias is not None:
            self.register_buffer("bias", bias.detach().clone().contiguous())
        else:
            self.register_buffer("bias", None)

        # Lazily-bound device scratch buffers & ctypes args (invalidated on .to(device))
        self._bound_sig: Optional[tuple[Any, ...]] = None
        self._x_pad_b1: Optional[torch.Tensor] = None
        self._x_rot_b1: Optional[torch.Tensor] = None
        self._y_b1: Optional[torch.Tensor] = None
        self._u_t_16: Optional[torch.Tensor] = None
        self._v_t_16: Optional[torch.Tensor] = None
        self._args_fw_b1 = None
        self._args_gemv_b1 = None

    def _invalidate_bindings(self) -> None:
        self._bound_sig = None
        self._x_pad_b1 = None
        self._x_rot_b1 = None
        self._y_b1 = None
        self._u_t_16 = None
        self._v_t_16 = None
        self._args_fw_b1 = None
        self._args_gemv_b1 = None

    def _apply(self, fn):
        res = super()._apply(fn)
        self._invalidate_bindings()
        return res

    def _get_runtime(self) -> VidaCubinRuntime:
        if self._runtime is None:
            self._runtime = get_vida_runtime()
        return self._runtime

    def _ensure_b1_bindings(self) -> bool:
        if not self.packed_w.is_cuda:
            return False
        rt = self._get_runtime()
        if not rt.ensure_loaded(("v3",)):
            return False

        dev = self.packed_w.device
        sig = (
            dev,
            self.packed_w.data_ptr(),
            self.tile_sel.data_ptr(),
            self.scales_s1.data_ptr(),
            self.ladder_idx_packed.data_ptr(),
        )
        if self._bound_sig == sig and self._args_gemv_b1 is not None:
            return True

        self._x_rot_b1 = torch.empty((1, self.K_pad), device=dev, dtype=torch.float16)
        self._x_pad_b1 = torch.zeros((1, self.K_pad), device=dev, dtype=torch.float16) if self.needs_k_pad else None
        self._y_b1 = torch.empty((1, self.out_features), device=dev, dtype=torch.float16) if self.reuse_b1_buffer else None

        if self.lora_u is not None and self.lora_v is not None:
            self._u_t_16 = self.lora_u.to(torch.float16).t().contiguous()
            self._v_t_16 = self.lora_v.to(torch.float16).t().contiguous()
        else:
            self._u_t_16 = None
            self._v_t_16 = None

        # Pre-bind FWHT_256 args for B=1
        self._p_fw_x = ctypes.c_uint64(self._x_pad_b1.data_ptr() if self._x_pad_b1 is not None else 0)
        self._p_fw_y = ctypes.c_uint64(self._x_rot_b1.data_ptr())
        self._c_fw_nr = ctypes.c_int(1)
        self._c_kpad = ctypes.c_int(self.K_pad)
        self._args_fw_b1 = (ctypes.c_void_p * 4)(
            ctypes.addressof(self._p_fw_x),
            ctypes.addressof(self._p_fw_y),
            ctypes.addressof(self._c_fw_nr),
            ctypes.addressof(self._c_kpad),
        )
        self._gx_fw = ((self.K_pad >> 8) + 3) >> 2

        # Pre-bind E2b GEMV args for B=1
        self._p_w = ctypes.c_uint64(self.packed_w.data_ptr())
        self._p_t = ctypes.c_uint64(self.tile_sel.data_ptr())
        self._p_s = ctypes.c_uint64(self.scales_s1.data_ptr())
        self._p_l = ctypes.c_uint64(self.ladder_idx_packed.data_ptr())
        self._p_xr = ctypes.c_uint64(self._x_rot_b1.data_ptr())
        self._p_y = ctypes.c_uint64(self._y_b1.data_ptr() if self._y_b1 is not None else 0)
        self._c_m = ctypes.c_int(self.out_features)
        self._args_gemv_b1 = (ctypes.c_void_p * 8)(
            ctypes.addressof(self._p_w),
            ctypes.addressof(self._p_t),
            ctypes.addressof(self._p_s),
            ctypes.addressof(self._p_l),
            ctypes.addressof(self._p_xr),
            ctypes.addressof(self._p_y),
            ctypes.addressof(self._c_m),
            ctypes.addressof(self._c_kpad),
        )
        self._gx_gemv = (((self.out_features + 1) >> 1) + 3) >> 2
        self._bound_sig = sig
        return True

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        h_rot: Optional[torch.Tensor] = None,
        H_rot: Optional[torch.Tensor] = None,
        Hinv: Optional[torch.Tensor] = None,
        gptq_damp: float = 0.50,
        gptq_block_diag: bool = False,
        lora_rank: int = 0,
        device: Optional[str | torch.device] = None,
        compute_device: Optional[str | torch.device] = None,
        runtime: Optional[VidaCubinRuntime] = None,
        alphas: tuple[float, ...] = (0.76, 0.84, 0.92, 1.00, 1.08),
        refine_s1: bool = True,
    ) -> "VidaLinearGeneric":
        src_w = linear.weight.detach()
        comp_dev = torch.device(compute_device) if compute_device is not None else src_w.device
        out_dev = torch.device(device) if device is not None else src_w.device

        w_comp = src_w.to(device=comp_dev, dtype=torch.float32)
        if Hinv is not None or H_rot is not None:
            mod = e2b_compress_matrix_rotated_gptq(
                w_comp,
                Hinv=Hinv,
                H_rot=H_rot,
                gptq_damp=gptq_damp,
                lora_rank=lora_rank,
                block_diag_only=gptq_block_diag,
            )
        else:
            mod = e2b_compress_matrix(
                w_comp,
                h_rot=h_rot,
                lora_rank=lora_rank,
                alphas=alphas,
                refine_s1=refine_s1,
            )
        del w_comp

        if out_dev != comp_dev:
            for k, v in list(mod.items()):
                if isinstance(v, torch.Tensor):
                    mod[k] = v.to(device=out_dev)

        bias = linear.bias.detach().to(device=out_dev) if linear.bias is not None else None
        return cls(mod=mod, bias=bias, runtime=runtime)

    def dequantize_weight(self, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Reconstruct effective weight matrix W_hat [out_features, in_features] in original unrotated space."""
        w_rot = e2b_dequant_rot(
            self.packed_w, self.tile_sel, self.scales_s1, self.ladder_idx_packed,
            self.out_features, self.K_pad, out_dtype=torch.float32,
        )
        if self.lora_u is not None and self.lora_v is not None:
            w_rot.addmm_(self.lora_u.to(torch.float32), self.lora_v.to(torch.float32))
        w_unrot = fwht_256_torch(w_rot)
        if self.needs_k_pad:
            w_unrot = w_unrot[:, : self.in_features]
        return w_unrot.to(out_dtype).contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, self.in_features)
        n_tok = x2d.shape[0]
        if n_tok == 0:
            return torch.empty((*orig_shape, self.out_features), device=x.device, dtype=x.dtype)

        if x2d.is_cuda and self._ensure_b1_bindings():
            rt = self._get_runtime()
            stream_ptr = torch.cuda.current_stream(x2d.device).cuda_stream

            # Fast decode path: B == 1 (pre-bound ctypes, 0 scratch allocs)
            if n_tok == 1:
                x_16 = x2d if (x2d.dtype == torch.float16 and x2d.is_contiguous()) else x2d.to(torch.float16).contiguous()
                if self.needs_k_pad:
                    assert self._x_pad_b1 is not None
                    self._x_pad_b1[:, : self.in_features].copy_(x_16)
                    self._p_fw_x.value = self._x_pad_b1.data_ptr()
                else:
                    self._p_fw_x.value = x_16.data_ptr()

                rt.launch("fwht_256_sm75", self._gx_fw, 1, 1, 128, 1, 1, self._args_fw_b1, stream_ptr)

                out = self._y_b1 if self.reuse_b1_buffer else torch.empty(
                    (1, self.out_features), device=x_16.device, dtype=torch.float16
                )
                assert out is not None
                self._p_y.value = out.data_ptr()
                rt.launch("vida_e2b_gemv_v3_sm75", self._gx_gemv, 1, 1, 128, 1, 1, self._args_gemv_b1, stream_ptr)

                if self._v_t_16 is not None and self._u_t_16 is not None:
                    assert self._x_rot_b1 is not None
                    out.addmm_(torch.mm(self._x_rot_b1, self._v_t_16), self._u_t_16)
                if self.bias is not None:
                    out = out + self.bias.to(torch.float16)
                res = out if x.dtype == torch.float16 else out.to(x.dtype)
                return res.view(*orig_shape, self.out_features)

            # Small-batch GEMV path: 1 < B <= 4
            x_16 = x2d if (x2d.dtype == torch.float16 and x2d.is_contiguous()) else x2d.to(torch.float16).contiguous()
            x_pad = F.pad(x_16, (0, self.K_pad - self.in_features)).contiguous() if self.needs_k_pad else x_16
            x_rot = rt.fwht_256(x_pad)

            if n_tok <= 4:
                out = rt.e2b_gemv(
                    self.packed_w, self.tile_sel, self.scales_s1, self.ladder_idx_packed,
                    x_rot, self.out_features, self.K_pad,
                )
                if self._v_t_16 is not None and self._u_t_16 is not None:
                    out.addmm_(torch.mm(x_rot, self._v_t_16), self._u_t_16)
                if self.bias is not None:
                    out = out + self.bias.to(torch.float16)
                return out.to(x.dtype).reshape(*orig_shape, self.out_features)

            # Prefill path: B > 4 (unpack to FP16 + FP16/FP32 GEMM)
            compute_dtype = torch.float16 if n_tok <= 16 else torch.float32
            W_rot = rt.e2b_unpack_to_half(
                self.packed_w, self.tile_sel, self.scales_s1, self.ladder_idx_packed,
                self.out_features, self.K_pad,
            )
            x_rc = x_rot.to(compute_dtype)
            out = F.linear(x_rc, W_rot.to(compute_dtype), None)
            del W_rot
            if self.lora_u is not None and self.lora_v is not None:
                out = out + (x_rc @ self.lora_v.to(compute_dtype).t()) @ self.lora_u.to(compute_dtype).t()
            if self.bias is not None:
                out = out + self.bias.to(compute_dtype)
            return out.to(x.dtype).reshape(*orig_shape, self.out_features)

        # Pure PyTorch CPU / fallback path
        x_f = x2d.to(torch.float32)
        if self.needs_k_pad:
            x_f = F.pad(x_f, (0, self.K_pad - self.in_features))
        x_rot = fwht_256_torch(x_f)
        W_rot = e2b_dequant_rot(
            self.packed_w, self.tile_sel, self.scales_s1, self.ladder_idx_packed,
            self.out_features, self.K_pad, out_dtype=torch.float32,
        )
        out = F.linear(x_rot, W_rot, None)
        del W_rot
        if self.lora_u is not None and self.lora_v is not None:
            out = out + (x_rot @ self.lora_v.to(torch.float32).t()) @ self.lora_u.to(torch.float32).t()
        if self.bias is not None:
            out = out + self.bias.to(torch.float32)
        return out.to(x.dtype).reshape(*orig_shape, self.out_features)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"K_pad={self.K_pad}, bias={self.bias is not None}, "
            f"lora_rank={self.lora_rank}, bpw={self.bpw:.4f}"
        )


class FastInt4LmHead(nn.Module):
    """
    Generalized INT4 odd-symmetric {-15..+15} (4.25 bpw, g=64) lm_head drop-in replacement.
    Supports arbitrary K_orig (auto-padded to multiple of 256 for vida_int4_gemv_v2_sm75),
    optional bias, B<=4 CUDA GEMV, chunked B>4 prefill, and CPU fallback.
    """

    def __init__(
        self,
        mod: dict[str, Any],
        bias: Optional[torch.Tensor] = None,
        runtime: Optional[VidaCubinRuntime] = None,
    ) -> None:
        super().__init__()
        self.in_features = int(mod["K_orig"])
        self.out_features = int(mod["M_orig"])
        self.K_pad = int(mod["K_pad"])
        self.group_size = int(mod.get("group_size", 64))
        self.bpw = float(mod.get("bpw", 0.0))
        self.total_bytes = int(mod.get("total_bytes", 0))
        self.needs_k_pad = self.K_pad != self.in_features
        self._runtime = runtime

        self.register_buffer("packed_int4", mod["packed_int4"].contiguous())
        self.register_buffer("scales", mod["scales"].to(torch.float16).contiguous())
        if bias is not None:
            self.register_buffer("bias", bias.detach().clone().contiguous())
        else:
            self.register_buffer("bias", None)

        self._bound_sig: Optional[tuple[Any, ...]] = None
        self._x_pad_b1: Optional[torch.Tensor] = None
        self._args_b1 = None

    def _apply(self, fn):
        res = super()._apply(fn)
        self._bound_sig = None
        self._x_pad_b1 = None
        self._args_b1 = None
        return res

    def _get_runtime(self) -> VidaCubinRuntime:
        if self._runtime is None:
            self._runtime = get_vida_runtime()
        return self._runtime

    def _ensure_cuda_bindings(self) -> bool:
        if not self.packed_int4.is_cuda:
            return False
        rt = self._get_runtime()
        if not rt.ensure_loaded(("v2",)):
            return False
        dev = self.packed_int4.device
        sig = (dev, self.packed_int4.data_ptr(), self.scales.data_ptr())
        if self._bound_sig == sig and self._args_b1 is not None:
            return True

        self._x_pad_b1 = torch.zeros((1, self.K_pad), device=dev, dtype=torch.float16) if self.needs_k_pad else None
        self._p_w = ctypes.c_uint64(self.packed_int4.data_ptr())
        self._p_s = ctypes.c_uint64(self.scales.data_ptr())
        self._p_x = ctypes.c_uint64(0)
        self._p_y = ctypes.c_uint64(0)
        self._c_m = ctypes.c_int(self.out_features)
        self._c_k = ctypes.c_int(self.K_pad)
        self._args_b1 = (ctypes.c_void_p * 6)(
            ctypes.addressof(self._p_w),
            ctypes.addressof(self._p_s),
            ctypes.addressof(self._p_x),
            ctypes.addressof(self._p_y),
            ctypes.addressof(self._c_m),
            ctypes.addressof(self._c_k),
        )
        self._gx = (self.out_features + 3) >> 2
        self._bound_sig = sig
        return True

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        group_size: int = 64,
        device: Optional[str | torch.device] = None,
        compute_device: Optional[str | torch.device] = None,
        runtime: Optional[VidaCubinRuntime] = None,
    ) -> "FastInt4LmHead":
        src_w = linear.weight.detach()
        comp_dev = torch.device(compute_device) if compute_device is not None else src_w.device
        out_dev = torch.device(device) if device is not None else src_w.device
        mod = int4_compress_pack(src_w.to(device=comp_dev, dtype=torch.float32), group_size=group_size)
        if out_dev != comp_dev:
            for k, v in list(mod.items()):
                if isinstance(v, torch.Tensor):
                    mod[k] = v.to(device=out_dev)
        bias = linear.bias.detach().to(device=out_dev) if linear.bias is not None else None
        return cls(mod=mod, bias=bias, runtime=runtime)

    def dequantize_weight(self, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
        out = torch.empty((self.out_features, self.in_features), device=self.packed_int4.device, dtype=out_dtype)
        row_step = 4096
        for r0 in range(0, self.out_features, row_step):
            r1 = min(self.out_features, r0 + row_step)
            out[r0:r1] = int4_dequant_slice(
                self.packed_int4[r0:r1], self.scales[r0:r1], self.in_features, self.group_size, out_dtype=out_dtype
            )
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, self.in_features)
        n_tok = x2d.shape[0]
        if n_tok == 0:
            return torch.empty((*orig_shape, self.out_features), device=x.device, dtype=x.dtype)

        if x2d.is_cuda and n_tok <= 4 and self._ensure_cuda_bindings():
            rt = self._get_runtime()
            x_16 = x2d if (x2d.dtype == torch.float16 and x2d.is_contiguous()) else x2d.to(torch.float16).contiguous()
            if self.needs_k_pad:
                if n_tok == 1:
                    assert self._x_pad_b1 is not None
                    self._x_pad_b1[:, : self.in_features].copy_(x_16)
                    x_in = self._x_pad_b1
                else:
                    x_in = F.pad(x_16, (0, self.K_pad - self.in_features)).contiguous()
            else:
                x_in = x_16

            out = torch.empty((n_tok, self.out_features), device=x_in.device, dtype=torch.float16)
            self._p_x.value = x_in.data_ptr()
            self._p_y.value = out.data_ptr()
            stream_ptr = torch.cuda.current_stream(x_in.device).cuda_stream
            rt.launch("vida_int4_gemv_v2_sm75", self._gx, n_tok, 1, 128, 1, 1, self._args_b1, stream_ptr)
            if self.bias is not None:
                out = out + self.bias.to(torch.float16)
            return out.to(x.dtype).reshape(*orig_shape, self.out_features)

        # Prefill (B > 4) or CPU fallback: chunked along vocab dimension to keep peak VRAM bounded
        compute_dtype = torch.float16 if (x2d.is_cuda and n_tok <= 16) else torch.float32
        x_c = x2d.to(compute_dtype)
        out = torch.empty((n_tok, self.out_features), device=x_c.device, dtype=compute_dtype)
        row_step = 4096
        for r0 in range(0, self.out_features, row_step):
            r1 = min(self.out_features, r0 + row_step)
            w_blk = int4_dequant_slice(
                self.packed_int4[r0:r1], self.scales[r0:r1], self.in_features, self.group_size, out_dtype=compute_dtype
            )
            b_blk = self.bias[r0:r1].to(compute_dtype) if self.bias is not None else None
            out[:, r0:r1] = F.linear(x_c, w_blk, b_blk)
            del w_blk
        return out.to(x.dtype).reshape(*orig_shape, self.out_features)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"K_pad={self.K_pad}, group_size={self.group_size}, bias={self.bias is not None}, bpw={self.bpw:.4f}"
        )


class VidaInt4Embedding(nn.Module):
    """Optional INT4 embedding wrapper that shares buffers with FastInt4LmHead when embeddings are tied."""

    def __init__(
        self,
        packed_int4: torch.Tensor,
        scales: torch.Tensor,
        num_embeddings: int,
        embedding_dim: int,
        group_size: int = 64,
        padding_idx: Optional[int] = None,
        embed_scale: Optional[torch.Tensor] = None,
        out_dtype: torch.dtype = torch.float16,
    ) -> None:
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.group_size = int(group_size)
        self.padding_idx = padding_idx
        self.out_dtype = out_dtype
        self.register_buffer("packed_int4", packed_int4)
        self.register_buffer("scales", scales)
        if embed_scale is not None:
            self.register_buffer("embed_scale", embed_scale.detach().clone(), persistent=False)
        else:
            self.register_buffer("embed_scale", None, persistent=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        flat = input_ids.reshape(-1).to(device=self.packed_int4.device, dtype=torch.int64)
        emb = int4_dequant_slice(
            self.packed_int4[flat],
            self.scales[flat],
            self.embedding_dim,
            self.group_size,
            out_dtype=torch.float32,
        )
        if self.embed_scale is not None:
            emb = emb * self.embed_scale.to(device=emb.device, dtype=torch.float32)
        return emb.view(*input_ids.shape, self.embedding_dim).to(self.out_dtype)


# =============================================================================
# 4b. 3D Stacked MoE Expert Tensor Support ([num_experts, M, K], e.g. Qwen4-35B-A3B)
# =============================================================================


def compress_moe_3d_tensor(
    W_3d: torch.Tensor,
    H_rot_per_expert: Optional[list[Optional[torch.Tensor]]] = None,
    h_rot_per_expert: Optional[list[Optional[torch.Tensor]]] = None,
    gptq_damp: float = 0.50,
    lora_rank: int = 0,
    compute_device: Optional[str | torch.device] = None,
    out_device: Optional[str | torch.device] = None,
) -> dict[str, Any]:
    """
    Slice and compress a 3D stacked MoE expert weight tensor W_3d [num_experts, M_orig, K_orig]
    into stacked VIDA E2b + FWHT_256 tensors (0 extra metadata overhead per expert).
    Supports optional per-expert Rotated-GPTQ (H_rot_per_expert) or diagonal h_rot_per_expert.
    """
    assert W_3d.ndim == 3, f"Expected 3D MoE tensor [E, M, K], got shape {tuple(W_3d.shape)}"
    num_experts, M_orig, K_orig = int(W_3d.shape[0]), int(W_3d.shape[1]), int(W_3d.shape[2])
    K_pad = pad_k_256(K_orig)
    comp_dev = torch.device(compute_device) if compute_device is not None else W_3d.device
    dst_dev = torch.device(out_device) if out_device is not None else comp_dev

    pw_list, ts_list, s1_list, li_list = [], [], [], []
    u_list, v_list = [], []
    total_bytes = 0
    eff_lora = 0

    for e in range(num_experts):
        w_e = W_3d[e].to(device=comp_dev, dtype=torch.float32)
        H_e = H_rot_per_expert[e] if (H_rot_per_expert is not None and e < len(H_rot_per_expert)) else None
        h_e = h_rot_per_expert[e] if (h_rot_per_expert is not None and e < len(h_rot_per_expert)) else None
        if H_e is not None:
            mod_e = e2b_compress_matrix_rotated_gptq(w_e, H_rot=H_e, gptq_damp=gptq_damp, lora_rank=lora_rank)
        else:
            mod_e = e2b_compress_matrix(w_e, h_rot=h_e, lora_rank=lora_rank)
        del w_e

        pw_list.append(mod_e["packed_w"].to(dst_dev))
        ts_list.append(mod_e["tile_sel"].to(dst_dev))
        s1_list.append(mod_e["scales_s1"].to(dst_dev))
        li_list.append(mod_e["ladder_idx_packed"].to(dst_dev))
        eff_lora = mod_e["lora_rank"]
        if mod_e["U"] is not None and mod_e["V"] is not None:
            u_list.append(mod_e["U"].to(dst_dev))
            v_list.append(mod_e["V"].to(dst_dev))
        total_bytes += mod_e["total_bytes"]
        del mod_e
        if comp_dev.type == "cuda":
            torch.cuda.empty_cache()

    packed_w = torch.stack(pw_list, dim=0).contiguous()
    tile_sel = torch.stack(ts_list, dim=0).contiguous()
    scales_s1 = torch.stack(s1_list, dim=0).contiguous()
    ladder_idx_packed = torch.stack(li_list, dim=0).contiguous()
    U = torch.stack(u_list, dim=0).contiguous() if u_list else None
    V = torch.stack(v_list, dim=0).contiguous() if v_list else None

    return {
        "format": "vida_e2b_moe_3d",
        "num_experts": num_experts,
        "packed_w": packed_w,
        "tile_sel": tile_sel,
        "scales_s1": scales_s1,
        "ladder_idx_packed": ladder_idx_packed,
        "U": U,
        "V": V,
        "M_orig": M_orig,
        "K_orig": K_orig,
        "M_pad": M_orig,
        "K_pad": K_pad,
        "lora_rank": eff_lora,
        "total_bytes": total_bytes,
        "bpw": (total_bytes * 8.0) / max(1, num_experts * M_orig * K_orig),
    }


def dequantize_moe_3d_expert(
    mod: dict[str, Any],
    expert_idx: int,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Reconstruct single expert weight [M_orig, K_orig] from a stacked vida_e2b_moe_3d dict."""
    w_rot = e2b_dequant_rot(
        mod["packed_w"][expert_idx],
        mod["tile_sel"][expert_idx],
        mod["scales_s1"][expert_idx],
        mod["ladder_idx_packed"][expert_idx],
        int(mod["M_orig"]),
        int(mod["K_pad"]),
        out_dtype=torch.float32,
    )
    if mod.get("U") is not None and mod.get("V") is not None:
        w_rot.addmm_(mod["U"][expert_idx].to(torch.float32), mod["V"][expert_idx].to(torch.float32))
    w = fwht_256_torch(w_rot)
    K_orig = int(mod["K_orig"])
    if int(mod["K_pad"]) != K_orig:
        w = w[:, :K_orig]
    return w.to(out_dtype).contiguous()


class VidaMoEExpertsGeneric(nn.Module):
    """
    Zero-copy stacked MoE expert bank in VIDA E2b + FWHT_256 format ([E, M_orig, K_orig]).
    Dispatches individual expert slices directly to VidaCubinRuntime on CUDA (B<=4 GEMV / B>4 unpack+GEMM)
    or pure PyTorch on CPU.
    """

    def __init__(self, mod: dict[str, Any], runtime: Optional[VidaCubinRuntime] = None) -> None:
        super().__init__()
        self.num_experts = int(mod["num_experts"])
        self.in_features = int(mod["K_orig"])
        self.out_features = int(mod["M_orig"])
        self.K_pad = int(mod["K_pad"])
        self.M_pad = int(mod["M_pad"])
        self.lora_rank = int(mod.get("lora_rank", 0))
        self.bpw = float(mod.get("bpw", 0.0))
        self.total_bytes = int(mod.get("total_bytes", 0))
        self.needs_k_pad = self.K_pad != self.in_features
        self._runtime = runtime

        self.register_buffer("packed_w", mod["packed_w"].contiguous())
        self.register_buffer("tile_sel", mod["tile_sel"].contiguous())
        self.register_buffer("scales_s1", mod["scales_s1"].to(torch.float16).contiguous())
        self.register_buffer("ladder_idx_packed", mod["ladder_idx_packed"].contiguous())
        if mod.get("U") is not None and mod.get("V") is not None and self.lora_rank > 0:
            self.register_buffer("lora_u", mod["U"].to(torch.float16).contiguous())
            self.register_buffer("lora_v", mod["V"].to(torch.float16).contiguous())
        else:
            self.register_buffer("lora_u", None)
            self.register_buffer("lora_v", None)

    @classmethod
    def from_tensor(
        cls,
        W_3d: torch.Tensor,
        H_rot_per_expert: Optional[list[Optional[torch.Tensor]]] = None,
        h_rot_per_expert: Optional[list[Optional[torch.Tensor]]] = None,
        gptq_damp: float = 0.50,
        lora_rank: int = 0,
        device: Optional[str | torch.device] = None,
        compute_device: Optional[str | torch.device] = None,
        runtime: Optional[VidaCubinRuntime] = None,
    ) -> "VidaMoEExpertsGeneric":
        mod = compress_moe_3d_tensor(
            W_3d,
            H_rot_per_expert=H_rot_per_expert,
            h_rot_per_expert=h_rot_per_expert,
            gptq_damp=gptq_damp,
            lora_rank=lora_rank,
            compute_device=compute_device,
            out_device=device,
        )
        return cls(mod=mod, runtime=runtime)

    def _get_runtime(self) -> VidaCubinRuntime:
        if self._runtime is None:
            self._runtime = get_vida_runtime()
        return self._runtime

    def dequantize_expert(self, expert_idx: int, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return dequantize_moe_3d_expert(
            {
                "packed_w": self.packed_w,
                "tile_sel": self.tile_sel,
                "scales_s1": self.scales_s1,
                "ladder_idx_packed": self.ladder_idx_packed,
                "U": self.lora_u,
                "V": self.lora_v,
                "M_orig": self.out_features,
                "K_orig": self.in_features,
                "K_pad": self.K_pad,
            },
            expert_idx=expert_idx,
            out_dtype=out_dtype,
        )

    def forward_expert(self, expert_idx: int, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, self.in_features)
        n_tok = int(x2d.shape[0])
        if n_tok == 0:
            return torch.empty((*orig_shape, self.out_features), device=x.device, dtype=x.dtype)

        pw = self.packed_w[expert_idx]
        ts = self.tile_sel[expert_idx]
        s1 = self.scales_s1[expert_idx]
        li = self.ladder_idx_packed[expert_idx]

        if x2d.is_cuda and self.packed_w.is_cuda:
            rt = self._get_runtime()
            if rt.ensure_loaded(("v3",)):
                x_16 = x2d if (x2d.dtype == torch.float16 and x2d.is_contiguous()) else x2d.to(torch.float16).contiguous()
                x_pad = F.pad(x_16, (0, self.K_pad - self.in_features)).contiguous() if self.needs_k_pad else x_16
                x_rot = rt.fwht_256(x_pad)
                if n_tok <= 4:
                    out = rt.e2b_gemv(pw, ts, s1, li, x_rot, self.out_features, self.K_pad)
                    if self.lora_u is not None and self.lora_v is not None:
                        out.addmm_(torch.mm(x_rot, self.lora_v[expert_idx].t()), self.lora_u[expert_idx].t())
                    return out.to(x.dtype).reshape(*orig_shape, self.out_features)
                compute_dtype = torch.float16 if n_tok <= 16 else torch.float32
                W_rot = rt.e2b_unpack_to_half(pw, ts, s1, li, self.out_features, self.K_pad)
                x_rc = x_rot.to(compute_dtype)
                out = F.linear(x_rc, W_rot.to(compute_dtype), None)
                del W_rot
                if self.lora_u is not None and self.lora_v is not None:
                    out = out + (x_rc @ self.lora_v[expert_idx].to(compute_dtype).t()) @ self.lora_u[expert_idx].to(compute_dtype).t()
                return out.to(x.dtype).reshape(*orig_shape, self.out_features)

        x_f = x2d.to(torch.float32)
        if self.needs_k_pad:
            x_f = F.pad(x_f, (0, self.K_pad - self.in_features))
        x_rot = fwht_256_torch(x_f)
        W_rot = e2b_dequant_rot(pw, ts, s1, li, self.out_features, self.K_pad, out_dtype=torch.float32)
        out = F.linear(x_rot, W_rot, None)
        if self.lora_u is not None and self.lora_v is not None:
            out = out + (x_rot @ self.lora_v[expert_idx].to(torch.float32).t()) @ self.lora_u[expert_idx].to(torch.float32).t()
        return out.to(x.dtype).reshape(*orig_shape, self.out_features)

    def forward_routed(self, x: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor) -> torch.Tensor:
        """Compute top-k routed MoE linear projection: sum_k topk_weights[t, k] * E_{topk_ids[t, k]}(x[t])."""
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, self.in_features)
        ids_2d = topk_ids.reshape(-1, topk_ids.shape[-1])
        wts_2d = topk_weights.reshape(-1, topk_weights.shape[-1])
        out = torch.zeros((x2d.shape[0], self.out_features), device=x.device, dtype=torch.float32)
        for e in torch.unique(ids_2d).tolist():
            tok_idx, slot_idx = torch.where(ids_2d == e)
            y_e = self.forward_expert(int(e), x2d[tok_idx]).to(torch.float32)
            out.index_add_(0, tok_idx, y_e * wts_2d[tok_idx, slot_idx].to(torch.float32).unsqueeze(-1))
        return out.to(x.dtype).reshape(*orig_shape, self.out_features)

    def extra_repr(self) -> str:
        return (
            f"num_experts={self.num_experts}, in_features={self.in_features}, "
            f"out_features={self.out_features}, K_pad={self.K_pad}, bpw={self.bpw:.4f}"
        )


# =============================================================================
# 5. Optional Architecture Plugin Hook (zero hardcoding in core adapter)
# =============================================================================


class ArchitecturePlugin:
    """Extensible hook for model-family-specific optional kernel fusions."""

    name: str = "base"

    def matches(self, model: nn.Module) -> bool:
        return False

    def apply(self, model: nn.Module, runtime: Optional[VidaCubinRuntime], device: torch.device) -> dict[str, Any]:
        return {"applied": False}


class Qwen35OptionalPlugin(ArchitecturePlugin):
    """
    Detects Qwen3.5 modules dynamically (via model_type / module class names) without hardcoding
    any Qwen3.5 dependency in the core HuggingFace adapter.
    """

    name = "qwen3_5_optional"

    def matches(self, model: nn.Module) -> bool:
        cfg = getattr(model, "config", None)
        mtype = str(getattr(cfg, "model_type", "")).lower()
        if "qwen3_5" in mtype or "qwen3.5" in mtype:
            return True
        for mod in model.modules():
            cname = type(mod).__name__
            if cname in ("Qwen3_5RMSNorm", "Qwen3_5GatedDeltaNet", "Qwen3_5MLP"):
                return True
        return False

    def apply(self, model: nn.Module, runtime: Optional[VidaCubinRuntime], device: torch.device) -> dict[str, Any]:
        detected = []
        for name, mod in model.named_modules():
            cname = type(mod).__name__
            if cname in ("Qwen3_5RMSNorm", "Qwen3_5GatedDeltaNet", "Qwen3_5MLP"):
                detected.append((name, cname))
        return {
            "applied": True,
            "detected_qwen35_modules": len(detected),
            "v2_kernels_ready": bool(
                device.type == "cuda" and runtime is not None and runtime.ensure_loaded(("v2",))
            ),
        }


ARCHITECTURE_PLUGINS: list[ArchitecturePlugin] = [Qwen35OptionalPlugin()]


def register_architecture_plugin(plugin: ArchitecturePlugin) -> None:
    if not any(p.name == plugin.name for p in ARCHITECTURE_PLUGINS):
        ARCHITECTURE_PLUGINS.append(plugin)


# =============================================================================
# 6. Generic Model Quantization, Save/Load Checkpoints & Streaming Safetensors
# =============================================================================


def _get_parent_and_attr(root: nn.Module, full_name: str) -> tuple[nn.Module, str]:
    parts = full_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    return parent, parts[-1]


def _set_submodule(root: nn.Module, full_name: str, new_module: nn.Module) -> None:
    parent, attr = _get_parent_and_attr(root, full_name)
    setattr(parent, attr, new_module)


def _matches_skip(full_name: str, skip_modules: tuple[str, ...]) -> bool:
    leaf = full_name.split(".")[-1]
    for pat in skip_modules:
        if full_name == pat or leaf == pat or full_name.endswith("." + pat) or fnmatch.fnmatch(full_name, pat):
            return True
    return False


def _find_lm_head_name(model: nn.Module) -> Optional[str]:
    out_emb = None
    if hasattr(model, "get_output_embeddings"):
        try:
            out_emb = model.get_output_embeddings()
        except Exception:
            out_emb = None
    if out_emb is not None:
        for name, mod in model.named_modules():
            if mod is out_emb:
                return name
    if hasattr(model, "lm_head") and isinstance(getattr(model, "lm_head"), nn.Linear):
        return "lm_head"
    return None


def _find_input_embedding_name(model: nn.Module) -> Optional[str]:
    in_emb = None
    if hasattr(model, "get_input_embeddings"):
        try:
            in_emb = model.get_input_embeddings()
        except Exception:
            in_emb = None
    if in_emb is not None:
        for name, mod in model.named_modules():
            if mod is in_emb:
                return name
    return None


def _detect_auto_model_class_name(model: nn.Module) -> str:
    cname = type(model).__name__
    if "ConditionalGeneration" in cname or "ImageTextToText" in cname:
        return "AutoModelForImageTextToText"
    if "CausalLM" in cname:
        return "AutoModelForCausalLM"
    return "AutoModel"


def _instantiate_meta_model_from_config(
    config: Any,
    weight_map: Optional[dict[str, str]] = None,
    preferred_auto_class: Optional[str] = None,
) -> tuple[nn.Module, str]:
    """
    Instantiate a HuggingFace model skeleton on 'meta' device across both standard CausalLM
    and multimodal ForConditionalGeneration configs (e.g. Qwen3.5-4B with text_config + model.language_model.*).
    When `weight_map` is provided, scores candidates by parameter key overlap so prefixes always match 1-to-1.
    """
    import transformers as tf

    arch_list = list(getattr(config, "architectures", None) or [])
    has_text_cfg = getattr(config, "text_config", None) is not None

    if preferred_auto_class:
        candidates = [preferred_auto_class, "AutoModelForCausalLM", "AutoModelForImageTextToText", "AutoModel"]
    elif has_text_cfg or any("ConditionalGeneration" in a for a in arch_list):
        candidates = ["AutoModelForImageTextToText", "AutoModelForCausalLM", "AutoModel"]
    else:
        candidates = ["AutoModelForCausalLM", "AutoModelForImageTextToText", "AutoModel"]

    # Deduplicate preserving priority order
    ordered: list[str] = []
    for c in candidates:
        if c not in ordered and hasattr(tf, c):
            ordered.append(c)

    wm_keys = set(weight_map.keys()) if weight_map else None
    best_pair: Optional[tuple[int, nn.Module, str]] = None
    last_err: Optional[Exception] = None

    for auto_name in ordered:
        auto_cls = getattr(tf, auto_name)
        try:
            with torch.device("meta"):
                m = auto_cls.from_config(config)
        except Exception as exc:
            last_err = exc
            continue

        if wm_keys is None:
            return m, auto_name

        param_keys = {k for k, _ in m.named_parameters()} | {k for k, _ in m.named_buffers()}
        overlap = len(param_keys & wm_keys)
        if best_pair is None or overlap > best_pair[0]:
            best_pair = (overlap, m, auto_name)
        if overlap > 0 and overlap >= int(0.8 * min(len(param_keys), len(wm_keys))):
            return m, auto_name

    if best_pair is not None:
        return best_pair[1], best_pair[2]
    raise RuntimeError(f"Could not instantiate HuggingFace model skeleton from config {type(config).__name__}: {last_err}")


def quantize_hf_model_in_place(
    model: nn.Module,
    min_params: int = 65536,
    skip_modules: tuple[str, ...] = ("lm_head",),
    compress_lm_head_int4: bool = True,
    device: str | torch.device = "cuda",
    lora_rank: int = 0,
    h_rot_map: Optional[dict[str, torch.Tensor]] = None,
    H_rot_map: Optional[dict[str, torch.Tensor]] = None,
    Hinv_map: Optional[dict[str, torch.Tensor]] = None,
    calibration_inputs: Optional[Any] = None,
    gptq_damp: float = 0.50,
    gptq_block_diag: bool = False,
    target_arch: Optional[str] = None,
    runtime: Optional[VidaCubinRuntime] = None,
    enable_arch_plugins: bool = True,
    compress_tied_embeddings: bool = False,
    alphas: tuple[float, ...] = (0.76, 0.84, 0.92, 1.00, 1.08),
    refine_s1: bool = True,
    verbose: bool = False,
) -> dict[str, Any]:
    """
    Recursively traverse any HuggingFace AutoModelForCausalLM / ForConditionalGeneration and replace
    eligible nn.Linear modules with VidaLinearGeneric (E2b + FWHT_256, optionally calibrated via
    Rotated-GPTQ when `calibration_inputs`, `H_rot_map`, or `Hinv_map` is provided) and optionally
    replace lm_head with FastInt4LmHead (INT4).
    """
    t0 = time.perf_counter()
    target_dev = torch.device(device)
    if target_dev.type == "cuda" and runtime is None:
        runtime = get_vida_runtime(target_arch=target_arch)
        runtime.ensure_loaded(("v3", "v2") if compress_lm_head_int4 else ("v3",))

    # Optional on-the-fly streaming Hessian collection via forward hooks for Rotated-GPTQ
    if calibration_inputs is not None and H_rot_map is None and Hinv_map is None:
        H_rot_map = collect_model_hessians_rot(
            model,
            calibration_inputs=calibration_inputs,
            min_params=min_params,
            skip_modules=skip_modules,
            device=target_dev if next(model.parameters()).device == target_dev else None,
        )

    lm_head_name = _find_lm_head_name(model)
    in_emb_name = _find_input_embedding_name(model)

    # Detect tied embeddings before mutating lm_head
    in_emb_mod = dict(model.named_modules()).get(in_emb_name) if in_emb_name else None
    lm_head_mod = dict(model.named_modules()).get(lm_head_name) if lm_head_name else None
    embeddings_tied = (
        in_emb_mod is not None
        and lm_head_mod is not None
        and hasattr(in_emb_mod, "weight")
        and hasattr(lm_head_mod, "weight")
        and in_emb_mod.weight.data_ptr() == lm_head_mod.weight.data_ptr()
    )

    # Collect all nn.Linear modules upfront before replacing
    linear_entries: list[tuple[str, nn.Linear]] = [
        (name, mod) for name, mod in model.named_modules() if isinstance(mod, nn.Linear)
    ]

    quantized_modules: list[dict[str, Any]] = []
    num_e2b = 0
    num_e2b_gptq = 0
    num_int4 = 0
    num_skipped_small = 0
    num_skipped_explicit = 0
    quantized_params = 0
    quantized_bytes = 0

    for full_name, lin in linear_entries:
        n_params = int(lin.in_features) * int(lin.out_features)
        is_lm_head = (lm_head_name is not None and full_name == lm_head_name)

        if is_lm_head and compress_lm_head_int4:
            # If tied with input embeddings and keeping input embeddings uncompressed, detach a safe copy
            if embeddings_tied and not compress_tied_embeddings and in_emb_mod is not None:
                in_emb_mod.weight = nn.Parameter(in_emb_mod.weight.detach().clone(), requires_grad=False)
                embeddings_tied_now = False
            else:
                embeddings_tied_now = embeddings_tied

            new_lm = FastInt4LmHead.from_linear(
                lin,
                group_size=64,
                device=target_dev,
                compute_device=target_dev,
                runtime=runtime,
            )
            _set_submodule(model, full_name, new_lm)

            if embeddings_tied_now and compress_tied_embeddings and in_emb_name and in_emb_mod is not None:
                emb_scale = getattr(in_emb_mod, "embed_scale", None)
                emb_dtype = torch.float16 if target_dev.type == "cuda" else in_emb_mod.weight.dtype
                new_emb = VidaInt4Embedding(
                    packed_int4=new_lm.packed_int4,
                    scales=new_lm.scales,
                    num_embeddings=in_emb_mod.num_embeddings,
                    embedding_dim=in_emb_mod.embedding_dim,
                    group_size=64,
                    padding_idx=getattr(in_emb_mod, "padding_idx", None),
                    embed_scale=emb_scale,
                    out_dtype=emb_dtype,
                ).to(target_dev)
                _set_submodule(model, in_emb_name, new_emb)

            num_int4 += 1
            quantized_params += n_params
            quantized_bytes += new_lm.total_bytes
            quantized_modules.append(
                {
                    "name": full_name,
                    "format": "vida_int4",
                    "in_features": lin.in_features,
                    "out_features": lin.out_features,
                    "K_pad": new_lm.K_pad,
                    "bpw": round(new_lm.bpw, 4),
                    "total_bytes": new_lm.total_bytes,
                }
            )
            if verbose:
                print(f"  [INT4] {full_name}: [{lin.out_features}, {lin.in_features}] -> {new_lm.bpw:.3f} bpw")
            continue

        if _matches_skip(full_name, skip_modules):
            num_skipped_explicit += 1
            continue

        if n_params < min_params:
            num_skipped_small += 1
            continue

        h_rot = h_rot_map.get(full_name) if h_rot_map is not None else None
        H_rot = H_rot_map.get(full_name) if H_rot_map is not None else None
        Hinv = Hinv_map.get(full_name) if Hinv_map is not None else None
        used_gptq = (H_rot is not None) or (Hinv is not None)

        new_lin = VidaLinearGeneric.from_linear(
            lin,
            h_rot=h_rot,
            H_rot=H_rot,
            Hinv=Hinv,
            gptq_damp=gptq_damp,
            gptq_block_diag=gptq_block_diag,
            lora_rank=lora_rank,
            device=target_dev,
            compute_device=target_dev,
            runtime=runtime,
            alphas=alphas,
            refine_s1=refine_s1,
        )
        _set_submodule(model, full_name, new_lin)

        num_e2b += 1
        if used_gptq:
            num_e2b_gptq += 1
        quantized_params += n_params
        quantized_bytes += new_lin.total_bytes
        quantized_modules.append(
            {
                "name": full_name,
                "format": "vida_e2b",
                "calibrated": "rotated_gptq" if used_gptq else ("h_rot" if h_rot is not None else "zero_shot"),
                "in_features": lin.in_features,
                "out_features": lin.out_features,
                "K_pad": new_lin.K_pad,
                "bpw": round(new_lin.bpw, 4),
                "total_bytes": new_lin.total_bytes,
            }
        )
        if verbose:
            tag = "E2b+GPTQ" if used_gptq else "E2b"
            print(
                f"  [{tag:<8}] {full_name}: [{lin.out_features}, {lin.in_features}] "
                f"(K_pad={new_lin.K_pad}) -> {new_lin.bpw:.4f} bpw"
            )

    # Move remaining non-quantized modules (embeddings, norms, rotary buffers, small linears) to target device
    model.to(target_dev)
    if target_dev.type == "cuda":
        torch.cuda.empty_cache()

    # Optional architecture plugin hooks (no model family hardcoded here!)
    applied_plugins: dict[str, Any] = {}
    if enable_arch_plugins:
        for plugin in ARCHITECTURE_PLUGINS:
            if plugin.matches(model):
                applied_plugins[plugin.name] = plugin.apply(model, runtime=runtime, device=target_dev)

    # Exact byte accounting across the entire model
    unquant_params = 0
    unquant_bytes = 0
    seen_ptrs: set[int] = set()
    for pname, p in model.named_parameters():
        ptr = p.data_ptr()
        if ptr not in seen_ptrs:
            seen_ptrs.add(ptr)
            unquant_params += p.numel()
            unquant_bytes += p.numel() * p.element_size()

    total_params = quantized_params + unquant_params
    total_compressed_bytes = quantized_bytes + unquant_bytes
    total_fp16_bytes = total_params * 2

    e2b_params = sum(m["in_features"] * m["out_features"] for m in quantized_modules if m["format"] == "vida_e2b")
    e2b_bytes = sum(m["total_bytes"] for m in quantized_modules if m["format"] == "vida_e2b")

    cfg = getattr(model, "config", None)
    stats = {
        "model_class": type(model).__name__,
        "model_type": getattr(cfg, "model_type", "unknown"),
        "device": str(target_dev),
        "embeddings_originally_tied": embeddings_tied,
        "num_linear_total": len(linear_entries),
        "num_e2b_quantized": num_e2b,
        "num_e2b_rotated_gptq": num_e2b_gptq,
        "num_int4_quantized": num_int4,
        "num_skipped_small": num_skipped_small,
        "num_skipped_explicit": num_skipped_explicit,
        "e2b_params": e2b_params,
        "e2b_bytes": e2b_bytes,
        "e2b_bpw": round((e2b_bytes * 8.0) / max(1, e2b_params), 4) if e2b_params else 0.0,
        "quantized_params": quantized_params,
        "quantized_bytes": quantized_bytes,
        "quantized_bpw": round((quantized_bytes * 8.0) / max(1, quantized_params), 4) if quantized_params else 0.0,
        "unquantized_params": unquant_params,
        "unquantized_bytes": unquant_bytes,
        "total_params": total_params,
        "total_compressed_bytes": total_compressed_bytes,
        "total_fp16_bytes": total_fp16_bytes,
        "effective_total_bpw": round((total_compressed_bytes * 8.0) / max(1, total_params), 4),
        "compression_ratio_vs_fp16": round(total_fp16_bytes / max(1, total_compressed_bytes), 3),
        "applied_plugins": applied_plugins,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "quantized_modules": quantized_modules,
    }
    return stats


def save_vida_hf_checkpoint(
    model: nn.Module,
    out_dir: str | pathlib.Path,
    extra_metadata: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Save a quantized HuggingFace model into a portable, pickle-free checkpoint directory:
      - config.json (standard HF AutoConfig)
      - vida_hf_manifest.json (quantized layer metadata + non-persistent buffer list + tied tensor map)
      - vida_weights.safetensors (all quantized buffers + remaining raw weights/buffers)
    """
    out_p = pathlib.Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    if hasattr(model, "config") and model.config is not None:
        model.config.save_pretrained(str(out_p))

    quantized_layers: dict[str, dict[str, Any]] = {}
    quant_prefixes: list[str] = []
    tensors: dict[str, torch.Tensor] = {}
    ptr_to_key: dict[tuple[int, tuple[int, ...], str], str] = {}
    tied_tensors: dict[str, str] = {}

    def _add_tensor(key: str, t: torch.Tensor) -> None:
        cpu_t = t.detach().cpu().contiguous()
        # Deduplicate tensors that share original storage (e.g. tied lm_head/embed_tokens)
        sig = (t.data_ptr(), tuple(t.shape), str(t.dtype))
        if sig in ptr_to_key:
            tied_tensors[key] = ptr_to_key[sig]
        else:
            ptr_to_key[sig] = key
            tensors[key] = cpu_t

    for name, mod in model.named_modules():
        if isinstance(mod, VidaLinearGeneric):
            quant_prefixes.append(name + ".")
            quantized_layers[name] = {
                "format": "vida_e2b",
                "in_features": mod.in_features,
                "out_features": mod.out_features,
                "K_pad": mod.K_pad,
                "M_pad": mod.M_pad,
                "lora_rank": mod.lora_rank,
                "has_bias": mod.bias is not None,
                "bpw": mod.bpw,
                "total_bytes": mod.total_bytes,
            }
            _add_tensor(f"{name}.packed_w", mod.packed_w)
            _add_tensor(f"{name}.tile_sel", mod.tile_sel)
            _add_tensor(f"{name}.scales_s1", mod.scales_s1)
            _add_tensor(f"{name}.ladder_idx_packed", mod.ladder_idx_packed)
            if mod.lora_u is not None and mod.lora_v is not None:
                _add_tensor(f"{name}.lora_u", mod.lora_u)
                _add_tensor(f"{name}.lora_v", mod.lora_v)
            if mod.bias is not None:
                _add_tensor(f"{name}.bias", mod.bias)

        elif isinstance(mod, FastInt4LmHead):
            quant_prefixes.append(name + ".")
            quantized_layers[name] = {
                "format": "vida_int4",
                "in_features": mod.in_features,
                "out_features": mod.out_features,
                "K_pad": mod.K_pad,
                "group_size": mod.group_size,
                "has_bias": mod.bias is not None,
                "bpw": mod.bpw,
                "total_bytes": mod.total_bytes,
            }
            _add_tensor(f"{name}.packed_int4", mod.packed_int4)
            _add_tensor(f"{name}.scales", mod.scales)
            if mod.bias is not None:
                _add_tensor(f"{name}.bias", mod.bias)

        elif isinstance(mod, VidaInt4Embedding):
            quant_prefixes.append(name + ".")
            quantized_layers[name] = {
                "format": "vida_int4_embedding",
                "num_embeddings": mod.num_embeddings,
                "embedding_dim": mod.embedding_dim,
                "group_size": mod.group_size,
                "padding_idx": mod.padding_idx,
                "has_embed_scale": mod.embed_scale is not None,
                "out_dtype": str(mod.out_dtype).replace("torch.", ""),
            }
            _add_tensor(f"{name}.packed_int4", mod.packed_int4)
            _add_tensor(f"{name}.scales", mod.scales)
            if mod.embed_scale is not None:
                _add_tensor(f"{name}.embed_scale", mod.embed_scale)

        elif isinstance(mod, VidaMoEExpertsGeneric):
            quant_prefixes.append(name + ".")
            quantized_layers[name] = {
                "format": "vida_e2b_moe_3d",
                "num_experts": mod.num_experts,
                "in_features": mod.in_features,
                "out_features": mod.out_features,
                "K_pad": mod.K_pad,
                "M_pad": mod.M_pad,
                "lora_rank": mod.lora_rank,
                "bpw": mod.bpw,
                "total_bytes": mod.total_bytes,
            }
            _add_tensor(f"{name}.packed_w", mod.packed_w)
            _add_tensor(f"{name}.tile_sel", mod.tile_sel)
            _add_tensor(f"{name}.scales_s1", mod.scales_s1)
            _add_tensor(f"{name}.ladder_idx_packed", mod.ladder_idx_packed)
            if mod.lora_u is not None and mod.lora_v is not None:
                _add_tensor(f"{name}.lora_u", mod.lora_u)
                _add_tensor(f"{name}.lora_v", mod.lora_v)

    def _under_quant(k: str) -> bool:
        return any(k.startswith(pref) for pref in quant_prefixes)

    raw_params: list[str] = []
    for pname, param in model.named_parameters():
        if not _under_quant(pname):
            raw_params.append(pname)
            _add_tensor(pname, param)

    sd_keys = set(model.state_dict().keys())
    raw_buffers: list[str] = []
    non_persistent_buffers: list[str] = []
    for bname, buf in model.named_buffers():
        if not _under_quant(bname):
            if bname in sd_keys:
                raw_buffers.append(bname)
            else:
                non_persistent_buffers.append(bname)
            _add_tensor(bname, buf)

    weights_file = "vida_weights.safetensors"
    safetensors_save_file(tensors, str(out_p / weights_file))

    cfg = getattr(model, "config", None)
    manifest = {
        "format_version": "vida_hf_v4",
        "auto_model_class": _detect_auto_model_class_name(model),
        "model_class": type(model).__name__,
        "model_type": getattr(cfg, "model_type", "unknown"),
        "weight_files": [weights_file],
        "quantized_layers": quantized_layers,
        "raw_params": raw_params,
        "raw_buffers": raw_buffers,
        "non_persistent_buffers": non_persistent_buffers,
        "tied_tensors": tied_tensors,
        "extra_metadata": extra_metadata or {},
    }
    manifest_path = out_p / "vida_hf_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _materialize_remaining_meta_buffers(model: nn.Module, device: torch.device) -> None:
    """
    If any non-persistent buffer (e.g. rotary_emb.inv_freq or Gemma2 embed_scale) stayed on 'meta'
    (such as when loading a checkpoint created directly by streaming raw safetensors), recompute it cleanly.
    """
    cfg = getattr(model, "config", None)
    for mod_name, mod in model.named_modules():
        meta_bufs = [bn for bn, b in mod.named_buffers(recurse=False) if b is not None and b.device.type == "meta"]
        if not meta_bufs:
            continue

        # Standard HuggingFace RotaryEmbedding (transformers 4.x & 5.x: Llama, Qwen2/3/3.5, Gemma2, Mistral, Phi3, Nemotron)
        if "inv_freq" in meta_bufs:
            mod_cfg = getattr(mod, "config", None) or getattr(cfg, "text_config", cfg)
            if hasattr(mod, "rope_init_fn"):
                inv_freq, attn_scaling = mod.rope_init_fn(mod_cfg, device)
                mod.register_buffer("inv_freq", inv_freq.to(device=device), persistent=False)
                if "original_inv_freq" in meta_bufs:
                    mod.register_buffer("original_inv_freq", inv_freq.clone().to(device=device), persistent=False)
                if hasattr(mod, "attention_scaling"):
                    mod.attention_scaling = attn_scaling
                continue
            try:
                fresh = type(mod)(mod_cfg)
                for bn in meta_bufs:
                    fb = fresh._buffers.get(bn)
                    if fb is not None:
                        mod.register_buffer(bn, fb.to(device=device), persistent=False)
                if hasattr(fresh, "attention_scaling"):
                    mod.attention_scaling = fresh.attention_scaling
                continue
            except Exception:
                pass

        # Gemma2 scaled word embedding buffer
        hidden_sz = getattr(cfg, "hidden_size", None) or getattr(getattr(cfg, "text_config", None), "hidden_size", None)
        if "embed_scale" in meta_bufs and hidden_sz is not None:
            scale_val = float(hidden_sz) ** 0.5
            mod.register_buffer(
                "embed_scale",
                torch.tensor(scale_val, device=device, dtype=torch.float32),
                persistent=False,
            )
            continue

        # Generic fallback: zero-initialize any leftover non-persistent meta buffer
        for bn in meta_bufs:
            old_b = mod._buffers[bn]
            mod.register_buffer(bn, torch.zeros(old_b.shape, device=device, dtype=old_b.dtype), persistent=False)


def load_vida_hf_checkpoint(
    out_dir: str | pathlib.Path,
    device: str | torch.device = "cuda",
    target_arch: Optional[str] = None,
    runtime: Optional[VidaCubinRuntime] = None,
    force_ptx_jit: bool = False,
    enable_arch_plugins: bool = True,
) -> nn.Module:
    """
    Load a portable VIDA-Turing v0.4 HuggingFace checkpoint from `out_dir` onto `device`.
    Instantiates the HF skeleton on 'meta' device so zero unquantized weights are ever allocated.
    """
    from transformers import AutoConfig

    out_p = pathlib.Path(out_dir)
    manifest = json.loads((out_p / "vida_hf_manifest.json").read_text(encoding="utf-8"))
    target_dev = torch.device(device)

    if target_dev.type == "cuda" and runtime is None:
        runtime = get_vida_runtime(target_arch=target_arch, force_ptx_jit=force_ptx_jit)
        runtime.ensure_loaded(("v3", "v2"))

    config = AutoConfig.from_pretrained(str(out_p))
    model, _ = _instantiate_meta_model_from_config(
        config, preferred_auto_class=manifest.get("auto_model_class")
    )

    # Open all safetensors shard files
    shard_handles = {}
    key_to_shard: dict[str, str] = {}
    for wf in manifest["weight_files"]:
        h = safe_open(str(out_p / wf), framework="pt", device="cpu")
        shard_handles[wf] = h
        for k in h.keys():
            key_to_shard[k] = wf

    tied_map: dict[str, str] = manifest.get("tied_tensors", {})
    loaded_cache: dict[str, torch.Tensor] = {}

    def _fetch(key: str) -> torch.Tensor:
        canonical = tied_map.get(key, key)
        if canonical not in loaded_cache:
            wf = key_to_shard[canonical]
            loaded_cache[canonical] = shard_handles[wf].get_tensor(canonical).to(device=target_dev)
        return loaded_cache[canonical]

    # 1. Restore quantized modules
    for mod_name, info in manifest["quantized_layers"].items():
        fmt = info["format"]
        if fmt == "vida_e2b":
            mod_dict = {
                "format": "vida_e2b",
                "packed_w": _fetch(f"{mod_name}.packed_w"),
                "tile_sel": _fetch(f"{mod_name}.tile_sel"),
                "scales_s1": _fetch(f"{mod_name}.scales_s1"),
                "ladder_idx_packed": _fetch(f"{mod_name}.ladder_idx_packed"),
                "U": _fetch(f"{mod_name}.lora_u") if info.get("lora_rank", 0) > 0 else None,
                "V": _fetch(f"{mod_name}.lora_v") if info.get("lora_rank", 0) > 0 else None,
                "M_orig": info["out_features"],
                "K_orig": info["in_features"],
                "M_pad": info["M_pad"],
                "K_pad": info["K_pad"],
                "lora_rank": info.get("lora_rank", 0),
                "bpw": info.get("bpw", 0.0),
                "total_bytes": info.get("total_bytes", 0),
            }
            bias = _fetch(f"{mod_name}.bias") if info.get("has_bias", False) else None
            _set_submodule(model, mod_name, VidaLinearGeneric(mod_dict, bias=bias, runtime=runtime))

        elif fmt == "vida_int4":
            mod_dict = {
                "format": "vida_int4",
                "packed_int4": _fetch(f"{mod_name}.packed_int4"),
                "scales": _fetch(f"{mod_name}.scales"),
                "M_orig": info["out_features"],
                "K_orig": info["in_features"],
                "M_pad": info["out_features"],
                "K_pad": info["K_pad"],
                "group_size": info.get("group_size", 64),
                "bpw": info.get("bpw", 0.0),
                "total_bytes": info.get("total_bytes", 0),
            }
            bias = _fetch(f"{mod_name}.bias") if info.get("has_bias", False) else None
            _set_submodule(model, mod_name, FastInt4LmHead(mod_dict, bias=bias, runtime=runtime))

        elif fmt == "vida_int4_embedding":
            dtype_name = info.get("out_dtype", "float16")
            out_dtype = getattr(torch, dtype_name, torch.float16)
            emb_scale = None
            if info.get("has_embed_scale", False):
                es_key = f"{mod_name}.embed_scale"
                if es_key in key_to_shard or es_key in tied_map:
                    emb_scale = _fetch(es_key)
                else:
                    hidden_sz = getattr(config, "hidden_size", None) or getattr(
                        getattr(config, "text_config", None), "hidden_size", info["embedding_dim"]
                    )
                    emb_scale = torch.tensor(float(hidden_sz) ** 0.5, device=target_dev, dtype=torch.float32)
            emb_mod = VidaInt4Embedding(
                packed_int4=_fetch(f"{mod_name}.packed_int4"),
                scales=_fetch(f"{mod_name}.scales"),
                num_embeddings=info["num_embeddings"],
                embedding_dim=info["embedding_dim"],
                group_size=info.get("group_size", 64),
                padding_idx=info.get("padding_idx", None),
                embed_scale=emb_scale,
                out_dtype=out_dtype,
            )
            _set_submodule(model, mod_name, emb_mod)

        elif fmt == "vida_e2b_moe_3d":
            mod_dict = {
                "format": "vida_e2b_moe_3d",
                "num_experts": info["num_experts"],
                "packed_w": _fetch(f"{mod_name}.packed_w"),
                "tile_sel": _fetch(f"{mod_name}.tile_sel"),
                "scales_s1": _fetch(f"{mod_name}.scales_s1"),
                "ladder_idx_packed": _fetch(f"{mod_name}.ladder_idx_packed"),
                "U": _fetch(f"{mod_name}.lora_u") if info.get("lora_rank", 0) > 0 else None,
                "V": _fetch(f"{mod_name}.lora_v") if info.get("lora_rank", 0) > 0 else None,
                "M_orig": info["out_features"],
                "K_orig": info["in_features"],
                "M_pad": info["M_pad"],
                "K_pad": info["K_pad"],
                "lora_rank": info.get("lora_rank", 0),
                "bpw": info.get("bpw", 0.0),
                "total_bytes": info.get("total_bytes", 0),
            }
            try:
                _set_submodule(model, mod_name, VidaMoEExpertsGeneric(mod_dict, runtime=runtime))
            except AttributeError:
                pass

    # 2. Restore raw parameters
    for pname in manifest.get("raw_params", []):
        parent, attr = _get_parent_and_attr(model, pname)
        t = _fetch(pname)
        setattr(parent, attr, nn.Parameter(t, requires_grad=False))

    # 3. Restore persistent and non-persistent raw buffers
    for bname in manifest.get("raw_buffers", []):
        parent, attr = _get_parent_and_attr(model, bname)
        parent.register_buffer(attr, _fetch(bname), persistent=True)

    for bname in manifest.get("non_persistent_buffers", []):
        parent, attr = _get_parent_and_attr(model, bname)
        parent.register_buffer(attr, _fetch(bname), persistent=False)

    # 4. Re-materialize any remaining meta buffers (e.g. from raw safetensors streaming compression)
    _materialize_remaining_meta_buffers(model, target_dev)

    # Close file handles
    shard_handles.clear()
    loaded_cache.clear()

    if enable_arch_plugins:
        for plugin in ARCHITECTURE_PLUGINS:
            if plugin.matches(model):
                plugin.apply(model, runtime=runtime, device=target_dev)

    model.eval()
    return model


def stream_compress_hf_safetensors(
    model_dir: str | pathlib.Path,
    out_dir: str | pathlib.Path,
    min_params: int = 65536,
    skip_modules: tuple[str, ...] = ("lm_head",),
    compress_lm_head_int4: bool = True,
    compress_tied_embeddings: bool = False,
    compress_3d_moe: bool = True,
    text_only: bool = False,
    device: str | torch.device = "cuda",
    lora_rank: int = 0,
    h_rot_map: Optional[dict[str, torch.Tensor]] = None,
    H_rot_map: Optional[dict[str, torch.Tensor]] = None,
    gptq_damp: float = 0.50,
    use_gpu_guard: bool = True,
    max_shard_bytes: int = 1024 * 1024 * 1024,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Streaming tensor-by-tensor compression directly from a HuggingFace safetensors directory.
    Never loads the full model into RAM or VRAM (safe for 4B-35B+ models on 4 GB GTX 1650 under gpu_guard.py).

    Supports:
      - Standard AutoModelForCausalLM (Llama, Qwen2/3, Gemma2, Mistral, Phi, Nemotron, ...)
      - Multimodal ForConditionalGeneration configs with `text_config` & `model.language_model.*` prefixes
        (e.g. Qwen3.5-4B; pass `text_only=True` to strip visual towers and emit a pure CausalLM checkpoint!)
      - Optional shared INT4 compression of tied `embed_tokens` + `lm_head` (`compress_tied_embeddings=True`)
      - 3D stacked MoE expert tensors `[num_experts, M, K]` (`compress_3d_moe=True`)
    """
    from transformers import AutoConfig

    t0 = time.perf_counter()
    src_p = pathlib.Path(model_dir)
    out_p = pathlib.Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    comp_dev = torch.device(device)
    guard_info = None
    if comp_dev.type == "cuda" and use_gpu_guard:
        from gpu_guard import init_guarded_cuda

        guard_info = init_guarded_cuda(verbose=verbose)

    # Copy tokenizer / generation metadata files
    for fname in (
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
        "tokenizer.model",
    ):
        fp = src_p / fname
        if fp.exists():
            shutil.copy2(fp, out_p / fname)

    # Discover weight_map from index or single model.safetensors BEFORE building meta skeleton
    idx_file = src_p / "model.safetensors.index.json"
    if idx_file.exists():
        raw_weight_map: dict[str, str] = json.loads(idx_file.read_text(encoding="utf-8"))["weight_map"]
    else:
        single = src_p / "model.safetensors"
        if not single.exists():
            raise FileNotFoundError(f"No model.safetensors or model.safetensors.index.json in {src_p}")
        with safe_open(str(single), framework="pt", device="cpu") as h:
            raw_weight_map = {k: "model.safetensors" for k in h.keys()}

    config = AutoConfig.from_pretrained(str(src_p))
    has_text_cfg = getattr(config, "text_config", None) is not None
    has_lm_prefix = any(k.startswith("model.language_model.") for k in raw_weight_map)

    # Optional text-only extraction for multimodal ForConditionalGeneration checkpoints
    key_remap: dict[str, str] = {}  # orig_key -> emitted_key
    if text_only and has_text_cfg and has_lm_prefix:
        save_cfg = config.text_config
        save_cfg.save_pretrained(str(out_p))
        for k in raw_weight_map:
            if k.startswith("model.language_model."):
                key_remap[k] = "model." + k[len("model.language_model.") :]
            elif k.startswith("lm_head."):
                key_remap[k] = k
        emitted_weight_map = {key_remap[k]: raw_weight_map[k] for k in key_remap}
        orig_for_emitted = {v: k for k, v in key_remap.items()}
        config_for_meta = save_cfg
    else:
        emitted_weight_map = dict(raw_weight_map)
        orig_for_emitted = {k: k for k in raw_weight_map}
        config_for_meta = config

    # Build meta skeleton matching the exact safetensors key prefix (CausalLM or ForConditionalGeneration)
    meta_model, auto_model_class = _instantiate_meta_model_from_config(
        config_for_meta, weight_map=emitted_weight_map
    )
    linear_names = {n for n, m in meta_model.named_modules() if isinstance(m, nn.Linear)}
    lm_head_name = _find_lm_head_name(meta_model)
    in_emb_name = _find_input_embedding_name(meta_model)
    in_emb_meta = dict(meta_model.named_modules()).get(in_emb_name) if in_emb_name else None
    in_emb_has_scale = bool(in_emb_meta is not None and getattr(in_emb_meta, "embed_scale", None) is not None)
    in_emb_padding_idx = getattr(in_emb_meta, "padding_idx", None) if in_emb_meta is not None else None
    meta_param_names = {n for n, _ in meta_model.named_parameters()}
    meta_buf_names = {n for n, _ in meta_model.named_buffers()}
    del meta_model

    tie_cfg_flag = bool(
        getattr(config_for_meta, "tie_word_embeddings", False)
        or getattr(getattr(config_for_meta, "text_config", None), "tie_word_embeddings", False)
    )
    lm_weight_key = f"{lm_head_name}.weight" if lm_head_name else None
    emb_weight_key = f"{in_emb_name}.weight" if in_emb_name else None
    tied_lm_missing = (
        lm_weight_key is not None
        and lm_weight_key not in emitted_weight_map
        and emb_weight_key is not None
        and emb_weight_key in emitted_weight_map
        and tie_cfg_flag
    )
    tied_emb_int4 = bool(compress_tied_embeddings and compress_lm_head_int4 and tied_lm_missing and in_emb_name)

    quantized_layers: dict[str, dict[str, Any]] = {}
    raw_params: list[str] = []
    raw_buffers: list[str] = []
    tied_tensors: dict[str, str] = {}
    shard_files: list[str] = []
    cur_shard: dict[str, torch.Tensor] = {}
    cur_shard_bytes = 0

    def _flush_shard() -> None:
        nonlocal cur_shard, cur_shard_bytes
        if not cur_shard:
            return
        fname = f"vida_weights_{len(shard_files):05d}.safetensors"
        safetensors_save_file(cur_shard, str(out_p / fname))
        shard_files.append(fname)
        cur_shard = {}
        cur_shard_bytes = 0

    def _emit_tensor(k: str, t: torch.Tensor) -> None:
        nonlocal cur_shard_bytes
        cpu_t = t.detach().cpu().contiguous()
        tb = cpu_t.numel() * cpu_t.element_size()
        if cur_shard and (cur_shard_bytes + tb > max_shard_bytes):
            _flush_shard()
        cur_shard[k] = cpu_t
        cur_shard_bytes += tb

    shard_to_keys: dict[str, list[str]] = {}
    for ek, sf in emitted_weight_map.items():
        shard_to_keys.setdefault(sf, []).append(ek)

    quantized_params = 0
    quantized_bytes = 0
    raw_bytes = 0
    raw_param_count = 0
    num_3d_moe_quantized = 0

    for sf, ekeys in shard_to_keys.items():
        with safe_open(str(src_p / sf), framework="pt", device="cpu") as handle:
            for k in ekeys:
                orig_k = orig_for_emitted[k]

                # 1. Check 2D nn.Linear weights (or 3D stacked MoE expert tensors)
                if k.endswith(".weight"):
                    mod_name = k[: -len(".weight")]
                    if mod_name in linear_names:
                        ten = handle.get_tensor(orig_k)
                        if ten.ndim == 2:
                            M_o, K_o = int(ten.shape[0]), int(ten.shape[1])
                            n_params = M_o * K_o
                            is_lm = (lm_head_name is not None and mod_name == lm_head_name)
                            bias_key = f"{mod_name}.bias"
                            has_bias = bias_key in emitted_weight_map

                            if is_lm and compress_lm_head_int4:
                                mod = int4_compress_pack(ten.to(device=comp_dev, dtype=torch.float32), group_size=64)
                                _emit_tensor(f"{mod_name}.packed_int4", mod["packed_int4"])
                                _emit_tensor(f"{mod_name}.scales", mod["scales"])
                                quantized_layers[mod_name] = {
                                    "format": "vida_int4",
                                    "in_features": K_o,
                                    "out_features": M_o,
                                    "K_pad": mod["K_pad"],
                                    "group_size": 64,
                                    "has_bias": has_bias,
                                    "bpw": mod["bpw"],
                                    "total_bytes": mod["total_bytes"],
                                }
                                quantized_params += n_params
                                quantized_bytes += mod["total_bytes"]
                                del ten, mod
                                if comp_dev.type == "cuda":
                                    torch.cuda.empty_cache()
                                continue

                            if not _matches_skip(mod_name, skip_modules) and n_params >= min_params:
                                h_rot = h_rot_map.get(mod_name) if h_rot_map is not None else None
                                H_rot = H_rot_map.get(mod_name) if H_rot_map is not None else None
                                if H_rot is not None:
                                    mod = e2b_compress_matrix_rotated_gptq(
                                        ten.to(device=comp_dev, dtype=torch.float32),
                                        H_rot=H_rot,
                                        gptq_damp=gptq_damp,
                                        lora_rank=lora_rank,
                                    )
                                else:
                                    mod = e2b_compress_matrix(
                                        ten.to(device=comp_dev, dtype=torch.float32),
                                        h_rot=h_rot,
                                        lora_rank=lora_rank,
                                    )
                                _emit_tensor(f"{mod_name}.packed_w", mod["packed_w"])
                                _emit_tensor(f"{mod_name}.tile_sel", mod["tile_sel"])
                                _emit_tensor(f"{mod_name}.scales_s1", mod["scales_s1"])
                                _emit_tensor(f"{mod_name}.ladder_idx_packed", mod["ladder_idx_packed"])
                                if mod["U"] is not None and mod["V"] is not None:
                                    _emit_tensor(f"{mod_name}.lora_u", mod["U"])
                                    _emit_tensor(f"{mod_name}.lora_v", mod["V"])
                                quantized_layers[mod_name] = {
                                    "format": "vida_e2b",
                                    "in_features": K_o,
                                    "out_features": M_o,
                                    "K_pad": mod["K_pad"],
                                    "M_pad": mod["M_pad"],
                                    "lora_rank": mod["lora_rank"],
                                    "has_bias": has_bias,
                                    "bpw": mod["bpw"],
                                    "total_bytes": mod["total_bytes"],
                                }
                                quantized_params += n_params
                                quantized_bytes += mod["total_bytes"]
                                del ten, mod
                                if comp_dev.type == "cuda":
                                    torch.cuda.empty_cache()
                                continue
                        del ten

                # 2. Biases belonging to eligible linear modules (reconciled after loop if skipped)
                if k.endswith(".bias"):
                    mod_name = k[: -len(".bias")]
                    if mod_name in linear_names and (
                        (lm_head_name == mod_name and compress_lm_head_int4)
                        or (not _matches_skip(mod_name, skip_modules))
                    ):
                        ten = handle.get_tensor(orig_k)
                        _emit_tensor(k, ten)
                        del ten
                        continue

                ten = handle.get_tensor(orig_k)

                # 3. 3D stacked MoE expert tensors [num_experts, M, K] (e.g. Qwen4-35B-A3B / Mixtral)
                if (
                    compress_3d_moe
                    and ten.ndim == 3
                    and ("expert" in k.lower())
                    and not _matches_skip(k, skip_modules)
                    and (int(ten.shape[1]) * int(ten.shape[2]) >= min_params)
                ):
                    mod_name = k[: -len(".weight")] if k.endswith(".weight") else k
                    mod_moe = compress_moe_3d_tensor(
                        ten,
                        lora_rank=lora_rank,
                        compute_device=comp_dev,
                        out_device="cpu",
                    )
                    _emit_tensor(f"{mod_name}.packed_w", mod_moe["packed_w"])
                    _emit_tensor(f"{mod_name}.tile_sel", mod_moe["tile_sel"])
                    _emit_tensor(f"{mod_name}.scales_s1", mod_moe["scales_s1"])
                    _emit_tensor(f"{mod_name}.ladder_idx_packed", mod_moe["ladder_idx_packed"])
                    if mod_moe["U"] is not None and mod_moe["V"] is not None:
                        _emit_tensor(f"{mod_name}.lora_u", mod_moe["U"])
                        _emit_tensor(f"{mod_name}.lora_v", mod_moe["V"])
                    quantized_layers[mod_name] = {
                        "format": "vida_e2b_moe_3d",
                        "num_experts": mod_moe["num_experts"],
                        "in_features": mod_moe["K_orig"],
                        "out_features": mod_moe["M_orig"],
                        "K_pad": mod_moe["K_pad"],
                        "M_pad": mod_moe["M_pad"],
                        "lora_rank": mod_moe["lora_rank"],
                        "bpw": mod_moe["bpw"],
                        "total_bytes": mod_moe["total_bytes"],
                    }
                    num_3d_moe_quantized += 1
                    quantized_params += int(ten.numel())
                    quantized_bytes += mod_moe["total_bytes"]
                    del ten, mod_moe
                    continue

                # 4. Tied embed_tokens compressed jointly with lm_head into shared INT4 buffers (0 duplication!)
                if tied_emb_int4 and k == emb_weight_key and lm_head_name is not None and in_emb_name is not None:
                    M_o, K_o = int(ten.shape[0]), int(ten.shape[1])
                    emb_out_dtype = str(ten.dtype).replace("torch.", "")
                    mod = int4_compress_pack(ten.to(device=comp_dev, dtype=torch.float32), group_size=64)
                    _emit_tensor(f"{lm_head_name}.packed_int4", mod["packed_int4"])
                    _emit_tensor(f"{lm_head_name}.scales", mod["scales"])
                    quantized_layers[lm_head_name] = {
                        "format": "vida_int4",
                        "in_features": K_o,
                        "out_features": M_o,
                        "K_pad": mod["K_pad"],
                        "group_size": 64,
                        "has_bias": False,
                        "bpw": mod["bpw"],
                        "total_bytes": mod["total_bytes"],
                    }
                    quantized_layers[in_emb_name] = {
                        "format": "vida_int4_embedding",
                        "num_embeddings": M_o,
                        "embedding_dim": K_o,
                        "group_size": 64,
                        "padding_idx": in_emb_padding_idx,
                        "has_embed_scale": in_emb_has_scale,
                        "out_dtype": emb_out_dtype,
                    }
                    tied_tensors[f"{in_emb_name}.packed_int4"] = f"{lm_head_name}.packed_int4"
                    tied_tensors[f"{in_emb_name}.scales"] = f"{lm_head_name}.scales"
                    quantized_params += M_o * K_o
                    quantized_bytes += mod["total_bytes"]
                    del ten, mod
                    if comp_dev.type == "cuda":
                        torch.cuda.empty_cache()
                    continue

                # 5. Non-quantized weight / embedding / norm
                _emit_tensor(k, ten)
                if k in meta_buf_names and k not in meta_param_names:
                    raw_buffers.append(k)
                else:
                    raw_params.append(k)
                raw_param_count += ten.numel()
                raw_bytes += ten.numel() * ten.element_size()

                # If tied lm_head was omitted from safetensors (and keeping raw embed_tokens), compress lm_head now
                if tied_lm_missing and k == emb_weight_key and lm_head_name is not None:
                    if compress_lm_head_int4:
                        M_o, K_o = int(ten.shape[0]), int(ten.shape[1])
                        mod = int4_compress_pack(ten.to(device=comp_dev, dtype=torch.float32), group_size=64)
                        _emit_tensor(f"{lm_head_name}.packed_int4", mod["packed_int4"])
                        _emit_tensor(f"{lm_head_name}.scales", mod["scales"])
                        quantized_layers[lm_head_name] = {
                            "format": "vida_int4",
                            "in_features": K_o,
                            "out_features": M_o,
                            "K_pad": mod["K_pad"],
                            "group_size": 64,
                            "has_bias": False,
                            "bpw": mod["bpw"],
                            "total_bytes": mod["total_bytes"],
                        }
                        quantized_params += M_o * K_o
                        quantized_bytes += mod["total_bytes"]
                        del mod
                        if comp_dev.type == "cuda":
                            torch.cuda.empty_cache()
                    else:
                        tied_tensors[f"{lm_head_name}.weight"] = emb_weight_key
                        raw_params.append(f"{lm_head_name}.weight")
                del ten

    # Reconcile biases of skipped small linear layers (they belong to raw_params, not quantized_layers)
    for k in emitted_weight_map:
        if k.endswith(".bias"):
            mod_name = k[: -len(".bias")]
            if mod_name in linear_names and mod_name not in quantized_layers and k not in raw_params:
                raw_params.append(k)

    _flush_shard()
    gc.collect()

    manifest = {
        "format_version": "vida_hf_v4",
        "streaming_compressed": True,
        "auto_model_class": auto_model_class,
        "text_only_extracted": bool(text_only and has_text_cfg and has_lm_prefix),
        "model_type": getattr(config_for_meta, "model_type", "unknown"),
        "weight_files": shard_files,
        "quantized_layers": quantized_layers,
        "raw_params": raw_params,
        "raw_buffers": raw_buffers,
        "non_persistent_buffers": [],
        "tied_tensors": tied_tensors,
        "stats": {
            "quantized_layers_count": len(quantized_layers),
            "num_3d_moe_quantized": num_3d_moe_quantized,
            "tied_embeddings_int4_shared": tied_emb_int4,
            "quantized_params": quantized_params,
            "quantized_bytes": quantized_bytes,
            "quantized_bpw": round((quantized_bytes * 8.0) / max(1, quantized_params), 4) if quantized_params else 0.0,
            "raw_params": raw_param_count,
            "raw_bytes": raw_bytes,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "gpu_guard": guard_info,
        },
    }
    (out_p / "vida_hf_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# =============================================================================
# 7. Multi-Architecture Verification Suite & CLI
# =============================================================================


def verify_architectures(
    device: str = "cuda",
    target_arch: Optional[str] = None,
    out_json: Optional[str] = None,
    use_gpu_guard: bool = True,
) -> dict[str, Any]:
    """
    Verify full AutoModelForCausalLM conversion + forward + KV-cached generate + save/reload roundtrip
    on locally instantiated Llama2, Qwen2, Gemma2, and Mistral/Nemotron configs (zero downloads!).
    """
    import tempfile
    from transformers import (
        AutoModelForCausalLM,
        Gemma2Config,
        LlamaConfig,
        MistralConfig,
        Qwen2Config,
    )

    dev = torch.device(device)
    guard_info = None
    rt: Optional[VidaCubinRuntime] = None
    if dev.type == "cuda":
        if use_gpu_guard:
            from gpu_guard import init_guarded_cuda

            guard_info = init_guarded_cuda(verbose=True)
        rt = get_vida_runtime(target_arch=target_arch)
        rt.ensure_loaded(("v3", "v2"))

    # Test all 4 canonical HF CausalLM families (showing exact ~3.25 bpw) + an odd-dim non-256-multiple model!
    arch_specs = [
        (
            "llama",
            LlamaConfig(
                vocab_size=512,
                hidden_size=512,
                intermediate_size=1280,
                num_hidden_layers=2,
                num_attention_heads=8,
                num_key_value_heads=4,
                tie_word_embeddings=False,
            ),
        ),
        (
            "qwen2",
            Qwen2Config(
                vocab_size=512,
                hidden_size=512,
                intermediate_size=1280,
                num_hidden_layers=2,
                num_attention_heads=8,
                num_key_value_heads=4,
                tie_word_embeddings=False,
            ),
        ),
        (
            "gemma2",
            Gemma2Config(
                vocab_size=512,
                hidden_size=512,
                intermediate_size=1024,
                num_hidden_layers=2,
                num_attention_heads=8,
                num_key_value_heads=4,
                head_dim=64,
                tie_word_embeddings=True,
            ),
        ),
        (
            "mistral_nemotron",
            MistralConfig(
                vocab_size=512,
                hidden_size=512,
                intermediate_size=1280,
                num_hidden_layers=2,
                num_attention_heads=8,
                num_key_value_heads=4,
                tie_word_embeddings=False,
            ),
        ),
        (
            "llama_odd_dims",
            LlamaConfig(
                vocab_size=512,
                hidden_size=384,       # odd: not a multiple of 256!
                intermediate_size=640, # odd: not a multiple of 256!
                num_hidden_layers=2,
                num_attention_heads=6,
                num_key_value_heads=2,
                tie_word_embeddings=False,
            ),
        ),
    ]

    results: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": str(dev),
        "runtime": rt.info() if rt else None,
        "gpu_guard": guard_info,
        "architectures": {},
        "all_passed": True,
    }

    for arch_name, cfg in arch_specs:
        torch.manual_seed(20261217)
        dtype = torch.float16 if dev.type == "cuda" else torch.float32
        model = AutoModelForCausalLM.from_config(cfg, dtype=dtype).to(device=dev).eval()

        # Compress in place (lower min_params for tiny unit-test dims so every projection is E2b-quantized)
        stats = quantize_hf_model_in_place(
            model,
            min_params=32768,
            skip_modules=("lm_head",),
            compress_lm_head_int4=True,
            device=dev,
            runtime=rt,
        )

        # Build exact dequantized FP32 reference of the compressed model to measure pure kernel parity
        input_ids = torch.tensor([[1, 42, 17, 99, 5, 12]], device=dev, dtype=torch.long)
        with torch.no_grad():
            logits_vida = model(input_ids=input_ids, use_cache=False).logits.float()

        # Construct CPU FP32 clone using exact dequantized weights from the quantized model
        ref_model = AutoModelForCausalLM.from_config(cfg).to(device="cpu", dtype=torch.float32).eval()
        # Copy matching raw params/buffers and dequantized linear weights
        for name, mod in model.named_modules():
            if isinstance(mod, (VidaLinearGeneric, FastInt4LmHead)):
                w_dq = mod.dequantize_weight(out_dtype=torch.float32).cpu()
                ref_parent, attr = _get_parent_and_attr(ref_model, name)
                ref_lin = getattr(ref_parent, attr)
                ref_lin.weight = nn.Parameter(w_dq, requires_grad=False)
                if mod.bias is not None:
                    ref_lin.bias = nn.Parameter(mod.bias.detach().float().cpu(), requires_grad=False)
        for pname, p in model.named_parameters():
            parent, attr = _get_parent_and_attr(ref_model, pname)
            setattr(parent, attr, nn.Parameter(p.detach().float().cpu(), requires_grad=False))
        for bname, b in model.named_buffers():
            if any(bname.startswith(qm["name"] + ".") for qm in stats["quantized_modules"]):
                continue
            parent, attr = _get_parent_and_attr(ref_model, bname)
            parent.register_buffer(attr, b.detach().float().cpu(), persistent=(bname in ref_model.state_dict()))

        with torch.no_grad():
            logits_ref = ref_model(input_ids=input_ids.cpu(), use_cache=False).logits.float()

        diff = logits_vida.cpu() - logits_ref
        rel_l2 = float(torch.norm(diff) / torch.norm(logits_ref).clamp(min=1e-8))
        cosine = float(F.cosine_similarity(logits_vida.cpu().reshape(1, -1), logits_ref.reshape(1, -1)).item())

        # KV-cached generate() test (prefill + multi-step B=1 decode!)
        with torch.no_grad():
            gen_ids = model.generate(
                input_ids=input_ids,
                max_new_tokens=6,
                do_sample=False,
                use_cache=True,
                pad_token_id=0,
            )

        # Save + reload roundtrip test
        with tempfile.TemporaryDirectory() as tmpd:
            save_vida_hf_checkpoint(model, tmpd)
            reloaded = load_vida_hf_checkpoint(tmpd, device=dev, runtime=rt)
            with torch.no_grad():
                logits_reload = reloaded(input_ids=input_ids, use_cache=False).logits.float()
                gen_reload = reloaded.generate(
                    input_ids=input_ids,
                    max_new_tokens=6,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=0,
                )
            reload_rel_l2 = float(
                torch.norm(logits_reload - logits_vida) / torch.norm(logits_vida).clamp(min=1e-8)
            )
            gen_exact_match = bool(torch.equal(gen_ids, gen_reload))
            del reloaded

        passed = (
            rel_l2 < 1e-2
            and cosine > 0.9999
            and reload_rel_l2 < 1e-5
            and gen_exact_match
            and gen_ids.shape == (1, input_ids.shape[1] + 6)
            and stats["num_e2b_quantized"] > 0
            and stats["num_int4_quantized"] == 1
        )
        if not passed:
            results["all_passed"] = False

        results["architectures"][arch_name] = {
            "model_class": stats["model_class"],
            "hidden_size": cfg.hidden_size,
            "intermediate_size": cfg.intermediate_size,
            "tie_word_embeddings": cfg.tie_word_embeddings,
            "num_e2b_quantized": stats["num_e2b_quantized"],
            "num_int4_quantized": stats["num_int4_quantized"],
            "e2b_bpw": stats["e2b_bpw"],
            "quantized_bpw": stats["quantized_bpw"],
            "compression_ratio_vs_fp16": stats["compression_ratio_vs_fp16"],
            "forward_rel_l2_vs_fp32_ref": round(rel_l2, 6),
            "forward_cosine_vs_fp32_ref": round(cosine, 6),
            "reload_rel_l2": round(reload_rel_l2, 8),
            "generate_tokens_shape": list(gen_ids.shape),
            "generate_reload_exact_match": gen_exact_match,
            "passed": passed,
        }

        del model, ref_model
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    if out_json:
        op = pathlib.Path(out_json)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(results, indent=2), encoding="utf-8")

    return results


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="VIDA-Turing v0.4 Generic HuggingFace Adapter CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_comp = sub.add_parser("compress", help="Stream-compress a local HuggingFace safetensors model directory.")
    p_comp.add_argument("--model-dir", required=True, help="Local HF model directory with config.json + safetensors.")
    p_comp.add_argument("--out-dir", required=True, help="Output directory for VIDA-HF v4 checkpoint.")
    p_comp.add_argument("--min-params", type=int, default=65536)
    p_comp.add_argument("--lora-rank", type=int, default=0)
    p_comp.add_argument("--no-int4-lm-head", action="store_true")
    p_comp.add_argument("--compress-tied-embeddings", action="store_true", help="Share INT4 buffers between tied embed_tokens and lm_head.")
    p_comp.add_argument("--text-only", action="store_true", help="Extract text backbone from multimodal ForConditionalGeneration checkpoints.")
    p_comp.add_argument("--no-3d-moe", action="store_true", help="Skip compressing 3D stacked MoE expert tensors.")
    p_comp.add_argument("--device", default="cuda")
    p_comp.add_argument("--no-gpu-guard", action="store_true")

    p_ver = sub.add_parser("verify-architectures", help="Verify Llama/Qwen2/Gemma2/Mistral conversion + generate + reload.")
    p_ver.add_argument("--device", default="cuda")
    p_ver.add_argument("--target-arch", default=None)
    p_ver.add_argument("--out", default="")
    p_ver.add_argument("--no-gpu-guard", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "compress":
        res = stream_compress_hf_safetensors(
            model_dir=args.model_dir,
            out_dir=args.out_dir,
            min_params=args.min_params,
            compress_lm_head_int4=not args.no_int4_lm_head,
            compress_tied_embeddings=args.compress_tied_embeddings,
            compress_3d_moe=not args.no_3d_moe,
            text_only=args.text_only,
            device=args.device,
            lora_rank=args.lora_rank,
            use_gpu_guard=not args.no_gpu_guard,
            verbose=True,
        )
        print(json.dumps(res["stats"], indent=2))
        return 0

    if args.command == "verify-architectures":
        res = verify_architectures(
            device=args.device,
            target_arch=args.target_arch,
            out_json=args.out or None,
            use_gpu_guard=not args.no_gpu_guard,
        )
        print(json.dumps(res, indent=2))
        return 0 if res["all_passed"] else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
