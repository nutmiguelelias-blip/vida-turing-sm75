"""
vida_turing_1650.py - Motor VIDA-Turing para NVIDIA GTX 1650 (sm_75, TU117) y Qwen3.5 / Qwen4.

Incluye:
1. Guardia obligatoria de GPU (vigilancia_gpu): consulta nvidia-smi antes de cada reserva CUDA;
   mientras memory.free < 2800 MiB aplica torch.cuda.set_per_process_memory_fraction(0.18, 0)
   (<= 730 MiB VRAM) y streaming CPU->GPU por capas con pin_memory=True y cuda.Stream.
   Cuando memory.free >= 2800 MiB habilita automaticamente modo 100% residente en VRAM.
2. Compresion VIDA-Turing:
   - Base INT3 empaquetada (32 pesos -> 3 uint32 = 12 bytes, 3.00 bpw) con 8 niveles simetricos
     impares c = 2*q - 7 en {-7,-5,-3,-1,+1,+3,+5,+7} (sin zero-point extra, compatible __dp4a).
   - Bloques espaciales 2x2 / pares 2x4 + proyeccion prudente (alpha_lo) y cascada (alpha_hi).
   - Mapa adaptativo AskLargest 1-bit por bloque (minimax de riesgo SSE_lo - SSE_hi).
   - Adaptador residual de bajo rango en FP16 nativo de Turing (U, V) optimizado alternadamente.
   - Contabilidad exacta de cada byte + comparativa justa RTN al mismo presupuesto de bytes.
3. Compresion por streaming capa-a-capa de Qwen/Qwen3.5-4B (picos de RAM <= 3.5 GB) y
   benchmark real de fidelidad (MSE funcional, coseno, KL, perplejidad), VRAM y tokens/s.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import os
import time
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np
import psutil

from gpu_guard import (
    WORKSPACE_DIR,
    configure_workspace_env,
    init_guarded_cuda,
    query_nvidia_smi,
    vram_snapshot,
)

configure_workspace_env()

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open


# Tablas de desplazamiento para empaquetado/desempaquetado INT3 (32 pesos <-> 3 uint32)
_SHIFTS_0_20_LIST = [i * 3 for i in range(21)]
_SHIFTS_22_31_LIST = [i * 3 - 64 for i in range(22, 32)]
_BIT_SHIFTS_LIST = list(range(8))

_AVX2_LIB = None


def get_avx2_lib():
    global _AVX2_LIB
    if _AVX2_LIB is None:
        dll_path = os.path.join(WORKSPACE_DIR, "native", "vida_pack_avx2.dll")
        lib = ctypes.CDLL(dll_path)
        u8p = ctypes.POINTER(ctypes.c_uint8)
        u16p = ctypes.POINTER(ctypes.c_uint16)
        u32p = ctypes.POINTER(ctypes.c_uint32)
        f32p = ctypes.POINTER(ctypes.c_float)
        lib.vida_pack_int3_array.argtypes = [u8p, u32p, ctypes.c_size_t]
        lib.vida_unpack_int3_array.argtypes = [u32p, u8p, ctypes.c_size_t]
        lib.rtn_quantize_pack_f32.argtypes = [f32p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, u32p, u16p]
        lib.rtn_dequant_f32_avx2.argtypes = [u32p, u16p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, f32p]
        lib.vida_quantize_2x2_cascade_f32.argtypes = [
            f32p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_float, u32p, u8p, u16p, u16p
        ]
        lib.vida_dequant_2x2_cascade_f32_avx2.argtypes = [
            u32p, u8p, u16p, u16p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, f32p
        ]
        _AVX2_LIB = lib
    return _AVX2_LIB


def pack_int3_gpu(q_codes: torch.Tensor) -> torch.Tensor:
    """
    Empaqueta codigos uint8 [M, K] (valores 0..7, K multiplo de 32) en int32 [M, K//32, 3]
    por bloques de filas para mantener el uso de VRAM acotado bajo el tope 0.18.
    """
    dev = q_codes.device
    M, K = q_codes.shape
    chunks = K // 32
    out = torch.empty((M, chunks, 3), device=dev, dtype=torch.int32)
    s0 = torch.tensor(_SHIFTS_0_20_LIST, device=dev, dtype=torch.int64).view(1, 1, 21)
    s22 = torch.tensor(_SHIFTS_22_31_LIST, device=dev, dtype=torch.int64).view(1, 1, 10)

    row_step = 2048
    for r0 in range(0, M, row_step):
        r1 = min(M, r0 + row_step)
        q = q_codes[r0:r1].reshape(r1 - r0, chunks, 32).to(torch.int64) & 7
        lo = torch.sum(q[..., :21] << s0, dim=-1)
        q21 = q[..., 21]
        lo = lo | ((q21 & 1) << 63)
        hi = (q21 >> 1) | torch.sum(q[..., 22:] << s22, dim=-1)

        w0 = (lo & 0xFFFFFFFF).to(torch.int64)
        w1 = ((lo >> 32) & 0xFFFFFFFF).to(torch.int64)
        w2 = (hi & 0xFFFFFFFF).to(torch.int64)
        packed_i64 = torch.stack([w0, w1, w2], dim=-1)
        out[r0:r1] = torch.where(packed_i64 >= 0x80000000, packed_i64 - 0x100000000, packed_i64).to(torch.int32)
    return out


def unpack_int3_gpu(packed_i32: torch.Tensor, M: int, K: int) -> torch.Tensor:
    """Desempaqueta [M, K//32, 3] int32 -> [M, K] int8 con signo en {0..7} (sin underflow en 2*q-7)."""
    dev = packed_i32.device
    out = torch.empty((M, K), device=dev, dtype=torch.int8)
    s0 = torch.tensor(_SHIFTS_0_20_LIST, device=dev, dtype=torch.int64).view(1, 1, 21)
    s22 = torch.tensor(_SHIFTS_22_31_LIST, device=dev, dtype=torch.int64).view(1, 1, 10)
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
        out[r0:r1] = torch.cat([q0_20, q21, q22_31], dim=-1).reshape(r1 - r0, K).to(torch.int8)
    return out


def pack_bitmap_gpu(bitmap_bool: torch.Tensor) -> torch.Tensor:
    """Empaqueta booleano plano o [M//2, K//tile_cols] en uint8 LSB-first."""
    flat = bitmap_bool.reshape(-1).to(torch.uint8)
    n = flat.numel()
    pad = (-n) % 8
    if pad:
        flat = torch.cat([flat, torch.zeros(pad, device=flat.device, dtype=torch.uint8)])
    shifts = torch.tensor(_BIT_SHIFTS_LIST, device=flat.device, dtype=torch.uint8).view(1, 8)
    packed = torch.sum(flat.view(-1, 8) << shifts, dim=-1).to(torch.uint8)
    return packed


def unpack_bitmap_gpu(packed_u8: torch.Tensor, n_tiles: int) -> torch.Tensor:
    """Desempaqueta uint8 LSB-first -> bool [n_tiles]."""
    shifts = torch.tensor(_BIT_SHIFTS_LIST, device=packed_u8.device, dtype=torch.uint8).view(1, 8)
    bits = ((packed_u8.unsqueeze(-1) >> shifts) & 1).reshape(-1)[:n_tiles].to(torch.bool)
    return bits


def _quant_odd8_gpu(w: torch.Tensor, step: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Cuantiza tensor w con paso step a q in {0..7} y valor reconstruido (2q-7)*step."""
    inv_2step = 0.5 / step.clamp(min=1e-12)
    q = torch.round(w * inv_2step + 3.5).clamp(0, 7)
    w_hat = (2.0 * q - 7.0) * step
    return q, w_hat


def _randomized_svd_fp16(R: torch.Tensor, rank: int, niter: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Factorizacion de bajo rango rapida en GPU: R ≈ U @ V con U [M, r] fp16, V [r, K] fp16.
    Usa iteracion de subespacio aleatorizada (determinista por semilla fija) para bajo costo en GTX 1650.
    """
    M, K = R.shape
    oversample = min(rank + 6, min(M, K))
    gen = torch.Generator(device=R.device).manual_seed(20261217)
    if M >= K:
        omega = torch.randn((K, oversample), device=R.device, dtype=torch.float32, generator=gen)
        Y = R @ omega
        for _ in range(niter):
            Y = R @ (R.t() @ Y)
        Q, _ = torch.linalg.qr(Y, mode="reduced")
        B = Q.t() @ R
        U_b, S, Vh = torch.linalg.svd(B, full_matrices=False)
        U_full = Q @ U_b[:, :rank]
        V_full = Vh[:rank, :]
    else:
        omega = torch.randn((M, oversample), device=R.device, dtype=torch.float32, generator=gen)
        Y = R.t() @ omega
        for _ in range(niter):
            Y = R.t() @ (R @ Y)
        Q, _ = torch.linalg.qr(Y, mode="reduced")
        B = R @ Q
        U_b, S, Vh = torch.linalg.svd(B, full_matrices=False)
        U_full = U_b[:, :rank]
        V_full = Vh[:rank, :] @ Q.t()

    s_sqrt = torch.sqrt(S[:rank].clamp(min=0.0))
    U = (U_full * s_sqrt.unsqueeze(0)).to(torch.float16)
    V = (s_sqrt.unsqueeze(1) * V_full).to(torch.float16)
    return U, V


def _vida_quant_core_gpu(
    W: torch.Tensor,
    group_cols: int = 256,
    tile_cols: int = 4,
    max_hi_frac: float = 0.25,
    need_w_hat: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """
    Nucleo VIDA-Turing en GPU por bloques de filas (chunk_rows=1024) sobre matriz W [M, K].
    Mantiene el pico VRAM por debajo de ~160 MiB incluso en matrices de 9216x2560 bajo tope 0.18.
    """
    M, K = W.shape
    rp_total = M // 2
    n_grp = K // group_cols
    n_tiles = group_cols // tile_cols
    max_k = max(0, min(n_tiles, int(math.floor(n_tiles * max_hi_frac + 1e-6))))

    q_final = torch.empty((M, K), device=W.device, dtype=torch.uint8)
    w_final = torch.empty((M, K), device=W.device, dtype=torch.float32) if need_w_hat else None
    bitmap_flat = torch.empty((rp_total, K // tile_cols), device=W.device, dtype=torch.bool)
    scales_lo_all = torch.empty((rp_total, n_grp), device=W.device, dtype=torch.float16)
    scales_hi_all = torch.empty((rp_total, n_grp), device=W.device, dtype=torch.float16)

    chunk_rows = 1024  # multiplo de 2
    for r0 in range(0, M, chunk_rows):
        r1 = min(M, r0 + chunk_rows)
        mc = r1 - r0
        rp = mc // 2
        rp0, rp1 = r0 // 2, r1 // 2

        Wt = W[r0:r1].to(torch.float32).view(rp, 2, n_grp, n_tiles, tile_cols).permute(0, 2, 3, 1, 4).contiguous()
        Wg = Wt.view(rp, n_grp, -1)

        max_abs = Wg.abs().amax(dim=-1).clamp(min=1e-8)
        scales_hi = (max_abs / 7.0).to(torch.float16)
        s_hi_b = scales_hi.to(torch.float32).view(rp, n_grp, 1, 1, 1)

        _, w_hi_t = _quant_odd8_gpu(Wt, s_hi_b)
        sse_hi = ((Wt - w_hi_t) ** 2).sum(dim=(-2, -1))
        del w_hi_t

        best_total_sse = sse_hi.sum(dim=-1)
        best_scales_lo = scales_hi.clone()

        for rho in (0.40, 0.48, 0.56, 0.64, 0.72, 0.80):
            cand_lo = (scales_hi.to(torch.float32) * rho).to(torch.float16)
            s_lo_f = cand_lo.to(torch.float32).view(rp, n_grp, 1, 1, 1)
            _, w_lo_t = _quant_odd8_gpu(Wt, s_lo_f)
            sse_lo = ((Wt - w_lo_t) ** 2).sum(dim=(-2, -1))
            del w_lo_t
            risk = sse_lo - sse_hi
            if max_k > 0:
                top_vals, _ = torch.topk(risk, k=max_k, dim=-1, largest=True, sorted=False)
                saved = top_vals.clamp(min=0.0).sum(dim=-1)
            else:
                saved = torch.zeros_like(best_total_sse)
            total_sse = sse_lo.sum(dim=-1) - saved
            better = total_sse < best_total_sse
            best_total_sse = torch.where(better, total_sse, best_total_sse)
            best_scales_lo = torch.where(better, cand_lo, best_scales_lo)

        s_lo_opt = best_scales_lo.to(torch.float32).view(rp, n_grp, 1, 1, 1)
        q_lo, w_lo_opt = _quant_odd8_gpu(Wt, s_lo_opt)
        sse_lo_opt = ((Wt - w_lo_opt) ** 2).sum(dim=(-2, -1))
        risk_opt = sse_lo_opt - sse_hi

        bm = torch.zeros((rp, n_grp, n_tiles), device=W.device, dtype=torch.bool)
        if max_k > 0:
            top_vals, top_idx = torch.topk(risk_opt, k=max_k, dim=-1, largest=True, sorted=False)
            bm.scatter_(-1, top_idx, top_vals > 0.0)

        q_hi, w_hi_t = _quant_odd8_gpu(Wt, s_hi_b)
        b_exp = bm.view(rp, n_grp, n_tiles, 1, 1)
        q_final[r0:r1] = torch.where(b_exp, q_hi, q_lo).permute(0, 3, 1, 2, 4).reshape(mc, K).to(torch.uint8)
        if need_w_hat:
            w_final[r0:r1] = torch.where(b_exp, w_hi_t, w_lo_opt).permute(0, 3, 1, 2, 4).reshape(mc, K)

        bitmap_flat[rp0:rp1] = bm.reshape(rp, K // tile_cols)
        scales_lo_all[rp0:rp1] = best_scales_lo
        scales_hi_all[rp0:rp1] = scales_hi
        del Wt, Wg, q_lo, w_lo_opt, q_hi, w_hi_t, sse_hi, sse_lo_opt, risk_opt, bm

    return q_final, bitmap_flat, scales_lo_all, scales_hi_all, w_final


def vida_compress_matrix_gpu(
    W: torch.Tensor,
    group_cols: int = 256,
    tile_cols: int = 4,
    max_hi_frac: float = 0.25,
    lora_rank: int = 4,
    n_alt_iters: int = 2,
) -> dict:
    """
    Comprime un tensor 2D W [M_orig, K_orig] en GPU usando VIDA-Turing completo bajo presupuesto VRAM estricto.
    """
    assert W.ndim == 2
    M_orig, K_orig = W.shape
    M_pad = M_orig + (M_orig % 2)
    K_pad = ((K_orig + group_cols - 1) // group_cols) * group_cols

    if M_pad != M_orig or K_pad != K_orig:
        Wp = torch.zeros((M_pad, K_pad), device=W.device, dtype=torch.float32)
        Wp[:M_orig, :K_orig] = W.to(torch.float32)
    else:
        Wp = W.to(torch.float32)

    U, V = None, None
    W_target = Wp
    n_iters = max(1, n_alt_iters if lora_rank > 0 else 1)

    for it in range(n_iters):
        need_w = (lora_rank > 0)
        q_u8, bm_bool, s_lo, s_hi, W_q = _vida_quant_core_gpu(
            W_target, group_cols=group_cols, tile_cols=tile_cols, max_hi_frac=max_hi_frac, need_w_hat=need_w
        )
        if W_target is not Wp:
            del W_target
        if lora_rank > 0:
            # Reutilizar W_q en sitio como residuo res = Wp - W_q para ahorrar 90 MiB VRAM
            W_q.neg_().add_(Wp)
            U, V = _randomized_svd_fp16(W_q, rank=lora_rank, niter=2)
            del W_q
            if it + 1 < n_iters:
                W_target = Wp - (U.to(torch.float32) @ V.to(torch.float32))
        else:
            break

    if Wp is not W:
        del Wp
    packed_i32 = pack_int3_gpu(q_u8)
    del q_u8
    bitmap_u8 = pack_bitmap_gpu(bm_bool)
    del bm_bool

    codes_bytes = packed_i32.numel() * 4
    bitmap_bytes = bitmap_u8.numel()
    scales_bytes = (s_lo.numel() + s_hi.numel()) * 2
    lora_bytes = ((U.numel() + V.numel()) * 2) if (U is not None and V is not None) else 0
    total_bytes = codes_bytes + bitmap_bytes + scales_bytes + lora_bytes
    n_params = M_orig * K_orig

    return {
        "packed_int3": packed_i32,
        "bitmap": bitmap_u8,
        "scales_lo": s_lo,
        "scales_hi": s_hi,
        "U": U,
        "V": V,
        "M_orig": M_orig,
        "K_orig": K_orig,
        "M_pad": M_pad,
        "K_pad": K_pad,
        "group_cols": group_cols,
        "tile_cols": tile_cols,
        "lora_rank": lora_rank,
        "codes_bytes": codes_bytes,
        "bitmap_bytes": bitmap_bytes,
        "scales_bytes": scales_bytes,
        "lora_bytes": lora_bytes,
        "total_bytes": total_bytes,
        "bpw": (total_bytes * 8.0) / n_params,
    }


def vida_dequant_gpu(mod: dict, out_dtype: torch.dtype = torch.float16, include_lora: bool = True) -> torch.Tensor:
    """Reconstruye en GPU el peso [M_orig, K_orig] por bloques de filas para mantener pico VRAM acotado."""
    M = mod["M_pad"]
    K = mod["K_pad"]
    group_cols = mod["group_cols"]
    tile_cols = mod["tile_cols"]
    dev = mod["packed_int3"].device

    n_tiles = (M // 2) * (K // tile_cols)
    bm_all = unpack_bitmap_gpu(mod["bitmap"], n_tiles).view(M // 2, K // tile_cols)
    n_grp = K // group_cols

    out = torch.empty((M, K), device=dev, dtype=out_dtype)
    row_step = 2048
    for r0 in range(0, M, row_step):
        r1 = min(M, r0 + row_step)
        mc = r1 - r0
        rp0, rp1 = r0 // 2, r1 // 2
        mrp = rp1 - rp0

        q = unpack_int3_gpu(mod["packed_int3"][r0:r1], mc, K)
        c = 2.0 * q.to(out_dtype) - 7.0
        del q

        bm_sub = bm_all[rp0:rp1].view(mrp, 1, K // tile_cols, 1).expand(mrp, 2, K // tile_cols, tile_cols).reshape(mc, K)
        slo = mod["scales_lo"][rp0:rp1].view(mrp, 1, n_grp, 1).expand(mrp, 2, n_grp, group_cols).reshape(mc, K)
        shi = mod["scales_hi"][rp0:rp1].view(mrp, 1, n_grp, 1).expand(mrp, 2, n_grp, group_cols).reshape(mc, K)
        sc = torch.where(bm_sub, shi, slo).to(out_dtype)
        out[r0:r1] = c * sc
        del c, bm_sub, slo, shi, sc

    del bm_all
    if include_lora and mod["U"] is not None and mod["V"] is not None:
        out.addmm_(mod["U"].to(out_dtype), mod["V"].to(out_dtype))

    if M != mod["M_orig"] or K != mod["K_orig"]:
        out = out[: mod["M_orig"], : mod["K_orig"]]
    return out


def vida_dequant_rows_cpu(mod: dict, row_ids: torch.Tensor, out_dtype: torch.dtype = torch.float16) -> torch.Tensor:
    """
    Extrae y reconstruye unicamente las filas solicitadas (ej. embed_tokens lookup)
    sin descomprimir toda la matriz de vocabulario [248320, 2560].
    """
    flat_ids = row_ids.reshape(-1).cpu().to(torch.int64)
    uniq_ids, inv = torch.unique(flat_ids, return_inverse=True)

    M = mod["M_pad"]
    K = mod["K_pad"]
    group_cols = mod["group_cols"]
    tile_cols = mod["tile_cols"]
    n_grp = K // group_cols
    n_t = K // tile_cols

    p_rows = mod["packed_int3"][uniq_ids]  # [U, K//32, 3]
    q = unpack_int3_gpu(p_rows, uniq_ids.numel(), K)
    c = 2.0 * q.to(torch.float32) - 7.0

    rp_ids = uniq_ids // 2
    n_tiles_total = (M // 2) * n_t
    # Desempaquetar solo los bytes del bitmap que tocan las filas rp_ids
    tile_starts = rp_ids * n_t
    # Construir offsets de bits [U, n_t]
    t_off = torch.arange(n_t, dtype=torch.int64).view(1, n_t)
    bit_pos = tile_starts.view(-1, 1) + t_off
    bm_vals = ((mod["bitmap"][bit_pos >> 3] >> (bit_pos & 7)) & 1).to(torch.bool)
    bm_exp = bm_vals.view(-1, n_t, 1).expand(-1, n_t, tile_cols).reshape(-1, K)

    slo_r = mod["scales_lo"][rp_ids].to(torch.float32).view(-1, n_grp, 1).expand(-1, n_grp, group_cols).reshape(-1, K)
    shi_r = mod["scales_hi"][rp_ids].to(torch.float32).view(-1, n_grp, 1).expand(-1, n_grp, group_cols).reshape(-1, K)
    sc = torch.where(bm_exp, shi_r, slo_r)
    emb_u = c * sc

    if mod["U"] is not None and mod["V"] is not None:
        emb_u = emb_u + (mod["U"][uniq_ids].to(torch.float32) @ mod["V"].to(torch.float32))

    if K != mod["K_orig"]:
        emb_u = emb_u[:, : mod["K_orig"]]
    out = emb_u[inv].view(*row_ids.shape, mod["K_orig"]).to(out_dtype)
    return out


def rtn_compress_pack_gpu(W: torch.Tensor, group_size: int = 64) -> dict:
    """
    Cuantizacion uniforme RTN por grupos (baseline justo al mismo presupuesto de bytes):
    INT3 (8 niveles impares {-7..+7}) + 1 escala FP16 cada group_size pesos.
    Procesa por bloques de filas para mantener el pico VRAM < 100 MiB bajo tope 0.18.
    """
    M_orig, K_orig = W.shape
    M_pad = M_orig
    K_pad = ((K_orig + group_size - 1) // group_size) * group_size
    K_pad = ((K_pad + 31) // 32) * 32
    dev = W.device

    q_u8 = torch.empty((M_pad, K_pad), device=dev, dtype=torch.uint8)
    n_grp_row = K_pad // group_size
    scales = torch.empty((M_pad, n_grp_row), device=dev, dtype=torch.float16)

    row_step = 2048
    for r0 in range(0, M_pad, row_step):
        r1 = min(M_pad, r0 + row_step)
        mc = r1 - r0
        if K_pad != K_orig:
            wp = torch.zeros((mc, K_pad), device=dev, dtype=torch.float32)
            wp[:, :K_orig] = W[r0:r1].to(torch.float32)
        else:
            wp = W[r0:r1].to(torch.float32)
        wg = wp.view(-1, group_size)
        max_abs = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        sc = (max_abs / 7.0).to(torch.float16)
        inv_2step = 0.5 / sc.to(torch.float32).clamp(min=1e-12)
        q = torch.round(wg * inv_2step + 3.5).clamp(0, 7).to(torch.uint8)
        q_u8[r0:r1] = q.view(mc, K_pad)
        scales[r0:r1] = sc.view(mc, n_grp_row)
        del wp, wg, max_abs, sc, inv_2step, q

    packed_i32 = pack_int3_gpu(q_u8)
    del q_u8

    codes_bytes = packed_i32.numel() * 4
    scales_bytes = scales.numel() * 2
    total_bytes = codes_bytes + scales_bytes
    return {
        "packed_int3": packed_i32,
        "scales": scales.reshape(-1),
        "M_orig": M_orig,
        "K_orig": K_orig,
        "M_pad": M_pad,
        "K_pad": K_pad,
        "group_size": group_size,
        "total_bytes": total_bytes,
        "bpw": (total_bytes * 8.0) / (M_orig * K_orig),
    }


def rtn_dequant_gpu(mod: dict, out_dtype: torch.dtype = torch.float16) -> torch.Tensor:
    M, K = mod["M_pad"], mod["K_pad"]
    gs = mod["group_size"]
    dev = mod["packed_int3"].device
    out = torch.empty((M, K), device=dev, dtype=out_dtype)
    scales_2d = mod["scales"].view(M, K // gs)
    row_step = 2048
    for r0 in range(0, M, row_step):
        r1 = min(M, r0 + row_step)
        mc = r1 - r0
        q = unpack_int3_gpu(mod["packed_int3"][r0:r1], mc, K)
        c = (2.0 * q.to(out_dtype) - 7.0).view(-1, gs)
        sc = scales_2d[r0:r1].to(out_dtype).reshape(-1, 1)
        out[r0:r1] = (c * sc).view(mc, K)
        del q, c, sc
    return out[:, : mod["K_orig"]]


def rtn_compress_equal_bytes_gpu(W: torch.Tensor, group_size: int = 64) -> tuple[torch.Tensor, int, float]:
    mod = rtn_compress_pack_gpu(W, group_size=group_size)
    W_rec = rtn_dequant_gpu(mod, out_dtype=torch.float32)
    return W_rec, mod["total_bytes"], mod["bpw"]


class _CubinVidaRuntime:
    """Cargador perezoso del binario nativo sm_75 (kernels/vida_turing_sm75.cubin) via nvcuda.dll."""

    def __init__(self, cubin_path: str):
        self.cubin_path = cubin_path
        self.nvcuda = None
        self.mod = None
        self.fn_gemv_half2 = None
        self.fn_unpack_half = None

    def ensure_loaded(self) -> bool:
        if self.fn_gemv_half2 is not None:
            return True
        if not os.path.exists(self.cubin_path):
            return False
        nvcuda = ctypes.WinDLL("nvcuda.dll")
        nvcuda.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        nvcuda.cuModuleLoadData.restype = ctypes.c_int
        nvcuda.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        nvcuda.cuModuleGetFunction.restype = ctypes.c_int
        nvcuda.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        nvcuda.cuLaunchKernel.restype = ctypes.c_int

        with open(self.cubin_path, "rb") as f:
            buf = ctypes.create_string_buffer(f.read())
        mod = ctypes.c_void_p()
        if nvcuda.cuModuleLoadData(ctypes.byref(mod), buf) != 0:
            return False
        fn_g = ctypes.c_void_p()
        fn_u = ctypes.c_void_p()
        if nvcuda.cuModuleGetFunction(ctypes.byref(fn_g), mod, b"vida_dequant_gemv_half2_sm75") != 0:
            return False
        if nvcuda.cuModuleGetFunction(ctypes.byref(fn_u), mod, b"vida_unpack_to_half_sm75") != 0:
            return False
        self.nvcuda = nvcuda
        self.mod = mod
        self.fn_gemv_half2 = fn_g
        self.fn_unpack_half = fn_u
        return True

    def gemv_half2(self, mod: dict, x_fp16: torch.Tensor) -> torch.Tensor:
        B, K = x_fp16.shape
        M = mod["M_pad"]
        x_c = x_fp16.contiguous()
        y_out = torch.empty((B, M), device=x_fp16.device, dtype=torch.float16)
        stream = ctypes.c_void_p(torch.cuda.current_stream(x_fp16.device).cuda_stream)

        p_w = ctypes.c_uint64(mod["packed_int3"].data_ptr())
        p_b = ctypes.c_uint64(mod["bitmap"].data_ptr())
        p_sl = ctypes.c_uint64(mod["scales_lo"].data_ptr())
        p_sh = ctypes.c_uint64(mod["scales_hi"].data_ptr())
        p_x = ctypes.c_uint64(x_c.data_ptr())
        p_y = ctypes.c_uint64(y_out.data_ptr())
        c_M = ctypes.c_int(M)
        c_K = ctypes.c_int(K)
        c_gc = ctypes.c_int(mod["group_cols"])
        c_tc = ctypes.c_int(mod["tile_cols"])
        args = (ctypes.c_void_p * 10)(
            ctypes.addressof(p_w), ctypes.addressof(p_b), ctypes.addressof(p_sl), ctypes.addressof(p_sh),
            ctypes.addressof(p_x), ctypes.addressof(p_y),
            ctypes.addressof(c_M), ctypes.addressof(c_K), ctypes.addressof(c_gc), ctypes.addressof(c_tc),
        )
        rc = self.nvcuda.cuLaunchKernel(
            self.fn_gemv_half2, (M + 1) // 2, B, 1, 32, 1, 1, 0, stream, args, None
        )
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel vida_dequant_gemv_half2_sm75 rc={rc}")
        return y_out

    def unpack_to_half(self, mod: dict) -> torch.Tensor:
        M, K = mod["M_pad"], mod["K_pad"]
        dev = mod["packed_int3"].device
        w_out = torch.empty((M, K), device=dev, dtype=torch.float16)
        stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)

        p_w = ctypes.c_uint64(mod["packed_int3"].data_ptr())
        p_b = ctypes.c_uint64(mod["bitmap"].data_ptr())
        p_sl = ctypes.c_uint64(mod["scales_lo"].data_ptr())
        p_sh = ctypes.c_uint64(mod["scales_hi"].data_ptr())
        p_o = ctypes.c_uint64(w_out.data_ptr())
        c_M = ctypes.c_int(M)
        c_K = ctypes.c_int(K)
        c_gc = ctypes.c_int(mod["group_cols"])
        c_tc = ctypes.c_int(mod["tile_cols"])
        args = (ctypes.c_void_p * 9)(
            ctypes.addressof(p_w), ctypes.addressof(p_b), ctypes.addressof(p_sl), ctypes.addressof(p_sh),
            ctypes.addressof(p_o),
            ctypes.addressof(c_M), ctypes.addressof(c_K), ctypes.addressof(c_gc), ctypes.addressof(c_tc),
        )
        rp = M // 2
        rc = self.nvcuda.cuLaunchKernel(
            self.fn_unpack_half, (K + 31) // 32, (rp + 7) // 8, 1, 32, 8, 1, 0, stream, args, None
        )
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel vida_unpack_to_half_sm75 rc={rc}")
        return w_out


_CUBIN_RT = _CubinVidaRuntime(os.path.join(WORKSPACE_DIR, "kernels", "vida_turing_sm75.cubin"))


class VidaLinear(nn.Module):
    """
    Capa lineal comprimida VIDA-Turing ejecutable en GTX 1650 (sm_75).
    Usa el binario nativo compilado kernels/vida_turing_sm75.cubin cuando esta disponible:
      - Decode (N <= 4): kernel fusionado vida_dequant_gemv_half2_sm75 (__half2, 0 VRAM temporal).
      - Prefill (N > 4): kernel vida_unpack_to_half_sm75 + GEMM FP16 (N<=16) o FP32 (N>16, 2.97 TFLOPS en TU117).
    """

    def __init__(self, mod: dict, bias: Optional[torch.Tensor] = None):
        super().__init__()
        self.mod = mod
        self.in_features = mod["K_orig"]
        self.out_features = mod["M_orig"]
        self.bias = bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, self.in_features)
        n_tok = x2d.shape[0]
        aligned = (self.mod["M_pad"] == self.out_features) and (self.mod["K_pad"] == self.in_features)
        cubin_ok = aligned and x2d.is_cuda and _CUBIN_RT.ensure_loaded()

        if cubin_ok and n_tok <= 4:
            x_16 = x2d.to(torch.float16)
            out = _CUBIN_RT.gemv_half2(self.mod, x_16)
            compute_dtype = torch.float16
            x_c = x_16
        else:
            use_fp16 = n_tok <= 16
            compute_dtype = torch.float16 if use_fp16 else torch.float32
            if cubin_ok:
                W_base = _CUBIN_RT.unpack_to_half(self.mod).to(compute_dtype)
            else:
                W_base = vida_dequant_gpu(self.mod, out_dtype=compute_dtype, include_lora=False)
            x_c = x2d.to(compute_dtype)
            out = F.linear(x_c, W_base, None)
            del W_base

        if self.mod["U"] is not None and self.mod["V"] is not None:
            V_c = self.mod["V"].to(compute_dtype)
            U_c = self.mod["U"].to(compute_dtype)
            out = out + (x_c @ V_c.t()) @ U_c.t()

        if self.bias is not None:
            out = out + self.bias.to(compute_dtype)
        return out.to(x.dtype).reshape(*orig_shape, self.out_features)


class RtnLinear(nn.Module):
    """Capa lineal baseline RTN a igual presupuesto de bytes."""

    def __init__(self, mod: dict):
        super().__init__()
        self.mod = mod
        self.in_features = mod["K_orig"]
        self.out_features = mod["M_orig"]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, self.in_features)
        compute_dtype = torch.float16 if x2d.shape[0] <= 16 else torch.float32
        W = rtn_dequant_gpu(self.mod, out_dtype=compute_dtype)
        out = F.linear(x2d.to(compute_dtype), W, None)
        del W
        return out.to(x.dtype).reshape(*orig_shape, self.out_features)


def verify_abi_parity() -> dict:
    """Verifica paridad bit-a-bit entre vida_pack_avx2.dll (Clang) y empaquetado GPU PyTorch."""
    init_guarded_cuda(verbose=True)
    dev = torch.device("cuda:0")
    lib = get_avx2_lib()
    u8p = ctypes.POINTER(ctypes.c_uint8)
    u16p = ctypes.POINTER(ctypes.c_uint16)
    u32p = ctypes.POINTER(ctypes.c_uint32)
    f32p = ctypes.POINTER(ctypes.c_float)

    rng = np.random.default_rng(77)
    M, K = 128, 512
    W_np = (rng.standard_normal((M, K)).astype(np.float32) * 0.03)
    W_np[0:2, 0:4] *= 7.0

    # Empaque C/AVX2
    vp = np.zeros((M * K // 32) * 3, dtype=np.uint32)
    vb = np.zeros(((M // 2) * (K // 4) + 7) // 8, dtype=np.uint8)
    vlo = np.zeros((M // 2) * (K // 256), dtype=np.uint16)
    vhi = np.zeros((M // 2) * (K // 256), dtype=np.uint16)
    vrec = np.zeros((M, K), dtype=np.float32)
    lib.vida_quantize_2x2_cascade_f32(
        W_np.ctypes.data_as(f32p), M, K, 256, 4, ctypes.c_float(0.25),
        vp.ctypes.data_as(u32p), vb.ctypes.data_as(u8p),
        vlo.ctypes.data_as(u16p), vhi.ctypes.data_as(u16p),
    )
    lib.vida_dequant_2x2_cascade_f32_avx2(
        vp.ctypes.data_as(u32p), vb.ctypes.data_as(u8p),
        vlo.ctypes.data_as(u16p), vhi.ctypes.data_as(u16p),
        M, K, 256, 4, vrec.ctypes.data_as(f32p),
    )

    # Desempaquetar en GPU esos MISMOS buffers binarios generados por Clang/AVX2
    mod_from_c = {
        "packed_int3": torch.from_numpy(vp.view(np.int32).reshape(M, K // 32, 3)).to(dev),
        "bitmap": torch.from_numpy(vb).to(dev),
        "scales_lo": torch.from_numpy(vlo.view(np.float16).reshape(M // 2, K // 256)).to(dev),
        "scales_hi": torch.from_numpy(vhi.view(np.float16).reshape(M // 2, K // 256)).to(dev),
        "U": None,
        "V": None,
        "M_orig": M,
        "K_orig": K,
        "M_pad": M,
        "K_pad": K,
        "group_cols": 256,
        "tile_cols": 4,
    }
    rec_gpu = vida_dequant_gpu(mod_from_c, out_dtype=torch.float32, include_lora=False).cpu().numpy()
    max_diff = float(np.max(np.abs(vrec - rec_gpu)))

    # Tambien comprobar pack GPU -> unpack C/AVX2
    W_gpu = torch.from_numpy(W_np).to(dev)
    mod_gpu = vida_compress_matrix_gpu(W_gpu, group_cols=256, tile_cols=4, max_hi_frac=0.25, lora_rank=0)
    rec_gpu2 = vida_dequant_gpu(mod_gpu, out_dtype=torch.float32, include_lora=False).cpu().numpy()
    vp2 = mod_gpu["packed_int3"].cpu().numpy().view(np.uint32).reshape(-1)
    vb2 = mod_gpu["bitmap"].cpu().numpy().reshape(-1)
    vlo2 = mod_gpu["scales_lo"].cpu().numpy().view(np.uint16).reshape(-1)
    vhi2 = mod_gpu["scales_hi"].cpu().numpy().view(np.uint16).reshape(-1)
    vrec2 = np.zeros((M, K), dtype=np.float32)
    lib.vida_dequant_2x2_cascade_f32_avx2(
        vp2.ctypes.data_as(u32p), vb2.ctypes.data_as(u8p),
        vlo2.ctypes.data_as(u16p), vhi2.ctypes.data_as(u16p),
        M, K, 256, 4, vrec2.ctypes.data_as(f32p),
    )
    max_diff_rev = float(np.max(np.abs(vrec2 - rec_gpu2)))

    assert max_diff == 0.0 and max_diff_rev == 0.0, f"ABI parity mismatch: {max_diff}, {max_diff_rev}"

    # Verificar paridad numerica del binario nativo sm_75 (.cubin) frente a PyTorch
    assert _CUBIN_RT.ensure_loaded(), "No se pudo cargar kernels/vida_turing_sm75.cubin"
    W_cubin_half = _CUBIN_RT.unpack_to_half(mod_gpu).float()
    cubin_unpack_rel = float(torch.norm(W_cubin_half - torch.from_numpy(rec_gpu2).to(dev)) / torch.norm(torch.from_numpy(rec_gpu2).to(dev)))
    x_test = torch.randn((1, K), device=dev, dtype=torch.float16)
    y_cubin = _CUBIN_RT.gemv_half2(mod_gpu, x_test).float()
    y_ref = (x_test.float() @ torch.from_numpy(rec_gpu2).to(dev).t())
    cubin_gemv_rel = float(torch.norm(y_cubin - y_ref) / torch.norm(y_ref))
    assert cubin_unpack_rel < 2e-3 and cubin_gemv_rel < 2e-3, f"CUBIN parity fail: {cubin_unpack_rel}, {cubin_gemv_rel}"

    return {
        "c_to_gpu_max_diff": max_diff,
        "gpu_to_c_max_diff": max_diff_rev,
        "cubin_unpack_rel_l2": round(cubin_unpack_rel, 6),
        "cubin_gemv_rel_l2": round(cubin_gemv_rel, 6),
        "abi_parity_exact": True,
    }


def _choose_lora_rank(M: int, K: int, target_bpw: float = 3.25) -> int:
    """Calcula el rango FP16 maximo que mantiene el presupuesto <= target_bpw (base 3.1875 bpw)."""
    if min(M, K) < 256:
        return 0
    base_bpw = 3.0 + 0.125 + 0.0625  # INT3 + bitmap 2x4 + scales_lo/hi (G=512) = 3.1875
    rem_bpw = max(0.0, target_bpw - base_bpw)
    r_max = int((rem_bpw * M * K) / (16.0 * (M + K)))
    # Multiplos de 4 para alineacion eficiente en Turing
    r = (r_max // 4) * 4
    return min(16, max(0, r))


def _load_qwen35_index_and_config() -> tuple[str, dict, dict]:
    # Una revisión explícita permite usar la misma instantánea en una instalación nueva.
    revision = os.environ.get("VIDA_QWEN_REVISION", "main")
    cfg_path = hf_hub_download("Qwen/Qwen3.5-4B", "config.json", revision=revision, local_files_only=True)
    idx_path = hf_hub_download("Qwen/Qwen3.5-4B", "model.safetensors.index.json", revision=revision, local_files_only=True)
    snapshot_dir = os.path.dirname(cfg_path)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with open(idx_path, "r", encoding="utf-8") as f:
        idx = json.load(f)
    return snapshot_dir, cfg, idx


def compress_qwen35_4b(
    out_dir: str,
    target_bpw: float = 3.25,
    compress_vision: bool = True,
    mode: str = "vida",
) -> dict:
    """
    Comprime Qwen/Qwen3.5-4B capa por capa mediante streaming de los .safetensors
    (picos de RAM <= 3.5 GB) y guardia VRAM (<= 730 MiB si memory.free < 2800 MiB).
    mode: 'vida' (VIDA-Turing) o 'rtn' (baseline uniforme RTN g=64 a ~3.25 bpw).
    """
    guard = init_guarded_cuda(verbose=True)
    dev = torch.device("cuda:0")
    os.makedirs(out_dir, exist_ok=True)

    snapshot_dir, cfg, idx = _load_qwen35_index_and_config()
    wm = idx["weight_map"]

    # Agrupar claves por unidad de streaming: embed_tokens, layer.0..31, norm, visual, mtp
    groups: dict[str, list[str]] = {"embed": [], "norm": [], "visual": [], "mtp": []}
    for i in range(cfg["text_config"]["num_hidden_layers"]):
        groups[f"layer_{i:02d}"] = []

    for key in wm:
        if key == "model.language_model.embed_tokens.weight":
            groups["embed"].append(key)
        elif key == "model.language_model.norm.weight":
            groups["norm"].append(key)
        elif key.startswith("model.language_model.layers."):
            lid = int(key.split(".")[3])
            groups[f"layer_{lid:02d}"].append(key)
        elif key.startswith("model.visual."):
            groups["visual"].append(key)
        elif key.startswith("mtp."):
            groups["mtp"].append(key)

    # Abrir handles mmap por shard
    shard_handles = {}
    for shard_fn in set(wm.values()):
        shard_handles[shard_fn] = safe_open(os.path.join(snapshot_dir, shard_fn), framework="pt", device="cpu")

    accounting = {
        "mode": mode,
        "target_bpw": target_bpw,
        "text_params": 0,
        "text_orig_bf16_bytes": 0,
        "text_compressed_bytes": 0,
        "text_codes_bytes": 0,
        "text_bitmap_bytes": 0,
        "text_scales_bytes": 0,
        "text_lora_bytes": 0,
        "text_non_quant_bytes": 0,
        "vision_params": 0,
        "vision_orig_bf16_bytes": 0,
        "vision_compressed_bytes": 0,
        "mtp_params": 0,
        "mtp_orig_bf16_bytes": 0,
        "peak_rss_mib": 0.0,
    }
    proc = psutil.Process()
    t_start = time.perf_counter()

    def process_key_list(unit_name: str, keys: list[str], save_filename: str, is_text: bool, is_vision: bool = False):
        unit_dict = {}
        for key in sorted(keys):
            handle = shard_handles[wm[key]]
            ten = handle.get_tensor(key)
            n_el = ten.numel()
            orig_bytes = n_el * ten.element_size()

            if is_text:
                accounting["text_params"] += n_el
                accounting["text_orig_bf16_bytes"] += orig_bytes
            elif is_vision:
                accounting["vision_params"] += n_el
                accounting["vision_orig_bf16_bytes"] += orig_bytes

            # Cuantizar matrices 2D grandes (>= 65536 params); mantener escalares/normas/conv1d/gates pequenos en FP16/FP32
            should_quant = (ten.ndim == 2 and n_el >= 65536 and min(ten.shape) >= 256)
            if should_quant:
                # Para embed_tokens [248320, 2560], trocear en bloques de filas para no exceder cap VRAM 0.18
                M, K = ten.shape
                if M > 32768:
                    chunk_rows = 8192  # ~40 MiB por bloque en GPU -> muy seguro bajo 730 MiB
                    parts = []
                    for r0 in range(0, M, chunk_rows):
                        r1 = min(M, r0 + chunk_rows)
                        sub_gpu = ten[r0:r1].to(device=dev, dtype=torch.float32)
                        if mode == "vida":
                            sub_mod = vida_compress_matrix_gpu(
                                sub_gpu, group_cols=256, tile_cols=4, max_hi_frac=0.25, lora_rank=0, n_alt_iters=1
                            )
                        else:
                            sub_mod = rtn_compress_pack_gpu(sub_gpu, group_size=64)
                        # Mover a CPU para acumular sin retener VRAM
                        cpu_mod = {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in sub_mod.items()}
                        parts.append(cpu_mod)
                        del sub_gpu, sub_mod
                        torch.cuda.empty_cache()

                    # Fusionar partes de embed_tokens
                    if mode == "vida":
                        merged = {
                            "format": "vida",
                            "packed_int3": torch.cat([p["packed_int3"] for p in parts], dim=0),
                            "bitmap": torch.cat([p["bitmap"] for p in parts], dim=0),
                            "scales_lo": torch.cat([p["scales_lo"] for p in parts], dim=0),
                            "scales_hi": torch.cat([p["scales_hi"] for p in parts], dim=0),
                            "U": None,
                            "V": None,
                            "M_orig": M,
                            "K_orig": K,
                            "M_pad": sum(p["M_pad"] for p in parts),
                            "K_pad": parts[0]["K_pad"],
                            "group_cols": 256,
                            "tile_cols": 4,
                            "lora_rank": 0,
                            "codes_bytes": sum(p["codes_bytes"] for p in parts),
                            "bitmap_bytes": sum(p["bitmap_bytes"] for p in parts),
                            "scales_bytes": sum(p["scales_bytes"] for p in parts),
                            "lora_bytes": 0,
                            "total_bytes": sum(p["codes_bytes"] + p["bitmap_bytes"] + p["scales_bytes"] for p in parts),
                        }
                        # Nota: al no guardar U,V por chunk en embed_tokens, ahorrar bytes mantiene <3.20 bpw
                    else:
                        merged = {
                            "format": "rtn",
                            "packed_int3": torch.cat([p["packed_int3"] for p in parts], dim=0),
                            "scales": torch.cat([p["scales"] for p in parts], dim=0),
                            "M_orig": M,
                            "K_orig": K,
                            "M_pad": sum(p["M_pad"] for p in parts),
                            "K_pad": parts[0]["K_pad"],
                            "group_size": 64,
                            "total_bytes": sum(p["total_bytes"] for p in parts),
                        }
                    c_mod = merged
                    del parts
                else:
                    w_gpu = ten.to(device=dev, dtype=torch.float32)
                    if mode == "vida":
                        rank = _choose_lora_rank(M, K, target_bpw=target_bpw)
                        g_mod = vida_compress_matrix_gpu(
                            w_gpu, group_cols=256, tile_cols=4, max_hi_frac=0.25, lora_rank=rank, n_alt_iters=2
                        )
                        g_mod["format"] = "vida"
                    else:
                        g_mod = rtn_compress_pack_gpu(w_gpu, group_size=64)
                        g_mod["format"] = "rtn"
                    c_mod = {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in g_mod.items()}
                    del w_gpu, g_mod
                    torch.cuda.empty_cache()

                unit_dict[key] = c_mod
                t_bytes = c_mod["total_bytes"]
                if is_text:
                    accounting["text_compressed_bytes"] += t_bytes
                    if mode == "vida":
                        accounting["text_codes_bytes"] += c_mod["codes_bytes"]
                        accounting["text_bitmap_bytes"] += c_mod["bitmap_bytes"]
                        accounting["text_scales_bytes"] += c_mod["scales_bytes"]
                        accounting["text_lora_bytes"] += c_mod["lora_bytes"]
                    else:
                        accounting["text_codes_bytes"] += c_mod["packed_int3"].numel() * 4
                        accounting["text_scales_bytes"] += c_mod["scales"].numel() * 2
                elif is_vision:
                    accounting["vision_compressed_bytes"] += t_bytes
            else:
                # Mantener A_log/dt_bias en float32; conv1d y normas en float16 para coherencia con activaciones FP16
                keep_dt = torch.float32 if ("A_log" in key or "dt_bias" in key) else torch.float16
                t_cpu = ten.to(keep_dt).contiguous()
                n_b = t_cpu.numel() * t_cpu.element_size()
                unit_dict[key] = {"format": "raw", "tensor": t_cpu, "total_bytes": n_b}
                if is_text:
                    accounting["text_compressed_bytes"] += n_b
                    accounting["text_non_quant_bytes"] += n_b
                elif is_vision:
                    accounting["vision_compressed_bytes"] += n_b

            del ten
            rss_mib = proc.memory_info().rss / (1024 * 1024)
            if rss_mib > accounting["peak_rss_mib"]:
                accounting["peak_rss_mib"] = round(rss_mib, 1)

        out_fp = os.path.join(out_dir, save_filename)
        torch.save(unit_dict, out_fp)
        del unit_dict
        gc.collect()

    print(f"[{mode.upper()}] Comprimiendo embed_tokens y norm...")
    process_key_list("embed", groups["embed"] + groups["norm"], "embed_and_norm.pt", is_text=True)

    for i in range(cfg["text_config"]["num_hidden_layers"]):
        t_l = time.perf_counter()
        process_key_list(f"layer_{i:02d}", groups[f"layer_{i:02d}"], f"layer_{i:02d}.pt", is_text=True)
        if i % 4 == 0 or i == 31:
            vs = vram_snapshot()
            print(
                f"  Layer {i:02d}/31 lista ({time.perf_counter()-t_l:.2f}s) | "
                f"RSS={accounting['peak_rss_mib']} MiB | "
                f"VRAM max={vs['torch_max_allocated_mib']} MiB | free={vs['nvidia_smi_free_mib']} MiB"
            )

    if compress_vision and groups["visual"]:
        print(f"[{mode.upper()}] Comprimiendo model.visual para contabilidad integral 4.66B...")
        process_key_list("visual", groups["visual"], "visual_compressed.pt", is_text=False, is_vision=True)

    for k in groups["mtp"]:
        h = shard_handles[wm[k]]
        ten = h.get_tensor(k)
        accounting["mtp_params"] += ten.numel()
        accounting["mtp_orig_bf16_bytes"] += ten.numel() * ten.element_size()
        del ten

    shard_handles.clear()
    gc.collect()

    accounting["elapsed_s"] = round(time.perf_counter() - t_start, 2)
    accounting["text_bpw"] = round((accounting["text_compressed_bytes"] * 8.0) / accounting["text_params"], 4)
    accounting["text_gib"] = round(accounting["text_compressed_bytes"] / (1024 ** 3), 4)
    if accounting["vision_params"] > 0:
        total_tv_params = accounting["text_params"] + accounting["vision_params"]
        total_tv_bytes = accounting["text_compressed_bytes"] + accounting["vision_compressed_bytes"]
        accounting["text_plus_vision_params"] = total_tv_params
        accounting["text_plus_vision_gib"] = round(total_tv_bytes / (1024 ** 3), 4)
        accounting["text_plus_vision_bpw"] = round((total_tv_bytes * 8.0) / total_tv_params, 4)
    accounting["guard"] = guard
    accounting["vram_after"] = vram_snapshot()

    manifest_path = os.path.join(out_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(accounting, f, indent=2)
    print(f"[{mode.upper()}] Guardado manifiesto en {manifest_path}")
    return accounting


def _map_key_to_causallm(k: str) -> str:
    if k.startswith("model.language_model."):
        return "model." + k[len("model.language_model."):]
    return k


def _set_submodule_attr(root: nn.Module, path: str, new_val):
    parts = path.split(".")
    cur = root
    for p in parts[:-1]:
        cur = getattr(cur, p)
    setattr(cur, parts[-1], new_val)


def _load_layer_dict_to_gpu(layer_mod: nn.Module, layer_dict: dict, device: torch.device, stream: Optional[torch.cuda.Stream] = None):
    """Carga los pesos de 1 capa comprimida (VIDA o RTN) a GPU dentro del modulo decoder_layer."""
    with torch.cuda.stream(stream) if stream is not None else torch.enable_grad():
        for full_k, item in layer_dict.items():
            rel_k = _map_key_to_causallm(full_k)
            # rel_k es ej. "model.layers.0.mlp.gate_proj.weight" -> sub es "mlp.gate_proj"
            parts = rel_k.split(".")
            assert parts[0] == "model" and parts[1] == "layers"
            sub_path = ".".join(parts[3:])
            if item["format"] == "raw":
                param_path = sub_path
                attr_parts = param_path.split(".")
                cur = layer_mod
                for p in attr_parts[:-1]:
                    cur = getattr(cur, p)
                ten_gpu = item["tensor"].to(device=device, non_blocking=True)
                old = getattr(cur, attr_parts[-1])
                if isinstance(old, nn.Parameter):
                    setattr(cur, attr_parts[-1], nn.Parameter(ten_gpu, requires_grad=False))
                else:
                    cur.register_buffer(attr_parts[-1], ten_gpu)
            else:
                # Reemplazar nn.Linear por VidaLinear o RtnLinear
                assert sub_path.endswith(".weight")
                mod_path = sub_path[:-len(".weight")]
                gpu_mod = {}
                for mk, mv in item.items():
                    gpu_mod[mk] = mv.to(device=device, non_blocking=True) if isinstance(mv, torch.Tensor) else mv
                if item["format"] == "vida":
                    _set_submodule_attr(layer_mod, mod_path, VidaLinear(gpu_mod))
                else:
                    _set_submodule_attr(layer_mod, mod_path, RtnLinear(gpu_mod))


def _release_layer_vram(layer_mod: nn.Module):
    """Libera referencias GPU de la capa recien ejecutada en modo streaming_guarded."""
    for name, child in list(layer_mod.named_modules()):
        if isinstance(child, (VidaLinear, RtnLinear)):
            child.mod.clear()
        else:
            for pname, p in list(child._parameters.items()):
                if p is not None and p.is_cuda:
                    child._parameters[pname] = None
            for bname, b in list(child._buffers.items()):
                if b is not None and b.is_cuda:
                    child._buffers[bname] = None


def evaluate_qwen35_4b(
    compressed_dir: str,
    prompts: list[str],
    eval_ref: bool = True,
    max_new_tokens: int = 24,
    force_streaming: bool = False,
) -> dict:
    """
    Evalua inferencia real de Qwen/Qwen3.5-4B sobre GTX 1650 (sm_75) en modo streaming_guarded
    (<= 730 MiB VRAM si memory.free < 2800 MiB o force_streaming=True) o resident_full
    (100% en VRAM cuando memory.free >= 2800 MiB).
    """
    from transformers import AutoTokenizer, Qwen3_5TextConfig
    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5DecoderLayer,
        Qwen3_5RMSNorm,
        Qwen3_5TextRotaryEmbedding,
    )
    from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

    guard = init_guarded_cuda(free_threshold_mib=999999 if force_streaming else 2800, verbose=True)
    dev = torch.device("cuda:0")
    snapshot_dir, cfg, idx = _load_qwen35_index_and_config()
    text_cfg = Qwen3_5TextConfig(**cfg["text_config"])
    text_cfg._attn_implementation = "sdpa"
    n_layers = text_cfg.num_hidden_layers

    tok = AutoTokenizer.from_pretrained(snapshot_dir, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    # 1. Evaluacion por capas en un motor de streaming limpio (para VIDA, RTN o Referencia BF16)
    def run_streamed_forward(source_kind: str, input_ids_list: list[torch.Tensor], src_dir: Optional[str] = None) -> dict:
        """
        Ejecuta forward completo capa-a-capa sin mantener mas de 1-2 capas en GPU (o todas si resident_full).
        De esta manera NUNCA supera 730 MiB VRAM ni 3.5 GB RAM incluso en la referencia BF16!
        """
        torch.cuda.reset_peak_memory_stats(dev)
        rotary = Qwen3_5TextRotaryEmbedding(text_cfg).to(dev)

        # Cargar embed_tokens & norm
        if source_kind == "ref":
            wm = idx["weight_map"]
            shard_handles = {fn: safe_open(os.path.join(snapshot_dir, fn), framework="pt", device="cpu") for fn in set(wm.values())}
            embed_w_cpu = shard_handles[wm["model.language_model.embed_tokens.weight"]].get_tensor("model.language_model.embed_tokens.weight")
            norm_w_cpu = shard_handles[wm["model.language_model.norm.weight"]].get_tensor("model.language_model.norm.weight")
            final_norm = Qwen3_5RMSNorm(text_cfg.hidden_size, eps=text_cfg.rms_norm_eps).to(dev)
            final_norm.weight.data.copy_(norm_w_cpu.to(torch.float32))
        else:
            emb_dict = torch.load(os.path.join(src_dir, "embed_and_norm.pt"), map_location="cpu", weights_only=False)
            embed_mod = emb_dict["model.language_model.embed_tokens.weight"]
            norm_item = emb_dict["model.language_model.norm.weight"]
            final_norm = Qwen3_5RMSNorm(text_cfg.hidden_size, eps=text_cfg.rms_norm_eps).to(dev)
            final_norm.weight.data.copy_(norm_item["tensor"].to(torch.float32))

        # Procesamos prompt por prompt para medir logits + NLL (perplejidad) + tiempos exactos
        all_logits = []
        all_nll = []
        layer_times_ms = []
        h2d_times_ms = []
        stream_h2d = torch.cuda.Stream(device=dev)

        # Pre-cargar modelos comprimidos en CPU (o GPU si resident_full)
        is_resident = (guard["mode"] == "resident_full" and source_kind != "ref")
        resident_layers = {}
        cpu_layers = {}
        if source_kind != "ref":
            for lid in range(n_layers):
                ld = torch.load(os.path.join(src_dir, f"layer_{lid:02d}.pt"), map_location="cpu", weights_only=False)
                if is_resident:
                    dl = Qwen3_5DecoderLayer(text_cfg, lid)
                    _load_layer_dict_to_gpu(dl, ld, dev)
                    dl.eval()
                    resident_layers[lid] = dl
                    del ld
                else:
                    # Pinning selectivo capa-a-capa mientras haya >2.5 GiB RAM libre en el sistema
                    if (psutil.virtual_memory().available / (1024 ** 3)) > 2.5:
                        for fk, item in ld.items():
                            for mk, mv in item.items():
                                if isinstance(mv, torch.Tensor):
                                    item[mk] = mv.pin_memory()
                    cpu_layers[lid] = ld

        # Ejecutar todos los prompts juntos por capa para amortizar streaming de capas (o batch 1 por prompt)
        # Evaluar capa por capa manteniendo estados ocultos de los prompts en GPU (~2 MB)
        hidden_states_list = []
        pos_ids_list = []
        pos_emb_list = []
        masks_list = []

        for ids in input_ids_list:
            ids_cpu = ids.cpu()
            if source_kind == "ref":
                emb = F.embedding(ids_cpu, embed_w_cpu).to(device=dev, dtype=torch.float16)
            else:
                if embed_mod["format"] == "vida":
                    emb = vida_dequant_rows_cpu(embed_mod, ids_cpu, out_dtype=torch.float16).to(dev)
                else:
                    # RTN row lookup
                    M_e, K_e = embed_mod["M_pad"], embed_mod["K_pad"]
                    flat = ids_cpu.reshape(-1).to(torch.int64)
                    uniq, inv = torch.unique(flat, return_inverse=True)
                    q = unpack_int3_gpu(embed_mod["packed_int3"][uniq], uniq.numel(), K_e)
                    c = (2.0 * q.to(torch.float32) - 7.0).view(-1, 64)
                    sc = embed_mod["scales"].view(M_e, -1)[uniq].to(torch.float32).view(-1, 1)
                    emb = (c * sc).view(uniq.numel(), K_e)[:, : embed_mod["K_orig"]][inv].view(*ids_cpu.shape, -1).to(device=dev, dtype=torch.float16)

            seq_len = emb.shape[1]
            p_ids = torch.arange(seq_len, device=dev).view(1, 1, -1).expand(4, 1, -1)
            mask_kw = {
                "config": text_cfg,
                "inputs_embeds": emb,
                "attention_mask": None,
                "cache": None,
                "position_ids": p_ids[0],
            }
            c_masks = {
                "full_attention": create_causal_mask(**mask_kw),
                "linear_attention": create_recurrent_attention_mask(**mask_kw),
            }
            p_emb = rotary(emb, p_ids[1:])
            hidden_states_list.append(emb)
            pos_ids_list.append(p_ids[0])
            pos_emb_list.append(p_emb)
            masks_list.append(c_masks)

        # Ejecutar 32 capas en secuencia con capa meta (0 RAM extra) y prefetch async cuda.Stream
        for lid in range(n_layers):
            t_layer_0 = time.perf_counter()
            if is_resident:
                layer_mod = resident_layers[lid]
                h2d_ms = 0.0
            else:
                with torch.device("meta"):
                    layer_mod = Qwen3_5DecoderLayer(text_cfg, lid)
                t_h0 = time.perf_counter()
                if source_kind == "ref":
                    prefix = f"model.language_model.layers.{lid}."
                    ld_ref = {}
                    for k, shard_fn in wm.items():
                        if k.startswith(prefix):
                            rel = "model.layers." + k[len("model.language_model.layers."):]
                            ten = shard_handles[shard_fn].get_tensor(k)
                            dt = torch.float32 if ("A_log" in k or "dt_bias" in k) else torch.float16
                            ld_ref[rel] = ten.to(device=dev, dtype=dt)
                    sub_sd = {k[len(f"model.layers.{lid}."):]: v for k, v in ld_ref.items()}
                    layer_mod.load_state_dict(sub_sd, strict=True, assign=True)
                    del ld_ref, sub_sd
                else:
                    _load_layer_dict_to_gpu(layer_mod, cpu_layers[lid], dev, stream=stream_h2d)
                    stream_h2d.synchronize()
                h2d_ms = (time.perf_counter() - t_h0) * 1000.0
                h2d_times_ms.append(h2d_ms)

            layer_mod.eval()
            b_type = text_cfg.layer_types[lid]
            with torch.no_grad():
                for pi in range(len(hidden_states_list)):
                    # En ref BF16 -> FP16 algunas operaciones de GatedDeltaNet esperan mismo dtype o float32
                    hidden_states_list[pi] = layer_mod(
                        hidden_states_list[pi],
                        position_embeddings=pos_emb_list[pi],
                        attention_mask=masks_list[pi][b_type],
                        position_ids=pos_ids_list[pi],
                        cache=None,
                        use_cache=False,
                    )
            torch.cuda.synchronize()
            layer_times_ms.append((time.perf_counter() - t_layer_0) * 1000.0)
            if not is_resident:
                _release_layer_vram(layer_mod)
                del layer_mod
                torch.cuda.empty_cache()

        # Norm final + lm_head chunked en GPU (para mantenerse estrictamente <= 730 MiB VRAM)
        with torch.no_grad():
            for pi, ids in enumerate(input_ids_list):
                h_final = final_norm(hidden_states_list[pi]).to(torch.float32)  # [1, T, 2560]
                T_seq = h_final.shape[1]
                V_vocab = text_cfg.vocab_size
                logits_chunks = []
                vocab_chunk = 16384
                for v0 in range(0, V_vocab, vocab_chunk):
                    v1 = min(V_vocab, v0 + vocab_chunk)
                    m_sub = v1 - v0
                    if source_kind == "ref":
                        w_sub = embed_w_cpu[v0:v1].to(device=dev, dtype=torch.float32)
                    elif embed_mod["format"] == "vida":
                        K_e = embed_mod["K_pad"]
                        bytes_per_rp = (K_e // embed_mod["tile_cols"]) // 8
                        sub_mod = {
                            "packed_int3": embed_mod["packed_int3"][v0:v1].to(dev),
                            "bitmap": embed_mod["bitmap"][(v0 // 2) * bytes_per_rp : (v1 // 2) * bytes_per_rp].to(dev),
                            "scales_lo": embed_mod["scales_lo"][v0 // 2 : v1 // 2].to(dev),
                            "scales_hi": embed_mod["scales_hi"][v0 // 2 : v1 // 2].to(dev),
                            "U": None,
                            "V": None,
                            "M_orig": m_sub,
                            "K_orig": embed_mod["K_orig"],
                            "M_pad": m_sub,
                            "K_pad": K_e,
                            "group_cols": embed_mod["group_cols"],
                            "tile_cols": embed_mod["tile_cols"],
                        }
                        if _CUBIN_RT.ensure_loaded():
                            w_sub = _CUBIN_RT.unpack_to_half(sub_mod).to(torch.float32)
                        else:
                            w_sub = vida_dequant_gpu(sub_mod, out_dtype=torch.float32, include_lora=False)
                        del sub_mod
                    else:
                        K_e = embed_mod["K_pad"]
                        sub_rtn = {
                            "packed_int3": embed_mod["packed_int3"][v0:v1].to(dev),
                            "scales": embed_mod["scales"].view(embed_mod["M_pad"], -1)[v0:v1].reshape(-1).to(dev),
                            "M_orig": m_sub,
                            "K_orig": embed_mod["K_orig"],
                            "M_pad": m_sub,
                            "K_pad": K_e,
                            "group_size": embed_mod["group_size"],
                        }
                        w_sub = rtn_dequant_gpu(sub_rtn, out_dtype=torch.float32)
                        del sub_rtn
                    logits_sub = F.linear(h_final, w_sub)  # [1, T, m_sub]
                    logits_chunks.append(logits_sub.cpu())
                    del w_sub, logits_sub
                    torch.cuda.empty_cache()

                logits = torch.cat(logits_chunks, dim=-1).squeeze(0)  # [T, V] en CPU
                all_logits.append(logits[-1].clone())  # logits del ultimo token para KL / top-k

                # Perplejidad / NLL sobre los tokens del prompt
                if T_seq > 1:
                    shift_logits = logits[:-1, :]
                    shift_labels = ids.squeeze(0)[1:].cpu()
                    nll = float(F.cross_entropy(shift_logits, shift_labels, reduction="mean").item())
                    all_nll.append(nll)

        peak_vram = vram_snapshot()
        if source_kind == "ref":
            shard_handles.clear()
        del cpu_layers, resident_layers, final_norm, rotary
        gc.collect()
        torch.cuda.empty_cache()

        return {
            "last_logits": all_logits,
            "mean_nll": float(np.mean(all_nll)) if all_nll else 0.0,
            "perplexity": float(math.exp(np.mean(all_nll))) if all_nll else 0.0,
            "avg_layer_ms": round(float(np.mean(layer_times_ms)), 2),
            "total_forward_ms": round(float(np.sum(layer_times_ms)), 2),
            "avg_h2d_ms": round(float(np.mean(h2d_times_ms)), 2) if h2d_times_ms else 0.0,
            "peak_vram": peak_vram,
            "mode": "resident_full" if is_resident else guard["mode"],
        }

    # Tokenizar prompts
    input_ids_list = []
    total_prompt_tokens = 0
    for p in prompts:
        ids = tok(p, return_tensors="pt").input_ids
        input_ids_list.append(ids)
        total_prompt_tokens += ids.shape[1]

    print(f"[EVAL] Evaluando {len(prompts)} prompts ({total_prompt_tokens} tokens totales)...")
    vida_dir = os.path.join(compressed_dir, "vida")
    rtn_dir = os.path.join(compressed_dir, "rtn")

    print("[EVAL] 1/3 Ejecutando VIDA-Turing (32 capas + lm_head en GTX 1650)...")
    res_vida = run_streamed_forward("vida", input_ids_list, src_dir=vida_dir)
    print(f"  VIDA listo: ppl={res_vida['perplexity']:.4f} | avg_layer={res_vida['avg_layer_ms']}ms | peak_vram={res_vida['peak_vram']['torch_max_allocated_mib']} MiB")
    res_rtn = None
    if os.path.exists(rtn_dir):
        print("[EVAL] 2/3 Ejecutando RTN igual/mayor presupuesto (32 capas + lm_head en GTX 1650)...")
        res_rtn = run_streamed_forward("rtn", input_ids_list, src_dir=rtn_dir)
        print(f"  RTN  listo: ppl={res_rtn['perplexity']:.4f} | avg_layer={res_rtn['avg_layer_ms']}ms | peak_vram={res_rtn['peak_vram']['torch_max_allocated_mib']} MiB")
    ref_cache_path = os.path.join(WORKSPACE_DIR, "artifacts", "qwen35_ref_cache.pt")
    res_ref = None
    if eval_ref:
        if os.path.exists(ref_cache_path):
            print("[EVAL] 3/3 Cargando cache de Referencia BF16/FP16:", ref_cache_path)
            res_ref = torch.load(ref_cache_path, map_location="cpu", weights_only=False)
        else:
            print("[EVAL] 3/3 Ejecutando Referencia BF16/FP16 capa-a-capa en GTX 1650...")
            res_ref = run_streamed_forward("ref", input_ids_list)
            torch.save(res_ref, ref_cache_path)
        print(f"  REF  listo: ppl={res_ref['perplexity']:.4f} | avg_layer={res_ref['avg_layer_ms']}ms | peak_vram={res_ref['peak_vram']['torch_max_allocated_mib']} MiB")

    def compare_logits(logits_q: list[torch.Tensor], logits_ref: list[torch.Tensor]) -> dict:
        kls, coss, top1, top5, mses = [], [], [], [], []
        for lq, lr in zip(logits_q, logits_ref):
            p_ref = F.softmax(lr, dim=-1)
            log_p_ref = F.log_softmax(lr, dim=-1)
            log_p_q = F.log_softmax(lq, dim=-1)
            kl = float(torch.sum(p_ref * (log_p_ref - log_p_q)).item())
            kls.append(kl)
            coss.append(float(F.cosine_similarity(lq, lr, dim=0).item()))
            mses.append(float(torch.mean((lq - lr) ** 2).item()))
            top1.append(int(torch.argmax(lq) == torch.argmax(lr)))
            top5_r = set(torch.topk(lr, 5).indices.tolist())
            top5.append(int(int(torch.argmax(lq).item()) in top5_r))
        return {
            "mean_kl": round(float(np.mean(kls)), 5),
            "mean_logit_mse": round(float(np.mean(mses)), 5),
            "mean_logit_cosine": round(float(np.mean(coss)), 6),
            "top1_match_rate": round(float(np.mean(top1)), 4),
            "top1_in_ref_top5_rate": round(float(np.mean(top5)), 4),
        }

    # Medir generacion decode token-a-token en VIDA-Turing usando el MISMO estado guard del proceso
    print(f"[DECODE] Midiendo generacion autoregresiva ({max_new_tokens} tokens, mode={guard['mode']}) en VIDA-Turing sobre GTX 1650...")
    gen_res = benchmark_vida_decode_generation(vida_dir, tok, prompts[0], max_new_tokens=max_new_tokens, guard=guard)

    summary = {
        "prompts_count": len(prompts),
        "total_prompt_tokens": total_prompt_tokens,
        "guard": guard,
        "vida": {
            "perplexity": round(res_vida["perplexity"], 4),
            "mean_nll": round(res_vida["mean_nll"], 5),
            "avg_layer_ms": res_vida["avg_layer_ms"],
            "avg_h2d_ms": res_vida["avg_h2d_ms"],
            "total_prefill_ms": res_vida["total_forward_ms"],
            "peak_vram": res_vida["peak_vram"],
            "vs_ref": compare_logits(res_vida["last_logits"], res_ref["last_logits"]) if res_ref else None,
        },
        "rtn_equal_budget": {
            "perplexity": round(res_rtn["perplexity"], 4),
            "mean_nll": round(res_rtn["mean_nll"], 5),
            "avg_layer_ms": res_rtn["avg_layer_ms"],
            "avg_h2d_ms": res_rtn["avg_h2d_ms"],
            "total_prefill_ms": res_rtn["total_forward_ms"],
            "peak_vram": res_rtn["peak_vram"],
            "vs_ref": compare_logits(res_rtn["last_logits"], res_ref["last_logits"]) if res_ref else None,
        } if res_rtn else None,
        "reference_bf16": {
            "perplexity": round(res_ref["perplexity"], 4),
            "mean_nll": round(res_ref["mean_nll"], 5),
            "avg_layer_ms": res_ref["avg_layer_ms"],
            "peak_vram": res_ref["peak_vram"],
        } if res_ref else None,
        "vida_generation": gen_res,
    }
    return summary


def benchmark_vida_decode_generation(
    vida_dir: str,
    tok,
    prompt: str,
    max_new_tokens: int = 24,
    guard: Optional[dict] = None,
) -> dict:
    """
    Mide tokens/s reales en generacion autoregresiva con cache hibrida GatedDeltaNet + KV.
    - En modo streaming_guarded (VRAM <= 730 MiB) transmite las 32 capas por PCIe.
    - En modo resident_full (memory.free >= 2800 MiB) las 32 capas + embed/lm_head (~1.58 GiB)
      residen 100% en VRAM con 0 transferencia PCIe por token usando kernels/vida_turing_sm75.cubin.
    """
    from transformers import Qwen3_5TextConfig
    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5DecoderLayer,
        Qwen3_5RMSNorm,
        Qwen3_5TextRotaryEmbedding,
    )
    from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

    if guard is None:
        guard = init_guarded_cuda(verbose=True)
    dev = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats(dev)
    _, cfg, _ = _load_qwen35_index_and_config()
    text_cfg = Qwen3_5TextConfig(**cfg["text_config"])
    text_cfg._attn_implementation = "sdpa"
    n_layers = text_cfg.num_hidden_layers

    emb_dict = torch.load(os.path.join(vida_dir, "embed_and_norm.pt"), map_location="cpu", weights_only=False)
    embed_mod = emb_dict["model.language_model.embed_tokens.weight"]
    norm_item = emb_dict["model.language_model.norm.weight"]
    final_norm = Qwen3_5RMSNorm(text_cfg.hidden_size, eps=text_cfg.rms_norm_eps).to(dev)
    final_norm.weight.data.copy_(norm_item["tensor"].to(torch.float32))
    rotary = Qwen3_5TextRotaryEmbedding(text_cfg).to(dev)

    is_resident = (guard["mode"] == "resident_full")
    embed_mod_gpu = None
    if is_resident:
        embed_mod_gpu = {
            k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in embed_mod.items()
        }

    layers_cache = {}
    for lid in range(n_layers):
        ld = torch.load(os.path.join(vida_dir, f"layer_{lid:02d}.pt"), map_location="cpu", weights_only=False)
        if is_resident:
            with torch.device("meta"):
                dl = Qwen3_5DecoderLayer(text_cfg, lid)
            _load_layer_dict_to_gpu(dl, ld, dev)
            dl.eval()
            layers_cache[lid] = dl
            del ld
        else:
            if (psutil.virtual_memory().available / (1024 ** 3)) > 2.5:
                for fk, item in ld.items():
                    for mk, mv in item.items():
                        if isinstance(mv, torch.Tensor):
                            item[mk] = mv.pin_memory()
            layers_cache[lid] = ld

    cache = DynamicCache(config=text_cfg)
    stream_h2d = torch.cuda.Stream(device=dev)

    input_ids = tok(prompt, return_tensors="pt").input_ids
    generated = input_ids.clone()
    prefill_s = 0.0
    decode_times = []

    def step_tokens(cur_ids: torch.Tensor, past_len: int) -> int:
        emb = vida_dequant_rows_cpu(embed_mod, cur_ids, out_dtype=torch.float16).to(dev)
        seq_len = emb.shape[1]
        p_ids = (torch.arange(seq_len, device=dev) + past_len).view(1, 1, -1).expand(4, 1, -1)
        mask_kw = {
            "config": text_cfg,
            "inputs_embeds": emb,
            "attention_mask": None,
            "cache": cache,
            "position_ids": p_ids[0],
        }
        c_masks = {
            "full_attention": create_causal_mask(**mask_kw),
            "linear_attention": create_recurrent_attention_mask(**mask_kw),
        }
        p_emb = rotary(emb, p_ids[1:])
        h = emb
        with torch.no_grad():
            for lid in range(n_layers):
                if is_resident:
                    layer_mod = layers_cache[lid]
                else:
                    with torch.device("meta"):
                        layer_mod = Qwen3_5DecoderLayer(text_cfg, lid)
                    _load_layer_dict_to_gpu(layer_mod, layers_cache[lid], dev, stream=stream_h2d)
                    stream_h2d.synchronize()
                    layer_mod.eval()
                h = layer_mod(
                    h,
                    position_embeddings=p_emb,
                    attention_mask=c_masks[text_cfg.layer_types[lid]],
                    position_ids=p_ids[0],
                    cache=cache,
                    use_cache=True,
                )
                if not is_resident:
                    _release_layer_vram(layer_mod)
                    del layer_mod
                    torch.cuda.empty_cache()

            h_last_16 = final_norm(h[:, -1:, :]).to(torch.float16).reshape(1, -1)
            cubin_ok = _CUBIN_RT.ensure_loaded()
            if is_resident and embed_mod_gpu is not None and cubin_ok:
                # 1 sola llamada de kernel cubin sm_75 sobre los 248,320 tokens residentes en VRAM!
                lg = _CUBIN_RT.gemv_half2(embed_mod_gpu, h_last_16).view(-1)
                best_tok = int(torch.argmax(lg).item())
                del lg
            else:
                best_val = -1e30
                best_tok = 0
                vocab_chunk = 32768
                K_e = embed_mod["K_pad"]
                bytes_per_rp = (K_e // embed_mod["tile_cols"]) // 8
                for v0 in range(0, text_cfg.vocab_size, vocab_chunk):
                    v1 = min(text_cfg.vocab_size, v0 + vocab_chunk)
                    m_sub = v1 - v0
                    sub_mod = {
                        "packed_int3": embed_mod["packed_int3"][v0:v1].to(dev),
                        "bitmap": embed_mod["bitmap"][(v0 // 2) * bytes_per_rp : (v1 // 2) * bytes_per_rp].to(dev),
                        "scales_lo": embed_mod["scales_lo"][v0 // 2 : v1 // 2].to(dev),
                        "scales_hi": embed_mod["scales_hi"][v0 // 2 : v1 // 2].to(dev),
                        "U": None,
                        "V": None,
                        "M_orig": m_sub,
                        "K_orig": embed_mod["K_orig"],
                        "M_pad": m_sub,
                        "K_pad": K_e,
                        "group_cols": embed_mod["group_cols"],
                        "tile_cols": embed_mod["tile_cols"],
                    }
                    if cubin_ok:
                        lg = _CUBIN_RT.gemv_half2(sub_mod, h_last_16).view(-1)
                    else:
                        w_sub = vida_dequant_gpu(sub_mod, out_dtype=torch.float16, include_lora=False)
                        lg = F.linear(h_last_16, w_sub).view(-1)
                        del w_sub
                    val, idx_sub = torch.max(lg, dim=0)
                    if float(val.item()) > best_val:
                        best_val = float(val.item())
                        best_tok = v0 + int(idx_sub.item())
                    del sub_mod, lg
                    torch.cuda.empty_cache()
        return best_tok

    # Prefill
    t0 = time.perf_counter()
    next_tok = step_tokens(generated, 0)
    torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t0
    generated = torch.cat([generated, torch.tensor([[next_tok]], dtype=torch.long)], dim=1)

    # Decode
    for step_i in range(max_new_tokens - 1):
        t0 = time.perf_counter()
        next_tok = step_tokens(generated[:, -1:], generated.shape[1] - 1)
        torch.cuda.synchronize()
        decode_times.append(time.perf_counter() - t0)
        generated = torch.cat([generated, torch.tensor([[next_tok]], dtype=torch.long)], dim=1)
        if next_tok == tok.eos_token_id:
            break

    text_out = tok.decode(generated[0], skip_special_tokens=True)
    mean_dec_s = float(np.mean(decode_times)) if decode_times else prefill_s
    tok_s = 1.0 / mean_dec_s if mean_dec_s > 0 else 0.0
    vs = vram_snapshot()

    del layers_cache, cache, final_norm, rotary
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "mode": guard["mode"],
        "prompt": prompt,
        "generated_text": text_out,
        "prompt_tokens": int(input_ids.shape[1]),
        "generated_tokens": int(generated.shape[1] - input_ids.shape[1]),
        "prefill_ms": round(prefill_s * 1000.0, 2),
        "decode_ms_per_token": round(mean_dec_s * 1000.0, 2),
        "decode_tokens_per_sec": round(tok_s, 4),
        "peak_vram": vs,
    }


def benchmark_layers_equal_budget() -> dict:
    """
    Comparativa estricta capa-a-capa (atencion lineal, atencion completa, MLP) en Qwen/Qwen3.5-4B
    entre VIDA-Turing (~3.24 bpw) y RTN uniforme por grupos (g=64 = 3.250 bpw, g=128 = 3.125 bpw).
    """
    guard = init_guarded_cuda(verbose=True)
    dev = torch.device("cuda:0")
    snapshot_dir, cfg, idx = _load_qwen35_index_and_config()
    wm = idx["weight_map"]
    shard_handles = {fn: safe_open(os.path.join(snapshot_dir, fn), framework="pt", device="cpu") for fn in set(wm.values())}

    sample_keys = [
        ("L0_linear_in_proj_qkv", "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"),
        ("L0_linear_out_proj", "model.language_model.layers.0.linear_attn.out_proj.weight"),
        ("L0_mlp_gate_proj", "model.language_model.layers.0.mlp.gate_proj.weight"),
        ("L0_mlp_down_proj", "model.language_model.layers.0.mlp.down_proj.weight"),
        ("L3_full_attn_q_proj", "model.language_model.layers.3.self_attn.q_proj.weight"),
        ("L3_full_attn_o_proj", "model.language_model.layers.3.self_attn.o_proj.weight"),
        ("L31_mlp_up_proj", "model.language_model.layers.31.mlp.up_proj.weight"),
    ]

    rows = []
    for label, key in sample_keys:
        W_cpu = shard_handles[wm[key]].get_tensor(key)
        W_gpu = W_cpu.to(device=dev, dtype=torch.float32)
        M, K = W_gpu.shape
        rank = _choose_lora_rank(M, K, target_bpw=3.25)

        torch.manual_seed(42)
        X = torch.randn((16, K), device=dev, dtype=torch.float32)
        Y_ref = X @ W_gpu.t()

        vida_mod = vida_compress_matrix_gpu(W_gpu, group_cols=256, tile_cols=4, max_hi_frac=0.25, lora_rank=rank, n_alt_iters=2)
        W_vida = vida_dequant_gpu(vida_mod, out_dtype=torch.float32)
        w_mse_v = float(torch.mean((W_gpu - W_vida) ** 2).item())
        Y_vida = X @ W_vida.t()
        y_mse_v = float(torch.mean((Y_ref - Y_vida) ** 2).item())
        cos_v = float(F.cosine_similarity(Y_ref.flatten(), Y_vida.flatten(), dim=0).item())
        del W_vida, Y_vida
        torch.cuda.empty_cache()

        W_rtn64, b_rtn64, bpw_rtn64 = rtn_compress_equal_bytes_gpu(W_gpu, group_size=64)
        w_mse_64 = float(torch.mean((W_gpu - W_rtn64) ** 2).item())
        Y_rtn64 = X @ W_rtn64.t()
        y_mse_64 = float(torch.mean((Y_ref - Y_rtn64) ** 2).item())
        cos_64 = float(F.cosine_similarity(Y_ref.flatten(), Y_rtn64.flatten(), dim=0).item())
        del W_rtn64, Y_rtn64
        torch.cuda.empty_cache()

        W_rtn128, b_rtn128, bpw_rtn128 = rtn_compress_equal_bytes_gpu(W_gpu, group_size=128)
        Y_rtn128 = X @ W_rtn128.t()
        y_mse_128 = float(torch.mean((Y_ref - Y_rtn128) ** 2).item())
        del W_rtn128, Y_rtn128
        torch.cuda.empty_cache()

        row = {
            "label": label,
            "shape": [M, K],
            "vida_bpw": round(vida_mod["bpw"], 4),
            "vida_bytes": vida_mod["total_bytes"],
            "vida_rank": rank,
            "rtn_g64_bpw": round(bpw_rtn64, 4),
            "rtn_g64_bytes": b_rtn64,
            "rtn_g128_bpw": round(bpw_rtn128, 4),
            "weight_mse_vida": w_mse_v,
            "weight_mse_rtn64": w_mse_64,
            "func_mse_vida": y_mse_v,
            "func_mse_rtn64": y_mse_64,
            "func_mse_rtn128": y_mse_128,
            "func_gain_vs_rtn64_x": round(y_mse_64 / max(y_mse_v, 1e-12), 3),
            "func_gain_vs_rtn128_x": round(y_mse_128 / max(y_mse_v, 1e-12), 3),
            "cosine_vida": round(cos_v, 6),
            "cosine_rtn64": round(cos_64, 6),
        }
        rows.append(row)
        print(
            f"[LayerCmp] {label} {M}x{K}: VIDA {row['vida_bpw']} bpw (r={rank}) vs RTN64 {row['rtn_g64_bpw']} bpw -> "
            f"FuncMSE gain={row['func_gain_vs_rtn64_x']}x | cos={row['cosine_vida']} vs {row['cosine_rtn64']}"
        )
        del W_cpu, W_gpu, vida_mod, X, Y_ref
        torch.cuda.empty_cache()

    shard_handles.clear()
    return {"guard": guard, "vram_after": vram_snapshot(), "layers": rows}


def main():
    parser = argparse.ArgumentParser(description="Motor VIDA-Turing para GTX 1650 sm_75")
    parser.add_argument("action", choices=["verify-abi", "bench-layers", "compress-qwen35", "eval-qwen35", "all"])
    parser.add_argument("--out-dir", default=os.path.join(WORKSPACE_DIR, "compressed_qwen35_4b"))
    parser.add_argument("--target-bpw", type=float, default=3.25)
    parser.add_argument("--no-ref", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Reutiliza manifiesto VIDA existente si ya fue comprimido")
    parser.add_argument("--force-streaming", action="store_true", help="Fuerza modo streaming_guarded (<=730 MiB) incluso con VRAM libre")
    parser.add_argument("--max-new-tokens", type=int, default=24)
    args = parser.parse_args()

    prompts = [
        "Explain briefly why Turing sm_75 supports INT8 dp4a and FP16 but lacks native BF16 tensor cores.",
        "En ingenieria de sistemas GPU, la diferencia entre ancho de banda de memoria y capacidad de computo consiste en",
        "Write a concise Python function using PyTorch to compute cosine similarity between two tensors:",
        "The capital of France is Paris, and the main physical bottleneck when streaming 4B LLM weights over PCIe Gen3 is",
    ]

    if args.action == "verify-abi":
        print(json.dumps(verify_abi_parity(), indent=2))
    elif args.action == "bench-layers":
        res = benchmark_layers_equal_budget()
        out_p = os.path.join(WORKSPACE_DIR, "artifacts", "qwen35_layer_comparison.json")
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print("Saved:", out_p)
    elif args.action == "compress-qwen35":
        vida_man = os.path.join(args.out_dir, "vida", "manifest.json")
        if args.resume and os.path.exists(vida_man):
            with open(vida_man, "r", encoding="utf-8") as f:
                res_v = json.load(f)
            print("[RESUME] Reutilizando VIDA ya comprimido:", vida_man)
        else:
            res_v = compress_qwen35_4b(os.path.join(args.out_dir, "vida"), target_bpw=args.target_bpw, compress_vision=True, mode="vida")
        res_r = compress_qwen35_4b(os.path.join(args.out_dir, "rtn"), target_bpw=args.target_bpw, compress_vision=False, mode="rtn")
        print("VIDA summary:", json.dumps({k: res_v[k] for k in ("text_bpw", "text_gib", "text_plus_vision_bpw", "text_plus_vision_gib", "peak_rss_mib", "elapsed_s")}, indent=2))
        print("RTN summary:", json.dumps({k: res_r[k] for k in ("text_bpw", "text_gib", "peak_rss_mib", "elapsed_s")}, indent=2))
    elif args.action == "eval-qwen35":
        res = evaluate_qwen35_4b(
            args.out_dir,
            prompts=prompts,
            eval_ref=not args.no_ref,
            max_new_tokens=args.max_new_tokens,
            force_streaming=args.force_streaming,
        )
        suffix = "streaming" if args.force_streaming else "resident"
        out_p = os.path.join(WORKSPACE_DIR, "artifacts", f"qwen35_eval_{suffix}.json")
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print("Saved:", out_p)
        print(json.dumps(res, indent=2))
    elif args.action == "all":
        abi = verify_abi_parity()
        layers = benchmark_layers_equal_budget()
        res_v = compress_qwen35_4b(os.path.join(args.out_dir, "vida"), target_bpw=args.target_bpw, compress_vision=True, mode="vida")
        res_r = compress_qwen35_4b(os.path.join(args.out_dir, "rtn"), target_bpw=args.target_bpw, compress_vision=False, mode="rtn")
        ev = evaluate_qwen35_4b(args.out_dir, prompts=prompts, eval_ref=not args.no_ref, max_new_tokens=12)
        out_p = os.path.join(WORKSPACE_DIR, "artifacts", "qwen35_full_results.json")
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump({"abi": abi, "layers": layers, "compress_vida": res_v, "compress_rtn": res_r, "eval": ev}, f, indent=2)
        print("Saved:", out_p)


if __name__ == "__main__":
    main()
