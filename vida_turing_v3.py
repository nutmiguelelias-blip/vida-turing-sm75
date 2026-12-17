"""
vida_turing_v3.py - Motor VIDA-Turing v3 (arquitectura E2b ganadora de Protocolo Fe)
para NVIDIA GeForce GTX 1650 (TU117, sm_75, 4096 MiB VRAM, 50 W TGP).

Combina:
  - Rotacion ortogonal FWHT_256 en registros + warp shuffles (fwht_256_sm75, 0 shared mem, 0 spills)
  - Cuantizacion de fila unica desacoplada 1x256, tiles 1x16 con selector fijo 2-bit,
    4 escalas geometricas/Bose calibradas (16 escaleras globales) y codebook LloydMax_Gauss 8 niveles
    (vida_e2b_gemv_v3_sm75 + vida_e2b_unpack_to_half_sm75, 3.203125 bpw/grupo, 0 spills)
  - embed_tokens / lm_head en INT4 impar 4.25 bpw (vida_int4_gemv_v2_sm75, 109.13 GB/s)
  - RMSNorm, SiLU*up, conv1d_update y GatedDeltaNet fusionados en CUDA sm_75 (de vida_turing_v2)

Acciones CLI:
  - bench-layers-v3 : Compara E2b (r=0 y r=4) vs VIDA v1 y RTN g=64 en las 7 capas reales de Qwen3.5-4B.
  - compress-qwen35 : Comprime las 32 capas de Qwen/Qwen3.5-4B a compressed_qwen35_4b/vida_v3/ (bajo cap 0.18).
  - verify-parity   : Verifica paridad numerica (prefill + 5 pasos decode) entre PyTorch FP32 y kernels v3.
  - eval-v3         : Evalua 32 capas completas (perplejidad, KL, logit MSE, coseno, Top-1/Top-5 vs BF16)
                      + generacion autoregresiva (resident_full si >=2800 MiB libres, o streaming_guarded <=730 MiB).
  - bench-speed-v3  : Mide velocidad directa capa real L0 + L3 + lm_head (v3 vs v2 vs v1) en GTX 1650.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import os
import time
from typing import Optional

import numpy as np
import psutil

from gpu_guard import (
    WORKSPACE_DIR,
    configure_workspace_env,
    init_guarded_cuda,
    vram_snapshot,
)

configure_workspace_env()

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from vida_turing_1650 import (
    _choose_lora_rank,
    _load_qwen35_index_and_config,
    _map_key_to_causallm,
    _randomized_svd_fp16,
    _set_submodule_attr,
    pack_int3_gpu,
    rtn_compress_equal_bytes_gpu,
    vida_compress_matrix_gpu,
    vida_dequant_gpu,
)
from vida_turing_v2 import (
    FastInt4LmHead,
    FastQwen35GatedDeltaNet,
    FastQwen35MLP,
    FastQwen35RMSNorm,
    int4_dequant_gpu,
    int4_dequant_rows,
)


# =============================================================================
# 1. Constantes exactas de E2b (identicas bit a bit a kernels/vida_turing_v3_sm75.cu)
# =============================================================================

LLOYD8_VALS = [
    -7.0,
    -4.37109375,
    -2.458984375,
    -0.79736328125,
    0.79736328125,
    2.458984375,
    4.37109375,
    7.0,
]
LLOYD8_MIDS = [0.5 * (LLOYD8_VALS[i] + LLOYD8_VALS[i + 1]) for i in range(7)]


def _build_ladders_np() -> np.ndarray:
    ladders = []
    for g in np.linspace(0.58, 0.88, 12):
        ladders.append(np.array([1.0, g, g * g, g * g * g], dtype=np.float16).astype(np.float32))
    for a in (0.45, 0.60, 0.80, 1.00):
        ladders.append(np.array([1.0, 2.0 ** (-a), 3.0 ** (-a), 4.0 ** (-a)], dtype=np.float16).astype(np.float32))
    return np.stack(ladders, axis=0)


E2B_LADDERS_NP = _build_ladders_np()  # [16, 4] float32 (exact FP16 values)

_H256_CACHE: dict[torch.device, torch.Tensor] = {}
_LLOYD_CACHE: dict[torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def get_h256_gpu(dev: torch.device) -> torch.Tensor:
    if dev not in _H256_CACHE:
        H = np.array([[1.0]], dtype=np.float32)
        for _ in range(8):
            H = np.block([[H, H], [H, -H]])
        _H256_CACHE[dev] = torch.from_numpy((H / 16.0).astype(np.float32)).to(dev)
    return _H256_CACHE[dev]


def get_e2b_tables_gpu(dev: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if dev not in _LLOYD_CACHE:
        vals = torch.tensor(LLOYD8_VALS, device=dev, dtype=torch.float32)
        mids = torch.tensor(LLOYD8_MIDS, device=dev, dtype=torch.float32)
        lads = torch.from_numpy(E2B_LADDERS_NP).to(dev)
        _LLOYD_CACHE[dev] = (vals, mids, lads)
    return _LLOYD_CACHE[dev]


def fwht_256_tensor_gpu(X: torch.Tensor) -> torch.Tensor:
    """Transformada ortogonal exacta por bloques H_256 sobre la ultima dimension (K % 256 == 0)."""
    orig_shape = X.shape
    K = orig_shape[-1]
    assert K % 256 == 0
    H = get_h256_gpu(X.device)
    out = torch.matmul(X.to(torch.float32).reshape(-1, K // 256, 256), H)
    return out.reshape(orig_shape).to(X.dtype)


# =============================================================================
# 2. Compresor y dequantizador E2b en GPU (1x256, 1x16 tiles, 4 escalas, LloydMax_Gauss)
# =============================================================================


def _e2b_quant_core_gpu(
    W_rot: torch.Tensor,
    alphas: tuple[float, ...] = (1.00, 0.91, 0.83),
    need_w_hat: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """
    Cuantiza matriz ya rotada W_rot [M, K] (K % 256 == 0) en formato E2b por bloques de filas (chunk_rows=512)
    para mantener el pico VRAM < 200 MiB bajo el tope 0.18.
    """
    M, K = W_rot.shape
    assert K % 256 == 0
    dev = W_rot.device
    n_grp = K // 256

    vals, mids, lads = get_e2b_tables_gpu(dev)  # [8], [7], [16, 4]
    shifts_sel = torch.arange(0, 32, 2, device=dev, dtype=torch.int64).view(1, 1, 16)

    q_final = torch.empty((M, K), device=dev, dtype=torch.uint8)
    w_hat_final = torch.empty((M, K), device=dev, dtype=torch.float32) if need_w_hat else None
    tile_sel_all = torch.empty((M, n_grp), device=dev, dtype=torch.int32)
    scales_s1_all = torch.empty((M, n_grp), device=dev, dtype=torch.float16)
    lidx_all = torch.empty((M, n_grp), device=dev, dtype=torch.uint8)

    chunk_rows = 512
    for r0 in range(0, M, chunk_rows):
        r1 = min(M, r0 + chunk_rows)
        mc = r1 - r0
        Wt = W_rot[r0:r1].to(torch.float32).reshape(mc, n_grp, 16, 16)  # [mc, n_grp, 16 tiles, 16 weights]
        max_abs = Wt.abs().amax(dim=(-2, -1)).clamp(min=1e-8)  # [mc, n_grp]

        best_grp_sse = torch.full((mc, n_grp), float("inf"), device=dev, dtype=torch.float32)
        best_s1 = torch.empty((mc, n_grp), device=dev, dtype=torch.float16)
        best_lidx = torch.zeros((mc, n_grp), device=dev, dtype=torch.uint8)
        best_tiers = torch.zeros((mc, n_grp, 16), device=dev, dtype=torch.int64)

        for alpha in alphas:
            s1_fp16 = (max_abs * (alpha / 7.0)).clamp(min=1e-8).to(torch.float16)
            s1_f32 = s1_fp16.to(torch.float32)  # [mc, n_grp]

            # Precalcular SSE para tier 0 (ratio = 1.0) una sola vez por alpha
            inv_s0 = (1.0 / s1_f32.clamp(min=1e-12)).view(mc, n_grp, 1, 1)
            q0 = torch.bucketize(Wt * inv_s0, mids)
            w0 = vals[q0] * s1_f32.view(mc, n_grp, 1, 1)
            sse_t0 = ((Wt - w0) ** 2).sum(dim=-1)  # [mc, n_grp, 16]
            del q0, w0, inv_s0

            for li in range(16):
                # Evaluar los 3 sub-tiers (r1, r2, r3) en un solo batch [3, mc, n_grp, 16, 16] (~28 MiB)
                r_sub = lads[li, 1:].view(3, 1, 1, 1, 1)  # [3, 1, 1, 1, 1]
                sc_sub = s1_f32.view(1, mc, n_grp, 1, 1) * r_sub  # [3, mc, n_grp, 1, 1]
                inv_sc = 1.0 / sc_sub.clamp(min=1e-12)
                q_sub = torch.bucketize(Wt.unsqueeze(0) * inv_sc, mids)
                w_sub = vals[q_sub] * sc_sub
                sse_sub = ((Wt.unsqueeze(0) - w_sub) ** 2).sum(dim=-1)  # [3, mc, n_grp, 16]
                del q_sub, w_sub, sc_sub, inv_sc

                sse4 = torch.cat([sse_t0.unsqueeze(0), sse_sub], dim=0)  # [4, mc, n_grp, 16]
                min_sse, tier_idx = sse4.min(dim=0)  # [mc, n_grp, 16]
                grp_sse = min_sse.sum(dim=-1)  # [mc, n_grp]

                better = grp_sse < best_grp_sse
                best_grp_sse = torch.where(better, grp_sse, best_grp_sse)
                best_s1 = torch.where(better, s1_fp16, best_s1)
                best_lidx = torch.where(better, torch.full_like(best_lidx, li), best_lidx)
                best_tiers = torch.where(better.unsqueeze(-1), tier_idx, best_tiers)
                del sse_sub, sse4, min_sse, tier_idx, grp_sse, better

            del sse_t0, s1_fp16, s1_f32

        # Pasada final exacta con (best_s1, best_lidx, best_tiers)
        ratios = lads[best_lidx.to(torch.int64).unsqueeze(-1), best_tiers]  # [mc, n_grp, 16]
        sc_opt = (best_s1.to(torch.float32).unsqueeze(-1) * ratios).unsqueeze(-1)  # [mc, n_grp, 16, 1]
        q_opt = torch.bucketize(Wt / sc_opt.clamp(min=1e-12), mids)  # [mc, n_grp, 16, 16]
        q_final[r0:r1] = q_opt.reshape(mc, K).to(torch.uint8)
        if need_w_hat:
            w_hat_final[r0:r1] = (vals[q_opt] * sc_opt).reshape(mc, K)

        sel64 = torch.sum(best_tiers << shifts_sel, dim=-1)  # [mc, n_grp] int64 en [0, 2^32-1]
        tile_sel_all[r0:r1] = torch.where(sel64 >= 0x80000000, sel64 - 0x100000000, sel64).to(torch.int32)
        scales_s1_all[r0:r1] = best_s1
        lidx_all[r0:r1] = best_lidx
        del Wt, max_abs, best_grp_sse, best_s1, best_lidx, best_tiers, ratios, sc_opt, q_opt, sel64

    # Empaquetar ladder_idx 4 bits por grupo (nibble bajo = indice par, nibble alto = impar)
    lflat = lidx_all.reshape(-1)
    if lflat.numel() % 2 == 1:
        lflat = torch.cat([lflat, torch.zeros(1, device=dev, dtype=torch.uint8)])
    lidx_packed = (lflat[0::2] | (lflat[1::2] << 4)).contiguous()
    del lidx_all, lflat

    return q_final, tile_sel_all, scales_s1_all, lidx_packed, w_hat_final


def vida_e2b_compress_matrix_gpu(
    W: torch.Tensor,
    lora_rank: int = 0,
    n_alt_iters: int = 2,
    alphas: tuple[float, ...] = (1.00, 0.91, 0.83),
) -> dict:
    """
    Comprime W [M_orig, K_orig] en formato VIDA-Turing v3 E2b:
      W_rot = W @ H_256  ->  E2b(1x256, 1x16 tiles, 4 escalas, LloydMax_Gauss) [+ LoRA FP16 opcional en dominio rotado].
    """
    assert W.ndim == 2
    M_orig, K_orig = W.shape
    K_pad = ((K_orig + 255) // 256) * 256
    dev = W.device

    if K_pad != K_orig:
        Wp = torch.zeros((M_orig, K_pad), device=dev, dtype=torch.float32)
        Wp[:, :K_orig] = W.to(torch.float32)
    else:
        Wp = W.to(torch.float32)

    # Rotacion ortogonal exacta por bloques H_256 (en chunks si es grande para ahorrar VRAM)
    W_rot = torch.empty_like(Wp)
    H = get_h256_gpu(dev)
    for r0 in range(0, M_orig, 1024):
        r1 = min(M_orig, r0 + 1024)
        W_rot[r0:r1] = torch.matmul(Wp[r0:r1].reshape(r1 - r0, K_pad // 256, 256), H).reshape(r1 - r0, K_pad)
    if Wp is not W:
        del Wp

    U, V = None, None
    W_target = W_rot
    n_iters = max(1, n_alt_iters if lora_rank > 0 else 1)

    for it in range(n_iters):
        need_w = (lora_rank > 0)
        q_u8, tile_sel, scales_s1, lidx_packed, W_q = _e2b_quant_core_gpu(
            W_target, alphas=alphas, need_w_hat=need_w
        )
        if W_target is not W_rot:
            del W_target
        if lora_rank > 0:
            W_q.neg_().add_(W_rot)  # W_q = W_rot - W_q (residuo en sitio)
            U, V = _randomized_svd_fp16(W_q, rank=lora_rank, niter=2)
            del W_q
            if it + 1 < n_iters:
                W_target = W_rot - (U.to(torch.float32) @ V.to(torch.float32))
        else:
            break

    del W_rot
    packed_i32 = pack_int3_gpu(q_u8)
    del q_u8

    codes_bytes = packed_i32.numel() * 4
    sel_bytes = tile_sel.numel() * 4
    scales_bytes = scales_s1.numel() * 2 + lidx_packed.numel()
    lora_bytes = ((U.numel() + V.numel()) * 2) if (U is not None and V is not None) else 0
    total_bytes = codes_bytes + sel_bytes + scales_bytes + lora_bytes
    n_params = M_orig * K_orig

    return {
        "format": "vida_e2b",
        "packed_int3": packed_i32,
        "tile_sel": tile_sel,
        "scales_s1": scales_s1,
        "ladder_idx": lidx_packed,
        "U": U,
        "V": V,
        "M_orig": M_orig,
        "K_orig": K_orig,
        "M_pad": M_orig,
        "K_pad": K_pad,
        "lora_rank": lora_rank,
        "codes_bytes": codes_bytes,
        "sel_bytes": sel_bytes,
        "scales_bytes": scales_bytes,
        "lora_bytes": lora_bytes,
        "total_bytes": total_bytes,
        "bpw": (total_bytes * 8.0) / n_params,
    }


def vida_e2b_dequant_rot_gpu(mod: dict, out_dtype: torch.dtype = torch.float32, include_lora: bool = True) -> torch.Tensor:
    """Reconstruye W_rot_hat [M_pad, K_pad] en el dominio rotado H_256 (referencia PyTorch)."""
    from vida_turing_1650 import unpack_int3_gpu

    M, K = mod["M_pad"], mod["K_pad"]
    n_grp = K // 256
    dev = mod["packed_int3"].device
    vals, _, lads = get_e2b_tables_gpu(dev)

    # Desempaquetar ladder_idx [M, n_grp]
    lp = mod["ladder_idx"]
    n_tot = M * n_grp
    l_even = lp & 15
    l_odd = (lp >> 4) & 15
    lidx_all = torch.stack([l_even, l_odd], dim=-1).reshape(-1)[:n_tot].reshape(M, n_grp).to(torch.int64)
    shifts_sel = torch.arange(0, 32, 2, device=dev, dtype=torch.int64).view(1, 1, 16)

    out = torch.empty((M, K), device=dev, dtype=out_dtype)
    row_step = 1024
    for r0 in range(0, M, row_step):
        r1 = min(M, r0 + row_step)
        mc = r1 - r0
        q = unpack_int3_gpu(mod["packed_int3"][r0:r1], mc, K).to(torch.int64)
        sel64 = mod["tile_sel"][r0:r1].to(torch.int64) & 0xFFFFFFFF
        tiers = (sel64.unsqueeze(-1) >> shifts_sel) & 3  # [mc, n_grp, 16]
        ratios = lads[lidx_all[r0:r1].unsqueeze(-1), tiers]  # [mc, n_grp, 16]
        sc = (mod["scales_s1"][r0:r1].to(torch.float32).unsqueeze(-1) * ratios).unsqueeze(-1)
        w_blk = vals[q].reshape(mc, n_grp, 16, 16) * sc
        out[r0:r1] = w_blk.reshape(mc, K).to(out_dtype)
        del q, sel64, tiers, ratios, sc, w_blk

    del lidx_all
    if include_lora and mod["U"] is not None and mod["V"] is not None:
        out.addmm_(mod["U"].to(out_dtype), mod["V"].to(out_dtype))
    return out


# =============================================================================
# 3. Runtime CUDA Driver API para kernels/vida_turing_v3_sm75.cubin
# =============================================================================


class CubinV3Runtime:
    """Cargador y lanzador de bajo overhead para fwht_256_sm75, vida_e2b_gemv_v3_sm75 y vida_e2b_unpack_to_half_sm75."""

    def __init__(self, cubin_path: str):
        self.cubin_path = cubin_path
        self.nvcuda = None
        self.mod = None
        self.fns: dict[str, ctypes.c_void_p] = {}
        self._fw_bufs: dict[tuple[int, int, int], torch.Tensor] = {}

    def ensure_loaded(self) -> bool:
        if self.fns:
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

        fns = {}
        for name in ("fwht_256_sm75", "vida_e2b_gemv_v3_sm75", "vida_e2b_unpack_to_half_sm75"):
            fn = ctypes.c_void_p()
            if nvcuda.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode()) != 0:
                return False
            fns[name] = fn

        self.nvcuda = nvcuda
        self.mod = mod
        self.fns = fns
        return True

    def launch(self, name: str, gx: int, gy: int, gz: int, bx: int, by: int, bz: int, args, stream_ptr: int):
        rc = self.nvcuda.cuLaunchKernel(
            self.fns[name], gx, gy, gz, bx, by, bz, 0, ctypes.c_void_p(stream_ptr), args, None
        )
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel {name} failed rc={rc}")

    def fwht_256(self, x_fp16: torch.Tensor, out_buf: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Aplica fwht_256_sm75 a x_fp16 [N_rows, K] (K % 256 == 0)."""
        N_rows, K = x_fp16.shape
        out = out_buf if out_buf is not None else torch.empty_like(x_fp16)
        p_x = ctypes.c_uint64(x_fp16.data_ptr())
        p_y = ctypes.c_uint64(out.data_ptr())
        c_n = ctypes.c_int(N_rows)
        c_k = ctypes.c_int(K)
        args = (ctypes.c_void_p * 4)(
            ctypes.addressof(p_x), ctypes.addressof(p_y), ctypes.addressof(c_n), ctypes.addressof(c_k)
        )
        gx = ((K // 256) + 3) // 4
        stream_ptr = torch.cuda.current_stream(x_fp16.device).cuda_stream
        self.launch("fwht_256_sm75", gx, N_rows, 1, 128, 1, 1, args, stream_ptr)
        return out

    def unpack_e2b_to_half(self, mod: dict) -> torch.Tensor:
        M, K = mod["M_pad"], mod["K_pad"]
        dev = mod["packed_int3"].device
        w_out = torch.empty((M, K), device=dev, dtype=torch.float16)
        p_w = ctypes.c_uint64(mod["packed_int3"].data_ptr())
        p_s = ctypes.c_uint64(mod["tile_sel"].data_ptr())
        p_s1 = ctypes.c_uint64(mod["scales_s1"].data_ptr())
        p_l = ctypes.c_uint64(mod["ladder_idx"].data_ptr())
        p_o = ctypes.c_uint64(w_out.data_ptr())
        c_M = ctypes.c_int(M)
        c_K = ctypes.c_int(K)
        args = (ctypes.c_void_p * 7)(
            ctypes.addressof(p_w), ctypes.addressof(p_s), ctypes.addressof(p_s1), ctypes.addressof(p_l),
            ctypes.addressof(p_o), ctypes.addressof(c_M), ctypes.addressof(c_K),
        )
        stream_ptr = torch.cuda.current_stream(dev).cuda_stream
        self.launch("vida_e2b_unpack_to_half_sm75", K // 256, (M + 3) // 4, 1, 128, 1, 1, args, stream_ptr)
        return w_out


_CUBIN_V3 = CubinV3Runtime(os.path.join(WORKSPACE_DIR, "kernels", "vida_turing_v3_sm75.cubin"))


class VidaLinearV3(nn.Module):
    """
    Capa lineal VIDA-Turing v3 (E2b + FWHT_256):
      - Decode (B=1): fwht_256_sm75 (con buffers pre-alocados) + vida_e2b_gemv_v3_sm75 (+ LoRA opcional).
      - Prefill (B>4): fwht_256_sm75 + vida_e2b_unpack_to_half_sm75 + GEMM FP16/FP32.
    """

    def __init__(self, mod: dict, bias: Optional[torch.Tensor] = None):
        super().__init__()
        self.mod = mod
        self.in_features = mod["K_orig"]
        self.out_features = mod["M_orig"]
        self.bias = bias
        self.M = mod["M_pad"]
        self.K = mod["K_pad"]

        self.v3_eligible = (
            self.M == self.out_features
            and self.K == self.in_features
            and (self.K % 256 == 0)
            and mod["packed_int3"].is_cuda
        )

        if mod["U"] is not None and mod["V"] is not None:
            self.V_t_16 = mod["V"].to(torch.float16).t().contiguous()
            self.U_t_16 = mod["U"].to(torch.float16).t().contiguous()
        else:
            self.V_t_16 = None
            self.U_t_16 = None

        self._y_b1 = None
        self._xrot_b1 = None
        if self.v3_eligible and _CUBIN_V3.ensure_loaded():
            dev = mod["packed_int3"].device
            self._y_b1 = torch.empty((1, self.M), device=dev, dtype=torch.float16)
            self._xrot_b1 = torch.empty((1, self.K), device=dev, dtype=torch.float16)

            # Pre-enlazar args FWHT_256 B=1
            self._pf_x = ctypes.c_uint64(0)
            self._pf_y = ctypes.c_uint64(self._xrot_b1.data_ptr())
            self._cf_n = ctypes.c_int(1)
            self._cf_k = ctypes.c_int(self.K)
            self._args_fw = (ctypes.c_void_p * 4)(
                ctypes.addressof(self._pf_x), ctypes.addressof(self._pf_y),
                ctypes.addressof(self._cf_n), ctypes.addressof(self._cf_k),
            )
            self._gx_fw = ((self.K // 256) + 3) // 4

            # Pre-enlazar args vida_e2b_gemv_v3_sm75
            self._p_w = ctypes.c_uint64(mod["packed_int3"].data_ptr())
            self._p_sel = ctypes.c_uint64(mod["tile_sel"].data_ptr())
            self._p_s1 = ctypes.c_uint64(mod["scales_s1"].data_ptr())
            self._p_lidx = ctypes.c_uint64(mod["ladder_idx"].data_ptr())
            self._p_xr = ctypes.c_uint64(self._xrot_b1.data_ptr())
            self._p_y = ctypes.c_uint64(self._y_b1.data_ptr())
            self._c_M = ctypes.c_int(self.M)
            self._c_K = ctypes.c_int(self.K)
            self._args_gemv = (ctypes.c_void_p * 8)(
                ctypes.addressof(self._p_w), ctypes.addressof(self._p_sel),
                ctypes.addressof(self._p_s1), ctypes.addressof(self._p_lidx),
                ctypes.addressof(self._p_xr), ctypes.addressof(self._p_y),
                ctypes.addressof(self._c_M), ctypes.addressof(self._c_K),
            )
            self._gx_gemv = (((self.M + 1) // 2) + 3) // 4
        else:
            self._args_gemv = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, self.in_features)
        n_tok = x2d.shape[0]

        if self._args_gemv is not None and n_tok == 1 and x2d.is_cuda:
            x_16 = x2d if (x2d.dtype == torch.float16 and x2d.is_contiguous()) else x2d.to(torch.float16).contiguous()
            stream_ptr = torch.cuda.current_stream(x_16.device).cuda_stream
            self._pf_x.value = x_16.data_ptr()
            _CUBIN_V3.launch("fwht_256_sm75", self._gx_fw, 1, 1, 128, 1, 1, self._args_fw, stream_ptr)
            out = self._y_b1
            self._p_xr.value = self._xrot_b1.data_ptr()
            self._p_y.value = out.data_ptr()
            _CUBIN_V3.launch("vida_e2b_gemv_v3_sm75", self._gx_gemv, 1, 1, 128, 1, 1, self._args_gemv, stream_ptr)
            if self.V_t_16 is not None:
                out.addmm_(torch.mm(self._xrot_b1, self.V_t_16), self.U_t_16)
            if self.bias is not None:
                out = out + self.bias.to(torch.float16)
            res = out if x.dtype == torch.float16 else out.to(x.dtype)
            return res.view(*orig_shape, self.out_features)

        if self._args_gemv is not None and n_tok <= 4 and x2d.is_cuda:
            x_16 = x2d.to(torch.float16).contiguous()
            x_rot = _CUBIN_V3.fwht_256(x_16)
            out = torch.empty((n_tok, self.M), device=x_16.device, dtype=torch.float16)
            stream_ptr = torch.cuda.current_stream(x_16.device).cuda_stream
            self._p_xr.value = x_rot.data_ptr()
            self._p_y.value = out.data_ptr()
            _CUBIN_V3.launch("vida_e2b_gemv_v3_sm75", self._gx_gemv, n_tok, 1, 128, 1, 1, self._args_gemv, stream_ptr)
            if self.V_t_16 is not None:
                out.addmm_(torch.mm(x_rot, self.V_t_16), self.U_t_16)
            if self.bias is not None:
                out = out + self.bias.to(torch.float16)
            return out.to(x.dtype).reshape(*orig_shape, self.out_features)

        # Prefill (n_tok > 4): rotar X con H_256 + desempaquetar W_rot_hat -> GEMM FP16 (<=16) o FP32 (>16)
        use_fp16 = n_tok <= 16
        compute_dtype = torch.float16 if use_fp16 else torch.float32
        if self.v3_eligible and _CUBIN_V3.ensure_loaded():
            x_rot = _CUBIN_V3.fwht_256(x2d.to(torch.float16).contiguous()).to(compute_dtype)
            W_rot_base = _CUBIN_V3.unpack_e2b_to_half(self.mod).to(compute_dtype)
        else:
            x_rot = fwht_256_tensor_gpu(x2d.to(compute_dtype))
            W_rot_base = vida_e2b_dequant_rot_gpu(self.mod, out_dtype=compute_dtype, include_lora=False)
        out = F.linear(x_rot, W_rot_base, None)
        del W_rot_base
        if self.mod["U"] is not None and self.mod["V"] is not None:
            V_c = self.mod["V"].to(compute_dtype)
            U_c = self.mod["U"].to(compute_dtype)
            out = out + (x_rot @ V_c.t()) @ U_c.t()
        if self.bias is not None:
            out = out + self.bias.to(compute_dtype)
        return out.to(x.dtype).reshape(*orig_shape, self.out_features)


def load_layer_v3_to_gpu(layer_mod: nn.Module, layer_dict: dict, device: torch.device, fuse_ops: bool = True):
    """Carga una capa VIDA v3 (E2b) a GPU con VidaLinearV3 y todos los operadores fusionados sm_75."""
    for full_k, item in layer_dict.items():
        rel_k = _map_key_to_causallm(full_k)
        parts = rel_k.split(".")
        assert parts[0] == "model" and parts[1] == "layers"
        sub_path = ".".join(parts[3:])
        if item["format"] == "raw":
            attr_parts = sub_path.split(".")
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
            assert sub_path.endswith(".weight") and item["format"] == "vida_e2b"
            mod_path = sub_path[:-len(".weight")]
            gpu_mod = {mk: (mv.to(device=device, non_blocking=True) if isinstance(mv, torch.Tensor) else mv) for mk, mv in item.items()}
            _set_submodule_attr(layer_mod, mod_path, VidaLinearV3(gpu_mod))

    if fuse_ops:
        layer_mod.input_layernorm = FastQwen35RMSNorm(layer_mod.input_layernorm.weight.data, eps=layer_mod.input_layernorm.eps)
        layer_mod.post_attention_layernorm = FastQwen35RMSNorm(layer_mod.post_attention_layernorm.weight.data, eps=layer_mod.post_attention_layernorm.eps)
        layer_mod.mlp = FastQwen35MLP(layer_mod.mlp)
        if layer_mod.block_type == "linear_attention":
            layer_mod.linear_attn = FastQwen35GatedDeltaNet(layer_mod.linear_attn)
        else:
            layer_mod.self_attn.q_norm = FastQwen35RMSNorm(layer_mod.self_attn.q_norm.weight.data, eps=layer_mod.self_attn.q_norm.eps)
            layer_mod.self_attn.k_norm = FastQwen35RMSNorm(layer_mod.self_attn.k_norm.weight.data, eps=layer_mod.self_attn.k_norm.eps)


def _release_layer_v3_vram(layer_mod: nn.Module):
    for child in list(layer_mod.modules()):
        if isinstance(child, VidaLinearV3):
            child.mod.clear()
            child.V_t_16 = None
            child.U_t_16 = None
            child._y_b1 = None
            child._xrot_b1 = None
        elif isinstance(child, FastQwen35RMSNorm):
            child._buf_b1 = None
            child._parameters["weight"] = None
        elif isinstance(child, FastQwen35MLP):
            child._mid_b1 = None
        elif isinstance(child, FastQwen35GatedDeltaNet):
            child._conv_w_2d = None
            child._A_log_f32 = None
            child._dt_bias_f32 = None
            child._norm_w_16 = None
            child._qkv_conv_buf = None
            child._gdn_out_buf = None
        else:
            for pname, p in list(child._parameters.items()):
                if p is not None and p.is_cuda:
                    child._parameters[pname] = None
            for bname, b in list(child._buffers.items()):
                if b is not None and b.is_cuda:
                    child._buffers[bname] = None


# =============================================================================
# 4. Acciones CLI: bench-layers-v3, compress-qwen35, verify-parity, eval-v3, bench-speed-v3
# =============================================================================


def bench_layers_v3() -> dict:
    """Compara E2b (r=0 a 3.203 bpw y r=4 a ~3.24 bpw) vs VIDA v1 y RTN g=64 en 7 capas reales de Qwen3.5-4B."""
    guard = init_guarded_cuda(verbose=True)
    dev = torch.device("cuda:0")
    snapshot_dir, _, idx = _load_qwen35_index_and_config()
    wm = idx["weight_map"]
    handles = {fn: safe_open(os.path.join(snapshot_dir, fn), framework="pt", device="cpu") for fn in set(wm.values())}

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
        W_gpu = handles[wm[key]].get_tensor(key).to(device=dev, dtype=torch.float32)
        M, K = W_gpu.shape
        torch.manual_seed(42)
        X = torch.randn((16, K), device=dev, dtype=torch.float32)
        X_rot = fwht_256_tensor_gpu(X)
        Y_ref = X @ W_gpu.t()

        # RTN g=64 (3.2500 bpw)
        W_rtn, _, bpw_rtn = rtn_compress_equal_bytes_gpu(W_gpu, group_size=64)
        mse_rtn = float(torch.mean((Y_ref - (X @ W_rtn.t())) ** 2).item())
        del W_rtn

        # VIDA v1 (3.22 bpw, r=4)
        r_v1 = _choose_lora_rank(M, K, target_bpw=3.25)
        m_v1 = vida_compress_matrix_gpu(W_gpu, group_cols=256, tile_cols=4, max_hi_frac=0.25, lora_rank=r_v1, n_alt_iters=2)
        W_v1 = vida_dequant_gpu(m_v1, out_dtype=torch.float32)
        mse_v1 = float(torch.mean((Y_ref - (X @ W_v1.t())) ** 2).item())
        del W_v1

        # VIDA v3 E2b r=0 (3.2031 bpw)
        t0 = time.perf_counter()
        m_v3_r0 = vida_e2b_compress_matrix_gpu(W_gpu, lora_rank=0)
        t_r0 = time.perf_counter() - t0
        W_v3_r0 = vida_e2b_dequant_rot_gpu(m_v3_r0, out_dtype=torch.float32, include_lora=False)
        Y_v3_r0 = X_rot @ W_v3_r0.t()
        mse_v3_r0 = float(torch.mean((Y_ref - Y_v3_r0) ** 2).item())
        cos_v3_r0 = float(F.cosine_similarity(Y_ref.flatten(), Y_v3_r0.flatten(), dim=0).item())
        del W_v3_r0, Y_v3_r0

        # VIDA v3 E2b r=4 (~3.24 bpw <= 3.25)
        m_v3_r4 = vida_e2b_compress_matrix_gpu(W_gpu, lora_rank=4, n_alt_iters=2)
        W_v3_r4 = vida_e2b_dequant_rot_gpu(m_v3_r4, out_dtype=torch.float32, include_lora=True)
        Y_v3_r4 = X_rot @ W_v3_r4.t()
        mse_v3_r4 = float(torch.mean((Y_ref - Y_v3_r4) ** 2).item())
        cos_v3_r4 = float(F.cosine_similarity(Y_ref.flatten(), Y_v3_r4.flatten(), dim=0).item())
        del W_v3_r4, Y_v3_r4

        row = {
            "label": label,
            "shape": [M, K],
            "bpw_rtn": round(bpw_rtn, 4),
            "bpw_v1": round(m_v1["bpw"], 4),
            "bpw_v3_r0": round(m_v3_r0["bpw"], 4),
            "bpw_v3_r4": round(m_v3_r4["bpw"], 4),
            "func_mse_rtn": mse_rtn,
            "func_mse_v1": mse_v1,
            "func_mse_v3_r0": mse_v3_r0,
            "func_mse_v3_r4": mse_v3_r4,
            "gain_v3_r0_vs_rtn_x": round(mse_rtn / mse_v3_r0, 3),
            "gain_v3_r0_vs_v1_x": round(mse_v1 / mse_v3_r0, 3),
            "gain_v3_r4_vs_v1_x": round(mse_v1 / mse_v3_r4, 3),
            "gain_r4_vs_r0_x": round(mse_v3_r0 / mse_v3_r4, 3),
            "cos_v3_r0": round(cos_v3_r0, 6),
            "cos_v3_r4": round(cos_v3_r4, 6),
            "compress_r0_s": round(t_r0, 3),
        }
        rows.append(row)
        print(
            f"[V3 LayerCmp] {label} {M}x{K}: E2b(r=0) {row['bpw_v3_r0']} bpw -> "
            f"{row['gain_v3_r0_vs_rtn_x']}x vs RTN | {row['gain_v3_r0_vs_v1_x']}x vs v1 | "
            f"cos={row['cos_v3_r0']} | r=4 extra={row['gain_r4_vs_r0_x']}x ({t_r0:.2f}s)"
        )
        del W_gpu, X, X_rot, Y_ref, m_v1, m_v3_r0, m_v3_r4
        torch.cuda.empty_cache()

    handles.clear()
    gm_vs_rtn = float(np.exp(np.mean([math.log(r["gain_v3_r0_vs_rtn_x"]) for r in rows])))
    gm_vs_v1 = float(np.exp(np.mean([math.log(r["gain_v3_r0_vs_v1_x"]) for r in rows])))
    gm_r4_vs_r0 = float(np.exp(np.mean([math.log(r["gain_r4_vs_r0_x"]) for r in rows])))
    return {
        "guard": guard,
        "geomean_v3_r0_vs_rtn_x": round(gm_vs_rtn, 3),
        "geomean_v3_r0_vs_v1_x": round(gm_vs_v1, 3),
        "geomean_r4_vs_r0_x": round(gm_r4_vs_r0, 3),
        "layers": rows,
        "vram_after": vram_snapshot(),
    }


def compress_qwen35_v3(out_dir: str, lora_rank: int = 0) -> dict:
    """
    Comprime las 32 capas del backbone de texto de Qwen/Qwen3.5-4B en formato VIDA-Turing v3 (E2b)
    reutilizando embed_and_norm_int4.pt (INT4 4.25 bpw, 322.07 MiB) y manteniendo VRAM <= 730 MiB si <2800 MiB libres.
    """
    guard = init_guarded_cuda(verbose=True)
    dev = torch.device("cuda:0")
    os.makedirs(out_dir, exist_ok=True)

    snapshot_dir, cfg, idx = _load_qwen35_index_and_config()
    wm = idx["weight_map"]
    n_layers = cfg["text_config"]["num_hidden_layers"]

    groups: dict[str, list[str]] = {f"layer_{i:02d}": [] for i in range(n_layers)}
    for key in wm:
        if key.startswith("model.language_model.layers."):
            lid = int(key.split(".")[3])
            groups[f"layer_{lid:02d}"].append(key)

    handles = {fn: safe_open(os.path.join(snapshot_dir, fn), framework="pt", device="cpu") for fn in set(wm.values())}

    # Reutilizar embed_and_norm_int4.pt existente para contabilidad exacta del backbone de texto
    emb_int4_src = os.path.join(WORKSPACE_DIR, "compressed_qwen35_4b", "vida", "embed_and_norm_int4.pt")
    assert os.path.exists(emb_int4_src), "Ejecuta primero vida_turing_v2.py compress-embed-int4"
    emb_dict = torch.load(emb_int4_src, map_location="cpu", weights_only=False)
    emb_mod = emb_dict["model.language_model.embed_tokens.weight"]
    norm_mod = emb_dict["model.language_model.norm.weight"]
    emb_params = emb_mod["M_orig"] * emb_mod["K_orig"] + norm_mod["tensor"].numel()
    emb_bytes = emb_mod["total_bytes"] + norm_mod["total_bytes"]
    del emb_dict, emb_mod, norm_mod

    accounting = {
        "mode": "vida_v3_e2b",
        "lora_rank": lora_rank,
        "global_tables_bytes": 112,  # 16 B LloydMax_Gauss + 96 B 16 ladders
        "embed_int4_bytes": emb_bytes,
        "layers_params": 0,
        "layers_compressed_bytes": 0,
        "layers_codes_bytes": 0,
        "layers_sel_bytes": 0,
        "layers_scales_bytes": 0,
        "layers_lora_bytes": 0,
        "layers_non_quant_bytes": 0,
        "peak_rss_mib": 0.0,
    }
    proc = psutil.Process()
    t0 = time.perf_counter()

    for lid in range(n_layers):
        t_l = time.perf_counter()
        unit_dict = {}
        for key in sorted(groups[f"layer_{lid:02d}"]):
            ten = handles[wm[key]].get_tensor(key)
            n_el = ten.numel()
            accounting["layers_params"] += n_el
            should_quant = (ten.ndim == 2 and n_el >= 65536 and min(ten.shape) >= 256 and ten.shape[1] % 256 == 0)
            if should_quant:
                w_gpu = ten.to(device=dev, dtype=torch.float32)
                g_mod = vida_e2b_compress_matrix_gpu(w_gpu, lora_rank=lora_rank, n_alt_iters=2)
                c_mod = {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in g_mod.items()}
                del w_gpu, g_mod
                torch.cuda.empty_cache()

                unit_dict[key] = c_mod
                accounting["layers_compressed_bytes"] += c_mod["total_bytes"]
                accounting["layers_codes_bytes"] += c_mod["codes_bytes"]
                accounting["layers_sel_bytes"] += c_mod["sel_bytes"]
                accounting["layers_scales_bytes"] += c_mod["scales_bytes"]
                accounting["layers_lora_bytes"] += c_mod["lora_bytes"]
            else:
                keep_dt = torch.float32 if ("A_log" in key or "dt_bias" in key) else torch.float16
                t_cpu = ten.to(keep_dt).contiguous()
                n_b = t_cpu.numel() * t_cpu.element_size()
                unit_dict[key] = {"format": "raw", "tensor": t_cpu, "total_bytes": n_b}
                accounting["layers_compressed_bytes"] += n_b
                accounting["layers_non_quant_bytes"] += n_b

            del ten
            rss = proc.memory_info().rss / (1024 * 1024)
            if rss > accounting["peak_rss_mib"]:
                accounting["peak_rss_mib"] = round(rss, 1)

        torch.save(unit_dict, os.path.join(out_dir, f"layer_{lid:02d}.pt"))
        del unit_dict
        gc.collect()
        if lid % 4 == 0 or lid == n_layers - 1:
            vs = vram_snapshot()
            print(
                f"[V3 E2b] Layer {lid:02d}/31 lista ({time.perf_counter()-t_l:.2f}s) | "
                f"VRAM max={vs['torch_max_allocated_mib']} MiB | free={vs['nvidia_smi_free_mib']} MiB"
            )

    handles.clear()
    total_text_params = accounting["layers_params"] + emb_params
    total_text_bytes = accounting["layers_compressed_bytes"] + emb_bytes + accounting["global_tables_bytes"]
    accounting["total_text_params"] = total_text_params
    accounting["total_text_bytes"] = total_text_bytes
    accounting["total_text_gib"] = round(total_text_bytes / (1024 ** 3), 4)
    accounting["total_text_bpw"] = round((total_text_bytes * 8.0) / total_text_params, 4)
    accounting["layers_only_bpw"] = round((accounting["layers_compressed_bytes"] * 8.0) / accounting["layers_params"], 4)
    accounting["elapsed_s"] = round(time.perf_counter() - t0, 2)
    accounting["guard"] = guard
    accounting["vram_after"] = vram_snapshot()

    man_p = os.path.join(out_dir, "manifest.json")
    with open(man_p, "w", encoding="utf-8") as f:
        json.dump(accounting, f, indent=2)
    print("Saved:", man_p)
    print(json.dumps(accounting, indent=2))
    return accounting


def verify_v3_parity(v3_dir: str) -> dict:
    """Valida paridad numerica (prefill + 5 pasos decode) entre kernels CUDA v3 y referencia PyTorch FP32 en L0 y L3."""
    from transformers import Qwen3_5TextConfig
    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5DecoderLayer,
        Qwen3_5TextRotaryEmbedding,
    )
    from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

    init_guarded_cuda(verbose=True)
    dev = torch.device("cuda:0")
    _, cfg, _ = _load_qwen35_index_and_config()
    text_cfg = Qwen3_5TextConfig(**cfg["text_config"])
    text_cfg._attn_implementation = "sdpa"
    rotary = Qwen3_5TextRotaryEmbedding(text_cfg).to(dev)

    class _RefLinearE2b(nn.Module):
        def __init__(self, mod_gpu: dict):
            super().__init__()
            # Desempaquetar en dominio original W_hat = W_rot_hat @ H_256^T (exacto FP32!)
            W_rot = vida_e2b_dequant_rot_gpu(mod_gpu, out_dtype=torch.float32, include_lora=True)
            self.W = fwht_256_tensor_gpu(W_rot).to(torch.float16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.linear(x.to(torch.float16), self.W).to(x.dtype)

    report = {}
    for lid in (0, 3):
        b_type = text_cfg.layer_types[lid]
        ld = torch.load(os.path.join(v3_dir, f"layer_{lid:02d}.pt"), map_location="cpu", weights_only=False)

        with torch.device("meta"):
            dl_ref = Qwen3_5DecoderLayer(text_cfg, lid)
            dl_v3 = Qwen3_5DecoderLayer(text_cfg, lid)

        # Cargar referencia exacta (dequantizacion FP32 + H_256 inversa)
        for full_k, item in ld.items():
            rel_k = _map_key_to_causallm(full_k)
            sub_path = ".".join(rel_k.split(".")[3:])
            if item["format"] == "raw":
                attr_parts = sub_path.split(".")
                cur = dl_ref
                for p in attr_parts[:-1]:
                    cur = getattr(cur, p)
                ten_gpu = item["tensor"].to(device=dev)
                old = getattr(cur, attr_parts[-1])
                if isinstance(old, nn.Parameter):
                    setattr(cur, attr_parts[-1], nn.Parameter(ten_gpu, requires_grad=False))
                else:
                    cur.register_buffer(attr_parts[-1], ten_gpu)
            else:
                mod_path = sub_path[:-len(".weight")]
                gpu_mod = {mk: (mv.to(device=dev) if isinstance(mv, torch.Tensor) else mv) for mk, mv in item.items()}
                _set_submodule_attr(dl_ref, mod_path, _RefLinearE2b(gpu_mod))

        load_layer_v3_to_gpu(dl_v3, ld, dev, fuse_ops=True)
        dl_ref.eval()
        dl_v3.eval()

        c_ref = DynamicCache(config=text_cfg)
        c_v3 = DynamicCache(config=text_cfg)
        torch.manual_seed(2026 + lid)
        x_pre = (torch.randn((1, 8, text_cfg.hidden_size), device=dev, dtype=torch.float32) * 0.4).to(torch.float16)
        p_ids = torch.arange(8, device=dev).view(1, 1, -1).expand(4, 1, -1)
        m1 = create_causal_mask(config=text_cfg, inputs_embeds=x_pre, attention_mask=None, cache=c_ref, position_ids=p_ids[0]) if b_type == "full_attention" else create_recurrent_attention_mask(config=text_cfg, inputs_embeds=x_pre, attention_mask=None, cache=c_ref, position_ids=p_ids[0])
        m2 = create_causal_mask(config=text_cfg, inputs_embeds=x_pre, attention_mask=None, cache=c_v3, position_ids=p_ids[0]) if b_type == "full_attention" else create_recurrent_attention_mask(config=text_cfg, inputs_embeds=x_pre, attention_mask=None, cache=c_v3, position_ids=p_ids[0])
        pe = rotary(x_pre, p_ids[1:])

        with torch.no_grad():
            y1_p = dl_ref(x_pre, position_embeddings=pe, attention_mask=m1, position_ids=p_ids[0], cache=c_ref, use_cache=True)
            y2_p = dl_v3(x_pre, position_embeddings=pe, attention_mask=m2, position_ids=p_ids[0], cache=c_v3, use_cache=True)
        pre_err = float(torch.norm(y1_p.float() - y2_p.float()) / torch.norm(y1_p.float()))

        step_errs = []
        for s in range(5):
            x_d = (torch.randn((1, 1, text_cfg.hidden_size), device=dev, dtype=torch.float32) * 0.4).to(torch.float16)
            p_d = (torch.arange(1, device=dev) + 8 + s).view(1, 1, -1).expand(4, 1, -1)
            pe_d = rotary(x_d, p_d[1:])
            with torch.no_grad():
                y1_d = dl_ref(x_d, position_embeddings=pe_d, attention_mask=None, position_ids=p_d[0], cache=c_ref, use_cache=True)
                y2_d = dl_v3(x_d, position_embeddings=pe_d, attention_mask=None, position_ids=p_d[0], cache=c_v3, use_cache=True)
            err = float(torch.norm(y1_d.float() - y2_d.float()) / torch.norm(y1_d.float()))
            step_errs.append(round(err, 6))
            assert err < 5e-3, f"v3 Layer {lid} step {s} err too high: {err}"

        report[f"layer_{lid:02d}_{b_type}"] = {
            "prefill_rel_l2": round(pre_err, 6),
            "decode_5steps_rel_l2": step_errs,
            "max_decode_rel_l2": max(step_errs),
            "parity_ok": True,
        }
        del dl_ref, dl_v3, c_ref, c_v3, ld
        torch.cuda.empty_cache()

    print(json.dumps(report, indent=2))
    return report


def evaluate_qwen35_v3(v3_dir: str, prompts: list[str], max_new_tokens: int = 32, force_streaming: bool = False) -> dict:
    """Evalua las 32 capas completas de VIDA-Turing v3 (E2b + FWHT_256 + INT4 embed) vs BF16 + generacion real."""
    from transformers import AutoTokenizer, Qwen3_5TextConfig
    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5DecoderLayer,
        Qwen3_5TextRotaryEmbedding,
    )
    from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

    guard = init_guarded_cuda(free_threshold_mib=999999 if force_streaming else 2800, verbose=True)
    is_resident = (guard["mode"] == "resident_full")
    dev = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats(dev)

    snapshot_dir, cfg, _ = _load_qwen35_index_and_config()
    text_cfg = Qwen3_5TextConfig(**cfg["text_config"])
    text_cfg._attn_implementation = "sdpa"
    n_layers = text_cfg.num_hidden_layers
    tok = AutoTokenizer.from_pretrained(snapshot_dir, local_files_only=True)

    emb_path = os.path.join(WORKSPACE_DIR, "compressed_qwen35_4b", "vida", "embed_and_norm_int4.pt")
    emb_dict = torch.load(emb_path, map_location="cpu", weights_only=False)
    embed_mod_cpu = emb_dict["model.language_model.embed_tokens.weight"]
    norm_w_gpu = emb_dict["model.language_model.norm.weight"]["tensor"].to(device=dev, dtype=torch.float16).contiguous()
    final_norm = FastQwen35RMSNorm(norm_w_gpu, eps=text_cfg.rms_norm_eps)
    rotary = Qwen3_5TextRotaryEmbedding(text_cfg).to(dev)

    t_load0 = time.perf_counter()
    embed_mod_gpu = None
    lm_head_fast = None
    layers: list[nn.Module] = []
    cpu_layers: list[dict] = []

    if is_resident:
        embed_mod_gpu = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in embed_mod_cpu.items()}
        lm_head_fast = FastInt4LmHead(embed_mod_gpu)
        for lid in range(n_layers):
            ld = torch.load(os.path.join(v3_dir, f"layer_{lid:02d}.pt"), map_location="cpu", weights_only=False)
            with torch.device("meta"):
                dl = Qwen3_5DecoderLayer(text_cfg, lid)
            load_layer_v3_to_gpu(dl, ld, dev, fuse_ops=True)
            dl.eval()
            layers.append(dl)
            del ld
        torch.cuda.synchronize()
    else:
        for lid in range(n_layers):
            ld = torch.load(os.path.join(v3_dir, f"layer_{lid:02d}.pt"), map_location="cpu", weights_only=False)
            if (psutil.virtual_memory().available / (1024 ** 3)) > 2.5:
                for fk, item in ld.items():
                    for mk, mv in item.items():
                        if isinstance(mv, torch.Tensor):
                            item[mk] = mv.pin_memory()
            cpu_layers.append(ld)

    load_s = time.perf_counter() - t_load0
    print(f"[V3] Modo={guard['mode']} | carga={load_s:.2f}s | {vram_snapshot()}")

    def embed_lookup(ids_cpu: torch.Tensor) -> torch.Tensor:
        if is_resident and embed_mod_gpu is not None:
            return int4_dequant_rows(embed_mod_gpu, ids_cpu, out_dtype=torch.float16)
        return int4_dequant_rows(embed_mod_cpu, ids_cpu, out_dtype=torch.float16).to(dev)

    def lm_head_argmax_b1(h_last_16: torch.Tensor) -> int:
        if is_resident and lm_head_fast is not None:
            return int(torch.argmax(lm_head_fast.forward_b1(h_last_16).view(-1)).item())
        best_val = -1e30
        best_tok = 0
        vocab_chunk = 32768
        for v0 in range(0, text_cfg.vocab_size, vocab_chunk):
            v1 = min(text_cfg.vocab_size, v0 + vocab_chunk)
            sub_gpu = {
                "format": "vida_int4",
                "packed_int4": embed_mod_cpu["packed_int4"][v0:v1].to(dev),
                "scales": embed_mod_cpu["scales"][v0:v1].to(dev),
                "M_orig": v1 - v0, "K_orig": embed_mod_cpu["K_orig"],
                "M_pad": v1 - v0, "K_pad": embed_mod_cpu["K_pad"],
                "group_size": embed_mod_cpu["group_size"],
            }
            lg = FastInt4LmHead(sub_gpu).forward_b1(h_last_16).view(-1)
            val, idx_s = torch.max(lg, dim=0)
            if float(val.item()) > best_val:
                best_val = float(val.item())
                best_tok = v0 + int(idx_s.item())
            del sub_gpu, lg
            torch.cuda.empty_cache()
        return best_tok

    # --- A. Fidelidad 32 capas vs REF BF16 cacheado ---
    input_ids_list = [tok(p, return_tensors="pt").input_ids for p in prompts]
    total_prompt_tokens = sum(x.shape[1] for x in input_ids_list)

    all_logits = []
    all_nll = []
    t_fwd0 = time.perf_counter()
    with torch.no_grad():
        h_list, p0_list, pe_list, masks_list = [], [], [], []
        for ids in input_ids_list:
            h = embed_lookup(ids)
            T_seq = h.shape[1]
            p_ids = torch.arange(T_seq, device=dev).view(1, 1, -1).expand(4, 1, -1)
            mkw = {"config": text_cfg, "inputs_embeds": h, "attention_mask": None, "cache": None, "position_ids": p_ids[0]}
            c_masks = {
                "full_attention": create_causal_mask(**mkw),
                "linear_attention": create_recurrent_attention_mask(**mkw),
            }
            h_list.append(h)
            p0_list.append(p_ids[0])
            pe_list.append(rotary(h, p_ids[1:]))
            masks_list.append(c_masks)

        for lid in range(n_layers):
            if is_resident:
                layer_mod = layers[lid]
            else:
                with torch.device("meta"):
                    layer_mod = Qwen3_5DecoderLayer(text_cfg, lid)
                load_layer_v3_to_gpu(layer_mod, cpu_layers[lid], dev, fuse_ops=True)
                layer_mod.eval()
            b_type = text_cfg.layer_types[lid]
            for pi in range(len(h_list)):
                h_list[pi] = layer_mod(
                    h_list[pi],
                    position_embeddings=pe_list[pi],
                    attention_mask=masks_list[pi][b_type],
                    position_ids=p0_list[pi],
                    cache=None,
                    use_cache=False,
                )
            if not is_resident:
                _release_layer_v3_vram(layer_mod)
                del layer_mod
                torch.cuda.empty_cache()

        emb_src = embed_mod_gpu if (is_resident and embed_mod_gpu is not None) else embed_mod_cpu
        for pi, ids in enumerate(input_ids_list):
            h_final = final_norm(h_list[pi]).to(torch.float32)
            T_seq = h_final.shape[1]
            V_vocab = text_cfg.vocab_size
            logits_chunks = []
            for v0 in range(0, V_vocab, 16384):
                v1 = min(V_vocab, v0 + 16384)
                sub_i4 = {
                    "packed_int4": emb_src["packed_int4"][v0:v1].to(dev),
                    "scales": emb_src["scales"][v0:v1].to(dev),
                    "K_orig": emb_src["K_orig"],
                    "group_size": emb_src["group_size"],
                }
                w_sub = int4_dequant_gpu(sub_i4, out_dtype=torch.float32)
                logits_chunks.append(F.linear(h_final, w_sub).cpu())
                del sub_i4, w_sub
                if not is_resident:
                    torch.cuda.empty_cache()
            logits = torch.cat(logits_chunks, dim=-1).squeeze(0)
            all_logits.append(logits[-1].clone())
            if T_seq > 1:
                nll = float(F.cross_entropy(logits[:-1, :], ids.squeeze(0)[1:].cpu(), reduction="mean").item())
                all_nll.append(nll)
    torch.cuda.synchronize()
    eval_fwd_ms = (time.perf_counter() - t_fwd0) * 1000.0

    ref_cache_path = os.path.join(WORKSPACE_DIR, "artifacts", "qwen35_ref_cache.pt")
    vs_ref, ref_ppl = None, None
    if os.path.exists(ref_cache_path):
        res_ref = torch.load(ref_cache_path, map_location="cpu", weights_only=False)
        ref_ppl = round(float(res_ref["perplexity"]), 4)
        kls, coss, top1, top5, mses = [], [], [], [], []
        for lq, lr in zip(all_logits, res_ref["last_logits"]):
            p_ref = F.softmax(lr, dim=-1)
            kls.append(float(torch.sum(p_ref * (F.log_softmax(lr, dim=-1) - F.log_softmax(lq, dim=-1))).item()))
            coss.append(float(F.cosine_similarity(lq, lr, dim=0).item()))
            mses.append(float(torch.mean((lq - lr) ** 2).item()))
            top1.append(int(torch.argmax(lq) == torch.argmax(lr)))
            top5.append(int(int(torch.argmax(lq).item()) in set(torch.topk(lr, 5).indices.tolist())))
        vs_ref = {
            "mean_kl": round(float(np.mean(kls)), 5),
            "mean_logit_mse": round(float(np.mean(mses)), 5),
            "mean_logit_cosine": round(float(np.mean(coss)), 6),
            "top1_match_rate": round(float(np.mean(top1)), 4),
            "top1_in_ref_top5_rate": round(float(np.mean(top5)), 4),
        }

    # --- B. Generacion autoregresiva real ---
    cache = DynamicCache(config=text_cfg)
    prompt0 = prompts[0]
    gen_ids = tok(prompt0, return_tensors="pt").input_ids
    prompt_len = int(gen_ids.shape[1])
    pos_buf = torch.zeros((4, 1, 1), device=dev, dtype=torch.long)

    def decode_step_fast(tok_id: int, past_len: int) -> int:
        h = embed_lookup(torch.tensor([[tok_id]], dtype=torch.long))
        pos_buf.fill_(past_len)
        p_emb = rotary(h, pos_buf[1:])
        p0 = pos_buf[0]
        for lid in range(n_layers):
            if is_resident:
                layer_mod = layers[lid]
            else:
                with torch.device("meta"):
                    layer_mod = Qwen3_5DecoderLayer(text_cfg, lid)
                load_layer_v3_to_gpu(layer_mod, cpu_layers[lid], dev, fuse_ops=True)
                layer_mod.eval()
            h = layer_mod(h, position_embeddings=p_emb, attention_mask=None, position_ids=p0, cache=cache, use_cache=True)
            if not is_resident:
                _release_layer_v3_vram(layer_mod)
                del layer_mod
                torch.cuda.empty_cache()
        return lm_head_argmax_b1(final_norm(h).view(1, -1))

    with torch.no_grad():
        t_p0 = time.perf_counter()
        h_pre = embed_lookup(gen_ids)
        p_ids_pre = torch.arange(prompt_len, device=dev).view(1, 1, -1).expand(4, 1, -1)
        mkw = {"config": text_cfg, "inputs_embeds": h_pre, "attention_mask": None, "cache": cache, "position_ids": p_ids_pre[0]}
        c_masks = {
            "full_attention": create_causal_mask(**mkw),
            "linear_attention": create_recurrent_attention_mask(**mkw),
        }
        pe_pre = rotary(h_pre, p_ids_pre[1:])
        h = h_pre
        for lid in range(n_layers):
            if is_resident:
                layer_mod = layers[lid]
            else:
                with torch.device("meta"):
                    layer_mod = Qwen3_5DecoderLayer(text_cfg, lid)
                load_layer_v3_to_gpu(layer_mod, cpu_layers[lid], dev, fuse_ops=True)
                layer_mod.eval()
            h = layer_mod(h, position_embeddings=pe_pre, attention_mask=c_masks[text_cfg.layer_types[lid]], position_ids=p_ids_pre[0], cache=cache, use_cache=True)
            if not is_resident:
                _release_layer_v3_vram(layer_mod)
                del layer_mod
                torch.cuda.empty_cache()
        next_tok = lm_head_argmax_b1(final_norm(h[:, -1:, :]).view(1, -1))
        torch.cuda.synchronize()
        prefill_ms = (time.perf_counter() - t_p0) * 1000.0

        gen_tokens = [next_tok]
        decode_ms_list = []
        n_dec = max_new_tokens - 1 if is_resident else min(max_new_tokens - 1, 11)
        for step_i in range(n_dec):
            t_d0 = time.perf_counter()
            next_tok = decode_step_fast(next_tok, prompt_len + step_i)
            torch.cuda.synchronize()
            decode_ms_list.append((time.perf_counter() - t_d0) * 1000.0)
            gen_tokens.append(next_tok)
            if next_tok == tok.eos_token_id:
                break

    steady_ms = decode_ms_list[2:] if len(decode_ms_list) > 4 else decode_ms_list
    mean_dec_ms = float(np.mean(steady_ms)) if steady_ms else prefill_ms
    median_dec_ms = float(np.median(steady_ms)) if steady_ms else prefill_ms
    full_ids = torch.cat([gen_ids, torch.tensor([gen_tokens], dtype=torch.long)], dim=1)

    res = {
        "engine": "VIDA-Turing v3 (E2b 1x256 4-scale LloydMax_Gauss + FWHT_256 + INT4 embed/lm_head)",
        "load_time_s": round(load_s, 2),
        "prompts_count": len(prompts),
        "total_prompt_tokens": total_prompt_tokens,
        "fidelity": {
            "perplexity": round(float(math.exp(np.mean(all_nll))), 4),
            "mean_nll": round(float(np.mean(all_nll)), 5),
            "reference_bf16_perplexity": ref_ppl,
            "eval_forward_ms": round(eval_fwd_ms, 2),
            "vs_ref": vs_ref,
        },
        "decode": {
            "mode": guard["mode"],
            "prompt": prompt0,
            "generated_text": tok.decode(full_ids[0], skip_special_tokens=True),
            "prompt_tokens": prompt_len,
            "generated_tokens": len(gen_tokens),
            "prefill_ms": round(prefill_ms, 2),
            "decode_mean_ms_per_token": round(mean_dec_ms, 2),
            "decode_median_ms_per_token": round(median_dec_ms, 2),
            "decode_tokens_per_sec_mean": round(1000.0 / mean_dec_ms, 3) if mean_dec_ms > 0 else 0.0,
            "decode_tokens_per_sec_median": round(1000.0 / median_dec_ms, 3) if median_dec_ms > 0 else 0.0,
        },
        "peak_vram": vram_snapshot(),
        "guard": guard,
    }
    del layers, cpu_layers, embed_mod_gpu, lm_head_fast, cache, final_norm, rotary
    gc.collect()
    torch.cuda.empty_cache()
    return res


def bench_speed_v3(v3_dir: str) -> dict:
    """Mide velocidad real de L0 (linear_attn), L3 (full_attn) y lm_head INT4 en VIDA-Turing v3."""
    from transformers import Qwen3_5TextConfig
    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5DecoderLayer,
        Qwen3_5TextRotaryEmbedding,
    )
    from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

    guard = init_guarded_cuda(verbose=True)
    dev = torch.device("cuda:0")
    _, cfg, _ = _load_qwen35_index_and_config()
    text_cfg = Qwen3_5TextConfig(**cfg["text_config"])
    text_cfg._attn_implementation = "sdpa"
    rotary = Qwen3_5TextRotaryEmbedding(text_cfg).to(dev)

    def bench_cuda(fn, warmup=15, iters=60):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(iters):
            fn()
        e1.record()
        torch.cuda.synchronize()
        return e0.elapsed_time(e1) / iters

    results = {"guard": guard, "layers": {}}
    for lid in (0, 3):
        b_type = text_cfg.layer_types[lid]
        ld = torch.load(os.path.join(v3_dir, f"layer_{lid:02d}.pt"), map_location="cpu", weights_only=False)
        with torch.device("meta"):
            dl_v3 = Qwen3_5DecoderLayer(text_cfg, lid)
        load_layer_v3_to_gpu(dl_v3, ld, dev, fuse_ops=True)
        dl_v3.eval()
        c = DynamicCache(config=text_cfg)

        x_pre = torch.randn((1, 16, text_cfg.hidden_size), device=dev, dtype=torch.float16) * 0.3
        p_pre = torch.arange(16, device=dev).view(1, 1, -1).expand(4, 1, -1)
        m_pre = create_causal_mask(config=text_cfg, inputs_embeds=x_pre, attention_mask=None, cache=c, position_ids=p_pre[0]) if b_type == "full_attention" else create_recurrent_attention_mask(config=text_cfg, inputs_embeds=x_pre, attention_mask=None, cache=c, position_ids=p_pre[0])
        pe_pre = rotary(x_pre, p_pre[1:])
        with torch.no_grad():
            _ = dl_v3(x_pre, position_embeddings=pe_pre, attention_mask=m_pre, position_ids=p_pre[0], cache=c, use_cache=True)

        x_d = torch.randn((1, 1, text_cfg.hidden_size), device=dev, dtype=torch.float16) * 0.3
        p_d = torch.full((4, 1, 1), 16, device=dev, dtype=torch.long)
        pe_d = rotary(x_d, p_d[1:])

        def step():
            if b_type == "full_attention" and c.get_seq_length(lid) > 64:
                c.layers[lid].keys = c.layers[lid].keys[:, :, :16, :].contiguous()
                c.layers[lid].values = c.layers[lid].values[:, :, :16, :].contiguous()
            with torch.no_grad():
                dl_v3(x_d, position_embeddings=pe_d, attention_mask=None, position_ids=p_d[0], cache=c, use_cache=True)

        ms_tot = bench_cuda(step, warmup=15, iters=60)
        with torch.no_grad():
            ms_mlp = bench_cuda(lambda: dl_v3.mlp(x_d), warmup=10, iters=60)
            if b_type == "linear_attention":
                ms_attn = bench_cuda(lambda: dl_v3.linear_attn(x_d, cache=c, attention_mask=None), warmup=10, iters=60)
            else:
                def run_fa():
                    if c.get_seq_length(lid) > 64:
                        c.layers[lid].keys = c.layers[lid].keys[:, :, :16, :].contiguous()
                        c.layers[lid].values = c.layers[lid].values[:, :, :16, :].contiguous()
                    dl_v3.self_attn(x_d, attention_mask=None, position_ids=p_d[0], cache=c, position_embeddings=pe_d)
                ms_attn = bench_cuda(run_fa, warmup=10, iters=60)

        results["layers"][f"layer_{lid:02d}_{b_type}"] = {
            "ms_v3": round(ms_tot, 4),
            "ms_attn": round(ms_attn, 4),
            "ms_mlp": round(ms_mlp, 4),
        }
        del dl_v3, c, ld
        torch.cuda.empty_cache()

    emb_path = os.path.join(WORKSPACE_DIR, "compressed_qwen35_4b", "vida", "embed_and_norm_int4.pt")
    emb4 = torch.load(emb_path, map_location="cpu", weights_only=False)["model.language_model.embed_tokens.weight"]
    emb4_gpu = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in emb4.items()}
    lm4 = FastInt4LmHead(emb4_gpu)
    x_lm = torch.randn((1, 2560), device=dev, dtype=torch.float16)
    ms_lm4 = bench_cuda(lambda: lm4.forward_b1(x_lm), warmup=10, iters=30)
    lm4_b = emb4["total_bytes"]
    del lm4, emb4_gpu, emb4
    torch.cuda.empty_cache()

    l0 = results["layers"]["layer_00_linear_attention"]["ms_v3"]
    l3 = results["layers"]["layer_03_full_attention"]["ms_v3"]
    tot_32 = 24 * l0 + 8 * l3 + ms_lm4
    results["lm_head_int4_ms"] = round(ms_lm4, 4)
    results["lm_head_int4_bw_gbps"] = round((lm4_b / 1e9) / (ms_lm4 / 1e3), 2)
    results["projected_32layer_v3_ms"] = round(tot_32, 2)
    results["projected_32layer_v3_tok_s"] = round(1000.0 / tot_32, 2)
    results["vram_after"] = vram_snapshot()
    print(json.dumps(results, indent=2))
    return results


def main():
    parser = argparse.ArgumentParser(description="Motor VIDA-Turing v3 (E2b + FWHT_256) para GTX 1650 sm_75")
    parser.add_argument("action", choices=["bench-layers-v3", "compress-qwen35", "verify-parity", "eval-v3", "bench-speed-v3", "all"])
    parser.add_argument("--v3-dir", default=os.path.join(WORKSPACE_DIR, "compressed_qwen35_4b", "vida_v3"))
    parser.add_argument("--lora-rank", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--force-streaming", action="store_true")
    args = parser.parse_args()

    prompts = [
        "Explain briefly why Turing sm_75 supports INT8 dp4a and FP16 but lacks native BF16 tensor cores.",
        "En ingenieria de sistemas GPU, la diferencia entre ancho de banda de memoria y capacidad de computo consiste en",
        "Write a concise Python function using PyTorch to compute cosine similarity between two tensors:",
        "The capital of France is Paris, and the main physical bottleneck when streaming 4B LLM weights over PCIe Gen3 is",
    ]

    if args.action in ("bench-layers-v3", "all"):
        res = bench_layers_v3()
        out = os.path.join(WORKSPACE_DIR, "artifacts", "qwen35_v3_layer_comparison.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print("Saved:", out)

    if args.action in ("compress-qwen35", "all"):
        compress_qwen35_v3(args.v3_dir, lora_rank=args.lora_rank)

    if args.action in ("verify-parity", "all"):
        res = verify_v3_parity(args.v3_dir)
        out = os.path.join(WORKSPACE_DIR, "artifacts", "qwen35_v3_layer_parity.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print("Saved:", out)

    if args.action in ("eval-v3", "all"):
        res = evaluate_qwen35_v3(args.v3_dir, prompts=prompts, max_new_tokens=args.max_new_tokens, force_streaming=args.force_streaming)
        mode_tag = res["decode"]["mode"]
        out = os.path.join(WORKSPACE_DIR, "artifacts", f"qwen35_v3_eval_{mode_tag}.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print("Saved:", out)
        print(json.dumps(res, indent=2))

    if args.action in ("bench-speed-v3", "all"):
        res = bench_speed_v3(args.v3_dir)
        out = os.path.join(WORKSPACE_DIR, "artifacts", "qwen35_v3_layer_speed.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print("Saved:", out)


if __name__ == "__main__":
    main()
