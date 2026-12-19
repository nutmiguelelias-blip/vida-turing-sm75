"""
vida_turing_v2.py - Motor VIDA-Turing v2 (6 kernels CUDA sm_75 fusionados + embed/lm_head INT4 4.25 bpw)
para NVIDIA GeForce GTX 1650 (TU117, sm_75, 4096 MiB VRAM, 50 W TGP).

Funcionalidades:
  1. compress-embed-int4 : Comprime embed_tokens [248320, 2560] a INT4 impar {-15..+15} (4.25 bpw, g=64, 322.07 MiB)
                           guardando compressed_qwen35_4b/vida/embed_and_norm_int4.pt sin tocar el v1.
  2. verify-parity       : Valida paridad numerica end-to-end (prefill + 5 pasos decode) entre capa v1 PyTorch y
                           capa v2 con los 6 kernels CUDA sm_75 fusionados (Layer 0 GatedDeltaNet + Layer 3 FullAttn).
  3. eval-v2             : Evalua las 32 capas completas de Qwen/Qwen3.5-4B contra referencia BF16 cacheada
                           (perplejidad, KL, MSE logits, coseno, Top-1/Top-5) + benchmark real de tokens/s y perfilado.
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
    _CUBIN_RT as _CUBIN_V1,
    _load_qwen35_index_and_config,
    _map_key_to_causallm,
    _set_submodule_attr,
    vida_dequant_gpu,
    vida_dequant_rows_cpu,
)


# =============================================================================
# 1. Compresion y lookup INT4 impar {-15,-13,...,-1,+1,...,+15} (4.25 bpw, g=64)
# =============================================================================

_INT4_SHIFTS_LIST = [i * 4 for i in range(8)]


def int4_compress_pack_gpu(W: torch.Tensor, group_size: int = 64) -> dict:
    """
    Cuantiza W [M, K] a INT4 simetrico impar {-15,-13,...,+15} (4.25 bpw, g=64)
    compatible bit-a-bit con vida_int4_gemv_v2_sm75 en kernels/vida_turing_v2_sm75.cu.
    Procesa en bloques de filas para mantenerse muy por debajo del tope VRAM 0.18.
    """
    assert W.ndim == 2
    M, K = W.shape
    assert K % group_size == 0 and K % 8 == 0
    dev = W.device

    packed_out = torch.empty((M, K // 8), device=dev, dtype=torch.int32)
    scales_out = torch.empty((M, K // group_size), device=dev, dtype=torch.float16)
    shifts = torch.tensor(_INT4_SHIFTS_LIST, device=dev, dtype=torch.int64).view(1, 1, 8)

    row_step = 4096
    for r0 in range(0, M, row_step):
        r1 = min(M, r0 + row_step)
        mc = r1 - r0
        wg = W[r0:r1].to(torch.float32).view(mc, K // group_size, group_size)
        amax = wg.abs().amax(dim=-1, keepdim=True)
        sc = (amax / 15.0).clamp(min=1e-8).to(torch.float16)
        sf = sc.to(torch.float32)
        q = torch.round(wg / (2.0 * sf) + 7.5).clamp(0, 15).to(torch.int64).view(mc, K // 8, 8)
        p64 = torch.sum(q << shifts, dim=-1)
        p32 = torch.where(p64 >= 0x80000000, p64 - 0x100000000, p64).to(torch.int32)
        packed_out[r0:r1] = p32
        scales_out[r0:r1] = sc.squeeze(-1)
        del wg, amax, sc, sf, q, p64, p32

    codes_bytes = packed_out.numel() * 4
    scales_bytes = scales_out.numel() * 2
    total_bytes = codes_bytes + scales_bytes
    return {
        "format": "vida_int4",
        "packed_int4": packed_out,
        "scales": scales_out,
        "M_orig": M,
        "K_orig": K,
        "M_pad": M,
        "K_pad": K,
        "group_size": group_size,
        "codes_bytes": codes_bytes,
        "scales_bytes": scales_bytes,
        "total_bytes": total_bytes,
        "bpw": (total_bytes * 8.0) / (M * K),
    }


def int4_dequant_gpu(mod: dict, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Desempaqueta bloque INT4 impar [M, K//8] int32 + scales [M, K//64] fp16 -> [M, K]."""
    packed = mod["packed_int4"]
    scales = mod["scales"]
    M, wpr = packed.shape
    K = wpr * 8
    gs = mod["group_size"]
    dev = packed.device
    shifts = torch.tensor(_INT4_SHIFTS_LIST, device=dev, dtype=torch.int64).view(1, 1, 8)

    out = torch.empty((M, K), device=dev, dtype=out_dtype)
    row_step = 4096
    for r0 in range(0, M, row_step):
        r1 = min(M, r0 + row_step)
        mc = r1 - r0
        p64 = packed[r0:r1].to(torch.int64) & 0xFFFFFFFF
        q = ((p64.unsqueeze(-1) >> shifts) & 15).reshape(mc, K // gs, gs)
        c = 2.0 * q.to(out_dtype) - 15.0
        sc = scales[r0:r1].to(out_dtype).unsqueeze(-1)
        out[r0:r1] = (c * sc).reshape(mc, K)
        del p64, q, c, sc
    return out[:, : mod["K_orig"]]


def int4_dequant_rows(mod: dict, row_ids: torch.Tensor, out_dtype: torch.dtype = torch.float16) -> torch.Tensor:
    """Lookup rapido de filas INT4 en GPU o CPU (para embed_tokens [248320, 2560])."""
    dev = mod["packed_int4"].device
    ids = row_ids.to(device=dev, dtype=torch.int64)
    flat = ids.reshape(-1)
    gs = mod["group_size"]
    K = mod["K_pad"]
    shifts = torch.tensor(_INT4_SHIFTS_LIST, device=dev, dtype=torch.int64).view(1, 1, 8)

    p64 = mod["packed_int4"][flat].to(torch.int64) & 0xFFFFFFFF
    q = ((p64.unsqueeze(-1) >> shifts) & 15).reshape(flat.numel(), K // gs, gs)
    c = 2.0 * q.to(torch.float32) - 15.0
    sc = mod["scales"][flat].to(torch.float32).unsqueeze(-1)
    emb = (c * sc).reshape(flat.numel(), K)[:, : mod["K_orig"]]
    return emb.view(*row_ids.shape, mod["K_orig"]).to(out_dtype)


# =============================================================================
# 2. Runtime CUDA Driver API para los 6 kernels sm_75 v2
# =============================================================================


class CubinV2Runtime:
    """Cargador y lanzador de bajo overhead para kernels/vida_turing_v2_sm75.cubin via nvcuda.dll."""

    def __init__(self, cubin_path: str):
        self.cubin_path = cubin_path
        self.nvcuda = None
        self.mod = None
        self.fns: dict[str, ctypes.c_void_p] = {}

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

        names = [
            "vida_gemv_v2_sm75",
            "vida_int4_gemv_v2_sm75",
            "qwen35_rmsnorm_sm75",
            "qwen35_silu_mul_sm75",
            "qwen35_conv1d_silu_update_sm75",
            "qwen35_gated_delta_norm_decode_sm75",
        ]
        fns = {}
        for name in names:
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


_CUBIN_V2 = CubinV2Runtime(os.path.join(WORKSPACE_DIR, "kernels", "vida_turing_v2_sm75.cubin"))


# =============================================================================
# 3. Modulos PyTorch fusionados con ctypes pre-enlazados (0 allocs en decode)
# =============================================================================


class VidaLinearV2(nn.Module):
    """Capa lineal VIDA-Turing v2: vida_gemv_v2_sm75 (B<=4) + unpack_to_half+GEMM (prefill)."""

    def __init__(self, mod: dict, bias: Optional[torch.Tensor] = None):
        super().__init__()
        self.mod = mod
        self.in_features = mod["K_orig"]
        self.out_features = mod["M_orig"]
        self.bias = bias
        self.M = mod["M_pad"]
        self.K = mod["K_pad"]

        self.v2_eligible = (
            self.M == self.out_features
            and self.K == self.in_features
            and (self.M % 2 == 0)
            and (self.K % 256 == 0)
            and mod["group_cols"] == 256
            and mod["tile_cols"] == 4
            and mod["packed_int3"].is_cuda
        )

        # Pre-transponer U, V en FP16 contiguo para eliminar overhead en decode
        if mod["U"] is not None and mod["V"] is not None:
            self.V_t_16 = mod["V"].to(torch.float16).t().contiguous()  # [K, r]
            self.U_t_16 = mod["U"].to(torch.float16).t().contiguous()  # [r, M]
        else:
            self.V_t_16 = None
            self.U_t_16 = None

        # Pre-enlazar argumentos ctypes para vida_gemv_v2_sm75 (0 alocacion Python en decode)
        self._y_b1 = None
        if self.v2_eligible and _CUBIN_V2.ensure_loaded():
            self._y_b1 = torch.empty((1, self.M), device=mod["packed_int3"].device, dtype=torch.float16)
            self._p_w = ctypes.c_uint64(mod["packed_int3"].data_ptr())
            self._p_b = ctypes.c_uint64(mod["bitmap"].data_ptr())
            self._p_sl = ctypes.c_uint64(mod["scales_lo"].data_ptr())
            self._p_sh = ctypes.c_uint64(mod["scales_hi"].data_ptr())
            self._p_x = ctypes.c_uint64(0)
            self._p_y = ctypes.c_uint64(self._y_b1.data_ptr())
            self._c_M = ctypes.c_int(self.M)
            self._c_K = ctypes.c_int(self.K)
            self._args_v2 = (ctypes.c_void_p * 8)(
                ctypes.addressof(self._p_w),
                ctypes.addressof(self._p_b),
                ctypes.addressof(self._p_sl),
                ctypes.addressof(self._p_sh),
                ctypes.addressof(self._p_x),
                ctypes.addressof(self._p_y),
                ctypes.addressof(self._c_M),
                ctypes.addressof(self._c_K),
            )
            self._grid_x = ((self.M // 2) + 3) // 4
        else:
            self._args_v2 = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, self.in_features)
        n_tok = x2d.shape[0]

        if self._args_v2 is not None and n_tok == 1 and x2d.is_cuda:
            x_16 = x2d if (x2d.dtype == torch.float16 and x2d.is_contiguous()) else x2d.to(torch.float16).contiguous()
            out = self._y_b1
            self._p_x.value = x_16.data_ptr()
            self._p_y.value = out.data_ptr()
            stream_ptr = torch.cuda.current_stream(x_16.device).cuda_stream
            _CUBIN_V2.launch("vida_gemv_v2_sm75", self._grid_x, 1, 1, 128, 1, 1, self._args_v2, stream_ptr)
            if self.V_t_16 is not None:
                t = torch.mm(x_16, self.V_t_16)
                out.addmm_(t, self.U_t_16)
            if self.bias is not None:
                out = out + self.bias.to(torch.float16)
            res = out if x.dtype == torch.float16 else out.to(x.dtype)
            return res.view(*orig_shape, self.out_features)

        if self._args_v2 is not None and n_tok <= 4 and x2d.is_cuda:
            x_16 = x2d.to(torch.float16).contiguous()
            out = torch.empty((n_tok, self.M), device=x_16.device, dtype=torch.float16)
            self._p_x.value = x_16.data_ptr()
            self._p_y.value = out.data_ptr()
            stream_ptr = torch.cuda.current_stream(x_16.device).cuda_stream
            _CUBIN_V2.launch("vida_gemv_v2_sm75", self._grid_x, n_tok, 1, 128, 1, 1, self._args_v2, stream_ptr)
            if self.V_t_16 is not None:
                out.addmm_(torch.mm(x_16, self.V_t_16), self.U_t_16)
            if self.bias is not None:
                out = out + self.bias.to(torch.float16)
            return out.to(x.dtype).reshape(*orig_shape, self.out_features)

        # Prefill (n_tok > 4): unpack cubin + FP16 (<=16) o FP32 (>16, 2.97 TFLOPS en TU117)
        use_fp16 = n_tok <= 16
        compute_dtype = torch.float16 if use_fp16 else torch.float32
        if self.v2_eligible and _CUBIN_V1.ensure_loaded():
            W_base = _CUBIN_V1.unpack_to_half(self.mod).to(compute_dtype)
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


class FastQwen35RMSNorm(nn.Module):
    """Qwen3_5RMSNorm zero-centered acelerado con qwen35_rmsnorm_sm75 (52x mas rapido)."""

    def __init__(self, weight_fp16: torch.Tensor, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(weight_fp16.to(torch.float16).contiguous(), requires_grad=False)
        self.eps = float(eps)
        self.H = int(self.weight.numel())
        self._buf_b1 = torch.empty((1, self.H), device=self.weight.device, dtype=torch.float16) if self.weight.is_cuda else None
        self._p_x = ctypes.c_uint64(0)
        self._p_w = ctypes.c_uint64(self.weight.data_ptr())
        self._p_y = ctypes.c_uint64(self._buf_b1.data_ptr() if self._buf_b1 is not None else 0)
        self._c_H = ctypes.c_int(self.H)
        self._c_eps = ctypes.c_float(self.eps)
        self._args = (ctypes.c_void_p * 5)(
            ctypes.addressof(self._p_x),
            ctypes.addressof(self._p_w),
            ctypes.addressof(self._p_y),
            ctypes.addressof(self._c_H),
            ctypes.addressof(self._c_eps),
        )
        self._ready = self.weight.is_cuda and _CUBIN_V2.ensure_loaded()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._ready and x.is_cuda and x.dtype == torch.float16:
            xc = x if x.is_contiguous() else x.contiguous()
            n_tok = xc.numel() // self.H
            if n_tok == 1:
                out = self._buf_b1
            else:
                out = torch.empty_like(xc)
            self._p_x.value = xc.data_ptr()
            self._p_y.value = out.data_ptr()
            stream_ptr = torch.cuda.current_stream(xc.device).cuda_stream
            _CUBIN_V2.launch("qwen35_rmsnorm_sm75", n_tok, 1, 1, 256, 1, 1, self._args, stream_ptr)
            return out.view(x.shape)
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        out = out * (1.0 + self.weight.float())
        return out.type_as(x)


class FastQwen35MLP(nn.Module):
    """Envuelve Qwen3_5MLP para fusionar SiLU(gate) * up con qwen35_silu_mul_sm75 en decode."""

    def __init__(self, mlp_mod: nn.Module):
        super().__init__()
        self.gate_proj = mlp_mod.gate_proj
        self.up_proj = mlp_mod.up_proj
        self.down_proj = mlp_mod.down_proj
        self.act_fn = mlp_mod.act_fn
        self.N = int(self.gate_proj.out_features)
        dev = self.gate_proj.mod["packed_int3"].device if hasattr(self.gate_proj, "mod") else next(self.parameters()).device
        self._mid_b1 = torch.empty((1, 1, self.N), device=dev, dtype=torch.float16)
        self._p_g = ctypes.c_uint64(0)
        self._p_u = ctypes.c_uint64(0)
        self._p_o = ctypes.c_uint64(self._mid_b1.data_ptr())
        self._c_N = ctypes.c_int(self.N)
        self._args = (ctypes.c_void_p * 4)(
            ctypes.addressof(self._p_g),
            ctypes.addressof(self._p_u),
            ctypes.addressof(self._p_o),
            ctypes.addressof(self._c_N),
        )
        self._gx = (self.N + 255) // 256
        self._ready = dev.type == "cuda" and _CUBIN_V2.ensure_loaded()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = self.gate_proj(x)
        u = self.up_proj(x)
        if self._ready and x.shape[0] == 1 and x.shape[1] == 1 and g.dtype == torch.float16 and u.dtype == torch.float16:
            gc_t = g if g.is_contiguous() else g.contiguous()
            uc_t = u if u.is_contiguous() else u.contiguous()
            self._p_g.value = gc_t.data_ptr()
            self._p_u.value = uc_t.data_ptr()
            stream_ptr = torch.cuda.current_stream(x.device).cuda_stream
            _CUBIN_V2.launch("qwen35_silu_mul_sm75", self._gx, 1, 1, 256, 1, 1, self._args, stream_ptr)
            return self.down_proj(self._mid_b1)
        return self.down_proj(self.act_fn(g) * u)


class FastQwen35GatedDeltaNet(nn.Module):
    """
    Envuelve Qwen3_5GatedDeltaNet:
      - Prefill (seq_len > 1 o primer paso sin cache): usa el camino original exacto.
      - Decode (seq_len == 1, cache inicializado): usa qwen35_conv1d_silu_update_sm75 +
        qwen35_gated_delta_norm_decode_sm75 (36x mas rapido que PyTorch!).
    """

    def __init__(self, orig_mod: nn.Module):
        super().__init__()
        self.orig = orig_mod
        self.layer_idx = orig_mod.layer_idx
        self.key_dim = orig_mod.key_dim
        self.value_dim = orig_mod.value_dim
        self.conv_dim = orig_mod.conv_dim
        self.num_k_heads = orig_mod.num_k_heads
        self.num_v_heads = orig_mod.num_v_heads
        self.eps = float(orig_mod.layer_norm_epsilon)

        dev = orig_mod.A_log.device
        self._conv_w_2d = orig_mod.conv1d.weight.squeeze(1).to(torch.float16).contiguous()
        self._A_log_f32 = orig_mod.A_log.to(torch.float32).contiguous()
        self._dt_bias_f32 = orig_mod.dt_bias.to(torch.float32).contiguous()
        self._norm_w_16 = orig_mod.norm.weight.to(torch.float16).contiguous()

        # Pre-alocar buffers B=1 para conv1d y GDN output
        self._qkv_conv_buf = torch.empty((self.conv_dim,), device=dev, dtype=torch.float16)
        self._gdn_out_buf = torch.empty((1, 1, self.value_dim), device=dev, dtype=torch.float16)

        # Pre-enlazar args ctypes conv1d
        self._p_cx = ctypes.c_uint64(0)
        self._p_cst = ctypes.c_uint64(0)
        self._p_cw = ctypes.c_uint64(self._conv_w_2d.data_ptr())
        self._p_co = ctypes.c_uint64(self._qkv_conv_buf.data_ptr())
        self._c_C = ctypes.c_int(self.conv_dim)
        self._c_SL = ctypes.c_int(4)
        self._args_conv = (ctypes.c_void_p * 6)(
            ctypes.addressof(self._p_cx),
            ctypes.addressof(self._p_cst),
            ctypes.addressof(self._p_cw),
            ctypes.addressof(self._p_co),
            ctypes.addressof(self._c_C),
            ctypes.addressof(self._c_SL),
        )
        self._gx_conv = (self.conv_dim + 255) // 256

        # Pre-enlazar args ctypes GatedDeltaNet + RMSNormGated fusionado
        self._p_qkv = ctypes.c_uint64(self._qkv_conv_buf.data_ptr())
        self._p_z = ctypes.c_uint64(0)
        self._p_a = ctypes.c_uint64(0)
        self._p_b = ctypes.c_uint64(0)
        self._p_A = ctypes.c_uint64(self._A_log_f32.data_ptr())
        self._p_dt = ctypes.c_uint64(self._dt_bias_f32.data_ptr())
        self._p_nw = ctypes.c_uint64(self._norm_w_16.data_ptr())
        self._p_S = ctypes.c_uint64(0)
        self._p_out = ctypes.c_uint64(self._gdn_out_buf.data_ptr())
        self._c_kd = ctypes.c_int(self.key_dim)
        self._c_nkh = ctypes.c_int(self.num_k_heads)
        self._c_nvh = ctypes.c_int(self.num_v_heads)
        self._c_eps = ctypes.c_float(self.eps)
        self._args_gdn = (ctypes.c_void_p * 13)(
            ctypes.addressof(self._p_qkv),
            ctypes.addressof(self._p_z),
            ctypes.addressof(self._p_a),
            ctypes.addressof(self._p_b),
            ctypes.addressof(self._p_A),
            ctypes.addressof(self._p_dt),
            ctypes.addressof(self._p_nw),
            ctypes.addressof(self._p_S),
            ctypes.addressof(self._p_out),
            ctypes.addressof(self._c_kd),
            ctypes.addressof(self._c_nkh),
            ctypes.addressof(self._c_nvh),
            ctypes.addressof(self._c_eps),
        )
        self._ready = (
            dev.type == "cuda"
            and _CUBIN_V2.ensure_loaded()
            and orig_mod.head_k_dim == 128
            and orig_mod.head_v_dim == 128
            and orig_mod.conv_kernel_size == 4
            and orig_mod.conv1d.bias is None
        )

    def forward(self, hidden_states: torch.Tensor, cache=None, attention_mask=None, **kwargs):
        if (
            self._ready
            and cache is not None
            and attention_mask is None
            and hidden_states.shape[0] == 1
            and hidden_states.shape[1] == 1
            and hidden_states.dtype == torch.float16
            and not cache.is_recording_past(self.layer_idx)
        ):
            conv_state = cache.get_conv_state(self.layer_idx, state_idx=0)
            rec_state = cache.get_recurrent_state(self.layer_idx, state_idx=0)
            if (
                conv_state is not None
                and rec_state is not None
                and conv_state.dtype == torch.float16
                and conv_state.is_contiguous()
                and rec_state.dtype == torch.float32
                and rec_state.is_contiguous()
            ):
                orig = self.orig
                qkv = orig.in_proj_qkv(hidden_states)  # [1, 1, 8192] fp16
                z = orig.in_proj_z(hidden_states)      # [1, 1, 4096] fp16
                b = orig.in_proj_b(hidden_states)      # [1, 1, 32] fp16
                a = orig.in_proj_a(hidden_states)      # [1, 1, 32] fp16

                cache.increase_count(self.layer_idx, 0)
                stream_ptr = torch.cuda.current_stream(hidden_states.device).cuda_stream

                self._p_cx.value = qkv.data_ptr()
                self._p_cst.value = conv_state.data_ptr()
                self._c_SL.value = int(conv_state.shape[-1])
                _CUBIN_V2.launch("qwen35_conv1d_silu_update_sm75", self._gx_conv, 1, 1, 256, 1, 1, self._args_conv, stream_ptr)

                self._p_z.value = z.data_ptr()
                self._p_a.value = a.data_ptr()
                self._p_b.value = b.data_ptr()
                self._p_S.value = rec_state.data_ptr()
                _CUBIN_V2.launch("qwen35_gated_delta_norm_decode_sm75", self.num_v_heads, 1, 1, 128, 1, 1, self._args_gdn, stream_ptr)

                return orig.out_proj(self._gdn_out_buf)

        return self.orig(hidden_states=hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)


class FastInt4LmHead:
    """Proyeccion lm_head INT4 (248320 x 2560, 4.25 bpw) residente en VRAM con vida_int4_gemv_v2_sm75."""

    def __init__(self, embed_mod_gpu: dict):
        self.mod = embed_mod_gpu
        self.M = embed_mod_gpu["M_pad"]
        self.K = embed_mod_gpu["K_pad"]
        dev = embed_mod_gpu["packed_int4"].device
        self._y_b1 = torch.empty((1, self.M), device=dev, dtype=torch.float16)
        self._p_w = ctypes.c_uint64(embed_mod_gpu["packed_int4"].data_ptr())
        self._p_s = ctypes.c_uint64(embed_mod_gpu["scales"].data_ptr())
        self._p_x = ctypes.c_uint64(0)
        self._p_y = ctypes.c_uint64(self._y_b1.data_ptr())
        self._c_M = ctypes.c_int(self.M)
        self._c_K = ctypes.c_int(self.K)
        self._args = (ctypes.c_void_p * 6)(
            ctypes.addressof(self._p_w),
            ctypes.addressof(self._p_s),
            ctypes.addressof(self._p_x),
            ctypes.addressof(self._p_y),
            ctypes.addressof(self._c_M),
            ctypes.addressof(self._c_K),
        )
        self._gx = (self.M + 3) // 4
        assert _CUBIN_V2.ensure_loaded(), "Falta kernels/vida_turing_v2_sm75.cubin"

    def forward_b1(self, x_fp16: torch.Tensor) -> torch.Tensor:
        xc = x_fp16 if (x_fp16.dtype == torch.float16 and x_fp16.is_contiguous()) else x_fp16.to(torch.float16).contiguous()
        self._p_x.value = xc.data_ptr()
        stream_ptr = torch.cuda.current_stream(xc.device).cuda_stream
        _CUBIN_V2.launch("vida_int4_gemv_v2_sm75", self._gx, 1, 1, 128, 1, 1, self._args, stream_ptr)
        return self._y_b1


def load_layer_v2_to_gpu(layer_mod: nn.Module, layer_dict: dict, device: torch.device, fuse_ops: bool = True):
    """Carga una capa VIDA comprimida a GPU usando VidaLinearV2 y fusionando RMSNorm/MLP/GatedDeltaNet."""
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
            assert sub_path.endswith(".weight") and item["format"] == "vida"
            mod_path = sub_path[:-len(".weight")]
            gpu_mod = {mk: (mv.to(device=device, non_blocking=True) if isinstance(mv, torch.Tensor) else mv) for mk, mv in item.items()}
            _set_submodule_attr(layer_mod, mod_path, VidaLinearV2(gpu_mod))

    if fuse_ops:
        layer_mod.input_layernorm = FastQwen35RMSNorm(layer_mod.input_layernorm.weight.data, eps=layer_mod.input_layernorm.eps)
        layer_mod.post_attention_layernorm = FastQwen35RMSNorm(layer_mod.post_attention_layernorm.weight.data, eps=layer_mod.post_attention_layernorm.eps)
        layer_mod.mlp = FastQwen35MLP(layer_mod.mlp)
        if layer_mod.block_type == "linear_attention":
            layer_mod.linear_attn = FastQwen35GatedDeltaNet(layer_mod.linear_attn)
        else:
            layer_mod.self_attn.q_norm = FastQwen35RMSNorm(layer_mod.self_attn.q_norm.weight.data, eps=layer_mod.self_attn.q_norm.eps)
            layer_mod.self_attn.k_norm = FastQwen35RMSNorm(layer_mod.self_attn.k_norm.weight.data, eps=layer_mod.self_attn.k_norm.eps)


# =============================================================================
# 4. Acciones CLI: compress-embed-int4, verify-parity, eval-v2
# =============================================================================


def compress_embed_int4(vida_dir: str, *, standalone: bool = False) -> dict:
    if standalone:
        # La preparación para C11 solo necesita la tabla INT4, sin el informe histórico de v1.
        os.makedirs(vida_dir, exist_ok=True)
        if os.path.lexists(os.path.join(vida_dir, "embed_and_norm_int4.pt")):
            raise FileExistsError("INT4 embedding already exists. Use a fresh directory.")
    guard = init_guarded_cuda(verbose=True)
    dev = torch.device("cuda:0")
    snapshot_dir, cfg, idx = _load_qwen35_index_and_config()
    wm = idx["weight_map"]

    emb_key = "model.language_model.embed_tokens.weight"
    norm_key = "model.language_model.norm.weight"
    t0 = time.perf_counter()

    h_emb = safe_open(os.path.join(snapshot_dir, wm[emb_key]), framework="pt", device="cpu")
    emb_ten = h_emb.get_tensor(emb_key)  # [248320, 2560] BF16
    M, K = emb_ten.shape

    chunk_rows = 16384
    parts_p, parts_s = [], []
    total_mse_acc = 0.0
    total_var_acc = 0.0
    for r0 in range(0, M, chunk_rows):
        r1 = min(M, r0 + chunk_rows)
        sub_gpu = emb_ten[r0:r1].to(device=dev, dtype=torch.float32)
        sub_mod = int4_compress_pack_gpu(sub_gpu, group_size=64)
        rec = int4_dequant_gpu(sub_mod, out_dtype=torch.float32)
        total_mse_acc += float(torch.sum((sub_gpu - rec) ** 2).item())
        total_var_acc += float(torch.sum(sub_gpu ** 2).item())
        parts_p.append(sub_mod["packed_int4"].cpu())
        parts_s.append(sub_mod["scales"].cpu())
        del sub_gpu, sub_mod, rec
        torch.cuda.empty_cache()

    packed_all = torch.cat(parts_p, dim=0)
    scales_all = torch.cat(parts_s, dim=0)
    del parts_p, parts_s, emb_ten

    # Verificar paridad del kernel vida_int4_gemv_v2_sm75 en las primeras 4096 filas reales
    assert _CUBIN_V2.ensure_loaded(), "No se pudo cargar vida_turing_v2_sm75.cubin"
    sub_check = {
        "format": "vida_int4",
        "packed_int4": packed_all[:4096].to(dev),
        "scales": scales_all[:4096].to(dev),
        "M_orig": 4096,
        "K_orig": K,
        "M_pad": 4096,
        "K_pad": K,
        "group_size": 64,
    }
    w_ref = int4_dequant_gpu(sub_check, out_dtype=torch.float32)
    x_t = torch.randn((1, K), device=dev, dtype=torch.float16)
    y_ref = x_t.float() @ w_ref.t()
    lm_chk = FastInt4LmHead(sub_check)
    y_cu = lm_chk.forward_b1(x_t).float()
    rel_l2 = float(torch.norm(y_cu - y_ref) / torch.norm(y_ref))
    assert rel_l2 < 2e-3, f"INT4 kernel parity mismatch: {rel_l2}"
    del sub_check, w_ref, x_t, y_ref, lm_chk, y_cu
    torch.cuda.empty_cache()

    h_norm = safe_open(os.path.join(snapshot_dir, wm[norm_key]), framework="pt", device="cpu")
    norm_ten = h_norm.get_tensor(norm_key).to(torch.float16).contiguous()

    codes_b = packed_all.numel() * 4
    scales_b = scales_all.numel() * 2
    total_b = codes_b + scales_b
    embed_mod = {
        "format": "vida_int4",
        "packed_int4": packed_all,
        "scales": scales_all,
        "M_orig": M,
        "K_orig": K,
        "M_pad": M,
        "K_pad": K,
        "group_size": 64,
        "codes_bytes": codes_b,
        "scales_bytes": scales_b,
        "total_bytes": total_b,
        "bpw": (total_b * 8.0) / (M * K),
    }
    norm_entry = {"format": "raw", "tensor": norm_ten, "total_bytes": norm_ten.numel() * 2}
    out_path = os.path.join(vida_dir, "embed_and_norm_int4.pt")
    if standalone:
        with open(out_path, "xb") as stream:
            torch.save({emb_key: embed_mod, norm_key: norm_entry}, stream)
        return {"saved_path": out_path, "embed_int4_bytes": total_b,
                "kernel_parity_rel_l2": round(rel_l2, 6)}
    torch.save({emb_key: embed_mod, norm_key: norm_entry}, out_path)

    # Contabilidad combinada v2 usando manifest.json existente
    with open(os.path.join(vida_dir, "manifest.json"), "r", encoding="utf-8") as f:
        man_v1 = json.load(f)
    v1_emb_dict = torch.load(os.path.join(vida_dir, "embed_and_norm.pt"), map_location="cpu", weights_only=False)
    v1_emb_bytes = v1_emb_dict[emb_key]["total_bytes"]
    del v1_emb_dict

    v2_text_bytes = man_v1["text_compressed_bytes"] - v1_emb_bytes + total_b
    v2_text_bpw = (v2_text_bytes * 8.0) / man_v1["text_params"]
    res = {
        "saved_path": out_path,
        "embed_shape": [M, K],
        "embed_int4_bytes": total_b,
        "embed_int4_mib": round(total_b / 1048576.0, 2),
        "embed_int4_bpw": round(embed_mod["bpw"], 4),
        "embed_v1_int3_mib": round(v1_emb_bytes / 1048576.0, 2),
        "delta_mib": round((total_b - v1_emb_bytes) / 1048576.0, 2),
        "embed_weight_mse": total_mse_acc / (M * K),
        "embed_rel_l2": round(math.sqrt(total_mse_acc / max(total_var_acc, 1e-12)), 6),
        "kernel_parity_rel_l2": round(rel_l2, 6),
        "v2_text_compressed_bytes": v2_text_bytes,
        "v2_text_gib": round(v2_text_bytes / (1024 ** 3), 4),
        "v2_text_bpw": round(v2_text_bpw, 4),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "guard": guard,
        "vram_after": vram_snapshot(),
    }
    print(json.dumps(res, indent=2))
    return res


def verify_v2_layer_parity(vida_dir: str) -> dict:
    """Verifica paridad numerica (prefill + 5 pasos decode) entre Layer v1 PyTorch y Layer v2 CUDA fusionada."""
    from transformers import Qwen3_5TextConfig
    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5DecoderLayer,
        Qwen3_5TextRotaryEmbedding,
    )
    from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask
    from vida_turing_1650 import _load_layer_dict_to_gpu

    init_guarded_cuda(verbose=True)
    dev = torch.device("cuda:0")
    _, cfg, _ = _load_qwen35_index_and_config()
    text_cfg = Qwen3_5TextConfig(**cfg["text_config"])
    text_cfg._attn_implementation = "sdpa"
    rotary = Qwen3_5TextRotaryEmbedding(text_cfg).to(dev)

    report = {}
    for lid in (0, 3):  # Layer 0 = linear_attention (GatedDeltaNet), Layer 3 = full_attention
        ld = torch.load(os.path.join(vida_dir, f"layer_{lid:02d}.pt"), map_location="cpu", weights_only=False)
        with torch.device("meta"):
            dl_v1 = Qwen3_5DecoderLayer(text_cfg, lid)
            dl_v2 = Qwen3_5DecoderLayer(text_cfg, lid)
        _load_layer_dict_to_gpu(dl_v1, ld, dev)
        load_layer_v2_to_gpu(dl_v2, ld, dev, fuse_ops=True)
        dl_v1.eval()
        dl_v2.eval()

        c1 = DynamicCache(config=text_cfg)
        c2 = DynamicCache(config=text_cfg)
        b_type = text_cfg.layer_types[lid]

        torch.manual_seed(1234 + lid)
        # Prefill 8 tokens
        x_pre = (torch.randn((1, 8, text_cfg.hidden_size), device=dev, dtype=torch.float32) * 0.4).to(torch.float16)
        p_ids = torch.arange(8, device=dev).view(1, 1, -1).expand(4, 1, -1)
        m1 = create_causal_mask(config=text_cfg, inputs_embeds=x_pre, attention_mask=None, cache=c1, position_ids=p_ids[0]) if b_type == "full_attention" else create_recurrent_attention_mask(config=text_cfg, inputs_embeds=x_pre, attention_mask=None, cache=c1, position_ids=p_ids[0])
        m2 = create_causal_mask(config=text_cfg, inputs_embeds=x_pre, attention_mask=None, cache=c2, position_ids=p_ids[0]) if b_type == "full_attention" else create_recurrent_attention_mask(config=text_cfg, inputs_embeds=x_pre, attention_mask=None, cache=c2, position_ids=p_ids[0])
        pe = rotary(x_pre, p_ids[1:])

        with torch.no_grad():
            y1_pre = dl_v1(x_pre, position_embeddings=pe, attention_mask=m1, position_ids=p_ids[0], cache=c1, use_cache=True)
            y2_pre = dl_v2(x_pre, position_embeddings=pe, attention_mask=m2, position_ids=p_ids[0], cache=c2, use_cache=True)
        pre_err = float(torch.norm(y1_pre.float() - y2_pre.float()) / torch.norm(y1_pre.float()))

        # 5 pasos decode B=1
        step_errs = []
        for s in range(5):
            x_d = (torch.randn((1, 1, text_cfg.hidden_size), device=dev, dtype=torch.float32) * 0.4).to(torch.float16)
            p_d = (torch.arange(1, device=dev) + 8 + s).view(1, 1, -1).expand(4, 1, -1)
            pe_d = rotary(x_d, p_d[1:])
            with torch.no_grad():
                y1_d = dl_v1(x_d, position_embeddings=pe_d, attention_mask=None, position_ids=p_d[0], cache=c1, use_cache=True)
                y2_d = dl_v2(x_d, position_embeddings=pe_d, attention_mask=None, position_ids=p_d[0], cache=c2, use_cache=True)
            err = float(torch.norm(y1_d.float() - y2_d.float()) / torch.norm(y1_d.float()))
            step_errs.append(round(err, 6))
            assert err < 5e-3, f"Layer {lid} step {s} parity err too high: {err}"

        report[f"layer_{lid:02d}_{b_type}"] = {
            "prefill_rel_l2": round(pre_err, 6),
            "decode_5steps_rel_l2": step_errs,
            "max_decode_rel_l2": max(step_errs),
            "parity_ok": True,
        }
        del dl_v1, dl_v2, c1, c2, ld
        torch.cuda.empty_cache()

    print(json.dumps(report, indent=2))
    return report


def _release_layer_v2_vram(layer_mod: nn.Module):
    """Libera referencias GPU de una capa v2 en modo streaming_guarded (<= 730 MiB)."""
    for child in list(layer_mod.modules()):
        if isinstance(child, VidaLinearV2):
            child.mod.clear()
            child.V_t_16 = None
            child.U_t_16 = None
            child._y_b1 = None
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


def evaluate_qwen35_v2(
    vida_dir: str,
    prompts: list[str],
    max_new_tokens: int = 32,
    use_int4_embed: bool = True,
    force_streaming: bool = False,
) -> dict:
    """
    Evalua Qwen/Qwen3.5-4B con el motor VIDA-Turing v2 completo en GTX 1650
    (soporta automaticamente resident_full si memory.free >= 2800 MiB, y streaming_guarded <= 730 MiB si < 2800 MiB):
      1. Fidelidad de 32 capas (perplejidad, KL, logit MSE, coseno, Top-1/Top-5) vs REF BF16 cacheado.
      2. Generacion autoregresiva real (tokens/s, ms/tok, desglose de tiempo, VRAM/W/T).
    """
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

    emb_fn = "embed_and_norm_int4.pt" if use_int4_embed else "embed_and_norm.pt"
    emb_dict = torch.load(os.path.join(vida_dir, emb_fn), map_location="cpu", weights_only=False)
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
        lm_head_fast = FastInt4LmHead(embed_mod_gpu) if embed_mod_gpu["format"] == "vida_int4" else None
        for lid in range(n_layers):
            ld = torch.load(os.path.join(vida_dir, f"layer_{lid:02d}.pt"), map_location="cpu", weights_only=False)
            with torch.device("meta"):
                dl = Qwen3_5DecoderLayer(text_cfg, lid)
            load_layer_v2_to_gpu(dl, ld, dev, fuse_ops=True)
            dl.eval()
            layers.append(dl)
            del ld
        torch.cuda.synchronize()
    else:
        for lid in range(n_layers):
            ld = torch.load(os.path.join(vida_dir, f"layer_{lid:02d}.pt"), map_location="cpu", weights_only=False)
            if (psutil.virtual_memory().available / (1024 ** 3)) > 2.5:
                for fk, item in ld.items():
                    for mk, mv in item.items():
                        if isinstance(mv, torch.Tensor):
                            item[mk] = mv.pin_memory()
            cpu_layers.append(ld)

    load_s = time.perf_counter() - t_load0
    emb_fmt = embed_mod_cpu["format"]
    print(f"[V2] Modo={guard['mode']} | embed={emb_fmt} | carga={load_s:.2f}s | {vram_snapshot()}")

    def embed_lookup(ids_cpu: torch.Tensor) -> torch.Tensor:
        if is_resident and embed_mod_gpu is not None and emb_fmt == "vida_int4":
            return int4_dequant_rows(embed_mod_gpu, ids_cpu, out_dtype=torch.float16)
        if emb_fmt == "vida_int4":
            return int4_dequant_rows(embed_mod_cpu, ids_cpu, out_dtype=torch.float16).to(dev)
        return vida_dequant_rows_cpu(embed_mod_cpu, ids_cpu, out_dtype=torch.float16).to(dev)

    def lm_head_argmax_b1(h_last_16: torch.Tensor) -> int:
        if is_resident and lm_head_fast is not None:
            return int(torch.argmax(lm_head_fast.forward_b1(h_last_16).view(-1)).item())
        if is_resident and embed_mod_gpu is not None:
            return int(torch.argmax(_CUBIN_V1.gemv_half2(embed_mod_gpu, h_last_16).view(-1)).item())
        # streaming_guarded: chunks de 32768 filas con vida_int4_gemv_v2_sm75 (~42 MiB VRAM!)
        best_val = -1e30
        best_tok = 0
        vocab_chunk = 32768
        for v0 in range(0, text_cfg.vocab_size, vocab_chunk):
            v1 = min(text_cfg.vocab_size, v0 + vocab_chunk)
            if emb_fmt == "vida_int4":
                sub_gpu = {
                    "format": "vida_int4",
                    "packed_int4": embed_mod_cpu["packed_int4"][v0:v1].to(dev),
                    "scales": embed_mod_cpu["scales"][v0:v1].to(dev),
                    "M_orig": v1 - v0,
                    "K_orig": embed_mod_cpu["K_orig"],
                    "M_pad": v1 - v0,
                    "K_pad": embed_mod_cpu["K_pad"],
                    "group_size": embed_mod_cpu["group_size"],
                }
                lg = FastInt4LmHead(sub_gpu).forward_b1(h_last_16).view(-1)
                del sub_gpu
            else:
                K_e = embed_mod_cpu["K_pad"]
                bpr = (K_e // embed_mod_cpu["tile_cols"]) // 8
                sub_gpu = {
                    "packed_int3": embed_mod_cpu["packed_int3"][v0:v1].to(dev),
                    "bitmap": embed_mod_cpu["bitmap"][(v0 // 2) * bpr : (v1 // 2) * bpr].to(dev),
                    "scales_lo": embed_mod_cpu["scales_lo"][v0 // 2 : v1 // 2].to(dev),
                    "scales_hi": embed_mod_cpu["scales_hi"][v0 // 2 : v1 // 2].to(dev),
                    "U": None, "V": None, "M_orig": v1 - v0, "K_orig": embed_mod_cpu["K_orig"],
                    "M_pad": v1 - v0, "K_pad": K_e, "group_cols": embed_mod_cpu["group_cols"], "tile_cols": embed_mod_cpu["tile_cols"],
                }
                lg = _CUBIN_V1.gemv_half2(sub_gpu, h_last_16).view(-1)
                del sub_gpu
            val, idx_s = torch.max(lg, dim=0)
            if float(val.item()) > best_val:
                best_val = float(val.item())
                best_tok = v0 + int(idx_s.item())
            del lg
            torch.cuda.empty_cache()
        return best_tok

    # --- A. Fidelidad 32 capas sobre los 4 prompts estandar vs REF BF16 cacheado ---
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
            mask_kw = {"config": text_cfg, "inputs_embeds": h, "attention_mask": None, "cache": None, "position_ids": p_ids[0]}
            c_masks = {
                "full_attention": create_causal_mask(**mask_kw),
                "linear_attention": create_recurrent_attention_mask(**mask_kw),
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
                load_layer_v2_to_gpu(layer_mod, cpu_layers[lid], dev, fuse_ops=True)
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
                _release_layer_v2_vram(layer_mod)
                del layer_mod
                torch.cuda.empty_cache()

        for pi, ids in enumerate(input_ids_list):
            h_final = final_norm(h_list[pi]).to(torch.float32)  # [1, T, 2560]
            T_seq = h_final.shape[1]
            V_vocab = text_cfg.vocab_size
            logits_chunks = []
            vocab_chunk = 16384
            emb_src = embed_mod_gpu if (is_resident and embed_mod_gpu is not None) else embed_mod_cpu
            for v0 in range(0, V_vocab, vocab_chunk):
                v1 = min(V_vocab, v0 + vocab_chunk)
                if emb_fmt == "vida_int4":
                    sub_i4 = {
                        "packed_int4": emb_src["packed_int4"][v0:v1].to(dev),
                        "scales": emb_src["scales"][v0:v1].to(dev),
                        "K_orig": emb_src["K_orig"],
                        "group_size": emb_src["group_size"],
                    }
                    w_sub = int4_dequant_gpu(sub_i4, out_dtype=torch.float32)
                    del sub_i4
                else:
                    K_e = emb_src["K_pad"]
                    bpr = (K_e // emb_src["tile_cols"]) // 8
                    sub_v = {
                        "packed_int3": emb_src["packed_int3"][v0:v1].to(dev),
                        "bitmap": emb_src["bitmap"][(v0 // 2) * bpr : (v1 // 2) * bpr].to(dev),
                        "scales_lo": emb_src["scales_lo"][v0 // 2 : v1 // 2].to(dev),
                        "scales_hi": emb_src["scales_hi"][v0 // 2 : v1 // 2].to(dev),
                        "U": None, "V": None, "M_orig": v1 - v0, "K_orig": emb_src["K_orig"],
                        "M_pad": v1 - v0, "K_pad": K_e, "group_cols": emb_src["group_cols"], "tile_cols": emb_src["tile_cols"],
                    }
                    w_sub = _CUBIN_V1.unpack_to_half(sub_v).to(torch.float32)
                    del sub_v
                logits_chunks.append(F.linear(h_final, w_sub).cpu())
                del w_sub
                if not is_resident:
                    torch.cuda.empty_cache()
            logits = torch.cat(logits_chunks, dim=-1).squeeze(0)  # [T, V]
            all_logits.append(logits[-1].clone())
            if T_seq > 1:
                nll = float(F.cross_entropy(logits[:-1, :], ids.squeeze(0)[1:].cpu(), reduction="mean").item())
                all_nll.append(nll)
    torch.cuda.synchronize()
    eval_fwd_ms = (time.perf_counter() - t_fwd0) * 1000.0

    # Comparar contra referencia BF16 cacheada
    ref_cache_path = os.path.join(WORKSPACE_DIR, "artifacts", "qwen35_ref_cache.pt")
    vs_ref = None
    ref_ppl = None
    if os.path.exists(ref_cache_path):
        res_ref = torch.load(ref_cache_path, map_location="cpu", weights_only=False)
        ref_ppl = round(float(res_ref["perplexity"]), 4)
        kls, coss, top1, top5, mses = [], [], [], [], []
        for lq, lr in zip(all_logits, res_ref["last_logits"]):
            p_ref = F.softmax(lr, dim=-1)
            kl = float(torch.sum(p_ref * (F.log_softmax(lr, dim=-1) - F.log_softmax(lq, dim=-1))).item())
            kls.append(kl)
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

    # --- B. Generacion autoregresiva real (B=1) con kernels v2 ---
    cache = DynamicCache(config=text_cfg)
    prompt0 = prompts[0]
    gen_ids = tok(prompt0, return_tensors="pt").input_ids
    prompt_len = int(gen_ids.shape[1])
    pos_buf = torch.zeros((4, 1, 1), device=dev, dtype=torch.long)

    def decode_step_fast(tok_id: int, past_len: int) -> int:
        id_t = torch.tensor([[tok_id]], dtype=torch.long)
        h = embed_lookup(id_t)
        pos_buf.fill_(past_len)
        p_emb = rotary(h, pos_buf[1:])
        p0 = pos_buf[0]
        for lid in range(n_layers):
            if is_resident:
                layer_mod = layers[lid]
            else:
                with torch.device("meta"):
                    layer_mod = Qwen3_5DecoderLayer(text_cfg, lid)
                load_layer_v2_to_gpu(layer_mod, cpu_layers[lid], dev, fuse_ops=True)
                layer_mod.eval()
            h = layer_mod(
                h,
                position_embeddings=p_emb,
                attention_mask=None,
                position_ids=p0,
                cache=cache,
                use_cache=True,
            )
            if not is_resident:
                _release_layer_v2_vram(layer_mod)
                del layer_mod
                torch.cuda.empty_cache()
        h_last = final_norm(h).view(1, -1)
        return lm_head_argmax_b1(h_last)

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
                load_layer_v2_to_gpu(layer_mod, cpu_layers[lid], dev, fuse_ops=True)
                layer_mod.eval()
            h = layer_mod(
                h,
                position_embeddings=pe_pre,
                attention_mask=c_masks[text_cfg.layer_types[lid]],
                position_ids=p_ids_pre[0],
                cache=cache,
                use_cache=True,
            )
            if not is_resident:
                _release_layer_v2_vram(layer_mod)
                del layer_mod
                torch.cuda.empty_cache()
        h_last = final_norm(h[:, -1:, :]).view(1, -1)
        next_tok = lm_head_argmax_b1(h_last)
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

        comp_avg = None
        if is_resident:
            comp = {"embed": 0.0, "rotary": 0.0, "24x_linear_attn": 0.0, "8x_full_attn": 0.0, "32x_mlp": 0.0, "64x_rmsnorm": 0.0, "lm_head": 0.0}
            n_prof = 5
            cur_pos = prompt_len + len(gen_tokens)
            cur_tok = next_tok
            for _ in range(n_prof):
                torch.cuda.synchronize(); t0 = time.perf_counter()
                id_t = torch.tensor([[cur_tok]], dtype=torch.long)
                h = embed_lookup(id_t)
                torch.cuda.synchronize(); comp["embed"] += (time.perf_counter() - t0) * 1000.0

                t0 = time.perf_counter()
                pos_buf.fill_(cur_pos)
                p_emb = rotary(h, pos_buf[1:])
                p0 = pos_buf[0]
                torch.cuda.synchronize(); comp["rotary"] += (time.perf_counter() - t0) * 1000.0

                for layer_mod in layers:
                    res = h
                    t0 = time.perf_counter()
                    h = layer_mod.input_layernorm(h)
                    torch.cuda.synchronize(); comp["64x_rmsnorm"] += (time.perf_counter() - t0) * 1000.0

                    t0 = time.perf_counter()
                    if layer_mod.block_type == "linear_attention":
                        h = layer_mod.linear_attn(h, cache=cache, attention_mask=None)
                        torch.cuda.synchronize(); comp["24x_linear_attn"] += (time.perf_counter() - t0) * 1000.0
                    else:
                        h, _ = layer_mod.self_attn(h, attention_mask=None, position_ids=p0, cache=cache, position_embeddings=p_emb)
                        torch.cuda.synchronize(); comp["8x_full_attn"] += (time.perf_counter() - t0) * 1000.0
                    h = res + h

                    res = h
                    t0 = time.perf_counter()
                    h = layer_mod.post_attention_layernorm(h)
                    torch.cuda.synchronize(); comp["64x_rmsnorm"] += (time.perf_counter() - t0) * 1000.0

                    t0 = time.perf_counter()
                    h = layer_mod.mlp(h)
                    torch.cuda.synchronize(); comp["32x_mlp"] += (time.perf_counter() - t0) * 1000.0
                    h = res + h

                t0 = time.perf_counter()
                h_last = final_norm(h).view(1, -1)
                cur_tok = lm_head_argmax_b1(h_last)
                torch.cuda.synchronize(); comp["lm_head"] += (time.perf_counter() - t0) * 1000.0
                cur_pos += 1

            comp_avg = {k: round(v / n_prof, 3) for k, v in comp.items()}

    steady_ms = decode_ms_list[2:] if len(decode_ms_list) > 4 else decode_ms_list
    mean_dec_ms = float(np.mean(steady_ms)) if steady_ms else prefill_ms
    median_dec_ms = float(np.median(steady_ms)) if steady_ms else prefill_ms
    tok_s = 1000.0 / mean_dec_ms if mean_dec_ms > 0 else 0.0
    tok_s_med = 1000.0 / median_dec_ms if median_dec_ms > 0 else 0.0

    full_ids = torch.cat([gen_ids, torch.tensor([gen_tokens], dtype=torch.long)], dim=1)
    gen_text = tok.decode(full_ids[0], skip_special_tokens=True)
    vs = vram_snapshot()

    out = {
        "engine": "VIDA-Turing v2 (sm_75 6 fused CUDA kernels + INT4 embed/lm_head)" if use_int4_embed else "VIDA-Turing v2 (sm_75 6 fused CUDA kernels + INT3 embed/lm_head)",
        "embed_format": emb_fmt,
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
            "generated_text": gen_text,
            "prompt_tokens": prompt_len,
            "generated_tokens": len(gen_tokens),
            "prefill_ms": round(prefill_ms, 2),
            "decode_mean_ms_per_token": round(mean_dec_ms, 2),
            "decode_median_ms_per_token": round(median_dec_ms, 2),
            "decode_tokens_per_sec_mean": round(tok_s, 3),
            "decode_tokens_per_sec_median": round(tok_s_med, 3),
            "component_breakdown_ms_synced": comp_avg,
        },
        "peak_vram": vs,
        "guard": guard,
    }
    del layers, cpu_layers, embed_mod_gpu, lm_head_fast, cache, final_norm, rotary
    gc.collect()
    torch.cuda.empty_cache()
    return out


def main():
    parser = argparse.ArgumentParser(description="Motor VIDA-Turing v2 para GTX 1650 (sm_75)")
    parser.add_argument("action", choices=["compress-embed-int4", "verify-parity", "eval-v2", "all"])
    parser.add_argument("--vida-dir", default=os.path.join(WORKSPACE_DIR, "compressed_qwen35_4b", "vida"))
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--int3-embed", action="store_true", help="Evaluar v2 manteniendo embed INT3 original")
    parser.add_argument("--standalone", action="store_true", help="Crear solo la tabla INT4 para calibrar sin un modelo v1")
    parser.add_argument("--force-streaming", action="store_true", help="Forzar streaming_guarded <= 730 MiB")
    args = parser.parse_args()

    prompts = [
        "Explain briefly why Turing sm_75 supports INT8 dp4a and FP16 but lacks native BF16 tensor cores.",
        "En ingenieria de sistemas GPU, la diferencia entre ancho de banda de memoria y capacidad de computo consiste en",
        "Write a concise Python function using PyTorch to compute cosine similarity between two tensors:",
        "The capital of France is Paris, and the main physical bottleneck when streaming 4B LLM weights over PCIe Gen3 is",
    ]

    if args.standalone:
        if args.action != "compress-embed-int4":
            parser.error("--standalone requires compress-embed-int4")
        print(json.dumps(compress_embed_int4(args.vida_dir, standalone=True), indent=2))
        return

    if args.action in ("compress-embed-int4", "all"):
        res_c = compress_embed_int4(args.vida_dir)
        out_c = os.path.join(WORKSPACE_DIR, "artifacts", "qwen35_embed_int4_summary.json")
        with open(out_c, "w", encoding="utf-8") as f:
            json.dump(res_c, f, indent=2)
        print("Saved:", out_c)

    if args.action in ("verify-parity", "all"):
        res_p = verify_v2_layer_parity(args.vida_dir)
        out_p = os.path.join(WORKSPACE_DIR, "artifacts", "qwen35_v2_layer_parity.json")
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(res_p, f, indent=2)
        print("Saved:", out_p)

    if args.action in ("eval-v2", "all"):
        res_e = evaluate_qwen35_v2(
            args.vida_dir,
            prompts=prompts,
            max_new_tokens=args.max_new_tokens,
            use_int4_embed=not args.int3_embed,
            force_streaming=args.force_streaming,
        )
        tag = "int3embed" if args.int3_embed else "int4embed"
        mode_tag = res_e["decode"]["mode"]
        out_e = os.path.join(WORKSPACE_DIR, "artifacts", f"qwen35_v2_eval_{mode_tag}_{tag}.json")
        with open(out_e, "w", encoding="utf-8") as f:
            json.dump(res_e, f, indent=2)
        print("Saved:", out_e)
        print(json.dumps(res_e, indent=2))


if __name__ == "__main__":
    main()
