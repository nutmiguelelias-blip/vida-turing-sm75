"""
vida_v41_calibrate.py - Phase 4A de VIDA-Turing v0.4.1 (0 bytes extra, 0 data leakage):
Mejoras cientificas sobre v4.0 (vida_v4_calibrate.py):
  1) Corpus offline ampliado: 128 pasajes x seq_len=128 = 16,384 tokens unicos (N > K=9216,
     eliminando deficit de rango del Hessiano de down_proj), con verificacion programatica de
     0 solapamientos de 4-gramas contra los 4 prompts oficiales Y los 16 pasajes held-out.
  2) Dampening adaptativo por dimension (K<=4096 vs K=9216) habilitado por N=14k-16k.
  3) Refinamiento exacto post-GPTQ en bloque 256 usando el Hessiano condicional de Schur
     H_schur = B @ B^T (B = Hinv_blk^{-1}): barridos de descenso por coordenadas (CD) sobre q_j
     + actualizacion cerrada Full-Hessian WLS de s1 + propagacion exacta Err_blk = (W - W_hat) @ B.
  4) Evaluacion honesta de propagacion hibrida entre capas (quant vs mix_0.5 vs QEP) en L0->L3.
  5) Calibracion 0-byte de embed_and_norm_int4_v4.pt (337,720,320 B exactos, 100% compatible
     con FastInt4LmHead / vida_int4_gemv_v2_sm75) usando h_final real tras las 32 capas.

Acciones CLI:
  - ablate-v41      : Ablacion honesta en L0 + L3 (y acumulacion L0->L3) en split interno 14,336/2,048.
  - compress-v41    : Comprime las 32 capas -> compressed_qwen35_4b/vida_v4_cal_v2/ + calibra INT4 head.
  - verify-and-eval : Paridad v3 + evaluacion dual A/B (4 prompts oficiales + 16 pasajes held-out).
"""

from __future__ import annotations

import argparse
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

from vida_turing_1650 import _load_qwen35_index_and_config, pack_int3_gpu
from vida_turing_v2 import (
    _INT4_SHIFTS_LIST,
    FastInt4LmHead,
    FastQwen35RMSNorm,
    int4_compress_pack_gpu,
    int4_dequant_gpu,
    int4_dequant_rows,
)
from vida_turing_v3 import (
    _release_layer_v3_vram,
    fwht_256_tensor_gpu,
    get_e2b_tables_gpu,
    load_layer_v3_to_gpu,
    verify_v3_parity,
    vida_e2b_compress_matrix_gpu,
)
from vida_v4_calibrate import (
    BENCH_PROMPTS,
    _fast_symmetric_lloyd8_wsse,
    _fit_e2b_group_params_gpu,
    _free_ref_layer,
    _pack_e2b_result,
    _rotate_w_h256_gpu,
    compute_gptq_hinv,
    compute_hessian_rot,
    load_ref_layer_to_gpu,
    run_layer_and_capture_acts,
    run_layer_output_only,
    search_smooth_scale_for_group,
)
from vida_v41_corpus import build_v41_calibration_batches


HELDOUT_CACHE_PATH = os.path.join(WORKSPACE_DIR, "artifacts", "qwen35_heldout_ref_cache.pt")
OFFICIAL_CACHE_PATH = os.path.join(WORKSPACE_DIR, "artifacts", "qwen35_ref_cache.pt")


# =============================================================================
# 1. Rotated-GPTQ + Refinamiento exacto Schur-Hessian CD + Full-Hessian s1 WLS
# =============================================================================


def vida_e2b_compress_v41_gptq_gpu(
    W: torch.Tensor,
    Hinv: torch.Tensor,
    dev: torch.device,
    alphas: tuple[float, ...] = (1.00, 0.90, 0.81, 0.73),
    wls_iters: int = 2,
    cd_sweeps: int = 2,
    hessian_s1_polish: bool = True,
    dynamic_tile_tier: bool = True,
    qep_delta_w_rot: Optional[torch.Tensor] = None,
) -> dict:
    """
    Comprime W [M, K] (K % 256 == 0, CPU o GPU) a formato exacto vida_e2b (0 bytes extra):
      1) Rotacion H_256 (+ correccion opcional QEP en dominio rotado).
      2) Por grupo de 256 cols: ajuste (s1, ladder_idx) con curvatura OBQ + paso GPTQ tile-16.
      3) Refinamiento exacto en bloque 256 contra el Hessiano condicional de Schur:
           B = Hinv_blk^{-1},  H_schur = B @ B^T
         - Barridos alternos forward/backward de Coordinate Descent (CD) sobre q_0..q_255
         - Actualizacion cerrada Full-Hessian WLS de s1 (aceptada solo si baja perdida exacta)
         - Recomputo exacto Err_blk = (W_blk_orig - W_hat_blk) @ B
      4) Propagacion de bloque exacto Err_blk @ Hinv_row[:, 256:] hacia columnas futuras.
    """
    W_rot, M_orig, K_orig, K_pad = _rotate_w_h256_gpu(W, dev=dev)
    assert K_pad == K_orig and Hinv.shape[0] == K_pad
    if qep_delta_w_rot is not None:
        W_rot.add_(qep_delta_w_rot.to(device=dev, dtype=torch.float32))

    n_grp = K_pad // 256
    vals, mids, lads = get_e2b_tables_gpu(dev)
    shifts_sel = torch.arange(0, 32, 2, device=dev, dtype=torch.int64).view(1, 1, 16)
    I_256 = torch.eye(256, device=dev, dtype=torch.float32)

    q_final = torch.empty((M_orig, K_pad), device=dev, dtype=torch.uint8)
    tile_sel_all = torch.empty((M_orig, n_grp), device=dev, dtype=torch.int32)
    scales_s1_all = torch.empty((M_orig, n_grp), device=dev, dtype=torch.float16)
    lidx_all = torch.empty((M_orig, n_grp), device=dev, dtype=torch.uint8)

    fit_chunk = 1024
    do_polish = (cd_sweeps > 0) or hessian_s1_polish

    for g in range(n_grp):
        c0 = g * 256
        c1 = c0 + 256
        W_blk_orig = W_rot[:, c0:c1].clone()  # [M, 256] objetivo compensado al entrar al grupo g
        W_blk = W_blk_orig.clone()
        Hinv_row = Hinv[c0:c1, c0:].to(device=dev, non_blocking=False)  # [256, K - c0] (<= 9 MiB)
        Hinv_blk = Hinv_row[:, :256]  # [256, 256] triangular superior
        hinv_diag = Hinv_blk.diagonal().clamp(min=1e-12)
        h_curv = (1.0 / hinv_diag.square()).reshape(1, 1, 16, 16)

        # 1. Ajuste inicial (s1, ladder_idx, tiers) para el grupo 256
        g_s1 = torch.empty((M_orig,), device=dev, dtype=torch.float16)
        g_lidx = torch.empty((M_orig,), device=dev, dtype=torch.uint8)
        g_tiers = torch.empty((M_orig, 16), device=dev, dtype=torch.int64)
        for r0 in range(0, M_orig, fit_chunk):
            r1 = min(M_orig, r0 + fit_chunk)
            Wt = W_blk[r0:r1].reshape(r1 - r0, 1, 16, 16)
            bs1, blidx, btiers = _fit_e2b_group_params_gpu(
                Wt, h_grp=h_curv, alphas=alphas, wls_iters=wls_iters
            )
            g_s1[r0:r1] = bs1.squeeze(1)
            g_lidx[r0:r1] = blidx.squeeze(1)
            g_tiers[r0:r1] = btiers.squeeze(1)

        s1_f32 = g_s1.to(torch.float32)
        lads_row = lads[g_lidx.to(torch.int64)]  # [M, 4]
        sc_all4 = s1_f32.unsqueeze(1) * lads_row  # [M, 4]

        Err_blk = torch.empty((M_orig, 256), device=dev, dtype=torch.float32)
        q_blk = torch.empty((M_orig, 256), device=dev, dtype=torch.int64)
        W_hat_blk = torch.empty((M_orig, 256), device=dev, dtype=torch.float32)
        h_curv_tiles = h_curv.reshape(16, 16)

        # 2. Paso inicial Rotated-GPTQ tile por tile (16 tiles x 16 cols)
        for t in range(16):
            t0 = t * 16
            t1 = t0 + 16
            if dynamic_tile_tier:
                abs_tile = W_blk[:, t0:t1].abs().unsqueeze(0)
                sc4_t = sc_all4.t().unsqueeze(-1)
                sse4 = _fast_symmetric_lloyd8_wsse(abs_tile, sc4_t, h_curv_tiles[t].view(1, 1, 16))
                tier_t = sse4.argmin(dim=0)
                g_tiers[:, t] = tier_t
            else:
                tier_t = g_tiers[:, t]

            sc_t = sc_all4.gather(1, tier_t.unsqueeze(1)).squeeze(1)
            inv_sc_t = 1.0 / sc_t.clamp(min=1e-12)

            for j in range(t0, t1):
                w_col = W_blk[:, j]
                q_col = torch.bucketize(w_col * inv_sc_t, mids)
                w_hat_col = vals[q_col] * sc_t
                q_blk[:, j] = q_col
                W_hat_blk[:, j] = w_hat_col

                err_col = (w_col - w_hat_col) / hinv_diag[j]
                Err_blk[:, j] = err_col
                if j + 1 < t1:
                    W_blk[:, j + 1 : t1].addr_(err_col, Hinv_blk[j, j + 1 : t1], alpha=-1.0)

            if t1 < 256:
                W_blk[:, t1:256].addmm_(Err_blk[:, t0:t1], Hinv_blk[t0:t1, t1:256], alpha=-1.0)

        # 3. Refinamiento exacto post-GPTQ sobre H_schur = B @ B^T (monotonico en ||Err_blk||_F^2)
        if do_polish:
            B = torch.linalg.solve_triangular(Hinv_blk, I_256, upper=True)  # [256, 256] upper triangular
            H_schur = (B @ B.t()).contiguous()  # [256, 256] SPD
            h_diag = H_schur.diagonal().clamp(min=1e-12)

            ratios_t = lads[g_lidx.to(torch.int64).unsqueeze(1), g_tiers]  # [M, 16]
            ratios_blk = ratios_t.repeat_interleave(16, dim=1)  # [M, 256]
            sc_blk = g_s1.to(torch.float32).unsqueeze(1) * ratios_blk  # [M, 256]

            R = (W_hat_blk - W_blk_orig) @ H_schur  # [M, 256]
            WH = (W_blk_orig @ H_schur) if hessian_s1_polish else None

            def _polish_s1_exact():
                nonlocal g_s1, W_hat_blk, sc_blk, R
                U_blk = vals[q_blk] * ratios_blk  # [M, 256]
                UH = U_blk @ H_schur
                num = (U_blk * WH).sum(dim=1)
                den = (U_blk * UH).sum(dim=1).clamp(min=1e-12)
                s1_cand = (num / den).clamp(min=1e-8).to(torch.float16)
                s1_cand_f = s1_cand.to(torch.float32)

                W_cand = s1_cand_f.unsqueeze(1) * U_blk
                R_cand = (W_cand - W_blk_orig) @ H_schur
                loss_cur = ((W_hat_blk - W_blk_orig) * R).sum(dim=1)
                loss_cand = ((W_cand - W_blk_orig) * R_cand).sum(dim=1)
                better = loss_cand < loss_cur
                if bool(better.any().item()):
                    b2 = better.unsqueeze(1)
                    g_s1 = torch.where(better, s1_cand, g_s1)
                    W_hat_blk = torch.where(b2, W_cand, W_hat_blk)
                    R = torch.where(b2, R_cand, R)
                    sc_blk = g_s1.to(torch.float32).unsqueeze(1) * ratios_blk
                del U_blk, UH, W_cand, R_cand

            for sweep in range(cd_sweeps):
                cols = range(256) if (sweep % 2 == 0) else range(255, -1, -1)
                inv_sc_blk = 1.0 / sc_blk.clamp(min=1e-12)
                for j in cols:
                    old_w = W_hat_blk[:, j]
                    sc_j = sc_blk[:, j]
                    w_star = old_w - R[:, j] / h_diag[j]
                    q_new = torch.bucketize(w_star * inv_sc_blk[:, j], mids)
                    new_w = vals[q_new] * sc_j
                    delta = new_w - old_w
                    q_blk[:, j] = q_new
                    W_hat_blk[:, j] = new_w
                    R.addr_(delta, H_schur[j], alpha=1.0)
                if hessian_s1_polish:
                    _polish_s1_exact()

            if cd_sweeps == 0 and hessian_s1_polish:
                _polish_s1_exact()

            # Recomputar Err_blk exacto consistente con W_hat_blk pulido
            Err_blk = (W_blk_orig - W_hat_blk) @ B
            del B, H_schur, R, WH, ratios_t, ratios_blk, sc_blk

        # 4. Propagar error exacto hacia columnas futuras c1..K
        if c1 < K_pad:
            W_rot[:, c1:].addmm_(Err_blk, Hinv_row[:, 256:], alpha=-1.0)

        q_final[:, c0:c1] = q_blk.to(torch.uint8)
        sel64 = torch.sum(g_tiers << shifts_sel.squeeze(1), dim=-1)
        tile_sel_all[:, g] = torch.where(sel64 >= 0x80000000, sel64 - 0x100000000, sel64).to(torch.int32)
        scales_s1_all[:, g] = g_s1
        lidx_all[:, g] = g_lidx

        del W_blk_orig, W_blk, Hinv_row, Hinv_blk, Err_blk, q_blk, W_hat_blk

    del W_rot
    return _pack_e2b_result(q_final, tile_sel_all, scales_s1_all, lidx_all, M_orig, K_orig, K_pad)


def compute_qep_correction_matrix(
    X_q_cpu: torch.Tensor,
    X_ref_cpu: torch.Tensor,
    Hinv: torch.Tensor,
    dev: torch.device,
    qep_alpha: float = 0.5,
    batch_toks: int = 512,
) -> torch.Tensor:
    """
    Calcula M_qep = qep_alpha * ((2/N) (X_ref_rot - X_q_rot)^T @ X_q_rot) @ (Hinv^T @ Hinv)
    para desplazamiento objetivo QEP: W_rot_target = W_rot + W_rot @ M_qep.
    Para K <= 4096 opera en GPU; para K = 9216 opera en CPU (< 400 MiB RAM, 0 riesgo OOM GPU).
    """
    N, K = X_q_cpu.shape
    keep_on_gpu = K <= 4096
    torch.cuda.empty_cache()
    G_gpu = torch.zeros((K, K), device=dev, dtype=torch.float32)
    for i0 in range(0, N, batch_toks):
        i1 = min(N, i0 + batch_toks)
        xq = X_q_cpu[i0:i1].to(device=dev, dtype=torch.float32)
        xr = X_ref_cpu[i0:i1].to(device=dev, dtype=torch.float32)
        dx = xr - xq
        del xr
        xq_rot = fwht_256_tensor_gpu(xq)
        dx_rot = fwht_256_tensor_gpu(dx)
        del xq, dx
        G_gpu.addmm_(dx_rot.t(), xq_rot)
        del xq_rot, dx_rot

    G_gpu.mul_((2.0 * qep_alpha) / float(N))
    if keep_on_gpu:
        G_acc = G_gpu
    else:
        G_acc = G_gpu.cpu()
        del G_gpu
        torch.cuda.empty_cache()
    # (G_acc @ Hinv^T) @ Hinv sin materializar H^{-1} completo si ya tenemos Hinv
    Hinv_d = Hinv.to(G_acc.device)
    tmp = G_acc @ Hinv_d.t()
    del G_acc
    M_qep = tmp @ Hinv_d
    del tmp
    return M_qep


# =============================================================================
# 2. Compresor calibrado de una capa completa para v0.4.1
# =============================================================================


def compress_layer_v41(
    lid: int,
    b_type: str,
    raw_cpu: dict[str, torch.Tensor],
    acts_cal: dict[str, torch.Tensor],
    dev: torch.device,
    damp_small: float = 0.15,
    damp_large: float = 0.25,
    cd_sweeps: int = 2,
    hessian_s1_polish: bool = True,
    use_smooth_norm: bool = False,
    acts_ref_for_qep: Optional[dict[str, torch.Tensor]] = None,
    qep_alpha: float = 0.0,
) -> tuple[dict, dict]:
    """
    Comprime todos los tensores de la capa `lid` en formato exacto vida_v3 (0 bytes extra).
    Soporta dampening adaptativo (damp_small para K<=4096, damp_large para K>4096),
    refinamiento Schur-CD + Full-Hessian s1, SmoothQuant opcional y QEP opcional.
    """
    prefix = f"model.language_model.layers.{lid}."
    work_w: dict[str, torch.Tensor] = {k: v for k, v in raw_cpu.items()}
    meta: dict = {
        "damp_small": damp_small,
        "damp_large": damp_large,
        "cd_sweeps": cd_sweeps,
        "hessian_s1_polish": hessian_s1_polish,
        "use_smooth_norm": use_smooth_norm,
        "qep_alpha": qep_alpha,
        "used_damp": {},
    }

    if b_type == "linear_attention":
        in_ln_quant_keys = [
            prefix + "linear_attn.in_proj_qkv.weight",
            prefix + "linear_attn.in_proj_z.weight",
        ]
        in_ln_raw_keys = [
            prefix + "linear_attn.in_proj_a.weight",
            prefix + "linear_attn.in_proj_b.weight",
        ]
        attn_out_key = prefix + "linear_attn.out_proj.weight"
    else:
        in_ln_quant_keys = [
            prefix + "self_attn.q_proj.weight",
            prefix + "self_attn.k_proj.weight",
            prefix + "self_attn.v_proj.weight",
        ]
        in_ln_raw_keys = []
        attn_out_key = prefix + "self_attn.o_proj.weight"

    post_ln_quant_keys = [
        prefix + "mlp.gate_proj.weight",
        prefix + "mlp.up_proj.weight",
    ]
    mlp_down_key = prefix + "mlp.down_proj.weight"
    in_ln_key = prefix + "input_layernorm.weight"
    post_ln_key = prefix + "post_attention_layernorm.weight"

    s_in_ln = None
    s_post_ln = None
    if use_smooth_norm:
        s_in_ln, new_in_w, info_in = search_smooth_scale_for_group(
            acts_cal["input_ln"], [work_w[k] for k in in_ln_quant_keys], dev=dev, norm_w_old=work_w[in_ln_key]
        )
        work_w[in_ln_key] = new_in_w
        for k in in_ln_quant_keys + in_ln_raw_keys:
            work_w[k] = (work_w[k].to(torch.float32) * s_in_ln.unsqueeze(0)).to(torch.float32)

        s_post_ln, new_post_w, info_post = search_smooth_scale_for_group(
            acts_cal["post_ln"], [work_w[k] for k in post_ln_quant_keys], dev=dev, norm_w_old=work_w[post_ln_key]
        )
        work_w[post_ln_key] = new_post_w
        for k in post_ln_quant_keys:
            work_w[k] = (work_w[k].to(torch.float32) * s_post_ln.unsqueeze(0)).to(torch.float32)
        meta["smooth"] = {"input_ln": info_in, "post_ln": info_post}
        torch.cuda.empty_cache()

    key_to_group = {k: "input_ln" for k in in_ln_quant_keys}
    key_to_group[attn_out_key] = "attn_out"
    for k in post_ln_quant_keys:
        key_to_group[k] = "post_ln"
    key_to_group[mlp_down_key] = "mlp_down"
    group_scales = {"input_ln": s_in_ln, "attn_out": None, "post_ln": s_post_ln, "mlp_down": None}

    unit_dict: dict = {}
    grouped_quant: dict[str, list[str]] = {"input_ln": [], "attn_out": [], "post_ln": [], "mlp_down": []}
    for key in sorted(work_w.keys()):
        ten = work_w[key]
        should_quant = (ten.ndim == 2 and ten.numel() >= 65536 and min(ten.shape) >= 256 and ten.shape[1] % 256 == 0)
        if should_quant:
            grouped_quant[key_to_group[key]].append(key)
        else:
            keep_dt = torch.float32 if ("A_log" in key or "dt_bias" in key) else torch.float16
            t_cpu = ten.to(keep_dt).contiguous()
            unit_dict[key] = {"format": "raw", "tensor": t_cpu, "total_bytes": t_cpu.numel() * t_cpu.element_size()}

    for gname in ("input_ln", "attn_out", "post_ln", "mlp_down"):
        keys_in_g = grouped_quant[gname]
        if not keys_in_g:
            continue

        X_g = acts_cal[gname]
        K_g = X_g.shape[1]
        d_use = damp_large if K_g > 4096 else damp_small

        H_rot, _ = compute_hessian_rot(X_g, dev=dev, s_eff=group_scales[gname])
        Hinv, used_d = compute_gptq_hinv(H_rot, damp=d_use)
        meta["used_damp"][gname] = used_d
        del H_rot
        torch.cuda.empty_cache()

        M_qep = None
        if qep_alpha > 0.0 and acts_ref_for_qep is not None and group_scales[gname] is None:
            M_qep = compute_qep_correction_matrix(X_g, acts_ref_for_qep[gname], Hinv, dev=dev, qep_alpha=qep_alpha)

        for key in keys_in_g:
            delta_w_rot = None
            if M_qep is not None:
                # delta_W_rot = W_rot @ M_qep
                W_r_tmp, _, _, _ = _rotate_w_h256_gpu(work_w[key], dev=dev)
                if M_qep.is_cuda:
                    delta_w_rot = W_r_tmp @ M_qep
                else:
                    delta_w_rot = (W_r_tmp.cpu() @ M_qep)
                del W_r_tmp
                torch.cuda.empty_cache()

            g_mod = vida_e2b_compress_v41_gptq_gpu(
                work_w[key],
                Hinv=Hinv,
                dev=dev,
                cd_sweeps=cd_sweeps,
                hessian_s1_polish=hessian_s1_polish,
                qep_delta_w_rot=delta_w_rot,
            )
            del delta_w_rot
            unit_dict[key] = {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in g_mod.items()}
            del g_mod
            torch.cuda.empty_cache()

        del Hinv, M_qep
        torch.cuda.empty_cache()

    return unit_dict, meta


# =============================================================================
# 3. Calibracion 0-byte de embed_and_norm_int4_v4.pt (337,720,320 B exactos!)
# =============================================================================


def int4_compress_calibrated_gpu(
    W_cpu: torch.Tensor,
    h_final_cpu: torch.Tensor,
    dev: torch.device,
    mode: str = "dlm_clip_wls",
    gamma: float = 0.15,
    group_size: int = 64,
    alphas: tuple[float, ...] = (1.00, 0.96, 0.92, 0.88, 0.84, 0.80, 0.76),
    wls_iters: int = 2,
) -> dict:
    """
    Comprime embed_tokens [248320, 2560] a INT4 simetrico impar {-15,-13,...,+15} (4.25 bpw, g=64)
    con EXACTAMENTE 0 bytes extra (337,715,200 B para embed + 5,120 B norm = 337,720,320 B) y
    100% compatibilidad binaria con vida_int4_gemv_v2_sm75 (FastInt4LmHead).

    Modos:
      - 'zeroshot'       : baseline v2 (amax/15)
      - 'clip_wls'       : clipping grid + WLS sin ponderar
      - 'dlm_clip_wls'   : ponderacion diagonal w_k = d_lm_k/mean(d_lm) + gamma + clipping grid + WLS
      - 'blk64_gptq'     : 64x64 block-diagonal Hessian GPTQ (con gamma*mean_diag*I para preservar embed_tokens)
                           + clipping grid inicial + WLS
    """
    M, K = W_cpu.shape
    assert K % group_size == 0 and K % 8 == 0
    n_grp = K // group_size
    shifts = torch.tensor(_INT4_SHIFTS_LIST, device=dev, dtype=torch.int64).view(1, 1, 8)

    if mode == "zeroshot":
        parts_p, parts_s = [], []
        for r0 in range(0, M, 16384):
            sub = W_cpu[r0 : min(M, r0 + 16384)].to(device=dev, dtype=torch.float32)
            sm = int4_compress_pack_gpu(sub, group_size=group_size)
            parts_p.append(sm["packed_int4"].cpu())
            parts_s.append(sm["scales"].cpu())
            del sub, sm
            torch.cuda.empty_cache()
        packed_all = torch.cat(parts_p, dim=0)
        scales_all = torch.cat(parts_s, dim=0)
    else:
        # Calcular estadisticas de h_final [N, K] en GPU (K=2560 -> tiny!)
        N = h_final_cpu.shape[0]
        d_lm = torch.zeros((K,), device=dev, dtype=torch.float32)
        H_blk64 = torch.zeros((n_grp, group_size, group_size), device=dev, dtype=torch.float32) if mode == "blk64_gptq" else None
        for i0 in range(0, N, 1024):
            hb = h_final_cpu[i0 : min(N, i0 + 1024)].to(device=dev, dtype=torch.float32)
            d_lm.add_(hb.square().sum(dim=0))
            if H_blk64 is not None:
                hg = hb.reshape(-1, n_grp, group_size).permute(1, 0, 2)  # [40, b, 64]
                H_blk64.baddbmm_(hg.transpose(1, 2), hg)
                del hg
            del hb
        d_lm.div_(float(N))
        mean_d = float(d_lm.mean().clamp(min=1e-8).item())

        if mode == "clip_wls":
            w_grp = torch.ones((1, n_grp, group_size), device=dev, dtype=torch.float32)
            Hinv64 = None
        elif mode == "dlm_clip_wls":
            w_vec = (d_lm / mean_d) + gamma
            w_grp = w_vec.reshape(1, n_grp, group_size)
            Hinv64 = None
        elif mode == "blk64_gptq":
            H_blk64.mul_(2.0 / float(N))
            eye64 = torch.eye(group_size, device=dev, dtype=torch.float32).unsqueeze(0).expand(n_grp, group_size, group_size)
            # Regularizar con gamma * 2 * mean_d (equivale a preservar ||W - W_hat||^2 para embed_tokens!)
            Hd = H_blk64 + (gamma * 2.0 * mean_d) * eye64
            L_rev = torch.linalg.cholesky(Hd.flip(1, 2))
            L_inv = torch.linalg.solve_triangular(L_rev, eye64, upper=False)
            Hinv64 = L_inv.flip(1, 2).contiguous()  # [40, 64, 64] upper triangular
            del H_blk64, Hd, L_rev, L_inv, eye64
            hinv_diag = torch.diagonal(Hinv64, dim1=-2, dim2=-1).clamp(min=1e-12)  # [40, 64]
            w_grp = (1.0 / hinv_diag.square()).unsqueeze(0)  # [1, 40, 64]
        else:
            raise ValueError(f"Unknown INT4 calibration mode: {mode}")

        packed_out = torch.empty((M, K // 8), device="cpu", dtype=torch.int32)
        scales_out = torch.empty((M, n_grp), device="cpu", dtype=torch.float16)

        row_step = 4096
        for r0 in range(0, M, row_step):
            r1 = min(M, r0 + row_step)
            mc = r1 - r0
            wg = W_cpu[r0:r1].to(device=dev, dtype=torch.float32).reshape(mc, n_grp, group_size)
            amax = wg.abs().amax(dim=-1).clamp(min=1e-8)  # [mc, n_grp]

            best_sse = torch.full((mc, n_grp), float("inf"), device=dev, dtype=torch.float32)
            best_sc = torch.empty((mc, n_grp), device=dev, dtype=torch.float16)

            for alpha in alphas:
                sc_16 = (amax * (alpha / 15.0)).clamp(min=1e-8).to(torch.float16)
                sf = sc_16.to(torch.float32).unsqueeze(-1)
                q = torch.round(wg / (2.0 * sf) + 7.5).clamp(0, 15)
                w_hat = (2.0 * q - 15.0) * sf
                sse = (w_grp * (wg - w_hat).square()).sum(dim=-1)
                better = sse < best_sse
                best_sse = torch.where(better, sse, best_sse)
                best_sc = torch.where(better, sc_16, best_sc)
                del sc_16, sf, q, w_hat, sse, better

            # Refinamiento WLS de escala s (con verificacion monotonica FP16)
            for _ in range(wls_iters):
                sf = best_sc.to(torch.float32).unsqueeze(-1)
                q = torch.round(wg / (2.0 * sf) + 7.5).clamp(0, 15)
                c = 2.0 * q - 15.0
                wc = w_grp * c
                s_star = ((wc * wg).sum(dim=-1) / (wc * c).sum(dim=-1).clamp(min=1e-12)).clamp(min=1e-8).to(torch.float16)
                sf_new = s_star.to(torch.float32).unsqueeze(-1)
                q_new = torch.round(wg / (2.0 * sf_new) + 7.5).clamp(0, 15)
                sse_new = (w_grp * (wg - (2.0 * q_new - 15.0) * sf_new).square()).sum(dim=-1)
                better = sse_new < best_sse
                if not bool(better.any().item()):
                    break
                best_sse = torch.where(better, sse_new, best_sse)
                best_sc = torch.where(better, s_star, best_sc)
                del sf, q, c, wc, s_star, sf_new, q_new, sse_new, better

            sf_opt = best_sc.to(torch.float32)  # [mc, n_grp]
            if mode == "blk64_gptq":
                # GPTQ vectorizado en paralelo sobre los 40 grupos de 64 columnas!
                # wg: [mc, 40, 64] -> [40, mc, 64]
                W_g = wg.permute(1, 0, 2).contiguous()  # [40, mc, 64]
                sf_g = sf_opt.t().contiguous()  # [40, mc]
                inv_2sf = 0.5 / sf_g.clamp(min=1e-12)
                q_g = torch.empty((n_grp, mc, group_size), device=dev, dtype=torch.int64)
                hdiag = torch.diagonal(Hinv64, dim1=-2, dim2=-1).clamp(min=1e-12)  # [40, 64]
                for j in range(group_size):
                    w_col = W_g[:, :, j]  # [40, mc]
                    q_col = torch.round(w_col * inv_2sf + 7.5).clamp(0, 15)
                    w_hat_col = (2.0 * q_col - 15.0) * sf_g
                    q_g[:, :, j] = q_col.to(torch.int64)
                    if j + 1 < group_size:
                        err = (w_col - w_hat_col) / hdiag[:, j].unsqueeze(1)  # [40, mc]
                        # W_g[:, :, j+1:] -= err.unsqueeze(-1) * Hinv64[:, j, j+1:].unsqueeze(1)
                        W_g[:, :, j + 1 :].baddbmm_(err.unsqueeze(-1), Hinv64[:, j, j + 1 :].unsqueeze(1), alpha=-1.0)
                q_final = q_g.permute(1, 0, 2).reshape(mc, K // 8, 8)
                del W_g, sf_g, inv_2sf, q_g
            else:
                q_final = torch.round(wg / (2.0 * sf_opt.unsqueeze(-1)) + 7.5).clamp(0, 15).to(torch.int64).reshape(mc, K // 8, 8)

            p64 = torch.sum(q_final << shifts, dim=-1)
            p32 = torch.where(p64 >= 0x80000000, p64 - 0x100000000, p64).to(torch.int32)
            packed_out[r0:r1] = p32.cpu()
            scales_out[r0:r1] = best_sc.cpu()
            del wg, amax, best_sse, best_sc, sf_opt, q_final, p64, p32
            torch.cuda.empty_cache()

        packed_all = packed_out
        scales_all = scales_out
        del d_lm, w_grp, Hinv64
        torch.cuda.empty_cache()

    codes_b = packed_all.numel() * 4
    scales_b = scales_all.numel() * 2
    total_b = codes_b + scales_b
    return {
        "format": "vida_int4",
        "packed_int4": packed_all,
        "scales": scales_all,
        "M_orig": M,
        "K_orig": K,
        "M_pad": M,
        "K_pad": K,
        "group_size": group_size,
        "codes_bytes": codes_b,
        "scales_bytes": scales_b,
        "total_bytes": total_b,
        "bpw": (total_b * 8.0) / (M * K),
    }


def calibrate_and_save_embed_int4_v4(
    out_path: str,
    h_final_train_cpu: torch.Tensor,
    h_final_val_cpu: torch.Tensor,
    dev: torch.device,
) -> dict:
    """
    Ablaciona modos INT4 en el split interno de h_final (nunca en official/heldout!),
    verifica paridad exacta de vida_int4_gemv_v2_sm75 y 337,720,320 B exactos, y guarda el ganador.
    """
    snapshot_dir, _, idx = _load_qwen35_index_and_config()
    wm = idx["weight_map"]
    emb_key = "model.language_model.embed_tokens.weight"
    norm_key = "model.language_model.norm.weight"

    h_emb = safe_open(os.path.join(snapshot_dir, wm[emb_key]), framework="pt", device="cpu")
    emb_bf16 = h_emb.get_tensor(emb_key)  # [248320, 2560] BF16
    M, K = emb_bf16.shape
    h_norm = safe_open(os.path.join(snapshot_dir, wm[norm_key]), framework="pt", device="cpu")
    norm_fp16 = h_norm.get_tensor(norm_key).to(torch.float16).contiguous()

    # Submuestra interna de 128 tokens de h_final_val para medir KL/MSE de logits exactos sobre los 248,320 tokens del vocab
    n_val = h_final_val_cpu.shape[0]
    step = max(1, n_val // 128)
    hv_sub = h_final_val_cpu[::step][:128].to(device=dev, dtype=torch.float32)  # [128, 2560]

    # Logits BF16 de referencia sobre hv_sub (en chunks de vocabulario para < 250 MiB VRAM)
    ref_logits_chunks = []
    ref_w_norm_sq = 0.0
    for v0 in range(0, M, 16384):
        v1 = min(M, v0 + 16384)
        w_sub = emb_bf16[v0:v1].to(device=dev, dtype=torch.float32)
        ref_w_norm_sq += float(w_sub.square().sum().item())
        ref_logits_chunks.append(F.linear(hv_sub, w_sub).cpu())
        del w_sub
    ref_logits = torch.cat(ref_logits_chunks, dim=-1)  # [128, 248320] CPU
    ref_log_probs = F.log_softmax(ref_logits, dim=-1)
    ref_probs = ref_log_probs.exp()
    ref_top1 = torch.argmax(ref_logits, dim=-1)
    del ref_logits_chunks

    candidates = [
        ("zeroshot", 0.0),
        ("clip_wls", 0.0),
        ("dlm_clip_wls", 0.15),
        ("dlm_clip_wls", 0.05),
        ("blk64_gptq", 0.25),
        ("blk64_gptq", 0.10),
    ]

    ablation_rows = []
    best_kl = float("inf")
    best_mod = None
    best_cfg = None

    print("\n=== INT4 Embed/LM-Head Internal-Val Calibration Ablation ===", flush=True)
    for mode, gamma in candidates:
        t0 = time.perf_counter()
        mod_c = int4_compress_calibrated_gpu(emb_bf16, h_final_train_cpu, dev=dev, mode=mode, gamma=gamma)
        dt = time.perf_counter() - t0

        # Evaluar en hv_sub (logits + embed weight rel_l2)
        q_logits_chunks = []
        w_err_sq = 0.0
        for v0 in range(0, M, 16384):
            v1 = min(M, v0 + 16384)
            sub_m = {
                "packed_int4": mod_c["packed_int4"][v0:v1].to(dev),
                "scales": mod_c["scales"][v0:v1].to(dev),
                "K_orig": K,
                "group_size": 64,
            }
            wq = int4_dequant_gpu(sub_m, out_dtype=torch.float32)
            wr = emb_bf16[v0:v1].to(device=dev, dtype=torch.float32)
            w_err_sq += float((wr - wq).square().sum().item())
            q_logits_chunks.append(F.linear(hv_sub, wq).cpu())
            del sub_m, wq, wr
        q_logits = torch.cat(q_logits_chunks, dim=-1)
        q_log_probs = F.log_softmax(q_logits, dim=-1)
        kl = float(torch.sum(ref_probs * (ref_log_probs - q_log_probs), dim=-1).mean().item())
        mse = float(torch.mean((q_logits - ref_logits) ** 2).item())
        top1 = float((torch.argmax(q_logits, dim=-1) == ref_top1).float().mean().item())
        w_rel_l2 = math.sqrt(w_err_sq / max(ref_w_norm_sq, 1e-12))
        del q_logits_chunks, q_logits, q_log_probs
        torch.cuda.empty_cache()

        tag = f"{mode}_g{gamma}" if gamma > 0 else mode
        row = {
            "tag": tag,
            "mode": mode,
            "gamma": gamma,
            "val_logit_kl": round(kl, 6),
            "val_logit_mse": round(mse, 6),
            "val_top1_match": round(top1, 4),
            "embed_weight_rel_l2": round(w_rel_l2, 6),
            "total_bytes": mod_c["total_bytes"] + norm_fp16.numel() * 2,
            "elapsed_s": round(dt, 2),
        }
        ablation_rows.append(row)
        print(
            f"  {tag:24s} | val_KL={kl:.5f} | val_MSE={mse:.5f} | top1={top1:.4f} | "
            f"embed_rel_l2={w_rel_l2:.5f} | bytes={row['total_bytes']} | {dt:.1f}s",
            flush=True,
        )

        # Seleccionar ganador solo si mejora KL y no degrada embed_weight_rel_l2 mas alla del baseline zeroshot (+0.005)
        zs_w = ablation_rows[0]["embed_weight_rel_l2"]
        if kl < best_kl and w_rel_l2 <= zs_w + 0.005:
            best_kl = kl
            best_mod = mod_c
            best_cfg = row
        else:
            del mod_c

    del ref_logits, ref_log_probs, ref_probs, ref_top1, hv_sub, emb_bf16
    gc.collect()
    torch.cuda.empty_cache()

    # Verificar paridad exacta de kernel CUDA vida_int4_gemv_v2_sm75 en las primeras 4096 filas
    sub_chk = {
        "format": "vida_int4",
        "packed_int4": best_mod["packed_int4"][:4096].to(dev),
        "scales": best_mod["scales"][:4096].to(dev),
        "M_orig": 4096, "K_orig": K, "M_pad": 4096, "K_pad": K, "group_size": 64,
    }
    w_ref = int4_dequant_gpu(sub_chk, out_dtype=torch.float32)
    x_t = torch.randn((1, K), device=dev, dtype=torch.float16)
    y_ref = x_t.float() @ w_ref.t()
    y_cu = FastInt4LmHead(sub_chk).forward_b1(x_t).float()
    ker_rel_l2 = float(torch.norm(y_cu - y_ref) / torch.norm(y_ref))
    assert ker_rel_l2 < 2e-3, f"INT4 kernel parity mismatch: {ker_rel_l2}"
    del sub_chk, w_ref, x_t, y_ref, y_cu
    torch.cuda.empty_cache()

    norm_entry = {"format": "raw", "tensor": norm_fp16, "total_bytes": norm_fp16.numel() * 2}
    tot_b = best_mod["total_bytes"] + norm_entry["total_bytes"]
    assert tot_b == 337720320, f"Byte mismatch en embed_and_norm_int4_v4.pt: {tot_b} != 337720320"

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save({emb_key: best_mod, norm_key: norm_entry}, out_path)
    print(f"Saved calibrated INT4 head: {out_path} ({tot_b} B exact, winner={best_cfg['tag']}, kernel_parity={ker_rel_l2:.6f})", flush=True)
    return {
        "saved_path": out_path,
        "total_bytes": tot_b,
        "kernel_parity_rel_l2": round(ker_rel_l2, 6),
        "winner": best_cfg,
        "ablation": ablation_rows,
    }


# =============================================================================
# 4. Self-Check Matematico de Schur-CD + Exact Block-GPTQ Equivalence
# =============================================================================


def run_v41_math_self_checks(dev: torch.device) -> dict:
    """Comprueba identidad exacta Err_blk_gptq == (W_blk_orig - W_hat_blk) @ B y mejora monotonica de Schur-CD."""
    torch.manual_seed(41)
    M, K = 64, 512
    X = torch.randn((1024, K), device=dev, dtype=torch.float32)
    X_rot = fwht_256_tensor_gpu(X)
    H_rot = (2.0 / 1024.0) * (X_rot.t() @ X_rot)
    Hinv, _ = compute_gptq_hinv(H_rot, damp=0.10)
    W = torch.randn((M, K), device=dev, dtype=torch.float32) * 0.04

    # Verificar equivalencia exacta B = Hinv_blk^{-1} en bloque 0
    W_rot, _, _, _ = _rotate_w_h256_gpu(W, dev=dev)
    Hinv_blk = Hinv[:256, :256]
    I_256 = torch.eye(256, device=dev, dtype=torch.float32)
    B = torch.linalg.solve_triangular(Hinv_blk, I_256, upper=True)
    inv_err = float(torch.norm(B @ Hinv_blk - I_256) / torch.norm(I_256))
    assert inv_err < 1e-5, f"B @ Hinv_blk != I: {inv_err}"

    # Comparar perdida de salida Y = X @ W^T con cd_sweeps=0 vs cd_sweeps=2
    from vida_turing_v3 import vida_e2b_dequant_rot_gpu
    Y_ref = X @ W.t()
    m0 = vida_e2b_compress_v41_gptq_gpu(W, Hinv, dev=dev, cd_sweeps=0, hessian_s1_polish=False)
    m2 = vida_e2b_compress_v41_gptq_gpu(W, Hinv, dev=dev, cd_sweeps=2, hessian_s1_polish=True)
    Y0 = X_rot @ vida_e2b_dequant_rot_gpu(m0, out_dtype=torch.float32, include_lora=False).t()
    Y2 = X_rot @ vida_e2b_dequant_rot_gpu(m2, out_dtype=torch.float32, include_lora=False).t()
    e0 = float(torch.norm(Y_ref - Y0) / torch.norm(Y_ref))
    e2 = float(torch.norm(Y_ref - Y2) / torch.norm(Y_ref))
    assert e2 < e0, f"Schur-CD polish no redujo error sintetico: {e2} >= {e0}"
    return {
        "B_inv_rel_err": inv_err,
        "synth_rel_l2_cd0": round(e0, 6),
        "synth_rel_l2_cd2_hs1": round(e2, 6),
        "synth_mse_gain_x": round((e0 / e2) ** 2, 4),
        "all_ok": True,
    }


# =============================================================================
# 5. Accion 1: Ablacion honesta v0.4.1 (L0 + L3 + propagacion acumulada L0->L3)
# =============================================================================


def ablate_v41() -> dict:
    from transformers import AutoTokenizer, Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5DecoderLayer,
        Qwen3_5TextRotaryEmbedding,
    )

    guard = init_guarded_cuda(free_threshold_mib=999999, verbose=True)
    dev = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats(dev)

    self_chk = run_v41_math_self_checks(dev)
    print("[v4.1 Self-Checks]", json.dumps(self_chk), flush=True)

    snapshot_dir, cfg, idx = _load_qwen35_index_and_config()
    text_cfg = Qwen3_5TextConfig(**cfg["text_config"])
    text_cfg._attn_implementation = "sdpa"
    wm = idx["weight_map"]
    handles = {fn: safe_open(os.path.join(snapshot_dir, fn), framework="pt", device="cpu") for fn in set(wm.values())}
    tok = AutoTokenizer.from_pretrained(snapshot_dir, local_files_only=True)
    rotary = Qwen3_5TextRotaryEmbedding(text_cfg).to(dev)

    # Split interno 112x128=14,336 train / 16x128=2,048 val interna (0 overlap con official y heldout!)
    train_ids, val_ids, corpus_meta = build_v41_calibration_batches(
        tok, BENCH_PROMPTS, HELDOUT_CACHE_PATH, seq_len=128, n_train=112, n_val=16
    )
    print("[v4.1 Corpus]", json.dumps(corpus_meta), flush=True)

    emb_w_cpu = handles[wm["model.language_model.embed_tokens.weight"]].get_tensor("model.language_model.embed_tokens.weight")
    H_train_0 = F.embedding(train_ids, emb_w_cpu).to(torch.float16).contiguous()  # [112, 128, 2560]
    H_val_0 = F.embedding(val_ids, emb_w_cpu).to(torch.float16).contiguous()      # [16, 128, 2560]
    del emb_w_cpu
    gc.collect()

    # Part A: Single-layer ablation on L0 (linear_attention) and L3 (full_attention) with N=14,336
    # Config tuple: (tag, d_small, d_large, cd_sweeps, hs1, smooth_norm)
    layer_configs = [
        ("v40_equiv_d0.50_cd0",          0.50, 0.50, 0, False, False),
        ("d_adapt_0.10_0.20_cd0",        0.10, 0.20, 0, False, False),
        ("d_adapt_0.05_0.15_cd0",        0.05, 0.15, 0, False, False),
        ("d_adapt_0.15_0.30_cd0",        0.15, 0.30, 0, False, False),
        ("d_adapt_0.10_0.20_cd1_hs1",    0.10, 0.20, 1, True,  False),
        ("d_adapt_0.10_0.20_cd2_hs1",    0.10, 0.20, 2, True,  False),
        ("d_adapt_0.15_0.30_cd2_hs1",    0.15, 0.30, 2, True,  False),
        ("d_adapt_0.05_0.15_cd2_hs1",    0.05, 0.15, 2, True,  False),
        ("smooth_d0.10_0.20_cd2_hs1",    0.10, 0.20, 2, True,  True),
    ]

    results = {
        "guard": guard,
        "self_checks": self_chk,
        "corpus": corpus_meta,
        "single_layer_ablation": {},
        "cumulative_4layer_propagation": {},
    }

    H_tr = H_train_0
    H_va = H_val_0
    ref_outputs_val = {}
    ref_outputs_train = {}

    for lid in range(4):
        b_type = text_cfg.layer_types[lid]
        layer_ref, raw_cpu = load_ref_layer_to_gpu(text_cfg, lid, wm, handles, dev)
        if lid in (0, 3):
            Y_tr_ref, acts_tr = run_layer_and_capture_acts(layer_ref, b_type, H_tr, text_cfg, rotary, dev, batch_size=4)
            Y_va_ref, _ = run_layer_and_capture_acts(layer_ref, b_type, H_va, text_cfg, rotary, dev, batch_size=4)
        else:
            Y_tr_ref = run_layer_output_only(layer_ref, b_type, H_tr, text_cfg, rotary, dev, batch_size=4)
            Y_va_ref = run_layer_output_only(layer_ref, b_type, H_va, text_cfg, rotary, dev, batch_size=4)
            acts_tr = None
        _free_ref_layer(layer_ref)
        del layer_ref
        torch.cuda.empty_cache()

        ref_outputs_train[lid] = Y_tr_ref
        ref_outputs_val[lid] = Y_va_ref

        if lid in (0, 3):
            lkey = f"layer_{lid:02d}_{b_type}"
            print(f"\n=== v4.1 Single-Layer Ablation {lkey} (N_train=14336, N_val=2048) ===", flush=True)
            rows = []

            # Baseline v3 zero-shot en este mismo split 128-seq para referencia exacta
            t0 = time.perf_counter()
            u_v3 = {}
            for k in sorted(raw_cpu.keys()):
                ten = raw_cpu[k]
                if ten.ndim == 2 and ten.numel() >= 65536 and min(ten.shape) >= 256 and ten.shape[1] % 256 == 0:
                    w_g = ten.to(device=dev, dtype=torch.float32)
                    gm = vida_e2b_compress_matrix_gpu(w_g, lora_rank=0, n_alt_iters=1)
                    u_v3[k] = {mk: (mv.cpu() if isinstance(mv, torch.Tensor) else mv) for mk, mv in gm.items()}
                    del w_g, gm
                else:
                    dt = torch.float32 if ("A_log" in k or "dt_bias" in k) else torch.float16
                    tc = ten.to(dt).contiguous()
                    u_v3[k] = {"format": "raw", "tensor": tc, "total_bytes": tc.numel() * tc.element_size()}
            t_v3 = time.perf_counter() - t0
            with torch.device("meta"):
                dq = Qwen3_5DecoderLayer(text_cfg, lid)
            load_layer_v3_to_gpu(dq, u_v3, dev, fuse_ops=True)
            dq.eval()
            Y_tr_q = run_layer_output_only(dq, b_type, H_tr, text_cfg, rotary, dev, batch_size=4)
            Y_va_q = run_layer_output_only(dq, b_type, H_va, text_cfg, rotary, dev, batch_size=4)
            v3_tr = float(torch.norm(Y_tr_ref.float() - Y_tr_q.float()) / torch.norm(Y_tr_ref.float()))
            v3_va = float(torch.norm(Y_va_ref.float() - Y_va_q.float()) / torch.norm(Y_va_ref.float()))
            v3_cos = float(F.cosine_similarity(Y_va_ref.float().flatten(), Y_va_q.float().flatten(), dim=0).item())
            _release_layer_v3_vram(dq)
            del dq, u_v3, Y_tr_q, Y_va_q
            torch.cuda.empty_cache()
            rows.append({
                "tag": "A_v3_zeroshot",
                "train_rel_l2": round(v3_tr, 6),
                "val_rel_l2": round(v3_va, 6),
                "val_cos": round(v3_cos, 6),
                "compress_s": round(t_v3, 2),
            })
            print(f"  {'A_v3_zeroshot':28s} | val_rel_l2={v3_va:.5f} | train_rel_l2={v3_tr:.5f} | val_cos={v3_cos:.6f} | {t_v3:.1f}s", flush=True)

            for tag, ds, dl, cds, hs1, sm in layer_configs:
                t0 = time.perf_counter()
                ud, _ = compress_layer_v41(
                    lid=lid, b_type=b_type, raw_cpu=raw_cpu, acts_cal=acts_tr, dev=dev,
                    damp_small=ds, damp_large=dl, cd_sweeps=cds, hessian_s1_polish=hs1, use_smooth_norm=sm,
                )
                cs = time.perf_counter() - t0
                with torch.device("meta"):
                    dq = Qwen3_5DecoderLayer(text_cfg, lid)
                load_layer_v3_to_gpu(dq, ud, dev, fuse_ops=True)
                dq.eval()
                Y_tr_q = run_layer_output_only(dq, b_type, H_tr, text_cfg, rotary, dev, batch_size=4)
                Y_va_q = run_layer_output_only(dq, b_type, H_va, text_cfg, rotary, dev, batch_size=4)
                tr_e = float(torch.norm(Y_tr_ref.float() - Y_tr_q.float()) / torch.norm(Y_tr_ref.float()))
                va_e = float(torch.norm(Y_va_ref.float() - Y_va_q.float()) / torch.norm(Y_va_ref.float()))
                va_c = float(F.cosine_similarity(Y_va_ref.float().flatten(), Y_va_q.float().flatten(), dim=0).item())
                _release_layer_v3_vram(dq)
                del dq, ud, Y_tr_q, Y_va_q
                torch.cuda.empty_cache()
                rows.append({
                    "tag": tag,
                    "damp_small": ds,
                    "damp_large": dl,
                    "cd_sweeps": cds,
                    "hessian_s1_polish": hs1,
                    "use_smooth_norm": sm,
                    "train_rel_l2": round(tr_e, 6),
                    "val_rel_l2": round(va_e, 6),
                    "val_cos": round(va_c, 6),
                    "compress_s": round(cs, 2),
                })
                print(f"  {tag:28s} | val_rel_l2={va_e:.5f} | train_rel_l2={tr_e:.5f} | val_cos={va_c:.6f} | {cs:.1f}s", flush=True)

            base_v3 = rows[0]["val_rel_l2"]
            base_v40 = rows[1]["val_rel_l2"]
            for r in rows:
                r["val_err_red_vs_v3_pct"] = round((1.0 - r["val_rel_l2"] / base_v3) * 100.0, 2)
                r["val_mse_gain_vs_v3_x"] = round((base_v3 / max(r["val_rel_l2"], 1e-12)) ** 2, 3)
                r["val_mse_gain_vs_v40_x"] = round((base_v40 / max(r["val_rel_l2"], 1e-12)) ** 2, 3)
            results["single_layer_ablation"][lkey] = rows

        H_tr = Y_tr_ref
        H_va = Y_va_ref
        del raw_cpu, acts_tr
        gc.collect()

    # Seleccionar mejor config single-layer por media geometrica de val_rel_l2 en L0 y L3
    l0_rows = results["single_layer_ablation"]["layer_00_linear_attention"][1:]
    l3_rows = results["single_layer_ablation"]["layer_03_full_attention"][1:]
    best_idx = int(np.argmin([math.sqrt(a["val_rel_l2"] * b["val_rel_l2"]) for a, b in zip(l0_rows, l3_rows)]))
    win_cfg = l0_rows[best_idx]
    results["best_single_layer_config"] = {
        "tag": win_cfg["tag"],
        "damp_small": win_cfg["damp_small"],
        "damp_large": win_cfg["damp_large"],
        "cd_sweeps": win_cfg["cd_sweeps"],
        "hessian_s1_polish": win_cfg["hessian_s1_polish"],
        "use_smooth_norm": win_cfg["use_smooth_norm"],
        "l0_val_rel_l2": l0_rows[best_idx]["val_rel_l2"],
        "l3_val_rel_l2": l3_rows[best_idx]["val_rel_l2"],
    }
    print("\n[Best single-layer config]", json.dumps(results["best_single_layer_config"]), flush=True)

    # Part B: Cumulative 4-layer propagation test (L0->L1->L2->L3) comparing quant vs mix_0.5 vs qep_0.5
    print("\n=== v4.1 Cumulative 4-Layer Propagation Ablation (L0->L3 on 2048 internal val tokens) ===", flush=True)
    for prop_mode in ("quant", "mix_0.5", "qep_0.5", "bf16"):
        H_tr_q = H_train_0
        H_va_q = H_val_0
        H_tr_ref = H_train_0
        per_layer_cum_val = []
        t_p0 = time.perf_counter()

        for lid in range(4):
            b_type = text_cfg.layer_types[lid]
            layer_ref, raw_cpu = load_ref_layer_to_gpu(text_cfg, lid, wm, handles, dev)

            if prop_mode == "quant":
                _, acts_cal = run_layer_and_capture_acts(layer_ref, b_type, H_tr_q, text_cfg, rotary, dev, batch_size=4)
                acts_ref = None
                q_alpha = 0.0
            elif prop_mode == "bf16":
                _, acts_cal = run_layer_and_capture_acts(layer_ref, b_type, H_tr_ref, text_cfg, rotary, dev, batch_size=4)
                acts_ref = None
                q_alpha = 0.0
            elif prop_mode == "mix_0.5":
                H_mix = (0.5 * H_tr_ref.float() + 0.5 * H_tr_q.float()).to(torch.float16)
                _, acts_cal = run_layer_and_capture_acts(layer_ref, b_type, H_mix, text_cfg, rotary, dev, batch_size=4)
                del H_mix
                acts_ref = None
                q_alpha = 0.0
            elif prop_mode == "qep_0.5":
                _, acts_cal = run_layer_and_capture_acts(layer_ref, b_type, H_tr_q, text_cfg, rotary, dev, batch_size=4)
                if lid > 0:
                    _, acts_ref = run_layer_and_capture_acts(layer_ref, b_type, H_tr_ref, text_cfg, rotary, dev, batch_size=4)
                    q_alpha = 0.5
                else:
                    acts_ref = None
                    q_alpha = 0.0

            _free_ref_layer(layer_ref)
            del layer_ref
            torch.cuda.empty_cache()

            ud, _ = compress_layer_v41(
                lid=lid, b_type=b_type, raw_cpu=raw_cpu, acts_cal=acts_cal, dev=dev,
                damp_small=win_cfg["damp_small"], damp_large=win_cfg["damp_large"],
                cd_sweeps=win_cfg["cd_sweeps"], hessian_s1_polish=win_cfg["hessian_s1_polish"],
                use_smooth_norm=win_cfg["use_smooth_norm"],
                acts_ref_for_qep=acts_ref, qep_alpha=q_alpha,
            )
            del acts_cal, acts_ref, raw_cpu

            with torch.device("meta"):
                dq = Qwen3_5DecoderLayer(text_cfg, lid)
            load_layer_v3_to_gpu(dq, ud, dev, fuse_ops=True)
            dq.eval()
            H_tr_q = run_layer_output_only(dq, b_type, H_tr_q, text_cfg, rotary, dev, batch_size=4)
            H_va_q = run_layer_output_only(dq, b_type, H_va_q, text_cfg, rotary, dev, batch_size=4)
            cum_val_err = float(torch.norm(ref_outputs_val[lid].float() - H_va_q.float()) / torch.norm(ref_outputs_val[lid].float()))
            per_layer_cum_val.append(round(cum_val_err, 6))
            _release_layer_v3_vram(dq)
            del dq, ud
            torch.cuda.empty_cache()
            H_tr_ref = ref_outputs_train[lid]

        final_cos = float(F.cosine_similarity(ref_outputs_val[3].float().flatten(), H_va_q.float().flatten(), dim=0).item())
        results["cumulative_4layer_propagation"][prop_mode] = {
            "per_layer_cum_val_rel_l2": per_layer_cum_val,
            "after_L3_cum_val_rel_l2": per_layer_cum_val[-1],
            "after_L3_cum_val_cos": round(final_cos, 6),
            "elapsed_s": round(time.perf_counter() - t_p0, 2),
        }
        print(
            f"  prop={prop_mode:8s} | L0..L3 cum_val_rel_l2={per_layer_cum_val} | L3_cos={final_cos:.6f}",
            flush=True,
        )

    results["peak_vram"] = vram_snapshot()
    out_p = os.path.join(WORKSPACE_DIR, "artifacts", "qwen35_v41_ablation.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("\nSaved v4.1 ablation:", out_p, flush=True)
    return results


# =============================================================================
# 6. Accion 2: Compresion completa 32 capas + calibracion INT4 embed/lm_head
# =============================================================================


def compress_qwen35_v41(
    out_dir: str,
    damp_small: float,
    damp_large: float,
    cd_sweeps: int,
    hessian_s1_polish: bool,
    use_smooth_norm: bool,
    propagate_mode: str,
) -> dict:
    from transformers import AutoTokenizer, Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5DecoderLayer,
        Qwen3_5TextRotaryEmbedding,
    )

    guard = init_guarded_cuda(free_threshold_mib=999999, verbose=True)
    dev = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats(dev)
    os.makedirs(out_dir, exist_ok=True)

    snapshot_dir, cfg, idx = _load_qwen35_index_and_config()
    text_cfg = Qwen3_5TextConfig(**cfg["text_config"])
    text_cfg._attn_implementation = "sdpa"
    n_layers = text_cfg.num_hidden_layers
    wm = idx["weight_map"]
    handles = {fn: safe_open(os.path.join(snapshot_dir, fn), framework="pt", device="cpu") for fn in set(wm.values())}
    tok = AutoTokenizer.from_pretrained(snapshot_dir, local_files_only=True)
    rotary = Qwen3_5TextRotaryEmbedding(text_cfg).to(dev)

    # 128 x 128 = 16,384 tokens unicos (0 leakage contra official + heldout)
    # Guardamos 112 seqs para train de INT4 head y 16 seqs para val interna de INT4 head!
    train_ids, val_ids, corpus_meta = build_v41_calibration_batches(
        tok, BENCH_PROMPTS, HELDOUT_CACHE_PATH, seq_len=128, n_train=112, n_val=16
    )
    all_ids = torch.cat([train_ids, val_ids], dim=0).contiguous()  # [128, 128] = 16,384 tokens
    print(
        f"[v4.1 Compress] N={all_ids.numel()} tok | d_s={damp_small} d_l={damp_large} "
        f"cd={cd_sweeps} hs1={hessian_s1_polish} smooth={use_smooth_norm} prop={propagate_mode}",
        flush=True,
    )

    emb_int4_src = os.path.join(WORKSPACE_DIR, "compressed_qwen35_4b", "vida", "embed_and_norm_int4.pt")
    emb_dict = torch.load(emb_int4_src, map_location="cpu", weights_only=False)
    emb_mod = emb_dict["model.language_model.embed_tokens.weight"]
    norm_mod = emb_dict["model.language_model.norm.weight"]
    emb_params = emb_mod["M_orig"] * emb_mod["K_orig"] + norm_mod["tensor"].numel()
    emb_bytes = emb_mod["total_bytes"] + norm_mod["total_bytes"]
    final_norm_w = norm_mod["tensor"].clone()

    need_ref_stream = propagate_mode in ("bf16", "mix_0.5", "qep_0.5")
    H_q = int4_dequant_rows(emb_mod, all_ids, out_dtype=torch.float16).contiguous()
    if need_ref_stream:
        emb_bf16 = handles[wm["model.language_model.embed_tokens.weight"]].get_tensor("model.language_model.embed_tokens.weight")
        H_ref = F.embedding(all_ids, emb_bf16).to(torch.float16).contiguous()
        del emb_bf16
    else:
        H_ref = None
    del emb_dict, emb_mod, norm_mod
    gc.collect()

    accounting = {
        "mode": "vida_v41_schur_cd_gptq",
        "damp_small": damp_small,
        "damp_large": damp_large,
        "cd_sweeps": cd_sweeps,
        "hessian_s1_polish": hessian_s1_polish,
        "use_smooth_norm": use_smooth_norm,
        "propagate_mode": propagate_mode,
        "calibration_corpus": corpus_meta,
        "lora_rank": 0,
        "global_tables_bytes": 112,
        "embed_int4_bytes": emb_bytes,
        "layers_params": 0,
        "layers_compressed_bytes": 0,
        "layers_codes_bytes": 0,
        "layers_sel_bytes": 0,
        "layers_scales_bytes": 0,
        "layers_lora_bytes": 0,
        "layers_non_quant_bytes": 0,
        "peak_rss_mib": 0.0,
        "layer_rel_l2_vs_ref": [],
    }
    proc = psutil.Process()
    t0 = time.perf_counter()

    for lid in range(n_layers):
        t_l = time.perf_counter()
        b_type = text_cfg.layer_types[lid]
        layer_ref, raw_cpu = load_ref_layer_to_gpu(text_cfg, lid, wm, handles, dev)

        if propagate_mode == "quant":
            H_ref_out_local, acts_cal = run_layer_and_capture_acts(layer_ref, b_type, H_q, text_cfg, rotary, dev, batch_size=4)
            acts_ref_qep = None
            q_alpha = 0.0
        elif propagate_mode == "bf16":
            H_ref_out_local, acts_cal = run_layer_and_capture_acts(layer_ref, b_type, H_ref, text_cfg, rotary, dev, batch_size=4)
            H_ref = H_ref_out_local
            acts_ref_qep = None
            q_alpha = 0.0
        elif propagate_mode == "mix_0.5":
            H_mix = (0.5 * H_ref.float() + 0.5 * H_q.float()).to(torch.float16)
            _, acts_cal = run_layer_and_capture_acts(layer_ref, b_type, H_mix, text_cfg, rotary, dev, batch_size=4)
            del H_mix
            H_ref = run_layer_output_only(layer_ref, b_type, H_ref, text_cfg, rotary, dev, batch_size=4)
            H_ref_out_local = H_ref
            acts_ref_qep = None
            q_alpha = 0.0
        elif propagate_mode == "qep_0.5":
            _, acts_cal = run_layer_and_capture_acts(layer_ref, b_type, H_q, text_cfg, rotary, dev, batch_size=4)
            H_ref_next, acts_ref_qep = run_layer_and_capture_acts(layer_ref, b_type, H_ref, text_cfg, rotary, dev, batch_size=4)
            H_ref = H_ref_next
            H_ref_out_local = H_ref
            q_alpha = 0.5 if lid > 0 else 0.0

        _free_ref_layer(layer_ref)
        del layer_ref
        torch.cuda.empty_cache()

        unit_dict, _ = compress_layer_v41(
            lid=lid, b_type=b_type, raw_cpu=raw_cpu, acts_cal=acts_cal, dev=dev,
            damp_small=damp_small, damp_large=damp_large,
            cd_sweeps=cd_sweeps, hessian_s1_polish=hessian_s1_polish,
            use_smooth_norm=use_smooth_norm,
            acts_ref_for_qep=acts_ref_qep, qep_alpha=q_alpha,
        )
        del acts_cal, acts_ref_qep

        for key, ten in raw_cpu.items():
            accounting["layers_params"] += int(ten.numel())
        for key, item in unit_dict.items():
            accounting["layers_compressed_bytes"] += item["total_bytes"]
            if item["format"] == "vida_e2b":
                accounting["layers_codes_bytes"] += item["codes_bytes"]
                accounting["layers_sel_bytes"] += item["sel_bytes"]
                accounting["layers_scales_bytes"] += item["scales_bytes"]
                accounting["layers_lora_bytes"] += item["lora_bytes"]
            else:
                accounting["layers_non_quant_bytes"] += item["total_bytes"]

        torch.save(unit_dict, os.path.join(out_dir, f"layer_{lid:02d}.pt"))

        # Propagar H_q a traves de la capa cuantizada real (tambien alimenta h_final para calibrar lm_head!)
        with torch.device("meta"):
            dl_q = Qwen3_5DecoderLayer(text_cfg, lid)
        load_layer_v3_to_gpu(dl_q, unit_dict, dev, fuse_ops=True)
        dl_q.eval()
        H_q_next = run_layer_output_only(dl_q, b_type, H_q, text_cfg, rotary, dev, batch_size=4)
        rel_l2 = float(torch.norm(H_ref_out_local.float() - H_q_next.float()) / torch.norm(H_ref_out_local.float()))
        accounting["layer_rel_l2_vs_ref"].append(round(rel_l2, 6))
        _release_layer_v3_vram(dl_q)
        del dl_q, unit_dict, raw_cpu
        if propagate_mode == "quant":
            del H_ref_out_local
        H_q = H_q_next
        gc.collect()
        torch.cuda.empty_cache()

        rss = proc.memory_info().rss / (1024 * 1024)
        if rss > accounting["peak_rss_mib"]:
            accounting["peak_rss_mib"] = round(rss, 1)
        vs = vram_snapshot()
        print(
            f"[v4.1] Layer {lid:02d}/31 ({b_type[:6]}) ({time.perf_counter()-t_l:.1f}s) | "
            f"rel_l2={rel_l2:.5f} | VRAM max={vs['torch_max_allocated_mib']} MiB | free={vs['nvidia_smi_free_mib']} MiB",
            flush=True,
        )

    handles.clear()
    del H_ref
    gc.collect()

    # Calcular h_final [16384, 2560] aplicando final_norm a H_q tras las 32 capas calibradas!
    fn = FastQwen35RMSNorm(final_norm_w.to(dev), eps=text_cfg.rms_norm_eps)
    h_final_parts = []
    with torch.no_grad():
        for b0 in range(0, H_q.shape[0], 16):
            hb = H_q[b0 : min(H_q.shape[0], b0 + 16)].to(device=dev, dtype=torch.float16)
            h_final_parts.append(fn(hb).reshape(-1, text_cfg.hidden_size).cpu())
            del hb
    h_final_all = torch.cat(h_final_parts, dim=0)  # [16384, 2560] fp16
    del H_q, h_final_parts, fn
    gc.collect()
    torch.cuda.empty_cache()

    # Calibrar embed_and_norm_int4_v4.pt usando split interno (14,336 train / 2,048 val interna)
    n_tr_tok = int(train_ids.numel())
    emb_v4_path = os.path.join(out_dir, "embed_and_norm_int4_v4.pt")
    int4_report = calibrate_and_save_embed_int4_v4(
        out_path=emb_v4_path,
        h_final_train_cpu=h_final_all[:n_tr_tok],
        h_final_val_cpu=h_final_all[n_tr_tok:],
        dev=dev,
    )
    del h_final_all
    gc.collect()

    total_text_params = accounting["layers_params"] + emb_params
    total_text_bytes = accounting["layers_compressed_bytes"] + emb_bytes + accounting["global_tables_bytes"]
    assert total_text_bytes == 1774961776, f"Extra VRAM bytes detectados: {total_text_bytes} != 1774961776"

    accounting["total_text_params"] = total_text_params
    accounting["total_text_bytes"] = total_text_bytes
    accounting["total_text_gib"] = round(total_text_bytes / (1024 ** 3), 4)
    accounting["total_text_bpw"] = round((total_text_bytes * 8.0) / total_text_params, 4)
    accounting["layers_only_bpw"] = round((accounting["layers_compressed_bytes"] * 8.0) / accounting["layers_params"], 4)
    accounting["int4_head_calibration"] = int4_report
    accounting["elapsed_s"] = round(time.perf_counter() - t0, 2)
    accounting["guard"] = guard
    accounting["vram_after"] = vram_snapshot()

    man_p = os.path.join(out_dir, "manifest.json")
    with open(man_p, "w", encoding="utf-8") as f:
        json.dump(accounting, f, indent=2)
    print("Saved manifest:", man_p, flush=True)
    return accounting


# =============================================================================
# 7. Accion 3: Paridad + Evaluacion dual A/B (4 prompts oficiales + 16 held-out)
# =============================================================================


def _evaluate_model_on_prompts(
    layers_dir: str,
    prompts: list[str],
    ref_cache: dict,
    embed_mode: str,
    embed_int4_path: Optional[str],
    dev: torch.device,
    is_heldout: bool = False,
) -> dict:
    """
    Evalua 32 capas en streaming estricto (<= 737 MiB) con embed/lm_head configurable:
      - embed_mode == 'int4': usa embed_int4_path (orig o v4 calibrado)
      - embed_mode == 'bf16': usa embed_tokens BF16 exacto (para diagnostico de atribucion)
    """
    from transformers import AutoTokenizer, Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5DecoderLayer,
        Qwen3_5TextRotaryEmbedding,
    )
    from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

    snapshot_dir, cfg, idx = _load_qwen35_index_and_config()
    text_cfg = Qwen3_5TextConfig(**cfg["text_config"])
    text_cfg._attn_implementation = "sdpa"
    n_layers = text_cfg.num_hidden_layers
    tok = AutoTokenizer.from_pretrained(snapshot_dir, local_files_only=True)
    rotary = Qwen3_5TextRotaryEmbedding(text_cfg).to(dev)

    wm = idx["weight_map"]
    if embed_mode == "int4":
        emb_dict = torch.load(embed_int4_path, map_location="cpu", weights_only=False)
        embed_mod_cpu = emb_dict["model.language_model.embed_tokens.weight"]
        norm_w_gpu = emb_dict["model.language_model.norm.weight"]["tensor"].to(device=dev, dtype=torch.float16).contiguous()
        emb_bf16_cpu = None
        del emb_dict
    else:
        h_e = safe_open(os.path.join(snapshot_dir, wm["model.language_model.embed_tokens.weight"]), framework="pt", device="cpu")
        emb_bf16_cpu = h_e.get_tensor("model.language_model.embed_tokens.weight")
        h_n = safe_open(os.path.join(snapshot_dir, wm["model.language_model.norm.weight"]), framework="pt", device="cpu")
        norm_w_gpu = h_n.get_tensor("model.language_model.norm.weight").to(device=dev, dtype=torch.float16).contiguous()
        embed_mod_cpu = None

    final_norm = FastQwen35RMSNorm(norm_w_gpu, eps=text_cfg.rms_norm_eps)
    input_ids_list = [tok(p, return_tensors="pt").input_ids for p in prompts]

    t0 = time.perf_counter()
    with torch.no_grad():
        h_list, p0_list, pe_list, masks_list = [], [], [], []
        for ids in input_ids_list:
            if embed_mode == "int4":
                h = int4_dequant_rows(embed_mod_cpu, ids, out_dtype=torch.float16).to(dev)
            else:
                h = F.embedding(ids, emb_bf16_cpu).to(device=dev, dtype=torch.float16)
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
            ld = torch.load(os.path.join(layers_dir, f"layer_{lid:02d}.pt"), map_location="cpu", weights_only=False)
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

        all_last_logits = []
        per_passage_nll = []
        tok_nll_sum = 0.0
        tok_pred_cnt = 0
        all_pos_top1_hits = 0
        all_pos_top5_hits = 0

        for pi, ids in enumerate(input_ids_list):
            h_final = final_norm(h_list[pi]).to(torch.float32)
            T_seq = h_final.shape[1]
            V_vocab = text_cfg.vocab_size
            logits_chunks = []
            for v0 in range(0, V_vocab, 16384):
                v1 = min(V_vocab, v0 + 16384)
                if embed_mode == "int4":
                    sub_i4 = {
                        "packed_int4": embed_mod_cpu["packed_int4"][v0:v1].to(dev),
                        "scales": embed_mod_cpu["scales"][v0:v1].to(dev),
                        "K_orig": embed_mod_cpu["K_orig"],
                        "group_size": embed_mod_cpu["group_size"],
                    }
                    w_sub = int4_dequant_gpu(sub_i4, out_dtype=torch.float32)
                    del sub_i4
                else:
                    w_sub = emb_bf16_cpu[v0:v1].to(device=dev, dtype=torch.float32)
                logits_chunks.append(F.linear(h_final, w_sub).cpu())
                del w_sub
                torch.cuda.empty_cache()
            logits = torch.cat(logits_chunks, dim=-1).squeeze(0)  # [T, V]
            all_last_logits.append(logits[-1].clone())

            if T_seq > 1:
                tgt = ids.squeeze(0)[1:].cpu()
                nll_mean = float(F.cross_entropy(logits[:-1, :], tgt, reduction="mean").item())
                per_passage_nll.append(round(nll_mean, 5))
                tok_nll_sum += nll_mean * (T_seq - 1)
                tok_pred_cnt += (T_seq - 1)
                if is_heldout and "all_top1_ids" in ref_cache:
                    pred_top1 = torch.argmax(logits[:-1, :], dim=-1)
                    ref_t1 = ref_cache["all_top1_ids"][pi].cpu()
                    ref_t5 = ref_cache["all_top5_ids"][pi].cpu()
                    all_pos_top1_hits += int((pred_top1 == ref_t1).sum().item())
                    all_pos_top5_hits += int((pred_top1.unsqueeze(-1) == ref_t5).any(dim=-1).sum().item())
            del logits, logits_chunks

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    del h_list, p0_list, pe_list, masks_list, final_norm, rotary, embed_mod_cpu, emb_bf16_cpu
    gc.collect()
    torch.cuda.empty_cache()

    mean_nll = float(np.mean(per_passage_nll))
    ppl = math.exp(mean_nll)
    tok_nll = tok_nll_sum / max(tok_pred_cnt, 1)
    tok_ppl = math.exp(tok_nll)

    kls, coss, mses, top1, top5 = [], [], [], [], []
    for lq, lr in zip(all_last_logits, ref_cache["last_logits"]):
        p_ref = F.softmax(lr, dim=-1)
        kls.append(float(torch.sum(p_ref * (F.log_softmax(lr, dim=-1) - F.log_softmax(lq, dim=-1))).item()))
        coss.append(float(F.cosine_similarity(lq, lr, dim=0).item()))
        mses.append(float(torch.mean((lq - lr) ** 2).item()))
        top1.append(int(torch.argmax(lq) == torch.argmax(lr)))
        top5.append(int(int(torch.argmax(lq).item()) in set(torch.topk(lr, 5).indices.tolist())))

    out = {
        "perplexity": round(ppl, 4),
        "mean_nll": round(mean_nll, 5),
        "token_weighted_perplexity": round(tok_ppl, 4),
        "token_weighted_mean_nll": round(tok_nll, 5),
        "reference_bf16_perplexity": round(float(ref_cache["perplexity"]), 4),
        "eval_forward_ms": round(elapsed_ms, 2),
        "vs_ref_last_token": {
            "mean_kl": round(float(np.mean(kls)), 5),
            "mean_logit_mse": round(float(np.mean(mses)), 5),
            "mean_logit_cosine": round(float(np.mean(coss)), 6),
            "top1_match_rate": round(float(np.mean(top1)), 4),
            "top1_in_ref_top5_rate": round(float(np.mean(top5)), 4),
        },
        "per_passage_nll": per_passage_nll,
    }
    if is_heldout and tok_pred_cnt > 0 and "all_top1_ids" in ref_cache:
        out["vs_ref_all_positions"] = {
            "n_predictions": tok_pred_cnt,
            "top1_match_rate": round(all_pos_top1_hits / tok_pred_cnt, 4),
            "top1_in_ref_top5_rate": round(all_pos_top5_hits / tok_pred_cnt, 4),
        }
    return out


def verify_and_eval_v41(cal_v2_dir: str) -> dict:
    # 1. Paridad exacta contra kernels CUDA v3 sin modificar vida_turing_v3.py
    parity = verify_v3_parity(cal_v2_dir)
    par_p = os.path.join(WORKSPACE_DIR, "artifacts", "qwen35_v41_parity.json")
    with open(par_p, "w", encoding="utf-8") as f:
        json.dump(parity, f, indent=2)
    print("Saved v4.1 parity:", par_p, flush=True)

    guard = init_guarded_cuda(free_threshold_mib=999999, verbose=True)
    dev = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats(dev)

    orig_int4 = os.path.join(WORKSPACE_DIR, "compressed_qwen35_4b", "vida", "embed_and_norm_int4.pt")
    v4_int4 = os.path.join(cal_v2_dir, "embed_and_norm_int4_v4.pt")

    # Verificar contabilidad de bytes independiente (32 capas + embed_int4_v4)
    v3_dir = os.path.join(WORKSPACE_DIR, "compressed_qwen35_4b", "vida_v3")
    layer_bytes_v2 = 0
    layer_bytes_v3 = 0
    for lid in range(32):
        d2 = torch.load(os.path.join(cal_v2_dir, f"layer_{lid:02d}.pt"), map_location="cpu", weights_only=False)
        d3 = torch.load(os.path.join(v3_dir, f"layer_{lid:02d}.pt"), map_location="cpu", weights_only=False)
        for k, it in d2.items():
            for mk, mv in it.items():
                if isinstance(mv, torch.Tensor):
                    layer_bytes_v2 += mv.numel() * mv.element_size()
        for k, it in d3.items():
            for mk, mv in it.items():
                if isinstance(mv, torch.Tensor):
                    layer_bytes_v3 += mv.numel() * mv.element_size()
    e_v4 = torch.load(v4_int4, map_location="cpu", weights_only=False)
    emb_bytes_v4 = sum(
        mv.numel() * mv.element_size()
        for it in e_v4.values()
        for mv in it.values()
        if isinstance(mv, torch.Tensor)
    )
    del e_v4
    byte_check = {
        "layers_v41_bytes": layer_bytes_v2,
        "layers_v3_bytes": layer_bytes_v3,
        "delta_layers_bytes": layer_bytes_v2 - layer_bytes_v3,
        "embed_int4_v4_bytes": emb_bytes_v4,
        "total_text_bytes": layer_bytes_v2 + emb_bytes_v4 + 112,
        "zero_extra_bytes_ok": (layer_bytes_v2 == layer_bytes_v3) and (emb_bytes_v4 == 337720320),
    }
    assert byte_check["zero_extra_bytes_ok"], f"Byte check failed: {byte_check}"
    print("[Independent Byte Check]", json.dumps(byte_check), flush=True)

    # 2. Evaluacion A/B en los 4 prompts oficiales
    off_ref = torch.load(OFFICIAL_CACHE_PATH, map_location="cpu", weights_only=False)
    print("\n=== Official 4-Prompt Evaluation ===", flush=True)
    off_orig_emb = _evaluate_model_on_prompts(cal_v2_dir, BENCH_PROMPTS, off_ref, "int4", orig_int4, dev, is_heldout=False)
    print("[Official] v4.1 layers + orig INT4 embed:", json.dumps(off_orig_emb["perplexity"]), off_orig_emb["vs_ref_last_token"], flush=True)
    off_v4_emb = _evaluate_model_on_prompts(cal_v2_dir, BENCH_PROMPTS, off_ref, "int4", v4_int4, dev, is_heldout=False)
    print("[Official] v4.1 layers + v4   INT4 embed:", json.dumps(off_v4_emb["perplexity"]), off_v4_emb["vs_ref_last_token"], flush=True)
    off_bf16_emb = _evaluate_model_on_prompts(cal_v2_dir, BENCH_PROMPTS, off_ref, "bf16", None, dev, is_heldout=False)
    print("[Official] v4.1 layers + BF16 embed     :", json.dumps(off_bf16_emb["perplexity"]), off_bf16_emb["vs_ref_last_token"], flush=True)

    official_report = {
        "v41_dir": cal_v2_dir,
        "byte_check": byte_check,
        "parity": parity,
        "reference_bf16_ppl": round(float(off_ref["perplexity"]), 4),
        "baselines_for_reference": {"v3_zeroshot_ppl": 49.2071, "v40_cal_ppl": 44.6767},
        "v41_layers_plus_orig_int4_embed": off_orig_emb,
        "v41_layers_plus_v4_int4_embed": off_v4_emb,
        "v41_layers_plus_bf16_embed_diagnostic": off_bf16_emb,
        "peak_vram": vram_snapshot(),
        "guard": guard,
    }
    off_p = os.path.join(WORKSPACE_DIR, "artifacts", "qwen35_v41_eval_official.json")
    with open(off_p, "w", encoding="utf-8") as f:
        json.dump(official_report, f, indent=2)
    print("Saved official eval:", off_p, flush=True)

    # 3. Evaluacion A/B en los 16 pasajes held-out del auditor
    ho_ref = torch.load(HELDOUT_CACHE_PATH, map_location="cpu", weights_only=False)
    ho_prompts = list(ho_ref["prompts"])
    print("\n=== Auditor's 16 Held-Out Passages Evaluation ===", flush=True)
    ho_orig_emb = _evaluate_model_on_prompts(cal_v2_dir, ho_prompts, ho_ref, "int4", orig_int4, dev, is_heldout=True)
    print("[Held-out 16] v4.1 layers + orig INT4 embed:", ho_orig_emb["perplexity"], "tok_ppl:", ho_orig_emb["token_weighted_perplexity"], ho_orig_emb["vs_ref_last_token"], flush=True)
    ho_v4_emb = _evaluate_model_on_prompts(cal_v2_dir, ho_prompts, ho_ref, "int4", v4_int4, dev, is_heldout=True)
    print("[Held-out 16] v4.1 layers + v4   INT4 embed:", ho_v4_emb["perplexity"], "tok_ppl:", ho_v4_emb["token_weighted_perplexity"], ho_v4_emb["vs_ref_last_token"], flush=True)
    ho_bf16_emb = _evaluate_model_on_prompts(cal_v2_dir, ho_prompts, ho_ref, "bf16", None, dev, is_heldout=True)
    print("[Held-out 16] v4.1 layers + BF16 embed     :", ho_bf16_emb["perplexity"], "tok_ppl:", ho_bf16_emb["token_weighted_perplexity"], ho_bf16_emb["vs_ref_last_token"], flush=True)

    heldout_report = {
        "v41_dir": cal_v2_dir,
        "heldout_cache_path": HELDOUT_CACHE_PATH,
        "passages_count": len(ho_prompts),
        "reference_bf16_ppl": round(float(ho_ref["perplexity"]), 4),
        "reference_bf16_tok_ppl": round(float(ho_ref["token_weighted_perplexity"]), 4),
        "baselines_for_reference": {
            "v3_zeroshot_ppl": 11.4043,
            "v3_zeroshot_tok_ppl": 7.0857,
            "v40_cal_ppl": 10.0888,
            "v40_cal_tok_ppl": 6.4169,
        },
        "v41_layers_plus_orig_int4_embed": ho_orig_emb,
        "v41_layers_plus_v4_int4_embed": ho_v4_emb,
        "v41_layers_plus_bf16_embed_diagnostic": ho_bf16_emb,
        "peak_vram": vram_snapshot(),
        "guard": guard,
    }
    ho_p = os.path.join(WORKSPACE_DIR, "artifacts", "qwen35_v41_eval_heldout.json")
    with open(ho_p, "w", encoding="utf-8") as f:
        json.dump(heldout_report, f, indent=2)
    print("Saved held-out eval:", ho_p, flush=True)
    return {"official": official_report, "heldout": heldout_report}


def main():
    parser = argparse.ArgumentParser(description="VIDA-Turing v0.4.1 Phase 4A: 16k-tok Schur-CD GPTQ + INT4 Head Cal")
    parser.add_argument("action", choices=["ablate-v41", "compress-v41", "verify-and-eval"])
    parser.add_argument("--out-dir", default=os.path.join(WORKSPACE_DIR, "compressed_qwen35_4b", "vida_v4_cal_v2"))
    parser.add_argument("--damp-small", type=float, default=0.10)
    parser.add_argument("--damp-large", type=float, default=0.20)
    parser.add_argument("--cd-sweeps", type=int, default=2)
    parser.add_argument("--no-hs1", action="store_true")
    parser.add_argument("--smooth-norm", action="store_true")
    parser.add_argument("--propagate-mode", choices=["quant", "mix_0.5", "qep_0.5", "bf16"], default="quant")
    args = parser.parse_args()

    if args.action == "ablate-v41":
        ablate_v41()
    elif args.action == "compress-v41":
        if os.path.exists(args.out_dir) and os.listdir(args.out_dir):
            parser.error("Preserving the existing checkpoint. Choose an empty --out-dir.")
        compress_qwen35_v41(
            out_dir=args.out_dir,
            damp_small=args.damp_small,
            damp_large=args.damp_large,
            cd_sweeps=args.cd_sweeps,
            hessian_s1_polish=not args.no_hs1,
            use_smooth_norm=args.smooth_norm,
            propagate_mode=args.propagate_mode,
        )
    elif args.action == "verify-and-eval":
        verify_and_eval_v41(args.out_dir)


if __name__ == "__main__":
    main()
