"""
qwen4_range_audit.py - Extraccion por HTTP Range (sin descargar 105.87 GiB) y validacion
VIDA-Turing vs RTN (a igual presupuesto exacto de bytes) + benchmark sm_75 sobre capas reales
de Qwen/Qwen4-35B-A3B.
"""

from __future__ import annotations

import ctypes
import gc
import json
import os
import struct
import time
import urllib.request

import numpy as np
import torch
from huggingface_hub import hf_hub_download, hf_hub_url

from gpu_guard import WORKSPACE_DIR, configure_workspace_env, init_guarded_cuda, vram_snapshot

configure_workspace_env()


def http_range_get(url: str, start: int, end_inclusive: int) -> bytes:
    """Descarga exactamente [start, end_inclusive] usando HTTP Range."""
    req = urllib.request.Request(
        url,
        headers={
            "Range": f"bytes={start}-{end_inclusive}",
            "User-Agent": "vida-turing-1650/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    expected = end_inclusive - start + 1
    if len(data) != expected:
        raise RuntimeError(f"HTTP Range mismatch: got {len(data)} bytes, expected {expected}")
    return data


def read_safetensors_header(repo_id: str, filename: str) -> tuple[str, int, dict]:
    """Lee solo la cabecera JSON de un shard .safetensors remoto via HTTP Range."""
    url = hf_hub_url(repo_id=repo_id, filename=filename)
    hdr_len_bytes = http_range_get(url, 0, 7)
    (hdr_len,) = struct.unpack("<Q", hdr_len_bytes)
    hdr_json = http_range_get(url, 8, 8 + hdr_len - 1)
    header = json.loads(hdr_json.decode("utf-8"))
    data_start = 8 + hdr_len
    return url, data_start, header


def fetch_bf16_tensor_slice_range(
    url: str,
    data_start: int,
    meta: dict,
    max_rows: int | None = None,
) -> tuple[torch.Tensor, int]:
    """
    Descarga un tensor completo o un corte de las primeras filas/expertos via HTTP Range.
    Para tensores 3D de expertos [E, M, K], max_rows limita el numero de expertos E.
    Devuelve (tensor_fp32_en_cpu, bytes_descargados).
    """
    shape = meta["shape"]
    off0, off1 = meta["data_offsets"]
    dtype_str = meta["dtype"]
    elem_bytes = 2 if dtype_str in ("BF16", "F16") else 4

    if len(shape) == 3 and max_rows is not None and shape[0] > max_rows:
        # Solo los primeros max_rows expertos de [E, M, K]
        sub_elems = max_rows * shape[1] * shape[2]
        byte_len = sub_elems * elem_bytes
        raw = http_range_get(url, data_start + off0, data_start + off0 + byte_len - 1)
        out_shape = (max_rows, shape[1], shape[2])
    elif len(shape) == 2 and max_rows is not None and shape[0] > max_rows:
        sub_elems = max_rows * shape[1]
        byte_len = sub_elems * elem_bytes
        raw = http_range_get(url, data_start + off0, data_start + off0 + byte_len - 1)
        out_shape = (max_rows, shape[1])
    else:
        byte_len = off1 - off0
        raw = http_range_get(url, data_start + off0, data_start + off1 - 1)
        out_shape = tuple(shape)

    arr = np.frombuffer(raw, dtype=np.uint16 if elem_bytes == 2 else np.float32).copy()
    if dtype_str == "BF16":
        t = torch.from_numpy(arr).view(torch.bfloat16).reshape(out_shape).to(torch.float32)
    elif dtype_str == "F16":
        t = torch.from_numpy(arr).view(torch.float16).reshape(out_shape).to(torch.float32)
    else:
        t = torch.from_numpy(arr).reshape(out_shape)
    return t, byte_len


def load_avx2_lib():
    dll_path = os.path.join(WORKSPACE_DIR, "native", "vida_pack_avx2.dll")
    lib = ctypes.CDLL(dll_path)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    u16p = ctypes.POINTER(ctypes.c_uint16)
    u32p = ctypes.POINTER(ctypes.c_uint32)
    f32p = ctypes.POINTER(ctypes.c_float)
    lib.rtn_quantize_pack_f32.argtypes = [f32p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, u32p, u16p]
    lib.rtn_dequant_f32_avx2.argtypes = [u32p, u16p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, f32p]
    lib.vida_quantize_2x2_cascade_f32.argtypes = [
        f32p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_float, u32p, u8p, u16p, u16p
    ]
    lib.vida_dequant_2x2_cascade_f32_avx2.argtypes = [
        u32p, u8p, u16p, u16p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, f32p
    ]
    return lib


def run_qwen4_range_audit() -> dict:
    repo_id = "Qwen/Qwen4-35B-A3B"
    idx_path = hf_hub_download(repo_id=repo_id, filename="model.safetensors.index.json", local_files_only=True)
    with open(idx_path, "r", encoding="utf-8") as f:
        idx = json.load(f)
    wm = idx["weight_map"]

    targets = [
        ("linear_attn_qkv", "model.language_model.layers.0.linear_attn.in_proj_qkv.weight", None),
        ("linear_attn_out", "model.language_model.layers.0.linear_attn.out_proj.weight", None),
        ("shared_expert_gate", "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight", None),
        ("full_attn_q", "model.language_model.layers.3.self_attn.q_proj.weight", None),
        ("moe_experts_gate_up_8", "model.language_model.layers.0.mlp.experts.gate_up_proj", 8),
        ("moe_experts_down_8", "model.language_model.layers.0.mlp.experts.down_proj", 8),
    ]

    guard = init_guarded_cuda(verbose=True)
    device = torch.device("cuda:0")
    lib = load_avx2_lib()
    u8p = ctypes.POINTER(ctypes.c_uint8)
    u16p = ctypes.POINTER(ctypes.c_uint16)
    u32p = ctypes.POINTER(ctypes.c_uint32)
    f32p = ctypes.POINTER(ctypes.c_float)

    header_cache = {}
    total_range_bytes = 0
    layer_results = []

    from vida_turing_1650 import vida_compress_matrix_gpu, vida_dequant_gpu, rtn_compress_equal_bytes_gpu, VidaLinear

    for label, key, max_rows in targets:
        if key not in wm:
            continue
        shard = wm[key]
        if shard not in header_cache:
            header_cache[shard] = read_safetensors_header(repo_id, shard)
        url, data_start, hdr = header_cache[shard]
        meta = hdr[key]

        t0 = time.perf_counter()
        W_cpu, dl_bytes = fetch_bf16_tensor_slice_range(url, data_start, meta, max_rows=max_rows)
        t_dl = time.perf_counter() - t0
        total_range_bytes += dl_bytes

        # Si es 3D [8, M, K], aplanar a [8*M, K] para evaluar compresion de expertos reales
        orig_shape = list(W_cpu.shape)
        if W_cpu.ndim == 3:
            W_2d = W_cpu.reshape(-1, W_cpu.shape[-1]).contiguous()
        else:
            W_2d = W_cpu.contiguous()

        M, K = W_2d.shape
        W_gpu = W_2d.to(device=device, dtype=torch.float32)

        # Comprimir con VIDA-Turing (3.25 bpw target con adaptador residual FP16 bajo rango)
        rank = 4 if min(M, K) >= 512 else 0
        # Ajustar rank para no pasar de ~3.25 bpw
        while rank > 0:
            est_bpw = 3.0 + 0.125 + 0.0625 + (16.0 * rank * (M + K)) / (M * K)
            if est_bpw <= 3.25:
                break
            rank -= 2

        torch.manual_seed(1234)
        X = torch.randn((16, K), device=device, dtype=torch.float32)
        Y_ref = X @ W_gpu.t()

        vida_mod = vida_compress_matrix_gpu(
            W_gpu, group_cols=256, tile_cols=4, max_hi_frac=0.25, lora_rank=rank, n_alt_iters=2
        )
        W_vida = vida_dequant_gpu(vida_mod, out_dtype=torch.float32)
        w_mse_vida = float(torch.mean((W_gpu - W_vida) ** 2).item())
        Y_vida = X @ W_vida.t()
        y_mse_vida = float(torch.mean((Y_ref - Y_vida) ** 2).item())
        cos_vida = float(torch.nn.functional.cosine_similarity(Y_ref.flatten(), Y_vida.flatten(), dim=0).item())
        del W_vida, Y_vida
        torch.cuda.empty_cache()

        # Baseline RTN a presupuesto >= VIDA (g=64 -> 3.250 bpw, nunca menos bytes que VIDA)
        rtn_gs = 64
        W_rtn, rtn_bytes, rtn_bpw = rtn_compress_equal_bytes_gpu(W_gpu, group_size=rtn_gs)
        w_mse_rtn = float(torch.mean((W_gpu - W_rtn) ** 2).item())
        Y_rtn = X @ W_rtn.t()
        y_mse_rtn = float(torch.mean((Y_ref - Y_rtn) ** 2).item())
        cos_rtn = float(torch.nn.functional.cosine_similarity(Y_ref.flatten(), Y_rtn.flatten(), dim=0).item())
        del W_rtn, Y_rtn, W_gpu
        torch.cuda.empty_cache()

        # Medicion de latencia nativa sm_75 cubin (VidaLinear B=1 con vida_dequant_gemv_half2_sm75 + adaptador FP16)
        X_fp16 = X[:1].to(torch.float16)
        v_lin = VidaLinear(vida_mod)
        for _ in range(5):
            _ = v_lin(X_fp16)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(30):
            _ = v_lin(X_fp16)
        torch.cuda.synchronize()
        lat_b1_ms = ((time.perf_counter() - t0) / 30.0) * 1000.0
        del v_lin

        # Tambien probar C/AVX2 DLL pack sobre una sub-matriz de hasta 2048 filas si es divisible por 32
        avx2_ms = None
        if M % 2 == 0 and K % 256 == 0:
            W_np = W_2d.numpy()
            vp = np.zeros((M * K // 32) * 3, dtype=np.uint32)
            vb = np.zeros(((M // 2) * (K // 4) + 7) // 8, dtype=np.uint8)
            vlo = np.zeros((M // 2) * (K // 256), dtype=np.uint16)
            vhi = np.zeros((M // 2) * (K // 256), dtype=np.uint16)
            vrec = np.zeros((M, K), dtype=np.float32)
            lib.vida_quantize_2x2_cascade_f32(
                W_np.ctypes.data_as(f32p), M, K, 256, 4, ctypes.c_float(0.25),
                vp.ctypes.data_as(u32p), vb.ctypes.data_as(u8p),
                vlo.ctypes.data_as(u16p), vhi.ctypes.data_as(u16p)
            )
            t0 = time.perf_counter()
            lib.vida_dequant_2x2_cascade_f32_avx2(
                vp.ctypes.data_as(u32p), vb.ctypes.data_as(u8p),
                vlo.ctypes.data_as(u16p), vhi.ctypes.data_as(u16p),
                M, K, 256, 4, vrec.ctypes.data_as(f32p)
            )
            avx2_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        entry = {
            "label": label,
            "tensor_key": key,
            "full_shape": meta["shape"],
            "sampled_shape": orig_shape,
            "range_downloaded_mib": round(dl_bytes / (1024 * 1024), 2),
            "download_s": round(t_dl, 2),
            "vida_bpw": round(vida_mod["bpw"], 4),
            "vida_bytes": vida_mod["total_bytes"],
            "vida_rank": rank,
            "rtn_group_size": rtn_gs,
            "rtn_bpw": round(rtn_bpw, 4),
            "rtn_bytes": rtn_bytes,
            "weight_mse_vida": w_mse_vida,
            "weight_mse_rtn": w_mse_rtn,
            "weight_mse_gain_x": round(w_mse_rtn / max(w_mse_vida, 1e-12), 3),
            "func_mse_vida": y_mse_vida,
            "func_mse_rtn": y_mse_rtn,
            "func_mse_gain_x": round(y_mse_rtn / max(y_mse_vida, 1e-12), 3),
            "cosine_vida": round(cos_vida, 6),
            "cosine_rtn": round(cos_rtn, 6),
            "sm75_dequant_gemv_b1_ms": round(lat_b1_ms, 3),
            "cpu_avx2_dequant_ms": avx2_ms,
        }
        layer_results.append(entry)
        print(
            f"[Qwen4 Range] {label}: {orig_shape} | {dl_bytes/(1024**2):.2f} MiB | "
            f"VIDA {entry['vida_bpw']} bpw vs RTN {entry['rtn_bpw']} bpw -> "
            f"FuncMSE gain={entry['func_mse_gain_x']}x | cos={entry['cosine_vida']:.5f} vs {entry['cosine_rtn']:.5f}"
        )

        del W_cpu, W_2d, vida_mod, X, Y_ref
        gc.collect()
        torch.cuda.empty_cache()

    res = {
        "repo_id": repo_id,
        "full_model_bytes": idx["metadata"]["total_size"],
        "total_range_downloaded_mib": round(total_range_bytes / (1024 * 1024), 2),
        "fraction_of_model_downloaded_pct": round(100.0 * total_range_bytes / idx["metadata"]["total_size"], 4),
        "guard": guard,
        "vram_after": vram_snapshot(),
        "layers": layer_results,
    }
    out_path = os.path.join(WORKSPACE_DIR, "artifacts", "qwen4_35b_range_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"Saved: {out_path}")
    return res


if __name__ == "__main__":
    run_qwen4_range_audit()
