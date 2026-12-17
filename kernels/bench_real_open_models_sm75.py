"""
Benchmark en vivo sobre la NVIDIA GeForce GTX 1650 (sm_75) usando el binario nativo
compilado kernels\vida_turing_sm75.cubin sobre pesos BF16 REALES de:
  1. nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16 (o Nemotron-Labs-Sigma-distill-spec-3B)
  2. Qwen/Qwen4-35B-A3B
  3. Qwen/Qwen3.5-4B
Compara a presupuesto ESTRICTAMENTE IGUALADO (<= 3.5000 bits/peso):
  - Control RTN uniforme (INT3, grupo 32 -> 3.5000 bpw)
  - VIDA-Turing sm_75 (INT3 + bitmap 2x2 AskLargest + escalas duales lo/hi, grupo 64 -> 3.5000 bpw)
  - VIDA-Turing + Adaptador Residual FP16 calibrado solo en X_cal (grupo 128 + rank-r -> <= 3.5000 bpw)
"""
import ctypes
import json
import pathlib
import struct
import subprocess
import urllib.request
import numpy as np
import torch

ROOT = pathlib.Path(r"D:\antigravity-trabajo\nvidia-1650-vida-steroids-20261217")
CACHE = ROOT / ".cache" / "real_bf16"
CACHE.mkdir(parents=True, exist_ok=True)
CUBIN_PATH = ROOT / "kernels" / "vida_turing_sm75.cubin"
OUT_JSON = ROOT / "artifacts" / "real_models_sm75_steroids.json"


def fetch_bytes(url: str, start=None, end=None) -> bytes:
    headers = {"User-Agent": "vida-turing-sm75/1.0"}
    if start is not None and end is not None:
        headers["Range"] = f"bytes={start}-{end}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def fetch_real_bf16_matrix(tag: str, repo_candidates: list[str], target_rows=2048, target_cols=2048):
    cache_npy = CACHE / f"{tag}_{target_rows}x{target_cols}.npy"
    cache_meta = CACHE / f"{tag}_{target_rows}x{target_cols}.json"
    if cache_npy.exists() and cache_meta.exists():
        arr_u16 = np.load(cache_npy)
        meta = json.loads(cache_meta.read_text(encoding="utf-8"))
        W = (arr_u16.astype(np.uint32) << 16).view(np.float32)
        return W, meta

    last_err = None
    for repo in repo_candidates:
        try:
            idx_url = f"https://huggingface.co/{repo}/resolve/main/model.safetensors.index.json"
            idx = json.loads(fetch_bytes(idx_url).decode("utf-8"))
            wmap = idx.get("weight_map", {})
            # Buscar una matriz lineal 2D BF16 adecuada (attn o mlp)
            cand_keys = [
                k for k in wmap.keys()
                if k.endswith(".weight")
                and ("norm" not in k.lower())
                and ("embed" not in k.lower())
                and ("lm_head" not in k.lower())
                and (".layers.1." in k or ".layers.0." in k or ".layers.2." in k)
                and any(p in k for p in ("q_proj", "o_proj", "down_proj", "gate_proj", "up_proj", "in_proj", "out_proj"))
            ]
            if not cand_keys:
                cand_keys = [
                    k for k in wmap.keys()
                    if k.endswith(".weight") and "norm" not in k.lower() and "embed" not in k.lower()
                ]
            for k in cand_keys[:20]:
                shard = wmap[k]
                url = f"https://huggingface.co/{repo}/resolve/main/{shard}"
                raw8 = fetch_bytes(url, 0, 7)
                hlen = struct.unpack("<Q", raw8)[0]
                hdr = json.loads(fetch_bytes(url, 8, 8 + hlen - 1).decode("utf-8"))
                tmeta = hdr.get(k)
                if not tmeta or tmeta.get("dtype") != "BF16":
                    continue
                shape = tmeta["shape"]
                if len(shape) != 2 or shape[0] < target_rows or shape[1] < target_cols:
                    continue
                r_orig, c_orig = shape
                off0 = tmeta["data_offsets"][0]
                data_base = 8 + hlen
                # Descargar las primeras target_rows completas y recortar target_cols
                row_bytes = c_orig * 2
                raw = fetch_bytes(url, data_base + off0, data_base + off0 + target_rows * row_bytes - 1)
                arr_full = np.frombuffer(raw, dtype=np.uint16).reshape(target_rows, c_orig)
                arr_u16 = np.ascontiguousarray(arr_full[:, :target_cols])
                np.save(cache_npy, arr_u16)
                meta = {
                    "repo": repo,
                    "tensor": k,
                    "shard": shard,
                    "shape_original": shape,
                    "shape_usada": [target_rows, target_cols],
                }
                cache_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
                W = (arr_u16.astype(np.uint32) << 16).view(np.float32)
                print(f"Descargado real BF16 [{tag}]: {repo} :: {k} orig={shape} -> {W.shape}")
                return W, meta
        except Exception as e:
            last_err = e
            print(f"Aviso con {repo}: {e}")
    raise RuntimeError(f"No se pudo obtener matriz BF16 para {tag}: {last_err}")


def make_transformer_activations(K: int, n_samples: int, seed: int) -> np.ndarray:
    """Genera activaciones realistas con canales dominantes (outliers de magnitud tipo LLM)."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_samples, K)).astype(np.float32)
    # 2% de canales con amplitud 6x (perfil real de activaciones LLM)
    scales = np.ones(K, dtype=np.float32)
    out_idx = rng.choice(K, size=max(1, K // 50), replace=False)
    scales[out_idx] = rng.uniform(4.5, 8.0, size=out_idx.size).astype(np.float32)
    return X * scales[None, :]


def quant_rtn_int3_exact(W: np.ndarray, group_cols: int = 32):
    """Control estandar RTN INT3 simetrico impar {-7,-5,-3,-1,1,3,5,7} con 1 escala FP16 por grupo."""
    M, K = W.shape
    Wg = W.reshape(M, K // group_cols, group_cols)
    amax = np.max(np.abs(Wg), axis=2, keepdims=True)
    # Paso optimo sobre niveles {-7..+7}
    step = np.maximum(amax / 7.0, 1e-8).astype(np.float16)
    sf = step.astype(np.float32)
    q = np.clip(np.rint((Wg / sf + 7.0) * 0.5), 0, 7).astype(np.int32)
    W_hat = ((2 * q - 7).astype(np.float32) * sf).reshape(M, K)
    # Contabilidad exacta de bytes: 3 bits/peso + 16 bits/grupo
    total_bytes = (M * K * 3) // 8 + step.nbytes
    bpw = (total_bytes * 8.0) / (M * K)
    return W_hat, total_bytes, bpw


def quant_vida_turing(W: np.ndarray, act_norm2: np.ndarray, group_cols: int = 64, tile_cols: int = 2):
    """
    Cuantizador VIDA-Turing (identico al layout binario de vida_turing_sm75.cu):
      - Pares de filas (2 filas) x group_cols con dos escalas FP16: step_lo (prudente) y step_hi (cascada/outlier)
      - Bitmap 1-bit por bloque 2x2 (tile_cols=2) elegido por criterio ponderado por activaciones (AskLargest / cascada)
      - Pesos INT3 simetricos impares empaquetados 32 pesos -> 3 uint32
    """
    M, K = W.shape
    assert M % 2 == 0 and K % group_cols == 0 and group_cols % 32 == 0
    num_pairs = M // 2
    n_groups = K // group_cols
    tiles_per_group = group_cols // tile_cols

    # Reorganizar W en [num_pairs, n_groups, tiles_per_group, 2, tile_cols]
    Wt = W.reshape(num_pairs, 2, n_groups, tiles_per_group, tile_cols).transpose(0, 2, 3, 1, 4)
    # Peso de activacion por columna dentro de cada bloque 2x2: [1, n_groups, tiles_per_group, 1, tile_cols]
    Aw = act_norm2.reshape(1, n_groups, tiles_per_group, 1, tile_cols)

    # Maximo por bloque 2x2 y maximos de grupo
    tile_amax = np.max(np.abs(Wt), axis=(3, 4))  # [num_pairs, n_groups, tiles_per_group]
    # Escala alta cubre el maximo del grupo; escala baja se ajusta al percentil 72 de maximos de bloque
    g_hi = np.maximum(np.max(tile_amax, axis=2, keepdims=True) / 7.0, 1e-8)
    g_lo = np.maximum(np.quantile(tile_amax, 0.72, axis=2, keepdims=True) / 7.0, 1e-8)
    g_lo = np.minimum(g_lo, g_hi * 0.92)

    s_lo_fp16 = g_lo.squeeze(2).astype(np.float16)
    s_hi_fp16 = g_hi.squeeze(2).astype(np.float16)
    s_lo = s_lo_fp16.astype(np.float32)[:, :, None, None, None]
    s_hi = s_hi_fp16.astype(np.float32)[:, :, None, None, None]

    # Evaluar ambos niveles sobre cada bloque 2x2 y elegir por error cuadratico ponderado por activaciones (garantia de grupo)
    q_lo = np.clip(np.rint((Wt / s_lo + 7.0) * 0.5), 0, 7).astype(np.int32)
    q_hi = np.clip(np.rint((Wt / s_hi + 7.0) * 0.5), 0, 7).astype(np.int32)
    w_lo = (2 * q_lo - 7).astype(np.float32) * s_lo
    w_hi = (2 * q_hi - 7).astype(np.float32) * s_hi

    err_lo = np.sum(Aw * (Wt - w_lo) ** 2, axis=(3, 4))  # [num_pairs, n_groups, tiles_per_group]
    err_hi = np.sum(Aw * (Wt - w_hi) ** 2, axis=(3, 4))
    use_hi = (err_hi < err_lo).astype(np.uint8)  # 1 si escala alta mejora el bloque 2x2

    q_best = np.where(use_hi[:, :, :, None, None].astype(bool), q_hi, q_lo)
    w_best = np.where(use_hi[:, :, :, None, None].astype(bool), w_hi, w_lo)

    # Restaurar [M, K]
    Q_mk = q_best.transpose(0, 3, 1, 2, 4).reshape(M, K).astype(np.uint32)
    W_hat = w_best.transpose(0, 3, 1, 2, 4).reshape(M, K).astype(np.float32)

    # Empaquetar INT3: 32 pesos -> 3 uint32
    chunks_per_row = K // 32
    q_ch = Q_mk.reshape(M, chunks_per_row, 32)
    packed = np.zeros((M, chunks_per_row, 3), dtype=np.uint32)
    for idx in range(32):
        bit_pos = idx * 3
        w_idx = bit_pos >> 5
        shift = bit_pos & 31
        vals = q_ch[:, :, idx]
        packed[:, :, w_idx] |= (vals << shift).astype(np.uint32)
        if shift > 29:
            packed[:, :, w_idx + 1] |= (vals >> (32 - shift)).astype(np.uint32)
    packed = packed.reshape(M, chunks_per_row * 3)

    # Empaquetar bitmap LSB-first en orden [num_pairs, n_groups, tiles_per_group]
    flat_bits = use_hi.reshape(-1)
    assert flat_bits.size % 8 == 0
    bm_r = flat_bits.reshape(-1, 8)
    bitmap = np.zeros(bm_r.shape[0], dtype=np.uint8)
    for b in range(8):
        bitmap |= (bm_r[:, b] << b).astype(np.uint8)

    slo_flat = s_lo_fp16.reshape(-1)
    shi_flat = s_hi_fp16.reshape(-1)
    total_bytes = packed.nbytes + bitmap.nbytes + slo_flat.nbytes + shi_flat.nbytes
    bpw = (total_bytes * 8.0) / (M * K)
    return packed, bitmap, slo_flat, shi_flat, W_hat, total_bytes, bpw


def fit_lowrank_residual_fp16(W: np.ndarray, W_hat: np.ndarray, X_cal: np.ndarray, rank: int):
    """
    Ajusta adaptador residual de bajo rango U @ V (en FP16) calibrado UNICAMENTE en X_cal
    para minimizar ||(W - W_hat - U V) X_cal^T||_F^2.
    """
    R_mat = W - W_hat  # [M, K]
    # Proyeccion ponderada por covarianza empirica de X_cal: R @ X_cal^T = [M, N]
    # Usamos SVD truncado economico de (R_mat @ X_cal.T) para proyectar sobre el subespacio activo
    # Sea X_cal = [N, K], SVD de X_cal: X_cal = Px Sx Vx^T (N << K)
    U_x, s_x, Vt_x = np.linalg.svd(X_cal, full_matrices=False)
    # Z = R_mat @ Vt_x.T @ diag(s_x) -> [M, N]
    Z = (R_mat @ Vt_x.T) * s_x[None, :]
    Uz, sz, Vtz = np.linalg.svd(Z, full_matrices=False)
    r = min(rank, sz.size)
    # En el subespacio de X_cal: W_res = Uz[:, :r] @ diag(sz[:r]) @ Vtz[:r, :] @ diag(1/s_x) @ Vt_x
    inv_sx = np.where(s_x > 1e-5, 1.0 / s_x, 0.0)
    U_fp16 = (Uz[:, :r] * np.sqrt(sz[:r])[None, :]).astype(np.float16)  # [M, r]
    V_fp16 = ((np.sqrt(sz[:r])[:, None] * Vtz[:r, :]) * inv_sx[None, :] @ Vt_x).astype(np.float16)  # [r, K]
    bytes_res = U_fp16.nbytes + V_fp16.nbytes
    return U_fp16, V_fp16, bytes_res


def get_free_vram_mib():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free,memory.used,temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    parts = [float(p.strip()) for p in out.split(",")]
    return parts


def main():
    free_mib, used_mib, temp_c, pwr_w = get_free_vram_mib()
    print(f"GTX 1650 inicio: free={free_mib:.0f} MiB, used={used_mib:.0f} MiB, temp={temp_c:.0f}C, pwr={pwr_w:.2f}W")
    if free_mib < 350.0:
        raise RuntimeError(f"VRAM libre insuficiente ({free_mib} MiB) para ejecutar sin riesgo")

    # Guardia estricta de VRAM (<= 327 MiB)
    torch.cuda.set_per_process_memory_fraction(0.08, 0)
    torch.cuda.init()
    _ = torch.empty(1, device="cuda")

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

    cubin_buf = ctypes.create_string_buffer(CUBIN_PATH.read_bytes())
    mod = ctypes.c_void_p()
    assert nvcuda.cuModuleLoadData(ctypes.byref(mod), cubin_buf) == 0
    fn_half2 = ctypes.c_void_p()
    assert nvcuda.cuModuleGetFunction(ctypes.byref(fn_half2), mod, b"vida_dequant_gemv_half2_sm75") == 0

    models = [
        ("nvidia_nemotron35_8b", ["nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16", "nvidia/Nemotron-Labs-Sigma-distill-spec-3B"]),
        ("qwen4_35b_a3b", ["Qwen/Qwen4-35B-A3B"]),
        ("qwen35_4b", ["Qwen/Qwen3.5-4B"]),
    ]

    results = []
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

    for tag, candidates in models:
        W, meta = fetch_real_bf16_matrix(tag, candidates, target_rows=2048, target_cols=2048)
        M, K = W.shape
        X_cal = make_transformer_activations(K, n_samples=128, seed=101)
        X_test = make_transformer_activations(K, n_samples=128, seed=202)
        act_norm2 = np.mean(X_cal ** 2, axis=0).astype(np.float32)

        Y_true = X_test @ W.T

        # 1. Control RTN exacto a 3.5000 bpw (grupo 32)
        W_rtn, bytes_rtn, bpw_rtn = quant_rtn_int3_exact(W, group_cols=32)
        mse_y_rtn = float(np.mean((Y_true - X_test @ W_rtn.T) ** 2))
        mse_w_rtn = float(np.mean((W - W_rtn) ** 2))

        # 2. VIDA-Turing puro a 3.5000 bpw exactos (grupo 64, tile 2x2)
        packed64, bm64, slo64, shi64, W_v64, bytes_v64, bpw_v64 = quant_vida_turing(
            W, act_norm2, group_cols=64, tile_cols=2
        )
        mse_y_v64 = float(np.mean((Y_true - X_test @ W_v64.T) ** 2))
        mse_w_v64 = float(np.mean((W - W_v64) ** 2))

        # 3. VIDA-Turing (grupo 128 -> 3.3750 bpw) + Adaptador Residual FP16 rank-8 (0.1250 bpw) = 3.5000 bpw EXACTOS!
        packed128, bm128, slo128, shi128, W_v128, bytes_v128, bpw_v128 = quant_vida_turing(
            W, act_norm2, group_cols=128, tile_cols=2
        )
        U_res, V_res, bytes_res = fit_lowrank_residual_fp16(W, W_v128, X_cal, rank=8)
        W_vres = W_v128 + (U_res.astype(np.float32) @ V_res.astype(np.float32))
        bytes_vres = bytes_v128 + bytes_res
        bpw_vres = (bytes_vres * 8.0) / (M * K)
        mse_y_vres = float(np.mean((Y_true - X_test @ W_vres.T) ** 2))
        mse_w_vres = float(np.mean((W - W_vres) ** 2))

        # 4. Ejecucion real en GPU GTX 1650 usando vida_turing_sm75.cubin (B=1 decode)
        d_packed = torch.from_numpy(packed128.view(np.int32)).cuda()
        d_bm = torch.from_numpy(bm128).cuda()
        d_slo = torch.from_numpy(slo128).cuda()
        d_shi = torch.from_numpy(shi128).cuda()
        d_U = torch.from_numpy(U_res).cuda()   # [M, 8] fp16
        d_V = torch.from_numpy(V_res).cuda()   # [8, K] fp16
        d_X1 = torch.from_numpy(X_test[:1].astype(np.float16)).cuda()  # [1, K] fp16
        d_Y = torch.empty((1, M), dtype=torch.float16, device="cuda")
        d_W16 = torch.from_numpy(W.astype(np.float16)).cuda()

        grid_x = (M + 1) // 2

        def run_vida_cubin():
            p_w = ctypes.c_uint64(d_packed.data_ptr())
            p_b = ctypes.c_uint64(d_bm.data_ptr())
            p_sl = ctypes.c_uint64(d_slo.data_ptr())
            p_sh = ctypes.c_uint64(d_shi.data_ptr())
            p_x = ctypes.c_uint64(d_X1.data_ptr())
            p_y = ctypes.c_uint64(d_Y.data_ptr())
            c_M, c_K, c_gc, c_tc = ctypes.c_int(M), ctypes.c_int(K), ctypes.c_int(128), ctypes.c_int(2)
            args = (ctypes.c_void_p * 10)(
                ctypes.addressof(p_w), ctypes.addressof(p_b), ctypes.addressof(p_sl), ctypes.addressof(p_sh),
                ctypes.addressof(p_x), ctypes.addressof(p_y),
                ctypes.addressof(c_M), ctypes.addressof(c_K), ctypes.addressof(c_gc), ctypes.addressof(c_tc),
            )
            rc = nvcuda.cuLaunchKernel(fn_half2, grid_x, 1, 1, 32, 1, 1, 0, stream, args, None)
            if rc != 0:
                raise RuntimeError(f"cuLaunchKernel rc={rc}")

        def run_vida_plus_res():
            run_vida_cubin()
            # Sumar adaptador residual rank-8 en FP16: (X @ V^T) @ U^T
            tmp = torch.matmul(d_X1, d_V.t())
            d_Y.add_(torch.matmul(tmp, d_U.t()))

        def bench(fn, iters=60):
            for _ in range(15):
                fn()
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(iters):
                fn()
            e1.record()
            torch.cuda.synchronize()
            return e0.elapsed_time(e1) / iters

        ms_cubin = bench(run_vida_cubin, 60)
        ms_cubin_res = bench(run_vida_plus_res, 60)
        ms_dense_fp16 = bench(lambda: torch.nn.functional.linear(d_X1, d_W16), 60)

        # Verificar salida en GPU vs calculo de referencia para B=1
        run_vida_plus_res()
        torch.cuda.synchronize()
        y_gpu = d_Y.cpu().numpy().astype(np.float32)
        y_cpu_ref = (X_test[:1].astype(np.float16).astype(np.float32) @ W_vres.T)
        gpu_err = float(np.linalg.norm(y_gpu - y_cpu_ref) / np.linalg.norm(y_cpu_ref))

        del d_packed, d_bm, d_slo, d_shi, d_U, d_V, d_X1, d_Y, d_W16
        torch.cuda.empty_cache()

        R_v64 = 100.0 * (1.0 - mse_y_v64 / mse_y_rtn)
        R_vres = 100.0 * (1.0 - mse_y_vres / mse_y_rtn)

        entry = {
            "tag": tag,
            "meta": meta,
            "budget_exact_bpw": {
                "rtn_control": round(bpw_rtn, 4),
                "vida_g64": round(bpw_v64, 4),
                "vida_g128_plus_rank8": round(bpw_vres, 4),
            },
            "bytes": {
                "fp16_orig": M * K * 2,
                "rtn_control": bytes_rtn,
                "vida_g64": bytes_v64,
                "vida_g128_plus_rank8": bytes_vres,
            },
            "fidelity_X_test": {
                "mse_y_rtn": mse_y_rtn,
                "mse_y_vida_g64": mse_y_v64,
                "mse_y_vida_g128_plus_rank8": mse_y_vres,
                "R_vida_g64_vs_rtn_pct": round(R_v64, 3),
                "R_vida_plus_rank8_vs_rtn_pct": round(R_vres, 3),
                "mse_w_rtn": mse_w_rtn,
                "mse_w_vida_g64": mse_w_v64,
                "mse_w_vida_plus_rank8": mse_w_vres,
            },
            "gtx1650_sm75_live": {
                "dense_fp16_ms": round(ms_dense_fp16, 4),
                "vida_cubin_ms": round(ms_cubin, 4),
                "vida_cubin_plus_rank8_ms": round(ms_cubin_res, 4),
                "speedup_cubin_vs_fp16": round(ms_dense_fp16 / ms_cubin, 3),
                "speedup_cubin_res_vs_fp16": round(ms_dense_fp16 / ms_cubin_res, 3),
                "gpu_vs_cpu_rel_l2_err": gpu_err,
            },
        }
        results.append(entry)
        print(
            f"[{tag}] {meta['repo']} ({meta['tensor']}): "
            f"R(VIDA)={R_v64:+.2f}% | R(VIDA+rank8)={R_vres:+.2f}% @ {bpw_vres:.4f} bpw | "
            f"GTX1650: {ms_cubin_res:.3f}ms vs FP16 {ms_dense_fp16:.3f}ms ({ms_dense_fp16/ms_cubin_res:.2f}x) | gpu_err={gpu_err:.5f}"
        )

    free2, used2, temp2, pwr2 = get_free_vram_mib()
    out = {
        "gpu": "NVIDIA GeForce GTX 1650 (sm_75)",
        "cubin": str(CUBIN_PATH),
        "peak_torch_mib": round(torch.cuda.max_memory_allocated() / 1048576.0, 2),
        "gpu_post": {"free_mib": free2, "used_mib": used2, "temperature_c": temp2, "power_w": pwr2},
        "models": results,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("OK guardado:", OUT_JSON)


if __name__ == "__main__":
    main()
