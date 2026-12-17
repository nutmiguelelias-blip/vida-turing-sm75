"""
Experimento ANTIVIDA (VIDA invertido y regresivo) en NVIDIA GeForce GTX 1650 (sm_75).
Presupuesto ESTRICTAMENTE IGUALADO (1,835,008 bytes = 3.5000 bpw) sobre las 3 matrices
reales BF16 (2048x2048) ya en cache:
  - nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16
  - Qwen/Qwen4-35B-A3B
  - Qwen/Qwen3.5-4B
Compara:
  1. RTN (g=32, control base 3.5000 bpw)
  2. VIDA-Turing directo (g=64, bitmap 2x2 + escalas duales lo/hi, 3.5000 bpw)
  3. Hadamard + VIDA-Turing (control sin inyeccion regresiva de anti-error, 3.5000 bpw)
  4. ANTIVIDA-1 (inyeccion regresiva de anti-error Cholesky-H^-1 + VIDA-Turing, 3.5000 bpw)
  5. ANTIVIDA-2 (universo dual Hadamard R/R^T + ANTIVIDA regresivo + VIDA-Turing, 3.5000 bpw, 0 bytes extra)
"""
import ctypes
import json
import pathlib
import subprocess
import time
import numpy as np
import torch

ROOT = pathlib.Path(r"D:\antigravity-trabajo\nvidia-1650-vida-steroids-20261217")
CACHE = ROOT / ".cache" / "real_bf16"
CUBIN_PATH = ROOT / "kernels" / "vida_turing_sm75.cubin"
OUT_JSON = ROOT / "artifacts" / "antivida_sm75_results.json"


def fwht_last_axis(A: np.ndarray) -> np.ndarray:
    """Transformada rapida ortonormal de Walsh-Hadamard (R = R^T = R^-1, 0 bytes extra)."""
    x = np.array(A, dtype=np.float32, copy=True)
    n = x.shape[-1]
    assert (n & (n - 1)) == 0, "K debe ser potencia de 2"
    h = 1
    while h < n:
        x = x.reshape(*x.shape[:-1], n // (2 * h), 2, h)
        a = x[..., 0, :].copy()
        b = x[..., 1, :]
        x[..., 0, :] = a + b
        x[..., 1, :] = a - b
        x = x.reshape(*A.shape)
        h *= 2
    x *= np.float32(1.0 / np.sqrt(n))
    return x


def make_transformer_activations(K: int, n_samples: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_samples, K)).astype(np.float32)
    scales = np.ones(K, dtype=np.float32)
    out_idx = rng.choice(K, size=max(1, K // 50), replace=False)
    scales[out_idx] = rng.uniform(4.5, 8.0, size=out_idx.size).astype(np.float32)
    return X * scales[None, :]


def quant_rtn_int3_exact(W: np.ndarray, group_cols: int = 32):
    M, K = W.shape
    Wg = W.reshape(M, K // group_cols, group_cols)
    amax = np.max(np.abs(Wg), axis=2, keepdims=True)
    step = np.maximum(amax / 7.0, 1e-8).astype(np.float16)
    sf = step.astype(np.float32)
    q = np.clip(np.rint((Wg / sf + 7.0) * 0.5), 0, 7).astype(np.int32)
    W_hat = ((2 * q - 7).astype(np.float32) * sf).reshape(M, K)
    total_bytes = (M * K * 3) // 8 + step.nbytes
    return W_hat, total_bytes, (total_bytes * 8.0) / (M * K)


def pack_vida_buffers(Q_mk: np.ndarray, use_hi_pgt: np.ndarray, s_lo_fp16: np.ndarray, s_hi_fp16: np.ndarray):
    M, K = Q_mk.shape
    chunks_per_row = K // 32
    q_ch = Q_mk.reshape(M, chunks_per_row, 32).astype(np.uint32)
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

    flat_bits = use_hi_pgt.reshape(-1).astype(np.uint8)
    bm_r = flat_bits.reshape(-1, 8)
    bitmap = np.zeros(bm_r.shape[0], dtype=np.uint8)
    for b in range(8):
        bitmap |= (bm_r[:, b] << b).astype(np.uint8)

    slo_flat = s_lo_fp16.reshape(-1)
    shi_flat = s_hi_fp16.reshape(-1)
    total_bytes = packed.nbytes + bitmap.nbytes + slo_flat.nbytes + shi_flat.nbytes
    return packed, bitmap, slo_flat, shi_flat, total_bytes, (total_bytes * 8.0) / (M * K)


def quant_vida_direct(W: np.ndarray, act_norm2: np.ndarray, group_cols: int = 64, tile_cols: int = 2):
    M, K = W.shape
    num_pairs = M // 2
    n_groups = K // group_cols
    tiles_per_group = group_cols // tile_cols

    Wt = W.reshape(num_pairs, 2, n_groups, tiles_per_group, tile_cols).transpose(0, 2, 3, 1, 4)
    Aw = act_norm2.reshape(1, n_groups, tiles_per_group, 1, tile_cols)

    tile_amax = np.max(np.abs(Wt), axis=(3, 4))
    g_hi = np.maximum(np.max(tile_amax, axis=2, keepdims=True) / 7.0, 1e-8)
    g_lo = np.maximum(np.quantile(tile_amax, 0.72, axis=2, keepdims=True) / 7.0, 1e-8)
    g_lo = np.minimum(g_lo, g_hi * 0.92)

    s_lo_fp16 = g_lo.squeeze(2).astype(np.float16)
    s_hi_fp16 = g_hi.squeeze(2).astype(np.float16)
    s_lo = s_lo_fp16.astype(np.float32)[:, :, None, None, None]
    s_hi = s_hi_fp16.astype(np.float32)[:, :, None, None, None]

    q_lo = np.clip(np.rint((Wt / s_lo + 7.0) * 0.5), 0, 7).astype(np.int32)
    q_hi = np.clip(np.rint((Wt / s_hi + 7.0) * 0.5), 0, 7).astype(np.int32)
    w_lo = (2 * q_lo - 7).astype(np.float32) * s_lo
    w_hi = (2 * q_hi - 7).astype(np.float32) * s_hi

    err_lo = np.sum(Aw * (Wt - w_lo) ** 2, axis=(3, 4))
    err_hi = np.sum(Aw * (Wt - w_hi) ** 2, axis=(3, 4))
    use_hi = (err_hi < err_lo).astype(np.uint8)

    q_best = np.where(use_hi[:, :, :, None, None].astype(bool), q_hi, q_lo)
    w_best = np.where(use_hi[:, :, :, None, None].astype(bool), w_hi, w_lo)

    Q_mk = q_best.transpose(0, 3, 1, 2, 4).reshape(M, K).astype(np.uint32)
    W_hat = w_best.transpose(0, 3, 1, 2, 4).reshape(M, K).astype(np.float32)
    packed, bm, slo, shi, total_bytes, bpw = pack_vida_buffers(Q_mk, use_hi, s_lo_fp16, s_hi_fp16)
    return packed, bm, slo, shi, W_hat, total_bytes, bpw


def quant_antivida_regressive(W: np.ndarray, X_cal: np.ndarray, group_cols: int = 64, tile_cols: int = 2, damp: float = 0.02):
    """
    ANTIVIDA regresivo (inyeccion de anti-error Cholesky-H^-1 acoplada a bloques VIDA-Turing 2x2):
      - Calcula H = (X_cal^T X_cal)/N + damp*mean(diag)*I y U = cholesky(H^-1)^T (triangular superior, U^T U = H^-1).
      - Recorre bloques de 64 columnas; dentro de cada bloque determina las escalas duales lo/hi sobre los
        pesos ACTUALIZADOS con el anti-error previo, cuantiza cada tile 2x2 eligiendo lo/hi por error ponderado,
        e inyecta el anti-error (-e_j / U_jj * U_{j, rest}) en todas las columnas posteriores para anular el
        error funcional de salida (W - W_hat) X.
    """
    M, K = W.shape
    num_pairs = M // 2
    n_groups = K // group_cols
    tiles_per_group = group_cols // tile_cols

    # Hessiano empirico de calibracion (solo X_cal)
    H = (X_cal.T @ X_cal).astype(np.float64) / float(X_cal.shape[0])
    diag_mean = float(np.mean(np.diag(H)))
    H[np.diag_indices(K)] += damp * diag_mean
    H_inv = np.linalg.inv(H)
    U = np.linalg.cholesky(H_inv).T.astype(np.float32)  # U^T U = H^-1, triangular superior
    act_norm2 = np.mean(X_cal ** 2, axis=0).astype(np.float32)

    W_work = W.astype(np.float32, copy=True)
    Q_mk = np.zeros((M, K), dtype=np.uint32)
    W_hat = np.zeros((M, K), dtype=np.float32)
    use_hi_all = np.zeros((num_pairs, n_groups, tiles_per_group), dtype=np.uint8)
    s_lo_all = np.zeros((num_pairs, n_groups), dtype=np.float16)
    s_hi_all = np.zeros((num_pairs, n_groups), dtype=np.float16)

    for g in range(n_groups):
        c0 = g * group_cols
        c1 = c0 + group_cols
        W_blk = W_work[:, c0:c1].copy()
        U_blk = U[c0:c1, c0:c1]
        Err_blk = np.zeros((M, group_cols), dtype=np.float32)

        # Escalas duales lo/hi calculadas sobre el bloque ya compensado por anti-error previo
        Wt_init = W_blk.reshape(num_pairs, 2, tiles_per_group, tile_cols).transpose(0, 2, 1, 3)
        tile_amax = np.max(np.abs(Wt_init), axis=(2, 3))  # [num_pairs, tiles_per_group]
        g_hi = np.maximum(np.max(tile_amax, axis=1) / 7.0, 1e-8)
        g_lo = np.maximum(np.quantile(tile_amax, 0.72, axis=1) / 7.0, 1e-8)
        g_lo = np.minimum(g_lo, g_hi * 0.92)

        slo_16 = g_lo.astype(np.float16)
        shi_16 = g_hi.astype(np.float16)
        s_lo_all[:, g] = slo_16
        s_hi_all[:, g] = shi_16

        slo_m = np.repeat(slo_16.astype(np.float32), 2)  # [M]
        shi_m = np.repeat(shi_16.astype(np.float32), 2)  # [M]

        # Recorrer tiles de tile_cols=2 columnas; decidir bitmap 2x2 y propagar anti-error columna a columna
        for t in range(tiles_per_group):
            j0 = t * tile_cols
            j1 = j0 + tile_cols
            sub = W_blk[:, j0:j1]  # [M, 2]
            aw_sub = act_norm2[c0 + j0 : c0 + j1]  # [2]

            q_lo_sub = np.clip(np.rint((sub / slo_m[:, None] + 7.0) * 0.5), 0, 7).astype(np.int32)
            q_hi_sub = np.clip(np.rint((sub / shi_m[:, None] + 7.0) * 0.5), 0, 7).astype(np.int32)
            w_lo_sub = (2 * q_lo_sub - 7).astype(np.float32) * slo_m[:, None]
            w_hi_sub = (2 * q_hi_sub - 7).astype(np.float32) * shi_m[:, None]

            err_lo_t = np.sum(aw_sub[None, :] * (sub - w_lo_sub) ** 2, axis=1).reshape(num_pairs, 2).sum(axis=1)
            err_hi_t = np.sum(aw_sub[None, :] * (sub - w_hi_sub) ** 2, axis=1).reshape(num_pairs, 2).sum(axis=1)
            is_hi = (err_hi_t < err_lo_t).astype(np.uint8)  # [num_pairs]
            use_hi_all[:, g, t] = is_hi
            sc_m = np.where(np.repeat(is_hi.astype(bool), 2), shi_m, slo_m)  # [M]

            # Cuantizar cada una de las 2 columnas del tile e inyectar anti-error regresivo inmediato
            for dj in range(tile_cols):
                j = j0 + dj
                w_col = W_blk[:, j]
                q_col = np.clip(np.rint((w_col / sc_m + 7.0) * 0.5), 0, 7).astype(np.int32)
                wh_col = (2 * q_col - 7).astype(np.float32) * sc_m
                Q_mk[:, c0 + j] = q_col.astype(np.uint32)
                W_hat[:, c0 + j] = wh_col

                err_norm = (w_col - wh_col) / U_blk[j, j]
                Err_blk[:, j] = err_norm
                if j + 1 < group_cols:
                    W_blk[:, j + 1 :] -= err_norm[:, None] * U_blk[j, j + 1 :][None, :]

        # Inyeccion regresiva en bloque hacia todas las columnas futuras (un solo GEMM)
        if c1 < K:
            W_work[:, c1:] -= Err_blk @ U[c0:c1, c1:]

    packed, bm, slo, shi, total_bytes, bpw = pack_vida_buffers(Q_mk, use_hi_all, s_lo_all, s_hi_all)
    return packed, bm, slo, shi, W_hat, total_bytes, bpw


def main():
    # Verificar ortogonalidad exacta de FWHT (0 discrepancias)
    rng_chk = np.random.default_rng(1)
    v_chk = rng_chk.standard_normal((8, 2048)).astype(np.float32)
    fwht_err = float(np.max(np.abs(fwht_last_axis(fwht_last_axis(v_chk)) - v_chk)))
    assert fwht_err < 1e-5, f"FWHT error {fwht_err}"
    print(f"FWHT ortonormal verificada: max_err={fwht_err:.2e}")

    # Preparar GPU GTX 1650 con guardia estricta (<= 327 MiB)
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
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

    tags = ["nvidia_nemotron35_8b", "qwen4_35b_a3b", "qwen35_4b"]
    results = []

    for tag in tags:
        arr_u16 = np.load(CACHE / f"{tag}_2048x2048.npy")
        meta = json.loads((CACHE / f"{tag}_2048x2048.json").read_text(encoding="utf-8"))
        W = (arr_u16.astype(np.uint32) << 16).view(np.float32)
        M, K = W.shape

        X_cal = make_transformer_activations(K, n_samples=128, seed=101)
        X_test = make_transformer_activations(K, n_samples=128, seed=202)
        act_norm2 = np.mean(X_cal ** 2, axis=0).astype(np.float32)
        Y_true = X_test @ W.T

        # 1. Control RTN (3.5000 bpw)
        W_rtn, b_rtn, bpw_rtn = quant_rtn_int3_exact(W, group_cols=32)
        mse_y_rtn = float(np.mean((Y_true - X_test @ W_rtn.T) ** 2))
        mse_w_rtn = float(np.mean((W - W_rtn) ** 2))

        # 2. VIDA-Turing directo (3.5000 bpw)
        _, _, _, _, W_vida, b_vida, bpw_vida = quant_vida_direct(W, act_norm2, group_cols=64, tile_cols=2)
        mse_y_vida = float(np.mean((Y_true - X_test @ W_vida.T) ** 2))
        mse_w_vida = float(np.mean((W - W_vida) ** 2))

        # 3. Universo Dual Hadamard solo + VIDA-Turing (sin anti-error regresivo, 3.5000 bpw)
        W_rot = fwht_last_axis(W)
        X_cal_rot = fwht_last_axis(X_cal)
        X_test_rot = fwht_last_axis(X_test)
        act_norm2_rot = np.mean(X_cal_rot ** 2, axis=0).astype(np.float32)

        _, _, _, _, W_hvida, b_hvida, bpw_hvida = quant_vida_direct(W_rot, act_norm2_rot, group_cols=64, tile_cols=2)
        mse_y_hvida = float(np.mean((Y_true - X_test_rot @ W_hvida.T) ** 2))
        mse_w_hvida = float(np.mean((W_rot - W_hvida) ** 2))

        # 4. ANTIVIDA-1: Inyeccion regresiva de anti-error sobre VIDA-Turing (sin rotacion, 3.5000 bpw)
        t0 = time.perf_counter()
        _, _, _, _, W_av1, b_av1, bpw_av1 = quant_antivida_regressive(W, X_cal, group_cols=64, tile_cols=2)
        t_av1 = time.perf_counter() - t0
        mse_y_av1 = float(np.mean((Y_true - X_test @ W_av1.T) ** 2))
        mse_w_av1 = float(np.mean((W - W_av1) ** 2))

        # 5. ANTIVIDA-2: Universo Dual Hadamard + Inyeccion regresiva de anti-error + VIDA-Turing (3.5000 bpw, 0 bytes extra!)
        t0 = time.perf_counter()
        pk_av2, bm_av2, slo_av2, shi_av2, W_av2, b_av2, bpw_av2 = quant_antivida_regressive(
            W_rot, X_cal_rot, group_cols=64, tile_cols=2
        )
        t_av2 = time.perf_counter() - t0
        mse_y_av2 = float(np.mean((Y_true - X_test_rot @ W_av2.T) ** 2))
        mse_w_av2 = float(np.mean((W_rot - W_av2) ** 2))

        # Verificacion en vivo en GTX 1650 con vida_turing_sm75.cubin sobre ANTIVIDA-2
        d_pk = torch.from_numpy(pk_av2.view(np.int32)).cuda()
        d_bm = torch.from_numpy(bm_av2).cuda()
        d_slo = torch.from_numpy(slo_av2).cuda()
        d_shi = torch.from_numpy(shi_av2).cuda()
        d_X1_rot = torch.from_numpy(X_test_rot[:1].astype(np.float16)).cuda()
        d_Y = torch.empty((1, M), dtype=torch.float16, device="cuda")
        grid_x = (M + 1) // 2

        def run_av2_gpu():
            p_w = ctypes.c_uint64(d_pk.data_ptr())
            p_b = ctypes.c_uint64(d_bm.data_ptr())
            p_sl = ctypes.c_uint64(d_slo.data_ptr())
            p_sh = ctypes.c_uint64(d_shi.data_ptr())
            p_x = ctypes.c_uint64(d_X1_rot.data_ptr())
            p_y = ctypes.c_uint64(d_Y.data_ptr())
            c_M, c_K, c_gc, c_tc = ctypes.c_int(M), ctypes.c_int(K), ctypes.c_int(64), ctypes.c_int(2)
            args = (ctypes.c_void_p * 10)(
                ctypes.addressof(p_w), ctypes.addressof(p_b), ctypes.addressof(p_sl), ctypes.addressof(p_sh),
                ctypes.addressof(p_x), ctypes.addressof(p_y),
                ctypes.addressof(c_M), ctypes.addressof(c_K), ctypes.addressof(c_gc), ctypes.addressof(c_tc),
            )
            rc = nvcuda.cuLaunchKernel(fn_half2, grid_x, 1, 1, 32, 1, 1, 0, stream, args, None)
            if rc != 0:
                raise RuntimeError(f"cuLaunchKernel rc={rc}")

        for _ in range(15):
            run_av2_gpu()
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(60):
            run_av2_gpu()
        e1.record()
        torch.cuda.synchronize()
        ms_av2_gpu = e0.elapsed_time(e1) / 60.0

        y_gpu = d_Y.cpu().numpy().astype(np.float32)
        y_ref_b1 = X_test_rot[:1].astype(np.float16).astype(np.float32) @ W_av2.T
        gpu_err = float(np.linalg.norm(y_gpu - y_ref_b1) / np.linalg.norm(y_ref_b1))

        del d_pk, d_bm, d_slo, d_shi, d_X1_rot, d_Y
        torch.cuda.empty_cache()

        R_vida = 100.0 * (1.0 - mse_y_vida / mse_y_rtn)
        R_hvida = 100.0 * (1.0 - mse_y_hvida / mse_y_rtn)
        R_av1 = 100.0 * (1.0 - mse_y_av1 / mse_y_rtn)
        R_av2 = 100.0 * (1.0 - mse_y_av2 / mse_y_rtn)

        entry = {
            "tag": tag,
            "repo": meta["repo"],
            "tensor": meta["tensor"],
            "bytes_all_methods": b_rtn,
            "bpw_all_methods": round(bpw_rtn, 4),
            "mse_y": {
                "rtn": mse_y_rtn,
                "vida_direct": mse_y_vida,
                "hadamard_vida": mse_y_hvida,
                "antivida_1_regressive": mse_y_av1,
                "antivida_2_hadamard_regressive": mse_y_av2,
            },
            "R_vs_rtn_pct": {
                "vida_direct": round(R_vida, 3),
                "hadamard_vida": round(R_hvida, 3),
                "antivida_1_regressive": round(R_av1, 3),
                "antivida_2_hadamard_regressive": round(R_av2, 3),
            },
            "delta_pp_vs_vida_direct": {
                "hadamard_only": round(R_hvida - R_vida, 3),
                "antivida_1": round(R_av1 - R_vida, 3),
                "antivida_2": round(R_av2 - R_vida, 3),
            },
            "mse_w": {
                "rtn": mse_w_rtn,
                "vida_direct": mse_w_vida,
                "hadamard_vida": mse_w_hvida,
                "antivida_1_regressive": mse_w_av1,
                "antivida_2_hadamard_regressive": mse_w_av2,
                "paradox_av1_worse_W_better_Y": bool((mse_w_av1 > mse_w_vida) and (mse_y_av1 < mse_y_vida)),
            },
            "gtx1650_sm75_antivida2": {
                "cubin_ms": round(ms_av2_gpu, 4),
                "gpu_vs_cpu_rel_l2_err": gpu_err,
                "pack_av1_s": round(t_av1, 2),
                "pack_av2_s": round(t_av2, 2),
            },
        }
        results.append(entry)
        print(
            f"[{tag}] VIDA={R_vida:+.2f}% | Hadamard+VIDA={R_hvida:+.2f}% | "
            f"ANTIVIDA-1={R_av1:+.2f}% ({R_av1-R_vida:+.2f}pp) | "
            f"ANTIVIDA-2={R_av2:+.2f}% ({R_av2-R_vida:+.2f}pp) | "
            f"paradoja(MSE_W sube, MSE_Y baja)={entry['mse_w']['paradox_av1_worse_W_better_Y']} | "
            f"GTX1650={ms_av2_gpu:.3f}ms err={gpu_err:.5f}"
        )

    OUT_JSON.write_text(json.dumps({"models": results}, indent=2), encoding="utf-8")
    print("OK guardado:", OUT_JSON)


if __name__ == "__main__":
    main()
