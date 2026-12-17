"""
test_v3_sm75.py - Compila kernels/vida_turing_v3_sm75.cu a .ptx + .cubin (sm_75, 0 spills)
y valida paridad exacta + velocidad real en GTX 1650 de:
  1. fwht_256_sm75 (registros + warp shuffle vs matriz H_256 exacta FP64)
  2. vida_e2b_gemv_v3_sm75 (3.203125 bpw, 1x256, 4 escalas, LloydMax_Gauss vs ref FP32)
  3. vida_e2b_unpack_to_half_sm75 (paridad vs ref FP32)
"""
import ctypes
import json
import pathlib
import subprocess
import sys
import numpy as np
import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "kernels"))

from gpu_guard import init_guarded_cuda, vram_snapshot
from compile_and_bench_sm75 import find_nvidia_tools, compile_cu_to_ptx

CU_PATH = ROOT / "kernels" / "vida_turing_v3_sm75.cu"
PTX_PATH = ROOT / "kernels" / "vida_turing_v3_sm75.ptx"
CUBIN_PATH = ROOT / "kernels" / "vida_turing_v3_sm75.cubin"

LLOYD8_FP16 = np.array(
    [-7.0, -4.37109375, -2.458984375, -0.79736328125, 0.79736328125, 2.458984375, 4.37109375, 7.0],
    dtype=np.float32,
)

# Exactamente las mismas 16 escaleras pre-redondeadas a FP16 que en vida_turing_v3_sm75.cu
def build_e2b_ladders_fp32() -> np.ndarray:
    ladders = []
    for g in np.linspace(0.58, 0.88, 12):
        r = np.array([1.0, g, g * g, g * g * g], dtype=np.float16).astype(np.float32)
        ladders.append(r)
    for a in (0.45, 0.60, 0.80, 1.00):
        r = np.array([1.0, 2.0 ** (-a), 3.0 ** (-a), 4.0 ** (-a)], dtype=np.float16).astype(np.float32)
        ladders.append(r)
    return np.stack(ladders, axis=0)


def build_h256_fp64() -> np.ndarray:
    H = np.array([[1.0]], dtype=np.float64)
    for _ in range(8):
        H = np.block([[H, H], [H, -H]])
    return H / 16.0


def main():
    nvrtc_dll, ptxas_exe, _, inc_dirs = find_nvidia_tools()
    ptx_text, _ = compile_cu_to_ptx(nvrtc_dll, inc_dirs, CU_PATH)
    PTX_PATH.write_text(ptx_text, encoding="utf-8")

    res_ptxas = subprocess.run(
        [str(ptxas_exe), "--gpu-name=sm_75", "-O3", "-v", str(PTX_PATH), "-o", str(CUBIN_PATH)],
        capture_output=True, text=True, check=True,
    )
    ptxas_info = (res_ptxas.stderr or res_ptxas.stdout).strip()
    print("ptxas -v (v3 sm_75):\n" + ptxas_info)
    assert "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" in ptxas_info, "Unexpected spills!"

    guard = init_guarded_cuda(verbose=True)
    dev = torch.device("cuda:0")
    _ = torch.empty(1, device=dev)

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

    mod = ctypes.c_void_p()
    buf = ctypes.create_string_buffer(CUBIN_PATH.read_bytes())
    assert nvcuda.cuModuleLoadData(ctypes.byref(mod), buf) == 0

    fns = {}
    for name in ("fwht_256_sm75", "vida_e2b_gemv_v3_sm75", "vida_e2b_unpack_to_half_sm75"):
        fn = ctypes.c_void_p()
        assert nvcuda.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode()) == 0
        fns[name] = fn

    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

    def bench(fn, warmup=15, iters=80):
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

    results = {"ptxas_verbose": ptxas_info, "cubin_bytes": CUBIN_PATH.stat().st_size}

    # --- 1. Validar fwht_256_sm75 contra matriz H_256 exacta FP64 + roundtrip in-place ---
    H256 = build_h256_fp64()
    rng = np.random.default_rng(2026)
    X_np = (rng.standard_normal((4, 2560)).astype(np.float32) * 0.5).astype(np.float16)
    X_ref = (X_np.astype(np.float64).reshape(4, 10, 256) @ H256).reshape(4, 2560).astype(np.float32)

    d_X = torch.from_numpy(X_np).to(dev)
    d_Y = torch.empty_like(d_X)
    px, py = ctypes.c_uint64(d_X.data_ptr()), ctypes.c_uint64(d_Y.data_ptr())
    c_nr, c_k = ctypes.c_int(4), ctypes.c_int(2560)
    args_fw = (ctypes.c_void_p * 4)(ctypes.addressof(px), ctypes.addressof(py), ctypes.addressof(c_nr), ctypes.addressof(c_k))
    gx_fw = ((2560 // 256) + 3) // 4
    assert nvcuda.cuLaunchKernel(fns["fwht_256_sm75"], gx_fw, 4, 1, 128, 1, 1, 0, stream, args_fw, None) == 0
    torch.cuda.synchronize()
    err_fwht = float(np.linalg.norm(d_Y.cpu().numpy().astype(np.float32) - X_ref) / np.linalg.norm(X_ref))
    assert err_fwht < 1e-3, f"fwht_256_sm75 err too high: {err_fwht}"

    # Roundtrip in-place fwht(fwht(X)) == X
    d_rt = d_Y.clone()
    prt = ctypes.c_uint64(d_rt.data_ptr())
    args_rt = (ctypes.c_void_p * 4)(ctypes.addressof(prt), ctypes.addressof(prt), ctypes.addressof(c_nr), ctypes.addressof(c_k))
    assert nvcuda.cuLaunchKernel(fns["fwht_256_sm75"], gx_fw, 4, 1, 128, 1, 1, 0, stream, args_rt, None) == 0
    torch.cuda.synchronize()
    err_rt = float(np.linalg.norm(d_rt.cpu().numpy().astype(np.float32) - X_np.astype(np.float32)) / np.linalg.norm(X_np.astype(np.float32)))
    assert err_rt < 2e-3, f"fwht roundtrip err: {err_rt}"

    # Latencia B=1 para K=2560 y K=9216
    d_x1_2560 = torch.randn((1, 2560), device=dev, dtype=torch.float16)
    d_y1_2560 = torch.empty_like(d_x1_2560)
    px1, py1, c1, ck1 = ctypes.c_uint64(d_x1_2560.data_ptr()), ctypes.c_uint64(d_y1_2560.data_ptr()), ctypes.c_int(1), ctypes.c_int(2560)
    a_fw1 = (ctypes.c_void_p * 4)(ctypes.addressof(px1), ctypes.addressof(py1), ctypes.addressof(c1), ctypes.addressof(ck1))
    ms_fw_2560 = bench(lambda: nvcuda.cuLaunchKernel(fns["fwht_256_sm75"], ((10) + 3) // 4, 1, 1, 128, 1, 1, 0, stream, a_fw1, None), 20, 200)

    d_x1_9216 = torch.randn((1, 9216), device=dev, dtype=torch.float16)
    d_y1_9216 = torch.empty_like(d_x1_9216)
    px9, py9, ck9 = ctypes.c_uint64(d_x1_9216.data_ptr()), ctypes.c_uint64(d_y1_9216.data_ptr()), ctypes.c_int(9216)
    a_fw9 = (ctypes.c_void_p * 4)(ctypes.addressof(px9), ctypes.addressof(py9), ctypes.addressof(c1), ctypes.addressof(ck9))
    ms_fw_9216 = bench(lambda: nvcuda.cuLaunchKernel(fns["fwht_256_sm75"], ((36) + 3) // 4, 1, 1, 128, 1, 1, 0, stream, a_fw9, None), 20, 200)

    results["fwht_256_sm75"] = {
        "rel_l2_vs_fp64": round(err_fwht, 6),
        "inplace_roundtrip_rel_l2": round(err_rt, 6),
        "ms_b1_k2560": round(ms_fw_2560, 5),
        "ms_b1_k9216": round(ms_fw_9216, 5),
    }

    # --- 2. Validar vida_e2b_gemv_v3_sm75 y vida_e2b_unpack_to_half_sm75 en 2560 x 9216 ---
    from vida_turing_1650 import pack_int3_gpu
    M, K = 2560, 9216
    n_grp = K // 256
    ladders = build_e2b_ladders_fp32()

    # Generar datos E2b aleatorios validos con todos los indices de escalera 0..15 y tiers 0..3
    q_np = rng.integers(0, 8, size=(M, K), dtype=np.uint8)
    s1_np = (rng.uniform(0.002, 0.02, size=(M, n_grp))).astype(np.float16)
    lidx_np = rng.integers(0, 16, size=(M, n_grp), dtype=np.uint8)
    tiers_np = rng.integers(0, 4, size=(M, n_grp, 16), dtype=np.uint32)

    # Empaquetar tile_sel [M, n_grp] uint32 y ladder_idx_packed [(M*n_grp+1)//2] uint8
    sel_u32 = np.zeros((M, n_grp), dtype=np.uint32)
    for t in range(16):
        sel_u32 |= (tiers_np[:, :, t] << (t * 2))
    lidx_flat = lidx_np.reshape(-1)
    if lidx_flat.size % 2 == 1:
        lidx_flat = np.concatenate([lidx_flat, np.zeros(1, dtype=np.uint8)])
    lidx_packed = (lidx_flat[0::2] | (lidx_flat[1::2] << 4)).astype(np.uint8)

    # Reconstruccion de referencia exacta en FP32
    ratios = ladders[lidx_np[:, :, None], tiers_np]  # [M, n_grp, 16]
    sc_full = (s1_np.astype(np.float32)[:, :, None] * ratios)[:, :, :, None]
    W_ref = (LLOYD8_FP16[q_np].reshape(M, n_grp, 16, 16) * sc_full).reshape(M, K).astype(np.float32)

    X_test_np = (rng.standard_normal((1, K)).astype(np.float32) * 0.5).astype(np.float16)
    Y_ref = X_test_np.astype(np.float32) @ W_ref.T

    d_q = torch.from_numpy(q_np).to(dev)
    d_pw = pack_int3_gpu(d_q)
    del d_q
    d_sel = torch.from_numpy(sel_u32.view(np.int32)).to(dev)
    d_s1 = torch.from_numpy(s1_np).to(dev)
    d_lidx = torch.from_numpy(lidx_packed).to(dev)
    d_Xt = torch.from_numpy(X_test_np).to(dev)
    d_Yt = torch.empty((1, M), device=dev, dtype=torch.float16)
    d_Wout = torch.empty((M, K), device=dev, dtype=torch.float16)

    ptrs = [ctypes.c_uint64(t.data_ptr()) for t in (d_pw, d_sel, d_s1, d_lidx, d_Xt, d_Yt)]
    c_M, c_K = ctypes.c_int(M), ctypes.c_int(K)
    args_gemv = (ctypes.c_void_p * 8)(*[ctypes.addressof(p) for p in ptrs], ctypes.addressof(c_M), ctypes.addressof(c_K))
    gx_g = ((M // 2) + 3) // 4
    assert nvcuda.cuLaunchKernel(fns["vida_e2b_gemv_v3_sm75"], gx_g, 1, 1, 128, 1, 1, 0, stream, args_gemv, None) == 0
    torch.cuda.synchronize()
    err_gemv = float(np.linalg.norm(d_Yt.cpu().numpy().astype(np.float32) - Y_ref) / np.linalg.norm(Y_ref))
    assert err_gemv < 2e-3, f"vida_e2b_gemv_v3 err: {err_gemv}"

    # Validar unpack_to_half
    p_wo = ctypes.c_uint64(d_Wout.data_ptr())
    args_unp = (ctypes.c_void_p * 7)(
        ctypes.addressof(ptrs[0]), ctypes.addressof(ptrs[1]), ctypes.addressof(ptrs[2]), ctypes.addressof(ptrs[3]),
        ctypes.addressof(p_wo), ctypes.addressof(c_M), ctypes.addressof(c_K),
    )
    assert nvcuda.cuLaunchKernel(fns["vida_e2b_unpack_to_half_sm75"], K // 256, (M + 3) // 4, 1, 128, 1, 1, 0, stream, args_unp, None) == 0
    torch.cuda.synchronize()
    err_unp = float(np.linalg.norm(d_Wout.cpu().numpy().astype(np.float32) - W_ref) / np.linalg.norm(W_ref))
    assert err_unp < 2e-3, f"vida_e2b_unpack err: {err_unp}"

    total_bytes = d_pw.numel() * 4 + d_sel.numel() * 4 + d_s1.numel() * 2 + d_lidx.numel()
    ms_e2b = bench(lambda: nvcuda.cuLaunchKernel(fns["vida_e2b_gemv_v3_sm75"], gx_g, 1, 1, 128, 1, 1, 0, stream, args_gemv, None), 15, 80)
    ms_unp = bench(lambda: nvcuda.cuLaunchKernel(fns["vida_e2b_unpack_to_half_sm75"], K // 256, (M + 3) // 4, 1, 128, 1, 1, 0, stream, args_unp, None), 15, 60)
    ms_fp16 = bench(lambda: F.linear(d_Xt, d_Wout), 15, 60)

    results["vida_e2b_2560x9216"] = {
        "bpw": round((total_bytes * 8.0) / (M * K), 6),
        "total_mib": round(total_bytes / 1048576.0, 2),
        "gemv_rel_l2_err": round(err_gemv, 6),
        "unpack_rel_l2_err": round(err_unp, 6),
        "ms_gemv_v3": round(ms_e2b, 4),
        "bw_gemv_gbps": round((total_bytes / 1e9) / (ms_e2b / 1e3), 2),
        "ms_unpack": round(ms_unp, 4),
        "ms_dense_fp16": round(ms_fp16, 4),
        "speedup_v3_vs_fp16": round(ms_fp16 / ms_e2b, 3),
    }
    results["vram_after"] = vram_snapshot()

    out_p = ROOT / "artifacts" / "sm75_v3_e2b_kernels_bench.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
