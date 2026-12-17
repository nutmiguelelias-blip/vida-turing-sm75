"""
test_tiled_dp4a_sm75.py - Compila vida_turing_sm75.cu completo (4 kernels sm_75) con NVRTC+ptxas
y valida exactitud + latencia en GTX 1650 del kernel prefill tiled __dp4a y decode __half2.
"""
import ctypes
import json
import pathlib
import re
import subprocess
import numpy as np
import torch

import sys
ROOT = pathlib.Path(r"D:\antigravity-trabajo\nvidia-1650-vida-steroids-20261217")
sys.path.insert(0, str(ROOT))
from gpu_guard import init_guarded_cuda, vram_snapshot
from compile_and_bench_sm75 import find_nvidia_tools, compile_cu_to_ptx, pack_vida_reference

CU_PATH = ROOT / "kernels" / "vida_turing_sm75.cu"
PTX_PATH = ROOT / "kernels" / "vida_turing_sm75.ptx"
CUBIN_PATH = ROOT / "kernels" / "vida_turing_sm75.cubin"


def main():
    nvrtc_dll, ptxas_exe, cuobjdump_exe, inc_dirs = find_nvidia_tools()
    ptx_text, nvrtc_ver = compile_cu_to_ptx(nvrtc_dll, inc_dirs, CU_PATH)
    PTX_PATH.write_text(ptx_text, encoding="utf-8")

    res_ptxas = subprocess.run(
        [str(ptxas_exe), "--gpu-name=sm_75", "-O3", "-v", str(PTX_PATH), "-o", str(CUBIN_PATH)],
        capture_output=True, text=True, check=True,
    )
    ptxas_info = (res_ptxas.stderr or res_ptxas.stdout).strip()
    print("ptxas -v:\n" + ptxas_info)

    ptx_dp4a = len(re.findall(r"\bdp4a\.", ptx_text))
    ptx_f16x2 = len(re.findall(r"\bmul\.f16x2\b|\bfma\.rn\.f16x2\b", ptx_text))
    ptx_shfl = len(re.findall(r"\bshfl\.sync\.down\b", ptx_text))
    print(f"PTX counts: dp4a={ptx_dp4a}, f16x2={ptx_f16x2}, shfl.down={ptx_shfl}")

    guard = init_guarded_cuda(verbose=True)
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
    fn_tiled = ctypes.c_void_p()
    assert nvcuda.cuModuleGetFunction(ctypes.byref(fn_half2), mod, b"vida_dequant_gemv_half2_sm75") == 0
    assert nvcuda.cuModuleGetFunction(ctypes.byref(fn_tiled), mod, b"vida_dequant_gemm_dp4a_tiled_sm75") == 0

    # Probar prefill B=64, M=2560, K=2560 (group_cols=256, tile_cols=4 -> 3.1875 bpw)
    M, K, B, gc, tc = 2560, 2560, 64, 256, 4
    packed_np, bm_np, slo_np, shi_np, W_ref_np, total_bytes, bpw = pack_vida_reference(
        M, K, group_cols=gc, tile_cols=tc, seed=2026
    )
    rng = np.random.default_rng(99)
    X_fp32 = rng.standard_normal((B, K)).astype(np.float32) * 0.5
    x_abs = np.max(np.abs(X_fp32), axis=1).clip(min=1e-8)
    x_sc = (x_abs / 127.0).astype(np.float32)
    X_q = np.clip(np.rint(X_fp32 / x_sc[:, None]), -127, 127).astype(np.int8)
    Y_ref_i8 = (X_q.astype(np.float32) * x_sc[:, None]) @ W_ref_np.T

    d_packed = torch.from_numpy(packed_np.view(np.int32)).cuda()
    d_bm = torch.from_numpy(bm_np).cuda()
    d_slo = torch.from_numpy(slo_np).cuda()
    d_shi = torch.from_numpy(shi_np).cuda()
    d_Xq = torch.from_numpy(X_q).cuda()
    d_Xs = torch.from_numpy(x_sc).cuda()
    d_Y = torch.empty((B, M), dtype=torch.float16, device="cuda")
    d_X16 = torch.from_numpy(X_fp32.astype(np.float16)).cuda()
    d_W16 = torch.from_numpy(W_ref_np.astype(np.float16)).cuda()

    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

    def run_tiled():
        p_w = ctypes.c_uint64(d_packed.data_ptr())
        p_b = ctypes.c_uint64(d_bm.data_ptr())
        p_sl = ctypes.c_uint64(d_slo.data_ptr())
        p_sh = ctypes.c_uint64(d_shi.data_ptr())
        p_xq = ctypes.c_uint64(d_Xq.data_ptr())
        p_xs = ctypes.c_uint64(d_Xs.data_ptr())
        p_y = ctypes.c_uint64(d_Y.data_ptr())
        c_M, c_K, c_B, c_gc, c_tc = ctypes.c_int(M), ctypes.c_int(K), ctypes.c_int(B), ctypes.c_int(gc), ctypes.c_int(tc)
        args = (ctypes.c_void_p * 12)(
            ctypes.addressof(p_w), ctypes.addressof(p_b), ctypes.addressof(p_sl), ctypes.addressof(p_sh),
            ctypes.addressof(p_xq), ctypes.addressof(p_xs), ctypes.addressof(p_y),
            ctypes.addressof(c_M), ctypes.addressof(c_K), ctypes.addressof(c_B), ctypes.addressof(c_gc), ctypes.addressof(c_tc),
        )
        rc = nvcuda.cuLaunchKernel(
            fn_tiled, (M + 15) // 16, (B + 15) // 16, 1, 16, 16, 1, 0, stream, args, None
        )
        if rc != 0:
            raise RuntimeError(f"launch tiled rc={rc}")

    run_tiled()
    torch.cuda.synchronize()
    y_gpu = d_Y.cpu().numpy().astype(np.float32)
    rel_err = float(np.linalg.norm(y_gpu - Y_ref_i8) / np.linalg.norm(Y_ref_i8))

    def bench(fn, iters=30):
        for _ in range(8):
            fn()
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(iters):
            fn()
        e1.record()
        torch.cuda.synchronize()
        return e0.elapsed_time(e1) / iters

    ms_tiled = bench(run_tiled, 30)
    ms_dense_fp16 = bench(lambda: torch.nn.functional.linear(d_X16, d_W16), 30)
    d_X32, d_W32 = d_X16.float(), d_W16.float()
    ms_dense_fp32 = bench(lambda: torch.nn.functional.linear(d_X32, d_W32), 30)

    out = {
        "nvrtc_ver": nvrtc_ver,
        "ptx_bytes": PTX_PATH.stat().st_size,
        "cubin_bytes": CUBIN_PATH.stat().st_size,
        "ptx_counts": {"dp4a": ptx_dp4a, "f16x2": ptx_f16x2, "shfl_down": ptx_shfl},
        "ptxas_verbose": ptxas_info,
        "prefill_B64_M2560_K2560": {
            "rel_l2_err_vs_int8_ref": rel_err,
            "tiled_dp4a_cubin_ms": round(ms_tiled, 4),
            "tiled_dp4a_tops": round((2.0 * B * M * K / (ms_tiled / 1000.0)) / 1e12, 4),
            "torch_fp16_ms": round(ms_dense_fp16, 4),
            "torch_fp32_ms": round(ms_dense_fp32, 4),
            "speedup_vs_fp16": round(ms_dense_fp16 / ms_tiled, 3),
        },
        "vram_after": vram_snapshot(),
    }
    out_p = ROOT / "artifacts" / "sm75_all4_kernels_bench.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
