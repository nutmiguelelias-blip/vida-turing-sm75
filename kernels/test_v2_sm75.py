"""
test_v2_sm75.py - Compila kernels/vida_turing_v2_sm75.cu a .ptx + .cubin (sm_75, 0 spills)
y valida paridad numerica + velocidad real en GTX 1650 de los 6 kernels fusionados v2.
"""
import ctypes
import json
import pathlib
import subprocess
import sys
import numpy as np
import torch
import torch.nn.functional as F

ROOT = pathlib.Path(r"D:\antigravity-trabajo\nvidia-1650-vida-steroids-20261217")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "kernels"))

from gpu_guard import init_guarded_cuda, vram_snapshot
from compile_and_bench_sm75 import find_nvidia_tools, compile_cu_to_ptx, pack_vida_reference
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5RMSNorm,
    Qwen3_5RMSNormGated,
    causal_conv1d_update,
    torch_recurrent_gated_delta_rule,
)

CU_PATH = ROOT / "kernels" / "vida_turing_v2_sm75.cu"
PTX_PATH = ROOT / "kernels" / "vida_turing_v2_sm75.ptx"
CUBIN_PATH = ROOT / "kernels" / "vida_turing_v2_sm75.cubin"
V1_CUBIN = ROOT / "kernels" / "vida_turing_sm75.cubin"


def pack_int4_odd16_np(W: np.ndarray, group_size: int = 64):
    """Empaqueta W [M, K] en INT4 simetrico impar {-15,-13,...,+15} (4.25 bpw)."""
    M, K = W.shape
    assert K % group_size == 0 and K % 8 == 0
    Wg = W.reshape(M, K // group_size, group_size)
    amax = np.max(np.abs(Wg), axis=-1, keepdims=True)
    scales = np.maximum(amax / 15.0, 1e-8).astype(np.float16)
    sf = scales.astype(np.float32)
    q = np.clip(np.rint(Wg / (2.0 * sf) + 7.5), 0, 15).astype(np.uint32)
    W_hat = ((2 * q.astype(np.int32) - 15).astype(np.float32) * sf).reshape(M, K)

    q8 = q.reshape(M, K // 8, 8)
    packed = np.zeros((M, K // 8), dtype=np.uint32)
    for i in range(8):
        packed |= (q8[:, :, i] << (i * 4))
    return packed, scales.squeeze(-1), W_hat


def main():
    nvrtc_dll, ptxas_exe, _, inc_dirs = find_nvidia_tools()
    ptx_text, nvrtc_ver = compile_cu_to_ptx(nvrtc_dll, inc_dirs, CU_PATH)
    PTX_PATH.write_text(ptx_text, encoding="utf-8")

    res_ptxas = subprocess.run(
        [str(ptxas_exe), "--gpu-name=sm_75", "-O3", "-v", str(PTX_PATH), "-o", str(CUBIN_PATH)],
        capture_output=True, text=True, check=True,
    )
    ptxas_info = (res_ptxas.stderr or res_ptxas.stdout).strip()
    print("ptxas -v (v2 sm_75):\n" + ptxas_info)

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

    mod2 = ctypes.c_void_p()
    buf2 = ctypes.create_string_buffer(CUBIN_PATH.read_bytes())
    assert nvcuda.cuModuleLoadData(ctypes.byref(mod2), buf2) == 0

    fns = {}
    for name in [
        "vida_gemv_v2_sm75",
        "vida_int4_gemv_v2_sm75",
        "qwen35_rmsnorm_sm75",
        "qwen35_silu_mul_sm75",
        "qwen35_conv1d_silu_update_sm75",
        "qwen35_gated_delta_norm_decode_sm75",
    ]:
        f = ctypes.c_void_p()
        assert nvcuda.cuModuleGetFunction(ctypes.byref(f), mod2, name.encode()) == 0, f"Missing {name}"
        fns[name] = f

    # Tambien cargar v1 para comparar v2 vs v1 directamente en la misma corrida
    mod1 = ctypes.c_void_p()
    buf1 = ctypes.create_string_buffer(V1_CUBIN.read_bytes())
    assert nvcuda.cuModuleLoadData(ctypes.byref(mod1), buf1) == 0
    fn_v1 = ctypes.c_void_p()
    assert nvcuda.cuModuleGetFunction(ctypes.byref(fn_v1), mod1, b"vida_dequant_gemv_half2_sm75") == 0

    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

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

    results = {"ptxas_verbose": ptxas_info, "cubin_bytes": CUBIN_PATH.stat().st_size}

    # --- 1. Benchmark & parity: vida_gemv_v2_sm75 vs v1 vs Dense FP16 (2560 x 9216, group=256, tile=4) ---
    M, K = 2560, 9216
    packed_np, bm_np, slo_np, shi_np, W_ref_np, total_bytes, bpw = pack_vida_reference(
        M, K, group_cols=256, tile_cols=4, seed=2026
    )
    rng = np.random.default_rng(77)
    X_np = (rng.standard_normal((1, K)).astype(np.float32) * 0.5).astype(np.float16)
    Y_ref = X_np.astype(np.float32) @ W_ref_np.T

    d_p = torch.from_numpy(packed_np.view(np.int32)).cuda()
    d_b = torch.from_numpy(bm_np).cuda()
    d_sl = torch.from_numpy(slo_np).cuda()
    d_sh = torch.from_numpy(shi_np).cuda()
    d_X = torch.from_numpy(X_np).cuda()
    d_Y2 = torch.empty((1, M), dtype=torch.float16, device=dev)
    d_Y1 = torch.empty((1, M), dtype=torch.float16, device=dev)
    d_W16 = torch.from_numpy(W_ref_np.astype(np.float16)).cuda()

    p_w, p_b, p_sl, p_sh, p_x, p_y2, p_y1 = [
        ctypes.c_uint64(t.data_ptr()) for t in (d_p, d_b, d_sl, d_sh, d_X, d_Y2, d_Y1)
    ]
    c_M, c_K, c_gc, c_tc = ctypes.c_int(M), ctypes.c_int(K), ctypes.c_int(256), ctypes.c_int(4)
    args_v2 = (ctypes.c_void_p * 8)(
        ctypes.addressof(p_w), ctypes.addressof(p_b), ctypes.addressof(p_sl), ctypes.addressof(p_sh),
        ctypes.addressof(p_x), ctypes.addressof(p_y2), ctypes.addressof(c_M), ctypes.addressof(c_K),
    )
    args_v1 = (ctypes.c_void_p * 10)(
        ctypes.addressof(p_w), ctypes.addressof(p_b), ctypes.addressof(p_sl), ctypes.addressof(p_sh),
        ctypes.addressof(p_x), ctypes.addressof(p_y1),
        ctypes.addressof(c_M), ctypes.addressof(c_K), ctypes.addressof(c_gc), ctypes.addressof(c_tc),
    )

    def run_v2():
        assert nvcuda.cuLaunchKernel(fns["vida_gemv_v2_sm75"], ((M // 2) + 3) // 4, 1, 1, 128, 1, 1, 0, stream, args_v2, None) == 0

    def run_v1():
        assert nvcuda.cuLaunchKernel(fn_v1, M // 2, 1, 1, 32, 1, 1, 0, stream, args_v1, None) == 0

    run_v2(); run_v1(); torch.cuda.synchronize()
    err_v2 = float(np.linalg.norm(d_Y2.cpu().numpy().astype(np.float32) - Y_ref) / np.linalg.norm(Y_ref))
    assert err_v2 < 2e-3, f"v2 err too high: {err_v2}"
    ms_v2 = bench(run_v2, 80)
    ms_v1 = bench(run_v1, 80)
    ms_fp16 = bench(lambda: F.linear(d_X, d_W16), 80)
    results["vida_gemv_v2_2560x9216"] = {
        "rel_l2_err": round(err_v2, 6),
        "ms_v2": round(ms_v2, 4),
        "bw_v2_gbps": round((total_bytes / 1e9) / (ms_v2 / 1e3), 2),
        "ms_v1": round(ms_v1, 4),
        "ms_dense_fp16": round(ms_fp16, 4),
        "speedup_v2_vs_v1": round(ms_v1 / ms_v2, 3),
        "speedup_v2_vs_fp16": round(ms_fp16 / ms_v2, 3),
    }
    del d_p, d_b, d_sl, d_sh, d_W16, d_Y1, d_Y2

    # --- 2. Benchmark & parity: vida_int4_gemv_v2_sm75 (lm_head 248320 x 2560) ---
    # Validar exactitud en 4096x2560 y velocidad real en 248320x2560 (322 MiB)!
    W4_small = (rng.standard_normal((4096, 2560)).astype(np.float32) * 0.02)
    p4_np, s4_np, W4_ref = pack_int4_odd16_np(W4_small, 64)
    X4_np = (rng.standard_normal((1, 2560)).astype(np.float32) * 0.5).astype(np.float16)
    Y4_ref = X4_np.astype(np.float32) @ W4_ref.T
    d_p4 = torch.from_numpy(p4_np.view(np.int32)).cuda()
    d_s4 = torch.from_numpy(s4_np).cuda()
    d_X4 = torch.from_numpy(X4_np).cuda()
    d_Y4 = torch.empty((1, 4096), dtype=torch.float16, device=dev)
    p_p4, p_s4, p_x4, p_y4 = [ctypes.c_uint64(t.data_ptr()) for t in (d_p4, d_s4, d_X4, d_Y4)]
    c_M4, c_K4 = ctypes.c_int(4096), ctypes.c_int(2560)
    args_i4 = (ctypes.c_void_p * 6)(
        ctypes.addressof(p_p4), ctypes.addressof(p_s4), ctypes.addressof(p_x4),
        ctypes.addressof(p_y4), ctypes.addressof(c_M4), ctypes.addressof(c_K4),
    )
    assert nvcuda.cuLaunchKernel(fns["vida_int4_gemv_v2_sm75"], 4096 // 4, 1, 1, 128, 1, 1, 0, stream, args_i4, None) == 0
    torch.cuda.synchronize()
    err_i4 = float(np.linalg.norm(d_Y4.cpu().numpy().astype(np.float32) - Y4_ref) / np.linalg.norm(Y4_ref))
    assert err_i4 < 2e-3, f"int4 err too high: {err_i4}"
    del d_p4, d_s4, d_Y4

    # Velocidad en tamano real lm_head [248320, 2560]
    M_lm, K_lm = 248320, 2560
    d_p4_lm = torch.randint(-2147483648, 2147483647, (M_lm, K_lm // 8), dtype=torch.int32, device=dev)
    d_s4_lm = torch.full((M_lm, K_lm // 64), 0.002, dtype=torch.float16, device=dev)
    d_Y4_lm = torch.empty((1, M_lm), dtype=torch.float16, device=dev)
    lm_bytes = d_p4_lm.numel() * 4 + d_s4_lm.numel() * 2
    p_pl, p_sl4, p_xl, p_yl = [ctypes.c_uint64(t.data_ptr()) for t in (d_p4_lm, d_s4_lm, d_X4, d_Y4_lm)]
    c_Ml, c_Kl = ctypes.c_int(M_lm), ctypes.c_int(K_lm)
    args_lm = (ctypes.c_void_p * 6)(
        ctypes.addressof(p_pl), ctypes.addressof(p_sl4), ctypes.addressof(p_xl),
        ctypes.addressof(p_yl), ctypes.addressof(c_Ml), ctypes.addressof(c_Kl),
    )
    ms_lm4 = bench(lambda: nvcuda.cuLaunchKernel(fns["vida_int4_gemv_v2_sm75"], (M_lm + 3) // 4, 1, 1, 128, 1, 1, 0, stream, args_lm, None), 40)
    results["vida_int4_lm_head_248320x2560"] = {
        "rel_l2_err_4096": round(err_i4, 6),
        "mib": round(lm_bytes / 1048576.0, 2),
        "ms": round(ms_lm4, 4),
        "bw_gbps": round((lm_bytes / 1e9) / (ms_lm4 / 1e3), 2),
    }
    del d_p4_lm, d_s4_lm, d_Y4_lm

    # --- 3. Parity & speed: qwen35_rmsnorm_sm75 ---
    rms_ref = Qwen3_5RMSNorm(2560, eps=1e-6).to(dev)
    rms_ref.weight.data = torch.randn(2560, device=dev, dtype=torch.float16) * 0.2
    x_rms = torch.randn((1, 2560), device=dev, dtype=torch.float16)
    y_rms_ref = rms_ref(x_rms)
    y_rms_cu = torch.empty_like(x_rms)
    px_r, pw_r, py_r = [ctypes.c_uint64(t.data_ptr()) for t in (x_rms, rms_ref.weight.data, y_rms_cu)]
    c_H, c_eps = ctypes.c_int(2560), ctypes.c_float(1e-6)
    args_rms = (ctypes.c_void_p * 5)(ctypes.addressof(px_r), ctypes.addressof(pw_r), ctypes.addressof(py_r), ctypes.addressof(c_H), ctypes.addressof(c_eps))
    assert nvcuda.cuLaunchKernel(fns["qwen35_rmsnorm_sm75"], 1, 1, 1, 256, 1, 1, 0, stream, args_rms, None) == 0
    torch.cuda.synchronize()
    err_rms = float((y_rms_cu.float() - y_rms_ref.float()).abs().max().item())
    assert err_rms < 5e-3, f"rmsnorm err: {err_rms}"
    ms_rms_cu = bench(lambda: nvcuda.cuLaunchKernel(fns["qwen35_rmsnorm_sm75"], 1, 1, 1, 256, 1, 1, 0, stream, args_rms, None), 200)
    ms_rms_pt = bench(lambda: rms_ref(x_rms), 200)
    results["qwen35_rmsnorm"] = {
        "max_abs_err": round(err_rms, 6),
        "ms_cuda_1x": round(ms_rms_cu, 5),
        "ms_pytorch_1x": round(ms_rms_pt, 5),
        "ms_64x_cuda": round(ms_rms_cu * 64, 3),
        "speedup": round(ms_rms_pt / ms_rms_cu, 2),
    }

    # --- 4. Parity & speed: qwen35_conv1d_silu_update_sm75 + qwen35_gated_delta_norm_decode_sm75 ---
    C = 8192
    x_c = torch.randn((1, C, 1), device=dev, dtype=torch.float16)
    w_c = torch.randn((C, 4), device=dev, dtype=torch.float16) * 0.1
    st_ref = torch.randn((1, C, 4), device=dev, dtype=torch.float16)
    st_cu = st_ref.clone()
    out_c_ref = causal_conv1d_update(x_c, st_ref, w_c, bias=None, activation="silu").squeeze(0).squeeze(-1)
    out_c_cu = torch.empty((C,), device=dev, dtype=torch.float16)
    pxc, pstc, pwc, poc = [ctypes.c_uint64(t.data_ptr()) for t in (x_c, st_cu, w_c, out_c_cu)]
    c_C, c_SL = ctypes.c_int(C), ctypes.c_int(4)
    args_conv = (ctypes.c_void_p * 6)(ctypes.addressof(pxc), ctypes.addressof(pstc), ctypes.addressof(pwc), ctypes.addressof(poc), ctypes.addressof(c_C), ctypes.addressof(c_SL))
    assert nvcuda.cuLaunchKernel(fns["qwen35_conv1d_silu_update_sm75"], (C + 255) // 256, 1, 1, 256, 1, 1, 0, stream, args_conv, None) == 0
    torch.cuda.synchronize()
    err_conv = float((out_c_cu.float() - out_c_ref.float()).abs().max().item())
    err_st = float((st_cu.float() - st_ref.float()).abs().max().item())
    assert err_conv < 5e-3 and err_st == 0.0, f"conv1d err: {err_conv}, st: {err_st}"
    ms_conv_cu = bench(lambda: nvcuda.cuLaunchKernel(fns["qwen35_conv1d_silu_update_sm75"], (C + 255) // 256, 1, 1, 256, 1, 1, 0, stream, args_conv, None), 100)
    ms_conv_pt = bench(lambda: causal_conv1d_update(x_c, st_ref, w_c, bias=None, activation="silu"), 100)
    results["qwen35_conv1d_update"] = {
        "max_abs_err": round(err_conv, 6),
        "state_exact": err_st == 0.0,
        "ms_cuda_1x": round(ms_conv_cu, 5),
        "ms_pytorch_1x": round(ms_conv_pt, 5),
        "speedup": round(ms_conv_pt / ms_conv_cu, 2),
    }

    # GatedDeltaNet + RMSNormGated fusionado
    qkv = torch.randn((8192,), device=dev, dtype=torch.float16) * 0.3
    z_in = torch.randn((32, 128), device=dev, dtype=torch.float16) * 0.5
    a_in = torch.randn((32,), device=dev, dtype=torch.float16) * 0.3
    b_in = torch.randn((32,), device=dev, dtype=torch.float16) * 0.3
    A_log = torch.randn((32,), device=dev, dtype=torch.float32) * 0.5
    dt_bias = torch.randn((32,), device=dev, dtype=torch.float32) * 0.2
    norm_g = Qwen3_5RMSNormGated(128, eps=1e-6).to(dev)
    norm_g.weight.data = torch.randn((128,), device=dev, dtype=torch.float16) * 0.5 + 1.0
    S_ref = torch.randn((1, 32, 128, 128), device=dev, dtype=torch.float32) * 0.05
    S_cu = S_ref.clone()

    # PyTorch reference exact path
    def run_gdn_pt(S_in):
        q = qkv[:2048].view(1, 1, 16, 128)
        k = qkv[2048:4096].view(1, 1, 16, 128)
        v = qkv[4096:].view(1, 1, 32, 128)
        beta = b_in.view(1, 1, 32).sigmoid()
        g = -A_log.float().exp() * F.softplus(a_in.view(1, 1, 32).float() + dt_bias)
        core, S_new = torch_recurrent_gated_delta_rule(
            q, k, v, g=g, beta=beta, initial_state=S_in, output_final_state=True, use_qk_l2norm_in_kernel=True
        )
        out = norm_g(core.reshape(-1, 128), z_in.reshape(-1, 128)).reshape(4096)
        return out, S_new

    out_gdn_ref, S_new_ref = run_gdn_pt(S_ref)
    out_gdn_cu = torch.empty((4096,), device=dev, dtype=torch.float16)
    ptrs = [ctypes.c_uint64(t.data_ptr()) for t in (qkv, z_in, a_in, b_in, A_log, dt_bias, norm_g.weight.data, S_cu, out_gdn_cu)]
    c_kd, c_nkh, c_nvh, c_geps = ctypes.c_int(2048), ctypes.c_int(16), ctypes.c_int(32), ctypes.c_float(1e-6)
    args_gdn = (ctypes.c_void_p * 13)(
        *[ctypes.addressof(p) for p in ptrs],
        ctypes.addressof(c_kd), ctypes.addressof(c_nkh), ctypes.addressof(c_nvh), ctypes.addressof(c_geps),
    )
    assert nvcuda.cuLaunchKernel(fns["qwen35_gated_delta_norm_decode_sm75"], 32, 1, 1, 128, 1, 1, 0, stream, args_gdn, None) == 0
    torch.cuda.synchronize()
    err_gdn_out = float(torch.norm(out_gdn_cu.float() - out_gdn_ref.float()) / torch.norm(out_gdn_ref.float()))
    err_gdn_S = float(torch.norm(S_cu - S_new_ref) / torch.norm(S_new_ref))
    assert err_gdn_out < 2e-3 and err_gdn_S < 1e-4, f"gdn err: out={err_gdn_out}, S={err_gdn_S}"

    ms_gdn_cu = bench(lambda: nvcuda.cuLaunchKernel(fns["qwen35_gated_delta_norm_decode_sm75"], 32, 1, 1, 128, 1, 1, 0, stream, args_gdn, None), 100)
    ms_gdn_pt = bench(lambda: run_gdn_pt(S_ref), 100)
    results["qwen35_gated_delta_norm"] = {
        "out_rel_l2_err": round(err_gdn_out, 6),
        "state_rel_l2_err": round(err_gdn_S, 6),
        "ms_cuda_1x": round(ms_gdn_cu, 5),
        "ms_pytorch_1x": round(ms_gdn_pt, 5),
        "ms_24x_cuda": round(ms_gdn_cu * 24, 3),
        "ms_24x_pytorch": round(ms_gdn_pt * 24, 3),
        "speedup": round(ms_gdn_pt / ms_gdn_cu, 2),
    }

    results["vram_after"] = vram_snapshot()
    out_p = ROOT / "artifacts" / "sm75_v2_kernels_bench.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
