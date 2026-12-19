"""
build_and_test_cubin.py - Compile native_c/vida_qwen35_c_sm75.cu -> .ptx + .cubin
using .venv NVRTC + ptxas --gpu-name=sm_75 -O3 -v, verify ZERO register spills on
all 13 kernels, and run bit-for-bit / rel_l2 < 1e-3 parity tests on GTX 1650
against PyTorch Qwen3_5Attention (real layer_03 weights, 8 prefill + 5 decode steps),
INT4 embed_tokens, FP16 GEMV, add_inplace, and argmax.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import pathlib
import subprocess
import sys
import time

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from vida_compiler import (
    compile_cu_to_ptx,
    find_nvidia_tools,
    parse_ptxas_verbose,
)

CU_PATH = SCRIPT_DIR / "vida_qwen35_c_sm75.cu"
PTX_PATH = SCRIPT_DIR / "vida_qwen35_c_sm75.ptx"
CUBIN_PATH = SCRIPT_DIR / "vida_qwen35_c_sm75.cubin"

EXPECTED_KERNELS = [
    "fwht_256_sm75",
    "vida_e2b_gemv_v3_sm75",
    "vida_int4_gemv_v2_sm75",
    "qwen35_rmsnorm_sm75",
    "qwen35_silu_mul_sm75",
    "qwen35_conv1d_silu_update_sm75",
    "qwen35_gated_delta_norm_decode_sm75",
    "qwen35_int4_embed_lookup_sm75",
    "qwen35_fp16_gemv_sm75",
    "qwen35_add_inplace_f16_sm75",
    "qwen35_full_attn_prep_rope_kv_sm75",
    "qwen35_full_attn_gqa_gate_sm75",
    "qwen35_argmax_f16_sm75",
]


def compile_cubin() -> dict:
    tc = find_nvidia_tools()
    if tc.ptxas_exe is None:
        raise RuntimeError("ptxas.exe not found in .venv nvidia packages or PATH")

    print(f"[build] NVRTC: {tc.nvrtc_lib}")
    print(f"[build] ptxas: {tc.ptxas_exe} ({tc.ptxas_version})")
    t0 = time.perf_counter()

    ptx_text, nvrtc_ver, compute_arch, nvrtc_log = compile_cu_to_ptx(
        CU_PATH, target_arch="sm_75", toolchain=tc
    )
    if nvrtc_log:
        print(f"[build] NVRTC log:\n{nvrtc_log}")
    PTX_PATH.write_text(ptx_text, encoding="utf-8")

    cmd = [
        str(tc.ptxas_exe),
        "--gpu-name=sm_75",
        "-O3",
        "-v",
        str(PTX_PATH),
        "-o",
        str(CUBIN_PATH),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    verbose_out = (res.stdout + "\n" + res.stderr).strip()
    if res.returncode != 0:
        raise RuntimeError(f"ptxas failed (rc={res.returncode}):\n{verbose_out}")

    parsed = parse_ptxas_verbose(verbose_out)
    elapsed = time.perf_counter() - t0
    print(f"[build] Compiled {CUBIN_PATH.name} ({CUBIN_PATH.stat().st_size:,} B) in {elapsed:.2f}s (NVRTC {nvrtc_ver}, {compute_arch})")
    print(f"{'Kernel':<38} {'Regs':>5} {'Stack':>6} {'SpSt':>5} {'SpLd':>5} {'Smem':>6} {'Cmem0':>6} {'Status':>8}")
    print("-" * 86)

    kernels_info = parsed["kernels"]
    all_ok = True
    for kname in EXPECTED_KERNELS:
        if kname not in kernels_info:
            print(f"{kname:<38} MISSING!")
            all_ok = False
            continue
        st = kernels_info[kname]
        ok = (
            st["stack_frame_bytes"] == 0
            and st["spill_stores_bytes"] == 0
            and st["spill_loads_bytes"] == 0
        )
        if not ok:
            all_ok = False
        print(
            f"{kname:<38} {st['registers']:>5d} {st['stack_frame_bytes']:>6d} "
            f"{st['spill_stores_bytes']:>5d} {st['spill_loads_bytes']:>5d} "
            f"{st['smem_bytes']:>6d} {st['cmem0_bytes']:>6d} {'OK' if ok else 'SPILL!':>8}"
        )

    assert len(kernels_info) == len(EXPECTED_KERNELS), (
        f"Expected {len(EXPECTED_KERNELS)} kernels, found {len(kernels_info)}: {list(kernels_info.keys())}"
    )
    assert all_ok, "FAILED: One or more kernels reported register spills or stack frame > 0!"
    print(f"[build] PASS: All {len(EXPECTED_KERNELS)}/13 kernels verified 0 stack frame, 0 spill stores, 0 spill loads.")
    return {
        "nvrtc_version": nvrtc_ver,
        "ptxas_version": tc.ptxas_version,
        "cubin_bytes": CUBIN_PATH.stat().st_size,
        "ptx_bytes": PTX_PATH.stat().st_size,
        "kernels": kernels_info,
    }


class DirectCubinLoader:
    """Minimal nvcuda.dll wrapper for testing our unified cubin directly via cuLaunchKernel."""

    def __init__(self, cubin_path: pathlib.Path):
        self.cu = ctypes.WinDLL("nvcuda.dll")
        self.cu.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self.cu.cuModuleLoadData.restype = ctypes.c_int
        self.cu.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        self.cu.cuModuleGetFunction.restype = ctypes.c_int
        self.cu.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
        ]
        self.cu.cuLaunchKernel.restype = ctypes.c_int

        data = cubin_path.read_bytes()
        self._buf = ctypes.create_string_buffer(data)
        self.mod = ctypes.c_void_p()
        rc = self.cu.cuModuleLoadData(ctypes.byref(self.mod), ctypes.cast(self._buf, ctypes.c_void_p))
        assert rc == 0, f"cuModuleLoadData failed rc={rc}"

        self.funcs: dict[str, ctypes.c_void_p] = {}
        for name in EXPECTED_KERNELS:
            fn = ctypes.c_void_p()
            rc = self.cu.cuModuleGetFunction(ctypes.byref(fn), self.mod, name.encode("utf-8"))
            assert rc == 0, f"cuModuleGetFunction({name}) failed rc={rc}"
            self.funcs[name] = fn

    def launch(self, name: str, grid: tuple[int, int, int], block: tuple[int, int, int], params: list, stream: int = 0):
        arr = (ctypes.c_void_p * len(params))(*(ctypes.addressof(p) for p in params))
        rc = self.cu.cuLaunchKernel(
            self.funcs[name],
            grid[0], grid[1], grid[2],
            block[0], block[1], block[2],
            0, ctypes.c_void_p(stream),
            arr, None,
        )
        assert rc == 0, f"cuLaunchKernel({name}) failed rc={rc}"


def rel_l2(a, b) -> float:
    af = a.float()
    bf = b.float()
    denom = bf.norm().item()
    if denom < 1e-12:
        return (af - bf).abs().max().item()
    return (af - bf).norm().item() / denom


def run_gpu_tests() -> dict:
    from gpu_guard import configure_workspace_env, init_guarded_cuda, vram_snapshot
    configure_workspace_env()

    import torch
    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5DecoderLayer,
        Qwen3_5TextRotaryEmbedding,
    )
    from vida_turing_v2 import int4_dequant_rows
    from vida_turing_v3 import load_layer_v3_to_gpu

    guard = init_guarded_cuda(verbose=True)
    print(f"[gpu] Guard mode: {guard['mode']}, device={torch.cuda.get_device_name(0)}")

    device = torch.device("cuda:0")
    torch.cuda.init()
    _ = torch.empty((1,), device=device)
    rt = DirectCubinLoader(CUBIN_PATH)
    stream = torch.cuda.current_stream(device).cuda_stream
    results: dict = {}

    # ------------------------------------------------------------------
    # Test 1: qwen35_int4_embed_lookup_sm75 against real embed_tokens
    # ------------------------------------------------------------------
    print("\n[test 1] qwen35_int4_embed_lookup_sm75 (real INT4 embed_tokens)...")
    emb_path = ROOT_DIR / "compressed_qwen35_4b" / "vida_v4_cal_v2" / "embed_and_norm_int4_v4.pt"
    if not emb_path.exists():
        emb_path = ROOT_DIR / "compressed_qwen35_4b" / "vida" / "embed_and_norm_int4.pt"
    emb_bundle = torch.load(emb_path, map_location="cpu", weights_only=False)
    emb_mod = emb_bundle["model.language_model.embed_tokens.weight"]
    packed_i4 = emb_mod["packed_int4"].to(device=device).contiguous()
    scales_i4 = emb_mod["scales"].to(device=device).contiguous()
    K_emb = int(emb_mod["K_pad"])
    emb_gpu_mod = {"packed_int4": packed_i4, "scales": scales_i4, "group_size": 64, "K_pad": K_emb, "K_orig": K_emb}

    out_emb = torch.empty((K_emb,), device=device, dtype=torch.float16)
    max_emb_rel = 0.0
    max_emb_abs = 0.0
    for tid in [0, 1, 42, 12345, 248044, 248319]:
        p_w = ctypes.c_uint64(packed_i4.data_ptr())
        p_s = ctypes.c_uint64(scales_i4.data_ptr())
        c_tid = ctypes.c_int32(tid)
        p_o = ctypes.c_uint64(out_emb.data_ptr())
        c_k = ctypes.c_int32(K_emb)
        rt.launch(
            "qwen35_int4_embed_lookup_sm75",
            (((K_emb // 8) + 255) // 256, 1, 1),
            (256, 1, 1),
            [p_w, p_s, c_tid, p_o, c_k],
            stream=stream,
        )
        torch.cuda.synchronize()
        ref = int4_dequant_rows(emb_gpu_mod, torch.tensor([tid], device=device), out_dtype=torch.float16)[0]
        r_l2 = rel_l2(out_emb, ref)
        m_ab = (out_emb.float() - ref.float()).abs().max().item()
        max_emb_rel = max(max_emb_rel, r_l2)
        max_emb_abs = max(max_emb_abs, m_ab)
    del packed_i4, scales_i4, emb_bundle, emb_mod, emb_gpu_mod
    torch.cuda.empty_cache()
    print(f"  PASS: max_rel_l2={max_emb_rel:.3e}, max_abs={max_emb_abs:.3e}")
    assert max_emb_rel < 1e-4
    results["int4_embed_lookup"] = {"max_rel_l2": max_emb_rel, "max_abs": max_emb_abs}

    # ------------------------------------------------------------------
    # Test 2: qwen35_fp16_gemv_sm75 ([32, 2560] and fallback [17, 131])
    # ------------------------------------------------------------------
    print("\n[test 2] qwen35_fp16_gemv_sm75...")
    torch.manual_seed(1234)
    fp16_gemv_errs = {}
    for M, K in [(32, 2560), (17, 131)]:
        W = torch.randn((M, K), device=device, dtype=torch.float16) * 0.1
        X = torch.randn((1, K), device=device, dtype=torch.float16)
        Y = torch.empty((1, M), device=device, dtype=torch.float16)
        p_w = ctypes.c_uint64(W.data_ptr())
        p_x = ctypes.c_uint64(X.data_ptr())
        p_y = ctypes.c_uint64(Y.data_ptr())
        c_m = ctypes.c_int32(M)
        c_k = ctypes.c_int32(K)
        rt.launch(
            "qwen35_fp16_gemv_sm75",
            ((M + 3) // 4, 1, 1),
            (128, 1, 1),
            [p_w, p_x, p_y, c_m, c_k],
            stream=stream,
        )
        torch.cuda.synchronize()
        ref = torch.matmul(X.float(), W.float().t()).half()
        r_l2 = rel_l2(Y, ref)
        print(f"  shape=({M},{K}) rel_l2={r_l2:.3e}")
        assert r_l2 < 1e-3
        fp16_gemv_errs[f"{M}x{K}"] = r_l2
    results["fp16_gemv"] = fp16_gemv_errs

    # ------------------------------------------------------------------
    # Test 3: qwen35_add_inplace_f16_sm75
    # ------------------------------------------------------------------
    print("\n[test 3] qwen35_add_inplace_f16_sm75...")
    a = torch.randn((2560,), device=device, dtype=torch.float16)
    b = torch.randn((2560,), device=device, dtype=torch.float16)
    ref = (a.float() + b.float()).half()
    dst = a.clone()
    p_d = ctypes.c_uint64(dst.data_ptr())
    p_s = ctypes.c_uint64(b.data_ptr())
    c_n = ctypes.c_int32(2560)
    rt.launch("qwen35_add_inplace_f16_sm75", ((2560 + 255) // 256, 1, 1), (256, 1, 1), [p_d, p_s, c_n], stream=stream)
    torch.cuda.synchronize()
    add_max_abs = (dst.float() - ref.float()).abs().max().item()
    print(f"  PASS: max_abs={add_max_abs:.3e}")
    assert add_max_abs == 0.0
    results["add_inplace_f16"] = {"max_abs": add_max_abs}

    # ------------------------------------------------------------------
    # Test 4: qwen35_argmax_f16_sm75 (V=248320 + ties + negatives + timing)
    # ------------------------------------------------------------------
    print("\n[test 4] qwen35_argmax_f16_sm75 (V=248320)...")
    V = 248320
    out_idx = torch.empty((1,), device=device, dtype=torch.int32)
    out_val = torch.empty((1,), device=device, dtype=torch.float32)

    test_cases = [
        ("random", torch.randn((V,), device=device, dtype=torch.float16) * 5.0),
        ("all_negative", -torch.rand((V,), device=device, dtype=torch.float16) * 10.0 - 1.0),
    ]
    tie_logits = torch.full((V,), -3.0, device=device, dtype=torch.float16)
    tie_logits[77777] = torch.tensor(12.5, dtype=torch.float16)
    tie_logits[200000] = torch.tensor(12.5, dtype=torch.float16)
    test_cases.append(("exact_tie_lowest_idx", tie_logits))

    edge_logits = torch.full((V,), -5.0, device=device, dtype=torch.float16)
    edge_logits[V - 1] = torch.tensor(9.25, dtype=torch.float16)
    test_cases.append(("last_element", edge_logits))

    for cname, logits in test_cases:
        p_l = ctypes.c_uint64(logits.data_ptr())
        p_i = ctypes.c_uint64(out_idx.data_ptr())
        p_v = ctypes.c_uint64(out_val.data_ptr())
        c_v = ctypes.c_int32(V)
        rt.launch("qwen35_argmax_f16_sm75", (1, 1, 1), (256, 1, 1), [p_l, p_i, p_v, c_v], stream=stream)
        torch.cuda.synchronize()
        ref_idx = int(torch.argmax(logits.float()).item())
        ref_val = float(logits[ref_idx].float().item())
        got_idx = int(out_idx.item())
        got_val = float(out_val.item())
        assert got_idx == ref_idx, f"argmax {cname}: got {got_idx}, expected {ref_idx}"
        assert abs(got_val - ref_val) < 1e-6, f"argmax val {cname}: got {got_val}, expected {ref_val}"
        print(f"  {cname}: idx={got_idx} (ref={ref_idx}), val={got_val:.4f} PASS")

    # Also verify out_max_val == NULL (0) works safely
    p_l = ctypes.c_uint64(test_cases[0][1].data_ptr())
    p_i = ctypes.c_uint64(out_idx.data_ptr())
    p_null = ctypes.c_uint64(0)
    c_v = ctypes.c_int32(V)
    rt.launch("qwen35_argmax_f16_sm75", (1, 1, 1), (256, 1, 1), [p_l, p_i, p_null, c_v], stream=stream)
    torch.cuda.synchronize()
    assert int(out_idx.item()) == int(torch.argmax(test_cases[0][1].float()).item())

    # Latency benchmark (50 iters)
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(50):
        rt.launch("qwen35_argmax_f16_sm75", (1, 1, 1), (256, 1, 1), [p_l, p_i, p_null, c_v], stream=stream)
    ev1.record()
    torch.cuda.synchronize()
    argmax_us = (ev0.elapsed_time(ev1) * 1000.0) / 50.0
    print(f"  argmax latency (V=248320): {argmax_us:.2f} us")
    results["argmax_f16"] = {"exact_match": True, "latency_us": argmax_us}

    # ------------------------------------------------------------------
    # Test 5: FullAttention (prep_rope_kv + gqa_gate + E2b q/k/v/o)
    #         vs exact PyTorch Qwen3_5Attention on REAL layer_03 weights
    #         (prefill 8 steps + decode 5 steps = 13 sequential steps)
    # ------------------------------------------------------------------
    print("\n[test 5] FullAttention parity vs PyTorch Qwen3_5Attention (real layer_03, 8 prefill + 5 decode)...")
    cfg_path = (
        ROOT_DIR
        / ".cache"
        / "hf"
        / "hub"
        / "models--Qwen--Qwen3.5-4B"
        / "snapshots"
        / "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
        / "config.json"
    )
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    full_cfg = Qwen3_5Config(**raw_cfg)
    text_cfg = full_cfg.text_config
    text_cfg._attn_implementation = "eager"

    layer3_dict = torch.load(
        ROOT_DIR / "compressed_qwen35_4b" / "vida_v4_cal_v2" / "layer_03.pt",
        map_location="cpu",
        weights_only=False,
    )
    layer3 = Qwen3_5DecoderLayer(text_cfg, layer_idx=3).to(device=device, dtype=torch.float16)
    load_layer_v3_to_gpu(layer3, layer3_dict, device=device, fuse_ops=False)
    layer3.eval()
    rotary_emb = Qwen3_5TextRotaryEmbedding(config=text_cfg).to(device=device)

    attn = layer3.self_attn
    num_heads = text_cfg.num_attention_heads       # 16
    num_kv_heads = text_cfg.num_key_value_heads    # 4
    head_dim = text_cfg.head_dim                   # 256
    rotary_dim = int(head_dim * text_cfg.rope_parameters["partial_rotary_factor"])  # 64
    rope_theta = float(text_cfg.rope_parameters["rope_theta"])                      # 1e7
    rms_eps = float(text_cfg.rms_norm_eps)                                          # 1e-6
    scale = 1.0 / math.sqrt(head_dim)                                               # 0.0625

    q_norm_w = attn.q_norm.weight.data.to(dtype=torch.float16, device=device).contiguous()
    k_norm_w = attn.k_norm.weight.data.to(dtype=torch.float16, device=device).contiguous()

    max_seq = 64
    k_cache = torch.zeros((max_seq, num_kv_heads, head_dim), device=device, dtype=torch.float16)
    v_cache = torch.zeros((max_seq, num_kv_heads, head_dim), device=device, dtype=torch.float16)
    x_rot_2560 = torch.empty((1, 2560), device=device, dtype=torch.float16)
    x_rot_4096 = torch.empty((1, 4096), device=device, dtype=torch.float16)
    q_proj_buf = torch.empty((1, num_heads * head_dim * 2), device=device, dtype=torch.float16)
    k_proj_buf = torch.empty((1, num_kv_heads * head_dim), device=device, dtype=torch.float16)
    v_proj_buf = torch.empty((1, num_kv_heads * head_dim), device=device, dtype=torch.float16)
    q_out_buf = torch.empty((num_heads, head_dim), device=device, dtype=torch.float16)
    gate_out_buf = torch.empty((num_heads, head_dim), device=device, dtype=torch.float16)
    attn_out_buf = torch.empty((1, num_heads * head_dim), device=device, dtype=torch.float16)
    final_o_buf = torch.empty((1, 2560), device=device, dtype=torch.float16)

    def run_e2b(vida_lin, x_rot_buf, y_buf):
        m = vida_lin.mod
        M_p = int(m["M_pad"])
        K_p = int(m["K_pad"])
        p0 = ctypes.c_uint64(m["packed_int3"].data_ptr())
        p1 = ctypes.c_uint64(m["tile_sel"].data_ptr())
        p2 = ctypes.c_uint64(m["scales_s1"].data_ptr())
        p3 = ctypes.c_uint64(m["ladder_idx"].data_ptr())
        p4 = ctypes.c_uint64(x_rot_buf.data_ptr())
        p5 = ctypes.c_uint64(y_buf.data_ptr())
        cm = ctypes.c_int32(M_p)
        ck = ctypes.c_int32(K_p)
        rt.launch(
            "vida_e2b_gemv_v3_sm75",
            ((((M_p + 1) // 2) + 3) // 4, 1, 1),
            (128, 1, 1),
            [p0, p1, p2, p3, p4, p5, cm, ck],
            stream=stream,
        )

    def run_fwht(x_in, y_out, K_dim):
        p0 = ctypes.c_uint64(x_in.data_ptr())
        p1 = ctypes.c_uint64(y_out.data_ptr())
        c_nr = ctypes.c_int32(1)
        c_k = ctypes.c_int32(K_dim)
        rt.launch(
            "fwht_256_sm75",
            (((K_dim // 256) + 3) // 4, 1, 1),
            (128, 1, 1),
            [p0, p1, c_nr, c_k],
            stream=stream,
        )

    torch.manual_seed(2026)
    n_prefill = 8
    n_decode = 5
    total_steps = n_prefill + n_decode
    # Realistic hidden states (unit variance)
    xs_all = torch.randn((1, total_steps, 2560), device=device, dtype=torch.float16)

    # PyTorch reference: run exact Qwen3_5Attention token-by-token (8 prefill + 5 decode = 13 steps)
    # matching B=1 sequential prefill & decode in vida_qwen35.exe, PLUS verify against batched prefill!
    py_cache = DynamicCache(config=text_cfg)
    py_outputs = []
    with torch.no_grad():
        for pos in range(total_steps):
            x_step = xs_all[:, pos : pos + 1, :]
            pos_t = torch.tensor([[pos]], device=device)
            cos_t, sin_t = rotary_emb(x_step, pos_t)
            out_step, _ = attn(
                hidden_states=x_step,
                position_embeddings=(cos_t, sin_t),
                attention_mask=None,
                cache=py_cache,
            )
            py_outputs.append(out_step[0, 0].clone())

        # Cross-check batched 8-token causal prefill (FP32 matmul reference) vs step-by-step PyTorch
        py_cache_batch = DynamicCache(config=text_cfg)
        x_pre = xs_all[:, :n_prefill, :]
        pos_pre = torch.arange(0, n_prefill, device=device).unsqueeze(0)
        cos_pre, sin_pre = rotary_emb(x_pre, pos_pre)
        causal = torch.triu(torch.full((n_prefill, n_prefill), float("-inf"), device=device, dtype=torch.float16), diagonal=1)
        out_batch_pre, _ = attn(
            hidden_states=x_pre,
            position_embeddings=(cos_pre, sin_pre),
            attention_mask=causal.view(1, 1, n_prefill, n_prefill),
            cache=py_cache_batch,
        )
        batch_vs_seq = max(rel_l2(out_batch_pre[0, t], py_outputs[t]) for t in range(n_prefill))
        print(f"  [sanity] PyTorch batched-8 vs PyTorch B=1 seq max_rel_l2 = {batch_vs_seq:.6e}")

    # Now run our unified .cubin token-by-token for all 13 steps (prefill 0..7 + decode 8..12)
    step_errs = []
    for pos in range(total_steps):
        x_tok = xs_all[0, pos : pos + 1, :].contiguous()
        run_fwht(x_tok, x_rot_2560, 2560)
        run_e2b(attn.q_proj, x_rot_2560, q_proj_buf)
        run_e2b(attn.k_proj, x_rot_2560, k_proj_buf)
        run_e2b(attn.v_proj, x_rot_2560, v_proj_buf)

        p_args_prep = [
            ctypes.c_uint64(q_proj_buf.data_ptr()),
            ctypes.c_uint64(k_proj_buf.data_ptr()),
            ctypes.c_uint64(v_proj_buf.data_ptr()),
            ctypes.c_uint64(q_norm_w.data_ptr()),
            ctypes.c_uint64(k_norm_w.data_ptr()),
            ctypes.c_uint64(q_out_buf.data_ptr()),
            ctypes.c_uint64(gate_out_buf.data_ptr()),
            ctypes.c_uint64(k_cache.data_ptr()),
            ctypes.c_uint64(v_cache.data_ptr()),
            ctypes.c_int32(pos),
            ctypes.c_int32(num_heads),
            ctypes.c_int32(num_kv_heads),
            ctypes.c_int32(head_dim),
            ctypes.c_int32(rotary_dim),
            ctypes.c_float(rope_theta),
            ctypes.c_float(rms_eps),
        ]
        rt.launch(
            "qwen35_full_attn_prep_rope_kv_sm75",
            (num_heads + num_kv_heads, 1, 1),
            (256, 1, 1),
            p_args_prep,
            stream=stream,
        )

        p_args_gqa = [
            ctypes.c_uint64(q_out_buf.data_ptr()),
            ctypes.c_uint64(gate_out_buf.data_ptr()),
            ctypes.c_uint64(k_cache.data_ptr()),
            ctypes.c_uint64(v_cache.data_ptr()),
            ctypes.c_uint64(attn_out_buf.data_ptr()),
            ctypes.c_int32(pos),
            ctypes.c_int32(num_heads),
            ctypes.c_int32(num_kv_heads),
            ctypes.c_int32(head_dim),
            ctypes.c_float(scale),
        ]
        rt.launch(
            "qwen35_full_attn_gqa_gate_sm75",
            (num_heads, 1, 1),
            (256, 1, 1),
            p_args_gqa,
            stream=stream,
        )

        run_fwht(attn_out_buf, x_rot_4096, 4096)
        run_e2b(attn.o_proj, x_rot_4096, final_o_buf)
        torch.cuda.synchronize()

        err = rel_l2(final_o_buf[0], py_outputs[pos])
        phase = "prefill" if pos < n_prefill else "decode"
        step_errs.append((pos, phase, err))
        print(f"  step {pos:2d} ({phase:7s}): rel_l2 = {err:.6e}")
        assert err < 1e-3, f"FullAttention parity failed at step {pos} ({phase}): rel_l2={err}"

    # Also test high position RoPE accuracy (pos=1024) directly on prep_rope_kv
    print("\n[test 5b] High-pos RoPE parity (pos=1024)...")
    pos_hi = 1024
    k_cache_hi = torch.zeros((pos_hi + 1, num_kv_heads, head_dim), device=device, dtype=torch.float16)
    v_cache_hi = torch.zeros((pos_hi + 1, num_kv_heads, head_dim), device=device, dtype=torch.float16)
    with torch.no_grad():
        x_hi = xs_all[:, 0:1, :]
        q_raw_p, gate_p = torch.chunk(attn.q_proj(x_hi).view(1, 1, num_heads, head_dim * 2), 2, dim=-1)
        q_n = attn.q_norm(q_raw_p).transpose(1, 2)
        k_n = attn.k_norm(attn.k_proj(x_hi).view(1, 1, num_kv_heads, head_dim)).transpose(1, 2)
        cos_hi, sin_hi = rotary_emb(x_hi, torch.tensor([[pos_hi]], device=device))
        from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb
        q_ref_hi, k_ref_hi = apply_rotary_pos_emb(q_n, k_n, cos_hi, sin_hi)
        q_ref_hi = q_ref_hi[0, :, 0, :]  # [16, 256]
        k_ref_hi = k_ref_hi[0, :, 0, :]  # [4, 256]

    run_fwht(xs_all[0, 0:1, :].contiguous(), x_rot_2560, 2560)
    run_e2b(attn.q_proj, x_rot_2560, q_proj_buf)
    run_e2b(attn.k_proj, x_rot_2560, k_proj_buf)
    run_e2b(attn.v_proj, x_rot_2560, v_proj_buf)
    rt.launch(
        "qwen35_full_attn_prep_rope_kv_sm75",
        (num_heads + num_kv_heads, 1, 1),
        (256, 1, 1),
        [
            ctypes.c_uint64(q_proj_buf.data_ptr()),
            ctypes.c_uint64(k_proj_buf.data_ptr()),
            ctypes.c_uint64(v_proj_buf.data_ptr()),
            ctypes.c_uint64(q_norm_w.data_ptr()),
            ctypes.c_uint64(k_norm_w.data_ptr()),
            ctypes.c_uint64(q_out_buf.data_ptr()),
            ctypes.c_uint64(gate_out_buf.data_ptr()),
            ctypes.c_uint64(k_cache_hi.data_ptr()),
            ctypes.c_uint64(v_cache_hi.data_ptr()),
            ctypes.c_int32(pos_hi),
            ctypes.c_int32(num_heads),
            ctypes.c_int32(num_kv_heads),
            ctypes.c_int32(head_dim),
            ctypes.c_int32(rotary_dim),
            ctypes.c_float(rope_theta),
            ctypes.c_float(rms_eps),
        ],
        stream=stream,
    )
    torch.cuda.synchronize()
    q_hi_err = rel_l2(q_out_buf, q_ref_hi)
    k_hi_err = rel_l2(k_cache_hi[pos_hi], k_ref_hi)
    print(f"  pos=1024 RoPE: q_rel_l2={q_hi_err:.3e}, k_rel_l2={k_hi_err:.3e}")
    assert q_hi_err < 1e-3 and k_hi_err < 1e-3

    max_pre = max(e for _, ph, e in step_errs if ph == "prefill")
    max_dec = max(e for _, ph, e in step_errs if ph == "decode")
    results["full_attention_layer03"] = {
        "prefill_8_max_rel_l2": max_pre,
        "decode_5_max_rel_l2": max_dec,
        "pos1024_rope_q_rel_l2": q_hi_err,
        "pos1024_rope_k_rel_l2": k_hi_err,
    }
    print(f"\n[ALL TESTS PASSED] layer_03 prefill max_rel_l2={max_pre:.3e}, decode max_rel_l2={max_dec:.3e}")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compile-only", action="store_true", help="Compile .ptx/.cubin and verify 0 spills (CPU only)")
    args = ap.parse_args()

    build_info = compile_cubin()
    if not args.compile_only:
        test_info = run_gpu_tests()
        summary = {"build": build_info, "tests": test_info}
        print("\n[summary]", json.dumps(summary["tests"], indent=2))


if __name__ == "__main__":
    main()
