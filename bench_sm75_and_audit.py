"""
bench_sm75_and_audit.py - Auditoria de entorno sm_75, modulo C/AVX2, microbenchmarks CUDA y metadatos HF.
"""

from __future__ import annotations

import ctypes
import gc
import json
import os
import time
import numpy as np
import psutil

from gpu_guard import WORKSPACE_DIR, configure_workspace_env, init_guarded_cuda, vram_snapshot

configure_workspace_env()

import torch
from huggingface_hub import hf_hub_download, list_repo_files


def audit_native_avx2_dll() -> dict:
    dll_path = os.path.join(WORKSPACE_DIR, "native", "vida_pack_avx2.dll")
    lib = ctypes.CDLL(dll_path)

    u8p = ctypes.POINTER(ctypes.c_uint8)
    u16p = ctypes.POINTER(ctypes.c_uint16)
    u32p = ctypes.POINTER(ctypes.c_uint32)
    f32p = ctypes.POINTER(ctypes.c_float)

    lib.vida_pack_int3_array.argtypes = [u8p, u32p, ctypes.c_size_t]
    lib.vida_unpack_int3_array.argtypes = [u32p, u8p, ctypes.c_size_t]
    lib.rtn_quantize_pack_f32.argtypes = [f32p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, u32p, u16p]
    lib.rtn_dequant_f32_avx2.argtypes = [u32p, u16p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, f32p]
    lib.vida_quantize_2x2_cascade_f32.argtypes = [
        f32p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_float, u32p, u8p, u16p, u16p
    ]
    lib.vida_dequant_2x2_cascade_f32_avx2.argtypes = [
        u32p, u8p, u16p, u16p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, f32p
    ]

    # 1. Exact roundtrip test for INT3 packing
    rng = np.random.default_rng(42)
    codes = rng.integers(0, 8, size=4096, dtype=np.uint8)
    packed = np.zeros((4096 // 32) * 3, dtype=np.uint32)
    unpacked = np.zeros_like(codes)
    lib.vida_pack_int3_array(
        codes.ctypes.data_as(u8p), packed.ctypes.data_as(u32p), codes.size
    )
    lib.vida_unpack_int3_array(
        packed.ctypes.data_as(u32p), unpacked.ctypes.data_as(u8p), codes.size
    )
    assert np.array_equal(codes, unpacked), "INT3 pack/unpack mismatch!"

    # 2. Benchmark VIDA-2x2 cascade vs RTN on realistic heavy-tailed matrix (2048 x 2048)
    M, K = 2048, 2048
    W = (rng.standard_normal((M, K)).astype(np.float32) * 0.02)
    # Inject realistic channel/block outliers (similar a capas MLP/Attention)
    outlier_mask = rng.random((M // 2, K // 4)) < 0.05
    for rp in range(M // 2):
        for t in range(K // 4):
            if outlier_mask[rp, t]:
                W[2 * rp : 2 * rp + 2, 4 * t : 4 * t + 4] *= 5.5

    group_cols = 256  # G = 512 pesos por grupo (2 filas x 256 cols)
    tile_cols = 4     # par 2x4 (8 pesos) -> 1 bit cada 8 pesos = 0.125 bpw
    n_groups_vida = (M // 2) * (K // group_cols)
    n_tiles = (M // 2) * (K // tile_cols)

    vida_packed = np.zeros((M * K // 32) * 3, dtype=np.uint32)
    vida_bitmap = np.zeros((n_tiles + 7) // 8, dtype=np.uint8)
    vida_lo = np.zeros(n_groups_vida, dtype=np.uint16)
    vida_hi = np.zeros(n_groups_vida, dtype=np.uint16)
    vida_rec = np.zeros((M, K), dtype=np.float32)

    t0 = time.perf_counter()
    lib.vida_quantize_2x2_cascade_f32(
        W.ctypes.data_as(f32p), M, K, group_cols, tile_cols, ctypes.c_float(0.25),
        vida_packed.ctypes.data_as(u32p), vida_bitmap.ctypes.data_as(u8p),
        vida_lo.ctypes.data_as(u16p), vida_hi.ctypes.data_as(u16p)
    )
    t_pack_vida = time.perf_counter() - t0

    # Warmup + timing AVX2 dequant
    for _ in range(3):
        lib.vida_dequant_2x2_cascade_f32_avx2(
            vida_packed.ctypes.data_as(u32p), vida_bitmap.ctypes.data_as(u8p),
            vida_lo.ctypes.data_as(u16p), vida_hi.ctypes.data_as(u16p),
            M, K, group_cols, tile_cols, vida_rec.ctypes.data_as(f32p)
        )
    t0 = time.perf_counter()
    for _ in range(10):
        lib.vida_dequant_2x2_cascade_f32_avx2(
            vida_packed.ctypes.data_as(u32p), vida_bitmap.ctypes.data_as(u8p),
            vida_lo.ctypes.data_as(u16p), vida_hi.ctypes.data_as(u16p),
            M, K, group_cols, tile_cols, vida_rec.ctypes.data_as(f32p)
        )
    t_dequant_vida = (time.perf_counter() - t0) / 10.0

    # RTN at matched group size g=128 (3.125 bpw) and g=64 (3.250 bpw)
    rtn_res = {}
    for gs in (64, 128):
        rtn_packed = np.zeros((M * K // 32) * 3, dtype=np.uint32)
        rtn_scales = np.zeros((M * K) // gs, dtype=np.uint16)
        rtn_rec = np.zeros((M, K), dtype=np.float32)
        lib.rtn_quantize_pack_f32(
            W.ctypes.data_as(f32p), M, K, gs, rtn_packed.ctypes.data_as(u32p), rtn_scales.ctypes.data_as(u16p)
        )
        t0 = time.perf_counter()
        for _ in range(10):
            lib.rtn_dequant_f32_avx2(
                rtn_packed.ctypes.data_as(u32p), rtn_scales.ctypes.data_as(u16p),
                M, K, gs, rtn_rec.ctypes.data_as(f32p)
            )
        t_dq_rtn = (time.perf_counter() - t0) / 10.0
        mse_rtn = float(np.mean((W - rtn_rec) ** 2))
        bytes_rtn = rtn_packed.nbytes + rtn_scales.nbytes
        rtn_res[f"g{gs}"] = {
            "bytes": bytes_rtn,
            "bpw": round(bytes_rtn * 8.0 / (M * K), 4),
            "mse": mse_rtn,
            "dequant_ms": round(t_dq_rtn * 1000.0, 2),
        }

    mse_vida = float(np.mean((W - vida_rec) ** 2))
    bytes_vida = vida_packed.nbytes + vida_bitmap.nbytes + vida_lo.nbytes + vida_hi.nbytes
    return {
        "int3_roundtrip_ok": True,
        "test_shape": [M, K],
        "vida_cascade": {
            "bytes": bytes_vida,
            "bpw": round(bytes_vida * 8.0 / (M * K), 4),
            "mse": mse_vida,
            "pack_ms": round(t_pack_vida * 1000.0, 2),
            "dequant_avx2_ms": round(t_dequant_vida * 1000.0, 2),
            "dequant_gbps": round((M * K * 4 / 1e9) / t_dequant_vida, 2),
        },
        "rtn_baselines": rtn_res,
    }


def benchmark_cuda_sm75() -> dict:
    guard_info = init_guarded_cuda(verbose=True)
    device = torch.device("cuda:0")
    results = {"guard": guard_info, "torch_version": torch.__version__, "cuda_version": torch.version.cuda}

    # Matmul benchmarks sized safely within <= 730 MiB cap
    # Shapes typical for Qwen3.5-4B: 2560x2560 and 2560x6912 with batch B=256 (prefill) and B=1 (decode)
    gemm_bench = {}
    for B, M, K in [(256, 2560, 2560), (512, 2048, 2048), (1, 2560, 6912)]:
        key = f"B{B}_M{M}_K{K}"
        gemm_bench[key] = {}
        for dtype_name, dt in [("fp32", torch.float32), ("fp16", torch.float16), ("bf16", torch.bfloat16)]:
            try:
                a = torch.randn((B, K), device=device, dtype=dt)
                b = torch.randn((K, M), device=device, dtype=dt)
                for _ in range(5):
                    c = torch.matmul(a, b)
                torch.cuda.synchronize()
                iters = 30 if B > 1 else 60
                t0 = time.perf_counter()
                for _ in range(iters):
                    c = torch.matmul(a, b)
                torch.cuda.synchronize()
                dt_s = (time.perf_counter() - t0) / iters
                flops = 2.0 * B * M * K
                tflops = (flops / dt_s) / 1e12
                gemm_bench[key][dtype_name] = {
                    "ms": round(dt_s * 1000.0, 4),
                    "tflops": round(tflops, 4),
                }
                del a, b, c
                torch.cuda.empty_cache()
            except Exception as exc:
                gemm_bench[key][dtype_name] = {"error": str(exc)}

        # Test INT8 torch._int_mm on sm_75 (requires M, N, K multiples of 8, B >= 17 in some PyTorch builds)
        if B >= 32:
            try:
                a_i8 = torch.randint(-127, 127, (B, K), device=device, dtype=torch.int8)
                b_i8 = torch.randint(-127, 127, (K, M), device=device, dtype=torch.int8)
                for _ in range(5):
                    c_i32 = torch._int_mm(a_i8, b_i8)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(30):
                    c_i32 = torch._int_mm(a_i8, b_i8)
                torch.cuda.synchronize()
                dt_s = (time.perf_counter() - t0) / 30.0
                tops = ((2.0 * B * M * K) / dt_s) / 1e12
                gemm_bench[key]["int8_int_mm"] = {
                    "ms": round(dt_s * 1000.0, 4),
                    "tops": round(tops, 4),
                }
                del a_i8, b_i8, c_i32
                torch.cuda.empty_cache()
            except Exception as exc:
                gemm_bench[key]["int8_int_mm"] = {"error": str(exc)}

    results["gemm"] = gemm_bench

    # PCIe H2D streaming bandwidth test: FP16 layer (2560x6912 = 35.4 MB) vs packed VIDA (~7.1 MB)
    # Using pin_memory=True and dedicated cuda.Stream
    stream = torch.cuda.Stream(device=device)
    rows, cols = 2560, 6912
    host_fp16 = torch.empty((rows, cols), dtype=torch.float16, pin_memory=True)
    host_fp16.normal_(0, 0.02)
    gpu_fp16 = torch.empty((rows, cols), dtype=torch.float16, device=device)

    # Packed VIDA size at ~3.25 bpw = 40.6% of FP16 bytes
    packed_bytes_len = int(rows * cols * 3.25 / 8)
    host_vida = torch.empty(packed_bytes_len, dtype=torch.uint8, pin_memory=True)
    gpu_vida = torch.empty(packed_bytes_len, dtype=torch.uint8, device=device)

    for _ in range(5):
        with torch.cuda.stream(stream):
            gpu_fp16.copy_(host_fp16, non_blocking=True)
    stream.synchronize()

    t0 = time.perf_counter()
    for _ in range(25):
        with torch.cuda.stream(stream):
            gpu_fp16.copy_(host_fp16, non_blocking=True)
    stream.synchronize()
    t_h2d_fp16 = (time.perf_counter() - t0) / 25.0

    t0 = time.perf_counter()
    for _ in range(25):
        with torch.cuda.stream(stream):
            gpu_vida.copy_(host_vida, non_blocking=True)
    stream.synchronize()
    t_h2d_vida = (time.perf_counter() - t0) / 25.0

    fp16_mb = host_fp16.numel() * 2 / (1024 * 1024)
    vida_mb = packed_bytes_len / (1024 * 1024)
    results["pcie_streaming"] = {
        "fp16_layer_mib": round(fp16_mb, 2),
        "fp16_h2d_ms": round(t_h2d_fp16 * 1000.0, 3),
        "fp16_h2d_gbps": round((host_fp16.numel() * 2 / 1e9) / t_h2d_fp16, 2),
        "vida_packed_mib": round(vida_mb, 2),
        "vida_h2d_ms": round(t_h2d_vida * 1000.0, 3),
        "vida_h2d_gbps": round((packed_bytes_len / 1e9) / t_h2d_vida, 2),
        "effective_transfer_speedup": round(t_h2d_fp16 / t_h2d_vida, 2),
    }

    del host_fp16, gpu_fp16, host_vida, gpu_vida
    torch.cuda.empty_cache()
    results["vram_after_bench"] = vram_snapshot()
    return results


def inspect_hf_models() -> dict:
    info = {}
    for repo in ["Qwen/Qwen3.5-4B", "Qwen/Qwen4-35B-A3B"]:
        try:
            files = list_repo_files(repo)
            cfg_path = hf_hub_download(repo_id=repo, filename="config.json")
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            idx_data = None
            if "model.safetensors.index.json" in files:
                idx_path = hf_hub_download(repo_id=repo, filename="model.safetensors.index.json")
                with open(idx_path, "r", encoding="utf-8") as f:
                    idx_data = json.load(f)
            safetensors_files = [fn for fn in files if fn.endswith(".safetensors")]
            info[repo] = {
                "safetensors_files": safetensors_files,
                "config": cfg,
                "total_size_bytes_index": idx_data.get("metadata", {}).get("total_size") if idx_data else None,
                "num_tensors_index": len(idx_data.get("weight_map", {})) if idx_data else None,
                "sample_tensor_keys": list(idx_data.get("weight_map", {}).keys())[:25] if idx_data else [],
            }
        except Exception as exc:
            info[repo] = {"error": str(exc)}
    return info


if __name__ == "__main__":
    print("=== 1. Native C/AVX2 Module Audit ===")
    native_res = audit_native_avx2_dll()
    print(json.dumps(native_res, indent=2))

    print("\n=== 2. CUDA sm_75 Microbenchmarks ===")
    cuda_res = benchmark_cuda_sm75()
    print(json.dumps(cuda_res, indent=2))

    print("\n=== 3. HuggingFace Model Metadata Audit ===")
    hf_res = inspect_hf_models()
    print(json.dumps(hf_res, indent=2))

    proc = psutil.Process()
    print(f"\nProcess RSS: {proc.memory_info().rss / (1024*1024):.1f} MiB")

    out_path = os.path.join(WORKSPACE_DIR, "artifacts", "audit_sm75_and_models.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"native": native_res, "cuda": cuda_res, "hf": hf_res}, f, indent=2)
    print(f"Saved: {out_path}")
