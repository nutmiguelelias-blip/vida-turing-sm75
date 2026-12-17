"""
Compilador portátil NVRTC + ptxas (sm_75) y benchmark en vivo en NVIDIA GeForce GTX 1650
para kernels\vida_turing_sm75.cu (__half2 y __dp4a).
No requiere UAC ni reinstalar drivers; respeta estrictamente el tope VRAM de convivencia.
"""
import ctypes
import json
import os
import pathlib
import re
import site
import subprocess
import sys
import time
import numpy as np
import torch

ROOT = pathlib.Path(r"D:\antigravity-trabajo\nvidia-1650-vida-steroids-20261217")
KERNELS = ROOT / "kernels"
ARTIFACTS = ROOT / "artifacts"
CU_PATH = KERNELS / "vida_turing_sm75.cu"
PTX_PATH = KERNELS / "vida_turing_sm75.ptx"
CUBIN_PATH = KERNELS / "vida_turing_sm75.cubin"
SASS_PATH = KERNELS / "vida_turing_sm75.sass.txt"
OUT_JSON = ARTIFACTS / "sm75_native_cubin_bench.json"


def find_nvidia_tools():
    sp_dirs = [pathlib.Path(p) for p in site.getsitepackages()]
    nv_root = None
    for sp in sp_dirs:
        cand = sp / "nvidia"
        if cand.exists():
            nv_root = cand
            break
    if nv_root is None:
        raise RuntimeError("No se encontro carpeta nvidia/ en site-packages")

    bin_dirs = []
    inc_dirs = []
    nvrtc_dll = None
    ptxas_exe = None
    cuobjdump_exe = None

    for sub in nv_root.iterdir():
        if not sub.is_dir():
            continue
        bdir = sub / "bin"
        idir = sub / "include"
        if bdir.exists():
            bin_dirs.append(bdir)
            for f in bdir.iterdir():
                lname = f.name.lower()
                if lname.startswith("nvrtc64_") and lname.endswith(".dll") and "builtins" not in lname:
                    nvrtc_dll = f
                elif lname == "ptxas.exe":
                    ptxas_exe = f
                elif lname == "cuobjdump.exe":
                    cuobjdump_exe = f
        if idir.exists():
            inc_dirs.append(idir)

    # Also check nvcc/bin inside cuda_nvcc
    for bdir in bin_dirs:
        os.add_dll_directory(str(bdir))
        os.environ["PATH"] = str(bdir) + os.pathsep + os.environ.get("PATH", "")

    if not nvrtc_dll or not ptxas_exe:
        raise RuntimeError(
            f"Herramientas faltantes: nvrtc={nvrtc_dll}, ptxas={ptxas_exe}"
        )
    return nvrtc_dll, ptxas_exe, cuobjdump_exe, inc_dirs


def compile_cu_to_ptx(nvrtc_dll_path: pathlib.Path, inc_dirs: list[pathlib.Path], cu_path: pathlib.Path) -> str:
    nvrtc = ctypes.WinDLL(str(nvrtc_dll_path))

    nvrtc.nvrtcVersion.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
    nvrtc.nvrtcVersion.restype = ctypes.c_int
    maj, minor = ctypes.c_int(), ctypes.c_int()
    nvrtc.nvrtcVersion(ctypes.byref(maj), ctypes.byref(minor))
    print(f"NVRTC cargado: {nvrtc_dll_path.name} (v{maj.value}.{minor.value})")

    nvrtc.nvrtcCreateProgram.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.POINTER(ctypes.c_char_p),
    ]
    nvrtc.nvrtcCreateProgram.restype = ctypes.c_int
    nvrtc.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    nvrtc.nvrtcCompileProgram.restype = ctypes.c_int
    nvrtc.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetProgramLogSize.restype = ctypes.c_int
    nvrtc.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    nvrtc.nvrtcGetProgramLog.restype = ctypes.c_int
    nvrtc.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetPTXSize.restype = ctypes.c_int
    nvrtc.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    nvrtc.nvrtcGetPTX.restype = ctypes.c_int
    nvrtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    nvrtc.nvrtcDestroyProgram.restype = ctypes.c_int

    src = cu_path.read_text(encoding="utf-8").encode("utf-8")
    prog = ctypes.c_void_p()
    rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src, cu_path.name.encode("utf-8"), 0, None, None)
    if rc != 0:
        raise RuntimeError(f"nvrtcCreateProgram rc={rc}")

    opts = [
        b"--gpu-architecture=compute_75",
        b"--use_fast_math",
        b"--std=c++17",
    ] + [f"-I{d}".encode("utf-8") for d in inc_dirs]
    c_opts = (ctypes.c_char_p * len(opts))(*opts)

    rc = nvrtc.nvrtcCompileProgram(prog, len(opts), c_opts)
    log_sz = ctypes.c_size_t()
    nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
    log_txt = ""
    if log_sz.value > 1:
        buf = ctypes.create_string_buffer(log_sz.value)
        nvrtc.nvrtcGetProgramLog(prog, buf)
        log_txt = buf.value.decode("utf-8", errors="replace")
    if rc != 0:
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        raise RuntimeError(f"nvrtcCompileProgram fallo (rc={rc}):\n{log_txt}")
    if log_txt.strip():
        print("NVRTC log:", log_txt.strip())

    ptx_sz = ctypes.c_size_t()
    nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
    ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
    nvrtc.nvrtcGetPTX(prog, ptx_buf)
    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
    return ptx_buf.value.decode("utf-8", errors="replace"), f"{maj.value}.{minor.value}"


def pack_vida_reference(M: int, K: int, group_cols: int = 64, tile_cols: int = 2, seed: int = 42):
    """Genera matriz realista empaquetada exactamente en el formato binario de vida_turing_sm75.cu."""
    rng = np.random.default_rng(seed)
    assert M % 2 == 0 and K % 32 == 0 and group_cols % 32 == 0 and 32 % tile_cols == 0

    q = rng.integers(0, 8, size=(M, K), dtype=np.uint32)  # niveles 0..7 -> c = 2*q - 7
    # Empaquetar 32 pesos x 3 bits -> 3 uint32 por chunk
    chunks_per_row = K // 32
    q_ch = q.reshape(M, chunks_per_row, 32)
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

    num_pairs = M // 2
    groups_per_pair = K // group_cols
    tiles_per_pair = K // tile_cols
    is_hi = (rng.random((num_pairs, tiles_per_pair)) < 0.25).astype(np.uint8)
    # Empaquetar bitmap LSB-first en uint8
    flat_bits = is_hi.reshape(-1)
    assert flat_bits.size % 8 == 0
    bm_reshaped = flat_bits.reshape(-1, 8)
    bitmap = np.zeros(bm_reshaped.shape[0], dtype=np.uint8)
    for b in range(8):
        bitmap |= (bm_reshaped[:, b] << b).astype(np.uint8)

    scales_lo = rng.uniform(0.002, 0.008, size=(num_pairs, groups_per_pair)).astype(np.float16)
    scales_hi = (scales_lo.astype(np.float32) * rng.uniform(1.8, 3.0, size=(num_pairs, groups_per_pair))).astype(np.float16)

    # Reconstruir matriz densa exacta FP32 para validacion
    c_int = (2 * q.astype(np.int32) - 7).astype(np.float32)
    s_lo_exp = np.repeat(np.repeat(scales_lo.astype(np.float32), 2, axis=0), group_cols, axis=1)
    s_hi_exp = np.repeat(np.repeat(scales_hi.astype(np.float32), 2, axis=0), group_cols, axis=1)
    hi_exp = np.repeat(np.repeat(is_hi.astype(np.bool_), 2, axis=0), tile_cols, axis=1)
    W_ref = c_int * np.where(hi_exp, s_hi_exp, s_lo_exp)

    total_bytes = packed.nbytes + bitmap.nbytes + scales_lo.nbytes + scales_hi.nbytes
    bpw = (total_bytes * 8.0) / (M * K)
    return packed, bitmap, scales_lo.reshape(-1), scales_hi.reshape(-1), W_ref, total_bytes, bpw


def get_free_vram_mib():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free,memory.used,temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    parts = [p.strip() for p in out.split(",")]
    return float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])


def main():
    nvrtc_dll, ptxas_exe, cuobjdump_exe, inc_dirs = find_nvidia_tools()
    ptx_text, nvrtc_ver = compile_cu_to_ptx(nvrtc_dll, inc_dirs, CU_PATH)
    PTX_PATH.write_text(ptx_text, encoding="utf-8")
    print(f"PTX generado: {PTX_PATH} ({PTX_PATH.stat().st_size} bytes)")

    res_ptxas = subprocess.run(
        [str(ptxas_exe), "--gpu-name=sm_75", "-O3", "-v", str(PTX_PATH), "-o", str(CUBIN_PATH)],
        capture_output=True,
        text=True,
        check=True,
    )
    ptxas_info = (res_ptxas.stderr or res_ptxas.stdout).strip()
    print("ptxas -v (sm_75):\n" + ptxas_info)

    ptx_dp4a = len(re.findall(r"\bdp4a\.", ptx_text))
    ptx_f16x2 = len(re.findall(r"\bmul\.f16x2\b|\bfma\.rn\.f16x2\b", ptx_text))
    ptx_shfl = len(re.findall(r"\bshfl\.sync\.down\b", ptx_text))
    print(f"PTX verificado: dp4a={ptx_dp4a}, f16x2={ptx_f16x2}, shfl.sync.down={ptx_shfl}")

    count_idp = count_hmul2 = count_shfl = None
    if cuobjdump_exe is not None:
        res_sass = subprocess.run(
            [str(cuobjdump_exe), "--dump-sass", str(CUBIN_PATH)],
            capture_output=True,
            text=True,
            check=True,
        )
        SASS_PATH.write_text(res_sass.stdout, encoding="utf-8")
        sass_txt = res_sass.stdout
        count_idp = len(re.findall(r"\bIDP\.", sass_txt))
        count_hmul2 = len(re.findall(r"\bHMUL2\b|\bHFMA2\b", sass_txt))
        count_shfl = len(re.findall(r"\bSHFL\.", sass_txt))
        print(f"SASS verificado ({SASS_PATH.stat().st_size} bytes): IDP(dp4a)={count_idp}, HMUL2/HFMA2={count_hmul2}, SHFL={count_shfl}")

    free_mib, used_mib, temp_c, pwr_w = get_free_vram_mib()
    print(f"GTX 1650 antes de benchmark: free={free_mib:.0f} MiB, used={used_mib:.0f} MiB, temp={temp_c:.0f}C, pwr={pwr_w:.2f}W")

    report = {
        "toolchain": {
            "nvrtc_dll": str(nvrtc_dll),
            "nvrtc_version": nvrtc_ver,
            "ptxas": str(ptxas_exe),
            "cuobjdump": str(cuobjdump_exe) if cuobjdump_exe else None,
            "target_arch": "sm_75",
            "ptx_bytes": PTX_PATH.stat().st_size,
            "cubin_bytes": CUBIN_PATH.stat().st_size,
            "ptxas_verbose": ptxas_info,
        },
        "ptx_audit": {
            "ptx_path": str(PTX_PATH),
            "dp4a_instructions": ptx_dp4a,
            "f16x2_instructions": ptx_f16x2,
            "shfl_down_instructions": ptx_shfl,
        },
        "sass_audit": {
            "sass_path": str(SASS_PATH) if cuobjdump_exe else None,
            "idp_dp4a_instructions": count_idp,
            "hmul2_hfma2_instructions": count_hmul2,
            "shfl_warp_reduce_instructions": count_shfl,
        },
        "gpu_pre": {
            "free_mib": free_mib,
            "used_mib": used_mib,
            "temperature_c": temp_c,
            "power_w": pwr_w,
        },
        "gpu_bench": None,
    }

    if free_mib < 350.0:
        print("AVISO: VRAM libre < 350 MiB; omitiendo ejecucion en GPU para proteger PID activo.")
        OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return

    # Guardia estricta: tope 8% (~327 MiB) en GTX 1650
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

    cubin_bytes = CUBIN_PATH.read_bytes()
    cubin_buf = ctypes.create_string_buffer(cubin_bytes)
    mod = ctypes.c_void_p()
    rc = nvcuda.cuModuleLoadData(ctypes.byref(mod), cubin_buf)
    if rc != 0:
        raise RuntimeError(f"cuModuleLoadData fallo rc={rc}")

    fn_half2 = ctypes.c_void_p()
    fn_dp4a = ctypes.c_void_p()
    assert nvcuda.cuModuleGetFunction(ctypes.byref(fn_half2), mod, b"vida_dequant_gemv_half2_sm75") == 0
    assert nvcuda.cuModuleGetFunction(ctypes.byref(fn_dp4a), mod, b"vida_dequant_gemv_dp4a_sm75") == 0

    # Dimensiones reales de Qwen3.5-4B MLP down_proj: M=2560, K=9216, B=1 (decode)
    M, K, B, group_cols, tile_cols = 2560, 9216, 1, 64, 2
    packed_np, bm_np, slo_np, shi_np, W_ref_np, total_bytes, bpw = pack_vida_reference(
        M, K, group_cols=group_cols, tile_cols=tile_cols, seed=20261217
    )

    rng = np.random.default_rng(777)
    X_fp32_np = rng.standard_normal((B, K)).astype(np.float32) * 0.5
    X_fp16_np = X_fp32_np.astype(np.float16)
    # Cuantizacion per-token INT8 para kernel dp4a
    x_absmax = np.max(np.abs(X_fp32_np), axis=1)
    x_scale_np = (x_absmax / 127.0).astype(np.float32)
    X_q_np = np.clip(np.rint(X_fp32_np / x_scale_np[:, None]), -127, 127).astype(np.int8)

    Y_ref_fp16 = (X_fp16_np.astype(np.float32) @ W_ref_np.T).astype(np.float32)
    Y_ref_int8 = ((X_q_np.astype(np.float32) * x_scale_np[:, None]) @ W_ref_np.T).astype(np.float32)

    # Subir buffers a GTX 1650 (~9.4 MiB totales!)
    d_packed = torch.from_numpy(packed_np.view(np.int32)).cuda()
    d_bm = torch.from_numpy(bm_np).cuda()
    d_slo = torch.from_numpy(slo_np).cuda()
    d_shi = torch.from_numpy(shi_np).cuda()
    d_X16 = torch.from_numpy(X_fp16_np).cuda()
    d_Xq = torch.from_numpy(X_q_np).cuda()
    d_Xs = torch.from_numpy(x_scale_np).cuda()
    d_Y1 = torch.empty((B, M), dtype=torch.float16, device="cuda")
    d_Y2 = torch.empty((B, M), dtype=torch.float16, device="cuda")

    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    grid_x = (M + 1) // 2

    def launch_half2():
        p_w = ctypes.c_uint64(d_packed.data_ptr())
        p_b = ctypes.c_uint64(d_bm.data_ptr())
        p_sl = ctypes.c_uint64(d_slo.data_ptr())
        p_sh = ctypes.c_uint64(d_shi.data_ptr())
        p_x = ctypes.c_uint64(d_X16.data_ptr())
        p_y = ctypes.c_uint64(d_Y1.data_ptr())
        c_M, c_K, c_gc, c_tc = ctypes.c_int(M), ctypes.c_int(K), ctypes.c_int(group_cols), ctypes.c_int(tile_cols)
        args = (ctypes.c_void_p * 10)(
            ctypes.addressof(p_w), ctypes.addressof(p_b), ctypes.addressof(p_sl), ctypes.addressof(p_sh),
            ctypes.addressof(p_x), ctypes.addressof(p_y),
            ctypes.addressof(c_M), ctypes.addressof(c_K), ctypes.addressof(c_gc), ctypes.addressof(c_tc),
        )
        rc_l = nvcuda.cuLaunchKernel(fn_half2, grid_x, B, 1, 32, 1, 1, 0, stream, args, None)
        if rc_l != 0:
            raise RuntimeError(f"launch_half2 rc={rc_l}")

    def launch_dp4a():
        p_w = ctypes.c_uint64(d_packed.data_ptr())
        p_b = ctypes.c_uint64(d_bm.data_ptr())
        p_sl = ctypes.c_uint64(d_slo.data_ptr())
        p_sh = ctypes.c_uint64(d_shi.data_ptr())
        p_xq = ctypes.c_uint64(d_Xq.data_ptr())
        p_xs = ctypes.c_uint64(d_Xs.data_ptr())
        p_y = ctypes.c_uint64(d_Y2.data_ptr())
        c_M, c_K, c_gc, c_tc = ctypes.c_int(M), ctypes.c_int(K), ctypes.c_int(group_cols), ctypes.c_int(tile_cols)
        args = (ctypes.c_void_p * 11)(
            ctypes.addressof(p_w), ctypes.addressof(p_b), ctypes.addressof(p_sl), ctypes.addressof(p_sh),
            ctypes.addressof(p_xq), ctypes.addressof(p_xs), ctypes.addressof(p_y),
            ctypes.addressof(c_M), ctypes.addressof(c_K), ctypes.addressof(c_gc), ctypes.addressof(c_tc),
        )
        rc_l = nvcuda.cuLaunchKernel(fn_dp4a, grid_x, B, 1, 32, 1, 1, 0, stream, args, None)
        if rc_l != 0:
            raise RuntimeError(f"launch_dp4a rc={rc_l}")

    # Validacion numerica
    launch_half2()
    launch_dp4a()
    torch.cuda.synchronize()

    y1 = d_Y1.cpu().numpy().astype(np.float32)
    y2 = d_Y2.cpu().numpy().astype(np.float32)
    err1_max = float(np.max(np.abs(y1 - Y_ref_fp16)))
    err1_rel = float(np.linalg.norm(y1 - Y_ref_fp16) / np.linalg.norm(Y_ref_fp16))
    err2_max = float(np.max(np.abs(y2 - Y_ref_int8)))
    err2_rel = float(np.linalg.norm(y2 - Y_ref_int8) / np.linalg.norm(Y_ref_int8))
    err2_vs_fp = float(np.linalg.norm(y2 - Y_ref_fp16) / np.linalg.norm(Y_ref_fp16))

    # Benchmark estable (warmup 15, medir 60 iteraciones)
    def bench_fn(fn, iters=60):
        for _ in range(15):
            fn()
        torch.cuda.synchronize()
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            fn()
        ev1.record()
        torch.cuda.synchronize()
        return ev0.elapsed_time(ev1) / iters

    ms_half2 = bench_fn(launch_half2, 60)
    ms_dp4a = bench_fn(launch_dp4a, 60)

    # Referencia FP16 densa en PyTorch sobre la misma matriz [M, K] (45 MiB)
    d_W16 = torch.from_numpy(W_ref_np.astype(np.float16)).cuda()
    ms_torch_fp16 = bench_fn(lambda: torch.nn.functional.linear(d_X16, d_W16), 60)
    max_vram_mib = torch.cuda.max_memory_allocated() / 1048576.0
    del d_W16
    torch.cuda.empty_cache()

    free2, used2, temp2, pwr2 = get_free_vram_mib()
    report["gpu_bench"] = {
        "shape": {"M": M, "K": K, "B": B, "group_cols": group_cols, "tile_cols": tile_cols},
        "packed_bytes": total_bytes,
        "packed_mib": round(total_bytes / 1048576.0, 3),
        "fp16_bytes": M * K * 2,
        "fp16_mib": round((M * K * 2) / 1048576.0, 3),
        "effective_bpw": round(bpw, 4),
        "compression_ratio_vs_fp16": round((M * K * 2) / total_bytes, 3),
        "vida_dequant_gemv_half2_sm75": {
            "ms": round(ms_half2, 4),
            "effective_bw_gbps": round((total_bytes / 1e9) / (ms_half2 / 1e3), 2),
            "max_abs_err_vs_ref": err1_max,
            "rel_l2_err_vs_ref": err1_rel,
        },
        "vida_dequant_gemv_dp4a_sm75": {
            "ms": round(ms_dp4a, 4),
            "effective_bw_gbps": round((total_bytes / 1e9) / (ms_dp4a / 1e3), 2),
            "max_abs_err_vs_int8_ref": err2_max,
            "rel_l2_err_vs_int8_ref": err2_rel,
            "rel_l2_err_vs_fp16_ref": err2_vs_fp,
        },
        "torch_dense_fp16_linear": {
            "ms": round(ms_torch_fp16, 4),
            "effective_bw_gbps": round(((M * K * 2) / 1e9) / (ms_torch_fp16 / 1e3), 2),
        },
        "speedup_dp4a_vs_dense_fp16": round(ms_torch_fp16 / ms_dp4a, 3),
        "speedup_half2_vs_dense_fp16": round(ms_torch_fp16 / ms_half2, 3),
        "peak_torch_allocated_mib": round(max_vram_mib, 2),
        "gpu_post": {"free_mib": free2, "used_mib": used2, "temperature_c": temp2, "power_w": pwr2},
    }
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["gpu_bench"], indent=2))


if __name__ == "__main__":
    main()
