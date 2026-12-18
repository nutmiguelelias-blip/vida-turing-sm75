"""
vida_compiler.py - Cross-OS & Multi-Architecture CUDA Compiler and Driver Runtime for VIDA-Turing v0.4+.

Capabilities:
  1. Cross-platform CUDA Driver API loader:
     - Windows: ctypes.WinDLL("nvcuda.dll")
     - Linux/WSL: ctypes.CDLL("libcuda.so.1") (with fallbacks to libcuda.so & /usr/lib/wsl/lib/libcuda.so.1)
  2. Multi-architecture compilation (sm_75 Turing, sm_86 Ampere, sm_89 Ada, sm_90 Hopper, ...):
     - Auto-detects GPU compute capability via torch.cuda.get_device_capability(0) or accepts explicit target_arch.
     - Compiles kernels/vida_turing_v3_sm75.cu and kernels/vida_turing_v2_sm75.cu via NVRTC + ptxas -O3 -v.
     - Caches compiled artifacts in kernels/cache/<base>_<sm_arch>.cubin, .ptx, and .meta.json (SHA-256 validated).
     - Parses ptxas -v stderr to verify 0 bytes stack frame / spill stores / spill loads and tracks register counts.
  3. Automatic PTX JIT fallback:
     - If local ptxas does not support target_arch (e.g. future sm_100 / sm_120) or cuModuleLoadData rejects a cubin,
       loads the compiled PTX directly through cuModuleLoadData so the CUDA driver JIT-compiles it transparently.
  4. Generalized VidaCubinRuntime:
     - Drop-in replacement uniting CubinV3Runtime (FWHT_256 + E2b GEMV/unpack) and CubinV2Runtime (INT4 GEMV,
       v2 GEMV, Qwen3.5 fused kernels) with zero CUDA calls at import time.

CLI example (100% CPU-only when --archs is specified):
  python vida_compiler.py --archs sm_75,sm_86,sm_89 --out artifacts/vida_v4_multiarch_compile.json
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import pathlib
import platform
import re
import shutil
import site
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Optional


ROOT_DIR = pathlib.Path(os.environ.get("VIDA_WORKSPACE_DIR", pathlib.Path(__file__).resolve().parent))
KERNELS_DIR = ROOT_DIR / "kernels"
CACHE_DIR = KERNELS_DIR / "cache"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"

KERNEL_BUNDLES: dict[str, dict[str, Any]] = {
    "v3": {
        "source": "vida_turing_v3_sm75.cu",
        "base_stem": "vida_turing_v3",
        "functions": (
            "fwht_256_sm75",
            "vida_e2b_gemv_v3_sm75",
            "vida_e2b_unpack_to_half_sm75",
        ),
    },
    "v2": {
        "source": "vida_turing_v2_sm75.cu",
        "base_stem": "vida_turing_v2",
        "functions": (
            "vida_gemv_v2_sm75",
            "vida_int4_gemv_v2_sm75",
            "qwen35_rmsnorm_sm75",
            "qwen35_silu_mul_sm75",
            "qwen35_conv1d_silu_update_sm75",
            "qwen35_gated_delta_norm_decode_sm75",
        ),
    },
}


# =============================================================================
# 1. Architecture helpers & toolchain discovery (100% CPU-only)
# =============================================================================


def normalize_arch(arch: str) -> tuple[str, str, int]:
    """
    Normalize an architecture string like 'sm_86', '86', 'compute_89', 'sm_90a'
    into (sm_arch, compute_arch, cc_int), e.g. ('sm_86', 'compute_86', 86).
    """
    s = arch.strip().lower()
    m = re.fullmatch(r"(?:sm_|compute_)?(\d+)([a-z]?)", s)
    if not m:
        raise ValueError(f"Unsupported CUDA architecture format: {arch!r}")
    num_str, suffix = m.group(1), m.group(2)
    cc_int = int(num_str)
    return f"sm_{num_str}{suffix}", f"compute_{num_str}{suffix}", cc_int


def detect_target_arch(device_index: int = 0) -> str:
    """Auto-detect current CUDA GPU compute capability as 'sm_{major}{minor}'."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in PyTorch; specify target_arch explicitly.")
    major, minor = torch.cuda.get_device_capability(device_index)
    return f"sm_{major}{minor}"


def _derive_base_stem(cu_path: pathlib.Path, explicit_stem: Optional[str] = None) -> str:
    if explicit_stem:
        return explicit_stem
    return re.sub(r"_sm\d+[a-z]?$", "", cu_path.stem)


@dataclass
class NvidiaToolchain:
    nvrtc_lib: pathlib.Path
    ptxas_exe: Optional[pathlib.Path]
    cuobjdump_exe: Optional[pathlib.Path]
    include_dirs: list[pathlib.Path]
    bin_dirs: list[pathlib.Path]
    nvrtc_version: str = ""
    ptxas_version: str = ""


_TOOLCHAIN_CACHE: Optional[NvidiaToolchain] = None


def _pick_preferred_nvrtc(candidates: list[pathlib.Path]) -> Optional[pathlib.Path]:
    if not candidates:
        return None

    def score(p: pathlib.Path) -> tuple[int, int, str]:
        lname = p.name.lower()
        is_alt = 1 if ".alt." in lname else 0
        # Prefer shorter canonical names (e.g. nvrtc64_120_0.dll over .alt.dll, libnvrtc.so.12 over obscure variants)
        return (is_alt, len(lname), lname)

    return sorted(candidates, key=score)[0]


def find_nvidia_tools(refresh: bool = False) -> NvidiaToolchain:
    """
    Locate NVRTC shared library, ptxas, cuobjdump, and CUDA headers across:
      - Python site-packages/nvidia/* (pip nvidia-cuda-nvcc-cu12 / nvidia-cuda-nvrtc-cu12 / nvidia-cuda-runtime-cu12)
      - CUDA_HOME / CUDA_PATH / /usr/local/cuda
      - System PATH
    Works on Windows and Linux/WSL without touching any GPU.
    """
    global _TOOLCHAIN_CACHE
    if _TOOLCHAIN_CACHE is not None and not refresh:
        return _TOOLCHAIN_CACHE

    is_win = sys.platform == "win32"
    nvrtc_candidates: list[pathlib.Path] = []
    ptxas_exe: Optional[pathlib.Path] = None
    cuobjdump_exe: Optional[pathlib.Path] = None
    bin_dirs: list[pathlib.Path] = []
    inc_dirs: list[pathlib.Path] = []

    search_roots: list[pathlib.Path] = []
    seen_roots: set[str] = set()

    def add_root(p: pathlib.Path) -> None:
        key = str(p.resolve()) if p.exists() else str(p)
        if p.exists() and key not in seen_roots:
            seen_roots.add(key)
            search_roots.append(p)

    # 1. Python site-packages nvidia/ packages
    sp_candidates: list[str] = []
    try:
        sp_candidates.extend(site.getsitepackages())
    except Exception:
        pass
    try:
        usp = site.getusersitepackages()
        if usp:
            sp_candidates.append(usp)
    except Exception:
        pass
    sp_candidates.extend(sys.path)

    for sp in sp_candidates:
        if not sp:
            continue
        nv_dir = pathlib.Path(sp) / "nvidia"
        if nv_dir.is_dir():
            for sub in sorted(nv_dir.iterdir()):
                if sub.is_dir():
                    add_root(sub)

    # 2. System CUDA toolkit directories
    for env_key in ("CUDA_HOME", "CUDA_PATH"):
        val = os.environ.get(env_key)
        if val:
            add_root(pathlib.Path(val))
    if not is_win:
        add_root(pathlib.Path("/usr/local/cuda"))

    for root in search_roots:
        for rel_b in ("bin", "lib", "lib64"):
            bdir = root / rel_b
            if not bdir.is_dir():
                continue
            if bdir not in bin_dirs:
                bin_dirs.append(bdir)
            try:
                entries = sorted(bdir.iterdir())
            except OSError:
                continue
            for f in entries:
                if not f.is_file():
                    continue
                lname = f.name.lower()
                if is_win:
                    if lname.startswith("nvrtc64_") and lname.endswith(".dll") and "builtins" not in lname:
                        nvrtc_candidates.append(f)
                    elif lname == "ptxas.exe" and ptxas_exe is None:
                        ptxas_exe = f
                    elif lname == "cuobjdump.exe" and cuobjdump_exe is None:
                        cuobjdump_exe = f
                else:
                    if lname.startswith("libnvrtc.so") and "builtins" not in lname:
                        nvrtc_candidates.append(f)
                    elif lname == "ptxas" and ptxas_exe is None:
                        ptxas_exe = f
                    elif lname == "cuobjdump" and cuobjdump_exe is None:
                        cuobjdump_exe = f

        idir = root / "include"
        if idir.is_dir() and idir not in inc_dirs:
            inc_dirs.append(idir)

    # 3. System PATH fallbacks for ptxas / cuobjdump
    if ptxas_exe is None:
        w = shutil.which("ptxas")
        if w:
            ptxas_exe = pathlib.Path(w)
    if cuobjdump_exe is None:
        w = shutil.which("cuobjdump")
        if w:
            cuobjdump_exe = pathlib.Path(w)

    nvrtc_lib = _pick_preferred_nvrtc(nvrtc_candidates)
    if nvrtc_lib is None and not is_win:
        for cand in ("/usr/lib/x86_64-linux-gnu/libnvrtc.so", "/usr/local/cuda/lib64/libnvrtc.so"):
            p = pathlib.Path(cand)
            if p.exists():
                nvrtc_lib = p
                break

    # Register DLL directories on Windows so nvrtc loads nvrtc-builtins64_*.dll cleanly
    if is_win:
        for bdir in bin_dirs:
            try:
                os.add_dll_directory(str(bdir))
            except (OSError, AttributeError):
                pass
            cur_path = os.environ.get("PATH", "")
            if str(bdir) not in cur_path.split(os.pathsep):
                os.environ["PATH"] = str(bdir) + os.pathsep + cur_path

    if nvrtc_lib is None:
        raise RuntimeError(
            "Could not locate NVRTC library (nvrtc64_*.dll / libnvrtc.so). "
            "Install nvidia-cuda-nvrtc-cu12 or CUDA Toolkit."
        )

    ptxas_ver = ""
    if ptxas_exe is not None:
        try:
            r = subprocess.run([str(ptxas_exe), "--version"], capture_output=True, text=True, timeout=10)
            lines = [ln.strip() for ln in (r.stdout + "\n" + r.stderr).splitlines() if ln.strip()]
            ptxas_ver = " | ".join(lines[-2:]) if lines else ""
        except Exception:
            ptxas_ver = ""

    tc = NvidiaToolchain(
        nvrtc_lib=nvrtc_lib,
        ptxas_exe=ptxas_exe,
        cuobjdump_exe=cuobjdump_exe,
        include_dirs=inc_dirs,
        bin_dirs=bin_dirs,
        ptxas_version=ptxas_ver,
    )
    _TOOLCHAIN_CACHE = tc
    return tc


# =============================================================================
# 2. NVRTC + ptxas compilation & verbose spill/register parser (100% CPU-only)
# =============================================================================


def _load_nvrtc(nvrtc_lib_path: pathlib.Path) -> ctypes.CDLL:
    if sys.platform == "win32":
        lib = ctypes.WinDLL(str(nvrtc_lib_path))
    else:
        lib = ctypes.CDLL(str(nvrtc_lib_path))

    lib.nvrtcVersion.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
    lib.nvrtcVersion.restype = ctypes.c_int
    lib.nvrtcCreateProgram.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.POINTER(ctypes.c_char_p),
    ]
    lib.nvrtcCreateProgram.restype = ctypes.c_int
    lib.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    lib.nvrtcCompileProgram.restype = ctypes.c_int
    lib.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    lib.nvrtcGetProgramLogSize.restype = ctypes.c_int
    lib.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.nvrtcGetProgramLog.restype = ctypes.c_int
    lib.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    lib.nvrtcGetPTXSize.restype = ctypes.c_int
    lib.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.nvrtcGetPTX.restype = ctypes.c_int
    lib.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.nvrtcDestroyProgram.restype = ctypes.c_int
    return lib


def get_nvrtc_supported_archs(nvrtc_lib: ctypes.CDLL) -> list[int]:
    """Query NVRTC for supported compute architectures (pure CPU)."""
    try:
        nvrtc_lib.nvrtcGetNumSupportedArchs.argtypes = [ctypes.POINTER(ctypes.c_int)]
        nvrtc_lib.nvrtcGetNumSupportedArchs.restype = ctypes.c_int
        nvrtc_lib.nvrtcGetSupportedArchs.argtypes = [ctypes.POINTER(ctypes.c_int)]
        nvrtc_lib.nvrtcGetSupportedArchs.restype = ctypes.c_int
        n = ctypes.c_int(0)
        if nvrtc_lib.nvrtcGetNumSupportedArchs(ctypes.byref(n)) == 0 and n.value > 0:
            arr = (ctypes.c_int * n.value)()
            if nvrtc_lib.nvrtcGetSupportedArchs(arr) == 0:
                return sorted(int(arr[i]) for i in range(n.value))
    except AttributeError:
        pass
    return [75, 80, 86, 89, 90]


def compile_cu_to_ptx(
    cu_path: pathlib.Path,
    target_arch: str = "sm_75",
    toolchain: Optional[NvidiaToolchain] = None,
    extra_opts: Optional[list[str]] = None,
) -> tuple[str, str, str, str]:
    """
    Compile a .cu file to PTX using NVRTC (100% CPU-only).
    If NVRTC does not natively support target_arch (e.g. future sm_120 on CUDA 12.6),
    automatically compiles PTX targeting the highest supported compute_XX <= requested
    so forward-compatible PTX JIT works seamlessly.

    Returns: (ptx_text, nvrtc_version, actual_compute_arch, compile_log)
    """
    tc = toolchain or find_nvidia_tools()
    nvrtc = _load_nvrtc(tc.nvrtc_lib)

    maj, minor = ctypes.c_int(), ctypes.c_int()
    nvrtc.nvrtcVersion(ctypes.byref(maj), ctypes.byref(minor))
    nvrtc_ver = f"{maj.value}.{minor.value}"
    tc.nvrtc_version = nvrtc_ver

    _, compute_arch, cc_int = normalize_arch(target_arch)
    supported = get_nvrtc_supported_archs(nvrtc)
    actual_compute_arch = compute_arch
    if supported and cc_int not in supported:
        # Pick highest supported <= cc_int (or highest supported overall) for forward-compatible PTX JIT
        le_archs = [a for a in supported if a <= cc_int]
        chosen = le_archs[-1] if le_archs else supported[-1]
        actual_compute_arch = f"compute_{chosen}"

    src = cu_path.read_text(encoding="utf-8").encode("utf-8")
    prog = ctypes.c_void_p()
    rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src, cu_path.name.encode("utf-8"), 0, None, None)
    if rc != 0:
        raise RuntimeError(f"nvrtcCreateProgram failed rc={rc} for {cu_path}")

    opts = [
        f"--gpu-architecture={actual_compute_arch}".encode("utf-8"),
        b"--use_fast_math",
        b"--std=c++17",
    ] + [f"-I{d}".encode("utf-8") for d in tc.include_dirs]
    if extra_opts:
        opts.extend(o.encode("utf-8") for o in extra_opts)
    c_opts = (ctypes.c_char_p * len(opts))(*opts)

    rc = nvrtc.nvrtcCompileProgram(prog, len(opts), c_opts)
    log_sz = ctypes.c_size_t(0)
    nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
    log_txt = ""
    if log_sz.value > 1:
        buf = ctypes.create_string_buffer(log_sz.value)
        nvrtc.nvrtcGetProgramLog(prog, buf)
        log_txt = buf.value.decode("utf-8", errors="replace").strip()

    if rc != 0:
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        raise RuntimeError(
            f"nvrtcCompileProgram failed (rc={rc}, arch={actual_compute_arch}) for {cu_path}:\n{log_txt}"
        )

    ptx_sz = ctypes.c_size_t(0)
    nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
    ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
    nvrtc.nvrtcGetPTX(prog, ptx_buf)
    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
    return ptx_buf.value.decode("utf-8", errors="replace"), nvrtc_ver, actual_compute_arch, log_txt


@dataclass
class KernelPtxasStats:
    name: str
    arch: str
    registers: int = 0
    stack_frame_bytes: int = 0
    spill_stores_bytes: int = 0
    spill_loads_bytes: int = 0
    smem_bytes: int = 0
    cmem0_bytes: int = 0
    barriers: int = 0

    @property
    def zero_spills(self) -> bool:
        return (
            self.stack_frame_bytes == 0
            and self.spill_stores_bytes == 0
            and self.spill_loads_bytes == 0
        )


def parse_ptxas_verbose(verbose_text: str) -> dict[str, Any]:
    """
    Parse `ptxas -v` stderr output into per-kernel register counts, stack/spill stats,
    shared/constant memory usage, and overall zero_spills verification.
    """
    kernels: dict[str, KernelPtxasStats] = {}
    current: Optional[KernelPtxasStats] = None
    global_info: list[str] = []

    re_entry = re.compile(r"Compiling entry function '([^']+)' for '([^']+)'")
    re_props = re.compile(r"Function properties for (\S+)")
    re_spills = re.compile(
        r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads"
    )
    re_regs = re.compile(r"Used\s+(\d+)\s+registers")
    re_smem = re.compile(r"(\d+)\s+bytes smem")
    re_cmem0 = re.compile(r"(\d+)\s+bytes cmem\[0\]")
    re_barriers = re.compile(r"used\s+(\d+)\s+barriers")

    for raw_line in verbose_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        m_entry = re_entry.search(line)
        if m_entry:
            kname, karch = m_entry.group(1), m_entry.group(2)
            current = kernels.get(kname) or KernelPtxasStats(name=kname, arch=karch)
            kernels[kname] = current
            continue

        m_props = re_props.search(line)
        if m_props:
            kname = m_props.group(1)
            if kname in kernels:
                current = kernels[kname]
            continue

        if current is not None:
            m_sp = re_spills.search(line)
            if m_sp:
                current.stack_frame_bytes = int(m_sp.group(1))
                current.spill_stores_bytes = int(m_sp.group(2))
                current.spill_loads_bytes = int(m_sp.group(3))
                continue

            m_rg = re_regs.search(line)
            if m_rg:
                current.registers = int(m_rg.group(1))
                m_sm = re_smem.search(line)
                if m_sm:
                    current.smem_bytes = int(m_sm.group(1))
                m_cm = re_cmem0.search(line)
                if m_cm:
                    current.cmem0_bytes = int(m_cm.group(1))
                m_br = re_barriers.search(line)
                if m_br:
                    current.barriers = int(m_br.group(1))
                continue

        if "gmem" in line or "cmem" in line:
            global_info.append(line)

    zero_spills = bool(kernels) and all(k.zero_spills for k in kernels.values())
    return {
        "kernels": {name: asdict(stat) | {"zero_spills": stat.zero_spills} for name, stat in kernels.items()},
        "kernel_count": len(kernels),
        "zero_spills": zero_spills,
        "global_info": global_info,
        "raw_output": verbose_text.strip(),
    }


@dataclass
class CompileResult:
    source_path: str
    base_stem: str
    target_arch: str
    nvrtc_compute_arch: str
    nvrtc_version: str
    ptx_path: str
    cubin_path: Optional[str]
    ptx_bytes: int
    cubin_bytes: int
    ptxas_supported: bool
    jit_fallback_required: bool
    zero_spills: bool
    kernels: dict[str, dict[str, Any]]
    cache_hit: bool
    source_sha256: str
    ptxas_verbose: str = ""
    ptxas_error: str = ""
    elapsed_s: float = 0.0
    sass_stats: Optional[dict[str, Any]] = None


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def compile_kernel(
    cu_path: str | pathlib.Path,
    target_arch: str = "sm_75",
    cache_dir: str | pathlib.Path = CACHE_DIR,
    base_stem: Optional[str] = None,
    force_recompile: bool = False,
    require_zero_spills: bool = True,
    inspect_sass: bool = False,
    toolchain: Optional[NvidiaToolchain] = None,
) -> CompileResult:
    """
    Compile a .cu source to cached .ptx + .cubin for `target_arch` (100% CPU-only).
    - Caches into `<cache_dir>/<base_stem>_<sm_arch>.{ptx,cubin,meta.json}`.
    - Verifies 0 spills via `ptxas -v` parsing when ptxas supports `target_arch`.
    - If local `ptxas` does not support `target_arch` (e.g. future sm_100/sm_120),
      saves the forward-compatible `.ptx` and sets `jit_fallback_required=True` without failing.
    """
    t0 = time.perf_counter()
    cu_p = pathlib.Path(cu_path)
    if not cu_p.exists():
        raise FileNotFoundError(f"CUDA source not found: {cu_p}")

    sm_arch, _, _ = normalize_arch(target_arch)
    stem = _derive_base_stem(cu_p, explicit_stem=base_stem)
    cdir = pathlib.Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)

    ptx_path = cdir / f"{stem}_{sm_arch}.ptx"
    cubin_path = cdir / f"{stem}_{sm_arch}.cubin"
    meta_path = cdir / f"{stem}_{sm_arch}.meta.json"
    src_sha = _sha256_file(cu_p)

    # Cache hit check
    if not force_recompile and meta_path.exists() and ptx_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            cubin_ok = (not meta.get("ptxas_supported", False)) or cubin_path.exists()
            if meta.get("source_sha256") == src_sha and meta.get("target_arch") == sm_arch and cubin_ok:
                meta["cache_hit"] = True
                meta["elapsed_s"] = round(time.perf_counter() - t0, 4)
                return CompileResult(**meta)
        except Exception:
            pass

    tc = toolchain or find_nvidia_tools()
    ptx_text, nvrtc_ver, actual_compute, _ = compile_cu_to_ptx(cu_p, target_arch=sm_arch, toolchain=tc)
    ptx_path.write_text(ptx_text, encoding="utf-8")

    ptxas_supported = False
    jit_fallback_required = False
    ptxas_verbose = ""
    ptxas_error = ""
    parsed_kernels: dict[str, dict[str, Any]] = {}
    zero_spills = False
    cubin_bytes = 0
    final_cubin: Optional[str] = None
    sass_stats: Optional[dict[str, Any]] = None

    if tc.ptxas_exe is None:
        jit_fallback_required = True
        ptxas_error = "ptxas executable not found; using PTX JIT fallback."
    else:
        cmd = [
            str(tc.ptxas_exe),
            f"--gpu-name={sm_arch}",
            "-O3",
            "-v",
            str(ptx_path),
            "-o",
            str(cubin_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        combined = ((proc.stderr or "") + ("\n" + proc.stdout if proc.stdout else "")).strip()
        if proc.returncode == 0 and cubin_path.exists():
            ptxas_supported = True
            ptxas_verbose = combined
            parsed = parse_ptxas_verbose(ptxas_verbose)
            parsed_kernels = parsed["kernels"]
            zero_spills = bool(parsed["zero_spills"])
            cubin_bytes = cubin_path.stat().st_size
            final_cubin = str(cubin_path)
            if require_zero_spills and not zero_spills:
                raise RuntimeError(
                    f"Spills or stack frame detected by ptxas for {cu_p.name} ({sm_arch}):\n{ptxas_verbose}"
                )
            if inspect_sass and tc.cuobjdump_exe is not None:
                try:
                    rs = subprocess.run(
                        [str(tc.cuobjdump_exe), "--dump-sass", str(cubin_path)],
                        capture_output=True,
                        text=True,
                        check=True,
                    )
                    sass_txt = rs.stdout
                    sass_stats = {
                        "sass_bytes": len(sass_txt),
                        "shfl_instructions": len(re.findall(r"\bSHFL\.", sass_txt)),
                        "ffma_instructions": len(re.findall(r"\bFFMA\b", sass_txt)),
                        "ldg_128_instructions": len(re.findall(r"\bLDG\.E\.128\b|\bLDG\.E\.SYS\.128\b", sass_txt)),
                    }
                except Exception:
                    sass_stats = None
        else:
            # Distinguish unsupported future GPU arch from true syntax/kernel error
            low = combined.lower()
            unsupported_arch = any(
                tok in low
                for tok in (
                    "is not defined for option 'gpu-name'",
                    "unsupported gpu architecture",
                    "not a valid value for option 'gpu-name'",
                    "unsupported .target",
                )
            )
            if unsupported_arch:
                ptxas_supported = False
                jit_fallback_required = True
                ptxas_error = combined
                if cubin_path.exists():
                    try:
                        cubin_path.unlink()
                    except OSError:
                        pass
            else:
                raise RuntimeError(
                    f"ptxas failed (rc={proc.returncode}) compiling {cu_p.name} for {sm_arch}:\n{combined}"
                )

    res = CompileResult(
        source_path=str(cu_p),
        base_stem=stem,
        target_arch=sm_arch,
        nvrtc_compute_arch=actual_compute,
        nvrtc_version=nvrtc_ver,
        ptx_path=str(ptx_path),
        cubin_path=final_cubin,
        ptx_bytes=ptx_path.stat().st_size,
        cubin_bytes=cubin_bytes,
        ptxas_supported=ptxas_supported,
        jit_fallback_required=jit_fallback_required,
        zero_spills=zero_spills,
        kernels=parsed_kernels,
        cache_hit=False,
        source_sha256=src_sha,
        ptxas_verbose=ptxas_verbose,
        ptxas_error=ptxas_error,
        elapsed_s=round(time.perf_counter() - t0, 4),
        sass_stats=sass_stats,
    )
    meta_path.write_text(json.dumps(asdict(res), indent=2), encoding="utf-8")
    return res


def compile_bundle(
    bundle_name: str,
    target_arch: str = "sm_75",
    cache_dir: str | pathlib.Path = CACHE_DIR,
    force_recompile: bool = False,
    require_zero_spills: bool = True,
    inspect_sass: bool = False,
    toolchain: Optional[NvidiaToolchain] = None,
) -> CompileResult:
    if bundle_name not in KERNEL_BUNDLES:
        raise KeyError(f"Unknown kernel bundle {bundle_name!r}; expected one of {list(KERNEL_BUNDLES)}")
    spec = KERNEL_BUNDLES[bundle_name]
    cu_path = KERNELS_DIR / spec["source"]
    return compile_kernel(
        cu_path=cu_path,
        target_arch=target_arch,
        cache_dir=cache_dir,
        base_stem=spec["base_stem"],
        force_recompile=force_recompile,
        require_zero_spills=require_zero_spills,
        inspect_sass=inspect_sass,
        toolchain=toolchain,
    )


# =============================================================================
# 3. Cross-OS CUDA Driver API loader & VidaCubinRuntime
# =============================================================================


class CudaDriverAPI:
    """Cross-platform ctypes wrapper around CUDA Driver API (nvcuda.dll / libcuda.so.1)."""

    def __init__(self) -> None:
        self.lib_name, self.lib = self._load_driver_library()
        self._bind_symbols()

    @staticmethod
    def _load_driver_library() -> tuple[str, Any]:
        if sys.platform == "win32":
            return "nvcuda.dll", ctypes.WinDLL("nvcuda.dll")

        candidates = ["libcuda.so.1", "libcuda.so", "/usr/lib/wsl/lib/libcuda.so.1"]
        last_err: Optional[Exception] = None
        for name in candidates:
            try:
                return name, ctypes.CDLL(name)
            except OSError as exc:
                last_err = exc
        raise RuntimeError(f"Could not load CUDA driver library ({candidates}): {last_err}")

    def _bind_symbols(self) -> None:
        lib = self.lib
        lib.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        lib.cuModuleLoadData.restype = ctypes.c_int

        lib.cuModuleUnload.argtypes = [ctypes.c_void_p]
        lib.cuModuleUnload.restype = ctypes.c_int

        lib.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        lib.cuModuleGetFunction.restype = ctypes.c_int

        lib.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.cuLaunchKernel.restype = ctypes.c_int

        try:
            lib.cuGetErrorName.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
            lib.cuGetErrorName.restype = ctypes.c_int
            self._has_err_name = True
        except AttributeError:
            self._has_err_name = False

    def error_name(self, rc: int) -> str:
        if self._has_err_name:
            p = ctypes.c_char_p()
            if self.lib.cuGetErrorName(rc, ctypes.byref(p)) == 0 and p.value:
                return p.value.decode("utf-8", errors="replace")
        return f"CUDA_ERROR_{rc}"

    def load_module_data(self, data: bytes, is_ptx: bool = False) -> tuple[int, ctypes.c_void_p]:
        mod = ctypes.c_void_p()
        if is_ptx:
            # PTX passed to cuModuleLoadData must be a null-terminated C string
            buf = ctypes.create_string_buffer(data)
        else:
            buf = (ctypes.c_char * len(data)).from_buffer_copy(data)
        rc = self.lib.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(buf, ctypes.c_void_p))
        return rc, mod

    def get_function(self, mod: ctypes.c_void_p, name: str) -> ctypes.c_void_p:
        fn = ctypes.c_void_p()
        rc = self.lib.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"cuModuleGetFunction({name!r}) failed: rc={rc} ({self.error_name(rc)})")
        return fn

    def launch_kernel(
        self,
        fn: ctypes.c_void_p,
        gx: int, gy: int, gz: int,
        bx: int, by: int, bz: int,
        args: Any,
        stream_ptr: int,
        shared_mem_bytes: int = 0,
    ) -> None:
        rc = self.lib.cuLaunchKernel(
            fn, gx, gy, gz, bx, by, bz, shared_mem_bytes, ctypes.c_void_p(stream_ptr), args, None
        )
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel failed: rc={rc} ({self.error_name(rc)})")


class VidaCubinRuntime:
    """
    Generalized multi-arch & cross-OS CUDA runtime uniting v3 (FWHT_256 + E2b) and v2 (INT4 / Qwen3.5)
    kernels with automatic compilation caching and PTX JIT fallback.

    Does NOT touch CUDA at construction time; GPU context & modules are loaded lazily via `ensure_loaded()`.
    """

    def __init__(
        self,
        target_arch: Optional[str] = None,
        cache_dir: str | pathlib.Path = CACHE_DIR,
        force_ptx_jit: bool = False,
        bundles: tuple[str, ...] = ("v3", "v2"),
    ) -> None:
        self.requested_arch = target_arch
        self.resolved_arch: Optional[str] = None
        self.cache_dir = pathlib.Path(cache_dir)
        self.force_ptx_jit = force_ptx_jit
        self.default_bundles = bundles

        self.driver: Optional[CudaDriverAPI] = None
        self.modules: dict[str, ctypes.c_void_p] = {}
        self.load_modes: dict[str, str] = {}  # bundle -> "cubin" | "ptx_jit"
        self.compile_results: dict[str, CompileResult] = {}
        self.fns: dict[str, ctypes.c_void_p] = {}

    def _ensure_cuda_context(self) -> None:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available in PyTorch.")
        # Touching current_stream initializes PyTorch's primary CUDA context with 0 bytes allocated
        _ = torch.cuda.current_stream()

    def ensure_loaded(self, bundles: Optional[tuple[str, ...]] = None) -> bool:
        """
        Ensure requested kernel bundles are compiled and loaded into the active CUDA context.
        Returns True if all requested bundles loaded cleanly, False if CUDA is unavailable.
        """
        want = bundles or self.default_bundles
        if all(b in self.modules for b in want):
            return True

        try:
            self._ensure_cuda_context()
        except Exception:
            return False

        if self.resolved_arch is None:
            raw_arch = self.requested_arch or detect_target_arch(0)
            self.resolved_arch, _, _ = normalize_arch(raw_arch)

        if self.driver is None:
            self.driver = CudaDriverAPI()

        for bname in want:
            if bname in self.modules:
                continue
            self._load_bundle(bname)
        return True

    def _load_bundle(self, bundle_name: str) -> None:
        assert self.driver is not None and self.resolved_arch is not None
        spec = KERNEL_BUNDLES[bundle_name]
        res = compile_bundle(
            bundle_name=bundle_name,
            target_arch=self.resolved_arch,
            cache_dir=self.cache_dir,
            require_zero_spills=True,
        )
        self.compile_results[bundle_name] = res

        mod: Optional[ctypes.c_void_p] = None
        load_mode = ""

        # 1. Preferred path: load native .cubin when available and not forcing PTX JIT
        if not self.force_ptx_jit and res.cubin_path and os.path.exists(res.cubin_path):
            cubin_bytes = pathlib.Path(res.cubin_path).read_bytes()
            rc, cand_mod = self.driver.load_module_data(cubin_bytes, is_ptx=False)
            if rc == 0:
                mod = cand_mod
                load_mode = "cubin"

        # 2. Automatic PTX JIT fallback (e.g. future sm_100/sm_120 or unsupported local ptxas)
        if mod is None:
            ptx_bytes = pathlib.Path(res.ptx_path).read_bytes()
            rc, cand_mod = self.driver.load_module_data(ptx_bytes, is_ptx=True)
            if rc != 0 and self.resolved_arch != "sm_75":
                # Driver might be older than PTX ISA generated for newer compute_XX: retry baseline compute_75 PTX
                ptx_text, _, _, _ = compile_cu_to_ptx(KERNELS_DIR / spec["source"], target_arch="sm_75")
                rc, cand_mod = self.driver.load_module_data(ptx_text.encode("utf-8"), is_ptx=True)
            if rc != 0:
                raise RuntimeError(
                    f"Failed loading bundle {bundle_name!r} for {self.resolved_arch} "
                    f"(both cubin and PTX JIT failed, rc={rc} {self.driver.error_name(rc)})"
                )
            mod = cand_mod
            load_mode = "ptx_jit"

        self.modules[bundle_name] = mod
        self.load_modes[bundle_name] = load_mode
        for fn_name in spec["functions"]:
            self.fns[fn_name] = self.driver.get_function(mod, fn_name)

    def has_kernel(self, name: str) -> bool:
        return name in self.fns

    def get_function(self, name: str) -> ctypes.c_void_p:
        if name not in self.fns:
            self.ensure_loaded()
        return self.fns[name]

    def launch(
        self,
        name: str,
        gx: int, gy: int, gz: int,
        bx: int, by: int, bz: int,
        args: Any,
        stream_ptr: int,
        shared_mem_bytes: int = 0,
    ) -> None:
        if self.driver is None or name not in self.fns:
            self.ensure_loaded()
        assert self.driver is not None
        self.driver.launch_kernel(self.fns[name], gx, gy, gz, bx, by, bz, args, stream_ptr, shared_mem_bytes)

    # -------------------------------------------------------------------------
    # High-level convenience wrappers for v3 (FWHT_256 + E2b) & v2 (INT4)
    # -------------------------------------------------------------------------

    def fwht_256(self, x_fp16: Any, out: Optional[Any] = None) -> Any:
        """Apply in-register orthonormal FWHT_256 to contiguous FP16 [N_rows, K] (K % 256 == 0)."""
        import torch

        assert x_fp16.is_cuda and x_fp16.dtype == torch.float16
        xc = x_fp16 if x_fp16.is_contiguous() else x_fp16.contiguous()
        assert xc.ndim == 2 and xc.shape[1] % 256 == 0
        n_rows, K = xc.shape
        y = out if out is not None else torch.empty_like(xc)
        assert y.is_cuda and y.dtype == torch.float16 and y.is_contiguous()

        self.ensure_loaded(("v3",))
        px = ctypes.c_uint64(xc.data_ptr())
        py = ctypes.c_uint64(y.data_ptr())
        c_nr = ctypes.c_int(n_rows)
        c_k = ctypes.c_int(K)
        args = (ctypes.c_void_p * 4)(
            ctypes.addressof(px), ctypes.addressof(py), ctypes.addressof(c_nr), ctypes.addressof(c_k)
        )
        gx = ((K >> 8) + 3) >> 2
        stream_ptr = torch.cuda.current_stream(xc.device).cuda_stream
        self.launch("fwht_256_sm75", gx, n_rows, 1, 128, 1, 1, args, stream_ptr)
        return y

    def e2b_gemv(
        self,
        packed_w: Any,
        tile_sel: Any,
        scales_s1: Any,
        ladder_idx_packed: Any,
        x_rot_fp16: Any,
        M: int,
        K: int,
        out: Optional[Any] = None,
    ) -> Any:
        """Launch vida_e2b_gemv_v3_sm75 on already-rotated X_rot [B, K] FP16 -> Y [B, M] FP16."""
        import torch

        xc = x_rot_fp16 if (x_rot_fp16.dtype == torch.float16 and x_rot_fp16.is_contiguous()) else x_rot_fp16.to(torch.float16).contiguous()
        B = xc.shape[0]
        y = out if out is not None else torch.empty((B, M), device=xc.device, dtype=torch.float16)

        self.ensure_loaded(("v3",))
        p_w = ctypes.c_uint64(packed_w.data_ptr())
        p_t = ctypes.c_uint64(tile_sel.data_ptr())
        p_s = ctypes.c_uint64(scales_s1.data_ptr())
        p_l = ctypes.c_uint64(ladder_idx_packed.data_ptr())
        p_x = ctypes.c_uint64(xc.data_ptr())
        p_y = ctypes.c_uint64(y.data_ptr())
        c_m = ctypes.c_int(M)
        c_k = ctypes.c_int(K)
        args = (ctypes.c_void_p * 8)(
            ctypes.addressof(p_w), ctypes.addressof(p_t), ctypes.addressof(p_s), ctypes.addressof(p_l),
            ctypes.addressof(p_x), ctypes.addressof(p_y), ctypes.addressof(c_m), ctypes.addressof(c_k),
        )
        gx = (((M + 1) >> 1) + 3) >> 2
        stream_ptr = torch.cuda.current_stream(xc.device).cuda_stream
        self.launch("vida_e2b_gemv_v3_sm75", gx, B, 1, 128, 1, 1, args, stream_ptr)
        return y

    def e2b_unpack_to_half(
        self,
        packed_w: Any,
        tile_sel: Any,
        scales_s1: Any,
        ladder_idx_packed: Any,
        M: int,
        K: int,
        out: Optional[Any] = None,
    ) -> Any:
        """Launch vida_e2b_unpack_to_half_sm75 -> W_rot [M, K] FP16 for prefill GEMM."""
        import torch

        w_out = out if out is not None else torch.empty((M, K), device=packed_w.device, dtype=torch.float16)
        self.ensure_loaded(("v3",))
        p_w = ctypes.c_uint64(packed_w.data_ptr())
        p_t = ctypes.c_uint64(tile_sel.data_ptr())
        p_s = ctypes.c_uint64(scales_s1.data_ptr())
        p_l = ctypes.c_uint64(ladder_idx_packed.data_ptr())
        p_o = ctypes.c_uint64(w_out.data_ptr())
        c_m = ctypes.c_int(M)
        c_k = ctypes.c_int(K)
        args = (ctypes.c_void_p * 7)(
            ctypes.addressof(p_w), ctypes.addressof(p_t), ctypes.addressof(p_s), ctypes.addressof(p_l),
            ctypes.addressof(p_o), ctypes.addressof(c_m), ctypes.addressof(c_k),
        )
        stream_ptr = torch.cuda.current_stream(packed_w.device).cuda_stream
        self.launch("vida_e2b_unpack_to_half_sm75", K >> 8, (M + 3) >> 2, 1, 128, 1, 1, args, stream_ptr)
        return w_out

    def int4_gemv(
        self,
        packed_int4: Any,
        scales: Any,
        x_fp16: Any,
        M: int,
        K: int,
        out: Optional[Any] = None,
    ) -> Any:
        """Launch vida_int4_gemv_v2_sm75 on X [B, K] FP16 (K % 256 == 0) -> Y [B, M] FP16."""
        import torch

        xc = x_fp16 if (x_fp16.dtype == torch.float16 and x_fp16.is_contiguous()) else x_fp16.to(torch.float16).contiguous()
        B = xc.shape[0]
        y = out if out is not None else torch.empty((B, M), device=xc.device, dtype=torch.float16)

        self.ensure_loaded(("v2",))
        p_w = ctypes.c_uint64(packed_int4.data_ptr())
        p_s = ctypes.c_uint64(scales.data_ptr())
        p_x = ctypes.c_uint64(xc.data_ptr())
        p_y = ctypes.c_uint64(y.data_ptr())
        c_m = ctypes.c_int(M)
        c_k = ctypes.c_int(K)
        args = (ctypes.c_void_p * 6)(
            ctypes.addressof(p_w), ctypes.addressof(p_s), ctypes.addressof(p_x),
            ctypes.addressof(p_y), ctypes.addressof(c_m), ctypes.addressof(c_k),
        )
        gx = (M + 3) >> 2
        stream_ptr = torch.cuda.current_stream(xc.device).cuda_stream
        self.launch("vida_int4_gemv_v2_sm75", gx, B, 1, 128, 1, 1, args, stream_ptr)
        return y

    def info(self) -> dict[str, Any]:
        return {
            "platform": sys.platform,
            "driver_lib": self.driver.lib_name if self.driver else None,
            "requested_arch": self.requested_arch,
            "resolved_arch": self.resolved_arch,
            "force_ptx_jit": self.force_ptx_jit,
            "load_modes": dict(self.load_modes),
            "loaded_kernels": sorted(self.fns.keys()),
            "cache_dir": str(self.cache_dir),
        }


_RUNTIME_REGISTRY: dict[tuple[Optional[str], bool, str], VidaCubinRuntime] = {}


def get_vida_runtime(
    target_arch: Optional[str] = None,
    force_ptx_jit: bool = False,
    cache_dir: str | pathlib.Path = CACHE_DIR,
) -> VidaCubinRuntime:
    key = (target_arch, force_ptx_jit, str(pathlib.Path(cache_dir).resolve()))
    rt = _RUNTIME_REGISTRY.get(key)
    if rt is None:
        rt = VidaCubinRuntime(target_arch=target_arch, cache_dir=cache_dir, force_ptx_jit=force_ptx_jit)
        _RUNTIME_REGISTRY[key] = rt
    return rt


# =============================================================================
# 4. Multi-arch cross-compilation batch runner & CLI (100% CPU-only)
# =============================================================================


def cross_compile_matrix(
    archs: list[str],
    bundles: list[str] = ["v3", "v2"],
    cache_dir: str | pathlib.Path = CACHE_DIR,
    force_recompile: bool = False,
    inspect_sass: bool = False,
) -> dict[str, Any]:
    """Cross-compile all requested kernel bundles across all target architectures (100% CPU-only)."""
    tc = find_nvidia_tools()
    report: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": {
            "platform": sys.platform,
            "os": platform.platform(),
            "python": sys.version.split()[0],
        },
        "toolchain": {
            "nvrtc_lib": str(tc.nvrtc_lib),
            "ptxas_exe": str(tc.ptxas_exe) if tc.ptxas_exe else None,
            "ptxas_version": tc.ptxas_version,
            "cuobjdump_exe": str(tc.cuobjdump_exe) if tc.cuobjdump_exe else None,
            "include_dirs": [str(d) for d in tc.include_dirs],
        },
        "cache_dir": str(pathlib.Path(cache_dir)),
        "archs": [],
        "bundles": bundles,
        "results": {},
        "all_zero_spills": True,
        "all_cubin_ok": True,
    }

    for raw_arch in archs:
        sm_arch, _, _ = normalize_arch(raw_arch)
        report["archs"].append(sm_arch)
        report["results"][sm_arch] = {}
        for bname in bundles:
            res = compile_bundle(
                bundle_name=bname,
                target_arch=sm_arch,
                cache_dir=cache_dir,
                force_recompile=force_recompile,
                require_zero_spills=False,  # Record honestly and flag in summary
                inspect_sass=inspect_sass,
                toolchain=tc,
            )
            report["toolchain"]["nvrtc_version"] = res.nvrtc_version
            report["results"][sm_arch][bname] = asdict(res)
            if res.ptxas_supported:
                if not res.zero_spills:
                    report["all_zero_spills"] = False
            else:
                report["all_cubin_ok"] = False

    return report


def _print_summary_table(report: dict[str, Any]) -> None:
    print(
        f"VIDA Multi-Arch Compiler | OS={report['host']['platform']} | "
        f"NVRTC={report['toolchain'].get('nvrtc_version', '?')} | "
        f"ptxas={pathlib.Path(report['toolchain']['ptxas_exe']).name if report['toolchain']['ptxas_exe'] else 'NONE'}"
    )
    print("-" * 102)
    print(f"{'Arch':<8} {'Bundle':<6} {'Mode':<8} {'Kernel':<36} {'Regs':>5} {'Stack':>6} {'SpillS':>6} {'SpillL':>6} {'CubinB':>8}")
    print("-" * 102)
    for arch, bmap in report["results"].items():
        for bname, res in bmap.items():
            mode = "cubin" if res["ptxas_supported"] else "ptx-jit"
            if res["kernels"]:
                for kname, kstat in res["kernels"].items():
                    print(
                        f"{arch:<8} {bname:<6} {mode:<8} {kname:<36} "
                        f"{kstat['registers']:>5} {kstat['stack_frame_bytes']:>6} "
                        f"{kstat['spill_stores_bytes']:>6} {kstat['spill_loads_bytes']:>6} "
                        f"{res['cubin_bytes']:>8}"
                    )
            else:
                print(
                    f"{arch:<8} {bname:<6} {mode:<8} {'(PTX JIT fallback - no cubin)':<36} "
                    f"{'-':>5} {'-':>6} {'-':>6} {'-':>6} {res['ptx_bytes']:>8}"
                )
    print("-" * 102)
    print(
        f"Summary: all_cubin_ok={report['all_cubin_ok']} | "
        f"all_zero_spills={report['all_zero_spills']}"
    )


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="VIDA-Turing v0.4 Cross-OS / Multi-Arch CUDA Compiler (NVRTC + ptxas + PTX JIT fallback)"
    )
    parser.add_argument(
        "--archs",
        type=str,
        default="sm_75,sm_86,sm_89",
        help="Comma-separated target SM architectures (e.g. sm_75,sm_86,sm_89,sm_90) or 'auto' for current GPU.",
    )
    parser.add_argument(
        "--kernels",
        type=str,
        default="v3,v2",
        help="Comma-separated kernel bundles to compile (default: v3,v2).",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=str(CACHE_DIR),
        help="Cache directory for .cubin/.ptx/.meta.json artifacts.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="",
        help="Optional output JSON report path (e.g. artifacts/vida_v4_multiarch_compile.json).",
    )
    parser.add_argument("--force", action="store_true", help="Ignore cached artifacts and force recompilation.")
    parser.add_argument("--sass", action="store_true", help="Inspect generated SASS with cuobjdump if available.")
    args = parser.parse_args(argv)

    if args.archs.strip().lower() == "auto":
        arch_list = [detect_target_arch(0)]
    else:
        arch_list = [a.strip() for a in args.archs.split(",") if a.strip()]
    bundle_list = [b.strip() for b in args.kernels.split(",") if b.strip()]

    report = cross_compile_matrix(
        archs=arch_list,
        bundles=bundle_list,
        cache_dir=args.cache_dir,
        force_recompile=args.force,
        inspect_sass=args.sass,
    )
    _print_summary_table(report)

    if args.out:
        out_p = pathlib.Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved report -> {out_p}")

    return 0 if report["all_zero_spills"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
