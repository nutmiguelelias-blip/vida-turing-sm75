# VIDA-Turing v0.4.2 (`sm_75`–`sm_90`) · NVIDIA Developer Community Kit

**Co-Creator & Orchestrator:** Miguel Elías Flores  
**AI Engineering & Blind-Box Verification:** Antigravity (`Gemini 4 Neon` & `Gemini 4 Carbon`)  
**Repository:** https://github.com/nutmiguelelias-blip/vida-turing-sm75  
**License:** Apache-2.0 (`v0.4.2`)

This document packages **VIDA-Turing v0.4.2** as a reusable open-source technical kit for the **NVIDIA Developer Community** (`forums.developer.nvidia.com` → *Accelerated Computing → CUDA Programming and Performance*) and low-VRAM Turing (`sm_75`) / Ampere (`sm_86`) / Ada (`sm_89`) / Hopper (`sm_90`) developers.

---

## What This Kit Contributes Back to the NVIDIA Ecosystem

1. **Zero-Spill Native `sm_75` CUDA Kernel Primitives (`kernels/vida_turing_v3_sm75.cu`, `kernels/vida_turing_v2_sm75.cu`):**
   - **`fwht_256_sm75` (`22` regs, `0` shared mem, `0` barriers, `0` spills):** Register-only + `__shfl_xor_sync` orthogonal block-256 Walsh-Hadamard transform with `LDG.128`/`STG.128` (`3.5–10.3 µs` for `B=1`, exact FP64 rel L2 `0.000208`).
   - **`vida_e2b_gemv_v3_sm75` (`60` regs, `0` spills):** Uses a **1-cycle warp-register LUT via `__shfl_sync(0xFFFFFFFFu, my_lut, q3, 8)` (`SHFL.IDX`)** for non-uniform 8-level `LloydMax_Gauss` decoding, cutting kernel latency by **4.23×** (`0.7126 ms → 0.1686 ms` on `2560×9216`, **15.76× faster than dense FP16**).
   - **`vida_int4_gemv_v2_sm75` (`46` regs, `0` spills):** Coalesced 128 B/warp odd-16 `INT4` (`4.25 bpw`, `g=64`) GEMV hitting **`109.13 GB/s`** on `248,320×2560` `lm_head` (**85.3% of GTX 1650 `128 GB/s` GDDR5 roofline**).
   - **Fused Windows-ready `Qwen3.5` operators (`0` spills):** `qwen35_rmsnorm_sm75` (**51.9×** vs PyTorch), `qwen35_conv1d_silu_update_sm75` (**37.6×**), `qwen35_gated_delta_norm_decode_sm75` (**35.9×**), `qwen35_silu_mul_sm75`.
2. **Practical `TU117` (`sm_75` without Tensor Cores) Engineering Playbook:**
   - Avoid cuBLAS `FP16` GEMM for prefill (`B > 16`): `0.388 TFLOPS` vs **`2.968 TFLOPS` FP32 (7.7×)** and **`9.08–9.86 TOPS` INT8 `__dp4a` (23–25×)**.
   - Coalesced 4-warp `B=1` decode kernels with `LDG.128` activation loads saturate `85%` of GDDR5 bandwidth even at `40.6 W` (`63 °C`) on a 50 W laptop GPU.
3. **Byte-Exact Compression & Double-Blind Validation (`Protocolo Fé`):**
   - Full 32-layer `Qwen/Qwen3.5-4B` (`8.68 GiB` BF16) compressed zero-shot to **`1.6531 GiB`** (`3.38 bpw` total including `INT4` `embed/lm_head`): perplexity drops from **`174.62` (RTN `g=64`) → `49.21` (v3)** vs `39.36` BF16 (`KL = 0.335`, `cosine = 0.9329`, `Top-1 in Top-5 = 100%`) and runs **live 100% resident in VRAM at `24.74 tokens/s` (`2049/4096 MiB` total VRAM, `40.6 W`, `63 °C`)**.
   - Includes the complete SHA-256 sealed double-blind audit (`fe_bose_hadamard/`), honestly reporting both failed ideas (`Bose_GSM`, rigid `1/m` harmonic ladder) and the winning architecture (`E2b` + `FWHT_256`).
4. **Zero-Byte `ANTIVIDA-B256` Hadamard Duality & Lean 4.36.0 Formal Proof (New in v0.4.2, `vida_turing_v4.py` + `lean/antivida_hadamard_duality.lean`):**
   - Formalizes in pure **Lean 4.36.0** (`0` custom axioms, `0` `sorry`) why Walsh-Hadamard `FWHT_256` flattens diagonal variances (`AW-E2b` diagonal gives only **`+2.00%`**) and transfers 100% of channel-outlier anisotropy into off-diagonal Hessian correlations, proving optimal Schur-complement cancellation and the **ANTIVIDA Dual Paradox** (`MSE_W` strictly up while functional `MSE_Y` strictly down).
   - Validated across `4/4` pre-sealed SHA-256 predictions (`artifacts/VEREDICTO-VIDA-V4-ANTIVIDA-REAL.md`) at **exact `1,774,961,776` bytes (`1.6531 GiB`, `3.3763 bpw` total / `3.2207 bpw` layers = `0` extra bytes)** on the untouched `kernels/vida_turing_v3_sm75.cubin` binary:
     * **Phase 1 (7 real layers, `1,024` held-out real `BF16` tokens):** **`+54.91%`** geometric mean `MSE_Y` reduction over `v3` (`7/7` layers won, up to **`+93.95%`** on `L0.out_proj`, `16:1` block-256 oversampling `N=4,096 >> 256`, Dual Paradox confirmed on `7/7` layers).
     * **32-layer `TEST-A` (`93` tok):** Perplexity `174.62` (`RTN`) → `85.63` (`v1`) → `49.21` (`v3`) → **`44.52` (`ANTIVIDA-B256`)** vs `39.36` (`BF16`); KL dropped **`-43.3%`** (`0.3351 → 0.1899`, `9.26×` better than RTN); Logit MSE **`-48.0%`** (`0.6896 → 0.3586`); Cosine **`0.9661`**.
     * **32-layer `TEST-B` (`12` new multi-domain prompts / `333` tok):** Perplexity `20.64` (`v3`) → **`17.10` (`ANTIVIDA-B256`)** vs `15.85` (`BF16`) — **closing `73.8%` of the remaining perplexity gap to 16-bit `BF16`** (`KL -19.0%`: `0.2595 → 0.2101`, Logit MSE `-38.7%`, Cosine `0.9634`, `Top-1 in Top-5 = 100%` `12/12`), running 100% VRAM-resident on GTX 1650 at **`26.37 tok/s` mean (`26.50 tok/s` median, `37.92 ms/tok`, `40.46 W`, `61 °C`, `1,517 MiB` free VRAM)**! *(Note: compression at `3.22 bpw` layers remains lossy with `KL > 0`, never zero-loss).*
5. **16k-Token Schur-Hessian Coordinate Descent + `INT4` `lm_head` Calibration (`vida_v41_calibrate.py`, included in v0.4.2):**
   - Extends zero-byte calibration (`1,774,961,776 B` exact, `0%` runtime overhead) with `16,384` leak-free tokens + exact Schur-Hessian Coordinate Descent + `blk64_gptq` `INT4` `lm_head` calibration:
   - **Official 4-prompt benchmark (`BF16 = 39.3609`):** `49.2071` (v3) → `44.6767` (v4.0) → **`41.2134` (v4.1/v0.4.2, 81.2% of BF16 gap closed, `KL = 0.0768`, 100% Top-1)**.
   - **Independent 16-passage unseen held-out audit (`1,756` tokens, `0` 4-gram overlaps, `BF16 = 9.0068`):** `11.4043` (v3) → `10.0888` (v4.0) → **`9.6968` (71.2% closed, `90.89%` all-position Top-1, `99.66%` Top-1∈Top-5)**, running live 100% resident on GTX 1650 at **`26.87 tokens/s` (`37.2 ms/tok`, `2,051 MiB` total VRAM)**.
6. **Generic HuggingFace Adapter & Multi-Arch Zero-Spill Compiler (`vida_compiler.py` + `vida_hf_adapter.py`):**
   - Cross-OS CUDA Driver API (`nvcuda.dll` / `libcuda.so.1`), **`36/36` zero-spill `ptxas -O3 -v` builds across `sm_75`, `sm_86`, `sm_89`, and `sm_90`** (`vida_e2b_gemv_v3_sm75`: 60→56 regs; `vida_int4_gemv_v2_sm75`: 46→32 regs), plus live-verified PTX JIT fallback.
   - Generic `AutoModelForCausalLM` adapter verified on GTX 1650 for **Llama** (canonical & odd non-256 dims), **Qwen2**, **Gemma2** (tied `VidaInt4Embedding` shared CUDA ptr), **Mistral/Nemotron**, multimodal **Qwen3.5 `ForConditionalGeneration`**, and **3D MoE experts** (including live **`Qwen/Qwen4-35B-A3B`** BF16 weights).
7. **Polite Shared-GPU Guard (`gpu_guard.py`) + OpenAI-Compatible Local Server (`vida_server.py`):**
   - Queries `nvidia-smi` before CUDA reservations; auto-enforces `<= 730 MiB` PCIe streaming when `< 2800 MiB` free and auto-switches to 100% VRAM resident mode (`--profile auto` defaults to calibrated `v4.1` / `vida_v4`).

---

## Ready-to-Post Draft · NVIDIA Developer Forums

**Where to post:** https://forums.developer.nvidia.com/ → **Accelerated Computing** → **CUDA Programming and Performance** → **+ New Topic**  
**Suggested tags:** `cuda`, `open-source`, `performance`, `turing`, `deep-learning`

### Title
`[Open Source Kit · Apache-2.0] VIDA-Turing v3 (sm_75): Running Qwen3.5-4B at 24.74 tok/s (1.65 GB, 40.6 W) on a 4 GB GTX 1650 with Zero-Spill SHFL.IDX LUT & Register-Only FWHT_256`

### Body (copy-paste)
```markdown
Hi NVIDIA CUDA community,

I would like to share **VIDA-Turing v3**, an open-source (Apache-2.0) `sm_75` CUDA compression and inference kit built specifically to unlock fast local 4B LLM inference on older 4 GB **NVIDIA Turing `TU117` (GeForce GTX 1650, 50 W, no FP16/BF16 Tensor Cores)** GPUs:

**GitHub Repository (v0.3.0):** https://github.com/nutmiguelelias-blip/vida-turing-sm75  
**Co-Creator & Orchestrator:** Miguel Elías Flores (with AI-assisted kernel engineering & double-blind verification)

### Key CUDA `sm_75` Techniques in This Kit
All kernels compile via NVRTC + `ptxas --gpu-name=sm_75 -O3 -v` with **0 bytes stack frame, 0 spill stores, 0 spill loads**:

1. **Register-only `FWHT_256` (`fwht_256_sm75`, 22 regs, 0 shared mem, 0 barriers):**
   Each warp holds 256 elements (`8` floats/lane), runs 3 in-register butterfly stages + 5 `__shfl_xor_sync` stages with `LDG.128`/`STG.128` (`3.5–10.3 µs` for `B=1`, `rel_l2 = 0.000208` vs FP64 `H_256`).
2. **1-Cycle Warp-Register LUT via `SHFL.IDX` (`vida_e2b_gemv_v3_sm75`, 60 regs, 0 spills):**
   Decouples adjacent row scales (`1×256` groups, `1×16` tiles, 4 geometric scales, `3.2031 bpw`) and decodes a global 8-level `LloydMax_Gauss` codebook using `__shfl_sync(0xFFFFFFFFu, my_lut, q3, 8)`. Switching from arithmetic decoding to `SHFL.IDX` sped up the kernel **4.23×** (`0.7126 ms → 0.1686 ms` on `2560×9216`, **15.76× faster than dense FP16**).
3. **85.3% GDDR5 Roofline on `248,320×2560` `lm_head` (`vida_int4_gemv_v2_sm75`, 46 regs, 0 spills):**
   Coalesced 128 B/warp odd-16 `INT4` (`4.25 bpw`, `g=64`) reaches **`109.13 GB/s`** (`3.09 ms`) on a `128 GB/s` GTX 1650.
4. **Fused Windows-ready `Qwen3.5` decode kernels:**
   `qwen35_rmsnorm_sm75` (**51.9×** vs PyTorch), `qwen35_conv1d_silu_update_sm75` (**37.6×**), `qwen35_gated_delta_norm_decode_sm75` (**35.9×**).
5. **Measured `TU117` quirk handled in runtime:**
   Avoids cuBLAS `FP16` GEMM for prefill (`0.388 TFLOPS`) in favor of `FP32` (`2.968 TFLOPS`, 7.7×) / `INT8 __dp4a` (`9.08–9.86 TOPS`).

### End-to-End Measured Results (`Qwen/Qwen3.5-4B`, 32 Layers, GTX 1650 4 GB 50 W)
| Variant | Text Size (`bpw`) | Perplexity ↓ | KL vs BF16 ↓ | Logit Cosine ↑ | Top-1 in Top-5 ↑ | Live Decode Speed |
|---|---:|---:|---:|---:|---:|---|
| Reference `BF16` | `7.83 GiB` (`16.00`) | `39.36` | `0.000` | `1.0000` | `100%` | OOM resident in 4 GB |
| Control `RTN INT3 g=64` | `1.60 GiB` (`3.265`) | `174.62` | `1.759` | `0.7467` | `50%` | — |
| VIDA-Turing v1 (`2×256` + LoRA-4) | `1.58 GiB` (`3.231`) | `85.63` | `1.060` | `0.8029` | `75%` | `4.75 tok/s` resident |
| **VIDA-Turing v3 (`E2b` + `FWHT_256` + `INT4` vocab)** | **`1.65 GiB` (`3.376`)** | **`49.21`** | **`0.335`** | **`0.9329`** | **`100%`** | **`24.74 tok/s` (`40.4 ms/tok`, `2049/4096 MiB`, `40.6 W`, `63 °C`)** |

Zero calibration dataset was used (zero-shot quantization). All benchmark JSONs, `.cu` sources, reproducible scripts, an OpenAI-compatible local server (`vida_server.py`), and a double-blind validation log (including ideas that failed) are included in the repository.

### Feedback Welcome
I would love code reviews, SASS/Nsight Compute (`ncu`) profiling feedback on `vida_e2b_gemv_v3_sm75` (my laptop lacked `ncu`/`cuobjdump`), and test reports from other Turing (`GTX 1650/1660/RTX 2060`) or Ampere/Ada GPUs!
```

---

## Short Post Draft (X / LinkedIn — tagging `@NVIDIADev` / `@NVIDIAAI`)
> Built & open-sourced **VIDA-Turing v3** (Apache-2.0): running full 32-layer **Qwen3.5-4B** (`8.68 GB` BF16 → `1.65 GB`) at **`24.74 tok/s`** (`40.6 W`, `63 °C`, `1.89 GB` VRAM still free!) on a 2019 **4 GB NVIDIA GTX 1650** (`sm_75`, no Tensor Cores).
>
> Key CUDA tricks (`0` register spills): register-only `FWHT_256` (`3.5 µs`), 1-cycle `SHFL.IDX` warp-register `LloydMax_Gauss` LUT (`15.8×` vs FP16), `109 GB/s` `INT4` `lm_head` (85% GDDR5 roofline), and zero-shot perplexity `174.6` (RTN) → **`49.2`** (`39.4` BF16).
>
> Co-Creator & Orchestrator: Miguel Elías Flores · Repo: https://github.com/nutmiguelelias-blip/vida-turing-sm75 @NVIDIADev @NVIDIAAI

---

## Ready-to-Post v0.4.2 Update Reply (for Live NVIDIA Developer Forums Thread `t/392717`)

> **Full non-engineer + CUDA-engineer reply draft (with plain-English "mirror room + active noise-canceling headphones" analogy, full `v0.3 → v0.4.2` measured table, and Lean 4.36.0 proof link):** see [`artifacts/NVIDIA-FORUM-V04-REPLY.md`](artifacts/NVIDIA-FORUM-V04-REPLY.md).

### Compact Technical Summary Reply (`v0.4.2`)
```markdown
Excited to share **`v0.4.2`** of **VIDA-Turing** (Apache-2.0, Co-Creator & Orchestrator: Miguel Elías Flores) — three major milestones shipped and audited at **exact `0` extra VRAM bytes (`1,774,961,776 B` = `1.6531 GiB`)** on our untouched zero-spill `sm_75` `.cubin` kernels:

1. **`ANTIVIDA-B256` Hadamard Duality + Pure Lean 4.36.0 Proof (`vida_turing_v4.py`, `lean/antivida_hadamard_duality.lean`):**
   - Proved in Lean 4.36.0 (`0` custom axioms) why `FWHT_256` flattens diagonal variances (`AW-E2b` diagonal gives only `+2.00%`) and moves 100% of channel-outlier information into off-diagonal Hessian correlations.
   - `16:1`-oversampled block-256 `Cholesky-H_rot^-1` anti-error injection (**`ANTIVIDA-B256`**) cuts real held-out layer output `MSE_Y` by **`+54.91%`** (`7/7` layers won, up to `+93.95%` on `L0.out_proj`, confirming the ANTIVIDA Dual Paradox: `MSE_W` up, `MSE_Y` down on `7/7` layers).
   - 32-layer evaluation (`4/4` pre-sealed SHA-256 predictions passed): `TEST-A` PPL `49.21 → 44.52` (`KL -43.3%`: `0.3351 → 0.1899`, `9.26×` vs RTN, Logit MSE `-48.0%`, Cosine `0.9661`); `TEST-B` (`12` unseen multi-domain prompts) PPL `20.64 → 17.10` vs `15.85` BF16 (**`73.8%` of remaining BF16 gap closed**, `Top-1 in Top-5 = 100%`), running 100% VRAM-resident on the 4 GB GTX 1650 at **`26.37 tok/s` mean (`26.50` median, `37.92 ms/tok`, `40.46 W`, `61 °C`, `1,517 MiB` free VRAM)**.

2. **`16k`-Token Schur-Hessian Coordinate Descent + `INT4` `lm_head` Calibration (`vida_v41_calibrate.py`):**
   - Pushes official `TEST-A` PPL further to **`41.21`** (**81.2% of BF16 gap closed**, `KL = 0.0768`, `100%` Top-1) and 16 unseen held-out passages (`1,756` tokens, `0` 4-gram overlaps) to **`9.70` vs `9.01` BF16** (**71.2% closed**, `90.89%` all-pos Top-1) at **`26.87 tok/s`** (`+0` extra bytes!).

3. **Model-Agnostic HuggingFace Adapter + Multi-Arch Zero-Spill Compiler (`vida_compiler.py`, `vida_hf_adapter.py`):**
   - **`36/36` zero-spill builds** (`ptxas -O3 -v`) across **`sm_75` (Turing), `sm_86` (Ampere), `sm_89` (Ada), and `sm_90` (Hopper)** + live PTX JIT fallback.
   - Generic `AutoModelForCausalLM` verified on GTX 1650 across **Llama** (incl. odd non-256 dims), **Qwen2**, **Gemma2** (tied INT4 embed/head), **Mistral/Nemotron**, multimodal **Qwen3.5**, and **3D MoE experts** (`Qwen/Qwen4-35B-A3B` BF16 slices).

Repo (`v0.4.2`): https://github.com/nutmiguelelias-blip/vida-turing-sm75 — still welcoming `ncu` SASS profiles and physical RTX 30/40/50 benchmark runs!
```
