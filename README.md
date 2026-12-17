# VIDA-Turing v3 (`sm_75`) · Run 4B LLMs Fast on a 4 GB NVIDIA GTX 1650

**Version:** `0.3.0` · **License:** Apache-2.0 · **Co-Creator & Orchestrator:** Miguel Elías Flores  
**Target GPU:** NVIDIA GeForce GTX 1650 (`TU117`, Turing `sm_75`, `4 GB` GDDR5, `50 W`) · **Kit Brief:** [`NVIDIA-COMMUNITY-KIT.md`](NVIDIA-COMMUNITY-KIT.md)

---

## Plain-English Explainer (No PhD or CUDA Degree Required)

If you have an older **4 GB NVIDIA GTX 1650** laptop or desktop, modern 4B-parameter AI models like **`Qwen/Qwen3.5-4B`** take **8.7 GB** in standard `BF16` precision — they crash immediately with `CUDA Out of Memory`. And if you crush them down to naive 3-bit (`RTN`), the model becomes noticeably dumber (perplexity jumps from `39.4` to `174.6`).

**VIDA-Turing v3** solves both **size**, **intelligence**, and **speed** on a 4 GB GTX 1650 using four simple Lego bricks:

1. **Brick 1 — Smooth out the spikes for free (`FWHT_256`):** Neural weights have occasional giant outlier numbers that ruin compression. Before compressing, we multiply blocks of 256 weights by a fast mathematical shuffle (Walsh-Hadamard transform). It spreads spikes evenly, takes **0 extra bytes** to store, and takes **~3.5 microseconds** on the GPU.
2. **Brick 2 — Give every 16 weights its own zoom lens (`E2b` + Bell-Curve Palette):** Standard 3-bit quantization uses one crude ruler for big chunks of numbers. Instead, each tiny tile of 16 weights picks the best of **4 precision zoom scales** and snaps values onto an 8-level bell-curve palette (`LloydMax_Gauss`, only 16 bytes for the whole model). Result: all 32 transformer layers shrink to **`3.22 bits/weight`** (`1.65 GB` total including the vocabulary!) while cutting error **3.55×** better than naive 3-bit — **zero calibration dataset needed**.
3. **Brick 3 — Hand-built GTX 1650 CUDA kernels (`0` register spills):** The GTX 1650 (`TU117`) has **no Tensor Cores** and its standard PyTorch `FP16` path is slow. Our custom `sm_75` CUDA kernels unpack 3-bit and 4-bit weights directly inside GPU warp registers (`SHFL.IDX` 1-cycle lookup!) and fuse `RMSNorm`, `SiLU`, `Conv1d`, and Qwen3.5's `GatedDeltaNet` recurrence — hitting **`109 GB/s`** (**85% of the GTX 1650's physical `128 GB/s` memory ceiling**) and running matrix-vector ops **15.8× faster than dense FP16**.
4. **Brick 4 — Polite GPU Coexistence (`gpu_guard.py`):** Before reserving VRAM, the engine checks `nvidia-smi`. If another app/game/model is using your GPU (`< 2.8 GB` free), it automatically locks itself to **`<= 730 MB`** and streams layers cleanly. When `>= 2.8 GB` are free, it automatically loads the entire `1.65 GB` model into VRAM for maximum speed!

```text
  Original Qwen3.5-4B (8.68 GB BF16)  -->  OOM on 4 GB GTX 1650
                       │
                       ▼  VIDA-Turing v3 (FWHT_256 + E2b 4-scale + INT4 vocab)
  Compressed Model (1.65 GB total!)   -->  Fits 100% inside 4 GB VRAM (2049/4096 MiB total!)
                       │
                       ▼  Native sm_75 CUDA Kernels (0 register spills, SHFL.IDX LUT)
  LIVE 24.74 tokens/s (40.6 W, 63 °C) · Perplexity 49.2 vs 39.4 BF16 (RTN: 174.6) · 109 GB/s
```

> **Want the full technical report in Spanish?** See [`INFORME-NVIDIA-1650-VIDA.md`](INFORME-NVIDIA-1650-VIDA.md).  
> **Want the sealed double-blind experiment that discovered v3?** See [`fe_bose_hadamard/lado-orquestador/VEREDICTO-bose-hadamard.md`](fe_bose_hadamard/lado-orquestador/VEREDICTO-bose-hadamard.md).

---

## Key Measured Results (Real Hardware: GTX 1650 `TU117`, `50 W`)

### 1. Full 32-Layer `Qwen/Qwen3.5-4B` Progression on GTX 1650 (4 Technical Prompts, 93 Tokens)
Sources: [`artifacts/qwen35_eval_resident.json`](artifacts/qwen35_eval_resident.json), [`artifacts/qwen35_v2_eval_streaming_guarded_int4embed.json`](artifacts/qwen35_v2_eval_streaming_guarded_int4embed.json), [`artifacts/qwen35_v3_eval_streaming_guarded.json`](artifacts/qwen35_v3_eval_streaming_guarded.json)

| Engine / Model Variant | Text Size (`bpw`) | Perplexity ↓ | KL vs BF16 ↓ | Logit MSE ↓ | Logit Cosine ↑ | Top-1 ↑ | Top-1 in Top-5 ↑ | Real Sample Output (Prompt 0) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Reference `BF16/FP16`** (streamed) | `7.8338 GiB` (`16.00`) | `39.3609` | `0.00000` | `0.00000` | `1.000000` | `100.0%` | `100.0%` | Ground truth |
| **RTN Control (`INT3 g=64`)** | `1.5985 GiB` (`3.2648`) | `174.6203` | `1.75947` | `3.02558` | `0.746689` | `25.0%` | `50.0%` | — |
| **VIDA-Turing v1** (`2×256` + LoRA-4) | `1.5817 GiB` (`3.2305`) | `85.6289` | `1.05951` | `2.06053` | `0.802933` | `75.0%` | `75.0%` | `"...contains a mix of technical terms..."` |
| **VIDA-Turing v2** (+6 kernels + `INT4` emb) | `1.6603 GiB` (`3.3911`) | `84.4107` | `1.05140` | `1.85575` | `0.820831` | `75.0%` | `75.0%` | `"...The term \"Turing sm_"` |
| **VIDA-Turing v3 (`E2b` + `FWHT_256` + `INT4` emb)** | **`1.6531 GiB`** (`3.3763`, `3.2207` layers) | **`49.2071`** | **`0.33510`** | **`0.68955`** | **`0.932850`** | **`75.0%`** | **`100.0%`** | **`"The primary reason **Turing SM_75**"`** |

- **Zero-shot accuracy jump (v3 vs RTN / v1):** **3.55× lower perplexity than RTN** (**5.25× lower KL**, **4.39× lower logit MSE**), and **3.16× lower KL than v1** while using **fewer bytes than v2** (`1.6531 GiB` vs `1.6603 GiB`) and **zero LoRA adapters**!
- **LIVE 100% VRAM-resident 32-layer decode speed on GTX 1650 (`artifacts/qwen35_v3_resident_live_api.json`):** **`24.74 tokens/s` (`40.4 ms/token`)** — **5.21× faster than v1 (`4.75 tok/s`)**, using **`1768.8 MiB` PyTorch VRAM (`2049 / 4096 MiB` total `nvidia-smi`, `1887 MiB` still free!)** at **`40.6 W` / `63 °C`**!
- **Real streaming speed under strict `<= 730 MiB` VRAM cap (`32` layers streamed over PCIe every token):** v1 `0.834 tok/s` (`1199 ms/tok`) → **v3 `2.199 tok/s` mean / `2.259 tok/s` median (`442.8 ms/tok`)** — **2.7× faster even in PCIe streaming mode!**

### 2. Native Fused CUDA `sm_75` Kernel Suite (`0 bytes stack frame`, `0 spills` in `ptxas -O3 -v`)
Sources: [`kernels/vida_turing_v3_sm75.cu`](kernels/vida_turing_v3_sm75.cu) · [`kernels/vida_turing_v2_sm75.cu`](kernels/vida_turing_v2_sm75.cu) · [`artifacts/sm75_v3_e2b_kernels_bench.json`](artifacts/sm75_v3_e2b_kernels_bench.json) · [`artifacts/sm75_v2_kernels_bench.json`](artifacts/sm75_v2_kernels_bench.json)

| Kernel (`sm_75`, `0` spills, `0` barriers) | Regs | Measured Latency (GTX 1650) | Baseline Comparison | Speedup | Rel. L2 / Max Err |
|---|---:|---:|---|---:|---:|
| **`fwht_256_sm75`** (`B=1, K=2560/9216`, register+shuffle) | 22 | **`0.0035–0.010 ms`** | Exact FP64 `H_256` | `0` shared mem, in-place | `0.000208` |
| **`vida_e2b_gemv_v3_sm75`** (`2560×9216`, `SHFL.IDX` LUT) | 60 | **`0.1686 ms`** (`56.03 GB/s` under 50 W contention) | Dense FP16 `2.6579 ms` | **15.76× vs FP16** | `0.000261` |
| **`vida_e2b_unpack_to_half_sm75`** (`2560×9216`) | 24 | **`0.5295 ms`** | Prefill `B>4` unpack | — | `0.000266` |
| `vida_gemv_v2_sm75` (`2560×9216`, v2 `INT3` cascade) | 58 | **`0.1513 ms`** (`62.11 GB/s`, idle GPU) | v1 `0.8409 ms` / FP16 `2.3289 ms` | **5.56× vs v1 · 15.39× vs FP16** | `0.000201` |
| `vida_int4_gemv_v2_sm75` (`lm_head 248320×2560`) | 46 | **`3.0946 ms`** (**`109.13 GB/s`**) | **85.3% of `128 GB/s` GDDR5 roofline** | **10.89× vs v1 INT3** | `0.000211` |
| `qwen35_rmsnorm_sm75` (`H=2560`, zero-centered) | 13 | **`0.00814 ms`** (`0.521 ms` for 64×) | PyTorch `0.4229 ms` | **51.94×** | `0.000000` |
| `qwen35_conv1d_silu_update_sm75` (`C=8192, k=4`) | 26 | **`0.00795 ms`** (in-place state) | PyTorch `0.2989 ms` | **37.60×** | `0.000488` |
| `qwen35_gated_delta_norm_decode_sm75` (`32×128×128`) | 29 | **`0.06235 ms`** (`1.496 ms` for 24×) | PyTorch `53.70 ms` | **35.89×** | `0.000471` (`S: 9.7e-5`) |
| `qwen35_silu_mul_sm75` (`N=9216`) | 14 | Fused `SiLU(gate) * up` | Replaces 2 PyTorch ops | — | Exact FP32 accum |

### 3. Real Decoder Layer Speed & End-to-End Parity on GTX 1650
Sources: [`artifacts/qwen35_v3_layer_parity.json`](artifacts/qwen35_v3_layer_parity.json), [`artifacts/qwen35_v3_layer_speed.json`](artifacts/qwen35_v3_layer_speed.json), [`artifacts/qwen35_v2_vs_v1_layer_speed.json`](artifacts/qwen35_v2_vs_v1_layer_speed.json)

- **End-to-end layer parity (8-token prefill + 5 decode steps vs exact FP32 reference):**
  - `layer_00_linear_attention` (`GatedDeltaNet`): `prefill_rel_l2 = 0.000450`, `max_decode_rel_l2 = 0.000508` (`parity_ok = True`).
  - `layer_03_full_attention` (`SDPA`): `prefill_rel_l2 = 0.000787`, `max_decode_rel_l2 = 0.000975` (`parity_ok = True`).
- **Measured real layer latency under shared GPU workload (21–50 W bursts from external process):**
  - **Layer 0 (`GatedDeltaNet` + `MLP` + `2× RMSNorm`):** v1 `11.544 ms` → v2 `2.299 ms` (`5.02×`) → **v3 `0.996 ms`** (low-contention burst, **11.6× faster than v1**; `2.730 ms` during 45 W contention).
  - **Measured 32-layer sum (`24×L0 + 8×L3 + lm_head`):** v1 `343.74 ms` (`2.91 tok/s` under load; `4.75 tok/s` idle resident) → v2 `81.45 ms` (`12.28 tok/s` under load) → **v3 `48.39 ms` (`20.67 tok/s`)** in low-contention window (`96.37 ms` / `10.38 tok/s` under heavy 45 W contention).

### 4. `Qwen/Qwen3.5-4B` (7 Layers) & `Qwen/Qwen4-35B-A3B` (HTTP Range, `0.12%` of 105.84 GiB)
- **7 full-size `Qwen/Qwen3.5-4B` layers (`vida_turing_v3.py bench-layers-v3`, [`artifacts/qwen35_v3_layer_comparison.json`](artifacts/qwen35_v3_layer_comparison.json)):** `E2b (r=0, 3.2031 bpw)` achieves **`2.068×–2.301×`** lower functional MSE than `RTN g=64` (`3.2500 bpw`) and **`1.348×–1.535×`** lower functional MSE than VIDA v1+LoRA (`3.22 bpw`), with output cosines **`0.9883–0.9888`**.
- **6 `Qwen/Qwen4-35B-A3B` layers via HTTP Range (`130.0 MiB` downloaded, [`artifacts/qwen4_35b_range_results.json`](artifacts/qwen4_35b_range_results.json)):** VIDA v1 (`3.1875–3.2344 bpw`) outperformed `RTN g=64` by **`1.243×–1.652×`** with `0.173–0.583 ms` `B=1` latency on GTX 1650.

### 5. Double-Blind Protocolo Fé Origin (`fe_bose_hadamard`)
Verdict: [`fe_bose_hadamard/lado-orquestador/VEREDICTO-bose-hadamard.md`](fe_bose_hadamard/lado-orquestador/VEREDICTO-bose-hadamard.md) · Blind report: [`fe_bose_hadamard/caja-01/RESULTADO.md`](fe_bose_hadamard/caja-01/RESULTADO.md)

The v3 `E2b` architecture was discovered through a sealed SHA-256 double-blind box (`Gemini 4 Carbon High`, CPU-only, 0 leaks) comparing Bose-tail/GSM priors and Walsh-Hadamard rotation at strictly `<= 3.2500 bpw`:
- **Honest failures:** Literal heavy-tailed `Bose_GSM` ($\kappa = 8.57$, `-0.9%` worse) and rigid harmonic `1/m` Bose ladder (`-15.5%` worse) failed after `H_256` Gaussianized weights.
- **Honest discovery (refuting our own pessimistic prediction `P4`):** Decoupling row pairs (`2×256 -> 1×256`, where adjacent rows differ up to `1.97×` in norm) + `FWHT_256` + 4 geometric scales + 16 B `LloydMax_Gauss` LUT (`E2b`) cut functional MSE by **`2.24×`** vs RTN (`1.52×` vs VIDA v1) and translated directly into the **`85.63 -> 49.21` perplexity breakthrough** in 32-layer live inference.

---

## Silicon Findings on NVIDIA `TU117` (`sm_75`)
- **Avoid cuBLAS `FP16` GEMM for prefill (`B > 16`) on GTX 1650:** Without FP16 Tensor Cores, `torch.matmul` `FP16` drops to `0.388 TFLOPS`, whereas `FP32` reaches **`2.968 TFLOPS` (7.7× faster)** and `INT8` `torch._int_mm` (`__dp4a`) reaches **`9.08–9.86 TOPS` (23–25× faster)**.
- **Warp-register `SHFL.IDX` 8-entry LUT:** Replacing branchless arithmetic or shared-memory table lookups for the 8-level `LloydMax_Gauss` codebook with `__shfl_sync(0xFFFFFFFFu, my_lut, q3, 8)` accelerated `vida_e2b_gemv_v3_sm75` by **4.23×** (`0.7126 ms -> 0.1686 ms`) with zero shared memory and zero register spills.
- **Zero-UAC CUDA `sm_75` compilation without full CUDA Toolkit:** All `.cu` files compile straight to native `sm_75` `.ptx`/`.cubin` via PyTorch's bundled `nvrtc64_120_0.dll` + `ptxas.exe` and launch via `nvcuda.dll` (`cuLaunchKernel`). A standard `nvcc` build script ([`kernels/build_cuda.ps1`](kernels/build_cuda.ps1)) is also included.

---

## Quickstart & Reproduction

```powershell
# 1. Create isolated Python 3.12 virtualenv with CUDA-enabled PyTorch
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe torch transformers safetensors accelerate huggingface-hub numpy psutil --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple

# 2. Compile & verify v2 + v3 CUDA sm_75 kernels (NVRTC + ptxas -O3 -v, 0 spills)
.venv\Scripts\python.exe kernels/test_v2_sm75.py
.venv\Scripts\python.exe kernels/test_v3_sm75.py

# 3. Compress Qwen/Qwen3.5-4B to VIDA-Turing v3 (INT4 embed/lm_head + 32 E2b layers, safe under 4 GiB)
.venv\Scripts\python.exe vida_turing_v2.py compress-embed-int4
.venv\Scripts\python.exe vida_turing_v3.py compress-qwen35 --lora-rank 0

# 4. Verify end-to-end v3 layer parity, evaluate 32 layers vs BF16, & run live generation
#    (Automatically runs 100% resident in VRAM when >= 2800 MiB free, or streaming_guarded <= 730 MiB otherwise)
.venv\Scripts\python.exe vida_turing_v3.py verify-parity
.venv\Scripts\python.exe vida_turing_v3.py eval-v3 --max-new-tokens 32
.venv\Scripts\python.exe vida_turing_v3.py bench-speed-v3

# 5. Interactive Chat, One-Shot CLI, or OpenAI-Compatible Server + Local Web UI (http://127.0.0.1:11435)
.venv\Scripts\python.exe vida_cli.py status
.venv\Scripts\python.exe vida_cli.py "Explain CUDA warps in 3 lines"
.venv\Scripts\python.exe vida_cli.py serve --host 127.0.0.1 --port 11435
```

### Connect Any OpenAI SDK / Coding Tool to Your GTX 1650
Once `vida_cli.py serve` (or global `vida serve`) is running on `http://127.0.0.1:11435`:
- **Built-in offline Web Chat UI:** open `http://127.0.0.1:11435`
- **OpenAI API endpoint:** `http://127.0.0.1:11435/v1/chat/completions` (model: `vida-turing-v3-qwen3.5-4b`, supports both `"stream": true` SSE and JSON)

---

## Credits & Citation
- **Co-Creator & Orchestrator:** **Miguel Elías Flores**
- **AI Engineering & Blind-Box Audit:** Antigravity (`Gemini 4 Neon` & `Gemini 4 Carbon`)
- **NVIDIA Developer Community Kit & Submission Brief:** [`NVIDIA-COMMUNITY-KIT.md`](NVIDIA-COMMUNITY-KIT.md)
- **Citation:** See [`CITATION.cff`](CITATION.cff) (or click *"Cite this repository"* on GitHub) and [`NOTICE`](NOTICE).

## Known Limitations & Non-Claims
- **Lossy compression:** Even at `ppl 49.21` (`KL 0.335`), `3.38 bpw` quantization is lossy relative to `BF16` (`ppl 39.36`) and factual accuracy on rare trivia can still slip (e.g., notice the 4B model still occasionally hallucinates hardware trivia when ungrounded). Activation-aware scaling / Hessian calibration (AWQ/GPTQ-style on top of `E2b + FWHT_256`) is left for future work.
- **License:** Distributed under the [Apache License 2.0](LICENSE). Model weights (`Qwen/Qwen3.5-4B`, `Qwen/Qwen4-35B-A3B`) are NOT included and remain subject to their respective upstream licenses.
