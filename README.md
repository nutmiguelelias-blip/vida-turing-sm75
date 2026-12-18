# VIDA-Turing v0.4.2 (`sm_75`–`sm_90`) · Run 4B LLMs Fast on a 4 GB NVIDIA GTX 1650 (and Any HuggingFace Model Across RTX 20/30/40/50)

**Version:** `0.4.2` · **License:** Apache-2.0 · **Co-Creator & Orchestrator:** Miguel Elías Flores  
**Verified Hardware:** NVIDIA GeForce GTX 1650 (`TU117`, Turing `sm_75`, `4 GB` GDDR5, `50 W`) · **Formal Proof:** Lean 4.36.0 (`lean/antivida_hadamard_duality.lean`, 0 custom axioms) · **Zero-Spill Multi-Arch Builds:** `sm_75`, `sm_86`, `sm_89`, `sm_90` + PTX JIT fallback · **Kit Brief:** [`NVIDIA-COMMUNITY-KIT.md`](NVIDIA-COMMUNITY-KIT.md)

---

## Plain-English Explainer (No PhD or CUDA Degree Required)

If you have an older **4 GB NVIDIA GTX 1650** laptop or desktop, modern 4B-parameter AI models like **`Qwen/Qwen3.5-4B`** take **8.7 GB** in standard `BF16` precision — they crash immediately with `CUDA Out of Memory`. And if you crush them down to naive 3-bit (`RTN`), the model becomes noticeably dumber (perplexity jumps from `39.4` to `174.6`).

**VIDA-Turing v0.4.2** solves **size**, **intelligence**, **speed**, and **model portability** on a 4 GB GTX 1650 (and modern RTX GPUs) using five simple Lego bricks:

1. **Brick 1 — Smooth out the spikes for free (`FWHT_256`):** Neural weights have occasional giant outlier numbers that ruin compression. Before compressing, we multiply blocks of 256 weights by a fast mathematical shuffle (Walsh-Hadamard transform). It spreads spikes evenly, takes **0 extra bytes** to store, and takes **~3.5 microseconds** on the GPU.
2. **Brick 2 — Give every 16 weights its own zoom lens (`E2b` + Bell-Curve Palette):** Standard 3-bit quantization uses one crude ruler for big chunks of numbers. Instead, each tiny tile of 16 weights picks the best of **4 precision zoom scales** and snaps values onto an 8-level bell-curve palette (`LloydMax_Gauss`, only 16 bytes for the whole model). Zero-shot alone shrinks all 32 transformer layers to **`3.22 bits/weight`** (`1.6531 GiB` total including the `INT4` vocabulary) and cuts perplexity from **`174.6` (RTN) → `49.2`**.
3. **Brick 3 (New in v0.4 / v0.4.2) — Zero-Byte "Active Noise Cancellation" (`ANTIVIDA-B256` + `Rotated-GPTQ / Schur-CD`, Proved in Lean 4.36.0):** Why does normal channel-importance weighting (`AW-E2b` diagonal) barely help (`+2.00%`) after `FWHT_256`? Because Hadamard rotation flattens every individual slot's variance and hides 100% of channel importance inside *neighbor-to-neighbor correlations* — a duality we formally machine-checked in **Lean 4.36.0** ([`lean/antivida_hadamard_duality.lean`](lean/antivida_hadamard_duality.lean)). Like active noise-canceling headphones, **`ANTIVIDA-B256`** (`vida_turing_v4.py`, `16:1`-oversampled `Cholesky-H_rot^-1` at **exact `0` extra bytes** = `1,774,961,776 B`, untouched `vida_turing_v3_sm75.cubin` running at **`26.37 tok/s`**, `40.46 W`, `61 °C`, `1,517 MiB` free VRAM) injects opposite anti-ripples into neighboring weights — deliberately raising isolated weight error `MSE_W` (`7/7` layers) to slash real layer output error `MSE_Y` by **`+54.91%`** (`7/7` layers won, up to `+93.95%`), dropping `TEST-A` perplexity `49.21 → 44.52` (`KL -43.3%`: `0.3351 → 0.1899`) and `TEST-B` (`12` new multi-domain prompts) `20.64 → 17.10` vs `15.85` `BF16` (**73.8% of the remaining BF16 gap closed**)! Scaling further to `16k` tokens + exact Schur-Hessian coordinate descent + `blk64_gptq` `INT4` `lm_head` calibration (`v4.1` / `v0.4.2`) pushes `TEST-A` to **`41.21`** (**81.2% closed**, `KL = 0.0768`, **100% Top-1**) and 16 unseen held-out passages to **`9.70` vs `9.01` BF16** (**71.2% closed**)!
4. **Brick 4 — Hand-built Zero-Spill Multi-Arch CUDA Kernels & Generic HuggingFace Adapter (`vida_compiler.py`, `vida_hf_adapter.py`):** Custom kernels compile via NVRTC + `ptxas -O3 -v` with **`0` register spills across `sm_75` (Turing), `sm_86` (Ampere), `sm_89` (Ada), and `sm_90` (Hopper)** (`36/36` kernel×arch builds) plus automatic PTX JIT fallback and Windows (`nvcuda.dll`) / Linux (`libcuda.so.1`) driver loading. `vida_hf_adapter.py` brings `E2b + FWHT_256` (including Rotated-GPTQ, odd non-256 dimensions, tied `INT4` embeddings, multimodal `ForConditionalGeneration`, and 3D stacked MoE experts) to any HuggingFace `Llama / Qwen / Gemma / Mistral / Nemotron` model.
5. **Brick 5 — Polite GPU Coexistence (`gpu_guard.py`):** Before reserving VRAM, the engine checks `nvidia-smi`. If another app/game/model is using your GPU (`< 2.8 GB` free), it automatically locks itself to **`<= 730 MB`** and streams layers cleanly. When `>= 2.8 GB` are free, it automatically loads the entire `1.65 GB` model into VRAM for **`~26.9 tokens/s`** live decode!

```text
  Original Qwen3.5-4B (8.68 GB BF16)  -->  OOM on 4 GB GTX 1650
                       │
                       ▼  VIDA-Turing v0.4.2 (FWHT_256 + E2b + ANTIVIDA-B256 / Schur-CD + INT4 head)
  Compressed Model (1.6531 GiB, +0 B!) -->  Fits 100% inside 4 GB VRAM (1,774,961,776 B exact!)
                       │
                       ▼  Native sm_75..sm_90 CUDA Kernels (0 spills, SHFL.IDX LUT)
  LIVE 26.37–26.87 tok/s · ANTIVIDA TEST-B 73.8% closed (17.10 vs 15.85) · Schur-CD 81.2% closed (41.21)!
```

> **Want the full technical report in Spanish?** See [`INFORME-NVIDIA-1650-VIDA.md`](INFORME-NVIDIA-1650-VIDA.md) (Sections 1–11).  
> **Want the sealed double-blind experiment that discovered v3?** See [`fe_bose_hadamard/lado-orquestador/VEREDICTO-bose-hadamard.md`](fe_bose_hadamard/lado-orquestador/VEREDICTO-bose-hadamard.md).  
> **Want the sealed `ANTIVIDA-B256` verdict (`4/4` passed) & Lean 4.36.0 proof?** See [`artifacts/VEREDICTO-VIDA-V4-ANTIVIDA-REAL.md`](artifacts/VEREDICTO-VIDA-V4-ANTIVIDA-REAL.md) and [`lean/antivida_hadamard_duality.lean`](lean/antivida_hadamard_duality.lean).

---

## Key Measured Results (Real Hardware: GTX 1650 `TU117`, `50 W`)

### 1. Full 32-Layer `Qwen/Qwen3.5-4B` Progression on GTX 1650 (Official `TEST-A`, Unseen `TEST-B` & 16-Passage Held-Out Audit)
Sources: [`artifacts/qwen35_eval_resident.json`](artifacts/qwen35_eval_resident.json), [`artifacts/qwen35_v2_eval_streaming_guarded_int4embed.json`](artifacts/qwen35_v2_eval_streaming_guarded_int4embed.json), [`artifacts/qwen35_v3_eval_streaming_guarded.json`](artifacts/qwen35_v3_eval_streaming_guarded.json), [`artifacts/qwen35_v4_phase1_real_act.json`](artifacts/qwen35_v4_phase1_real_act.json), [`artifacts/qwen35_v4_vs_v3_eval.json`](artifacts/qwen35_v4_vs_v3_eval.json), [`artifacts/qwen35_v4_cal_eval.json`](artifacts/qwen35_v4_cal_eval.json), [`artifacts/vida_v041_final_audit.json`](artifacts/vida_v041_final_audit.json)

| Engine / Model Variant | Text Size (`bpw`) | Official `TEST-A` PPL ↓ | Official KL ↓ | Official Cosine ↑ | Official Top-1 ↑ | Held-Out 16-Passage PPL ↓ (`tok-PPL`) | Held-Out All-Pos Top-1 (`N=1,756`) ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Reference `BF16/FP16`** (streamed) | `7.8338 GiB` (`16.00`) | `39.3609` | `0.00000` | `1.000000` | `100.0%` | `9.0068` (`5.8366`) | `100.00%` |
| **RTN Control (`INT3 g=64`)** | `1.5985 GiB` (`3.2648`) | `174.6203` | `1.75947` | `0.746689` | `25.0%` | — | — |
| **VIDA-Turing v1** (`2×256` + LoRA-4) | `1.5817 GiB` (`3.2305`) | `85.6289` | `1.05951` | `0.802933` | `75.0%` | — | — |
| **VIDA-Turing v2** (+6 kernels + `INT4` emb) | `1.6603 GiB` (`3.3911`) | `84.4107` | `1.05140` | `0.820831` | `75.0%` | — | — |
| **VIDA-Turing v3** (`E2b` + `FWHT_256`, zero-shot) | `1.6531 GiB` (`3.3763`) | `49.2071` | `0.33510` | `0.932850` | `75.0%` | `11.4043` (`7.0857`) | `84.85%` |
| **VIDA-Turing v0.4 (`ANTIVIDA-B256`**, 4k tok, `vida_turing_v4.py`) | **`1.6531 GiB` (`+0 B`)** | **`44.5155`** | **`0.18994`** | **`0.966053`** | `75.0%` | *`TEST-B` (12p / 333 tok): **`17.1013`** vs `20.6381` v3 / `15.8452` BF16 (**`73.8%` closed**)* | *`TEST-B` Top-1∈5: **`100.0%` (`12/12`)*** |
| **VIDA-Turing v4.0** (`Rotated-GPTQ d=0.50`, 4k tok) | `1.6531 GiB` (`+0 B`) | `44.6767` | `0.16653` | `0.973361` | `100.0%` | `10.0888` (`6.4169`) | `88.44%` |
| **VIDA-Turing v4.1 / v0.4.2** (`16k tok` + `Schur-CD` + `blk64 INT4 head`) | **`1.6531 GiB` (`+0 B`!)** | **`41.2134`** | **`0.07681`** | **`0.974500`** | **`100.0%`** | **`9.6968` (`6.1978`)** | **`90.89%`** (`Top-1∈5: 99.66%`) |

- **Independently audited zero-byte accuracy breakthrough (`artifacts/vida_v041_final_audit.json`):**
  - Forensic inspection across all 32 `.pt` layer files + `embed_and_norm_int4_v4.pt` confirms **`total_text_bytes == 1,774,961,776 B` (`delta = 0 B` vs v3)**, **0 NaNs/Infs**, and **0 exact 4-gram overlaps** between the `16,384`-token calibration corpus (`vida_v41_corpus.py`) and both evaluation benchmarks.
  - **Official benchmark:** closes **`81.19%`** of the remaining v3→BF16 perplexity gap (`49.21 → 41.21`, **4.36× lower KL** vs v3, **22.9× lower KL** vs RTN, **100% Top-1**).
  - **Unseen 16-passage held-out benchmark (`1,772` tokens / `1,756` predictions across 7 EN/ES/code/math/Q&A categories):** closes **`71.22%`** of the v3→BF16 passage-PPL gap (`11.4043 → 9.6968`) and **`71.08%`** of the token-weighted PPL gap (`7.0857 → 6.1978`), beating `v3` on **`15/16`** passages and `v4.0` on **`13/16`** passages (`4.39×` lower last-token KL: `0.3238 → 0.0738`).
- **LIVE 100% VRAM-resident 32-layer decode speed on GTX 1650 (`artifacts/vida_v041_final_audit.json`):** **`26.865 tokens/s` mean (`37.22 ms/tok`) / `26.998 tok/s` median (`37.04 ms/tok`)** raw greedy 64-tok decode (`26.58 tok/s` chat-template, `24.74 tok/s` over HTTP SSE API in `v3`), using **`1,708.88 MiB`** resident weights (`2,051 / 4,096 MiB` total `nvidia-smi`, `0%` runtime overhead vs v3) at **`18–41 W` / `52–63 °C`**!
- **Real streaming speed under strict `<= 730 MiB` VRAM cap (`32` layers streamed over PCIe every token):** v1 `0.834 tok/s` → **v3/v4 `2.20–4.27 tok/s`** depending on PCIe contention.

### 1a. Sealed SHA-256 `ANTIVIDA-B256` Hadamard Duality & Lean 4.36.0 Proof (`vida_turing_v4.py` + `lean/antivida_hadamard_duality.lean`)
Sources: [`artifacts/VEREDICTO-VIDA-V4-ANTIVIDA-REAL.md`](artifacts/VEREDICTO-VIDA-V4-ANTIVIDA-REAL.md) (`SHA-256: 3224e329...`), [`artifacts/qwen35_v4_phase1_real_act.json`](artifacts/qwen35_v4_phase1_real_act.json), [`artifacts/qwen35_v4_vs_v3_eval.json`](artifacts/qwen35_v4_vs_v3_eval.json), [`lean/antivida_hadamard_duality.lean`](lean/antivida_hadamard_duality.lean)

- **Exact zero-byte budget & untouched `sm_75` `.cubin`:** `1,774,961,776` bytes (`1.6531 GiB`, `3.3763 bpw` total text / `3.2207 bpw` across 32 layers = **`0` extra bytes vs v3**), running 100% VRAM-resident on `kernels/vida_turing_v3_sm75.cubin` (`L0 max_decode_rel_l2 = 0.000579`, `L3 = 0.000846`) at **`26.37 tok/s` mean (`26.50 tok/s` median, `37.92 ms/tok`)**, **`40.46 W`**, **`61 °C`**, with **`1,517 MiB` free VRAM** (`2,419 MiB` used in `nvidia-smi`).
- **Phase 1 (7 real layers on `1,024` held-out real `BF16` tokens, `3.203125 bpw` exact):** Non-regressive diagonal `AW-E2b` yielded only **`+2.00%`** (`+1.996%`) because `FWHT_256` flattens diagonal variances, whereas **`ANTIVIDA-B256`** (`Cholesky-H_rot^-1` block-256 regressive anti-error with `16:1` oversampling `N=4,096 >> 256`) achieved **`+54.91%`** (`+54.911%`) geometric mean `MSE_Y` reduction over `v3` (**`7/7` layers won**, up to **`+93.95%`** on `L0.out_proj`, and `+13.85%` on wide `K=9,216` `L0.mlp.down_proj`) and verified the **ANTIVIDA Dual Paradox** (`MSE_W` deliberately increases `+15%` to `+67%` while `MSE_Y` drops across **`7/7` layers**).
- **End-to-end 32-layer evaluation (`4/4` pre-sealed SHA-256 predictions `V1–V4` passed):**
  - **`TEST-A` (`4` prompts / `93` tok):** Perplexity `174.6203` (`RTN`) → `85.6289` (`v1`) → `49.2071` (`v3`) → **`44.5155` (`ANTIVIDA-B256`)** vs `39.3609` (`BF16`); KL dropped **`-43.3%`** (`0.33510 → 0.18994`, **`9.26×` better than RTN**); Logit MSE dropped **`-48.0%`** (`0.68955 → 0.35860`); Logit Cosine **`0.966053`**.
  - **`TEST-B` (`12` new multi-domain prompts / `333` tok):** Perplexity `20.6381` (`v3`) → **`17.1013` (`ANTIVIDA-B256`)** vs `15.8452` (`BF16`) — **closing `73.8%` of the remaining perplexity gap to 16-bit `BF16`**; KL dropped **`-19.0%`** (`0.25947 → 0.21010`), Logit MSE dropped **`-38.7%`** (`0.69342 → 0.42487`), Cosine **`0.963402`**, `Top-1 in Top-5 = 100.0% (12/12)`.
- **Machine-checked Lean 4.36.0 proof (`lean/antivida_hadamard_duality.lean`):** Pure Lean 4 core (`0` custom axioms, `0` `sorry`, exact `Int` arithmetic) proving `hadamard_diagonal_flattening`, `hadamard_spike_to_offdiag`, `antivida_schur_optimal_cancellation`, and `antivida_dual_paradox` (+ concrete `H_4` / `H_8` witnesses).

### 1b. Generic HuggingFace Adapter & Multi-Arch CUDA Verification (`vida_compiler.py` + `vida_hf_adapter.py`)
Sources: [`artifacts/vida_v4_multiarch_compile.json`](artifacts/vida_v4_multiarch_compile.json), [`artifacts/vida_v4_hf_adapter_verify.json`](artifacts/vida_v4_hf_adapter_verify.json), [`artifacts/vida_v04_audit.json`](artifacts/vida_v04_audit.json)

- **Multi-architecture zero-spill compilation (`vida_compiler.py`):** **`36/36`** kernel×arch builds (`v3` + `v2`) verified via NVRTC 12.9 + `ptxas -O3 -v` across **Turing (`sm_75`), Ampere (`sm_86`), Ada (`sm_89`), and Hopper (`sm_90`)** with **`0 bytes stack frame, 0 spill stores, 0 spill loads`** (`vida_e2b_gemv_v3_sm75`: 60 regs `sm_75`, **56 regs** `sm_86/89/90`; `vida_int4_gemv_v2_sm75`: 46 regs `sm_75` → **32 regs** `sm_86/89/90`), plus cross-OS driver loading (`nvcuda.dll` / `libcuda.so.1`) and live **PTX JIT fallback** verified on GTX 1650 (`b1_rel_l2 = 0.000363`).
- **Model-agnostic HuggingFace runtime (`vida_hf_adapter.py`):** Verified live on GTX 1650 (`forward()`, KV-cached `generate()`, pickle-free safetensors `save/load` `reload_rel_l2 = 0.0`, streaming compression, and Rotated-GPTQ `-74%` to `-82%` layer MSE) across:
  - **`LlamaForCausalLM`** (canonical + odd non-256 dimensions `hidden=384, inter=640`, transparent padding)
  - **`Qwen2ForCausalLM`** and multimodal **`Qwen3_5ForConditionalGeneration`** (`model.language_model.*` + `text_only=True`, `rel_l2 = 0.0`)
  - **`Gemma2ForCausalLM`** (tied `VidaInt4Embedding` + `FastInt4LmHead` sharing exact CUDA `data_ptr`, `embed_scale`, logit softcapping)
  - **`MistralForCausalLM`** (Mistral/Nemotron GQA)
  - **3D Stacked MoE Experts (`VidaMoEExpertsGeneric`, `rel_l2 = 0.000360`)** + live real **`Qwen/Qwen4-35B-A3B`** BF16 expert weights (`3.2031 bpw`, `par_B1 = 0.000281–0.000305`, `vs_BF16 cos = 0.9855–0.9885`)!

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

# 2. Compile & verify multi-arch CUDA kernels (sm_75, sm_86, sm_89, sm_90; 0 spills)
.venv\Scripts\python.exe vida_compiler.py --archs sm_75,sm_86,sm_89,sm_90 --kernels v3,v2

# 3a. Zero-shot v3 compression, 3b. Sealed ANTIVIDA-B256 v0.4 pipeline (+ Lean 4.36.0 check), OR 3c. 16k Schur-CD v4.1 calibration (+0 B)
.venv\Scripts\python.exe vida_turing_v2.py compress-embed-int4
.venv\Scripts\python.exe vida_turing_v3.py compress-qwen35 --lora-rank 0
.venv\Scripts\python.exe vida_turing_v4.py phase1-layers
.venv\Scripts\python.exe vida_turing_v4.py compress-v4
.venv\Scripts\python.exe vida_turing_v4.py eval-compare --max-new-tokens 36
.venv\Scripts\python.exe vida_v41_calibrate.py full-v41

# Optional: Machine-check the pure Lean 4.36.0 Hadamard Duality & ANTIVIDA Dual Paradox proofs
& "D:\elan\toolchains\leanprover--lean4---v4.36.0\bin\lean.exe" lean\antivida_hadamard_duality.lean

# 4. Run generic HuggingFace adapter test suite (Llama, Qwen2/3.5, Gemma2, Mistral, 3D MoE) & independent audit
.venv\Scripts\python.exe tests\test_vida_hf_adapter.py
.venv\Scripts\python.exe audit_vida_v04.py --v41-final

# 5. Interactive Chat, One-Shot CLI, or OpenAI-Compatible Server + Local Web UI (http://127.0.0.1:11435)
#    (--profile auto picks calibrated v4.1 / vida_v4 automatically; use --profile v3 for zero-shot baseline)
.venv\Scripts\python.exe vida_cli.py status
.venv\Scripts\python.exe vida_cli.py --profile auto "Explain CUDA warps in 3 lines"
.venv\Scripts\python.exe vida_cli.py serve --profile auto --host 127.0.0.1 --port 11435
```

### Connect Any OpenAI SDK / Coding Tool to Your GTX 1650
Once `vida_cli.py serve` (or global `vida serve`) is running on `http://127.0.0.1:11435`:
- **Built-in offline Web Chat UI:** open `http://127.0.0.1:11435`
- **OpenAI API endpoint:** `http://127.0.0.1:11435/v1/chat/completions` (model: `vida-turing-v4.1-qwen3.5-4b`, also accepts legacy alias `vida-turing-v3-qwen3.5-4b`, supports both `"stream": true` SSE and JSON)

---

## Credits & Citation
- **Co-Creator & Orchestrator:** **Miguel Elías Flores**
- **AI Engineering & Blind-Box Audit:** Antigravity (`Gemini 4 Neon` & `Gemini 4 Carbon`)
- **NVIDIA Developer Community Kit & Submission Brief:** [`NVIDIA-COMMUNITY-KIT.md`](NVIDIA-COMMUNITY-KIT.md)
- **Citation:** See [`CITATION.cff`](CITATION.cff) (or click *"Cite this repository"* on GitHub) and [`NOTICE`](NOTICE).

## Known Limitations & Non-Claims
- **Lossy compression (never zero loss / `MSE = 0`):** Even after `ANTIVIDA-B256` closes **73.8%** of the `TEST-B` PPL gap (`17.10` vs `15.85` BF16, `KL = 0.2101`, `TEST-A` `44.52` / `KL = 0.1899`) and `v4.1` `16k` Schur-CD closes **81.2%** of the official PPL gap (`41.21` vs `39.36` BF16, `KL = 0.0768`) and **71.2%** of the unseen 16-passage held-out gap (`9.70` vs `9.01`), `3.3763 bpw` (`3.2207 bpw` layers) quantization remains genuinely lossy relative to `BF16` (`KL > 0` and `MSE_Y > 0` everywhere; 1/16 held-out passages — `math_phys_1_noether` — was slightly above v3 at `7.74` vs `7.43`, and single-token discrete argmax `Top-1` on tiny samples can still fluctuate).
- **Multi-arch execution vs compilation:** `sm_86` (Ampere), `sm_89` (Ada), and `sm_90` (Hopper) were verified via real `ptxas -O3 -v` compilation (`36/36` builds, `0` spills), while live GPU execution was benchmarked on physical `sm_75` (GTX 1650) including live PTX JIT fallback (`force_ptx_jit=True`). Community benchmarks on physical RTX 30/40/50 hardware and `ncu` SASS roofline profiling of `vida_e2b_gemv_v3_sm75` (`~60 GB/s` → `128 GB/s`) remain open for v0.5!
- **License:** Distributed under the [Apache License 2.0](LICENSE). Model weights (`Qwen/Qwen3.5-4B`, `Qwen/Qwen4-35B-A3B`) are NOT included and remain subject to their respective upstream licenses.
