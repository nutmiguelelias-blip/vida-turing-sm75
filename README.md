# VIDA-Turing v0.5.0

> **[MIT + NO CLAUDE · MITNC-1.0](LICENSE)** — Miguel Elías Flores
>
> Esta licencia cubre únicamente el código y los escritos originales de mi exclusiva titularidad, salvo materiales con licencia propia. Excluye a Anthropic y a las partes definidas en la sección 2, incluido el uso para entrenamiento, evaluación y extracción de datos. Pido que se respete la autoría y se conserven los avisos de atribución.
>
> Se mantienen los permisos anteriores y las condiciones de terceros. Quedan fuera los materiales institucionales, de clientes y confidenciales, los datos personales, los medios y los pesos de modelos. [Licencia y avisos anteriores](LICENSE-Apache-2.0-previous.txt). [Origen de MITNC](https://github.com/the-shop/mitnc).
>
> **English.** This grant covers only original code and writing solely owned by Miguel Elías Flores unless separately licensed. Section 2 excludes Anthropic and related parties as defined there. Previous grants and third-party rights remain intact.


**Run the text model of Qwen3.5-4B locally on a 4 GB NVIDIA GeForce GTX 1650.** The Windows x64 runtime uses C11, the CUDA Driver API and 13 custom CUDA kernels. Once the data files are prepared, generation runs without Python, PyTorch or cuBLAS.

[Download v0.5.0](https://github.com/nutmiguelelias-blip/vida-turing-sm75/releases/tag/v0.5.0) · [Build and prepare the model](native_c/README.md) · [Measurements and checksums](artifacts/v0.5.0/README.md) · [CUDA notes](NVIDIA-COMMUNITY-KIT.md) · [Guía en español](GUIA-ES.md)

The **177 KiB** executable runs the engine. Its **75 KiB** CUDA module and **1.6531 GiB** model file are separate. The release includes the engine and GPU module. Generate the weights and tokenizer locally from [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) with the supplied tools. The tokenizer, model weights and reference logits stay out of Git and the release assets.

## Try the runtime

Extract the Windows ZIP into a fresh directory. From that directory, run the built-in CPU check in PowerShell. It exercises the math on synthetic data without loading the model or using CUDA.

```powershell
.\bin\vida_qwen35.exe --cpu-check
```

After [preparing the data](native_c/README.md), place `qwen35_4b_v4.vidac` and `qwen35_bpe.vidatok` in `native_c` next to the CUDA module. Check available GPU memory and other work before running inference. The native engine loads all weights into VRAM.

```powershell
nvidia-smi --query-gpu=memory.free,memory.used,power.draw --format=csv
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
.\bin\vida_qwen35.exe -p "Explain a CUDA warp in two sentences." --no-think --max-tokens 80
.\bin\vida_qwen35.exe --chat --no-think
```

The original executable still prints `v0.4.2` in its banner. That is the checkpoint generation. The C11 distribution is **v0.5.0**. We retained the measured executable with its original SHA-256.

## What we measured

On one GTX 1650 (TU117, `sm_75`), all 32 text layers ran on the GPU. Each row uses the same 28-token input and 36 timed greedy decode steps after warm-up. Loading and input processing are timed separately. These short runs characterize this machine and workload.

| Run | Load | Input processing | Mean decode | Median decode | Allocated VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Original measurement](artifacts/v0.5.0/pure_c_engine_bench.json) | 1.353 s | 672 ms | 36.70 tok/s | 36.71 tok/s | 1,806 MiB |
| [Repeat with original executable](artifacts/v0.5.0/repeat-original.json) | 1.519 s | 678 ms | 36.32 tok/s | 36.35 tok/s | 1,806 MiB |
| [Repeat from a clean build](artifacts/v0.5.0/repeat-rebuilt.json) | 1.548 s | 676 ms | 36.46 tok/s | 36.44 tok/s | 1,806 MiB |

All three runs matched the Python tokenizer on **16/16 prompts** (426 token IDs). On four TEST-A prompts, the last-token predictions agreed **4/4** and mean final-logit cosine similarity was **0.999997**. Prompt-averaged perplexity was **41.2050** in C and **41.2134** in the quantized Python reference. The quantization remains lossy relative to BF16. The [measurement notes](artifacts/v0.5.0/README.md) give the scoring formula, sample sizes, memory accounting and limitations.

## How it works

The exporter packs the calibrated v0.4.2 weights into one aligned file. Windows maps the file into memory, the engine uploads the tensors, and CUDA Graphs reuse the execution sequence. The E2b kernel reads 3-bit weight codes in groups of 256. A 256-byte shared-memory table decodes two weights per lookup. The INT4 vocabulary projection uses a separate kernel.

| Component | Source |
| --- | --- |
| Windows runtime and CUDA Graphs | [vida_qwen35.c](native_c/vida_qwen35.c) |
| CUDA kernels and resource usage | [CUDA source](native_c/vida_qwen35_c_sm75.cu) · [compiler output](artifacts/v0.5.0/ptxas-sm75.txt) |
| Tokenizer, file format and CPU checks | [BPE](native_c/bpe_tokenizer.c) · [format](native_c/vidac_format.h) · [AVX2](native_c/avx2_cpu_backend.c) |
| Calibration and export | [Schur-CD calibration](vida_v41_calibrate.py) · [exporter](native_c/export_vidac.py) |
| Python tools from earlier releases | [v0.4.2 documentation](https://github.com/nutmiguelelias-blip/vida-turing-sm75/blob/v0.4.2/README.md) · [Hugging Face adapter](vida_hf_adapter.py) · [local server](vida_server.py) |
| Mathematical results | [Lean 4 Hadamard identities and cancellation lemmas](lean/antivida_hadamard_duality.lean) · [earlier report in Spanish](INFORME-NVIDIA-1650-VIDA.md) |

## Scope

This release targets Windows x64, AVX2/FMA/F16C and a Turing `sm_75` GPU. The C executable supports the specified 4B text model. Other models and GPU architectures require separate validation. The Lean file addresses mathematical identities. Runtime correctness, output quality and speed are empirical questions.

Created and directed by **Miguel Elías Flores** with AI-assisted engineering. [Citation](CITATION.cff) · [v0.5.0 · Apache-2.0](LICENSE-Apache-2.0-previous.txt) · [Notices](NOTICE) · [Community discussion](https://forums.developer.nvidia.com/t/392717)
