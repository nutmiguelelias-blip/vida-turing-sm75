# Building and running VIDA-Turing v0.5.0

Use a fresh directory on Windows x64. The native runtime targets the Qwen3.5-4B **text model**, an AVX2/FMA/F16C CPU, and an NVIDIA `sm_75` GPU. The reference machine was a GeForce GTX 1650 with 4 GB. Use a short ASCII path for the working directory because this build uses Win32 ANSI file calls.

## Choose a starting point

- **Try the CPU check immediately** using the [Windows ZIP](https://github.com/nutmiguelelias-blip/vida-turing-sm75/releases/tag/v0.5.0). Extract it and run `.\bin\vida_qwen35.exe --cpu-check`.
- **Have a matching local export?** Put the weight file and tokenizer next to the CUDA module, as shown below. You can go straight to *Run*.
- **Have the calibrated v0.4.2 layers?** Use the source tree, prepare the Python environment and skip to *Export*. Full reference evaluation also needs the v2/v3 CUDA modules from *Build*.
- **Starting from Qwen weights?** Follow all steps below. The initial download, calibration and export require more storage and time than running the finished model. Use an NTFS volume with room for the original model, environment and intermediate files. A fresh installation can require over 20 GiB.

## Get the source and tools

The native executable uses the Windows runtime and the NVIDIA display driver's `nvcuda.dll`. Python is used for the build and model preparation. Start PowerShell at the checkout root after these commands.

```powershell
git clone --branch v0.5.0 --depth 1 https://github.com/nutmiguelelias-blip/vida-turing-sm75.git
Set-Location vida-turing-sm75
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch --index-url https://download.pytorch.org/whl/cu126
& $py -m pip install transformers safetensors accelerate huggingface-hub numpy psutil
& $py -m pip install nvidia-cuda-nvcc-cu12==12.9.86 nvidia-cuda-nvrtc-cu12==12.9.86 nvidia-cuda-runtime-cu12==12.9.79
```

The tested environment used Python 3.12.10, torch 2.14.1+cu126, transformers 5.27.1, tokenizers 0.23.3, huggingface-hub 2.8.0, safetensors 0.8.0, NumPy 2.5.5 and accelerate 1.16.0. Check that the PyTorch build supports the target GPU. For the host build, add [LLVM-MinGW](https://github.com/mstorsjo/llvm-mingw/releases) x64 UCRT to PATH, or set `$env:CLANG` to its full `clang.exe` path. We used clang 23.1.6 targeting `x86_64-w64-windows-gnu`.

## Build

The first two commands compile the host and the native CUDA module without running GPU tests. The CPU check needs neither model files nor a CUDA device.

```powershell
.\native_c\build_vida_c.cmd
& $py .\native_c\build_and_test_cubin.py --compile-only
.\bin\vida_qwen35.exe --cpu-check
```

Calibration and the optional Python parity run use the older CUDA modules as well. The compiler spells the architecture `sm_75` in its cache. The Python reference loads files with `sm75` in their names.

```powershell
& $py .\vida_compiler.py --archs sm_75 --kernels v3,v2
Copy-Item -LiteralPath .\kernels\cache\vida_turing_v2_sm_75.cubin -Destination .\kernels\vida_turing_v2_sm75.cubin
Copy-Item -LiteralPath .\kernels\cache\vida_turing_v3_sm_75.cubin -Destination .\kernels\vida_turing_v3_sm75.cubin
```

## Prepare the calibrated 4B model

Use the same PowerShell session for the following steps. This pins the upstream model revision. The Hugging Face download is a one-time operation. The subsequent lookup uses local files.

```powershell
$env:VIDA_QWEN_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
$env:HF_HOME = Join-Path $PWD ".cache\hf"
$env:HF_HUB_CACHE = Join-Path $env:HF_HOME "hub"
& $py -c "import os, huggingface_hub as hf; print(hf.snapshot_download('Qwen/Qwen3.5-4B', revision=os.environ['VIDA_QWEN_REVISION']))"
```

Check available memory and active processes before GPU work. Wait if the device is busy. The v0.5.0 native path requires resident weights and does not automatically switch to CPU streaming. On our shared machine we waited for at least 2,800 MiB free.

```powershell
nvidia-smi --query-gpu=memory.free,memory.used,power.draw --format=csv
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
& $py .\vida_turing_v2.py compress-embed-int4 --standalone
& $py .\vida_v41_calibrate.py compress-v41 --damp-small 0.15 --damp-large 0.30 --cd-sweeps 2 --propagate-mode mix_0.5
```

The standalone step prepares the INT4 table without a v1 checkpoint. The calibration code compares the same 16 evaluation texts against the calibration data even when the private reference cache is absent. The source texts are in `audit_vida_v04.py`. The calibration settings above come from the measured checkpoint's manifest. Calibration can take much longer than inference and numerical results can vary by environment. Use a new checkout or an empty `--out-dir` for a new calibration.

## Export

The exporter reads your own 32 local `layer_XX.pt` files and `embed_and_norm_int4_v4.pt` from `compressed_qwen35_4b\vida_v4_cal_v2`. Use only trusted local checkpoints and binaries. The default command generates all inference data and the reference for `--selftest`. Check GPU availability first.

```powershell
nvidia-smi --query-gpu=memory.free,memory.used,power.draw --format=csv
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
& $py .\native_c\export_vidac.py
```

For a CPU-only conversion of **already calibrated** weights, run `& $py .\native_c\export_vidac.py --inference-only` instead. This skips the GPU reference evaluation. For different source or destination folders, supply `--checkpoint`, `--snapshot` and `--out-dir`. The snapshot must contain `config.json` and `tokenizer.json`. Full reference evaluation also needs the matching tokenizer configuration.

The exporter refuses existing output files and checks for at least 2.2 GiB of available space. If interrupted, preserve any previous data and retry in a fresh directory. A custom destination requires supplying the data paths at runtime or placing the files in this layout.

```text
bin/
  vida_qwen35.exe
native_c/
  vida_qwen35_c_sm75.cubin
  qwen35_4b_v4.vidac
  qwen35_bpe.vidatok
  golden_parity.bin            optional, needed for --selftest
```

## Run

The following commands run from the package root in PowerShell. Check GPU availability before each test or interactive session. In chat, use `/stats`, `/reset` or `/exit`. The default context capacity is 2,048 tokens.

```powershell
nvidia-smi --query-gpu=memory.free,memory.used,power.draw --format=csv
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
.\bin\vida_qwen35.exe -p "What is a GPU warp?" --no-think --max-tokens 80
.\bin\vida_qwen35.exe --chat --no-think
```

To repeat the published workload, keep a new output filename for each run. The historical reports live under `artifacts/v0.5.0`. The binary also accepts `--model`, `--tok`, `--cubin` and `--golden` for explicit file paths.

```powershell
$result = Join-Path $PWD ("local-" + [guid]::NewGuid().ToString() + ".json")
.\bin\vida_qwen35.exe --selftest --bench-out $result
Get-Content -LiteralPath $result
```

Check the exit code and the JSON file. Exit 0 means the runtime checks passed. Exit 2 can indicate a failed numerical or timing threshold. A missing file or driver generally returns 1. The reported verdict covers C2–C4 in this executable. C1 came from the earlier CPU experiment. The [measurement notes](../artifacts/v0.5.0/README.md) describe both scopes.
