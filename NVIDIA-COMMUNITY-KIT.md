# CUDA engineering notes for VIDA-Turing v0.5.0

[Source and build instructions](native_c/README.md) · [Run records](artifacts/v0.5.0/README.md) · [Discussion on NVIDIA Developer Forums](https://forums.developer.nvidia.com/t/392717) · [Previous v0.4.2 notes](https://github.com/nutmiguelelias-blip/vida-turing-sm75/blob/v0.4.2/NVIDIA-COMMUNITY-KIT.md)

The question behind this release was whether a 4 GB GTX 1650 could keep all 32 Qwen3.5-4B text layers on the GPU while a native Windows host drove generation. The C11 runtime uses a single aligned weight file, a CUDA Driver API module and two CUDA Graphs for input processing and decode.

## What changed in E2b

The older [v3 kernel](kernels/vida_turing_v3_sm75.cu) selected individual codebook entries with warp shuffles. In the [new CUDA source](native_c/vida_qwen35_c_sm75.cu), 64 threads build a shared table of `__half2` pairs at block entry. A six-bit index selects two values from the eight-entry codebook. A block synchronizes once before using the table.

For each 256-weight group, 24 lanes fetch 24 consecutive 32-bit words per row. Warp shuffles route the packed words, and `__funnelshift_r` aligns each lane's bit field. The table handles the pair lookup. The update preserves the existing weight layout. It still uses shuffles to move packed data.

| Build on sm_75 | E2b registers per thread | E2b static shared memory | Spill stores and loads |
| --- | ---: | ---: | ---: |
| v3 reference | 60 | 0 B | 0 B |
| Native package | 46 | 256 B | 0 B |

NVRTC 12.9 and `ptxas` 12.9.86 reported zero stack and spill bytes across [13 kernels](artifacts/v0.5.0/ptxas-sm75.txt). Compiler output describes resource use. It cannot attribute an end-to-end speed difference to a single change. The host runtime, execution graphs and kernel implementation all changed.

## Reproduction request

To compare another TU117 or TU116 card, report the GPU, driver, clock or power constraints, host CPU and available VRAM before the run. Include one `--selftest` JSON per run, whether files were cached, and separate load, prefill and decode figures. The [instructions](native_c/README.md) include the exact command. A useful experiment would hold the C host, input, batch size and clock conditions constant while comparing the old and new E2b kernels. Memory throughput, shared-memory bank conflicts and warp stall counters would help locate any difference.

This is an independent open-source project led by Miguel Elías Flores. We measured a GTX 1650. We welcome reproductions on additional hardware.
