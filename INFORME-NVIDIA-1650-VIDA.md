# Informe Técnico · Motor VIDA-Turing en NVIDIA GeForce GTX 1650 (`sm_75`) + Qwen3.5-4B / Qwen4-35B-A3B

**Co-creador y Orquestador:** Miguel Elías Flores  
**Repositorio Open Source (Apache-2.0):** https://github.com/nutmiguelelias-blip/vida-turing-sm75  
**Carpeta de trabajo exclusiva:** `D:\antigravity-trabajo\nvidia-1650-vida-steroids-20261217`  
**Fecha:** `2026-12-17`  
**Hardware medido:** `NVIDIA GeForce GTX 1650` (`TU117`, Turing `sm_75`, `4096 MiB` GDDR5, TGP `50 W`, Driver `616.92`, `nvcuda.dll` CUDA UMD `13.4.89`) · Host: `Intel Core i5-9300H` (4C/8T, AVX2+FMA, `15.85 GiB` RAM)

---

## 1. Resumen ejecutivo y veredicto honesto

1. **¿Se pudo hacer caber y correr `Qwen/Qwen3.5-4B` (`4.66B` parámetros, `8.68 GiB` en `BF16`, imposible nativamente en `4 GiB`) en la GTX 1650?**  
   **Sí, medido en vivo.** Comprimido capa a capa con **VIDA-Turing**, el backbone de texto (`4,205,751,296` parámetros, incluidos `embed_tokens` / `lm_head` atados de `248,320` tokens) ocupa **`1.5817 GiB` (`3.2305 bits/peso`)** y el modelo completo texto + visión (`4,539,265,536` parámetros) ocupa **`1.7085 GiB` (`3.2331 bits/peso`)**.
2. **Convivencia estricta GPU (`vigilancia_gpu`) y conmutación automática:**  
   - Mientras `PID 24432` estuvo activo (`1071–1365 MiB` libres), **todas** las pruebas y la compresión íntegra de `Qwen/Qwen3.5-4B` corrieron bajo `torch.cuda.set_per_process_memory_fraction(0.18, 0)` (`<= 737.2 MiB`), sin interferir con `PID 24432` ni alterar vBIOS, voltaje, relojes ni el tope físico de `50 W`.
   - En modo `streaming_guarded` (`<= 730 MiB`), las 32 capas + `lm_head` corrieron con **`238.13–264.95 MiB`** de VRAM pico asignada por PyTorch a **`0.834 tokens/s`** (`1199.05 ms/token`).
   - Tras terminar `PID 24432` por su cuenta (`3798 MiB` libres), el motor activó automáticamente el modo **`resident_full`**: las **32 capas completas + `embed_tokens`/`lm_head` (`248,320` vocab) + caché híbrida `GatedDeltaNet`/KV** residieron 100 % en VRAM (`1823.05 MiB` PyTorch pico, `2198 MiB / 4096 MiB` totales en `nvidia-smi`, `21.6 W`, `63 °C`), generando texto coherente a **`4.7494 tokens/s`** (`210.55 ms/token`, **5.7×** más rápido que streaming).
3. **VIDA-Turing vs RTN uniforme a igual/menor presupuesto de bytes (32 capas completas de `Qwen/Qwen3.5-4B`):**  
   Usando **menos bytes totales** que el control `RTN g=64` (`1.5817 GiB` / `3.2305 bpw` frente a `1.5985 GiB` / `3.2648 bpw`):
   - **Perplejidad:** **`85.63`** (VIDA) vs **`174.62`** (RTN) → **2.04× menor perplejidad** (referencia `BF16`: `39.36`).
   - **Divergencia KL frente a `BF16`:** **`1.0595`** (VIDA) vs **`1.7595`** (RTN) → **−39.8 % de KL**.
   - **Acuerdo Top-1 frente a `BF16`:** **`75.0 %` (3/4)** en VIDA vs **`25.0 %` (1/4)** en RTN.
   - **Velocidad media por capa (residente):** **`217.27 ms`** (VIDA con `.cubin` nativo `sm_75`) vs **`531.45 ms`** (RTN) → **2.45× más rápido** y **`−188.6 MiB`** de VRAM pico.
4. **Honestidad sobre pérdida y límites reales:**  
   Esta compresión a `3.23 bits/peso` **NO es «pérdida cero»**: existe una degradación medible real frente a `BF16` (`ppl 85.63 vs 39.36`, `KL = 1.0595`, coseno de logits `0.8029`), y el ritmo de `4.75 tokens/s` está limitado además porque `transformers 5.27.1` cae al fallback en Python/PyTorch para `causal_conv1d_update` y `fused_recurrent_gated_delta_rule` (sin `flash-linear-attention` compilado para Windows `sm_75`).

---

## 2. Auditoría NVIDIA Developer, toolchain local y hallazgos de silicio `TU117` (`sm_75`)

### 2.1 Estado del entorno aislado y herramientas NVIDIA
- **Entorno reproducible:** `D:\antigravity-trabajo\nvidia-1650-vida-steroids-20261217\.venv` (creado con `uv 0.13.15` sobre CPython `3.12.10`, todas las cachés confinadas en `.cache/` y `.tmp/` dentro de `D:`).
  - `torch==2.14.1+cu126`, `transformers==5.27.1`, `safetensors==0.8.0`, `accelerate==1.16.0`, `huggingface-hub==2.8.0`, `numpy==2.5.5`, `psutil==7.2.2`.
  - Verificación CUDA: `torch.cuda.is_available() == True`, `compute_capability == (7, 5)`, `total_memory = 4095.69 MiB`.
- **Auditoría NVIDIA Developer a nivel sistema:**
  - `C:\Windows\System32\nvcuda.dll`: presente (`NVIDIA CUDA 13.4.89 driver`, `32.0.16.1692`, Driver `616.92`).
  - `nvcc` global, `C:\Program Files\NVIDIA GPU Computing Toolkit`, `Nsight Compute (ncu)`, `Nsight Systems (nsys)` y `cuobjdump`: **no instalados** en el sistema.
  - **Compilación nativa `sm_75` lograda localmente sin UAC:** aprovechando `nvrtc64_120_0.dll` (`v12.9`) y `ptxas.exe` incluidos en `.venv\Lib\site-packages\nvidia\`, se compiló [`kernels/vida_turing_sm75.cu`](kernels/vida_turing_sm75.cu) a PTX (`52,145 B`) y binario nativo **`kernels/vida_turing_sm75.cubin` (`36,704 B`)** para `sm_75`, ejecutado en vivo vía Driver API (`nvcuda.dll` / `cuLaunchKernel`). Además se incluye [`kernels/build_cuda.ps1`](kernels/build_cuda.ps1) para compilar `.dll` con `nvcc` cuando se instale CUDA Toolkit completo.
- **Compilador C/AVX2 nativo:** `clang 23.1.6` (`D:/Herramientas/llvm-mingw/llvm-mingw-20261117-ucrt-x86_64/bin/clang.exe`) compiló [`native/vida_pack_avx2.c`](native/vida_pack_avx2.c) con `-O3 -mavx2 -mfma -Wall -Wextra` a **`native/vida_pack_avx2.dll` (`56,320 B`)** sin advertencias.

### 2.2 Auditoría `ptxas -v` de los 4 kernels `sm_75` (`kernels/vida_turing_sm75.cu`)
Todas las funciones compilaron con **`0 bytes stack frame`, `0 bytes spill stores`, `0 bytes spill loads`** (cero derrame de registros en Turing):

| Kernel CUDA (`sm_75`) | Uso principal | Registros | Shared mem | Barreras | PTX verificado |
|---|---|---:|---:|---:|---|
| `vida_dequant_gemv_half2_sm75` | Decode `B=1` fusionado (`__half2`, 0 VRAM temp) | 64 | 0 B | 0 | `f16x2` + `shfl.sync.down` |
| `vida_dequant_gemv_dp4a_sm75` | Decode `B=1` INT8 nativo (`__dp4a`) | 57 | 0 B | 0 | `dp4a` + `shfl.sync.down` |
| `vida_unpack_to_half_sm75` | Desempaquetado rápido a `__half` para prefill | 22 | 0 B | 0 | — |
| `vida_dequant_gemm_dp4a_tiled_sm75` | Prefill `B>=16` en mosaico `16×16×64` (`__dp4a`) | 64 | 3072 B | 1 | `36` instrucciones `dp4a` totales en PTX |

Verificación de paridad binaria ABI (`vida_turing_1650.py verify-abi`):
- C/AVX2 (`vida_pack_avx2.dll`) ↔ PyTorch GPU: **`0.0` diferencia máxima** (bit a bit idénticos).
- Binario `.cubin` (`vida_unpack_to_half_sm75` / `vida_dequant_gemv_half2_sm75`) vs referencia FP32: error relativo L2 **`0.000210`** y **`0.000344`** (tolerancia exacta de redondeo FP16).

### 2.3 Micro-benchmarks reales de arquitectura `TU117` (`sm_75`) — **Medido en GPU**
*(Fuente: [`artifacts/audit_sm75_and_models.json`](artifacts/audit_sm75_and_models.json), [`artifacts/sm75_native_cubin_bench.json`](artifacts/sm75_native_cubin_bench.json), [`artifacts/sm75_all4_kernels_bench.json`](artifacts/sm75_all4_kernels_bench.json))*

| Operación / Precisión en GTX 1650 (`sm_75`) | Forma (`B, M, K`) | Latencia (`ms`) | Rendimiento medido | Lectura de ingeniería `TU117` |
|---|---|---:|---:|---|
| `torch.matmul` **FP32** | `256, 2560, 2560` | `1.1305` | **`2.968 TFLOPS`** | Techo real FP32 de 896 núcleos CUDA a 50 W |
| `torch.matmul` **FP16** | `256, 2560, 2560` | `8.6540` | `0.388 TFLOPS` | **Trampa TU117:** sin Tensor Cores FP16, cuBLAS `hgemm` cae 7.7× bajo FP32 |
| `torch.matmul` **BF16** | `256, 2560, 2560` | `2.3812` | `1.409 TFLOPS` | Emulado en software (sin hardware BF16 en `sm_75`) |
| `torch._int_mm` **INT8 (`__dp4a`)** | `256, 2560, 2560` | `0.3694` | **`9.083 TOPS`** | **23.4× más rápido que FP16 GEMM** (`9.862 TOPS` en `512×2048×2048`) |
| `torch.matmul` **FP32** (decode) | `1, 2560, 6912` | `0.6353` | `0.056 TFLOPS` | Limitado por ancho de banda GDDR5 (`128 GB/s`) |
| `torch.matmul` **FP16** (decode) | `1, 2560, 6912` | **`0.3811`** | `0.093 TFLOPS` | **1.67× más rápido que FP32** en `B=1` por leer la mitad de bytes |
| `F.linear` denso **FP16** (decode MLP) | `1, 2560, 9216` | `2.6600` | `17.74 GB/s` ef. | Lee `45.0 MiB` densos |
| **CUBIN `vida_dequant_gemv_half2_sm75`** | `1, 2560, 9216` | **`0.7748`** | **3.433× vs FP16** | Lee `9.84 MiB` empaquetados (`3.5 bpw`, 0 VRAM temp) |
| **CUBIN `vida_dequant_gemv_dp4a_sm75`** | `1, 2560, 9216` | `1.2382` | **2.148× vs FP16** | Error rel. L2 `0.00021` vs ref INT8 |
| **CUBIN `vida_dequant_gemm_dp4a_tiled_sm75`** | `64, 2560, 2560` | `2.1502` | `1.009×` vs FP16 | Error rel. L2 `0.00021`; superado por `unpack + FP32` (`1.039 ms`) en `B=64` |
| **Streaming PCIe `pin_memory` + `cuda.Stream`** | `2560×6912` | `0.692` vs `3.530` | **5.10× speedup H2D** | `6.86 MiB` VIDA (`10.39 GB/s`) vs `33.75 MiB` FP16 (`10.02 GB/s`) |

**Consecuencia directa en el motor `VidaLinear`:** el runtime selecciona automáticamente el kernel `.cubin` fusionado `vida_dequant_gemv_half2_sm75` en `decode` (`N <= 4`), `vida_unpack_to_half_sm75` + `FP16` en lotes pequeños (`5 <= N <= 16`) y `vida_unpack_to_half_sm75` + `FP32` (`2.97 TFLOPS`) en `prefill` (`N > 16`), esquivando el cuello de `0.38 TFLOPS` de cuBLAS `hgemm` en TU117.

### 2.4 Benchmark del módulo nativo C/AVX2 — **Medido en CPU (`i5-9300H`)**
Sobre una matriz de prueba con colas pesadas (`2048×2048`, `native/vida_pack_avx2.dll`):
- `vida_quantize_2x2_cascade_f32`: `372.43 ms` (`3.1875 bpw`, `1,671,168 B`), MSE `8.16e-5` (**1.97× menor** que `RTN g=64` a `3.25 bpw`, MSE `1.61e-4`, y **3.24× menor** que `RTN g=128` a `3.125 bpw`, MSE `2.65e-4`).
- `vida_dequant_2x2_cascade_f32_avx2`: **`4.83 ms`** (**`3.47 GB/s`** monohilo en CPU AVX2/FMA).

---

## 3. Diseño de VIDA-Turing y contabilidad exacta de bytes (`Qwen/Qwen3.5-4B`)

### 3.1 Arquitectura del compresor VIDA-Turing
Cada matriz lineal $W \in \mathbb{R}^{M \times K}$ se organiza en pares de filas ($2 \times K$) y bloques espaciales $2\times 2$ / pares $2\times 4$ (`tile_cols=4`, `group_cols=256`, `G=512` pesos por grupo):
1. **Base `INT3` densa sin desperdicio de códigos (`3.0000 bpw`):** 32 pesos empaquetados en `3 uint32` (`96 bits`). Cada código $q \in \{0..7\}$ mapea a niveles simétricos impares $c = 2q - 7 \in \{-7,-5,-3,-1,+1,+3,+5,+7\}$, utilizando los 8 estados de 3 bits sin almacenar `zero-point` y con compatibilidad directa en `__dp4a`.
2. **Proyección prudente / cascada (`0.0625 bpw`):** por cada grupo de `512` pesos se guardan dos escalas `FP16`: escala de cascada $\alpha_{\text{hi}} = \max|W_g|/7$ (absorbe picos sin saturación) y escala prudente $\alpha_{\text{lo}} = \rho^*\alpha_{\text{hi}}$ ($\rho \in \{0.40..0.80, 1.0\}$ optimizado por MSE).
3. **Mapa adaptativo `AskLargest` 1-bit (`0.1250 bpw`):** cada bloque $2\times 4$ calcula su reducción de riesgo cuadrático $\text{risk}(b) = \text{SSE}_{\text{lo}}(b) - \text{SSE}_{\text{hi}}(b)$ y el selector `AskLargest` asigna `bit=1` a los bloques con mayor riesgo positivo (hasta `25 %` del grupo), aislando outliers sin inflar el paso de cuantización del resto de la capa.
4. **Adaptador residual de bajo rango en `FP16` nativo (`<= 0.0625 bpw`):** 2 iteraciones alternadas entre cuantización VIDA y factorización SVD aleatorizada $R = W - \hat{W}_q \approx U V$ en `FP16` (`r=4` en capas de `Qwen3.5-4B` para garantizar `<= 3.25 bpw` por matriz).

### 3.2 Contabilidad completa de bytes en `Qwen/Qwen3.5-4B`
*(Fuentes: [`compressed_qwen35_4b/vida/manifest.json`](compressed_qwen35_4b/vida/manifest.json) y [`compressed_qwen35_4b/rtn/manifest.json`](compressed_qwen35_4b/rtn/manifest.json))*

| Componente de `Qwen/Qwen3.5-4B` | Parámetros | Original `BF16` | **VIDA-Turing** | **RTN control (`g=64`)** |
|---|---:|---:|---:|---:|
| Códigos `INT3` empaquetados (texto) | — | — | `1,575,321,600 B` (`1502.3 MiB`) | `1,575,321,600 B` (`1502.3 MiB`) |
| Bitmap adaptativo `AskLargest` 1-bit | — | — | `65,638,400 B` (`62.6 MiB`) | `0 B` |
| Escalas `FP16` (`lo`+`hi` vs `g=64`) | — | — | `32,819,200 B` (`31.3 MiB`) | `131,276,800 B` (`125.2 MiB`) |
| Adaptador residual bajo rango `FP16` (`U,V`) | — | — | `14,778,368 B` (`14.1 MiB`) | `0 B` |
| Tensores no cuantizados (`norm`, `conv1d`, `A_log`, `dt_bias`, `in_proj_a/b`) | — | — | `9,790,464 B` (`9.3 MiB`) | `9,790,464 B` (`9.3 MiB`) |
| **Total Backbone Texto (`language_model`)** | **`4,205,751,296`** | **`7.8338 GiB`** | **`1.5817 GiB` (`3.2305 bpw`)** | **`1.5985 GiB` (`3.2648 bpw`)** |
| Torre de Visión (`model.visual.*`) | `333,514,240` | `0.6212 GiB` | `0.1268 GiB` (`129.8 MiB`) | *(no evaluada en inferencia texto)* |
| **Total Texto + Visión** | **`4,539,265,536`** | **`8.4550 GiB`** | **`1.7085 GiB` (`3.2331 bpw`)** | — |
| Cabeza auxiliar `mtp.*` (omitida en inferencia causal) | `120,599,552` | `0.2246 GiB` | *(opcional; ~`46 MiB` a `3.23 bpw`)* | — |
| **Total Checkpoint HF (`4.66B`)** | **`4,659,865,088`** | **`8.6797 GiB`** | **`1.7085 GiB`** *(~`1.75 GiB` c/MTP)* | — |

> **Nota sobre RAM en compresión:** los tensores se procesaron uno a uno desde `safe_open` en streaming, manteniendo el pico de VRAM en **`612.37 MiB`** (VIDA) y **`409.64 MiB`** (RTN) bajo el tope `0.18`. El contador `RSS` de Windows (`4709–4932 MiB`) incluyó páginas limpias de archivo mapeado (`mmap`) de los `.safetensors` de `8.68 GiB` retenidas por la caché del sistema operativo, no asignaciones de heap activas simultáneas.

---

## 4. Benchmarks de fidelidad e inferencia real

### 4.1 Comparativa capa a capa en `Qwen/Qwen3.5-4B` (VIDA usa menos bytes que RTN `g=64`)
*(Fuente: [`artifacts/qwen35_layer_comparison.json`](artifacts/qwen35_layer_comparison.json) — Medido en GPU)*

| Capa real de `Qwen/Qwen3.5-4B` | Forma | VIDA `bpw` (`r`) | RTN `g=64` `bpw` | MSE func. VIDA | MSE func. RTN `g=64` | Ganancia vs RTN64 | Ganancia vs RTN128 | Coseno VIDA vs RTN64 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `L0.linear_attn.in_proj_qkv` | `8192×2560` | **3.2203** (`r=4`) | 3.2500 | `0.01546` | `0.02318` | **1.499×** | **1.865×** | **0.9828** vs 0.9753 |
| `L0.linear_attn.out_proj` | `2560×4096` | **3.2281** (`r=4`) | 3.2500 | `0.02001` | `0.03089` | **1.544×** | **1.876×** | **0.9829** vs 0.9748 |
| `L0.mlp.gate_proj` | `9216×2560` | **3.2194** (`r=4`) | 3.2500 | `0.00651` | `0.00982` | **1.508×** | **1.806×** | **0.9842** vs 0.9772 |
| `L0.mlp.down_proj` | `2560×9216` | **3.2194** (`r=4`) | 3.2500 | `0.02039` | `0.03199` | **1.569×** | **1.899×** | **0.9847** vs 0.9769 |
| `L3.self_attn.q_proj` | `8192×2560` | **3.2203** (`r=4`) | 3.2500 | `0.01837` | `0.02737` | **1.490×** | **1.788×** | **0.9840** vs 0.9772 |
| `L3.self_attn.o_proj` | `2560×4096` | **3.2281** (`r=4`) | 3.2500 | `0.01927` | `0.03047` | **1.581×** | **1.917×** | **0.9839** vs 0.9758 |
| `L31.mlp.up_proj` | `9216×2560` | **3.2194** (`r=4`) | 3.2500 | `0.00957` | `0.01401` | **1.464×** | **1.762×** | **0.9838** vs 0.9773 |

### 4.2 Inferencia end-to-end de las 32 capas completas + `lm_head` de `Qwen/Qwen3.5-4B` en GTX 1650
*(Fuentes: [`artifacts/qwen35_eval_resident.json`](artifacts/qwen35_eval_resident.json) y [`artifacts/qwen35_eval_streaming.json`](artifacts/qwen35_eval_streaming.json) — 4 prompts técnicos EN/ES, 93 tokens — Medido en GPU)*

#### Fidelidad frente a la referencia exacta `BF16`/`FP16` (32 capas completas)
| Modelo evaluado (mismos 4 prompts) | Presupuesto texto | Perplejidad ↓ | Mean NLL ↓ | Divergencia KL ↓ | Logit MSE ↓ | Logit Cosine ↑ | Top-1 Match ↑ | Top-1 en Top-5 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Referencia `BF16/FP16`** (streamed) | `7.8338 GiB` (`16.00 bpw`) | `39.3609` | `3.67277` | `0.00000` | `0.00000` | `1.000000` | `100.0 %` | `100.0 %` |
| **VIDA-Turing** (`.cubin` `sm_75`) | **`1.5817 GiB` (`3.2305 bpw`)** | **`85.6289`** | **`4.45002`** | **`1.05951`** | **`2.06053`** | **`0.802933`** | **`75.0 %`** | **`75.0 %`** |
| **RTN control (`INT3 g=64`)** | `1.5985 GiB` (`3.2648 bpw`) | `174.6203` | `5.16261` | `1.75947` | `3.02558` | `0.746689` | `25.0 %` | `50.0 %` |

#### Rendimiento, VRAM y potencia medidos en ambos modos de ejecución (GTX 1650 `sm_75`)
| Modo de ejecución (VIDA-Turing `3.2305 bpw`) | Estado de VRAM libre | Latencia media/capa (4 prompts) | Prefill 28 tok (`ms`) | Decode (`ms/tok`) | **Throughput decode** | VRAM pico PyTorch | VRAM total `nvidia-smi` | Potencia / Temp |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`streaming_guarded`** (tope `0.18` `<= 730 MiB`) | `1071–1365 MiB` *(o forzado)* | `200.78–249.97 ms` (`H2D 8.64 ms`) | `2054.81 ms` | `1199.05 ms` | **`0.834 tok/s`** | **`238.13–264.95 MiB`** | `307 MiB / 4096 MiB` | `23.1 W` / `63 °C` |
| **`resident_full`** (100 % en VRAM, 0 H2D) | `3798 MiB` (`>= 2800 MiB`) | `217.27 ms` (`H2D 0.0 ms`) | `1181.19 ms` | **`210.55 ms`** | **`4.7494 tok/s`** | **`1823.05 MiB`** | **`2198 MiB / 4096 MiB`** | `21.6 W` / `63 °C` |
| *Referencia RTN residente (`3.2648 bpw`)* | `3798 MiB` | `531.45 ms` | — | — | *(2.45× más lento en eval)* | `1840.86 MiB` | `1725 MiB` *(sin lm_head residente)* | `22.5 W` / `66 °C` |
| *Referencia BF16 capa a capa (disco)* | `3798 MiB` | `17,647.33 ms` | — | — | *(imposible residente en 4 GiB)* | `248.83 MiB` | `262 MiB` | `15.4 W` / `60 °C` |

- **Muestra real generada en `resident_full` y `streaming_guarded` (salida bit-a-bit idéntica en los primeros 12 tokens):**  
  > `Explain briefly why Turing sm_75 supports INT8 dp4a and FP16 but lacks native BF16 tensor cores.\n\n<think>\n\n</think>\n\nThe request you provided contains a mix of technical terms (Turing, INT8, FP1`

### 4.3 Validación sobre capas reales de `Qwen/Qwen4-35B-A3B` vía HTTP `Range` (sin descargar `105.84 GiB`)
*(Fuente: [`artifacts/qwen4_35b_range_results.json`](artifacts/qwen4_35b_range_results.json) — Descargados exactamente **`130.00 MiB` (`0.1199 %` del modelo)** — Medido en GPU y CPU AVX2)*

| Tensor real de `Qwen/Qwen4-35B-A3B` | Forma muestreada | VIDA `bpw` | RTN `g=64` `bpw` | Ganancia MSE func. | Coseno VIDA vs RTN | Latencia `.cubin` `B=1` GPU | Dequant CPU AVX2 |
|---|---|---:|---:|---:|---:|---:|---:|
| `L0.linear_attn.in_proj_qkv` | `8192×2048` | **3.2266** (`r=4`) | 3.2500 | **1.652×** | **0.9725** vs 0.9577 | **`0.572 ms`** | `65.91 ms` |
| `L0.linear_attn.out_proj` | `2048×4096` | **3.2344** (`r=4`) | 3.2500 | **1.409×** | **0.9633** vs 0.9521 | **`0.346 ms`** | `22.78 ms` |
| `L0.mlp.shared_expert.gate_proj` | `512×2048` | **3.1875** (`r=0`) | 3.2500 | **1.243×** | **0.9452** vs 0.9359 | **`0.173 ms`** | `4.17 ms` |
| `L3.self_attn.q_proj` | `8192×2048` | **3.2266** (`r=4`) | 3.2500 | **1.616×** | **0.9759** vs 0.9635 | **`0.545 ms`** | `41.40 ms` |
| `L0.mlp.experts.gate_up_proj` (8 exp.) | `8×1024×2048` | **3.2266** (`r=4`) | 3.2500 | **1.597×** | **0.9821** vs 0.9728 | **`0.583 ms`** | `66.01 ms` |
| `L0.mlp.experts.down_proj` (8 exp.) | `8×2048×512` | **3.1875** (`r=0`) | 3.2500 | **1.479×** | **0.9822** vs 0.9749 | **`0.322 ms`** | `24.49 ms` |

### 4.4 Contraste adicional a `3.5000 bpw` exactos (activaciones con outliers LLM + `Nemotron-3.5-8B`)
*(Fuente: [`artifacts/real_models_sm75_steroids.json`](artifacts/real_models_sm75_steroids.json) — `2048×2048` reales BF16, `1,835,008 B` exactos en todos los métodos)*

| Modelo abierto (capa real `2048×2048`) | Reducción MSE `R` VIDA `g64` vs RTN `g32` | Reducción MSE `R` VIDA+`rank8` vs RTN | Latencia `.cubin` `B=1` vs FP16 denso | Speedup en GTX 1650 |
|---|---:|---:|---:|---:|
| `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16` (`down_proj`) | **+34.52 %** | **+30.83 %** | `0.1303 ms` (`0.1816 ms` c/res) vs `0.3723 ms` | **2.86×** (**2.05×** c/res) |
| `Qwen/Qwen4-35B-A3B` (`linear_attn.in_proj_qkv`) | **+47.75 %** | **+42.02 %** | `0.1486 ms` (`0.1684 ms` c/res) vs `0.3825 ms` | **2.57×** (**2.27×** c/res) |
| `Qwen/Qwen3.5-4B` (`mlp.down_proj`) | **+35.30 %** | **+29.57 %** | `0.1335 ms` (`0.1569 ms` c/res) vs `0.3718 ms` | **2.78×** (**2.37×** c/res) |

---

## 5. Separación estricta de evidencia y límites reales de Turing `sm_75`

- **Medido en GPU (`GTX 1650 sm_75`):** todos los micro-benchmarks `FP32`/`FP16`/`BF16`/`INT8`, PCIe H2D, compilación y ejecución en vivo de los 4 kernels `.cubin`, compresión íntegra de `Qwen/Qwen3.5-4B`, validación HTTP `Range` de `Qwen/Qwen4-35B-A3B`, e inferencia end-to-end de 32 capas en **ambos** modos (`streaming_guarded <= 730 MiB` y `resident_full 100 % VRAM`).
- **Medido en CPU (`i5-9300H`):** empaquetado/desempaquetado `native/vida_pack_avx2.dll` (`3.47 GB/s`) y verificación de paridad ABI `0.0`.
- **Pendiente / fuera de alcance actual:**
  1. **Sin `nvcc`/`ncu`/`nsys` del sistema:** no se realizó perfilado SASS/Nsight a nivel de ciclo (`cuobjdump` ausente); sí se auditó PTX y `ptxas -v` (0 spills).
  2. **Cuello de botella restante en `4.75 tokens/s` residente:** las 24 capas `linear_attention` (`GatedDeltaNet`) corren el fallback de PyTorch para `causal_conv1d_update` y `fused_recurrent_gated_delta_rule` porque `causal-conv1d` y `flash-linear-attention` no están compilados en Windows `sm_75`. Fusionar `GatedDeltaNet` en CUDA elevaría el ritmo residente de `~4.75 tok/s` hacia el techo de ancho de banda GDDR5 (`~15–25 tok/s` teóricos para `1.58 GiB` a `128 GB/s`, estimación no medida todavía).
  3. **Brecha de fidelidad real (`ppl 85.63 vs 39.36`):** cuantizar a `3.19 bpw` sin LoRA la tabla `embed_tokens`/`lm_head` (`248,320` clases) y comprimir `GatedDeltaNet` sin calibración Hessian/activaciones introduce degradación real medible. Elevar únicamente `embed_tokens`/`lm_head` a `INT4` (`+64 MiB` → `1.64 GiB` totales) y aplicar calibración `act_norm2` en todas las capas es el camino directo para reducir la KL por debajo de `0.3`.

---

## 6. Inventario de entregables y comandos para reproducir todo

### Archivos producidos en `D:\antigravity-trabajo\nvidia-1650-vida-steroids-20261217`
- [`gpu_guard.py`](gpu_guard.py) — Guardia `vigilancia_gpu` (`nvidia-smi`, tope `0.18` si `< 2800 MiB`, conmutación automática a `resident_full`).
- [`vida_turing_1650.py`](vida_turing_1650.py) — Motor completo VIDA-Turing (compresión capa a capa, runtime `.cubin` + PyTorch, inferencia streaming/residente, comparativa RTN y referencia BF16).
- [`qwen4_range_audit.py`](qwen4_range_audit.py) — Extractor HTTP `Range` y benchmark justo `Qwen/Qwen4-35B-A3B`.
- [`bench_sm75_and_audit.py`](bench_sm75_and_audit.py) — Auditoría `sm_75`, C/AVX2, PCIe y metadatos HF.
- [`kernels/vida_turing_sm75.cu`](kernels/vida_turing_sm75.cu) + [`kernels/vida_turing_sm75.ptx`](kernels/vida_turing_sm75.ptx) + [`kernels/vida_turing_sm75.cubin`](kernels/vida_turing_sm75.cubin) + [`kernels/build_cuda.ps1`](kernels/build_cuda.ps1) + [`kernels/test_tiled_dp4a_sm75.py`](kernels/test_tiled_dp4a_sm75.py).
- [`native/vida_pack_avx2.c`](native/vida_pack_avx2.c) + [`native/vida_pack_avx2.dll`](native/vida_pack_avx2.dll).
- `compressed_qwen35_4b/vida/` (`1.5817 GiB` texto + `129.8 MiB` visión) y `compressed_qwen35_4b/rtn/` (`1.5985 GiB` texto).
- `artifacts/`: `audit_sm75_and_models.json`, `sm75_native_cubin_bench.json`, `sm75_all4_kernels_bench.json`, `real_models_sm75_steroids.json`, `qwen35_layer_comparison.json`, `qwen4_35b_range_results.json`, `qwen35_eval_resident.json`, `qwen35_eval_streaming.json`.

### Comandos de reproducción (PowerShell en `D:\antigravity-trabajo\nvidia-1650-vida-steroids-20261217`)
```powershell
$base = "D:\antigravity-trabajo\nvidia-1650-vida-steroids-20261217"
Set-Location $base
$env:HF_HOME = "$base\.cache\hf"; $env:TMP = "$base\.tmp"; $env:TEMP = "$base\.tmp"

# 1. Compilar modulo C/AVX2 con Clang
& "D:\Herramientas\llvm-mingw\llvm-mingw-20261117-ucrt-x86_64\bin\clang.exe" `
  -O3 -mavx2 -mfma -std=c11 -Wall -Wextra -shared `
  -o "$base\native\vida_pack_avx2.dll" "$base\native\vida_pack_avx2.c"

# 2. Compilar kernels CUDA sm_75 a PTX + CUBIN (via NVRTC+ptxas del .venv) y probar los 4 kernels
& "$base\.venv\Scripts\python.exe" -u "$base\kernels\test_tiled_dp4a_sm75.py"

# 3. Verificar paridad ABI bit-a-bit (Clang AVX2 <-> PyTorch GPU <-> CUBIN sm_75)
& "$base\.venv\Scripts\python.exe" -u "$base\vida_turing_1650.py" verify-abi

# 4. Auditoria sm_75 + microbenchmarks FP32/FP16/BF16/INT8/PCIe
& "$base\.venv\Scripts\python.exe" -u "$base\bench_sm75_and_audit.py"

# 5. Comparativa justa capa a capa en Qwen3.5-4B y HTTP Range en Qwen4-35B-A3B
& "$base\.venv\Scripts\python.exe" -u "$base\vida_turing_1650.py" bench-layers
& "$base\.venv\Scripts\python.exe" -u "$base\qwen4_range_audit.py"

# 6. Comprimir Qwen/Qwen3.5-4B completo (VIDA-Turing + control RTN)
& "$base\.venv\Scripts\python.exe" -u "$base\vida_turing_1650.py" compress-qwen35 --target-bpw 3.25 --resume

# 7. Evaluacion end-to-end 32 capas (automaticamente resident_full si >=2800 MiB libres, o forzar streaming <=730 MiB)
& "$base\.venv\Scripts\python.exe" -u "$base\vida_turing_1650.py" eval-qwen35 --max-new-tokens 24
& "$base\.venv\Scripts\python.exe" -u "$base\vida_turing_1650.py" eval-qwen35 --force-streaming --max-new-tokens 12

# 8. Motor VIDA-Turing v2 (6 kernels fusionados sm_75 + embed/lm_head INT4 4.25 bpw)
& "$base\.venv\Scripts\python.exe" -u "$base\kernels\test_v2_sm75.py"
& "$base\.venv\Scripts\python.exe" -u "$base\vida_turing_v2.py" compress-embed-int4
& "$base\.venv\Scripts\python.exe" -u "$base\vida_turing_v2.py" verify-parity
& "$base\.venv\Scripts\python.exe" -u "$base\vida_turing_v2.py" eval-v2 --max-new-tokens 32
& "$base\.venv\Scripts\python.exe" -u "$base\bench_v2_vs_v1_sm75.py"
```

---

## 7. Actualización VIDA-Turing v2: 6 Kernels CUDA `sm_75` Fusionados + `embed/lm_head` en `INT4` (`4.25 bpw`)

*(Fuentes medidas en GTX 1650: [`kernels/vida_turing_v2_sm75.cu`](kernels/vida_turing_v2_sm75.cu), [`artifacts/sm75_v2_kernels_bench.json`](artifacts/sm75_v2_kernels_bench.json), [`artifacts/qwen35_embed_int4_summary.json`](artifacts/qwen35_embed_int4_summary.json), [`artifacts/qwen35_v2_layer_parity.json`](artifacts/qwen35_v2_layer_parity.json), [`artifacts/qwen35_v2_eval_streaming_guarded_int4embed.json`](artifacts/qwen35_v2_eval_streaming_guarded_int4embed.json), [`artifacts/qwen35_v2_vs_v1_layer_speed.json`](artifacts/qwen35_v2_vs_v1_layer_speed.json))*

### 7.1 Kernels CUDA v2 compilados a `.cubin` (`sm_75`, `0 bytes stack frame`, `0 spills`)

| Kernel v2 (`kernels/vida_turing_v2_sm75.cu`) | Regs | Spills | Latencia medida en GTX 1650 | Referencia medida | Aceleración | Error numérico |
|---|---:|---:|---:|---|---:|---:|
| `vida_gemv_v2_sm75` (`2560×9216`, `B=1`) | 58 | **0** | **`0.1513 ms`** (`62.11 GB/s`) | v1 `.cubin` `0.8409 ms` / FP16 `2.3289 ms` | **5.56× vs v1 · 15.39× vs FP16** | `rel_l2 = 0.000201` |
| `vida_int4_gemv_v2_sm75` (`lm_head 248320×2560`) | 46 | **0** | **`3.0946 ms`** (**`109.13 GB/s`**) | **85.3 % del techo GDDR5 (`128 GB/s`)** | **10.89× vs v1 INT3** *(carga compartida)* | `rel_l2 = 0.000211` |
| `qwen35_rmsnorm_sm75` (`H=2560`) | 13 | **0** | **`0.00814 ms`** (`0.521 ms` en 64×) | PyTorch `0.42291 ms` | **51.94×** | `max_abs = 0.000000` |
| `qwen35_conv1d_silu_update_sm75` (`C=8192, k=4`) | 26 | **0** | **`0.00795 ms`** | PyTorch `0.29894 ms` | **37.60×** | `max_abs = 0.000488` (`state exact`) |
| `qwen35_gated_delta_norm_decode_sm75` (`32×128×128`) | 29 | **0** | **`0.06235 ms`** (`1.496 ms` en 24×) | PyTorch `53.702 ms` en 24× | **35.89×** | `out = 0.000471`, `S = 0.000097` |
| `qwen35_silu_mul_sm75` (`N=9216`) | 14 | **0** | Fusionado en MLP decode | Reemplaza `silu + mul` | — | Acumulación FP32 |

### 7.2 Paridad de capas reales y ganancia de velocidad real v2 vs v1 (GTX 1650 bajo tope `0.18`)
- **Paridad end-to-end (prefill 8 tokens + 5 pasos decode contra referencia PyTorch v1):**
  - `layer_00_linear_attention` (`GatedDeltaNet`): `prefill_rel_l2 = 0.000035`, `max_decode_rel_l2 = 0.000802` (`parity_ok = True`).
  - `layer_03_full_attention` (`SDPA`): `prefill_rel_l2 = 0.000049`, `max_decode_rel_l2 = 0.000579` (`parity_ok = True`).
- **Benchmark directo capa real + `lm_head` completo (`bench_v2_vs_v1_sm75.py`, medido bajo carga externa compartida de `50.0 W`):**
  - `layer_00_linear_attention`: **`2.2986 ms`** (v2) vs `11.5443 ms` (v1) → **`5.022×` más rápido** (`2×RMSNorm = 0.0121 ms`, `linear_attn = 1.3606 ms`, `MLP = 0.9584 ms`).
  - `layer_03_full_attention`: **`2.8631 ms`** (v2 c/LoRA; `1.8388 ms` sin LoRA) vs `3.7352 ms` (v1) → **`1.305×` más rápido**.
  - `lm_head` real `[248320, 2560]`: **`3.3803 ms`** (`99.91 GB/s`, `INT4 322.07 MiB`) vs `36.80 ms` (`6.88 GB/s`, `INT3 241.55 MiB`) → **`10.886×` más rápido con mayor precisión**.
  - **Suma medida `24×L0 + 8×L3 + lm_head` (bajo carga compartida 50 W):** **`81.45 ms`** (`12.28 tok/s`) frente a `343.74 ms` (`2.91 tok/s`) en v1 → **`4.22×` de aceleración neta medida en vivo**. *(Nota honesta: la corrida residente 100 % VRAM de las 32 capas completas quedó a la espera de que el proceso externo libere `>= 2800 MiB`; el comando de 1 línea `vida_turing_v2.py eval-v2 --max-new-tokens 32` conmuta automáticamente a `resident_full` en cuanto haya VRAM libre.)*

### 7.3 Impacto medido de subir `embed_tokens`/`lm_head` a `INT4` (`4.25 bpw`, `+80.52 MiB` → `1.6603 GiB`)
Evaluado sobre las 32 capas completas de `Qwen/Qwen3.5-4B` contra la referencia `BF16` cacheada (idénticos 4 prompts / 93 tokens, `streaming_guarded <= 730 MiB`, pico PyTorch `360.89 MiB`):
- **Perplejidad:** `84.4107` (v2 `INT4 embed`) vs `85.6289` (v1 `INT3 embed`) vs `174.6203` (`RTN`) vs `39.3609` (`BF16`).
- **Logit MSE:** **`1.85575`** (v2) vs `2.06053` (v1) → **`−9.9 %` menos error cuadrático en logits**.
- **Logit Cosine:** **`0.820831`** (v2) vs `0.802933` (v1) → **`+0.0179`**.
- **KL / Top-1:** `KL = 1.0514` (vs `1.0595`), `Top-1 = 75.0 %` (3/4).
- **Diagnóstico honesto:** elevar únicamente `embed_tokens`/`lm_head` a `INT4` mejoró MSE de logits (`-9.9 %`) y calidad de arranque textual, pero demostró que la mayor parte de la brecha de perplejidad (`84.41 vs 39.36`) reside **dentro de las 32 capas ocultas** cuantizadas sin rotación ni calibración.

---

## 8. Auditoría Ciega Protocolo Fé (`fe_bose_hadamard`) con `Gemini 4 Carbon (High)` · Pieza Lego para v3

*(Cadena de custodia SHA-256 completa en [`fe_bose_hadamard/lado-orquestador/VEREDICTO-bose-hadamard.md`](fe_bose_hadamard/lado-orquestador/VEREDICTO-bose-hadamard.md) y entrega íntegra del agente ciego en [`fe_bose_hadamard/caja-01/RESULTADO.md`](fe_bose_hadamard/caja-01/RESULTADO.md); sobre sellado sin abrir `sobre-caja-01-20261217-1129.zip`, `SHA-256: 3cf9392d...`)*

Se sometió a prueba ciega (5 matrices reales `1024×2048` de `Qwen/Qwen3.5-4B` en CPU aislada, `<= 3.2500 bpw` estrictos contando cada bit real) la hipótesis inspirada en medida de Bose / mezcla gaussiana de escalas + rotación ortogonal Walsh-Hadamard `H_256`:

| Método evaluado en `caja-01` (5 matrices `M0..M4`) | `bpw` exacto | `GM(weight_rel_l2)` | `GM(func_mse_mean)` | Ganancia vs `RTN g=64` | Ganancia vs `VIDA v1` |
|---|---:|---:|---:|---:|---:|
| `A_RTN_g64` (control sin rotación) | `3.2500` | `0.2245` | `0.050679` | `1.0000×` | `0.6761×` |
| `B_VIDA_2lvl` (control VIDA v1 sin rotación) | `3.1875` | `0.1845` | `0.034264` | `1.4791×` | `1.0000×` |
| `C1_H256_RTN_g64` (`H_256` + RTN) | `3.2500` | `0.2152` | `0.046625` | `1.0869×` | `0.7349×` |
| `C2_H256_VIDA_2lvl` (`H_256` + VIDA v1) | `3.1875` | `0.1784` | `0.031997` | `1.5839×` | `1.0709×` |
| `D1_H256_VIDA_LloydMaxGauss` (`+16 B` LUT global) | `3.1876` | `0.1706` | `0.029432` | `1.7219×` | `1.1642×` |
| `D2_H256_VIDA_BoseGSM` (cola pesada $\kappa=8.57$) | `3.1876` | `0.1793` | `0.032457` | `1.5614×` *(peor que `C2`)* | `1.0557×` |
| `E1_H256_BoseHarmonic_2x8_Unif` (escalera `1/m`) | `3.1563` | `0.1935` | `0.037851` | `1.3389×` *(peor que `B`)* | `0.9052×` |
| **`E2b_H256_Geo4_1x16_CB`** *(fila única `1×256`, 4 escalas, LUT)* | **`3.2036`** | **`0.1505`** | **`0.022603`** | **`2.2421×`** | **`1.5159×`** |
| **`E3b_H256_Compact4_1x8_CB`** *(fila única `1×256`, MCKP, LUT)* | **`3.2463`** | **`0.1471`** | **`0.021764`** | **`2.3285×`** | **`1.5743×`** |

- **Veredicto honesto:** la predicción del orquestador marcó `2 CUMPLE` (`P2`, `P3`) y `3 FALLA` (`P1`, `P4`, `P5`). La densidad pesada literal `Bose_GSM` y la escalera armónica `1/m` **perdieron** frente a VIDA estándar y quedan descartadas; en cambio, el fallo positivo de `P4` reveló la pieza Lego real para **VIDA-Turing v3**: **`FWHT_256` (`1.212 µs` en C `clang -O3`, `0.27 %` de GEMV) + desacoplar parejas de filas (`2×256` → `1×256`) + 4 escalas geométricas (`E2b`, `3.2036 bpw`) + tabla `LloydMax_Gauss` de 16 B**, logrando **`1.52×–1.58×` menos MSE funcional que VIDA v1** (`2.24×–2.34×` menos que `RTN g=64`, **`16.65 dB` SQNR** a `3.246 bpw`).

---

## 9. VIDA-Turing v3 (`E2b` + `FWHT_256` + `SHFL.IDX` LUT en CUDA `sm_75`): Cierre de brecha de perplejidad

*(Fuentes medidas en vivo en GTX 1650: [`kernels/vida_turing_v3_sm75.cu`](kernels/vida_turing_v3_sm75.cu), [`vida_turing_v3.py`](vida_turing_v3.py), [`artifacts/sm75_v3_e2b_kernels_bench.json`](artifacts/sm75_v3_e2b_kernels_bench.json), [`artifacts/qwen35_v3_layer_comparison.json`](artifacts/qwen35_v3_layer_comparison.json), [`artifacts/qwen35_v3_layer_parity.json`](artifacts/qwen35_v3_layer_parity.json), [`artifacts/qwen35_v3_eval_streaming_guarded.json`](artifacts/qwen35_v3_eval_streaming_guarded.json), [`artifacts/qwen35_v3_layer_speed.json`](artifacts/qwen35_v3_layer_speed.json))*

### 9.1 Kernels CUDA v3 (`sm_75`, `0` spills, `0` barreras) y truco `SHFL.IDX`
- `fwht_256_sm75` (`22` regs, `0 B` shared mem): **`0.0035–0.0103 ms`** (`rel_l2 = 0.000208` vs `H_256` FP64, roundtrip in-place `0.000200`).
- `vida_e2b_gemv_v3_sm75` (`60` regs, `0 B` shared mem): al sustituir la decodificación aritmética por un LUT de 1 ciclo en registros del warp (`__shfl_sync(0xFFFFFFFFu, my_lut, q3, 8)`), la latencia en `2560×9216` cayó **4.23×** (`0.7126 ms` → **`0.1686 ms`**, **`15.76×` más rápido que FP16 denso** `2.6579 ms`, `rel_l2 = 0.000261`).
- `vida_e2b_unpack_to_half_sm75` (`24` regs): **`0.5295 ms`** (`rel_l2 = 0.000266`).

### 9.2 Contraste completo de las 32 capas de `Qwen/Qwen3.5-4B` (v3 vs v2 vs v1 vs RTN vs BF16)

| Motor evaluado (32 capas completas, 4 prompts / 93 tokens) | Tamaño texto (`bpw`) | **Perplejidad ↓** | **KL vs BF16 ↓** | **Logit MSE ↓** | **Logit Cosine ↑** | **Top-1 ↑** | **Top-1 en Top-5 ↑** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Referencia `BF16/FP16`** | `7.8338 GiB` (`16.00`) | `39.3609` | `0.00000` | `0.00000` | `1.000000` | `100.0 %` | `100.0 %` |
| **RTN Control (`g=64`)** | `1.5985 GiB` (`3.2648`) | `174.6203` | `1.75947` | `3.02558` | `0.746689` | `25.0 %` | `50.0 %` |
| **VIDA-Turing v1** (`2×256` + LoRA-4) | `1.5817 GiB` (`3.2305`) | `85.6289` | `1.05951` | `2.06053` | `0.802933` | `75.0 %` | `75.0 %` |
| **VIDA-Turing v2** (6 kernels + `INT4` emb) | `1.6603 GiB` (`3.3911`) | `84.4107` | `1.05140` | `1.85575` | `0.820831` | `75.0 %` | `75.0 %` |
| **VIDA-Turing v3 (`E2b` + `FWHT_256` + `INT4` emb)** | **`1.6531 GiB` (`3.3763`, `3.2207` capas)** | **`49.2071`** | **`0.33510`** | **`0.68955`** | **`0.932850`** | **`75.0 %`** | **`100.0 %`** |

- **Salto real medido sin calibración ni datos de entrenamiento (zero-shot):** `ppl` cayó de `85.63` → **`49.21`** (**3.55× mejor que RTN**, cerrando el **76 %** de la brecha hacia `BF16`), la divergencia KL cayó **3.16×** (`1.0595 → 0.3351`, **5.25× mejor que RTN**), el MSE de logits cayó **2.99×** (`2.0605 → 0.6896`), el coseno saltó a **`0.9329`** y el acuerdo `Top-1 en Top-5` alcanzó **`100.0 %` (4/4)**.
- **Velocidad real medida en GTX 1650 (bajo convivencia con proceso externo que reservó ~2.64 GiB):**
  - En `streaming_guarded` (`<= 730 MiB` VRAM, 32 capas transmitidas por PCIe cada token): **`2.199 tok/s` media (`2.259 tok/s` mediana, `442.8 ms/tok`)** — **2.7× más rápido que v1 streaming (`0.834 tok/s`)**.
  - En benchmark directo de capas reales (`bench-speed-v3`): Layer 0 (`GatedDeltaNet` + MLP) midió **`0.9955 ms`** en ventana de baja contención (**11.6×** frente a v1 `11.544 ms`; `2.730 ms` durante ráfagas externas de `45 W`), con suma `24×L0 + 8×L3 + lm_head` de **`48.39 ms` (`20.67 tok/s`)** en baja contención (`96.37 ms` / `10.38 tok/s` bajo ráfaga `45 W`).
  - **Medición 100 % residente en VRAM (`resident_full`, 32 capas completas + `lm_head` INT4 en vivo vía `vida serve` `/v1/chat/completions`, [`artifacts/qwen35_v3_resident_live_api.json`](artifacts/qwen35_v3_resident_live_api.json)):** **`24.74 tokens/s` (`40.42 ms/token`)** — **5.21× más rápido que v1 residente (`4.75 tok/s`)**, ocupando **`1768.8 MiB`** PyTorch (`1905.5 MiB` pico, `2049 / 4096 MiB` totales `nvidia-smi`, `1887 MiB` aún libres) a **`40.57 W` / `63 °C`**.

---

## 10. VIDA-Turing v0.4 / v0.4.1: Calibración a `0` Bytes Extra (`Rotated-GPTQ + Schur-Hessian CD + INT4 head`), Motor Genérico HF y Compilador Multi-Arquitectura (`sm_75/86/89/90`)

*(Fuentes auditadas independientemente: [`vida_v4_calibrate.py`](vida_v4_calibrate.py), [`vida_v41_calibrate.py`](vida_v41_calibrate.py), [`vida_v41_corpus.py`](vida_v41_corpus.py), [`vida_compiler.py`](vida_compiler.py), [`vida_hf_adapter.py`](vida_hf_adapter.py), [`tests/test_vida_hf_adapter.py`](tests/test_vida_hf_adapter.py), [`audit_vida_v04.py`](audit_vida_v04.py), [`artifacts/qwen35_v4_cal_ablation.json`](artifacts/qwen35_v4_cal_ablation.json), [`artifacts/qwen35_v41_ablation.json`](artifacts/qwen35_v41_ablation.json), [`artifacts/vida_v04_audit.json`](artifacts/vida_v04_audit.json), [`artifacts/vida_v041_final_audit.json`](artifacts/vida_v041_final_audit.json), [`artifacts/vida_v4_multiarch_compile.json`](artifacts/vida_v4_multiarch_compile.json), [`artifacts/vida_v4_hf_adapter_verify.json`](artifacts/vida_v4_hf_adapter_verify.json))*

### 10.1 Paso 1 — Calibración por activaciones sobre `E2b + FWHT_256` sin agregar un solo byte en VRAM (`+0 B`)
- **Descubrimiento de ablación (`L0` + `L3`, corpus offline con `0` solapamientos de 4-gramas contra los prompts oficiales y los 16 pasajes *held-out*):**
  - La ponderación diagonal sola (`B_hrot_wls`) apenas movió L0 (`0.19182 → 0.19214`) porque `FWHT_256` ya ecualiza las varianzas diagonales dentro de cada bloque de 256.
  - En contraste, **Rotated-GPTQ** en el dominio `H_256` con regularización tipo Ledoit-Wolf (`v4.0`, `4,096` tokens, `damp=0.50`) redujo el error `val_rel_l2` de L0 en **`−56.9 %` (`5.39×` menos MSE)** y de L3 en **`−24.8 %` (`1.77×` menos MSE)**.
  - Al diagnosticar la atribución de error restante en `v4.0` (`71–87 %` en las 32 capas E2b y `7–26 %` en `lm_head` INT4 sin calibrar), **`v4.1`** expandió el corpus libre de fugas a **`16,384` tokens únicos** (`128×128`, `N > K=9216`), aplicó **amortiguamiento adaptativo** (`d_small=0.15`, `d_large=0.30`), **descenso coordinado exacto con Hessiano de Schur (`H_schur = B B^T`) + pulido WLS de `s1`**, propagación híbrida **`mix_0.5`**, y calibración `blk64_gptq` a `0` bytes extra sobre `embed_and_norm_int4_v4.pt` (`337,720,320 B` exactos).
- **Auditoría forense e integridad (`artifacts/vida_v041_final_audit.json`):**
  - Conteo independiente de los 64 archivos `.pt` (`vida_v4_cal_v2` vs `vida_v3`) + `embed_and_norm_int4_v4.pt`: **`1,774,961,776 B` (`1.6531 GiB`, `delta = 0 B`)**, **`0` NaNs, `0` Infs**, `224/224` tensores raw bit-a-bit idénticos, **`0` solapamientos de 4-gramas** con evaluación oficial y *held-out*.
  - Paridad con el mismo `vida_turing_v3_sm75.cubin` intacto: L0 `prefill=0.000423` / `max_decode=0.000602`; L3 `prefill=0.000806` / `max_decode=0.000818` (`< 5e-3`).

| Variante (`Qwen/Qwen3.5-4B`, 32 capas) | Bytes totales (`delta`) | **PPL Oficial ↓** *(BF16 `39.3609`)* | Brecha cerrada | **KL Oficial ↓** | **PPL Held-Out 16p ↓** *(BF16 `9.0068`)* | Brecha Held-Out | **Tok-PPL Held-Out ↓** *(BF16 `5.8366`)* | **Top-1 All-Pos (`N=1,756`) ↑** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `VIDA v3` (zero-shot) | `1,774,961,776 B` (`base`) | `49.2071` | `0.0 %` | `0.33510` | `11.4043` | `0.0 %` | `7.0857` | `84.85 %` |
| `VIDA v4.0` (`vida_v4_cal`, 4k tok) | `1,774,961,776 B` (`+0 B`) | `44.6767` | `46.0 %` | `0.16653` | `10.0888` | `54.9 %` | `6.4169` | `88.44 %` |
| **`VIDA v4.1` (`vida_v4_cal_v2` + `embed_int4_v4`)** | **`1,774,961,776 B` (`+0 B`)** | **`41.2134`** | **`81.19 %`** | **`0.07681`** (`4.36×`) | **`9.6968`** | **`71.22 %`** | **`6.1978`** (`71.08 %`) | **`90.89 %`** (`Top-1∈5: 99.66 %`) |

- **Velocidad residente en vivo (`resident_full`, 64 tokens greedy, GTX 1650):** **`26.865 tok/s` media (`37.22 ms/tok`) / `26.998 tok/s` mediana (`37.04 ms/tok`)** (`26.58 tok/s` en plantilla de chat), `1,708.88 MiB` pesos residentes (`2,051 MiB` `nvidia-smi`), `18.0–20.2 W`, `52–53 °C` — **`0 %` de sobrecarga en inferencia**.
- **Nota honesta:** en el *held-out* de 16 pasajes, `v4.1` supera a `v3` en **`15/16`** pasajes y a `v4.0` en **`13/16`** pasajes; `3/16` tuvieron pequeñas regresiones respecto a `v4.0` (`en_tech_1_fpga`, `math_phys_1_noether`, `code_py_2_rk4`) y `math_phys_1_noether` (`7.74` vs `7.43`) fue el único pasaje ligeramente por encima de `v3`.

### 10.2 Paso 2 — Compilador Multi-Arquitectura (`vida_compiler.py`) y Adaptador Genérico HuggingFace (`vida_hf_adapter.py`)
- **Compilación cross-OS y multi-GPU (`artifacts/vida_v4_multiarch_compile.json`):** carga condicional de driver (`nvcuda.dll` Windows / `libcuda.so.1` Linux), autodetección `sm_{major}{minor}`, caché en `kernels/cache/` y **`36/36` builds kernel×arquitectura con `0` spills** en `ptxas -O3 -v` para **Turing (`sm_75`), Ampere (`sm_86`), Ada (`sm_89`) y Hopper (`sm_90`)** (`vida_e2b_gemv_v3_sm75`: 60→56 regs; `vida_int4_gemv_v2_sm75`: 46→32 regs), más **fallback PTX JIT verificado en vivo en GTX 1650** (`b1_rel_l2 = 0.000363`).
- **Adaptador universal `AutoModelForCausalLM` (`artifacts/vida_v4_hf_adapter_verify.json`):**
  - `VidaLinearGeneric` soporta cualquier `K` (padding transparente `ceil(K/256)*256`), `bias`, `Rotated-GPTQ` (`−74.3 %` a `−81.8 %` MSE en GPU), `VidaInt4Embedding` + `FastInt4LmHead` compartiendo puntero CUDA exacto en embeddings atados (`Gemma2`), streaming multimodal `ForConditionalGeneration` (`Qwen3.5` `model.language_model.*` + `text_only=True`, `rel_l2 = 0.0`) y tensores MoE 3D (`VidaMoEExpertsGeneric`, `rel_l2 = 0.000360`).
  - Verificado en vivo en GTX 1650 (`forward()`, `generate()` con KV-cache y `save/load` `reload_rel_l2 = 0.0`) en **`LlamaForCausalLM`** (canónico e impar `384/640`), **`Qwen2ForCausalLM`**, **`Gemma2ForCausalLM`**, **`MistralForCausalLM`**, y pesos reales BF16 de **`Qwen/Qwen3.5-4B`** y **`Qwen/Qwen4-35B-A3B`** (`3.2031 bpw`, `par_B1 = 0.000281–0.000305`, `cos = 0.9855–0.9885`).
  - CLI nativo (`vida_cli.py`, `chat_vida_v3.py`, `vida_server.py`) actualizado con `--profile {auto,v4,v3}` (`auto` selecciona automáticamente **`v4.1`** con `vida_v4_cal_v2` + `embed_and_norm_int4_v4.pt`, preservando compatibilidad total con `v3`).



---

## 11. VIDA-Turing v0.4.2: `ANTIVIDA-B256` con Hessiano Real (`N >> K`), Dualidad Hadamard y Demostración Formal en Lean 4.36.0

*(Fuentes verificadas con cadena de custodia SHA-256: [`vida_turing_v4.py`](vida_turing_v4.py), [`lean/antivida_hadamard_duality.lean`](lean/antivida_hadamard_duality.lean), [`lean/README-LEAN.md`](lean/README-LEAN.md), [`artifacts/PREDICCION-VIDA-V4-ANTIVIDA-REAL.md`](artifacts/PREDICCION-VIDA-V4-ANTIVIDA-REAL.md) [`SHA-256: 3224e3295fc7cbc2bf6cfeadbf5bdabcb9a035b3ae72e77cdcf8c8a481ce043b`], [`artifacts/VEREDICTO-VIDA-V4-ANTIVIDA-REAL.md`](artifacts/VEREDICTO-VIDA-V4-ANTIVIDA-REAL.md), [`artifacts/qwen35_v4_phase1_real_act.json`](artifacts/qwen35_v4_phase1_real_act.json), [`artifacts/qwen35_v4_vs_v3_eval.json`](artifacts/qwen35_v4_vs_v3_eval.json), [`compressed_qwen35_4b/vida_v4/manifest.json`](compressed_qwen35_4b/vida_v4/manifest.json))*

### 11.1 Fase 1 — Contraste controlado en 7 capas reales de `Qwen/Qwen3.5-4B` sobre activaciones `BF16` *held-out* (`3.203125 bpw` exactos)
Sobre activaciones reales `BF16` completamente disjuntas (`cal_train = 3,072` tokens, `cal_val = 1,024` tokens, `cal_full = 4,096` tokens y evaluación sobre `layer_test = 1,024` tokens nuevos no vistos, error numérico de factorización Cholesky-Schur `4.77e-8`), se contrastaron a presupuesto exacto de **`3.203125 bpw`** (`0` bytes extra frente a `v3`) cuatro métodos en 7 capas reales (`L0`, `L3`, `L31`):
1. **`v3_zeroshot`**: `E2b + FWHT_256` sin activaciones.
2. **`aw_e2b`**: ponderación diagonal por `diag(H_rot)` sin retroalimentación regresiva → apenas **`+2.00 %`** (`+1.996 %`) de reducción geométrica de `MSE_Y` porque `FWHT_256` aplana la diagonal del Hessiano.
3. **`antivida_b256`**: inyección regresiva de anti-error por bloques Hadamard `256×256` (`Cholesky-H_rot^-1` con sobremuestreo **`16:1`**, `N = 4,096 >> 256`) → **`+54.91 %`** (`+54.911 %`) de reducción geométrica de `MSE_Y` frente a `v3`, **ganando en `7/7` capas** (hasta **`+93.95 %`** en `L0_linear_out_proj`) y confirmando la **Paradoja Dual de ANTIVIDA** (`MSE_W` sube `+15 %` a `+67 %` mientras `MSE_Y` baja `-13.85 %` a `-93.95 %`) en **`7/7` capas**.
4. **`antivida_full`**: inversión completa `K×K` (`+51.631 %` media geométrica, ganando a `AW-E2b` y cumpliendo la paradoja en `6/7` capas), que muestra por qué el bloque `256×256` es superior cuando `K = 9,216 > N = 4,096` (`L0_mlp_down_proj`: `-9.48 %` en `Full` subdeterminado frente a **`+13.85 %`** en `ANTIVIDA-B256` sobremuestreado `16:1`).

| Capa real (`3.203125 bpw` exactos) | Forma | `MSE_Y` `v3` | `MSE_Y` `AW-E2b` (`Δ%`) | **`MSE_Y` `ANTIVIDA-B256` (`Δ%`)** | `MSE_W_rot` `v3` → **`B256`** | Paradoja Dual (`B256`) |
|---|---|---:|---:|---:|---:|:---:|
| `L0_linear_in_proj_qkv` | `8192×2560` | `1.4633e-2` | `1.4499e-2` (`+0.92 %`) | **`9.9115e-3` (`+32.26 %`)** | `3.956e-6` → **`4.878e-6`** (`+23.3 %`) | **Sí** |
| `L0_linear_out_proj` | `2560×4096` | `5.6953e-5` | `5.6462e-5` (`+0.86 %`) | **`3.4443e-6` (`+93.95 %`)** | `3.344e-6` → **`4.732e-6`** (`+41.5 %`) | **Sí** |
| `L0_mlp_gate_proj` | `9216×2560` | `5.8541e-4` | `5.8232e-4` (`+0.53 %`) | **`4.8225e-4` (`+17.62 %`)** | `1.854e-6` → **`2.148e-6`** (`+15.9 %`) | **Sí** |
| `L0_mlp_down_proj` | `2560×9216` | `5.3238e-6` | `5.3265e-6` (`-0.05 %`) | **`4.5867e-6` (`+13.85 %`)** | `1.642e-6` → **`2.012e-6`** (`+22.6 %`) | **Sí** |
| `L3_full_attn_q_proj` | `8192×2560` | `2.5454e-2` | `2.3973e-2` (`+5.82 %`) | **`1.2310e-2` (`+51.64 %`)** | `5.092e-6` → **`6.005e-6`** (`+17.9 %`) | **Sí** |
| `L3_full_attn_o_proj` | `2560×4096` | `3.3667e-5` | `3.2305e-5` (`+4.04 %`) | **`1.2947e-5` (`+61.55 %`)** | `3.314e-6` → **`5.533e-6`** (`+67.0 %`) | **Sí** |
| `L31_mlp_up_proj` | `9216×2560` | `1.0035e-2` | `9.8640e-3` (`+1.71 %`) | **`7.0316e-3` (`+29.93 %`)** | `2.602e-6` → **`3.204e-6`** (`+23.1 %`) | **Sí** |
| **Media geométrica (`7` capas)** | — | *Base* | **`+2.00 %`** (`+1.996 %`) | **`+54.91 %`** (`+54.911 %`) | **`MSE_W` sube en `7/7`** | **`7 / 7`** |

### 11.2 Demostración formal verificada por máquina en Lean 4.36.0 (`lean/antivida_hadamard_duality.lean`)
Para fundamentar rigurosamente por qué la rotación Walsh-Hadamard vuelve ciega a la calibración diagonal y exige compensación regresiva fuera de la diagonal, se formalizaron en **Lean 4.36.0 puro** (sin `Mathlib`, aritmética entera exacta `Int`, `0` `sorry`/`axiom`/`native_decide`, verificada con `lean.exe` y `auditar_lean.py`) cuatro teoremas algebraicos y testigos concretos en [`lean/antivida_hadamard_duality.lean`](lean/antivida_hadamard_duality.lean):
1. **`hadamard_diagonal_flattening`** *(y `hadamard_diagonal_outlier_blindness`)*: para cualquier vector de varianzas `sigma2` y matriz de signos `(H k j)^2 = 1`, toda entrada diagonal rotada `(H^T diag(sigma2) H)_{j,j}` es idénticamente igual a la traza `\sum_k sigma2 k`, independiente de `j`.
2. **`hadamard_spike_to_offdiag`** *(y `hadamard_spike_offdiag_nonzero`)*: un canal *outlier* con exceso `delta` sobre fondo uniforme `s` transfiere el **100 %** de su anisotropía a las correlaciones fuera de la diagonal `delta * (H k0 i) * (H k0 j)` (`i != j`), con magnitud cuadrática exacta `delta^2 > 0`.
3. **`antivida_schur_optimal_cancellation`**: completación exacta de cuadrados `c * (a * d0^2 - 2 * b * d0 * u + c * u^2) = (a * c - b^2) * d0^2 + (c * u - b * d0)^2`, probando que el anti-error regresivo de Cholesky-Schur (`c * u = b * d0`) es el único minimizador global y reduce estrictamente el error funcional en `b^2 * d0^2 > 0`.
4. **`antivida_dual_paradox`** *(y `antivida_dual_paradox_unscaled`)*: bajo ese mismo anti-error óptimo (`b != 0, d0 != 0, c > 0`), el error cuadrático de pesos escalado sube estrictamente de `c^2 * d0^2` a `(c^2 + b^2) * d0^2` mientras el error funcional de salida disminuye estrictamente (`Q(u) < Q(0)`), acompañado de matrices concretas verificadas `H_4` y `H_8` (`hadamard4_is_scaled_hadamard`, `hadamard8_is_scaled_hadamard`, `antivida_concrete_dual_paradox_witness`).

### 11.3 Evaluación end-to-end de las 32 capas completas a `0` bytes extra y veredicto sellado (`4 / 4 CUMPLE`)
Comprimidas secuencialmente las 32 capas de `Qwen/Qwen3.5-4B` con propagación de activaciones reales (`N = 4,096` tokens, `ANTIVIDA-B256`, `damp_small = 0.04`, `damp_wide = 0.08`) en `compressed_qwen35_4b/vida_v4/`:
- **Presupuesto exacto idéntico a `v3`:** **`1,774,961,776` bytes** (`1.6531 GiB`, `3.3763 bpw` total texto / `3.2207 bpw` en las 32 capas = **`0` bytes extra**).
- **Mismo binario CUDA `sm_75` sin recompilar (`kernels/vida_turing_v3_sm75.cubin`, `0` spills):** paridad numérica `sm_75` aprobada (`L0`: `prefill_rel_l2 = 0.000455`, `max_decode_rel_l2 = 0.000579`; `L3`: `prefill_rel_l2 = 0.000790`, `max_decode_rel_l2 = 0.000846 < 5e-3`).
- **Velocidad 100 % residente en VRAM en la GTX 1650 (`4 GB`, `50 W` TGP):** **`26.37 tok/s` media (`26.371 tok/s`) / `26.50 tok/s` mediana (`26.497 tok/s`, `37.92 ms/tok` media, `37.74 ms/tok` mediana, `prefill = 555.56 ms`)**, a **`40.46 W`**, **`61 °C`**, con **`1,517 MiB` de VRAM libre** (`2,419 MiB` usados en `nvidia-smi`, `1,768.09 MiB` PyTorch allocated).
- **Cumplimiento íntegro (`4 / 4 CUMPLE`) de la predicción sellada `3224e329...` (`artifacts/VEREDICTO-VIDA-V4-ANTIVIDA-REAL.md`):**
  - **`TEST-A` (`4` prompts / `93` tokens):** Perplejidad `174.6203` (`RTN`) → `85.6289` (`v1`) → `84.4107` (`v2`) → `49.2071` (`v3`) → **`44.5155` (`ANTIVIDA-B256`)** vs `39.3609` (`BF16`), cerrando el **`96.2 %`** de la brecha total desde `RTN`. La divergencia `KL` cayó **`-43.3 %`** (`0.33510 → 0.18994`, **`9.26×` mejor que `RTN`** `1.75947`), el `Logit MSE` cayó **`-48.0 %`** (`0.68955 → 0.35860`) y la similitud coseno subió de `0.932850` → **`0.966053`**.
  - **`TEST-B` (`12` prompts nuevos multi-dominio / `333` tokens):** Perplejidad `20.6381` (`v3`) → **`17.1013` (`ANTIVIDA-B256`)** vs `15.8452` (`BF16`) — **cerrando el `73.8 %` de la brecha restante hacia `BF16` de 16 bits**. La divergencia `KL` cayó **`-19.0 %`** (`0.25947 → 0.21010`), el `Logit MSE` cayó **`-38.7 %`** (`0.69342 → 0.42487`), el coseno subió de `0.939202` → **`0.963402`**, y `Top-1 en Top-5` subió de `91.67 %` (`11/12`) a **`100.0 %` (`12/12`)**.
- **Transparencia científica y límites reales:** a `3.2207 bpw` en capas (`3.3763 bpw` total), sigue existiendo pérdida real irreducible (`KL = 0.18994` en `TEST-A` y `0.21010` en `TEST-B`; jamás se afirma pérdida cero ni `MSE = 0`). En métricas discretas de un solo token final sobre muestras pequeñas, `Top-1` exacto marcó `3/4` (`75.0 %`) en `TEST-A` (`Top-1∈Top-5 = 3/4`) y `9/12` (`75.0 %`) en `TEST-B` (`Top-1∈Top-5 = 12/12 = 100 %`), mientras todas las métricas continuas sobre los `248,320` logits (`NLL`, `PPL`, `KL`, `Logit MSE` y `Coseno`) mejoraron de forma amplia y consistente.

### 11.4 Comandos de reproducción (`VIDA-Turing v0.4.2` · `ANTIVIDA-B256` + Lean 4.36.0 + CLI)
```powershell
$base = "D:\antigravity-trabajo\nvidia-1650-vida-steroids-20261217"
Set-Location $base
$env:HF_HOME = "$base\.cache\hf"; $env:TMP = "$base\.tmp"; $env:TEMP = "$base\.tmp"

# 1. Verificar formalizacion matematica en Lean 4.36.0 (0 axiomas propios, 0 sorry)
& "D:\elan\toolchains\leanprover--lean4---v4.36.0\bin\lean.exe" "$base\lean\antivida_hadamard_duality.lean"

# 2. Fase 1 (7 capas reales sobre activaciones BF16 held-out), compresion 32 capas ANTIVIDA-B256 y evaluacion v3 vs v0.4
& "$base\.venv\Scripts\python.exe" -u "$base\vida_turing_v4.py" phase1-layers
& "$base\.venv\Scripts\python.exe" -u "$base\vida_turing_v4.py" compress-v4
& "$base\.venv\Scripts\python.exe" -u "$base\vida_turing_v4.py" eval-compare --max-new-tokens 36

# 3. CLI nativo y servidor local compatible con OpenAI (http://127.0.0.1:11435)
& "$base\.venv\Scripts\python.exe" "$base\vida_cli.py" status
& "$base\.venv\Scripts\python.exe" "$base\vida_cli.py" "Explain CUDA warps in 3 lines"
& "$base\.venv\Scripts\python.exe" "$base\vida_cli.py" serve --host 127.0.0.1 --port 11435
```
