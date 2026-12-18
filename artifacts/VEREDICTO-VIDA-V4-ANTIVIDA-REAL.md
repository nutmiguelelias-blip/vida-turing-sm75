# VEREDICTO — VIDA-Turing v0.4 + ANTIVIDA Regresivo con Hessiano Real (`N >> K`) sobre `Qwen/Qwen3.5-4B` en GTX 1650 (`sm_75`)

**Co-creador y Orquestador:** Miguel Elías Flores  
**Fecha:** 2026-12-18  
**Predicción sellada previa:** [PREDICCION-VIDA-V4-ANTIVIDA-REAL.md](file:///D:/antigravity-trabajo/nvidia-1650-vida-steroids-20261217/artifacts/PREDICCION-VIDA-V4-ANTIVIDA-REAL.md)  
**SHA-256 verificado intacto antes y después:** `3224e3295fc7cbc2bf6cfeadbf5bdabcb9a035b3ae72e77cdcf8c8a481ce043b`  
**Fuentes medidas:** [qwen35_v4_phase1_real_act.json](file:///D:/antigravity-trabajo/nvidia-1650-vida-steroids-20261217/artifacts/qwen35_v4_phase1_real_act.json), [manifest.json](file:///D:/antigravity-trabajo/nvidia-1650-vida-steroids-20261217/compressed_qwen35_4b/vida_v4/manifest.json), [qwen35_v4_vs_v3_eval.json](file:///D:/antigravity-trabajo/nvidia-1650-vida-steroids-20261217/artifacts/qwen35_v4_vs_v3_eval.json)

---

## 1. Veredicto estricto punto por punto (`4 / 4 CUMPLE`)

| # | Predicción sellada (`3224e329...`) | Resultado medido en vivo (GTX 1650 `sm_75`) | Veredicto |
|---|---|---|---|
| **V1** | En las 7 capas reales a `3,203125 bpw` exactos sobre `X_test` real (`1 024` tokens disjuntos de `CAL`), `ANTIVIDA` elegido en `cal_val` reduce la media geométrica de `MSE_Y` `>= 8,0 %` frente a `v3` y supera a `AW-E2b` diagonal en `>= 5/7` capas. | `antivida_chosen` logró **`+51,631 %`** de reducción geométrica de `MSE_Y` frente a `v3` (**6,45×** el umbral) y superó a `AW-E2b` (`+1,996 %`) en **`6/7` capas**. Además, **`ANTIVIDA-B256` (`N/256 = 16×`) logró `+54,911 %` y ganó en `7/7` capas** (incluida `L0_mlp_down_proj` `2560×9216` con `+13,85 %`). | **`CUMPLE`** |
| **V2** | Paradoja dual de ANTIVIDA (`MSE_W > MSE_W_v3` y `MSE_Y < MSE_Y_v3` en `X_test` real) en `>= 6/7` capas. | Cumplida en **`6/7` capas** para `antivida_chosen` y en **`7/7` capas** para `ANTIVIDA-B256`: `MSE_W` subió deliberadamente `+15 %` a `+67 %` para reducir `MSE_Y` entre `-13,85 %` y `-93,95 %`. | **`CUMPLE`** |
| **V3** | En las 32 capas completas a `0` bytes extra (`1,6531 GiB`), `v0.4` mejora `ppl` y `KL` frente a `v3` en `TEST-A` (`ppl < 46,50`, `KL < 0,300`) y en `TEST-B` (12 prompts nuevos), con `MSE_Y > 0` y `KL > 0`. | En **`TEST-A`** (`93` tok): `ppl` bajó de `49,2071` → **`44,5155`** (`< 46,50`) y `KL` bajó de `0,33510` → **`0,18994`** (`-43,3 %`, `< 0,300`). En **`TEST-B`** (`12` prompts / `333` tok, `BF16 ppl = 15,8452`): `ppl` bajó de `20,6381` → **`17,1013`** (cerró **`73,8 %`** de la brecha restante hacia `BF16`) y `KL` bajó de `0,25947` → **`0,21010`** (`-19,0 %`). `KL > 0` en todos los casos. | **`CUMPLE`** |
| **V4** | Exactamente `1 774 961 776` bytes totales (`0` B extra vs `v3`), `verify_v3_parity` `< 5e-3` con `vida_turing_v3_sm75.cubin` sin recompilar, y velocidad residente `>= 23,5 tok/s` en GTX 1650. | `total_text_bytes = 1 774 961 776` (`extra_bytes = 0`), paridad `sm_75` aprobada (`L0 = 0,000579`, `L3 = 0,000846 < 0,005`) y velocidad 100 % residente medida en **`26,37 tok/s` media (`26,50 tok/s` mediana, `37,92 ms/tok`)** a `40,46 W` y `61 °C`. | **`CUMPLE`** |

---

## 2. Tabla evolutiva completa en `Qwen/Qwen3.5-4B` (32 capas completas en GTX 1650 `4 GB`)

| Variante (`Qwen3.5-4B` completo) | Tamaño texto (`bpw`) | `TEST-A` PPL ↓ | `TEST-A` KL ↓ | `TEST-A` Logit MSE ↓ | `TEST-A` Coseno ↑ | `TEST-B` (12 prompts) PPL ↓ | `TEST-B` KL ↓ | Velocidad Residente GTX 1650 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Referencia `BF16`** | `7,8338 GiB` (`16,00`) | `39,3609` | `0,00000` | `0,00000` | `1,000000` | `15,8452` | `0,00000` | *No cabe en 4 GB* |
| **Control `RTN g=64`** | `1,5985 GiB` (`3,2648`) | `174,6203` | `1,75947` | `3,02558` | `0,746689` | — | — | — |
| **VIDA-Turing v1** (`2×256` + LoRA-4) | `1,5817 GiB` (`3,2305`) | `85,6289` | `1,05951` | `2,06053` | `0,802933` | — | — | `4,75 tok/s` |
| **VIDA-Turing v2** (6 kernels + `INT4` emb) | `1,6603 GiB` (`3,3911`) | `84,4107` | `1,05140` | `1,85575` | `0,820831` | — | — | `~12,3 tok/s` |
| **VIDA-Turing v3** (`E2b + FWHT_256`, zero-shot) | `1,6531 GiB` (`3,3763`) | `49,2071` | `0,33510` | `0,68955` | `0,932850` | `20,6381` | `0,25947` | `24,88 tok/s` |
| **VIDA-Turing v0.4 (`ANTIVIDA-B256` + `E2b + FWHT_256`)** | **`1,6531 GiB` (`3,3763`, `0 B` extra)** | **`44,5155`** | **`0,18994`** | **`0,35860`** | **`0,966053`** | **`17,1013`** | **`0,21010`** | **`26,37 tok/s`** |

---

## 3. Límites explícitos y transparencia científica

1. **Sin pérdida nula (`KL > 0`):** aunque `VIDA-Turing v0.4` cerró el **`96,2 %`** de la brecha total de perplejidad desde `RTN` (`174,62 → 44,52` vs `39,36` en `TEST-A`) y dejó `TEST-B` a solo `+1,256` puntos de `BF16` (`17,10` vs `15,85`), sigue existiendo pérdida real irreducible a `3,22 bpw` en capas (`KL = 0,190–0,210`).
2. **Métricas discretas `Top-1` / `Top-5` en muestras cortas:** en `TEST-A` (`4` tokens finales), `Top-1` se mantuvo en `3/4` (`75 %`) y `Top-1 en Top-5` marcó `3/4` (`75 %` vs `4/4` en `v3`); en `TEST-B` (`12` tokens finales), `Top-1 en Top-5` subió de `11/12` (`91,67 %`) a **`12/12` (`100 %`)**, mientras `Top-1` exacto marcó `9/12` (`75,0 %`) vs `10/12` (`83,3 %`). En todas las métricas continuas sobre la distribución completa de `248 320` logits (`NLL`, `perplejidad`, `KL`, `MSE de logits` y `similitud coseno > 0,963`), `v0.4` superó de forma consistente y amplia a `v3`.
3. **Por qué `ANTIVIDA-B256` superó a `ANTIVIDA-Full` en `K = 9216`:** con $N_{\text{cal}} = 4096$, invertir la matriz completa `9216×9216` vuelve al régimen subdeterminado ($N < K$, `-9,48 %` en `L0_mlp_down_proj`), mientras que operar por bloques Hadamard `256×256` garantiza sobremuestreo **`16:1`** ($4096 / 256$) en todas las capas del modelo.
