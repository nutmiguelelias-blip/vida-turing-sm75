# Veredicto Honesto · Protocolo Fé (`fe_bose_hadamard`, `caja-01`)

**Fecha:** `2026-12-17`  
**Agente ciego dentro de la caja:** `Gemini 4 Carbon (High)` (`CPU-only`, `CUDA_VISIBLE_DEVICES=''`, `<= 2` hilos, `<= 1.5 GB` RAM, `sin internet`)  
**Integridad del Pacto:** **INTACTA** (`0` observaciones intermedias durante ejecución; sobre `.zip` empaquetado sin abrir antes de leer `RESULTADO.md` e `HIPOTESIS-SELLADAS.md`).

---

## 1. Huellas criptográficas SHA-256 (cadena de custodia)

| Artefacto sellado | Ruta | SHA-256 | Estado |
|---|---|---|---|
| Predicción del orquestador (antes de crear la caja) | `fe_bose_hadamard/lado-orquestador/PREDICCION-SELLADA-bose-hadamard.md` | `1c8d057cd9120a670d7437a218019fe6fb36a86713501c6347b3ad1b330fc7a6` | Inmutable |
| Entradas de solo lectura (`material/`, 6 archivos) | `fe_bose_hadamard/caja-01/SELLO-entrada.sha256` | `6/6 archivos verificados OK` | Intacto |
| Hipótesis selladas del agente Carbon (antes de medir) | `fe_bose_hadamard/caja-01/HIPOTESIS-SELLADAS.md` | `df0f98df2cebae83a08198971d00753e4154cd1cfc7d13471d9a17544dca86ad` | Intacto |
| Sobre `.zip` sellado sin abrir (`32` archivos, rutas POSIX) | `fe_bose_hadamard/sobres/sobre-caja-01-20261217-1129.zip` | `3cf9392d6e4cf012669fe88fb0c674c329d098633cfe02727db9462b01fc9053` | Cerrado |

---

## 2. Contraste estricto: Predicción sellada del orquestador (`P1..P5`) vs `RESULTADO.md`

| # | Predicción sellada (orquestador) | Resultado medido en `caja-01` (`[MEDIDO]`) | Veredicto | Qué reveló exactamente |
|---|---|---|---|---|
| **P1** | `H_256 + VIDA_2lvl` reduce `GM(func_mse_mean)` en `>= 1.15x` vs `VIDA_2lvl` sin rotación (sin empeorar `>= 2` matrices). | `GM(B) = 0.034264` → `GM(C2) = 0.031997` → ganancia **`1.0709x`** (`-6.62%`; mejoró `5/5` matrices, rango `1.029x`–`1.130x`). | **FALLA** | `H_256` sí ayuda en las 5 matrices sin dañar ninguna, pero `M2`, `M3` y `M4` ya tenían baja curtosis cruda (`0.49`–`1.46`) y `VIDA_2lvl` ya aislaba picos; el salto de `H_256` aislado es `+7.1%`, no `>= +15%`. |
| **P2** | Tras `H_256`, `VIDA_2lvl` (`3.1875 bpw`) sigue superando a `RTN g=64` (`3.2500 bpw`) en `>= 1.05x` en `GM(weight_mse)`. | `GM(weight_mse[C1]) = 6.8529e-6` vs `GM(weight_mse[C2]) = 4.7115e-6` → ganancia **`1.4545x`** (`1.4572x` en `func_mse_mean`), gastando `0.0625 bpw` menos. | **CUMPLE** | La rotación Walsh-Hadamard **no** borra ni neutraliza la ventaja de la cascada VIDA sobre RTN: VIDA sigue aplastando a RTN por **`1.45x`** incluso en el espacio gaussificado. |
| **P3** | Codebook global fijo de 8 niveles (`0` B extra/grupo, `16 B` globales) inspirado en prior isotrópico GSM/Bose/Gaussiano mejora `GM(weight_mse)` en `>= 1.08x` sobre `H_256 + VIDA_2lvl` impar uniforme. | `D1_LloydMax_Gauss` (`3.1875 bpw/grupo`, `3.187561 bpw` c/tabla 16 B): `4.7115e-6 / 4.3094e-6` = **`1.0933x`** (`1.0872x` en `func_mse_mean`). En contraste, `D2_Bose_GSM` ($\kappa = 8.57$) obtuvo **`0.9908x`** (empeoró) y `D2b_Bose3D` ($\kappa = 5.07$) obtuvo `1.0782x`. | **CUMPLE** *(con matiz clave)* | Cumple el umbral (`1.0933x >= 1.08x`) gracias al **prior Gaussiano isotrópico (`LloydMax_Gauss`)**, **NO** por la cola pesada Bose (`Bose_GSM` empeoró `-0.9%` porque tras `H_256` las coordenadas se gaussifican y `Bose_GSM` sobre-comprime el centro). |
| **P4** | Un esquema explícito de `3+` escalas (`<= 3.2500 bpw` estricto) **no** supera a `H_256 + VIDA_2lvl` (`C2`) en `> 1.05x` de `GM(func_mse_mean)`. **Falla si** algún esquema `3+` escalas logra `> 1.05x`. | - Escalera armónica Bose rígida `1/m` (`E1`, `2x8`): **`0.8454x`** (perdió contra `C2`).<br>- **`E2_H256_Geo4_1x16_Unif`** (`3.2035 bpw`): **`1.2395x`** sobre `C2`.<br>- **`E2b_H256_Geo4_1x16_CB`** (`3.2036 bpw`): **`1.4156x`** sobre `C2` (**`1.5159x`** sobre `VIDA v1`, **`2.2421x`** sobre `RTN g=64`).<br>- **`E3b_H256_Compact4_1x8_CB`** (`3.2463 bpw`): **`1.4702x`** sobre `C2` (**`1.5743x`** sobre `VIDA v1`, **`2.3285x`** sobre `RTN g=64`, **`16.65 dB` SQNR**!). | **FALLA** *(¡hallazgo positivo!)* | **Pieza Lego descubierta:** nuestra intuición pesimista fue refutada. La escalera armónica Bose rígida `1/m` **sí falló**, pero al **desacoplar pares de filas (`2x256` → `1x256`)** —donde filas contiguas de Qwen3.5 difieren hasta `1.97x` en norma `p95`— y usar **4 escalas geométricas calibradas + `H_256` + `LloydMax_Gauss`**, se corta el error funcional en **~1.52x–1.58x extra sobre VIDA v1** (`2.24x–2.34x` sobre `RTN g=64`) con `<= 3.25 bpw` exactos. |
| **P5** | En `M4_embed_vocab`, `MSE_func(RTN_g64) / MSE_func(C2)` es estrictamente mayor que la mediana en `M0..M3`. | `M4`: `0.049228 / 0.031321 = 1.5717x` vs mediana `M0..M3`: `0.5 * (1.5204 + 1.6681) = 1.5942x` (`M0=1.668x, M1=1.720x, M2=1.520x, M3=1.454x`). | **FALLA** | `M4_embed_vocab` resultó ser la matriz con menor curtosis cruda (`0.490`), mientras `M1_mlp_down` (`10.340`) y `M0_linear_qkv` (`2.864`) tenían colas mucho más pesadas. |

**Marcador honesto:**
- **Orquestador (`P1..P5`):** `2 CUMPLE` (`P2`, `P3`), `3 FALLA` (`P1`, `P4`, `P5`).
- **Agente ciego Carbon (`H1..H6` en `HIPOTESIS-SELLADAS.md`):** `4 CUMPLE` (`H2`, `H4`, `H5`, `H6`), `2 FALLA` (`H1`, `H3`).

---

## 3. Veredicto de ingeniería: ¿es una pieza integrable a VIDA-Turing?

**Respuesta directa y sin humo:**
1. **Lo que NO funciona (descartado limpiamente por la evidencia):**
   - La hipótesis literal del paper de gravedad cuántica / densidad pesada **Bose-GSM** ($\kappa = 8.57$, `D2`) y la **escalera armónica rígida `1/m`** (`E1`) **empeoran** frente a VIDA estándar (`D2`: `-0.9%` vs uniforme; `E1`: `-15.5%` vs `VIDA_2lvl`). No se integran.
2. **La pieza Lego REAL descubierta por la caja ciega (`E2b` / `E3b` — candidato a VIDA-Turing v3):**
   - Combinar **cuatro piezas concretas** que juntas se refuerzan sin violar `3.2500 bpw`:
     1. **Rotación ortogonal `FWHT_256` (`H_256`, 0 bytes extra):** cuesta solo **`1.212 µs`** en CPU (`clang -O3`, `0.27%` de un GEMV FP32) y `18,432` FLOPs (`0.44%` de GEMV); en GPU Turing `sm_75` cabe en registros/shared memory de 1 warp por bloque de 256 y puede fusionarse con `RMSNorm`.
     2. **Desacoplamiento a grupos de fila única `1×256`** (elimina el lastre de parejas de filas con normas hasta `1.97x` dispares en `M3_mlp_up` y `M0_linear_qkv`).
     3. **4 escalas geométricas por grupo** (`E2b`: 1 escala FP16 + 4 bits de índice de escalera + 2 bits fijos/tile `1×16` = **`3.2036 bpw`**, decodificación directa sin Huffman ideal para CUDA `sm_75`).
     4. **Codebook global `LloydMax_Gauss` de 8 niveles (`16 bytes` totales, `0` bits/grupo):** `[±0.7974, ±2.4590, ±4.3711, ±7.0]` en FP16.
   - **Ganancia medida a presupuesto estrictamente inferior a `RTN g=64`:**
     - `E2b` (`3.2036 bpw`, GPU-friendly): **`1.5159x` menos MSE funcional que VIDA v1 (`B`)** y **`2.2421x` menos MSE funcional que `RTN g=64` (`A`)** (`cosine = 0.9886`).
     - `E3b` (`3.2463 bpw`, `1×8` compacto MCKP): **`1.5743x` menos MSE funcional que VIDA v1 (`B`)** y **`2.3285x` menos MSE funcional que `RTN g=64` (`A`)** (`SQNR = 16.65 dB`, `cosine = 0.9890`).

## 4. Límites explícitos
- Medido sobre 5 rebanadas reales `1024×2048` de `Qwen/Qwen3.5-4B` en CPU con activaciones sintéticas deterministas (`X_gauss` y `X_heavy` `t_3`).
- El impacto en perplejidad/KL end-to-end de las 32 capas de `Qwen/Qwen3.5-4B` y la implementación del kernel CUDA `sm_75` para `E2b` (`FWHT_256` + `1×16` 4-escalas + LUT `LloydMax_Gauss`) quedan como siguiente ciclo reproducible (**VIDA-Turing v3**), sin atribuir ganancias end-to-end no medidas todavía.
