# RESULTADO — `caja-01` (`fe_bose_hadamard`)

**Estado:** COMPLETO (ejecutado íntegramente en CPU con $\le 2$ hilos bajo cumplimiento estricto de `PACTO.md` y `encargo.txt`).  
**Sellos verificados al cierre:** `[EXACTO]`
- `SELLO-entrada.sha256`: **6/6 archivos intactos** en `material/` (`0` modificaciones).
- `HIPOTESIS-SELLADAS.md.sha256`: `df0f98df2cebae83a08198971d00753e4154cd1cfc7d13471d9a17544dca86ad  HIPOTESIS-SELLADAS.md` (**intacto**, sellado antes de inspeccionar datos o correr experimentos).

---

## Taxonomía epistémica empleada

De acuerdo con `encargo.txt`, cada afirmación lleva su etiqueta explícita:
- `[DEMOSTRADO]`: identidad matemática o propiedad algebraica cerrada verificada analíticamente.
- `[EXACTO]`: conteo entero de bits/bytes/FLOPs, huella criptográfica o verificación bit a bit con `0` discrepancias.
- `[MEDIDO]` / `[MUESTREADO]`: resultado empírico reproducible medido sobre las matrices `M0..M4`, bancos deterministas `X_gauss`/`X_heavy` o cronometraje QPC/`perf_counter` en CPU.
- `[BÚSQUEDA]`: selección discreta óptima dentro de un espacio finito (p. ej., $\rho \in \{0.40..0.80\}$, índice de escalera o programación dinámica MCKP por grupo).
- `[CONOCIDO]`: resultado clásico establecido en teoría de cuantización o transformadas ortogonales.
- `[ESPECULATIVO]`: extrapolación razonada fuera del dominio medido en esta caja (p. ej., impacto en perplejidad extremo a extremo o kernels GPU fusionados).

---

## 1. Resumen ejecutivo y hallazgos principales

1. **Veredicto global de hipótesis selladas (`4 CUMPLE`, `2 FALLA`):** `[MEDIDO]`
   - **H1 (`C1` vs `A`):** **FALLA** (`0.9200 > 0.8500`; reducción media geométrica de `8.00%` en lugar del `15.0%` exigido). `[MEDIDO]`
   - **H2 (`C2` vs `C1` en mediana `M0..M3`):** **CUMPLE** (`0.6839 <= 0.9000`; reducción de `31.61%` usando `0.0625 bpw` menos). `[MEDIDO]`
   - **H3 (`D1` vs `C2`):** **FALLA** (`0.9198 > 0.8800`; reducción media geométrica de `8.02%` en lugar del `12.0%` exigido). `[MEDIDO]`
   - **H4 (`Variante E` vs `C1` y vs escalera armónica rígida `E1`):** **CUMPLE** con amplio margen (`E3b_H256_Compact4_1x8_CB` a `3.246338 bpw <= 3.2500`: `E3b / C1 = 0.4668 <= 0.7200`, `-53.32%`; y `E3b / E1 = 0.5750 <= 0.9000`, `-42.50%`). `[MEDIDO]`
   - **H5 (Latencia CPU `FWHT_256` con `clang -O3`):** **CUMPLE** (`1.212 µs < 25.0 µs` en `[1, 2048]`, `0.271%` de GEMV FP32; `42.380 µs < 250.0 µs` en `[32, 2048]`, `1.589%` de GEMM FP32). `[MEDIDO]`
   - **H6 (`D1 LloydMax_Gauss` vs `D2 Bose_GSM` tras `H_256 + VIDA_2lvl`):** **CUMPLE** (`0.029432 < 0.032457`, razón `D1 / D2 = 0.9068`). `[MEDIDO]`

2. **Por qué la estructura multiescala fina domina sobre la rotación aislada:** `[MEDIDO]`
   - Tres de las cinco matrices reales (`M2_full_q`, `M3_mlp_up`, `M4_embed_vocab`) ya son casi mesocúrticas antes de rotar (curtosis en exceso cruda `0.49` a `1.46`), por lo que aplicar `H_256` a `RTN_g64` solo reduce `func_mse_mean` entre `2.92%` y `5.02%` en ellas, mientras que en `M1_mlp_down` (curtosis cruda `10.34`, `max/std = 42.94`) `H_256` reduce `14.72%` y `D H_256` reduce `17.57%`. `[MEDIDO]`
   - En cambio, pasar de una escala por 64 pesos (`C1`, `3.2500 bpw`, `GM = 0.046625`) a adaptación local por tile pequeño en fila única con 4 escalas calibradas y codebook `LloydMax_Gauss` reduce el error funcional medio a **`0.022603` en `E2b` (`3.203552 bpw`, ganancia `2.2421x` sobre `Control A`)** y a **`0.021764` en `E3b` (`3.246338 bpw`, ganancia `2.3285x` sobre `Control A` y `2.1423x` sobre `C1`)** (`0.021694` / `2.3361x` con `D H_256` en `E3c`). `[MEDIDO]`

3. **Diagnóstico físico de la hipótesis Bose (`D2` y `E1`):** `[DEMOSTRADO]` `[MEDIDO]`
   - Tras mezclar 256 columnas ortogonalmente con `H_256`, la distribución marginal intra-bloque se aproxima a una gaussiana ($\kappa \approx 3$, salvo `M1_mlp_down` donde queda curtosis residual `4.68` con `H_256` y `4.00` con `D H_256`). `[MEDIDO]`
   - La densidad `Bose_GSM` ($\kappa = 60/7 \approx 8.5714$) comprime excesivamente los centroides internos (`±0.372, ±1.679, ±3.631, ±7.0` frente a `±0.797, ±2.459, ±4.371, ±7.0` de `LloydMax_Gauss`), degradando la granularidad del cuerpo gaussificado (`0.032457` vs `0.029432`). Curiosamente, la proyección Bose 3D isotrópica de cola moderada (`D2b_Bose3D`, $\kappa \approx 5.0728$) alcanza el segundo mejor desempeño global en `D` (`0.029650`) y supera ligeramente a `D1` únicamente en `M1_mlp_down` (`0.028774` vs `0.029074`), exactamente la única matriz cuya curtosis post-Hadamard (`4.68`) coincide con $\kappa \approx 5.07$. `[MEDIDO]`
   - Asimismo, la escalera armónica Bose rígida $s_m = \mathrm{fp16}(s_{\mathrm{hi}}/m)$ para $m \in \{1,2,3,4\}$ en tiles `2x8` (`E1`, `3.156250 bpw`, `GM = 0.037851`) rinde **peor** que `VIDA_2lvl` de solo 2 escalas (`C2`, `3.187500 bpw`, `GM = 0.031997`), porque el salto fijo $1.0 \to 0.50 \to 0.333 \to 0.25$ deja sin cobertura el intervalo `[0.55, 0.85] s_hi` donde se concentran los máximos de subtiles gaussianos de 8–16 elementos, además de sufrir el acoplamiento de normas entre pares de filas adyacentes (`p95` de razón de normas de filas contiguas de hasta `1.97x` en `M3_mlp_up`). `[MEDIDO]`

---

## 2. Validación de implementaciones y contabilidad estricta de bits (`Fase 1`)

Todas las pruebas de validación (`03_validate_implementations.py` $\to$ `03_validation_report.json`) se ejecutaron y aprobaron con **0 discrepancias** antes de medir `M0..M4`:

1. **Ortogonalidad exacta de `H_256` y equivalencia con `FWHT_256`:** `[EXACTO]`
   - `H_256` de Sylvester en FP32 tiene factor de escala $1/\sqrt{256} = 1/16 = 2^{-4}$, potencia de dos exacta en IEEE-754. `[DEMOSTRADO]`
   - $\max |H_{256} H_{256}^\top - I_{256}| = 0.0$ y $\max |H_{256} - H_{256}^\top| = 0.0$. `[EXACTO]`
   - Equivalencia mariposa `FWHT_256(W)` (FP32) contra el producto matricial exacto por bloques $W H_{256}$ (acumulado en FP64) sobre matriz aleatoria normal `16 x 2048`: error absoluto máximo `4.022e-07` (`< 1e-6`); a escala real de pesos neuronales ($\sigma = 0.015$) contra `SGEMM` FP32: `2.235e-08`; error relativo $L_2$ en FP32: `2.209e-07`. `[EXACTO]`
   - Inversión ida y vuelta `FWHT_256(FWHT_256(W))`: error máximo `7.153e-07` (`4.908e-07` para `D H_256` con semilla `303`). `[EXACTO]`
   - Paridad numérica entre la implementación C radix-4 compilada con `clang -O3` (`fwht_bench.c`) y `fwht_256` de Python en `[1, 2048]` y `[32, 2048]`: diferencia absoluta máxima **`0.0` (exactitud bit a bit)**. `[EXACTO]`

2. **Paridad fuerza bruta de `VIDA_2lvl` (`8 x 256`):** `[EXACTO]`
   - Sobre matriz sintética `8 x 256` con colas pesadas ($t_{2.5}$) más un bloque exactamente nulo (`0.0`), la comparación entre `quant_dequant_vida_2lvl` vectorizado y el bucle escalar de referencia `quant_dequant_vida_2lvl_bruteforce` arrojó **`0` discrepancias** en `s_hi_f16`, **`0` discrepancias** en `s_lo_f16`, **`0` discrepancias** en la máscara de 64 bits, **`0` discrepancias** en los `2,048` códigos de 3 bits y **`0` discrepancias** en `W_hat`, tanto para rejilla impar uniforme como para codebook no uniforme FP16 (`D1`). `[EXACTO]`

3. **Empaquetado real a flujo de bits de `E3` (`831` bits/grupo):** `[EXACTO]`
   - Se implementaron el codificador `encode_e3_packets_to_bits` y el decodificador autónomo `decode_e3_packets_from_bits` que reconstruye `W_hat` exclusivamente desde el flujo empaquetado de `831` bits por grupo `1x256` más las tablas globales FP16. En una matriz `16 x 512` ($t_{3.0}$), la discrepancia entre cuantización directa y decodificación desde bits crudos fue **`0` elementos distintos de `8,192`**. `[EXACTO]`

4. **Contabilidad estricta de bits y bytes para $M = 1024, K = 2048$ ($N = 2{,}097{,}152$ pesos):** `[EXACTO]`
   Cada bit real (códigos de 3 bits, escalas FP16, selectores/mapas por bloque y tablas globales compartidas amortizadas sobre una sola matriz de $2{,}097{,}152$ pesos) está contabilizado en la siguiente tabla; todas las variantes cumplen `bpw_total_exact <= 3.250000`:

| Método | Pesos/grupo | Grupos | Bits código/g | Bits escala/g | Bits mapa/g | Bits/grupo | Tabla global (B) | Bits totales | Bytes totales | `bpw` grupo | `bpw` total exacto | `<= 3.2500` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `A_RTN_g64` | 64 | 32768 | 192 | 16 | 0 | 208 | 0 | 6,815,744 | 851,968 | 3.250000 | **3.250000** | SÍ |
| `B_VIDA_2lvl` | 512 | 4096 | 1536 | 32 | 64 | 1632 | 0 | 6,684,672 | 835,584 | 3.187500 | **3.187500** | SÍ |
| `C1_H256_RTN_g64` | 64 | 32768 | 192 | 16 | 0 | 208 | 0 | 6,815,744 | 851,968 | 3.250000 | **3.250000** | SÍ |
| `C1b_DH256_RTN_g64` | 64 | 32768 | 192 | 16 | 0 | 208 | 0 | 6,815,744 | 851,968 | 3.250000 | **3.250000** | SÍ |
| `C2_H256_VIDA_2lvl` | 512 | 4096 | 1536 | 32 | 64 | 1632 | 0 | 6,684,672 | 835,584 | 3.187500 | **3.187500** | SÍ |
| `C2b_DH256_VIDA_2lvl` | 512 | 4096 | 1536 | 32 | 64 | 1632 | 0 | 6,684,672 | 835,584 | 3.187500 | **3.187500** | SÍ |
| `D1_H256_VIDA_LloydMaxGauss` | 512 | 4096 | 1536 | 32 | 64 | 1632 | 16 | 6,684,800 | 835,600 | 3.187500 | **3.187561** | SÍ |
| `D2_H256_VIDA_BoseGSM` | 512 | 4096 | 1536 | 32 | 64 | 1632 | 16 | 6,684,800 | 835,600 | 3.187500 | **3.187561** | SÍ |
| `D2b_H256_VIDA_Bose3D` | 512 | 4096 | 1536 | 32 | 64 | 1632 | 16 | 6,684,800 | 835,600 | 3.187500 | **3.187561** | SÍ |
| `D2c_H256_VIDA_Laplace` | 512 | 4096 | 1536 | 32 | 64 | 1632 | 16 | 6,684,800 | 835,600 | 3.187500 | **3.187561** | SÍ |
| `E1_H256_BoseHarmonic_2x8_Unif` | 512 | 4096 | 1536 | 16 | 64 | 1616 | 0 | 6,619,136 | 827,392 | 3.156250 | **3.156250** | SÍ |
| `E1b_H256_BoseHarmonic_2x8_CB` | 512 | 4096 | 1536 | 16 | 64 | 1616 | 16 | 6,619,264 | 827,408 | 3.156250 | **3.156311** | SÍ |
| `E2_H256_Geo4_1x16_Unif` | 256 | 8192 | 768 | 20 | 32 | 820 | 96 | 6,718,208 | 839,776 | 3.203125 | **3.203491** | SÍ |
| `E2b_H256_Geo4_1x16_CB` | 256 | 8192 | 768 | 20 | 32 | 820 | 112 | 6,718,336 | 839,792 | 3.203125 | **3.203552** | SÍ |
| `E3_H256_Compact4_1x8_Unif` | 256 | 8192 | 768 | 19 | 44 | 831 | 48 | 6,807,936 | 850,992 | 3.246094 | **3.246277** | SÍ |
| `E3b_H256_Compact4_1x8_CB` | 256 | 8192 | 768 | 19 | 44 | 831 | 64 | 6,808,064 | 851,008 | 3.246094 | **3.246338** | SÍ |
| `E3c_DH256_Compact4_1x8_CB` | 256 | 8192 | 768 | 19 | 44 | 831 | 64 | 6,808,064 | 851,008 | 3.246094 | **3.246338** | SÍ |

*(Nota `[EXACTO]`: en `C1b`, `C2b` y `E3c`, el vector diagonal de signos $D \in \{\pm 1\}^{2048}$ proviene del PRNG determinista global con semilla fija `303`, por lo que añade `0` bits por grupo; incluso si se materializara como máscara explícita global de `2,048` bits = `256` bytes para `E3c`, `bpw_total` sería `3.247314 <= 3.2500`).*

---

## 3. Derivación matemática de codebooks (`Variante D`) y arquitecturas multiescala (`Variante E`)

### 3.1 Formulación exacta de las densidades teóricas 1D y sus codebooks Lloyd-Max (`02_derive_codebooks.py`)

Todos los codebooks de 8 niveles simétricos $\{-c_3,-c_2,-c_1,-c_0,+c_0,+c_1,+c_2,+c_3\}$ se obtuvieron sin tocar `material/` (`0` parámetros ajustados a datos), resolviendo el punto fijo exacto de Lloyd-Max con tolerancia `1e-14` mediante momentos analíticos de cola y verificándolo independientemente con cuadratura Gauss-Legendre de 128 nodos (`max_err <= 3.25e-12`), normalizando luego $c_3 = 7.0$ y redondeando cada entrada a `np.float16` (`16` bytes globales): `[DEMOSTRADO]` `[EXACTO]`

1. **`D1 (LloydMax_Gauss)` — Gaussiana estándar $\mathcal{N}(0,1)$:** `[CONOCIDO]` `[EXACTO]`
   $$f_{\mathrm{Gauss}}(z) = \frac{1}{\sqrt{2\pi}} e^{-z^2/2}, \qquad \kappa = 3.0, \qquad \mathrm{SQNR}_{\text{ópt}} = 14.6158\text{ dB}.$$

2. **`D2 (Bose_GSM)` — Mezcla gaussiana isotrópica de escalas armónicas Bose (canónica fijada en `HIPOTESIS-SELLADAS.md`):** `[DEMOSTRADO]` `[EXACTO]`
   Sea $X = \frac{\sqrt{2E}}{M} G$ con $G \sim \mathcal{N}(0,1)$, $E \sim \mathrm{Exp}(1)$ independientes (de modo que $\sqrt{2E}\,G \sim \mathrm{Laplace}(1)$ representa una proyección gaussiana con varianza aleatoria exponencial) y nivel entero armónico $M \in \{1,2,\dots\}$ con ley zeta $P(M=m) = \frac{6}{\pi^2 m^2}$ (escalas $s_m \propto 1/m$). Entonces la densidad marginal 1D es exactamente:
   $$f_{\mathrm{Bose\text{-}GSM}}(z) = \sum_{m=1}^{\infty} \frac{6}{\pi^2 m^2} \cdot \frac{m}{2} e^{-m|z|} = \frac{3}{\pi^2}\sum_{m=1}^{\infty} \frac{1}{m} e^{-m|z|} = -\frac{3}{\pi^2}\ln\!\left(1 - e^{-|z|}\right)$$
   cuya ley diferencial de cola para $z > 0$ es exactamente proporcional al factor de ocupación de Bose-Einstein:
   $$-\frac{d}{dz} f_{\mathrm{Bose\text{-}GSM}}(z) = \frac{3}{\pi^2}\frac{1}{e^z - 1} = \frac{3}{\pi^2}\sum_{m=1}^{\infty} e^{-mz}, \qquad \mathrm{Var}(X) = \frac{2\pi^2}{15}, \qquad \kappa = \frac{\mathbb{E}[X^4]}{\mathrm{Var}(X)^2} = \frac{60}{7} \approx 8.571429.$$

3. **Densidades complementarias documentadas para análisis de sensibilidad de curtosis (`encargo.txt` §5.D2):** `[DEMOSTRADO]` `[EXACTO]`
   - **`D2b (Bose3D_Proj)`:** Proyección marginal 1D de un vector isotrópico $\mathbf{p} \in \mathbb{R}^3$ con densidad de ocupación radial $n(\|\mathbf{p}\|) \propto \frac{1}{e^{\|\mathbf{p}\|} - 1}$:
     $$f_{\mathrm{Bose3D}}(z) = \frac{1}{4\zeta(3)}\int_{|z|}^{\infty} \frac{p}{e^p - 1}\,dp = \frac{1}{4\zeta(3)}\sum_{m=1}^{\infty} \frac{1 + m|z|}{m^2} e^{-m|z|}, \qquad \kappa = \frac{9\zeta(7)\zeta(3)}{2\zeta(5)^2} \approx 5.072844.$$
   - **`D2c (Laplace)`:** Mezcla gaussiana de escala exponencial pura ($M \equiv 1$):
     $$f_{\mathrm{Laplace}}(z) = \frac{1}{2} e^{-|z|}, \qquad \kappa = 6.0.$$

| Codebook | Curtosis $\kappa$ | SQNR teórico | Centroides positivos FP64 ($c_3=7$) | Niveles positivos exactos `np.float16` (hex IEEE-754) | Bytes globales |
|---|---:|---:|---|---|---:|
| `Uniform_Odd` | — | — | `[1.000000, 3.000000, 5.000000, 7.000000]` | `[1.0, 3.0, 5.0, 7.0]` | `0 B` |
| `D1_LloydMax_Gauss` | `3.0000` | `14.6158 dB` | `[0.797260, 2.459187, 4.371562, 7.000000]` | `[0.797363, 2.458984, 4.371094, 7.0]` (`0x3a61, 0x40eb, 0x445f, 0x4700`) | `16 B` |
| `D2_Bose_GSM` | `8.5714` | `12.0099 dB` | `[0.371997, 1.678438, 3.631812, 7.000000]` | `[0.372070, 1.678711, 3.630859, 7.0]` (`0x35f4, 0x3eb7, 0x4343, 0x4700`) | `16 B` |
| `D2b_Bose3D_Proj` | `5.0728` | `13.0277 dB` | `[0.579907, 2.005824, 3.916989, 7.000000]` | `[0.580078, 2.005859, 3.916016, 7.0]` (`0x38a4, 0x4003, 0x43d5, 0x4700`) | `16 B` |
| `D2c_Laplace` | `6.0000` | `12.6379 dB` | `[0.529307, 1.888994, 3.792841, 7.000000]` | `[0.529297, 1.888672, 3.792969, 7.0]` (`0x383c, 0x3f8e, 0x4396, 0x4700`) | `16 B` |

### 3.2 Arquitecturas multiescala de 4 niveles diseñadas para `Variante E` (`bpw <= 3.2500`)

Se diseñaron y evaluaron **tres** arquitecturas explícitas de 4 escalas por grupo (superando el mínimo de dos esquemas requerido por `encargo.txt`), cada una comparada tanto con rejilla impar uniforme como con el mejor codebook fijo de `D` (`D1_LloydMax_Gauss`): `[EXACTO]` `[BÚSQUEDA]`

1. **`E1` / `E1b` — Escalera armónica Bose rígida en bloques `2 x 256` y tiles `2 x 8` (`3.156250` / `3.156311 bpw`):**
   - Grupo `2 x 256` (`512` pesos) particionado en `32` tiles de `2 x 8` (`16` pesos/tile).
   - `1` escala FP16 almacenada $s_{\mathrm{hi}} = \mathrm{fp16}(\max|w_g|/7.0)$ (`16` bits) y 4 niveles armónicos exactos $s_m = \mathrm{fp16}(s_{\mathrm{hi}}/m)$ para $m \in \{1, 2, 3, 4\}$.
   - Selector de `2` bits sin restricciones por tile (`64` bits/grupo). Sobrecosto total: $(16 + 64)/512 = 0.15625\text{ bpw}$.

2. **`E2` / `E2b` — Cascada geométrica/potencia de 4 niveles en fila única `1 x 256` y tiles `1 x 16` (`3.203491` / `3.203552 bpw`):**
   - Desacopla por completo filas adyacentes usando grupos `1 x 256` (`256` pesos, alineados exactamente con un bloque `H_256`), divididos en `16` tiles `1 x 16` (`16` pesos/tile).
   - Almacena `1` escala tope FP16 $s_1$ (`16` bits, optimizada sobre $\alpha \in \{1.00, 0.94, 0.88\}\cdot \max|w_g|/7.0$) + `1` índice de escalera de `4` bits (`0..15`, seleccionando $(r_2, r_3, r_4)$ de una tabla teórica fija global de `16` escaleras = `96` bytes: 12 geométricas $g \in [0.58, 0.88]$ y 4 leyes de potencia Bose $m^{-a}$ con $a \in \{0.45, 0.60, 0.80, 1.00\}$) + `16` selectores de `2` bits por tile (`32` bits). Total: `820` bits / `256` pesos = `3.203125 bpw` de grupo (`3.203552 bpw` incluyendo tablas globales).

3. **`E3` / `E3b` / `E3c` — Cascada compacta de 4 niveles en fila única `1 x 256` y tiles finos `1 x 8` con asignación exacta MCKP en `44` bits (`3.246277` / `3.246338 bpw`):**
   - Reduce el tamaño de tile a la mitad (`32` tiles `1 x 8` por grupo `1 x 256`), capturando fluctuaciones de norma local en $\mathbb{R}^8$ ($\mathbb{E}[\max_{1..8} Z_i^2] \approx 3.74$ frente a $\approx 5.10$ en $\mathbb{R}^{16}$ y $\approx 7.98$ en $\mathbb{R}^{64}$).
   - Almacena $s_1$ en FP16 (`16` bits) + `3` bits de índice de escalera (`8` escaleras teóricas globales = `48` bytes) + un campo de longitud fija de **`44` bits** que codifica los `32` selectores de 4 niveles mediante el código libre de prefijos:
     $$s_3 \text{ (núcleo)}: \texttt{0}\text{ (1 bit)}, \qquad s_2 \text{ (medio)}: \texttt{10}\text{ (2 bits)}, \qquad s_4 \text{ (fino)}: \texttt{110}\text{ (3 bits)}, \qquad s_1 \text{ (pico)}: \texttt{111}\text{ (3 bits)}.$$
   - Con `32` bits base (1 bit por tile), el presupuesto extra exacto es $C = 44 - 32 = 12$ bits adicionales por grupo. La asignación de escalas que minimiza exactamente el SSE del grupo sujeto a $\sum_{t=0}^{31} \mathrm{costo\_extra}(t) \le 12$ se resuelve de forma exacta mediante programación dinámica vectorizada de mochila de elección múltiple (`_solve_mckp_32_cap12`, complejidad $32 \times 13 = 416$ operaciones por grupo), rellenando con ceros cualquier bit sobrante hasta completar exactamente `44` bits (`831` bits/grupo = `3.24609375 bpw`). `[DEMOSTRADO]` `[BÚSQUEDA]` `[EXACTO]`

---

## 4. Diagnósticos estructurales de las 5 matrices reales (`material/`)

La tabla siguiente resume las propiedades estadísticas medidas en `04_run_experiments.py` sobre `M0..M4` (`1024 x 2048` FP32): `[MEDIDO]`

| Matriz | `std` (FP32) | `max_abs` | `max/std` | Curtosis exceso (cruda) | Curtosis exceso (`H_256`) | Curtosis exceso (`D H_256`) | CV norma fila | Razón filas ady. p50 | Razón filas ady. p95 | Norma col `max/med` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `M0_linear_qkv` | 0.014054 | 0.345703 | 24.599 | 2.8640 | 0.9508 | 0.9654 | 0.1990 | 1.1002 | 1.6755 | 2.6032 |
| `M1_mlp_down` | 0.008687 | 0.373047 | 42.943 | 10.3397 | 4.6792 | 3.9977 | 0.1670 | 1.0377 | 1.1860 | 1.5057 |
| `M2_full_q` | 0.014874 | 0.180664 | 12.146 | 0.8210 | 0.7045 | 0.7008 | 0.2253 | 1.0875 | 1.6050 | 1.8135 |
| `M3_mlp_up` | 0.010385 | 0.145508 | 14.012 | 1.4617 | 1.1152 | 1.1368 | 0.2529 | 1.2081 | 1.9735 | 2.0164 |
| `M4_embed_vocab` | 0.014129 | 0.192383 | 13.616 | 0.4898 | 0.2251 | 0.2279 | 0.1260 | 1.0740 | 1.3731 | 2.2190 |

**Observaciones diagnósticas clave (`[MEDIDO]`):**
- **Heterogeneidad de curtosis entre capas:** Solo `M1_mlp_down` (`10.34`) y en menor grado `M0_linear_qkv` (`2.86`) presentan colas leptocúrticas pronunciadas; `M2_full_q` (`0.82`), `M3_mlp_up` (`1.46`) y `M4_embed_vocab` (`0.49`) son casi gaussianas en su dominio original.
- **Desajuste entre filas adyacentes (`adj_row_norm_ratio_p95`):** En `M3_mlp_up`, el percentil 95 de la razón de normas entre filas pares e impares contiguas alcanza **`1.9735x`** (y `1.6755x` en `M0_linear_qkv`). Esto penaliza estructuralmente cualquier esquema que comparta una misma escala tope entre 2 filas contiguas (`VIDA_2lvl` y `E1` en bloques `2x256`), explicando el salto cuantitativo al pasar a grupos `1x256` de fila única en `E2` y `E3`.
- **Banco de activaciones `X_heavy` (semilla `202`):** Los multiplicadores de canal `1 + |t_3|` presentan mediana `1.756`, `p95 = 4.225`, `p99 = 6.411` y máximo `24.851`. `[MUESTREADO]`

---

## 5. Resultados completos por matriz (`M0..M4`)

Todas las métricas provienen sin redondeo intermedio de `04_experiment_results.json` y `04_experiment_results.csv` (tiempo total de cómputo en CPU con 2 hilos: `266.66 s`). `[MEDIDO]`

### 5.1 Matriz `M0_linear_qkv` (`1024 x 2048`) `[MEDIDO]`

| Método | `bpw` exacto | `weight_mse` | `weight_rel_l2` | `func_mse_gauss` | `cosine_gauss` | `func_mse_heavy` | `cosine_heavy` | `func_mse_mean` | Razón vs `A` (`f_mean`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_RTN_g64` | 3.250000 | 1.049212e-05 | 0.230487 | 2.158455e-02 | 0.974705 | 1.366532e-01 | 0.973986 | **0.053046** | 1.0000 (+0.00%) |
| `B_VIDA_2lvl` | 3.187500 | 7.104445e-06 | 0.189662 | 1.465701e-02 | 0.981938 | 9.243111e-02 | 0.981473 | **0.035949** | 0.6777 (-32.23%) |
| `C1_H256_RTN_g64` | 3.250000 | 9.121241e-06 | 0.214902 | 1.881391e-02 | 0.977791 | 1.175929e-01 | 0.977382 | **0.045937** | 0.8660 (-13.40%) |
| `C1b_DH256_RTN_g64` | 3.250000 | 9.115196e-06 | 0.214831 | 1.897202e-02 | 0.977587 | 1.164124e-01 | 0.977710 | **0.045895** | 0.8652 (-13.48%) |
| `C2_H256_VIDA_2lvl` | 3.187500 | 6.321070e-06 | 0.178900 | 1.309253e-02 | 0.983794 | 8.098725e-02 | 0.983830 | **0.031801** | 0.5995 (-40.05%) |
| `C2b_DH256_VIDA_2lvl` | 3.187500 | 6.307507e-06 | 0.178708 | 1.281807e-02 | 0.984135 | 8.104133e-02 | 0.983825 | **0.031480** | 0.5934 (-40.66%) |
| `D1_H256_VIDA_LloydMaxGauss` | 3.187561 | 5.774089e-06 | 0.170984 | 1.207363e-02 | 0.985114 | 7.464249e-02 | 0.985087 | **0.029318** | 0.5527 (-44.73%) |
| `D2_H256_VIDA_BoseGSM` | 3.187561 | 6.363599e-06 | 0.179501 | 1.309505e-02 | 0.983815 | 8.246458e-02 | 0.983490 | **0.032095** | 0.6050 (-39.50%) |
| `D2b_H256_VIDA_Bose3D` | 3.187561 | 5.847695e-06 | 0.172071 | 1.203330e-02 | 0.985138 | 7.514885e-02 | 0.984966 | **0.029369** | 0.5536 (-44.64%) |
| `D2c_H256_VIDA_Laplace` | 3.187561 | 5.946211e-06 | 0.173514 | 1.228123e-02 | 0.984837 | 7.686007e-02 | 0.984633 | **0.030006** | 0.5657 (-43.43%) |
| `E1_H256_BoseHarmonic_2x8_Unif` | 3.156250 | 7.421407e-06 | 0.193846 | 1.546168e-02 | 0.980832 | 9.569465e-02 | 0.980801 | **0.037566** | 0.7082 (-29.18%) |
| `E1b_H256_BoseHarmonic_2x8_CB` | 3.156311 | 6.757126e-06 | 0.184967 | 1.386811e-02 | 0.982825 | 8.676649e-02 | 0.982624 | **0.033878** | 0.6387 (-36.13%) |
| `E2_H256_Geo4_1x16_Unif` | 3.203491 | 5.056469e-06 | 0.160007 | 1.051944e-02 | 0.986977 | 6.556249e-02 | 0.986911 | **0.025648** | 0.4835 (-51.65%) |
| `E2b_H256_Geo4_1x16_CB` | 3.203552 | 4.466206e-06 | 0.150378 | 9.163485e-03 | 0.988691 | 5.586552e-02 | 0.988802 | **0.022096** | 0.4165 (-58.35%) |
| `E3_H256_Compact4_1x8_Unif` | 3.246277 | 4.700145e-06 | 0.154266 | 9.761516e-03 | 0.987920 | 5.953596e-02 | 0.988101 | **0.023543** | 0.4438 (-55.62%) |
| `E3b_H256_Compact4_1x8_CB` | 3.246338 | 4.270940e-06 | 0.147054 | 8.803373e-03 | 0.989125 | 5.462930e-02 | 0.989051 | **0.021417** | 0.4037 (-59.63%) |
| `E3c_DH256_Compact4_1x8_CB` | 3.246338 | 4.271717e-06 | 0.147067 | 8.765419e-03 | 0.989172 | 5.385922e-02 | 0.989220 | **0.021219** | 0.4000 (-60.00%) |

### 5.2 Matriz `M1_mlp_down` (`1024 x 2048`) `[MEDIDO]`

| Método | `bpw` exacto | `weight_mse` | `weight_rel_l2` | `func_mse_gauss` | `cosine_gauss` | `func_mse_heavy` | `cosine_heavy` | `func_mse_mean` | Razón vs `A` (`f_mean`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_RTN_g64` | 3.250000 | 4.141681e-06 | 0.234272 | 8.458896e-03 | 0.973667 | 5.333300e-02 | 0.973913 | **0.054738** | 1.0000 (+0.00%) |
| `B_VIDA_2lvl` | 3.187500 | 2.717402e-06 | 0.189762 | 5.550018e-03 | 0.981953 | 3.398600e-02 | 0.982423 | **0.035398** | 0.6467 (-35.33%) |
| `C1_H256_RTN_g64` | 3.250000 | 3.493238e-06 | 0.215152 | 7.151745e-03 | 0.977740 | 4.587422e-02 | 0.977541 | **0.046681** | 0.8528 (-14.72%) |
| `C1b_DH256_RTN_g64` | 3.250000 | 3.470329e-06 | 0.214446 | 7.028134e-03 | 0.978108 | 4.361459e-02 | 0.978357 | **0.045122** | 0.8243 (-17.57%) |
| `C2_H256_VIDA_2lvl` | 3.187500 | 2.370297e-06 | 0.177228 | 4.961560e-03 | 0.983846 | 3.074297e-02 | 0.984073 | **0.031830** | 0.5815 (-41.85%) |
| `C2b_DH256_VIDA_2lvl` | 3.187500 | 2.350925e-06 | 0.176503 | 4.819640e-03 | 0.984309 | 2.942823e-02 | 0.984757 | **0.030696** | 0.5608 (-43.92%) |
| `D1_H256_VIDA_LloydMaxGauss` | 3.187561 | 2.170944e-06 | 0.169612 | 4.570851e-03 | 0.985136 | 2.783582e-02 | 0.985597 | **0.029074** | 0.5311 (-46.89%) |
| `D2_H256_VIDA_BoseGSM` | 3.187561 | 2.401456e-06 | 0.178390 | 5.045495e-03 | 0.983562 | 3.099121e-02 | 0.983917 | **0.032229** | 0.5888 (-41.12%) |
| `D2b_H256_VIDA_Bose3D` | 3.187561 | 2.201483e-06 | 0.170801 | 4.503926e-03 | 0.985353 | 2.767428e-02 | 0.985674 | **0.028774** | 0.5257 (-47.43%) |
| `D2c_H256_VIDA_Laplace` | 3.187561 | 2.243240e-06 | 0.172413 | 4.677326e-03 | 0.984772 | 2.852940e-02 | 0.985241 | **0.029774** | 0.5439 (-45.61%) |
| `E1_H256_BoseHarmonic_2x8_Unif` | 3.156250 | 2.806741e-06 | 0.192856 | 5.873462e-03 | 0.980830 | 3.629408e-02 | 0.981176 | **0.037629** | 0.6874 (-31.26%) |
| `E1b_H256_BoseHarmonic_2x8_CB` | 3.156311 | 2.557959e-06 | 0.184111 | 5.267784e-03 | 0.982796 | 3.266960e-02 | 0.983057 | **0.033809** | 0.6177 (-38.23%) |
| `E2_H256_Geo4_1x16_Unif` | 3.203491 | 1.938728e-06 | 0.160284 | 4.013730e-03 | 0.986922 | 2.478359e-02 | 0.987186 | **0.025705** | 0.4696 (-53.04%) |
| `E2b_H256_Geo4_1x16_CB` | 3.203552 | 1.712296e-06 | 0.150633 | 3.494964e-03 | 0.988618 | 2.187038e-02 | 0.988718 | **0.022531** | 0.4116 (-58.84%) |
| `E3_H256_Compact4_1x8_Unif` | 3.246277 | 1.800712e-06 | 0.154474 | 3.681555e-03 | 0.988003 | 2.316013e-02 | 0.987997 | **0.023797** | 0.4347 (-56.53%) |
| `E3b_H256_Compact4_1x8_CB` | 3.246338 | 1.634038e-06 | 0.147151 | 3.354779e-03 | 0.989084 | 2.118835e-02 | 0.989033 | **0.021728** | 0.3969 (-60.31%) |
| `E3c_DH256_Compact4_1x8_CB` | 3.246338 | 1.630331e-06 | 0.146984 | 3.343234e-03 | 0.989115 | 2.071511e-02 | 0.989281 | **0.021448** | 0.3918 (-60.82%) |

### 5.3 Matriz `M2_full_q` (`1024 x 2048`) `[MEDIDO]`

| Método | `bpw` exacto | `weight_mse` | `weight_rel_l2` | `func_mse_gauss` | `cosine_gauss` | `func_mse_heavy` | `cosine_heavy` | `func_mse_mean` | Razón vs `A` (`f_mean`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_RTN_g64` | 3.250000 | 1.048246e-05 | 0.217666 | 2.149418e-02 | 0.976579 | 1.375383e-01 | 0.977034 | **0.047896** | 1.0000 (+0.00%) |
| `B_VIDA_2lvl` | 3.187500 | 7.138189e-06 | 0.179619 | 1.486811e-02 | 0.983112 | 9.101946e-02 | 0.984096 | **0.032420** | 0.6769 (-32.31%) |
| `C1_H256_RTN_g64` | 3.250000 | 1.026498e-05 | 0.215396 | 2.098173e-02 | 0.977307 | 1.319686e-01 | 0.977880 | **0.046359** | 0.9679 (-3.21%) |
| `C1b_DH256_RTN_g64` | 3.250000 | 1.023024e-05 | 0.215031 | 2.132492e-02 | 0.976764 | 1.302857e-01 | 0.978220 | **0.046454** | 0.9699 (-3.01%) |
| `C2_H256_VIDA_2lvl` | 3.187500 | 7.004950e-06 | 0.177935 | 1.429429e-02 | 0.983754 | 8.943622e-02 | 0.984393 | **0.031502** | 0.6577 (-34.23%) |
| `C2b_DH256_VIDA_2lvl` | 3.187500 | 6.991307e-06 | 0.177761 | 1.436481e-02 | 0.983697 | 8.993803e-02 | 0.984296 | **0.031668** | 0.6612 (-33.88%) |
| `D1_H256_VIDA_LloydMaxGauss` | 3.187561 | 6.423653e-06 | 0.170392 | 1.308281e-02 | 0.985127 | 8.365464e-02 | 0.985428 | **0.029142** | 0.6084 (-39.16%) |
| `D2_H256_VIDA_BoseGSM` | 3.187561 | 7.107968e-06 | 0.179238 | 1.477528e-02 | 0.983209 | 9.215050e-02 | 0.983908 | **0.032511** | 0.6788 (-32.12%) |
| `D2b_H256_VIDA_Bose3D` | 3.187561 | 6.526763e-06 | 0.171754 | 1.346538e-02 | 0.984728 | 8.450667e-02 | 0.985264 | **0.029719** | 0.6205 (-37.95%) |
| `D2c_H256_VIDA_Laplace` | 3.187561 | 6.639555e-06 | 0.173232 | 1.375147e-02 | 0.984375 | 8.553410e-02 | 0.985068 | **0.030218** | 0.6309 (-36.91%) |
| `E1_H256_BoseHarmonic_2x8_Unif` | 3.156250 | 8.255636e-06 | 0.193167 | 1.694990e-02 | 0.980667 | 1.047952e-01 | 0.981666 | **0.037137** | 0.7754 (-22.46%) |
| `E1b_H256_BoseHarmonic_2x8_CB` | 3.156311 | 7.529365e-06 | 0.184475 | 1.556536e-02 | 0.982278 | 9.599761e-02 | 0.983187 | **0.034063** | 0.7112 (-28.88%) |
| `E2_H256_Geo4_1x16_Unif` | 3.203491 | 5.697015e-06 | 0.160466 | 1.169604e-02 | 0.986717 | 7.257264e-02 | 0.987334 | **0.025671** | 0.5360 (-46.40%) |
| `E2b_H256_Geo4_1x16_CB` | 3.203552 | 5.023051e-06 | 0.150675 | 1.039926e-02 | 0.988182 | 6.396733e-02 | 0.988834 | **0.022728** | 0.4745 (-52.55%) |
| `E3_H256_Compact4_1x8_Unif` | 3.246277 | 5.287365e-06 | 0.154589 | 1.085333e-02 | 0.987651 | 6.788874e-02 | 0.988165 | **0.023916** | 0.4993 (-50.07%) |
| `E3b_H256_Compact4_1x8_CB` | 3.246338 | 4.796468e-06 | 0.147238 | 9.916338e-03 | 0.988719 | 6.174230e-02 | 0.989223 | **0.021802** | 0.4552 (-54.48%) |
| `E3c_DH256_Compact4_1x8_CB` | 3.246338 | 4.791391e-06 | 0.147160 | 9.980258e-03 | 0.988656 | 6.180516e-02 | 0.989233 | **0.021884** | 0.4569 (-54.31%) |

### 5.4 Matriz `M3_mlp_up` (`1024 x 2048`) `[MEDIDO]`

| Método | `bpw` exacto | `weight_mse` | `weight_rel_l2` | `func_mse_gauss` | `cosine_gauss` | `func_mse_heavy` | `cosine_heavy` | `func_mse_mean` | Razón vs `A` (`f_mean`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_RTN_g64` | 3.250000 | 5.244881e-06 | 0.220534 | 1.075213e-02 | 0.975850 | 6.673559e-02 | 0.976379 | **0.048829** | 1.0000 (+0.00%) |
| `B_VIDA_2lvl` | 3.187500 | 3.714285e-06 | 0.185586 | 7.707861e-03 | 0.981888 | 4.795314e-02 | 0.982282 | **0.035044** | 0.7177 (-28.23%) |
| `C1_H256_RTN_g64` | 3.250000 | 4.999838e-06 | 0.215321 | 1.051733e-02 | 0.976484 | 6.427802e-02 | 0.977333 | **0.047403** | 0.9708 (-2.92%) |
| `C1b_DH256_RTN_g64` | 3.250000 | 4.996282e-06 | 0.215244 | 1.050603e-02 | 0.976414 | 6.449705e-02 | 0.977179 | **0.047456** | 0.9719 (-2.81%) |
| `C2_H256_VIDA_2lvl` | 3.187500 | 3.591983e-06 | 0.182505 | 7.411946e-03 | 0.982570 | 4.578799e-02 | 0.983099 | **0.033583** | 0.6878 (-31.22%) |
| `C2b_DH256_VIDA_2lvl` | 3.187500 | 3.598216e-06 | 0.182664 | 7.495375e-03 | 0.982322 | 4.597644e-02 | 0.983057 | **0.033843** | 0.6931 (-30.69%) |
| `D1_H256_VIDA_LloydMaxGauss` | 3.187561 | 3.249076e-06 | 0.173576 | 6.717021e-03 | 0.984215 | 4.190442e-02 | 0.984525 | **0.030581** | 0.6263 (-37.37%) |
| `D2_H256_VIDA_BoseGSM` | 3.187561 | 3.523561e-06 | 0.180759 | 7.390344e-03 | 0.982633 | 4.505618e-02 | 0.983413 | **0.033270** | 0.6814 (-31.86%) |
| `D2b_H256_VIDA_Bose3D` | 3.187561 | 3.265906e-06 | 0.174025 | 6.819193e-03 | 0.983975 | 4.183557e-02 | 0.984571 | **0.030792** | 0.6306 (-36.94%) |
| `D2c_H256_VIDA_Laplace` | 3.187561 | 3.310467e-06 | 0.175208 | 6.854971e-03 | 0.983892 | 4.233764e-02 | 0.984400 | **0.031055** | 0.6360 (-36.40%) |
| `E1_H256_BoseHarmonic_2x8_Unif` | 3.156250 | 4.156710e-06 | 0.196329 | 8.591345e-03 | 0.979723 | 5.476688e-02 | 0.979691 | **0.039534** | 0.8096 (-19.04%) |
| `E1b_H256_BoseHarmonic_2x8_CB` | 3.156311 | 3.750645e-06 | 0.186493 | 7.948848e-03 | 0.981230 | 4.827852e-02 | 0.982150 | **0.035718** | 0.7315 (-26.85%) |
| `E2_H256_Geo4_1x16_Unif` | 3.203491 | 2.770145e-06 | 0.160273 | 5.720642e-03 | 0.986523 | 3.562346e-02 | 0.986804 | **0.026021** | 0.5329 (-46.71%) |
| `E2b_H256_Geo4_1x16_CB` | 3.203552 | 2.442798e-06 | 0.150506 | 5.023931e-03 | 0.988159 | 3.098780e-02 | 0.988553 | **0.022746** | 0.4658 (-53.42%) |
| `E3_H256_Compact4_1x8_Unif` | 3.246277 | 2.572882e-06 | 0.154461 | 5.266322e-03 | 0.987601 | 3.364648e-02 | 0.987568 | **0.024261** | 0.4969 (-50.31%) |
| `E3b_H256_Compact4_1x8_CB` | 3.246338 | 2.334737e-06 | 0.147139 | 4.820121e-03 | 0.988659 | 3.003235e-02 | 0.988925 | **0.021931** | 0.4491 (-55.09%) |
| `E3c_DH256_Compact4_1x8_CB` | 3.246338 | 2.333732e-06 | 0.147107 | 4.874317e-03 | 0.988516 | 2.995662e-02 | 0.988971 | **0.022029** | 0.4512 (-54.88%) |

### 5.5 Matriz `M4_embed_vocab` (`1024 x 2048`) `[MEDIDO]`

| Método | `bpw` exacto | `weight_mse` | `weight_rel_l2` | `func_mse_gauss` | `cosine_gauss` | `func_mse_heavy` | `cosine_heavy` | `func_mse_mean` | Razón vs `A` (`f_mean`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_RTN_g64` | 3.250000 | 9.671386e-06 | 0.220106 | 1.992818e-02 | 0.976232 | 1.243482e-01 | 0.975713 | **0.049228** | 1.0000 (+0.00%) |
| `B_VIDA_2lvl` | 3.187500 | 6.355002e-06 | 0.178421 | 1.316029e-02 | 0.983611 | 8.290706e-02 | 0.983003 | **0.032667** | 0.6636 (-33.64%) |
| `C1_H256_RTN_g64` | 3.250000 | 9.242194e-06 | 0.215167 | 1.892236e-02 | 0.977480 | 1.181476e-01 | 0.976965 | **0.046759** | 0.9498 (-5.02%) |
| `C1b_DH256_RTN_g64` | 3.250000 | 9.234186e-06 | 0.215073 | 1.907081e-02 | 0.977304 | 1.193965e-01 | 0.976636 | **0.047190** | 0.9586 (-4.14%) |
| `C2_H256_VIDA_2lvl` | 3.187500 | 6.158142e-06 | 0.175635 | 1.266595e-02 | 0.984233 | 7.919722e-02 | 0.983826 | **0.031321** | 0.6362 (-36.38%) |
| `C2b_DH256_VIDA_2lvl` | 3.187500 | 6.165134e-06 | 0.175735 | 1.271141e-02 | 0.984153 | 7.973226e-02 | 0.983708 | **0.031484** | 0.6395 (-36.05%) |
| `D1_H256_VIDA_LloydMaxGauss` | 3.187561 | 5.680936e-06 | 0.168693 | 1.175463e-02 | 0.985385 | 7.351665e-02 | 0.984949 | **0.029071** | 0.5905 (-40.95%) |
| `D2_H256_VIDA_BoseGSM` | 3.187561 | 6.351750e-06 | 0.178375 | 1.317675e-02 | 0.983596 | 8.043176e-02 | 0.983525 | **0.032194** | 0.6540 (-34.60%) |
| `D2b_H256_VIDA_Bose3D` | 3.187561 | 5.806650e-06 | 0.170549 | 1.205783e-02 | 0.985043 | 7.446304e-02 | 0.984799 | **0.029632** | 0.6019 (-39.81%) |
| `D2c_H256_VIDA_Laplace` | 3.187561 | 5.917933e-06 | 0.172176 | 1.224205e-02 | 0.984812 | 7.550630e-02 | 0.984563 | **0.030066** | 0.6107 (-38.93%) |
| `E1_H256_BoseHarmonic_2x8_Unif` | 3.156250 | 7.307123e-06 | 0.191320 | 1.512213e-02 | 0.981131 | 9.475327e-02 | 0.980536 | **0.037434** | 0.7604 (-23.96%) |
| `E1b_H256_BoseHarmonic_2x8_CB` | 3.156311 | 6.688405e-06 | 0.183041 | 1.369433e-02 | 0.982880 | 8.611622e-02 | 0.982350 | **0.033962** | 0.6899 (-31.01%) |
| `E2_H256_Geo4_1x16_Unif` | 3.203491 | 5.118814e-06 | 0.160130 | 1.059855e-02 | 0.986782 | 6.535389e-02 | 0.986605 | **0.026026** | 0.5287 (-47.13%) |
| `E2b_H256_Geo4_1x16_CB` | 3.203552 | 4.522040e-06 | 0.150506 | 9.336257e-03 | 0.988364 | 5.755564e-02 | 0.988198 | **0.022924** | 0.4657 (-53.43%) |
| `E3_H256_Compact4_1x8_Unif` | 3.246277 | 4.759265e-06 | 0.154403 | 9.926834e-03 | 0.987622 | 6.071562e-02 | 0.987544 | **0.024278** | 0.4932 (-50.68%) |
| `E3b_H256_Compact4_1x8_CB` | 3.246338 | 4.319886e-06 | 0.147104 | 9.013291e-03 | 0.988771 | 5.465160e-02 | 0.988807 | **0.021949** | 0.4459 (-55.41%) |
| `E3c_DH256_Compact4_1x8_CB` | 3.246338 | 4.320273e-06 | 0.147110 | 8.875317e-03 | 0.988929 | 5.526439e-02 | 0.988671 | **0.021901** | 0.4449 (-55.51%) |

---

## 6. Resúmenes agregados y matriz de razones exactas de ganancia

### 6.1 Media geométrica exacta sobre las 5 matrices (`M0..M4`) `[MEDIDO]`

| Método | `bpw` exacto | `GM(weight_mse)` | `GM(weight_rel_l2)` | `GM(func_mse_gauss)` | `GM(cosine_gauss)` | `GM(func_mse_heavy)` | `GM(cosine_heavy)` | `GM(func_mse_mean)` | `Err / A` | Ganancia `A / Err` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_RTN_g64` | 3.250000 | 7.460115e-06 | 0.224519 | 1.530904e-02 | 0.975406 | 9.638452e-02 | 0.975404 | **0.050679** | 1.0000 | **1.0000x** |
| `B_VIDA_2lvl` | 3.187500 | 5.040256e-06 | 0.184547 | 1.041739e-02 | 0.982500 | 6.473397e-02 | 0.982655 | **0.034264** | 0.6761 | **1.4791x** |
| `C1_H256_RTN_g64` | 3.250000 | 6.852898e-06 | 0.215188 | 1.412286e-02 | 0.977360 | 8.842632e-02 | 0.977420 | **0.046625** | 0.9200 | **1.0869x** |
| `C1b_DH256_RTN_g64` | 3.250000 | 6.836182e-06 | 0.214925 | 1.416217e-02 | 0.977235 | 8.737996e-02 | 0.977620 | **0.046415** | 0.9159 | **1.0919x** |
| `C2_H256_VIDA_2lvl` | 3.187500 | 4.711470e-06 | 0.178426 | 9.729148e-03 | 0.983639 | 6.045434e-02 | 0.983844 | **0.031997** | 0.6314 | **1.5839x** |
| `C2b_DH256_VIDA_2lvl` | 3.187500 | 4.702588e-06 | 0.178258 | 9.669963e-03 | 0.983723 | 6.013353e-02 | 0.983928 | **0.031817** | 0.6278 | **1.5928x** |
| `D1_H256_VIDA_LloydMaxGauss` | 3.187561 | 4.309420e-06 | 0.170643 | 8.936847e-03 | 0.984995 | 5.568589e-02 | 0.985117 | **0.029432** | 0.5807 | **1.7219x** |
| `D2_H256_VIDA_BoseGSM` | 3.187561 | 4.755100e-06 | 0.179250 | 9.899288e-03 | 0.983363 | 6.112757e-02 | 0.983650 | **0.032457** | 0.6404 | **1.5614x** |
| `D2b_H256_VIDA_Bose3D` | 3.187561 | 4.369840e-06 | 0.171835 | 9.028993e-03 | 0.984847 | 5.593392e-02 | 0.985055 | **0.029650** | 0.5851 | **1.7092x** |
| `D2c_H256_VIDA_Laplace` | 3.187561 | 4.444909e-06 | 0.173305 | 9.210638e-03 | 0.984537 | 5.695981e-02 | 0.984781 | **0.030221** | 0.5963 | **1.6770x** |
| `E1_H256_BoseHarmonic_2x8_Unif` | 3.156250 | 5.540986e-06 | 0.193497 | 1.148678e-02 | 0.980637 | 7.165317e-02 | 0.980774 | **0.037851** | 0.7469 | **1.3389x** |
| `E1b_H256_BoseHarmonic_2x8_CB` | 3.156311 | 5.043923e-06 | 0.184614 | 1.043590e-02 | 0.982402 | 6.467241e-02 | 0.982674 | **0.034279** | 0.6764 | **1.4784x** |
| `E2_H256_Geo4_1x16_Unif` | 3.203491 | 3.799590e-06 | 0.160232 | 7.856954e-03 | 0.986784 | 4.872143e-02 | 0.986968 | **0.025814** | 0.5094 | **1.9633x** |
| `E2b_H256_Geo4_1x16_CB` | 3.203552 | 3.353833e-06 | 0.150540 | 6.898337e-03 | 0.988403 | 4.254489e-02 | 0.988621 | **0.022603** | 0.4460 | **2.2421x** |
| `E3_H256_Compact4_1x8_Unif` | 3.246277 | 3.529806e-06 | 0.154438 | 7.275887e-03 | 0.987759 | 4.532227e-02 | 0.987875 | **0.023957** | 0.4727 | **2.1154x** |
| `E3b_H256_Compact4_1x8_CB` | 3.246338 | 3.203933e-06 | 0.147137 | 6.620963e-03 | 0.988872 | 4.110168e-02 | 0.989008 | **0.021764** | 0.4295 | **2.3285x** |
| `E3c_DH256_Compact4_1x8_CB` | 3.246338 | 3.201698e-06 | 0.147086 | 6.613567e-03 | 0.988878 | 4.087917e-02 | 0.989075 | **0.021694** | 0.4281 | **2.3361x** |

### 6.2 Separación explícita: Mediana en capas lineales (`M0..M3`) vs `M4_embed_vocab` `[MEDIDO]`

| Método | `bpw` exacto | `Med_M0..M3(weight_rel_l2)` | `M4(weight_rel_l2)` | `Med_M0..M3(func_mse_mean)` | `M4(func_mse_mean)` | `Med_M0..M3 / C1` | `M4 / C1` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A_RTN_g64` | 3.250000 | 0.225511 | 0.220106 | **0.050938** | **0.049228** | 1.0950 | 1.0528 |
| `B_VIDA_2lvl` | 3.187500 | 0.187624 | 0.178421 | **0.035221** | **0.032667** | 0.7571 | 0.6986 |
| `C1_H256_RTN_g64` | 3.250000 | 0.215237 | 0.215167 | **0.046520** | **0.046759** | 1.0000 | 1.0000 |
| `C1b_DH256_RTN_g64` | 3.250000 | 0.214931 | 0.215073 | **0.046175** | **0.047190** | 0.9926 | 1.0092 |
| `C2_H256_VIDA_2lvl` | 3.187500 | 0.178417 | 0.175635 | **0.031815** | **0.031321** | 0.6839 | 0.6698 |
| `C2b_DH256_VIDA_2lvl` | 3.187500 | 0.178234 | 0.175735 | **0.031574** | **0.031484** | 0.6787 | 0.6733 |
| `D1_H256_VIDA_LloydMaxGauss` | 3.187561 | 0.170688 | 0.168693 | **0.029230** | **0.029071** | 0.6283 | 0.6217 |
| `D2_H256_VIDA_BoseGSM` | 3.187561 | 0.179369 | 0.178375 | **0.032370** | **0.032194** | 0.6958 | 0.6885 |
| `D2b_H256_VIDA_Bose3D` | 3.187561 | 0.171912 | 0.170549 | **0.029544** | **0.029632** | 0.6351 | 0.6337 |
| `D2c_H256_VIDA_Laplace` | 3.187561 | 0.173373 | 0.172176 | **0.030112** | **0.030066** | 0.6473 | 0.6430 |
| `E1_H256_BoseHarmonic_2x8_Unif` | 3.156250 | 0.193507 | 0.191320 | **0.037597** | **0.037434** | 0.8082 | 0.8006 |
| `E1b_H256_BoseHarmonic_2x8_CB` | 3.156311 | 0.184721 | 0.183041 | **0.033971** | **0.033962** | 0.7302 | 0.7263 |
| `E2_H256_Geo4_1x16_Unif` | 3.203491 | 0.160278 | 0.160130 | **0.025688** | **0.026026** | 0.5522 | 0.5566 |
| `E2b_H256_Geo4_1x16_CB` | 3.203552 | 0.150569 | 0.150506 | **0.022630** | **0.022924** | 0.4865 | 0.4903 |
| `E3_H256_Compact4_1x8_Unif` | 3.246277 | 0.154467 | 0.154403 | **0.023856** | **0.024278** | 0.5128 | 0.5192 |
| `E3b_H256_Compact4_1x8_CB` | 3.246338 | 0.147145 | 0.147104 | **0.021765** | **0.021949** | 0.4679 | 0.4694 |
| `E3c_DH256_Compact4_1x8_CB` | 3.246338 | 0.147087 | 0.147110 | **0.021666** | **0.021901** | 0.4657 | 0.4684 |

**Comparación `M0..M3` vs `M4_embed_vocab` (`[MEDIDO]`):** En los esquemas `2x256` (`B`, `C2`, `D1`), `M4_embed_vocab` obtiene incluso menor error funcional normalizado que la mediana de `M0..M3` (`0.031321` vs `0.031815` en `C2`) porque `M4_embed_vocab` tiene la menor variabilidad de normas entre filas de todo el banco (`row_norm_cv = 0.1260`, `adj_row_norm_ratio_p95 = 1.3731` frente a `1.6050–1.9735` en `M0, M2, M3`). Cuando se elimina el acoplamiento entre pares de filas en `E2` y `E3` (`1x256`), todas las matrices convergen a un error relativo de pesos extraordinariamente uniforme (`weight_rel_l2 = 0.14705` a `0.14724` en las 5 matrices para `E3b`, equivalente a un SQNR empírico de **`16.65 dB`** a `3.2463 bpw`, ¡superior incluso al techo escalar asintótico de Lloyd-Max sin adaptación local de escala de `14.62 dB`!). `[MEDIDO]` `[DEMOSTRADO]`

### 6.3 Matriz completa de razones exactas de ganancia (`error(fila) / error(columna)` en `GM(func_mse_mean)`) `[MEDIDO]`

Valores `> 1.0000x` indican cuántas veces **menor** es el error del método de la columna respecto al método de la fila (`06_hypotheses_and_gains.json`):

| Base (fila) \ Destino (col) | `A` | `B` | `C1` | `C2` | `D1` | `D2` | `E1` | `E1b` | `E2b` | `E3` | `E3b` | `E3c` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A`** (`A_RTN_g64`) | 1.0000x | 1.4791x | 1.0869x | 1.5839x | 1.7219x | 1.5614x | 1.3389x | 1.4784x | 2.2421x | 2.1154x | 2.3285x | 2.3361x |
| **`B`** (`B_VIDA_2lvl`) | 0.6761x | 1.0000x | 0.7349x | 1.0709x | 1.1642x | 1.0557x | 0.9052x | 0.9996x | 1.5159x | 1.4302x | 1.5743x | 1.5794x |
| **`C1`** (`C1_H256_RTN_g64`) | 0.9200x | 1.3608x | 1.0000x | 1.4572x | 1.5842x | 1.4365x | 1.2318x | 1.3602x | 2.0628x | 1.9462x | 2.1423x | 2.1492x |
| **`C2`** (`C2_H256_VIDA_2lvl`) | 0.6314x | 0.9338x | 0.6863x | 1.0000x | 1.0872x | 0.9858x | 0.8454x | 0.9334x | 1.4156x | 1.3356x | 1.4702x | 1.4749x |
| **`D1`** (`D1_H256_VIDA_LloydMaxGauss`) | 0.5807x | 0.8590x | 0.6312x | 0.9198x | 1.0000x | 0.9068x | 0.7776x | 0.8586x | 1.3021x | 1.2285x | 1.3523x | 1.3567x |
| **`D2`** (`D2_H256_VIDA_BoseGSM`) | 0.6404x | 0.9473x | 0.6961x | 1.0144x | 1.1028x | 1.0000x | 0.8575x | 0.9469x | 1.4359x | 1.3548x | 1.4913x | 1.4961x |
| **`E1`** (`E1_H256_BoseHarmonic_2x8_Unif`) | 0.7469x | 1.1047x | 0.8118x | 1.1829x | 1.2861x | 1.1662x | 1.0000x | 1.1042x | 1.6746x | 1.5799x | 1.7391x | 1.7447x |
| **`E1b`** (`E1b_H256_BoseHarmonic_2x8_CB`) | 0.6764x | 1.0004x | 0.7352x | 1.0713x | 1.1647x | 1.0561x | 0.9056x | 1.0000x | 1.5165x | 1.4308x | 1.5750x | 1.5801x |
| **`E2b`** (`E2b_H256_Geo4_1x16_CB`) | 0.4460x | 0.6597x | 0.4848x | 0.7064x | 0.7680x | 0.6964x | 0.5972x | 0.6594x | 1.0000x | 0.9435x | 1.0385x | 1.0419x |
| **`E3`** (`E3_H256_Compact4_1x8_Unif`) | 0.4727x | 0.6992x | 0.5138x | 0.7487x | 0.8140x | 0.7381x | 0.6329x | 0.6989x | 1.0599x | 1.0000x | 1.1007x | 1.1043x |
| **`E3b`** (`E3b_H256_Compact4_1x8_CB`) | 0.4295x | 0.6352x | 0.4668x | 0.6802x | 0.7395x | 0.6706x | 0.5750x | 0.6349x | 0.9629x | 0.9085x | 1.0000x | 1.0032x |
| **`E3c`** (`E3c_DH256_Compact4_1x8_CB`) | 0.4281x | 0.6331x | 0.4653x | 0.6780x | 0.7371x | 0.6684x | 0.5732x | 0.6329x | 0.9598x | 0.9055x | 0.9968x | 1.0000x |

---

## 7. Viabilidad práctica en inferencia: modelo analítico y latencia CPU de `FWHT_256`

En inferencia lineal $Y = X W^\top$, si los pesos se almacenan cuantizados en el dominio rotado $\widehat{W'} \approx W H_{256}$, gracias a la ortogonalidad $H_{256}^\top H_{256} = I_{256}$ se cumple la identidad exacta: `[DEMOSTRADO]`
$$X \widehat{W}^\top = X \left(\widehat{W'} H_{256}^\top\right)^\top = (X H_{256}) (\widehat{W'})^\top.$$
Por tanto, **no se rota la matriz de pesos en tiempo de inferencia**: basta aplicar `FWHT_256` una sola vez al vector o lote de activaciones $X \in \mathbb{R}^{B \times 2048}$ (`8` bloques independientes de `256` por token). `[DEMOSTRADO]`

### 7.1 Contabilidad analítica exacta de FLOPs y memoria (`K = 2048, M = 1024`) `[EXACTO]`

| Magnitud analítica | Lote `B = 1` (`[1, 2048]`) | Lote `B = 32` (`[32, 2048]`) | Observación técnica |
|---|---:|---:|---|
| Bloques de tamaño `256` | `8` | `256` | `8` bloques por fila (`2048 / 256`) |
| Sumas/restas mariposa (`FWHT_256`) | `16,384` | `524,288` | $B \cdot 8 \cdot (256 \log_2 256) = 16{,}384\,B$ |
| Escalados finales ($\times 0.0625$) | `2,048` | `65,536` | Fusionados en la última etapa radix-4 |
| **FLOPs totales `FWHT_256` (`H_256`)** | **`18,432`** | **`589,824`** | `20,480 B` si incluye signos `D` (`+2,048 B`) |
| Tráfico mínimo L1/L2 (lectura + escritura FP32) | `16,384 B` (`16 KB`) | `524,288 B` (`512 KB`) | `8 KB` entrada (`L1`) para `B=1`; `256 KB` (`L2`) para `B=32` |
| Intensidad aritmética (`FLOP / byte`) | `1.125 FLOP/B` | `1.125 FLOP/B` | Operación residente en caché L1/L2 |
| FLOPs de `X @ W.T` (`[B, 2048] x [2048, 1024]`) | `4,194,304` | `134,217,728` | $2 \cdot B \cdot 1024 \cdot 2048$ |
| **Razón exacta de FLOPs `FWHT_256 / GEMM`** | **`0.4395%`** | **`0.4395%`** | $9 / 2048 = 0.00439453125$ exacto |

### 7.2 Latencia medida en CPU (`Intel64 Family 6 Model 158`, máx. 2 hilos, `05_fwht_latency.json`) `[MEDIDO]`

El kernel C (`fwht_bench.c`) implementa `FWHT_256` en 4 etapas **radix-4** sobre un búfer alineado a 32 bytes (`1 KB` en L1/registros YMM AVX2), compilado con `clang 23.1.6 -O3 -march=native -ffast-math`:

| Implementación medida | Lote `[1, 2048]` mediana (`p10` – `p90`) | Lote `[32, 2048]` mediana (`p10` – `p90`) | `%` vs `X @ W.T` (`B=1`) | `%` vs `X @ W.T` (`B=32`) | Rendimiento efectivo |
|---|---:|---:|---:|---:|---:|
| **C `clang -O3` nativo (QPC, 1 hilo)** | **`1.212 µs`** (`1.104` – `1.654 µs`) | **`42.380 µs`** (`39.530` – `57.945 µs`) | **`0.271%`** | **`1.589%`** | `15.21` / `13.92 GFLOP/s` |
| C `clang -O3` vía `Python ctypes` (`H_256`) | `10.800 µs` (`6.815` – `16.305 µs`) | `70.870 µs` (`53.370` – `81.030 µs`) | `2.413%` | `2.658%` | Incluye frontera FFI Python |
| C `clang -O3` vía `Python ctypes` (`D H_256`) | `25.230 µs` (`17.480` – `34.060 µs`) | `96.570 µs` (`65.520` – `114.160 µs`) | `5.637%` | `3.622%` | Signos `D` + `FWHT_256` + FFI |
| Python + NumPy puro (8 etapas mariposa) | `158.940 µs` (`105.680` – `209.740 µs`) | `2,847.567 µs` (`1,992.0` – `3,864.8 µs`) | `35.509%` | `106.790%` | Dominado por copias temporales Python |
| **Referencia `X @ W.T` FP32 (NumPy/BLAS, 2 hilos)** | **`447.600 µs`** (`278.840` – `730.680 µs`) | **`2,666.520 µs`** (`2,110.74` – `3,150.00 µs`) | `100.000%` | `100.000%` | `9.37` / `50.33 GFLOP/s` |

**Conclusión de viabilidad práctica (`[MEDIDO]`):** En código nativo compilado, `FWHT_256` añade apenas **`1.21 µs`** en decodificación token a token (`0.27%` de una proyección FP32 `1024x2048`, y una fracción aún más pequeña frente a la lectura de `851 KB` de pesos cuantizados desde RAM cuando el modelo supera la caché L3). En cambio, ejecutar las 8 etapas mariposa en NumPy interpretado cuesta `131x` más (`158.9 µs`), confirmando que la fusión radix-4 en caché L1 es indispensable y completamente viable. `[MEDIDO]` `[ESPECULATIVO: en un kernel GPU o CPU INT3/FP16 fusionado de extremo a extremo, la rotación de entrada X puede fusionarse con la normalización previa RMSNorm/LayerNorm eliminando incluso la escritura intermedia en RAM]`.

---

## 8. Contraste estricto de las hipótesis selladas (`H1..H6`)

Contraste directo, sin suavizar ni reinterpretar ningún umbral fijado en `HIPOTESIS-SELLADAS.md` (`06_hypotheses_and_gains.json`): `[MEDIDO]` `[EXACTO]`

| ID | Condición cuantitativa sellada a priori | Valor medido exacto | Veredicto estricto | Explicación técnica honesta |
|---|---|---|---:|---|
| **H1** | $\dfrac{\mathrm{GM}_{M0..M4}(\mathrm{func\_mse\_mean}[C1])}{\mathrm{GM}_{M0..M4}(\mathrm{func\_mse\_mean}[A])} \le 0.8500$ | **`0.920015`** (`0.046625 / 0.050679`, reducción `8.00%`) | **FALLA** | Sobreestimamos la leptocurtosis media del banco: aunque `M1_mlp_down` cae `-14.72%` (`-17.57%` con `D H_256`) y `M0` cae `-13.40%`, `M2`, `M3` y `M4` ya tenían curtosis cruda baja (`0.49`–`1.46`) y solo mejoraron `2.92%`–`5.02%`. |
| **H2** | $\dfrac{\mathrm{Med}_{M0..M3}(\mathrm{func\_mse\_mean}[C2])}{\mathrm{Med}_{M0..M3}(\mathrm{func\_mse\_mean}[C1])} \le 0.9000$ | **`0.683903`** (`0.031815 / 0.046520`, reducción `31.61%`) | **CUMPLE** | Supera por más de `3x` la reducción mínima predicha (`31.61%` vs `10.0%`), ahorrando además `0.0625 bpw` (`3.1875` vs `3.2500 bpw`). |
| **H3** | $\dfrac{\mathrm{GM}_{M0..M4}(\mathrm{func\_mse\_mean}[D1])}{\mathrm{GM}_{M0..M4}(\mathrm{func\_mse\_mean}[C2])} \le 0.8800$ | **`0.919818`** (`0.029432 / 0.031997`, reducción `8.02%`) | **FALLA** | `D1` mejora consistentemente las 5 matrices (`-7.8%` a `-8.9%`), pero no alcanza `-12.0%` dentro de `VIDA_2lvl` porque `s_hi = max(|w_g|)/7` queda anclado al extremo de `512` muestras (`~3.53 sigma`) en vez del umbral libre de saturación de Lloyd-Max (`2.152 sigma`). Cuando la escala local se adapta por tile en `E2b` vs `E2`, el mismo codebook `D1` logra `0.8756` (`-12.44%`). |
| **H4** | `bpw(E_best) <= 3.2500` **y** `E_best / C1 <= 0.7200` **y** `E_best / E1_unif <= 0.9000` | `bpw = 3.246338`, **`E3b / C1 = 0.466792`** (`-53.32%`), **`E3b / E1 = 0.575007`** (`-42.50%`) | **CUMPLE** | Ambas cotas se cumplen holgadamente tanto en `E3b` (`3.2463 bpw`) como incluso en `E2b` (`3.2036 bpw`, donde `E2b / C1 = 0.4848` y `E2b / E1 = 0.5972`), confirmando que el desacoplamiento por fila y una escalera geométrica/compacta calibrada aplastan a la escalera armónica rígida `1/m`. |
| **H5** | `FWHT_256` (`clang -O3`): `med([1,2048]) < 25 µs`, `med([32,2048]) < 250 µs`, y ambas `< 10%` de `X @ W.T` FP32 | **`1.212 µs`**, **`42.380 µs`**, **`0.271%`** y **`1.589%`** | **CUMPLE** | Las cuatro condiciones simultáneas se cumplen por más de un orden de magnitud en latencia absoluta y entre `6x` y `36x` en porcentaje frente a `X @ W.T`. |
| **H6** | $\mathrm{GM}_{M0..M4}(\mathrm{func\_mse\_mean}[D1]) < \mathrm{GM}_{M0..M4}(\mathrm{func\_mse\_mean}[D2])$ | **`0.029432 < 0.032457`** (`D1 / D2 = 0.906786`) | **CUMPLE** | `LloydMax_Gauss` (`D1`, $\kappa=3.0$) supera a `Bose_GSM` (`D2`, $\kappa=8.57$) en **las 5 matrices sin excepción**, confirmando la gaussificación por bloques de `H_256` + condicionamiento de escala. |

---

## 9. Inventario completo de evidencia conservada en el sobre (`caja-01`)

De conformidad con `PACTO.md` (regla 2) y `encargo.txt` (línea 64), se conservan intactos todos los scripts, binarios y archivos JSON/CSV generados: `[EXACTO]`
- `HIPOTESIS-SELLADAS.md` y `HIPOTESIS-SELLADAS.md.sha256` — predicciones pre-registradas a ciegas y su sello SHA-256 (`00_seal_hypotheses.py`).
- `01_verify_input_seal.py` y `01_input_verification.json` — auditoría criptográfica inicial de `material/` y entorno CPU/Clang.
- `02_derive_codebooks.py` y `02_codebooks.json` — derivación analítica/numérica de `D1_LloydMax_Gauss`, `D2_Bose_GSM`, `D2b_Bose3D_Proj` y `D2c_Laplace` en FP64 y FP16.
- `quant_methods.py` — implementaciones exactas de `H_256`, `FWHT_256`, `D H_256`, `RTN_g64`, `VIDA_2lvl` (vectorizado y fuerza bruta), `E1`, `E2`, `E3` (MCKP + codificador/decodificador de paquetes de `831` bits) y contabilidad de bits.
- `03_validate_implementations.py` y `03_validation_report.json` — pruebas de ortogonalidad, paridad fuerza bruta (`0` discrepancias), flujo de bits `E3` (`0` discrepancias), cuadratura Gauss-Legendre y `bpw <= 3.2500`.
- `04_run_experiments.py`, `04_experiment_results.json` y `04_experiment_results.csv` — mediciones reproducibles completas sobre `M0..M4` para las 17 variantes.
- `fwht_bench.c`, `fwht_bench.dll`, `05_bench_fwht_latency.py` y `05_fwht_latency.json` — kernel C radix-4 compilado con `clang -O3` y mediciones de latencia QPC/`perf_counter`.
- `06_contrast_hypotheses_and_tables.py` y `06_hypotheses_and_gains.json` — verificación automática de sellos, veredictos `H1..H6` y matriz de razones de ganancia.
- `07_generate_markdown_tables.py` y `07_tables_snippet.md` — formateo determinista de tablas desde JSON sin transcripción manual.
- `RESULTADO.md` — este informe final completo.
