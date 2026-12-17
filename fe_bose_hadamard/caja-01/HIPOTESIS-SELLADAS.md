# Hipótesis Selladas — `caja-01` (`fe_bose_hadamard`)

**Fecha de sellado:** 2026-12-17 (antes de inspeccionar `material/`, programar experimentos o ejecutar cualquier medición).  
**Protocolo:** Redactado íntegramente a ciegas respecto al contenido numérico de `material/M0..M4` y `material/metadata.json`, en cumplimiento estricto de `PACTO.md` y `encargo.txt`.

---

## Convenciones de evaluación fijadas a priori

Para evitar cualquier grado de libertad post-hoc al contrastar las hipótesis:
- `geomean(metric[X])` denota la media geométrica exacta sobre las 5 matrices `M0_linear_qkv`, `M1_mlp_down`, `M2_full_q`, `M3_mlp_up`, `M4_embed_vocab`.
- `median_lin(metric[X])` denota la mediana exacta sobre las 4 matrices lineales `M0..M3`.
- En `C1`, `C2`, `D1`, `D2` y `E`, la rotación base para contraste de hipótesis es `H_256` determinista ortonormal de Sylvester (`H_256 @ H_256.T = I_256`), salvo que se indique explícitamente; `D H_256` (semilla `303`) se medirá y reportará adicionalmente.
- En **D2 (`Bose_GSM`)**, fijamos a priori como densidad canónica 1D sin parámetros libres la mezcla gaussiana isotrópica de escalas armónicas Bose $X = \frac{\sqrt{2E}}{M} G$ ($G \sim \mathcal{N}(0,1)$, $E \sim \mathrm{Exp}(1)$, $P(M=m) = \frac{6}{\pi^2 m^2}$ para $m \ge 1$), cuya densidad marginal 1D es:
  $$f_{\mathrm{Bose\text{-}GSM}}(z) = -\frac{3}{\pi^2}\ln\!\left(1 - e^{-|z|}\right) = \frac{3}{\pi^2}\sum_{m=1}^{\infty} \frac{1}{m} e^{-m|z|}$$
  cuya derivada radial (núcleo de proyección isotrópica 3D) es exactamente $-\frac{d}{dz}f_{\mathrm{Bose\text{-}GSM}}(z) = \frac{3}{\pi^2}\frac{1}{e^z - 1} = \frac{3}{\pi^2}\sum_{m \ge 1} e^{-mz}$ para $z > 0$ (curtosis exacta $\kappa = 60/7 \approx 8.5714$), cuyos 8 niveles óptimos simétricos Lloyd-Max se normalizan a $c_3 = 7.0$. (En `RESULTADO.md` se documentarán además como sensibilidad las variantes sin parámetros de proyección Bose 3D $\kappa \approx 5.07$ y Laplace $\kappa = 6.0$, pero `H6` se juzga estrictamente con $f_{\mathrm{Bose\text{-}GSM}}$).

---

## Predicciones cuantitativas falsables

### Hipótesis H1 — Ganancia funcional de `H_256` sobre `RTN_g64` (`C1` vs `Control A`)
- **Fundamento teórico:** La rotación ortogonal por bloques `H_256` dispersa outliers de pesos concentrados en columnas y desacopla el error de cuantización frente a los canales de activación de cola pesada (`X_heavy`, `df = 3`), reduciendo el factor de cresta en grupos de 64 columnas al mismo presupuesto exacto (`3.2500 bpw`).
- **Predicción cuantitativa:**
  $$\frac{\mathrm{geomean}_{M0..M4}(\mathrm{func\_mse\_mean}[C1])}{\mathrm{geomean}_{M0..M4}(\mathrm{func\_mse\_mean}[\mathrm{Control\_A}])} \le 0.8500$$
  (reducción de al menos **15.0%** en error funcional relativo medio).
- **Criterio estricto de FALLA:** `FALLA` si la razón anterior es `> 0.8500`.

### Hipótesis H2 — Superioridad de `H256 + VIDA_2lvl` sobre `H256 + RTN_g64` a menor tasa de bits (`C2` vs `C1`)
- **Fundamento teórico:** Incluso sobre coordenadas gaussificadas por `H_256`, en un grupo de 512 muestras solo ~2–3% superan `~2.25 sigma` mientras el máximo de 512 muestras ronda `~3.53 sigma`. Al aislar hasta 16 tiles `2x4` (`<= 25%`) en `s_hi` y cuantizar el `>= 75%` restante con `s_lo = rho * s_hi`, `VIDA_2lvl` (`3.1875 bpw`) reduce la varianza granular respecto a `RTN_g64` (`3.2500 bpw`, donde `max` de 64 muestras ronda `~2.80 sigma`).
- **Predicción cuantitativa:** En las capas lineales `M0..M3` (donde filas adyacentes tienen escalas comparables):
  $$\frac{\mathrm{median}_{M0..M3}(\mathrm{func\_mse\_mean}[C2])}{\mathrm{median}_{M0..M3}(\mathrm{func\_mse\_mean}[C1])} \le 0.9000$$
  (reducción de al menos **10.0%** usando `0.0625 bpw` menos).
- **Criterio estricto de FALLA:** `FALLA` si la razón anterior es `> 0.9000`.

### Hipótesis H3 — Reducción de error mediante codebook no uniforme `LloydMax_Gauss` sin costo por grupo (`D1` vs `C2`)
- **Fundamento teórico:** Sustituir la rejilla impar uniforme `{-7,-5,-3,-1,+1,+3,+5,+7}` por los 8 niveles simétricos Lloyd-Max de $\mathcal{N}(0,1)$ normalizados a `c3 = 7.0` (`D1`, tabla global única de 16 bytes, `0` bits extra por grupo) concentra resolución en la región central de alta densidad tanto en los tiles `s_lo` (donde `rho` auto-calibra la escala efectiva) como en los 7 pesos no-extremos dentro de cada tile `s_hi`.
- **Predicción cuantitativa:**
  $$\frac{\mathrm{geomean}_{M0..M4}(\mathrm{func\_mse\_mean}[D1])}{\mathrm{geomean}_{M0..M4}(\mathrm{func\_mse\_mean}[C2])} \le 0.8800$$
  (reducción de al menos **12.0%** frente a `C2` a la misma tasa por grupo).
- **Criterio estricto de FALLA:** `FALLA` si la razón anterior es `> 0.8800`.

### Hipótesis H4 — Cascada multiescala calibrada frente a `C1` y frente a escalera armónica Bose rígida `1/m` (`Variante E`)
- **Fundamento teórico:** La adaptación de ganancia por tile pequeño (`R^8` o `R^16`) con 3–4 escalas por grupo y codebook no uniforme explota la fluctuación empírica del máximo local (`E[M_8^2] ≈ 3.74` vs `E[M_64^2] ≈ 7.98`), superando ampliamente a `C1` (`H256 + RTN_g64`) dentro del techo estricto `bpw <= 3.2500` (contando cada bit real, incluida cualquier tabla global). En cambio, una escalera armónica rígida `s_m = fp16(s_hi / m)` (`m in {1,2,3,4}`) sobre tiles `2x8` tras `H_256` deja un hueco excesivo entre `1.0 * s_hi` y `0.5 * s_hi` donde cae la mayoría de los máximos locales gaussianos, desaprovechando los niveles `m = 3, 4`.
- **Predicción cuantitativa (doble condición simultánea):** La mejor variante multiescala `E_best` (con `bpw <= 3.2500` estricto) cumplirá simultáneamente:
  1. $\dfrac{\mathrm{geomean}_{M0..M4}(\mathrm{func\_mse\_mean}[E_{\mathrm{best}}])}{\mathrm{geomean}_{M0..M4}(\mathrm{func\_mse\_mean}[C1])} \le 0.7200$ (reducción $\ge 28.0\%$ frente a `C1`), **y**
  2. $\dfrac{\mathrm{geomean}_{M0..M4}(\mathrm{func\_mse\_mean}[E_{\mathrm{best}}])}{\mathrm{geomean}_{M0..M4}(\mathrm{func\_mse\_mean}[E_{\mathrm{bose\_armonica\_2x8\_unif}}])} \le 0.9000$ (reducción $\ge 10.0\%$ frente a la escalera armónica rígida `s_m = fp16(s_hi / m)`, `m=1..4`, tiles `2x8`, rejilla uniforme).
- **Criterio estricto de FALLA:** `FALLA` si `bpw(E_best) > 3.2500` o si falla cualquiera de las dos desigualdades anteriores.

### Hipótesis H5 — Viabilidad práctica de latencia de `FWHT_256` en inferencia CPU
- **Fundamento teórico:** `FWHT_256` sobre `K = 2048` (`8` bloques de `256`) requiere exactamente `16,384` sumas/restas + `2,048` escalados = `18,432` FLOPs por vector `[1, 2048]` (`0.439%` de los `4,194,304` FLOPs de un GEMV `1024 x 2048`) y opera íntegramente en caché L1 (`8 KB`) para lote 1 y L2 (`256 KB`) para lote 32.
- **Predicción cuantitativa:** En CPU local (`<= 2` hilos), `FWHT_256` compilada con `clang -O3` alcanzará:
  1. Mediana de latencia `< 25.0 us` para entrada `[1, 2048]` FP32,
  2. Mediana de latencia `< 250.0 us` para entrada `[32, 2048]` FP32, y
  3. Latencia `< 10.0%` de la mediana de tiempo en CPU de la multiplicación `X @ W.T` FP32 (`W` de `1024 x 2048` en NumPy/BLAS con 2 hilos) tanto para lote `1` como para lote `32`.
- **Criterio estricto de FALLA:** `FALLA` si cualquiera de las tres cotas anteriores se incumple.

### Hipótesis H6 — `LloydMax_Gauss` (`D1`) supera a `Bose_GSM` (`D2`) tras rotación `H_256` y condicionamiento `VIDA_2lvl`
- **Fundamento teórico:** Aunque los pesos crudos tengan colas pesadas, la mezcla ortogonal `H_256` sobre bloques de 256 columnas aproxima la marginal intra-fila a una gaussiana ($\kappa \approx 3$) y `VIDA_2lvl` absorbe la heterogeneidad residual entre tiles extremos (`s_hi`) y cuerpo (`s_lo`). Por ello, la densidad `Bose_GSM` ($\kappa = 60/7 \approx 8.57$) sobre-comprime los niveles internos hacia cero y abre una brecha excesiva hacia `c3 = 7.0`.
- **Predicción cuantitativa:**
  $$\mathrm{geomean}_{M0..M4}(\mathrm{func\_mse\_mean}[D1]) < \mathrm{geomean}_{M0..M4}(\mathrm{func\_mse\_mean}[D2])$$
- **Criterio estricto de FALLA:** `FALLA` si $\mathrm{geomean}_{M0..M4}(\mathrm{func\_mse\_mean}[D1]) \ge \mathrm{geomean}_{M0..M4}(\mathrm{func\_mse\_mean}[D2])$.
