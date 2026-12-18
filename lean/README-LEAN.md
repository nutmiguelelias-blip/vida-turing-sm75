# Formalización en Lean 4.36.0 — Dualidad Hadamard de VIDA-Turing v0.4 / ANTIVIDA
# Lean 4.36.0 Formalization — VIDA-Turing v0.4 / ANTIVIDA Hadamard Duality

**Co-creador y Orquestador / Co-creator & Orchestrator:** Miguel Elías Flores  
**Archivo formal / Formal proof file:** [`antivida_hadamard_duality.lean`](./antivida_hadamard_duality.lean)  
**Toolchain:** Lean `v4.36.0` (núcleo puro de Lean 4, **0 dependencias externas / 0 Mathlib**, aritmética entera exacta `Int`, **0 `Float`**, **0 `sorry`**)

---

## 1. Guía en Español

### ¿Qué demuestra este archivo y cómo conecta con la GTX 1650 (`sm_75`)?

En los experimentos reales sobre `Qwen/Qwen3.5-4B` residente en los `4 GB` de una **NVIDIA GeForce GTX 1650 (`TU117`, `sm_75`)** a exactamente `1 774 961 776` bytes (`1,6531 GiB`, **`0` bytes extra** respecto a `v3`, `26,37 tok/s` a `40,46 W`), aparecieron tres fenómenos físicos contundentes:

1. **Ceguera de los cuantizadores diagonales en el dominio Hadamard:** al rotar pesos y activaciones por bloques Walsh-Hadamard $H_{256}$ ($|H_{k,j}| = 1/16$), ponderar columnas solo por la diagonal del Hessiano (`AW-E2b`) apenas mejoró `+2,00 %` sobre `v3`.
2. **Ganancia masiva por correlación fuera de la diagonal (`ANTIVIDA-B256`):** la compensación regresiva Cholesky-Schur por bloques $256 \times 256$ redujo el error funcional `MSE_Y` en **`+54,91 %`** geométrico sobre las 7 capas auditadas (`7/7` victorias) y redujo la divergencia `KL` de 32 capas en **`-43,3 %`** (`0,33510 → 0,18994` en `TEST-A`) y la perplejidad en `TEST-B` de `20,6381 → 17,1013` (frente a `15,8452` en `BF16`).
3. **La Paradoja Dual de ANTIVIDA:** en las `7/7` capas de `ANTIVIDA-B256`, el error cuadrático de los pesos `MSE_W` **aumentó deliberadamente** (`+15 %` a `+67 %`) al mismo tiempo que el error funcional real de salida `MSE_Y` **cayó drásticamente** (`-13,85 %` a `-93,95 %`).

[`antivida_hadamard_duality.lean`](./antivida_hadamard_duality.lean) certifica formalmente por qué ocurre cada uno de estos tres hechos sin aproximaciones de punto flotante:

| Pilar | Teoremas principales en Lean 4.36.0 | Significado matemático exacto |
|---|---|---|
| **1. Aplanamiento diagonal Hadamard** | `hadamard_diagonal_flattening`, `hadamard_diagonal_column_invariant`, `hadamard_diagonal_outlier_blindness` | Para cualquier perfil de varianzas $\sigma^2 \in \mathbb{Z}^n$ y cualquier matriz de signos $H_{k,j}^2 = 1$, toda entrada diagonal rotada $\sum_k \sigma_k^2 H_{k,j}^2$ es idéntica a la traza total $\sum_k \sigma_k^2$, sin depender de la columna $j$. Un *outlier* extremo produce exactamente la misma diagonal rotada que una distribución plana de igual energía. |
| **2. Transferencia del *outlier* fuera de la diagonal** | `hadamard_spike_to_offdiag`, `hadamard_spike_offdiag_nonzero` | Si $\sigma_k^2 = s + \delta \cdot \mathbf{1}_{k = k_0}$ y las columnas $i \neq j$ de $H$ son ortogonales ($\sum_k H_{k,i} H_{k,j} = 0$), el fondo isotrópico $s$ se anula por completo y la covarianza rotada fuera de la diagonal vale exactamente $\delta \cdot H_{k_0,i} H_{k_0,j}$, cuyo cuadrado es $\delta^2 > 0$ para todo par $i \neq j$: el **100 % de la anisotropía del canal *outlier* migra a las correlaciones fuera de la diagonal**. |
| **3. Cancelación óptima de Schur** | `antivida_schur_completion_scaled`, `antivida_schur_optimal_cancellation` | Completa cuadrados de forma exacta en $\mathbb{Z}$: $c(a d_0^2 - 2 b d_0 u + c u^2) = (ac - b^2)d_0^2 + (cu - b d_0)^2$. Prueba que el anti-error regresivo $v = c \cdot \Delta w_1 = b d_0$ es el **único mínimo global** y reduce estrictamente el costo funcional frente a no compensar ($v = 0$) en exactamente $b^2 d_0^2 > 0$ siempre que $b \neq 0$ y $d_0 \neq 0$. |
| **4. Paradoja Dual de ANTIVIDA** | `antivida_dual_paradox`, `antivida_dual_paradox_unscaled` | Con $c > 0, b \neq 0, d_0 \neq 0$, inyectar el anti-error óptimo $v = b d_0$ **incrementa estrictamente** la norma cuadrática escalada del error en pesos de $c^2 d_0^2$ a $(c^2 + b^2)d_0^2$, mientras **reduce estrictamente** el error funcional de salida en la misma magnitud exacta $b^2 d_0^2 > 0$. *(Nota de honestidad científica: el residuo de Schur $(ac - b^2)d_0^2$ permanece $> 0$ cuando $ac > b^2$; ANTIVIDA reduce drásticamente la pérdida funcional a `0` bytes extra, pero no afirma pérdida cero / `KL = 0`.)* |
| **5. Instancias Walsh-Hadamard verificadas** | `hadamard4_is_scaled_hadamard`, `hadamard8_is_scaled_hadamard`, `hadamard8_concrete_outlier_witness`, `antivida_concrete_dual_paradox_witness` | Construye explícitamente $H_4$ y $H_8$ mediante paridad de bits y verifica en el kernel de Lean (`decide`, sin `native_decide`) tanto $H_{k,j}^2 = 1$ como ortogonalidad de columnas, además de testigos numéricos concretos ($s=1, \delta=100$ en $H_8$ y $a=108, b=100, c=108, d_0=3$). |

---

## 2. English Guide

### What this formalization proves and how it maps to GPU measurements

In live measurements on `Qwen/Qwen3.5-4B` running 100% resident inside the `4 GB` VRAM of an **NVIDIA GeForce GTX 1650 (`TU117`, `sm_75`)** at `1,774,961,776` bytes (`1.6531 GiB`, **`0` extra bytes** over `v3`, `26.37 tok/s` at `40.46 W`), three empirical facts stood out:

1. **Near-blindness of diagonal activation weighting after Hadamard rotation:** in the `FWHT_256` domain, diagonal Hessian weighting (`AW-E2b`) improved functional `MSE_Y` by only `+2.00%` over `v3`.
2. **Large gain from off-diagonal Cholesky-Schur compensation (`ANTIVIDA-B256`):** blockwise $256 \times 256$ regressive error cancellation cut geometric-mean functional `MSE_Y` by **`+54.91%`** across `7/7` layers and reduced full 32-layer `KL` divergence by **`-43.3%`** (`0.33510 → 0.18994` on `TEST-A`) and `TEST-B` perplexity from `20.6381 → 17.1013` (`BF16 = 15.8452`), with zero format change and zero extra bytes.
3. **The ANTIVIDA Dual Paradox:** across `7/7` layers in `ANTIVIDA-B256`, weight-space error `MSE_W` **strictly increased** (`+15%` to `+67%`) while actual layer output error `MSE_Y` **strictly decreased** (`-13.85%` to `-93.95%`).

[`antivida_hadamard_duality.lean`](./antivida_hadamard_duality.lean) provides machine-checked proofs of all four underlying algebraic theorems plus concrete Walsh-Hadamard witnesses in pure Lean 4.36.0 core (`Int` arithmetic, zero `Float`, zero `Mathlib`):

1. **`hadamard_diagonal_flattening`** (& corollaries `hadamard_diagonal_column_invariant`, `hadamard_diagonal_outlier_blindness`): proves $\sum_k \sigma_k^2 H_{k,j}^2 = \sum_k \sigma_k^2$ for every column $j$ whenever $H_{k,j} \in \{-1, +1\}$, so diagonal quantizers in the Hadamard domain cannot distinguish a severe outlier channel from flat variance.
2. **`hadamard_spike_to_offdiag`** (& `hadamard_spike_offdiag_nonzero`): proves that for background variance $s$ plus an outlier spike $\delta$ at channel $k_0$, column orthogonality cancels $s$ and yields $(H^\top \mathrm{diag}(\sigma^2) H)_{i,j} = \delta H_{k_0,i} H_{k_0,j}$ for all $i \neq j$, whose square is $\delta^2 > 0$ whenever $\delta \neq 0$. Thus 100% of excess outlier anisotropy moves into off-diagonal Hessian correlations.
3. **`antivida_schur_optimal_cancellation`** (& `antivida_schur_completion_scaled`): proves the exact integer completion-of-squares identity $c(a d_0^2 - 2 b d_0 u + c u^2) = (ac - b^2)d_0^2 + (cu - b d_0)^2$, establishing that regressive anti-error $v = c \cdot \Delta w_1 = b d_0$ is the unique global minimizer and strictly lowers functional cost below uncompensated quantization ($v = 0$) by $b^2 d_0^2 > 0$.
4. **`antivida_dual_paradox`** (& `antivida_dual_paradox_unscaled`): proves that whenever $c > 0$, $b \neq 0$, and $d_0 \neq 0$, setting $v = b d_0$ strictly **increases** scaled weight error from $c^2 d_0^2$ to $(c^2 + b^2)d_0^2$ while strictly **decreasing** functional output error from $ac\,d_0^2$ to $(ac - b^2)d_0^2$. *(Note: for positive-definite Hessians with $ac > b^2$, the irreducible Schur residual $(ac - b^2)d_0^2$ remains strictly positive—matching the measured `KL > 0` at `3.22 bpw`.)*
5. **`hadamard4_is_scaled_hadamard` & `hadamard8_is_scaled_hadamard`** (& concrete numerical witnesses): kernel-verified $4 \times 4$ and $8 \times 8$ Walsh-Hadamard sign matrices certifying non-vacuity of all hypotheses.

---

## 3. Verificación reproducible / Reproducible Verification

### Compilación directa con Lean 4.36.0 / Direct compilation
```powershell
& "D:\elan\toolchains\leanprover--lean4---v4.36.0\bin\lean.exe" "D:\antigravity-trabajo\nvidia-1650-vida-steroids-20261217\lean\antivida_hadamard_duality.lean"
```

### Auditoría estricta de axiomas y palabras prohibidas / Strict axiom & keyword audit
```powershell
python "C:\Users\alner\.gemini\config\skills\caja-negra\scripts\auditar_lean.py" "D:\antigravity-trabajo\nvidia-1650-vida-steroids-20261217\lean\antivida_hadamard_duality.lean"
```

Resultado esperado (`3/3 OK`, 22 certificados `#print axioms`, únicamente axiomas estándar `{propext, Classical.choice, Quot.sound}`, cero `sorry` / `admit` / `axiom` / `native_decide`):
```text
OK 1/3: 0 palabras prohibidas fuera de comentarios.
OK 2/3: compilación limpia (código 0).
OK 3/3: 22 declaraciones `#print axioms` verificadas; todas dentro de ['Classical.choice', 'Quot.sound', 'propext'].
```
