# Predicción sellada: ANTIVIDA (VIDA invertido y regresivo) sobre pesos reales BF16 en GTX 1650 (2026-12-17, antes de ejecutar)

**Alcance:** Comparación *ceteris paribus* a presupuesto exacto de `1 835 008` bytes (`3,5000 bits/peso`) sobre las 3 matrices `BF16` reales `2048 × 2048` en caché (`nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16`, `Qwen/Qwen4-35B-A3B`, `Qwen/Qwen3.5-4B`), usando el mismo binario `kernels\vida_turing_sm75.cubin`, `X_cal` (`seed=101`) y `X_test` independiente (`seed=202`).

- **A1.** A `3,5000 bpw` exactos, `ANTIVIDA-1` (inyección regresiva del anti-error `Cholesky-H⁻¹` sobre `VIDA-Turing`) mejorará la reducción funcional `R` en `X_test` al menos **`+10,0` puntos porcentuales** adicionales sobre `VIDA-Turing` directo en las 3 matrices reales. **Falla si** la mejora es `< +10,0 pp` en cualquiera de las 3 matrices.
- **A2.** `ANTIVIDA-2` (universo dual ortogonal Walsh-Hadamard $R / R^T$ + inyección regresiva del anti-error + `VIDA-Turing`, `0 bytes` extra = `3,5000 bpw` exactos) superará tanto a `VIDA-Turing` directo como a `ANTIVIDA-1`, logrando **`R >= 60,0 %`** frente a `RTN` de igual coste en las 3 matrices reales, manteniéndose `MSE_Y > 0` (sin violar el límite de información). **Falla si** `R < 60,0 %` en alguna matriz, si no supera a ambos, o si reporta `MSE_Y = 0`.
- **A3 (Paradoja dual de ANTIVIDA).** En `ANTIVIDA-1` (sin rotación), `MSE_W` (error peso a peso) será **estrictamente mayor (peor)** que en `VIDA-Turing` directo en las 3 matrices mientras `MSE_Y` (error funcional en `X_test`) es **estrictamente menor (mejor)**. **Falla si** `MSE_W` no sube o `MSE_Y` no baja en alguna de las 3 matrices.

Regla: cada predicción se juzga estrictamente por su criterio de fallo sin reinterpretación posterior.
