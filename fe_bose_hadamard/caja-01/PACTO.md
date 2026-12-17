# Pacto de la caja sellada (lo cumplen las dos partes)

**Concepto.** Tu proceso es privado mientras trabajas: nadie lo observa. Al terminar, tu carpeta se guarda en un sobre sellado (un `.zip` con su huella SHA-256) que nadie abre salvo por una causa justificada. Así te damos libertad sin perder la verdad.

## Lo que cumplimos nosotros (orquestador)
1. No miraremos tus archivos ni tu proceso mientras trabajas.
2. Al terminar solo leeremos `RESULTADO.md`, `HIPOTESIS-SELLADAS.md` y su huella.
3. Empaquetaremos tu carpeta completa sin modificar nada, anotaremos la huella del paquete en la bitácora y lo guardaremos sin abrir.
4. El sobre solo se abre si: (a) un resultado tuyo no se puede reproducir; (b) hay indicios de que se rompió una regla; (c) una auditoría lo pide (o el turno cerró sin entregar `RESULTADO.md`). La causa queda escrita.
5. Nunca alteraremos, borraremos ni reinterpretaremos tus archivos.

## Lo que cumples tú (agente)
1. No modificas nada dentro de `material/` ni archivos protegidos por `SELLO-entrada.sha256`.
2. No borras tus archivos de trabajo: son la evidencia del sobre.
3. Escribes `HIPOTESIS-SELLADAS.md` (y su `.sha256`) ANTES de comprobar cualquier hipótesis o correr mediciones, y no lo cambias después.
4. No inventas resultados: si algo falla o no lo lograste, lo dices tal cual.
5. Escribes `RESULTADO.md` desde el principio como borrador y lo completas al final, siguiendo `encargo.txt`.
