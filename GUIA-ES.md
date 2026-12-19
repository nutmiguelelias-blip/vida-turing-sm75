# VIDA-Turing v0.5.0 en Windows

Miguel Elías Flores y colaboradores · [Código y licencia Apache-2.0](LICENSE) · [Descargar la versión](https://github.com/nutmiguelelias-blip/vida-turing-sm75/releases/tag/v0.5.0)

Esta versión permite conversar localmente con el modelo de texto Qwen3.5-4B en una GeForce GTX 1650 de 4 GB. El ejecutable usa C11 y se comunica con la GPU mediante el controlador de NVIDIA. Una vez preparados los datos, puedes usar el chat sin abrir Python.

## Prueba rápida sin modelo

Descarga el ZIP para Windows x64, extráelo en una carpeta nueva y abre PowerShell en esa carpeta. El procesador necesita AVX2, FMA y F16C. La siguiente comprobación usa datos pequeños de prueba y funciona sin cargar la GPU.

```powershell
.\bin\vida_qwen35.exe --cpu-check
```

La línea `[cpu-check] PASS` confirma que pasaron las pruebas matemáticas del procesador. El programa conserva el texto `v0.4.2` del motor medido. Esa versión identifica los pesos que usa la distribución C11 v0.5.0.

## Preparar y usar el chat

El programa pesa **177 KiB** y el archivo de pesos ocupa **1,6531 GiB**. Conserva el módulo CUDA junto al tokenizador y los pesos en la carpeta `native_c`. El [procedimiento de preparación](native_c/README.md) explica cómo generar los archivos a partir de [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B). La preparación usa Python y necesita más espacio que la ejecución.

| Archivo | Para qué sirve | Se incluye en el ZIP |
| --- | --- | --- |
| `bin\vida_qwen35.exe` | Ejecuta el motor | Sí |
| `native_c\vida_qwen35_c_sm75.cubin` | Contiene los 13 programas de cálculo para la GPU | Sí |
| `native_c\qwen35_4b_v4.vidac` | Contiene los pesos de las 32 capas y el vocabulario aprendido | Se genera localmente |
| `native_c\qwen35_bpe.vidatok` | Convierte texto en identificadores y viceversa | Se genera localmente |
| `native_c\golden_parity.bin` | Permite repetir la prueba de precisión y velocidad | Solo para `--selftest` |

Antes de iniciar el chat comprueba la memoria disponible y las aplicaciones que usan la GPU. En el equipo de prueba esperamos a tener al menos 2.800 MiB libres. El motor nativo mantiene todos los pesos en la tarjeta.

```powershell
nvidia-smi --query-gpu=memory.free,memory.used,power.draw --format=csv
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
.\bin\vida_qwen35.exe --chat --no-think
```

En el chat puedes usar `/stats` para ver el rendimiento, `/reset` para comenzar otra conversación y `/exit` para salir. Si aparece `cannot open`, revisa el archivo y la ruta que indica el mensaje. Si aparece `Context full`, usa `/reset`. El límite predeterminado es de 2.048 tokens.

## Cómo interpretar las cifras

En tres mediciones breves de la misma GTX 1650 observamos medianas de **36,35 a 36,71 tokens por segundo**. Un token es una pieza de texto que puede representar una palabra o parte de ella. Cada medición usó 28 tokens de entrada y 36 pasos de generación. La carga del modelo y la lectura del mensaje se midieron por separado.

El tokenizador coincidió con la referencia en 16 entradas que suman 426 identificadores. En cuatro textos de control, el motor y la referencia Python eligieron el mismo token final en los cuatro casos. La cuantización reduce el espacio que ocupa el modelo y conserva un error medible frente a los pesos originales.

[Resultados, datos y límites](artifacts/v0.5.0/README.md) · [Conversación en NVIDIA](https://forums.developer.nvidia.com/t/392717)
