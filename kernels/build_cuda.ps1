$ErrorActionPreference = "Stop"
$nvcc = Get-Command nvcc -ErrorAction SilentlyContinue
if (-not $nvcc) {
    Write-Error "nvcc no encontrado en PATH. Instala CUDA Toolkit 12.6 o 12.8 y ejecuta de nuevo."
    exit 1
}
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
& nvcc -O3 -arch=sm_75 -use_fast_math --shared -Xcompiler "/MD" `
    -o "$here\vida_turing_sm75.dll" "$here\vida_turing_sm75.cu"
Write-Host "Compilado correctamente: $here\vida_turing_sm75.dll"
