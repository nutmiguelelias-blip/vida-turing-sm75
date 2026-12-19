@echo off
setlocal

if not defined CLANG set "CLANG=clang.exe"
set "SCRIPT_DIR=%~dp0"
for %%I in ("%SCRIPT_DIR%..") do set "REPO_ROOT=%%~fI"

"%CLANG%" --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Put LLVM-MinGW x64 on PATH or set CLANG to the full path of clang.exe.
    exit /b 1
)

if not exist "%REPO_ROOT%\bin" (
    mkdir "%REPO_ROOT%\bin"
)

if exist "%REPO_ROOT%\bin\vida_qwen35.exe" (
    echo [ERROR] bin\vida_qwen35.exe already exists. Use a fresh checkout to preserve it.
    exit /b 1
)

echo [build] Compiling VIDA-Turing v0.5.0 with v0.4.2 weights to bin\vida_qwen35.exe
"%CLANG%" -O3 -mavx2 -mfma -mf16c -std=c11 -Wall -Wextra ^
    -I"%REPO_ROOT%\native_c" ^
    "%REPO_ROOT%\native_c\vida_qwen35.c" ^
    "%REPO_ROOT%\native_c\bpe_tokenizer.c" ^
    "%REPO_ROOT%\native_c\avx2_cpu_backend.c" ^
    -o "%REPO_ROOT%\bin\vida_qwen35.exe"

if errorlevel 1 (
    echo [ERROR] Compilation failed!
    exit /b 1
)

echo [build] SUCCESS: %REPO_ROOT%\bin\vida_qwen35.exe
endlocal
exit /b 0
