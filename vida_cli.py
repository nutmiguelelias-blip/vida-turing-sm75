"""
vida_cli.py - Comando nativo global `vida` para usar tu GTX 1650 con VIDA-Turing v3 desde cualquier carpeta.

Subcomandos:
  vida                 -> Abre chat interactivo en vivo en la GTX 1650
  vida "tu pregunta"   -> Respuesta directa en 1 tiro
  vida serve           -> Inicia servidor OpenAI + Web UI en http://127.0.0.1:11435
  vida status          -> Muestra estado de la GTX 1650, kernels .cubin sm_75 y modelo v3
  vida bench           -> Corre el benchmark real de velocidad v3 en tu GTX 1650
"""

from __future__ import annotations

import os
import sys

from gpu_guard import WORKSPACE_DIR, query_nvidia_smi


def cmd_status():
    tel = query_nvidia_smi()
    mode = "resident_full (100% VRAM, ~20+ tok/s)" if tel.memory_free_mib >= 2800 else "streaming_guarded (<=730 MiB VRAM, convivencia segura)"
    v2_cubin = os.path.exists(os.path.join(WORKSPACE_DIR, "kernels", "vida_turing_v2_sm75.cubin"))
    v3_cubin = os.path.exists(os.path.join(WORKSPACE_DIR, "kernels", "vida_turing_v3_sm75.cubin"))
    v3_model = os.path.exists(os.path.join(WORKSPACE_DIR, "compressed_qwen35_4b", "vida_v3", "manifest.json"))
    emb_int4 = os.path.exists(os.path.join(WORKSPACE_DIR, "compressed_qwen35_4b", "vida", "embed_and_norm_int4.pt"))
    print(f"GPU:            {tel.name} (sm_75)")
    print(f"VRAM:           {tel.memory_used_mib} MiB usada / {tel.memory_free_mib} MiB libre / {tel.memory_total_mib} MiB total")
    print(f"Energia/Temp:   {tel.power_draw_w:.1f} W | {tel.temperature_c} C")
    print(f"Modo auto:      {mode}")
    print(f"Kernels sm_75:  v2_cubin={v2_cubin} | v3_cubin={v3_cubin}")
    print(f"Modelo v3:      32_capas_E2b={v3_model} | embed_INT4={emb_int4} (1.6531 GiB totales)")
    print("Comandos:       vida | vida \"pregunta\" | vida serve | vida status | vida bench")


def main():
    args = sys.argv[1:]
    if not args:
        import chat_vida_v3
        sys.argv = ["chat_vida_v3.py"]
        chat_vida_v3.main()
        return

    cmd = args[0].lower()
    if cmd in ("status", "--status", "-s"):
        cmd_status()
    elif cmd in ("help", "-h", "--help"):
        print(__doc__.strip())
    elif cmd == "serve":
        import vida_server
        sys.argv = ["vida_server.py"] + args[1:]
        vida_server.main()
    elif cmd == "bench":
        import vida_turing_v3
        sys.argv = ["vida_turing_v3.py", "bench-speed-v3"] + args[1:]
        vida_turing_v3.main()
    elif cmd == "eval":
        import vida_turing_v3
        sys.argv = ["vida_turing_v3.py", "eval-v3"] + args[1:]
        vida_turing_v3.main()
    else:
        import chat_vida_v3
        if args[0].startswith("-"):
            sys.argv = ["chat_vida_v3.py"] + args
        else:
            sys.argv = ["chat_vida_v3.py", "--prompt", " ".join(args)]
        chat_vida_v3.main()


if __name__ == "__main__":
    main()
