"""
vida_cli.py - Comando nativo global `vida` (v0.4.2) para usar tu GTX 1650 con VIDA-Turing v0.4.2 / v3 desde cualquier carpeta.

Por defecto (`--profile auto`), selecciona automaticamente el mejor checkpoint completo disponible en disco:
  1. `compressed_qwen35_4b/vida_v4_cal_v2` (v4.1 Rotated-GPTQ + Schur-CD + INT4 head calibrado, 0 bytes extra)
  2. `compressed_qwen35_4b/vida_v4`        (v0.4.2 ANTIVIDA-B256, 0 bytes extra, formato `vida_e2b`)
  3. `compressed_qwen35_4b/vida_v4_cal`    (v4.0 Rotated-GPTQ)
  4. `compressed_qwen35_4b/vida_v3`        (v3 zero-shot fallback)

Subcomandos:
  vida [--profile auto|v4.1|v4|antivida|v3] [--weights-dir PATH]       -> Chat interactivo en vivo en la GTX 1650
  vida [--profile auto|v4.1|v4|antivida|v3] "tu pregunta"              -> Respuesta directa en 1 tiro
  vida serve [--profile auto|v4.1|v4|antivida|v3] [--weights-dir PATH] -> Servidor OpenAI + Web UI en http://127.0.0.1:11435
  vida status                                                          -> Estado GPU, kernels multi-arch y perfiles v3/v4/v4.1
  vida bench [--profile auto|v4.1|v4|antivida|v3]                      -> Benchmark real de velocidad en tu GTX 1650
  vida eval [--profile auto|v4.1|v4|antivida|v3]                       -> Evalua el checkpoint activo en tu GTX 1650
  vida compile [--archs sm_75,sm_86,sm_89,sm_90]                       -> Compila kernels CUDA multi-arquitectura (0 spills)
  vida hf <compress|verify-architectures> [...]                        -> Adaptador HuggingFace generico (Llama/Qwen/Gemma/Mistral)
  vida --version                                                       -> Muestra version de VIDA-Turing (0.4.2)
"""

from __future__ import annotations

import os
import sys
from typing import Optional

from gpu_guard import WORKSPACE_DIR, query_nvidia_smi

__version__ = "0.4.2"


def _is_complete_checkpoint(ckpt_dir: str, require_manifest: bool = True) -> bool:
    if not os.path.isdir(ckpt_dir):
        return False
    has_l0 = os.path.exists(os.path.join(ckpt_dir, "layer_00.pt"))
    has_l31 = os.path.exists(os.path.join(ckpt_dir, "layer_31.pt"))
    if not require_manifest:
        return has_l0
    if not (has_l0 and has_l31):
        return False
    if os.path.exists(os.path.join(ckpt_dir, "manifest.json")):
        return True
    return all(os.path.exists(os.path.join(ckpt_dir, f"layer_{lid:02d}.pt")) for lid in range(32))


def _resolve_embed_path(
    chosen_dir: str,
    explicit_embed_path: Optional[str],
    base_dir: str,
    allow_v4_embed: bool = True,
) -> str:
    if explicit_embed_path:
        return explicit_embed_path
    if allow_v4_embed:
        cand_v4 = os.path.join(chosen_dir, "embed_and_norm_int4_v4.pt")
        if os.path.exists(cand_v4):
            return cand_v4
        cand_local = os.path.join(chosen_dir, "embed_and_norm_int4.pt")
        if os.path.exists(cand_local):
            return cand_local
    return os.path.join(base_dir, "compressed_qwen35_4b", "vida", "embed_and_norm_int4.pt")


def resolve_vida_checkpoint(
    profile: str = "auto",
    weights_dir: Optional[str] = None,
    embed_path: Optional[str] = None,
    workspace_dir: Optional[str] = None,
) -> dict:
    """
    Resolve Qwen3.5-4B VIDA checkpoint directory + INT4 embed/lm_head path across v4.1 / v4 (ANTIVIDA) / v3 / auto.
    Pure filesystem check (zero torch / CUDA / nvidia-smi calls!).

    Priority for `profile='auto'` and `profile='v4'`:
      1. compressed_qwen35_4b/vida_v4_cal_v2 (v4.1 Rotated-GPTQ + Schur-CD + calibrated INT4 head)
      2. compressed_qwen35_4b/vida_v4        (v0.4.2 ANTIVIDA-B256 checkpoint, 0 extra bytes, vida_e2b format)
      3. compressed_qwen35_4b/vida_v4_cal    (v4.0 Rotated-GPTQ checkpoint)
      4. compressed_qwen35_4b/vida_v3        (graceful fallback for `auto`; explicit for `v3`)
    Explicit `profile='antivida'` (or `'v4_antivida'`) selects `compressed_qwen35_4b/vida_v4` directly.
    """
    base = workspace_dir or WORKSPACE_DIR
    root = os.path.join(base, "compressed_qwen35_4b")
    dir_v4_v2 = os.path.join(root, "vida_v4_cal_v2")
    dir_v4 = os.path.join(root, "vida_v4")
    dir_v4_cal = os.path.join(root, "vida_v4_cal")
    dir_v3 = os.path.join(root, "vida_v3")

    req_profile = (profile or "auto").strip().lower()
    if weights_dir:
        chosen = os.path.abspath(weights_dir)
        bname = os.path.basename(chosen).lower()
        if "v4_cal_v2" in bname or "v41" in bname:
            label = "v4.1"
        elif "v4" in bname:
            label = "v4"
        else:
            label = "v3"
        emb = _resolve_embed_path(chosen, embed_path, base, allow_v4_embed=(label != "v3"))
        return {
            "weights_dir": chosen,
            "embed_path": emb,
            "profile": label,
            "requested_profile": req_profile,
            "explicit_weights_dir": True,
            "using_calibrated_embed": os.path.basename(emb) == "embed_and_norm_int4_v4.pt",
        }

    if req_profile == "v3":
        chosen = dir_v3
        label = "v3"
        emb = _resolve_embed_path(chosen, embed_path, base, allow_v4_embed=False)
    elif req_profile in ("antivida", "v4_antivida", "vida_v4"):
        if _is_complete_checkpoint(dir_v4, require_manifest=True):
            chosen, label = dir_v4, "v4"
        else:
            raise FileNotFoundError(
                f"No se encontro el checkpoint ANTIVIDA-B256 completo en {dir_v4}. "
                "Ejecuta `python vida_turing_v4.py compress-v4`."
            )
        emb = _resolve_embed_path(chosen, embed_path, base, allow_v4_embed=False)
    elif req_profile in ("v4.1", "v4_v2", "v41"):
        if _is_complete_checkpoint(dir_v4_v2, require_manifest=True):
            chosen, label = dir_v4_v2, "v4.1"
        else:
            raise FileNotFoundError(
                f"No se encontro un checkpoint v4.1 completo en {dir_v4_v2}."
            )
        emb = _resolve_embed_path(chosen, embed_path, base, allow_v4_embed=True)
    elif req_profile in ("v4", "v0.4", "0.4", "0.4.0", "0.4.2"):
        if _is_complete_checkpoint(dir_v4_v2, require_manifest=True):
            chosen, label = dir_v4_v2, "v4.1"
        elif _is_complete_checkpoint(dir_v4, require_manifest=True):
            chosen, label = dir_v4, "v4"
        elif _is_complete_checkpoint(dir_v4_cal, require_manifest=True):
            chosen, label = dir_v4_cal, "v4"
        else:
            raise FileNotFoundError(
                f"No se encontro un checkpoint v4 completo (manifest.json + layer_00..31.pt) en {dir_v4_v2}, {dir_v4} ni {dir_v4_cal}. "
                "Usa --profile v3 o ejecuta `python vida_turing_v4.py compress-v4`."
            )
        emb = _resolve_embed_path(chosen, embed_path, base, allow_v4_embed=True)
    elif req_profile == "auto":
        if _is_complete_checkpoint(dir_v4_v2, require_manifest=True):
            chosen, label = dir_v4_v2, "v4.1"
        elif _is_complete_checkpoint(dir_v4, require_manifest=True):
            chosen, label = dir_v4, "v4"
        elif _is_complete_checkpoint(dir_v4_cal, require_manifest=True):
            chosen, label = dir_v4_cal, "v4"
        else:
            chosen, label = dir_v3, "v3"
        emb = _resolve_embed_path(chosen, embed_path, base, allow_v4_embed=(label != "v3"))
    else:
        raise ValueError(f"Perfil VIDA no reconocido: {profile!r} (usa: auto, v4.1, v4, antivida, v3)")

    return {
        "weights_dir": chosen,
        "embed_path": emb,
        "profile": label,
        "requested_profile": req_profile,
        "explicit_weights_dir": False,
        "using_calibrated_embed": os.path.basename(emb) == "embed_and_norm_int4_v4.pt",
    }


def cmd_status():
    tel = query_nvidia_smi()
    mode = "resident_full (100% VRAM, ~26+ tok/s)" if tel.memory_free_mib >= 2800 else "streaming_guarded (<=730 MiB VRAM, convivencia segura)"
    v2_cubin = os.path.exists(os.path.join(WORKSPACE_DIR, "kernels", "vida_turing_v2_sm75.cubin"))
    v3_cubin = os.path.exists(os.path.join(WORKSPACE_DIR, "kernels", "vida_turing_v3_sm75.cubin"))
    cache_dir = os.path.join(WORKSPACE_DIR, "kernels", "cache")
    cached_cubins = sorted(f for f in os.listdir(cache_dir) if f.endswith(".cubin")) if os.path.isdir(cache_dir) else []

    root = os.path.join(WORKSPACE_DIR, "compressed_qwen35_4b")
    v41_ok = _is_complete_checkpoint(os.path.join(root, "vida_v4_cal_v2"), require_manifest=True)
    v4_antivida_ok = _is_complete_checkpoint(os.path.join(root, "vida_v4"), require_manifest=True)
    v4_cal_ok = _is_complete_checkpoint(os.path.join(root, "vida_v4_cal"), require_manifest=True)
    v3_ok = _is_complete_checkpoint(os.path.join(root, "vida_v3"), require_manifest=False)
    emb_int4 = os.path.exists(os.path.join(root, "vida", "embed_and_norm_int4.pt"))
    emb_int4_v4 = os.path.exists(os.path.join(root, "vida_v4_cal_v2", "embed_and_norm_int4_v4.pt"))
    auto_info = resolve_vida_checkpoint("auto")

    print(f"Version:        VIDA-Turing v{__version__}")
    print(f"GPU:            {tel.name}")
    print(f"VRAM:           {tel.memory_used_mib} MiB usada / {tel.memory_free_mib} MiB libre / {tel.memory_total_mib} MiB total")
    print(f"Energia/Temp:   {tel.power_draw_w:.1f} W | {tel.temperature_c} C")
    print(f"Modo auto:      {mode}")
    print(f"Kernels sm_75:  v2_cubin={v2_cubin} | v3_cubin={v3_cubin} | multiarch_cache={len(cached_cubins)} cubins")
    print(
        f"Checkpoints:    vida_v4_cal_v2={v41_ok} | vida_v4(antivida)={v4_antivida_ok} | "
        f"vida_v4_cal={v4_cal_ok} | vida_v3={v3_ok} | embed_INT4={emb_int4} | embed_INT4_v4={emb_int4_v4}"
    )
    print(f"Perfil auto:    {auto_info['profile']} -> {os.path.basename(auto_info['weights_dir'])} ({os.path.basename(auto_info['embed_path'])})")
    print('Comandos:       vida | vida "pregunta" | vida serve [--profile auto|v4.1|v4|antivida|v3] | vida status | vida bench | vida compile | vida hf')


def _extract_leading_profile_flags(args: list[str]) -> tuple[list[str], list[str]]:
    """Separate leading --profile / --weights-dir / --v3-dir / --embed-path flags before subcommand or prompt."""
    flags: list[str] = []
    rest: list[str] = []
    i = 0
    while i < len(args):
        tok = args[i]
        if tok in ("--profile", "--weights-dir", "--v3-dir", "--embed-path") and i + 1 < len(args):
            flags.extend([tok, args[i + 1]])
            i += 2
        elif any(tok.startswith(p + "=") for p in ("--profile", "--weights-dir", "--v3-dir", "--embed-path")):
            flags.append(tok)
            i += 1
        else:
            rest = args[i:]
            break
    return flags, rest


def main():
    args = sys.argv[1:]
    if not args:
        import chat_vida_v3
        sys.argv = ["chat_vida_v3.py"]
        chat_vida_v3.main()
        return

    leading_flags, rest = _extract_leading_profile_flags(args)
    if not rest:
        import chat_vida_v3
        sys.argv = ["chat_vida_v3.py"] + leading_flags
        chat_vida_v3.main()
        return

    cmd = rest[0].lower()
    if cmd in ("status", "--status", "-s"):
        cmd_status()
    elif cmd in ("version", "--version", "-v"):
        print(f"VIDA-Turing v{__version__}")
    elif cmd in ("help", "-h", "--help"):
        print(__doc__.strip())
    elif cmd == "serve":
        import vida_server
        sys.argv = ["vida_server.py"] + leading_flags + rest[1:]
        vida_server.main()
    elif cmd in ("bench", "eval"):
        import vida_turing_v3
        action = "bench-speed-v3" if cmd == "bench" else "eval-v3"
        extra = list(rest[1:])
        has_explicit_dir = any(
            a == "--v3-dir" or a.startswith("--v3-dir=") for a in (leading_flags + extra)
        )
        if not has_explicit_dir and not any(a in ("-h", "--help") for a in extra):
            prof = "auto"
            wdir = None
            all_flags = leading_flags + extra
            filtered_extra: list[str] = []
            j = 0
            while j < len(extra):
                if extra[j] == "--profile" and j + 1 < len(extra):
                    prof = extra[j + 1]
                    j += 2
                elif extra[j].startswith("--profile="):
                    prof = extra[j].split("=", 1)[1]
                    j += 1
                elif extra[j] == "--weights-dir" and j + 1 < len(extra):
                    wdir = extra[j + 1]
                    j += 2
                elif extra[j].startswith("--weights-dir="):
                    wdir = extra[j].split("=", 1)[1]
                    j += 1
                else:
                    filtered_extra.append(extra[j])
                    j += 1
            for k in range(len(leading_flags)):
                if leading_flags[k] == "--profile" and k + 1 < len(leading_flags):
                    prof = leading_flags[k + 1]
                elif leading_flags[k].startswith("--profile="):
                    prof = leading_flags[k].split("=", 1)[1]
                elif leading_flags[k] in ("--weights-dir", "--v3-dir") and k + 1 < len(leading_flags):
                    wdir = leading_flags[k + 1]
                elif leading_flags[k].startswith("--weights-dir="):
                    wdir = leading_flags[k].split("=", 1)[1]
            ckpt = resolve_vida_checkpoint(profile=prof, weights_dir=wdir)
            extra = ["--v3-dir", ckpt["weights_dir"]] + filtered_extra
        sys.argv = ["vida_turing_v3.py", action] + extra
        vida_turing_v3.main()
    elif cmd == "compile":
        import vida_compiler
        raise SystemExit(vida_compiler.main(rest[1:]))
    elif cmd == "hf":
        import vida_hf_adapter
        raise SystemExit(vida_hf_adapter.main(rest[1:]))
    else:
        import chat_vida_v3
        if rest[0].startswith("-"):
            sys.argv = ["chat_vida_v3.py"] + leading_flags + rest
        else:
            sys.argv = ["chat_vida_v3.py"] + leading_flags + ["--prompt", " ".join(rest)]
        chat_vida_v3.main()


if __name__ == "__main__":
    main()
