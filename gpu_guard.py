"""
gpu_guard.py - Guardia obligatoria de convivencia GPU para GTX 1650 (sm_75, 4096 MiB, 50W).

Reglas de hardware aplicadas estrictamente:
1. Consulta nvidia-smi antes de cada reserva CUDA.
2. Nunca toca ni interfiere con PID 24432 ni con procesos externos.
3. Nunca modifica vBIOS, voltajes, relojes ni el tope de 50W / temperatura.
4. Mientras memory.free < 2800 MiB, impone torch.cuda.set_per_process_memory_fraction(0.18, 0)
   (<= 730 MiB VRAM) y activa el modo streaming CPU->GPU con pin_memory=True y cuda.Stream.
5. Cuando memory.free >= 2800 MiB, habilita automaticamente el modo 100% residente en VRAM.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from typing import Optional


WORKSPACE_DIR = os.environ.get("VIDA_WORKSPACE_DIR", os.path.dirname(os.path.abspath(__file__)))


def configure_workspace_env() -> None:
    """Redirige todas las caches y temporales dentro de WORKSPACE_DIR (configurable via VIDA_WORKSPACE_DIR)."""
    os.environ["UV_CACHE_DIR"] = os.path.join(WORKSPACE_DIR, ".cache", "uv")
    os.environ["HF_HOME"] = os.path.join(WORKSPACE_DIR, ".cache", "hf")
    os.environ["TORCH_HOME"] = os.path.join(WORKSPACE_DIR, ".cache", "torch")
    os.environ["TMP"] = os.path.join(WORKSPACE_DIR, ".tmp")
    os.environ["TEMP"] = os.path.join(WORKSPACE_DIR, ".tmp")


@dataclass
class GpuTelemetry:
    name: str
    memory_total_mib: int
    memory_used_mib: int
    memory_free_mib: int
    power_draw_w: float
    temperature_c: int
    clock_gr_mhz: int
    clock_mem_mhz: int


def query_nvidia_smi() -> GpuTelemetry:
    """Consulta nvidia-smi de forma solo-lectura antes de reservas CUDA."""
    cmd_free = [
        "nvidia-smi",
        "--query-gpu=memory.free",
        "--format=csv,noheader,nounits",
    ]
    free_out = subprocess.check_output(cmd_free, text=True, timeout=10).strip().splitlines()[0]
    free_mib = int(float(free_out.strip()))

    cmd_full = [
        "nvidia-smi",
        "--query-gpu=name,memory.total,memory.used,memory.free,power.draw,temperature.gpu,clocks.current.graphics,clocks.current.memory",
        "--format=csv,noheader,nounits",
    ]
    line = subprocess.check_output(cmd_full, text=True, timeout=10).strip().splitlines()[0]
    parts = [p.strip() for p in line.split(",")]
    return GpuTelemetry(
        name=parts[0],
        memory_total_mib=int(float(parts[1])),
        memory_used_mib=int(float(parts[2])),
        memory_free_mib=free_mib,
        power_draw_w=float(parts[4]) if parts[4] not in ("[N/A]", "N/A", "") else 0.0,
        temperature_c=int(float(parts[5])) if parts[5] not in ("[N/A]", "N/A", "") else 0,
        clock_gr_mhz=int(float(parts[6])) if parts[6] not in ("[N/A]", "N/A", "") else 0,
        clock_mem_mhz=int(float(parts[7])) if parts[7] not in ("[N/A]", "N/A", "") else 0,
    )


def check_foreign_pid_present(pid: int = 24432) -> bool:
    """Verifica solo-lectura si el proceso cientifico externo sigue activo en nvidia-smi."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        )
        pids = {int(x.strip()) for x in out.splitlines() if x.strip().isdigit()}
        return pid in pids
    except Exception:
        return False


def init_guarded_cuda(
    free_threshold_mib: int = 2800,
    guarded_fraction: float = 0.18,
    verbose: bool = True,
) -> dict:
    """
    Inspecciona nvidia-smi antes de inicializar reservas CUDA.
    Aplica set_per_process_memory_fraction(0.18, 0) si memory.free < 2800 MiB.
    """
    configure_workspace_env()
    import torch

    tel = query_nvidia_smi()
    pid_active = check_foreign_pid_present(24432)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA no disponible en PyTorch.")

    cc = torch.cuda.get_device_capability(0)
    props = torch.cuda.get_device_properties(0)
    total_mib = props.total_memory / (1024 * 1024)

    if tel.memory_free_mib < free_threshold_mib:
        mode = "streaming_guarded"
        torch.cuda.set_per_process_memory_fraction(guarded_fraction, 0)
        cap_mib = total_mib * guarded_fraction
    else:
        mode = "resident_full"
        cap_mib = min(total_mib * 0.90, float(tel.memory_free_mib) - 256.0)

    status = {
        "mode": mode,
        "gpu_name": props.name,
        "compute_capability": cc,
        "total_vram_mib": round(total_mib, 2),
        "nvidia_smi_free_mib": tel.memory_free_mib,
        "nvidia_smi_used_mib": tel.memory_used_mib,
        "power_draw_w": tel.power_draw_w,
        "temperature_c": tel.temperature_c,
        "pid_24432_active": pid_active,
        "per_process_fraction": guarded_fraction if mode == "streaming_guarded" else None,
        "vram_cap_mib": round(cap_mib, 2),
    }
    if verbose:
        print(
            f"[vigilancia_gpu] {props.name} sm_{cc[0]}{cc[1]} | "
            f"free={tel.memory_free_mib} MiB / {tel.memory_total_mib} MiB | "
            f"power={tel.power_draw_w:.1f}W temp={tel.temperature_c}C | "
            f"PID24432={pid_active} | mode={mode} (cap={cap_mib:.1f} MiB)"
        )
    return status


def vram_snapshot() -> dict:
    """Devuelve uso actual y pico de VRAM asignada/reservada por PyTorch + free actual en nvidia-smi."""
    import torch

    tel = query_nvidia_smi()
    return {
        "torch_allocated_mib": round(torch.cuda.memory_allocated(0) / (1024 * 1024), 2),
        "torch_max_allocated_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 2),
        "torch_reserved_mib": round(torch.cuda.memory_reserved(0) / (1024 * 1024), 2),
        "torch_max_reserved_mib": round(torch.cuda.max_memory_reserved(0) / (1024 * 1024), 2),
        "nvidia_smi_free_mib": tel.memory_free_mib,
        "nvidia_smi_used_mib": tel.memory_used_mib,
        "power_draw_w": tel.power_draw_w,
        "temperature_c": tel.temperature_c,
    }
