"""Extrae 5 matrices reales 1024x2048 (FP32) desde cache local de Qwen/Qwen3.5-4B para material/ de la caja ciega (CPU-only)."""
import json
import os
import pathlib
import sys

ROOT = pathlib.Path(r"D:\antigravity-trabajo\nvidia-1650-vida-steroids-20261217")
sys.path.insert(0, str(ROOT))
from gpu_guard import configure_workspace_env
configure_workspace_env()

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open

MAT_DIR = ROOT / "fe_bose_hadamard" / "caja-01" / "material"
MAT_DIR.mkdir(parents=True, exist_ok=True)

idx_path = hf_hub_download("Qwen/Qwen3.5-4B", "model.safetensors.index.json", local_files_only=True)
snap_dir = pathlib.Path(idx_path).parent
with open(idx_path, "r", encoding="utf-8") as f:
    wm = json.load(f)["weight_map"]

specs = [
    ("M0_linear_qkv", "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"),
    ("M1_mlp_down", "model.language_model.layers.0.mlp.down_proj.weight"),
    ("M2_full_q", "model.language_model.layers.3.self_attn.q_proj.weight"),
    ("M3_mlp_up", "model.language_model.layers.31.mlp.up_proj.weight"),
    ("M4_embed_vocab", "model.language_model.embed_tokens.weight"),
]

meta = {"matrices": []}
handles = {}
for name, key in specs:
    shard = wm[key]
    if shard not in handles:
        handles[shard] = safe_open(str(snap_dir / shard), framework="pt", device="cpu")
    ten = handles[shard].get_tensor(key)[:1024, :2048].to(torch.float32).contiguous().numpy()
    assert ten.shape == (1024, 2048) and ten.dtype == np.float32
    out_p = MAT_DIR / f"{name}.npy"
    np.save(out_p, ten)
    mean = float(np.mean(ten))
    std = float(np.std(ten))
    max_abs = float(np.max(np.abs(ten)))
    kurt = float(np.mean(((ten - mean) / max(std, 1e-12)) ** 4) - 3.0)
    meta["matrices"].append({
        "name": name,
        "file": f"{name}.npy",
        "shape": list(ten.shape),
        "dtype": "float32",
        "std": round(std, 6),
        "max_abs": round(max_abs, 6),
        "max_over_std": round(max_abs / max(std, 1e-12), 3),
        "excess_kurtosis": round(kurt, 4),
    })
    print(f"Saved {out_p.name}: shape={ten.shape}, std={std:.5f}, max/std={max_abs/std:.2f}, excess_kurt={kurt:.3f}")

handles.clear()
(MAT_DIR / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("Done:", MAT_DIR / "metadata.json")
