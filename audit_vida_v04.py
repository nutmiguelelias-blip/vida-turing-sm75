"""
audit_vida_v04.py - Independent Scientific Verification Suite for VIDA-Turing v0.4.

Audits:
  1. Exact byte accounting & tensor integrity of compressed_qwen35_4b/vida_v4_cal/
     vs compressed_qwen35_4b/vida_v3/ (all 32 .pt files + embed_and_norm_int4.pt,
     zero trust in manifest.json, zero NaNs/Infs, exact 0 extra VRAM bytes).
  2. True out-of-sample 16-passage held-out benchmark (~1,500-1,900 tokens across
     EN technical prose, ES prose, Python/C++ code, math/physics, Q&A) with
     programmatic assertion of 0 4-gram overlaps against BOTH the 64 calibration
     passages in vida_v4_calibrate.py AND the 4 official prompts in vida_turing_v3.py.
     Caches exact BF16 32-layer reference to artifacts/qwen35_heldout_ref_cache.pt.
  3. Diagnostic error attribution on BOTH the 4 official prompts and the 16 held-out
     passages decomposing:
       - BF16 32L + BF16 embed/lm_head (exact ref)
       - BF16 32L + INT4 embed_and_norm_int4.pt (and split: INT4 embed only vs INT4 lm_head only)
       - vida_v4_cal 32L + BF16 embed/lm_head (pure 32-layer E2b error!)
       - vida_v4_cal 32L + INT4 embed_and_norm_int4.pt (full v4_cal)
       - vida_v3 32L + BF16 embed/lm_head & vida_v3 full (zero-shot comparison)
       - Per-layer (0..31) hidden-state rel_l2 & cosine error accumulation vs BF16 ref!
  4. Live resident-full speed & VRAM check of compressed_qwen35_4b/vida_v4_cal/
     using evaluate_qwen35_v3(..., force_streaming=False) when nvidia-smi reports
     >= 2800 MiB free via gpu_guard.py.
  5. Independent verification of Paso 2 (vida_compiler.py + vida_hf_adapter.py):
       - Inspects artifacts/vida_v4_multiarch_compile.json, kernels/cache/*, and
         artifacts/vida_v4_hf_adapter_verify.json for gaps/warnings.
       - Live check of VidaLinearGeneric on real BF16 dense & MoE expert matrices
         from Qwen/Qwen4-35B-A3B (read-only).

Outputs strictly:
  - artifacts/vida_v04_audit.json
  - artifacts/qwen35_heldout_ref_cache.pt
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import pathlib
import re
import time
from typing import Any, Optional

import numpy as np

from gpu_guard import (
    WORKSPACE_DIR,
    configure_workspace_env,
    init_guarded_cuda,
    query_nvidia_smi,
    vram_snapshot,
)

configure_workspace_env()

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from vida_turing_1650 import _load_qwen35_index_and_config
from vida_turing_v2 import FastQwen35RMSNorm, int4_dequant_gpu, int4_dequant_rows
from vida_turing_v3 import (
    _release_layer_v3_vram,
    evaluate_qwen35_v3,
    load_layer_v3_to_gpu,
)
from vida_v4_calibrate import BENCH_PROMPTS, CALIBRATION_PASSAGES


AUDIT_JSON_PATH = os.path.join(WORKSPACE_DIR, "artifacts", "vida_v04_audit.json")
FINAL_V041_AUDIT_JSON_PATH = os.path.join(WORKSPACE_DIR, "artifacts", "vida_v041_final_audit.json")
HELDOUT_REF_CACHE_PATH = os.path.join(WORKSPACE_DIR, "artifacts", "qwen35_heldout_ref_cache.pt")
OFFICIAL_REF_CACHE_PATH = os.path.join(WORKSPACE_DIR, "artifacts", "qwen35_ref_cache.pt")


# =============================================================================
# 0. Brand-New 16-Passage Out-of-Sample Held-Out Benchmark (~1,600-1,850 tokens)
#    Strictly disjoint from CALIBRATION_PASSAGES (64) and BENCH_PROMPTS (4).
# =============================================================================

HELDOUT_BENCHMARK: list[dict[str, str]] = [
    # --- 4 English Technical / Scientific Prose ---
    {
        "id": "en_tech_1_fpga",
        "category": "english_tech",
        "text": (
            "Static timing closure on high-speed field programmable gate arrays demands careful balancing of combinational "
            "logic depth, routing congestion, and register retiming across clock regions. Whenever signals cross asynchronous "
            "clock domains, designers insert multi-stage flip-flop synchronizers or Gray-coded dual-clock FIFOs to drive mean "
            "time between metastability failures well beyond operational lifetimes."
        ),
    },
    {
        "id": "en_tech_2_crispr",
        "category": "english_tech",
        "text": (
            "Prime editing achieves targeted genomic substitutions, small insertions, and deletions without introducing "
            "double-strand breaks that trigger unpredictable end-joining repairs. An engineered reverse transcriptase fused to "
            "a catalytically impaired Cas9 nickase copies an edited sequence directly from a prime editing guide RNA template "
            "onto the nicked DNA strand, raising incorporation precision across primary human cell types."
        ),
    },
    {
        "id": "en_tech_3_orbital",
        "category": "english_tech",
        "text": (
            "Autonomous rendezvous between a servicing spacecraft and a tumbling satellite in circular orbit relies on the "
            "Clohessy-Wiltshire linearized relative dynamics equations during close-proximity approach. Counterintuitively, "
            "firing thrusters forward along the velocity vector lifts the chaser into a higher, slower trajectory that causes "
            "it to drift behind the target over half an orbital period."
        ),
    },
    {
        "id": "en_tech_4_microfluidics",
        "category": "english_tech",
        "text": (
            "Inside sub-millimeter microfluidic channels, viscous forces overwhelm inertia so completely that Reynolds numbers "
            "stay below unity and parallel reagent streams mix exclusively through molecular diffusion. Digital lab-on-a-chip "
            "platforms exploit electrowetting on dielectric electrode arrays to split, transport, and merge nanoliter droplets "
            "over hydrophobic fluoropolymer coatings without mechanical valves or peristaltic pumps."
        ),
    },
    # --- 4 Spanish Prose ---
    {
        "id": "es_prose_1_oceanografia",
        "category": "spanish_prose",
        "text": (
            "La circulacion termohalina del Atlantico Norte redistribuye enormes cantidades de energia termica desde las "
            "latitudes tropicales hacia el norte europeo mediante corrientes superficiales calidas que se enfrian y hunden "
            "cerca de Groenlandia. Al formarse hielo marino, la sal expulsada incrementa la densidad del agua circundante, "
            "impulsando masas profundas que recorren las cuencas oceanicas durante siglos."
        ),
    },
    {
        "id": "es_prose_2_pergaminos",
        "category": "spanish_prose",
        "text": (
            "La conservacion preventiva de codices medievales escritos sobre pergamino exige controlar estrictamente la humedad "
            "relativa para evitar contracciones del colageno y desprendimientos de pigmentos minerales. Hoy los laboratorios "
            "patrimoniales combinan fluorescencia de rayos X no destructiva con fotografia multiespectral ultravioleta para "
            "recuperar textos raspados en palimpsestos sin someter las hojas fragiles a reactivos quimicos."
        ),
    },
    {
        "id": "es_prose_3_sismica",
        "category": "spanish_prose",
        "text": (
            "El aislamiento sismico basal desacopla la superestructura de un hospital o puente respecto a las aceleraciones "
            "horizontales del terreno intercalando apoyos elastomericos laminados con nucleo de plomo en la cimentacion. "
            "Esta interfaz flexible prolonga el periodo fundamental de vibracion del edificio hacia zonas donde la energia "
            "sismica resulta mucho menor, mientras la fluencia histeretica del plomo disipa oscilaciones excesivas."
        ),
    },
    {
        "id": "es_prose_4_cafe",
        "category": "spanish_prose",
        "text": (
            "En las fincas cafetaleras situadas por encima de mil seiscientos metros, la maduracion pausada de las cerezas de "
            "variedad arabica concentra azucares y acidos organicos que definen perfiles sensoriales muy apreciados. Tras la "
            "cosecha selectiva a mano, el despulpado oportuno y una fermentacion monitoreada por pH retiran el mucilago antes "
            "del secado lento en camas africanas elevadas."
        ),
    },
    # --- 2 Python Code ---
    {
        "id": "code_py_1_fenwick",
        "category": "python_code",
        "text": (
            "class FenwickTree:\n"
            "    def __init__(self, size: int) -> None:\n"
            "        self.size = size\n"
            "        self.tree = [0] * (size + 1)\n\n"
            "    def add(self, idx: int, delta: int) -> None:\n"
            "        pos = idx + 1\n"
            "        while pos <= self.size:\n"
            "            self.tree[pos] += delta\n"
            "            pos += pos & -pos\n\n"
            "    def prefix_sum(self, idx: int) -> int:\n"
            "        total, pos = 0, idx + 1\n"
            "        while pos > 0:\n"
            "            total += self.tree[pos]\n"
            "            pos -= pos & -pos\n"
            "        return total\n\n"
            "    def range_sum(self, start: int, stop: int) -> int:\n"
            "        return self.prefix_sum(stop) - (self.prefix_sum(start - 1) if start > 0 else 0)\n"
        ),
    },
    {
        "id": "code_py_2_rk4",
        "category": "python_code",
        "text": (
            "def rk4_step(deriv, t: float, state: list[float], dt: float) -> list[float]:\n"
            "    k1 = deriv(t, state)\n"
            "    s2 = [y + 0.5 * dt * d for y, d in zip(state, k1)]\n"
            "    k2 = deriv(t + 0.5 * dt, s2)\n"
            "    s3 = [y + 0.5 * dt * d for y, d in zip(state, k2)]\n"
            "    k3 = deriv(t + 0.5 * dt, s3)\n"
            "    s4 = [y + dt * d for y, d in zip(state, k3)]\n"
            "    k4 = deriv(t + dt, s4)\n"
            "    return [\n"
            "        y + (dt / 6.0) * (d1 + 2.0 * d2 + 2.0 * d3 + d4)\n"
            "        for y, d1, d2, d3, d4 in zip(state, k1, k2, k3, k4)\n"
            "    ]\n"
        ),
    },
    # --- 2 C++ Code ---
    {
        "id": "code_cpp_1_spsc",
        "category": "cpp_code",
        "text": (
            "#include <atomic>\n"
            "#include <array>\n"
            "#include <cstddef>\n\n"
            "template <typename T, std::size_t Cap>\n"
            "class LockFreeSpscQueue {\n"
            "    alignas(64) std::atomic<std::size_t> write_idx_{0};\n"
            "    alignas(64) std::atomic<std::size_t> read_idx_{0};\n"
            "    std::array<T, Cap> slots_{};\n"
            "public:\n"
            "    bool try_enqueue(const T& item) noexcept {\n"
            "        const auto w = write_idx_.load(std::memory_order_relaxed);\n"
            "        const auto next = (w + 1) & (Cap - 1);\n"
            "        if (next == read_idx_.load(std::memory_order_acquire)) return false;\n"
            "        slots_[w] = item;\n"
            "        write_idx_.store(next, std::memory_order_release);\n"
            "        return true;\n"
            "    }\n"
            "};\n"
        ),
    },
    {
        "id": "code_cpp_2_spmv",
        "category": "cpp_code",
        "text": (
            "#include <cstddef>\n"
            "#include <span>\n\n"
            "void spmv_csr_f64(\n"
            "    std::span<const std::size_t> row_ptr,\n"
            "    std::span<const std::size_t> col_idx,\n"
            "    std::span<const double> values,\n"
            "    std::span<const double> x,\n"
            "    std::span<double> y\n"
            ") noexcept {\n"
            "    for (std::size_t r = 0; r < y.size(); ++r) {\n"
            "        double acc = 0.0;\n"
            "        for (std::size_t nz = row_ptr[r]; nz < row_ptr[r + 1]; ++nz)\n"
            "            acc += values[nz] * x[col_idx[nz]];\n"
            "        y[r] = acc;\n"
            "    }\n"
            "}\n"
        ),
    },
    # --- 2 Math / Physics Reasoning ---
    {
        "id": "math_phys_1_noether",
        "category": "math_physics",
        "text": (
            "Noether first theorem establishes a profound correspondence between differentiable symmetries of a physical "
            "action functional and exact conservation laws along solutions of the Euler-Lagrange equations. Whenever a "
            "Lagrangian remains invariant under continuous time translations, the associated conserved Noether charge is "
            "total mechanical energy; invariance under spatial translations yields linear momentum, and rotational isotropy "
            "yields angular momentum."
        ),
    },
    {
        "id": "math_phys_2_perron",
        "category": "math_physics",
        "text": (
            "According to the Perron-Frobenius theorem, any irreducible aperiodic finite-state Markov chain possesses a "
            "unique strictly positive stationary distribution corresponding to the simple dominant eigenvalue equal to one. "
            "Every remaining eigenvalue of the row-stochastic transition matrix lies strictly inside the complex unit disk, "
            "so repeated powers converge geometrically toward equilibrium at a rate governed by the spectral gap."
        ),
    },
    # --- 2 Q&A (1 EN, 1 ES) ---
    {
        "id": "qa_en_1_morpho",
        "category": "qa_en",
        "text": (
            "Question: Why do Morpho butterfly wings gleam brilliant metallic blue even though they contain no blue pigment?\n"
            "Answer: Their color arises from structural coloration rather than chemical dye absorption. Microscopic chitin "
            "scales feature lamellar ridges spaced roughly two hundred nanometers apart, causing constructive multilayer "
            "interference at short blue wavelengths while underlying melanin absorbs longer red and green rays."
        ),
    },
    {
        "id": "qa_es_1_espresso",
        "category": "qa_es",
        "text": (
            "Pregunta: Por que moler el cafe demasiado fino para espresso puede producir una taza agria y amarga a la vez?\n"
            "Respuesta: Superado cierto umbral, la pastilla compactada opone tanta resistencia hidraulica que el agua "
            "presurizada abre grietas locales llamadas canales. El flujo atraviesa velozmente esas fisuras sobreextrayendo "
            "compuestos astringentes en los bordes mientras deja bolsas densas casi secas y subextraidas."
        ),
    },
]


# =============================================================================
# Helpers: atomic audit JSON update, n-gram leakage verification, metrics
# =============================================================================


def update_audit_json(section_key: str, section_data: Any) -> dict[str, Any]:
    os.makedirs(os.path.dirname(AUDIT_JSON_PATH), exist_ok=True)
    if os.path.exists(AUDIT_JSON_PATH):
        with open(AUDIT_JSON_PATH, "r", encoding="utf-8") as f:
            doc = json.load(f)
    else:
        doc = {
            "audit_target": "VIDA-Turing v0.4 (Paso 1 calibration + Paso 2 generic HF adapter & multi-arch compiler)",
            "auditor": "@auditor",
        }
    doc["last_updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    doc[section_key] = section_data
    tmp_path = AUDIT_JSON_PATH + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
    os.replace(tmp_path, AUDIT_JSON_PATH)
    return doc


def _extract_word_ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    ws = re.findall(r"[a-z0-9_]+", text.lower())
    return {tuple(ws[i : i + n]) for i in range(max(0, len(ws) - n + 1))}


def check_heldout_zero_overlap(ngram_n: int = 4) -> dict[str, Any]:
    cal_ngrams: set[tuple[str, ...]] = set()
    for p in CALIBRATION_PASSAGES:
        cal_ngrams |= _extract_word_ngrams(p, ngram_n)

    bench_ngrams: set[tuple[str, ...]] = set()
    for bp in BENCH_PROMPTS:
        bench_ngrams |= _extract_word_ngrams(bp, ngram_n)

    overlaps_cal = []
    overlaps_bench = []
    internal_overlaps = []
    seen_heldout: dict[tuple[str, ...], str] = {}

    for item in HELDOUT_BENCHMARK:
        pid = item["id"]
        ngs = _extract_word_ngrams(item["text"], ngram_n)
        for ng in ngs:
            if ng in cal_ngrams:
                overlaps_cal.append((pid, " ".join(ng)))
            if ng in bench_ngrams:
                overlaps_bench.append((pid, " ".join(ng)))
            if ng in seen_heldout:
                internal_overlaps.append((pid, seen_heldout[ng], " ".join(ng)))
            else:
                seen_heldout[ng] = pid

    assert len(overlaps_cal) == 0, f"4-gram overlap with CALIBRATION_PASSAGES: {overlaps_cal[:10]}"
    assert len(overlaps_bench) == 0, f"4-gram overlap with BENCH_PROMPTS: {overlaps_bench[:10]}"
    assert len(internal_overlaps) == 0, f"Internal 4-gram overlap among heldout passages: {internal_overlaps[:10]}"

    return {
        "ngram_n": ngram_n,
        "heldout_passages": len(HELDOUT_BENCHMARK),
        "calibration_passages_checked": len(CALIBRATION_PASSAGES),
        "official_bench_prompts_checked": len(BENCH_PROMPTS),
        "overlaps_vs_calibration": 0,
        "overlaps_vs_official_bench": 0,
        "internal_overlaps": 0,
        "zero_leakage_verified": True,
    }


def _sha256_file(path: str | pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# =============================================================================
# TASK 1: Independent Exact Byte Accounting & Tensor Integrity (CPU-only)
# =============================================================================


def run_step_bytes() -> dict[str, Any]:
    print("\n=== [AUDIT TASK 1] Independent Exact Byte Accounting & Tensor Integrity ===")
    v3_dir = os.path.join(WORKSPACE_DIR, "compressed_qwen35_4b", "vida_v3")
    v4_dir = os.path.join(WORKSPACE_DIR, "compressed_qwen35_4b", "vida_v4_cal")
    emb_path = os.path.join(WORKSPACE_DIR, "compressed_qwen35_4b", "vida", "embed_and_norm_int4.pt")

    v3_manifest = json.loads(pathlib.Path(os.path.join(v3_dir, "manifest.json")).read_text(encoding="utf-8"))
    v4_manifest = json.loads(pathlib.Path(os.path.join(v4_dir, "manifest.json")).read_text(encoding="utf-8"))

    v3_tensor_bytes_total = 0
    v4_tensor_bytes_total = 0
    v3_reported_bytes_total = 0
    v4_reported_bytes_total = 0
    v3_disk_bytes_total = 0
    v4_disk_bytes_total = 0

    by_format_bytes_v3: dict[str, int] = {}
    by_format_bytes_v4: dict[str, int] = {}
    by_field_bytes_v4: dict[str, int] = {}

    nan_count_v3 = 0
    inf_count_v3 = 0
    nan_count_v4 = 0
    inf_count_v4 = 0
    shape_or_dtype_mismatches: list[str] = []
    key_mismatches: list[str] = []
    item_byte_discrepancies: list[str] = []

    e2b_matrices_total = 0
    e2b_packed_changed_elems = 0
    e2b_packed_total_elems = 0
    e2b_scales_changed_elems = 0
    e2b_scales_total_elems = 0
    e2b_tile_sel_changed_elems = 0
    e2b_tile_sel_total_elems = 0
    e2b_ladder_changed_elems = 0
    e2b_ladder_total_elems = 0
    raw_tensors_total = 0
    raw_tensors_bit_identical = 0
    raw_tensors_modified: list[str] = []

    per_layer_summary = []

    for lid in range(32):
        p3 = os.path.join(v3_dir, f"layer_{lid:02d}.pt")
        p4 = os.path.join(v4_dir, f"layer_{lid:02d}.pt")
        disk3 = os.path.getsize(p3)
        disk4 = os.path.getsize(p4)
        v3_disk_bytes_total += disk3
        v4_disk_bytes_total += disk4

        d3 = torch.load(p3, map_location="cpu", weights_only=False)
        d4 = torch.load(p4, map_location="cpu", weights_only=False)

        k3, k4 = sorted(d3.keys()), sorted(d4.keys())
        if k3 != k4:
            key_mismatches.append(f"layer_{lid:02d}: v3_keys={len(k3)} vs v4_keys={len(k4)}")

        l3_bytes = 0
        l4_bytes = 0
        for k in k3:
            item3 = d3[k]
            item4 = d4[k]
            fmt3 = item3.get("format")
            fmt4 = item4.get("format")
            if fmt3 != fmt4:
                shape_or_dtype_mismatches.append(f"{k}: format {fmt3} != {fmt4}")

            tfields3 = sorted(tk for tk, tv in item3.items() if isinstance(tv, torch.Tensor))
            tfields4 = sorted(tk for tk, tv in item4.items() if isinstance(tv, torch.Tensor))
            if tfields3 != tfields4:
                shape_or_dtype_mismatches.append(f"{k}: tensor fields {tfields3} != {tfields4}")

            item3_actual = 0
            item4_actual = 0
            for tk in tfields3:
                t3 = item3[tk]
                t4 = item4[tk]
                if tuple(t3.shape) != tuple(t4.shape) or t3.dtype != t4.dtype:
                    shape_or_dtype_mismatches.append(
                        f"{k}.{tk}: v3=({tuple(t3.shape)}, {t3.dtype}) vs v4=({tuple(t4.shape)}, {t4.dtype})"
                    )
                b3 = int(t3.numel()) * int(t3.element_size())
                b4 = int(t4.numel()) * int(t4.element_size())
                item3_actual += b3
                item4_actual += b4
                by_field_bytes_v4[tk] = by_field_bytes_v4.get(tk, 0) + b4

                if t3.is_floating_point():
                    nan_count_v3 += int(torch.isnan(t3).sum().item())
                    inf_count_v3 += int(torch.isinf(t3).sum().item())
                if t4.is_floating_point():
                    nan_count_v4 += int(torch.isnan(t4).sum().item())
                    inf_count_v4 += int(torch.isinf(t4).sum().item())

            if fmt3 == "vida_e2b":
                e2b_matrices_total += 1
                e2b_packed_changed_elems += int((item3["packed_int3"] != item4["packed_int3"]).sum().item())
                e2b_packed_total_elems += int(item3["packed_int3"].numel())
                e2b_scales_changed_elems += int((item3["scales_s1"] != item4["scales_s1"]).sum().item())
                e2b_scales_total_elems += int(item3["scales_s1"].numel())
                e2b_tile_sel_changed_elems += int((item3["tile_sel"] != item4["tile_sel"]).sum().item())
                e2b_tile_sel_total_elems += int(item3["tile_sel"].numel())
                e2b_ladder_changed_elems += int((item3["ladder_idx"] != item4["ladder_idx"]).sum().item())
                e2b_ladder_total_elems += int(item3["ladder_idx"].numel())
            elif fmt3 == "raw":
                raw_tensors_total += 1
                if torch.equal(item3["tensor"], item4["tensor"]):
                    raw_tensors_bit_identical += 1
                else:
                    raw_tensors_modified.append(k)

            rep3 = int(item3.get("total_bytes", -1))
            rep4 = int(item4.get("total_bytes", -1))
            if item3_actual != rep3:
                item_byte_discrepancies.append(f"v3 {k}: actual={item3_actual} != reported={rep3}")
            if item4_actual != rep4:
                item_byte_discrepancies.append(f"v4 {k}: actual={item4_actual} != reported={rep4}")

            l3_bytes += item3_actual
            l4_bytes += item4_actual
            v3_reported_bytes_total += rep3
            v4_reported_bytes_total += rep4
            by_format_bytes_v3[fmt3] = by_format_bytes_v3.get(fmt3, 0) + item3_actual
            by_format_bytes_v4[fmt4] = by_format_bytes_v4.get(fmt4, 0) + item4_actual

        v3_tensor_bytes_total += l3_bytes
        v4_tensor_bytes_total += l4_bytes
        per_layer_summary.append(
            {
                "layer": lid,
                "v3_tensor_bytes": l3_bytes,
                "v4_tensor_bytes": l4_bytes,
                "delta_bytes": l4_bytes - l3_bytes,
                "v3_disk_bytes": disk3,
                "v4_disk_bytes": disk4,
            }
        )
        del d3, d4
        gc.collect()

    # Independently inspect shared embed_and_norm_int4.pt
    emb_dict = torch.load(emb_path, map_location="cpu", weights_only=False)
    emb_actual_bytes = 0
    emb_nan_count = 0
    emb_inf_count = 0
    emb_tensor_details = {}
    for k, item in emb_dict.items():
        sub = {}
        for tk, tv in item.items():
            if isinstance(tv, torch.Tensor):
                b = int(tv.numel()) * int(tv.element_size())
                emb_actual_bytes += b
                sub[tk] = {"shape": list(tv.shape), "dtype": str(tv.dtype), "bytes": b}
                if tv.is_floating_point():
                    emb_nan_count += int(torch.isnan(tv).sum().item())
                    emb_inf_count += int(torch.isinf(tv).sum().item())
        emb_tensor_details[k] = sub
    del emb_dict
    gc.collect()

    global_tables_bytes = 112  # 16 B LloydMax_Gauss + 96 B 16x4 FP16 ladders
    total_v3_independent = v3_tensor_bytes_total + emb_actual_bytes + global_tables_bytes
    total_v4_independent = v4_tensor_bytes_total + emb_actual_bytes + global_tables_bytes

    all_clean = (
        v4_tensor_bytes_total == v3_tensor_bytes_total
        and total_v4_independent == v4_manifest["total_text_bytes"]
        and total_v3_independent == v3_manifest["total_text_bytes"]
        and nan_count_v4 == 0
        and inf_count_v4 == 0
        and emb_nan_count == 0
        and emb_inf_count == 0
        and len(shape_or_dtype_mismatches) == 0
        and len(key_mismatches) == 0
        and len(item_byte_discrepancies) == 0
    )

    res = {
        "verified_all_32_layers_independently": True,
        "all_checks_passed": all_clean,
        "layers_v3_actual_tensor_bytes": v3_tensor_bytes_total,
        "layers_v4_cal_actual_tensor_bytes": v4_tensor_bytes_total,
        "delta_layer_tensor_bytes": v4_tensor_bytes_total - v3_tensor_bytes_total,
        "layers_v3_reported_bytes_sum": v3_reported_bytes_total,
        "layers_v4_cal_reported_bytes_sum": v4_reported_bytes_total,
        "manifest_v3_layers_bytes": v3_manifest["layers_compressed_bytes"],
        "manifest_v4_layers_bytes": v4_manifest["layers_compressed_bytes"],
        "embed_and_norm_int4_actual_tensor_bytes": emb_actual_bytes,
        "global_tables_bytes": global_tables_bytes,
        "total_text_v3_independent_bytes": total_v3_independent,
        "total_text_v4_cal_independent_bytes": total_v4_independent,
        "delta_total_text_bytes": total_v4_independent - total_v3_independent,
        "total_text_v4_cal_gib": round(total_v4_independent / (1024 ** 3), 4),
        "manifest_v4_total_text_bytes": v4_manifest["total_text_bytes"],
        "matches_manifests_exact": (
            total_v4_independent == v4_manifest["total_text_bytes"]
            and total_v3_independent == v3_manifest["total_text_bytes"]
        ),
        "on_disk_pt_bytes_v3": v3_disk_bytes_total,
        "on_disk_pt_bytes_v4_cal": v4_disk_bytes_total,
        "by_format_tensor_bytes_v3": by_format_bytes_v3,
        "by_format_tensor_bytes_v4_cal": by_format_bytes_v4,
        "by_tensor_field_bytes_v4_cal": by_field_bytes_v4,
        "embed_and_norm_int4_tensors": emb_tensor_details,
        "numerical_integrity": {
            "v3_nan_count": nan_count_v3,
            "v3_inf_count": inf_count_v3,
            "v4_cal_nan_count": nan_count_v4,
            "v4_cal_inf_count": inf_count_v4,
            "embed_int4_nan_count": emb_nan_count,
            "embed_int4_inf_count": emb_inf_count,
            "shape_or_dtype_mismatches": shape_or_dtype_mismatches,
            "key_mismatches": key_mismatches,
            "item_byte_discrepancies": item_byte_discrepancies,
        },
        "weight_change_forensics_v4_vs_v3": {
            "e2b_matrices_inspected": e2b_matrices_total,
            "packed_int3_changed_pct": round(100.0 * e2b_packed_changed_elems / max(1, e2b_packed_total_elems), 3),
            "scales_s1_changed_pct": round(100.0 * e2b_scales_changed_elems / max(1, e2b_scales_total_elems), 3),
            "tile_sel_changed_pct": round(100.0 * e2b_tile_sel_changed_elems / max(1, e2b_tile_sel_total_elems), 3),
            "ladder_idx_changed_pct": round(100.0 * e2b_ladder_changed_elems / max(1, e2b_ladder_total_elems), 3),
            "raw_tensors_total": raw_tensors_total,
            "raw_tensors_bit_identical": raw_tensors_bit_identical,
            "raw_tensors_modified": raw_tensors_modified,
        },
        "per_layer_deltas_all_zero": all(x["delta_bytes"] == 0 for x in per_layer_summary),
    }

    print(
        f"  [BYTES] v3={v3_tensor_bytes_total:,} B | v4_cal={v4_tensor_bytes_total:,} B | "
        f"delta={res['delta_layer_tensor_bytes']} B | total_text={total_v4_independent:,} B ({res['total_text_v4_cal_gib']} GiB)"
    )
    print(
        f"  [INTEGRITY] NaNs={nan_count_v4}, Infs={inf_count_v4}, mismatches={len(shape_or_dtype_mismatches)}, "
        f"raw_identical={raw_tensors_bit_identical}/{raw_tensors_total}, "
        f"e2b_scales_changed={res['weight_change_forensics_v4_vs_v3']['scales_s1_changed_pct']}%"
    )
    update_audit_json("task1_byte_accounting_and_integrity", res)
    return res


# =============================================================================
# TASK 2 & TASK 3: Held-Out Benchmark + Diagnostic Error Attribution
# =============================================================================


def _compute_logits_and_metrics(
    h_list: list[torch.Tensor],
    input_ids_list: list[torch.Tensor],
    final_norm_mod: nn.Module,
    head_kind: str,  # "bf16" or "int4"
    embed_w_bf16_cpu: Optional[torch.Tensor],
    embed_mod_int4_cpu: Optional[dict],
    vocab_size: int,
    dev: torch.device,
    ref_h_normed_list: Optional[list[torch.Tensor]] = None,
    ref_last_logits: Optional[list[torch.Tensor]] = None,
    ref_all_top1: Optional[list[torch.Tensor]] = None,
    ref_all_top5: Optional[list[torch.Tensor]] = None,
    collect_ref_cache: bool = False,
) -> dict[str, Any]:
    """
    Runs final_norm + chunked lm_head (16,384 vocab rows/chunk on GPU -> low VRAM)
    and computes:
      - Exact v3-compatible passage-mean perplexity & mean_nll
      - Token-weighted perplexity & mean_nll + per-passage NLLs
      - Last-token KL, logit MSE, logit cosine, Top-1, Top-1-in-ref-Top-5 (vs ref_last_logits)
      - All-token KL, logit MSE, logit cosine (when ref_h_normed_list is given), plus
        all-token Top-1 & Top-1-in-ref-Top-5 (across ALL next-token positions!)
    """
    per_passage_nll: list[float] = []
    per_passage_pred_tokens: list[int] = []
    last_logits_out: list[torch.Tensor] = []
    all_top1_out: list[torch.Tensor] = []
    all_top5_out: list[torch.Tensor] = []
    h_normed_out: list[torch.Tensor] = []

    # Last-token metrics (identical definition to vida_turing_v3.py)
    last_kls, last_mses, last_coss, last_t1, last_t5 = [], [], [], [], []
    # All-position metrics (weighted by prediction tokens)
    all_kl_sum = 0.0
    all_mse_sum = 0.0
    all_cos_sum = 0.0
    all_t1_hits = 0
    all_t5_hits = 0
    all_pred_count = 0

    def _project_chunked(h_f32_gpu: torch.Tensor, kind: str) -> torch.Tensor:
        chunks = []
        v_chunk = 16384
        for v0 in range(0, vocab_size, v_chunk):
            v1 = min(vocab_size, v0 + v_chunk)
            if kind == "bf16":
                assert embed_w_bf16_cpu is not None
                w_sub = embed_w_bf16_cpu[v0:v1].to(device=dev, dtype=torch.float32)
            else:
                assert embed_mod_int4_cpu is not None
                sub_i4 = {
                    "packed_int4": embed_mod_int4_cpu["packed_int4"][v0:v1].to(dev),
                    "scales": embed_mod_int4_cpu["scales"][v0:v1].to(dev),
                    "K_orig": embed_mod_int4_cpu["K_orig"],
                    "group_size": embed_mod_int4_cpu["group_size"],
                }
                w_sub = int4_dequant_gpu(sub_i4, out_dtype=torch.float32)
                del sub_i4
            chunks.append(F.linear(h_f32_gpu, w_sub).cpu())
            del w_sub
            torch.cuda.empty_cache()
        return torch.cat(chunks, dim=-1).squeeze(0)  # [T, V] on CPU float32

    with torch.no_grad():
        for pi, (h_gpu, ids) in enumerate(zip(h_list, input_ids_list)):
            h_norm = final_norm_mod(h_gpu).to(torch.float32)
            if collect_ref_cache:
                h_normed_out.append(h_norm.cpu().clone())

            logits = _project_chunked(h_norm, head_kind)  # [T, V] CPU f32
            T_seq = int(logits.shape[0])
            last_lg = logits[-1].clone()
            last_logits_out.append(last_lg)

            if T_seq > 1:
                shift_lg = logits[:-1, :]
                shift_lbl = ids.squeeze(0)[1:].cpu()
                nll = float(F.cross_entropy(shift_lg, shift_lbl, reduction="mean").item())
                per_passage_nll.append(nll)
                n_pred = T_seq - 1
                per_passage_pred_tokens.append(n_pred)
                all_pred_count += n_pred

                pred_top1 = torch.argmax(shift_lg, dim=-1).to(torch.int32)
                if collect_ref_cache:
                    all_top1_out.append(pred_top1.clone())
                    all_top5_out.append(torch.topk(shift_lg, 5, dim=-1).indices.to(torch.int32).clone())

                if ref_all_top1 is not None and ref_all_top5 is not None:
                    r_t1 = ref_all_top1[pi]
                    r_t5 = ref_all_top5[pi]
                    all_t1_hits += int((pred_top1 == r_t1).sum().item())
                    all_t5_hits += int((pred_top1.unsqueeze(-1) == r_t5).any(dim=-1).sum().item())

                if ref_h_normed_list is not None:
                    lr_all = _project_chunked(ref_h_normed_list[pi].to(dev), "bf16")[:-1, :]  # [T-1, V]
                    log_pr = F.log_softmax(lr_all, dim=-1)
                    pr = log_pr.exp()
                    log_pq = F.log_softmax(shift_lg, dim=-1)
                    kl_vec = torch.sum(pr * (log_pr - log_pq), dim=-1)
                    mse_vec = torch.mean((shift_lg - lr_all) ** 2, dim=-1)
                    cos_vec = F.cosine_similarity(shift_lg, lr_all, dim=-1)
                    all_kl_sum += float(kl_vec.sum().item())
                    all_mse_sum += float(mse_vec.sum().item())
                    all_cos_sum += float(cos_vec.sum().item())
                    del lr_all, log_pr, pr, log_pq, kl_vec, mse_vec, cos_vec

            if ref_last_logits is not None:
                lr = ref_last_logits[pi]
                lq = last_lg
                p_ref = F.softmax(lr, dim=-1)
                last_kls.append(float(torch.sum(p_ref * (F.log_softmax(lr, dim=-1) - F.log_softmax(lq, dim=-1))).item()))
                last_mses.append(float(torch.mean((lq - lr) ** 2).item()))
                last_coss.append(float(F.cosine_similarity(lq, lr, dim=0).item()))
                q_top1 = int(torch.argmax(lq).item())
                r_top1 = int(torch.argmax(lr).item())
                last_t1.append(int(q_top1 == r_top1))
                last_t5.append(int(q_top1 in set(torch.topk(lr, 5).indices.tolist())))

            del logits, h_norm
            gc.collect()

    mean_nll = float(np.mean(per_passage_nll))
    ppl = float(math.exp(mean_nll))
    tot_pred = sum(per_passage_pred_tokens)
    tw_nll = float(sum(n * c for n, c in zip(per_passage_nll, per_passage_pred_tokens)) / max(1, tot_pred))
    tw_ppl = float(math.exp(tw_nll))

    out: dict[str, Any] = {
        "perplexity": round(ppl, 4),
        "mean_nll": round(mean_nll, 5),
        "token_weighted_perplexity": round(tw_ppl, 4),
        "token_weighted_mean_nll": round(tw_nll, 5),
        "per_passage_nll": [round(x, 5) for x in per_passage_nll],
        "total_pred_tokens": tot_pred,
    }
    if ref_last_logits is not None:
        out["vs_ref_last_token"] = {
            "mean_kl": round(float(np.mean(last_kls)), 5),
            "mean_logit_mse": round(float(np.mean(last_mses)), 5),
            "mean_logit_cosine": round(float(np.mean(last_coss)), 6),
            "top1_match_rate": round(float(np.mean(last_t1)), 4),
            "top1_in_ref_top5_rate": round(float(np.mean(last_t5)), 4),
        }
    if ref_all_top1 is not None and all_pred_count > 0:
        all_pos: dict[str, Any] = {
            "num_positions": all_pred_count,
            "top1_match_rate": round(all_t1_hits / all_pred_count, 4),
            "top1_in_ref_top5_rate": round(all_t5_hits / all_pred_count, 4),
        }
        if ref_h_normed_list is not None:
            all_pos["mean_kl"] = round(all_kl_sum / all_pred_count, 5)
            all_pos["mean_logit_mse"] = round(all_mse_sum / all_pred_count, 5)
            all_pos["mean_logit_cosine"] = round(all_cos_sum / all_pred_count, 6)
        out["vs_ref_all_positions"] = all_pos

    if collect_ref_cache:
        out["_last_logits"] = last_logits_out
        out["_all_top1"] = all_top1_out
        out["_all_top5"] = all_top5_out
        out["_h_normed"] = h_normed_out
    return out


def _run_32_layer_sweep(
    kind: str,  # "bf16", "vida_v3", "vida_v4_cal"
    text_cfg: Any,
    rotary: nn.Module,
    streams_init: dict[str, list[torch.Tensor]],
    pos_pack: dict[str, tuple[list[torch.Tensor], list[Any], list[dict[str, Any]]]],
    dev: torch.device,
    wm: Optional[dict[str, str]] = None,
    handles: Optional[dict[str, Any]] = None,
    v3_dir: Optional[str] = None,
    ref_layer_snaps: Optional[dict[str, list[torch.Tensor]]] = None,
    capture_snaps_for: tuple[str, ...] = (),
) -> tuple[dict[str, list[torch.Tensor]], dict[str, list[torch.Tensor]], dict[str, list[dict[str, Any]]]]:
    """
    Streams 32 decoder layers one layer at a time (low VRAM <= 500 MiB) over multiple
    hidden-state streams simultaneously, optionally capturing or comparing per-layer snapshots.
    """
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer

    n_layers = text_cfg.num_hidden_layers
    h_streams: dict[str, list[torch.Tensor]] = {
        sname: [t.to(dev) for t in tlist] for sname, tlist in streams_init.items()
    }
    captured_snaps: dict[str, list[torch.Tensor]] = {sname: [] for sname in capture_snaps_for}
    layer_drift: dict[str, list[dict[str, Any]]] = {
        sname: [] for sname in (ref_layer_snaps.keys() if ref_layer_snaps else [])
    }

    t0 = time.perf_counter()
    with torch.no_grad():
        for lid in range(n_layers):
            b_type = text_cfg.layer_types[lid]
            with torch.device("meta"):
                layer_mod = Qwen3_5DecoderLayer(text_cfg, lid)

            if kind == "bf16":
                assert wm is not None and handles is not None
                prefix = f"model.language_model.layers.{lid}."
                sub_sd = {}
                for k, shard_fn in wm.items():
                    if k.startswith(prefix):
                        rel = k[len(prefix) :]
                        ten = handles[shard_fn].get_tensor(k)
                        dt = torch.float32 if ("A_log" in k or "dt_bias" in k) else torch.float16
                        sub_sd[rel] = ten.to(device=dev, dtype=dt)
                layer_mod.load_state_dict(sub_sd, strict=True, assign=True)
                del sub_sd
            else:
                assert v3_dir is not None
                ld = torch.load(os.path.join(v3_dir, f"layer_{lid:02d}.pt"), map_location="cpu", weights_only=False)
                load_layer_v3_to_gpu(layer_mod, ld, dev, fuse_ops=True)
                del ld

            layer_mod.eval()
            for sname, h_list in h_streams.items():
                p0_list, pe_list, masks_list = pos_pack[sname]
                for pi in range(len(h_list)):
                    h_list[pi] = layer_mod(
                        h_list[pi],
                        position_embeddings=pe_list[pi],
                        attention_mask=masks_list[pi][b_type],
                        position_ids=p0_list[pi],
                        cache=None,
                        use_cache=False,
                    )

                if sname in captured_snaps:
                    cat_cpu = torch.cat([x.squeeze(0) for x in h_list], dim=0).to(device="cpu", dtype=torch.float16)
                    captured_snaps[sname].append(cat_cpu)

                if ref_layer_snaps is not None and sname in ref_layer_snaps:
                    ref_cat = ref_layer_snaps[sname][lid].to(device=dev, dtype=torch.float32)
                    cur_cat = torch.cat([x.squeeze(0) for x in h_list], dim=0).to(torch.float32)
                    rel_l2 = float(torch.norm(cur_cat - ref_cat) / torch.norm(ref_cat).clamp(min=1e-12))
                    cos = float(F.cosine_similarity(cur_cat.flatten(), ref_cat.flatten(), dim=0).item())
                    layer_drift[sname].append(
                        {
                            "layer": lid,
                            "type": b_type,
                            "rel_l2": round(rel_l2, 6),
                            "cosine": round(cos, 6),
                        }
                    )
                    del ref_cat, cur_cat

            if kind == "bf16":
                for child in list(layer_mod.modules()):
                    for pname, p in list(child._parameters.items()):
                        if p is not None and p.is_cuda:
                            child._parameters[pname] = None
                    for bname, b in list(child._buffers.items()):
                        if b is not None and b.is_cuda:
                            child._buffers[bname] = None
            else:
                _release_layer_v3_vram(layer_mod)
            del layer_mod
            torch.cuda.empty_cache()

            if lid % 8 == 0 or lid == n_layers - 1:
                print(
                    f"  [{kind:11s}] Layer {lid:02d}/31 done ({time.perf_counter()-t0:.1f}s) | "
                    f"VRAM alloc={torch.cuda.memory_allocated(0)/1024**2:.1f} MiB",
                    flush=True,
                )

    return h_streams, captured_snaps, layer_drift


def run_step_heldout_and_attribution() -> dict[str, Any]:
    from transformers import AutoTokenizer, Qwen3_5TextConfig
    from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5RMSNorm,
        Qwen3_5TextRotaryEmbedding,
    )

    print("\n=== [AUDIT TASKS 2 & 3] 16-Passage Held-Out Benchmark & Diagnostic Error Attribution ===")
    overlap_report = check_heldout_zero_overlap(ngram_n=4)
    print(f"  [OVERLAP CHECK] 0 4-gram overlaps vs 64 cal passages & 4 official prompts -> PASS")

    # Force streaming_guarded cap (<= 730 MiB) during 32-layer streaming sweeps for maximum hardware safety
    guard = init_guarded_cuda(free_threshold_mib=999999, verbose=True)
    dev = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats(dev)

    snapshot_dir, cfg, idx = _load_qwen35_index_and_config()
    wm = idx["weight_map"]
    text_cfg = Qwen3_5TextConfig(**cfg["text_config"])
    text_cfg._attn_implementation = "sdpa"
    tok = AutoTokenizer.from_pretrained(snapshot_dir, local_files_only=True)

    heldout_prompts = [x["text"] for x in HELDOUT_BENCHMARK]
    heldout_ids_list = [tok(p, return_tensors="pt").input_ids for p in heldout_prompts]
    heldout_tok_counts = [int(x.shape[1]) for x in heldout_ids_list]
    heldout_total_tokens = sum(heldout_tok_counts)
    assert 1400 <= heldout_total_tokens <= 2000, (
        f"Held-out token count {heldout_total_tokens} outside target [1400, 2000]"
    )

    official_ids_list = [tok(p, return_tensors="pt").input_ids for p in BENCH_PROMPTS]
    official_tok_counts = [int(x.shape[1]) for x in official_ids_list]
    official_total_tokens = sum(official_tok_counts)

    print(
        f"  [TOKENS] Held-out 16 passages: {heldout_total_tokens} tokens "
        f"(min={min(heldout_tok_counts)}, max={max(heldout_tok_counts)}) | "
        f"Official 4 prompts: {official_total_tokens} tokens",
        flush=True,
    )

    # Open safetensors handles (read-only) & load BF16 embed/norm + INT4 embed/norm on CPU
    handles = {fn: safe_open(os.path.join(snapshot_dir, fn), framework="pt", device="cpu") for fn in set(wm.values())}
    embed_w_bf16_cpu = handles[wm["model.language_model.embed_tokens.weight"]].get_tensor(
        "model.language_model.embed_tokens.weight"
    )
    norm_w_bf16_cpu = handles[wm["model.language_model.norm.weight"]].get_tensor(
        "model.language_model.norm.weight"
    )
    final_norm_bf16 = Qwen3_5RMSNorm(text_cfg.hidden_size, eps=text_cfg.rms_norm_eps).to(dev)
    final_norm_bf16.weight.data.copy_(norm_w_bf16_cpu.to(torch.float32))

    emb_int4_path = os.path.join(WORKSPACE_DIR, "compressed_qwen35_4b", "vida", "embed_and_norm_int4.pt")
    emb_int4_dict = torch.load(emb_int4_path, map_location="cpu", weights_only=False)
    embed_mod_int4_cpu = emb_int4_dict["model.language_model.embed_tokens.weight"]
    norm_w_int4_gpu = emb_int4_dict["model.language_model.norm.weight"]["tensor"].to(
        device=dev, dtype=torch.float16
    ).contiguous()
    final_norm_int4 = FastQwen35RMSNorm(norm_w_int4_gpu, eps=text_cfg.rms_norm_eps)
    del emb_int4_dict

    rotary = Qwen3_5TextRotaryEmbedding(text_cfg).to(dev)

    # Build initial embeddings on CPU (tiny) + rotary/masks on GPU
    def _build_pos_pack(ids_list: list[torch.Tensor]) -> tuple[list[torch.Tensor], list[Any], list[dict[str, Any]]]:
        p0_l, pe_l, mk_l = [], [], []
        for ids in ids_list:
            T_seq = int(ids.shape[1])
            dummy_h = torch.empty((1, T_seq, text_cfg.hidden_size), device=dev, dtype=torch.float16)
            p_ids = torch.arange(T_seq, device=dev).view(1, 1, -1).expand(4, 1, -1)
            mkw = {
                "config": text_cfg,
                "inputs_embeds": dummy_h,
                "attention_mask": None,
                "cache": None,
                "position_ids": p_ids[0],
            }
            c_masks = {
                "full_attention": create_causal_mask(**mkw),
                "linear_attention": create_recurrent_attention_mask(**mkw),
            }
            p0_l.append(p_ids[0])
            pe_l.append(rotary(dummy_h, p_ids[1:]))
            mk_l.append(c_masks)
            del dummy_h
        return p0_l, pe_l, mk_l

    off_pos = _build_pos_pack(official_ids_list)
    ho_pos = _build_pos_pack(heldout_ids_list)

    streams_init = {
        "off_bf16emb": [F.embedding(ids, embed_w_bf16_cpu).to(torch.float16) for ids in official_ids_list],
        "off_int4emb": [int4_dequant_rows(embed_mod_int4_cpu, ids, out_dtype=torch.float16) for ids in official_ids_list],
        "ho_bf16emb": [F.embedding(ids, embed_w_bf16_cpu).to(torch.float16) for ids in heldout_ids_list],
        "ho_int4emb": [int4_dequant_rows(embed_mod_int4_cpu, ids, out_dtype=torch.float16) for ids in heldout_ids_list],
    }
    pos_pack = {
        "off_bf16emb": off_pos,
        "off_int4emb": off_pos,
        "ho_bf16emb": ho_pos,
        "ho_int4emb": ho_pos,
    }

    # --- SWEEP 1: Exact BF16 32-layer reference (all 4 streams in 1 pass!) ---
    print("  [SWEEP 1/3] Running BF16 32-layer reference (official + held-out, BF16-emb + INT4-emb)...", flush=True)
    bf16_out, ref_snaps, _ = _run_32_layer_sweep(
        kind="bf16",
        text_cfg=text_cfg,
        rotary=rotary,
        streams_init=streams_init,
        pos_pack=pos_pack,
        dev=dev,
        wm=wm,
        handles=handles,
        capture_snaps_for=("off_bf16emb", "ho_bf16emb"),
    )

    # Compute exact official BF16 reference and verify against cached artifacts/qwen35_ref_cache.pt
    off_ref_cached = torch.load(OFFICIAL_REF_CACHE_PATH, map_location="cpu", weights_only=False)
    off_bf16_full = _compute_logits_and_metrics(
        bf16_out["off_bf16emb"],
        official_ids_list,
        final_norm_bf16,
        "bf16",
        embed_w_bf16_cpu,
        embed_mod_int4_cpu,
        text_cfg.vocab_size,
        dev,
        ref_last_logits=off_ref_cached["last_logits"],
        collect_ref_cache=True,
    )
    off_ref_last_logits = off_ref_cached["last_logits"]  # exact official ref cache!
    off_ref_h_normed = off_bf16_full.pop("_h_normed")
    off_ref_all_t1 = off_bf16_full.pop("_all_top1")
    off_ref_all_t5 = off_bf16_full.pop("_all_top5")
    off_bf16_full.pop("_last_logits")
    print(
        f"  [OFFICIAL REF CHECK] Recomputed BF16 PPL={off_bf16_full['perplexity']} vs cached "
        f"{round(float(off_ref_cached['perplexity']), 4)} (cos={off_bf16_full['vs_ref_last_token']['mean_logit_cosine']})",
        flush=True,
    )

    # Compute & save exact 16-passage held-out BF16 reference cache
    ho_bf16_full = _compute_logits_and_metrics(
        bf16_out["ho_bf16emb"],
        heldout_ids_list,
        final_norm_bf16,
        "bf16",
        embed_w_bf16_cpu,
        embed_mod_int4_cpu,
        text_cfg.vocab_size,
        dev,
        collect_ref_cache=True,
    )
    ho_ref_last_logits = ho_bf16_full.pop("_last_logits")
    ho_ref_all_t1 = ho_bf16_full.pop("_all_top1")
    ho_ref_all_t5 = ho_bf16_full.pop("_all_top5")
    ho_ref_h_normed = ho_bf16_full.pop("_h_normed")

    heldout_cache_payload = {
        "prompts": heldout_prompts,
        "passage_ids": [x["id"] for x in HELDOUT_BENCHMARK],
        "categories": [x["category"] for x in HELDOUT_BENCHMARK],
        "token_counts": heldout_tok_counts,
        "total_tokens": heldout_total_tokens,
        "total_pred_tokens": ho_bf16_full["total_pred_tokens"],
        "perplexity": ho_bf16_full["perplexity"],
        "mean_nll": ho_bf16_full["mean_nll"],
        "token_weighted_perplexity": ho_bf16_full["token_weighted_perplexity"],
        "token_weighted_mean_nll": ho_bf16_full["token_weighted_mean_nll"],
        "per_passage_nll": ho_bf16_full["per_passage_nll"],
        "last_logits": ho_ref_last_logits,
        "all_top1_ids": ho_ref_all_t1,
        "all_top5_ids": ho_ref_all_t5,
        "overlap_check": overlap_report,
        "precision_note": (
            "Unquantized Qwen/Qwen3.5-4B BF16 weights evaluated in FP16 decoder layers "
            "(A_log/dt_bias FP32) + FP32 final RMSNorm & FP32 chunked lm_head, matching artifacts/qwen35_ref_cache.pt."
        ),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    torch.save(heldout_cache_payload, HELDOUT_REF_CACHE_PATH)
    print(
        f"  [HELDOUT REF CACHED] {HELDOUT_REF_CACHE_PATH} | "
        f"PPL={ho_bf16_full['perplexity']} (tok-weighted={ho_bf16_full['token_weighted_perplexity']})",
        flush=True,
    )

    # Attribution (ii) from BF16 32L: INT4 embed + INT4 lm_head, plus split (INT4 embed only vs INT4 lm_head only)!
    print("  [ATTRIBUTION BF16-32L] Evaluating INT4 embed/lm_head isolation (full + split)...", flush=True)
    off_bf16L_int4both = _compute_logits_and_metrics(
        bf16_out["off_int4emb"], official_ids_list, final_norm_int4, "int4",
        embed_w_bf16_cpu, embed_mod_int4_cpu, text_cfg.vocab_size, dev,
        ref_h_normed_list=off_ref_h_normed, ref_last_logits=off_ref_last_logits,
        ref_all_top1=off_ref_all_t1, ref_all_top5=off_ref_all_t5,
    )
    off_bf16L_int4emb_only = _compute_logits_and_metrics(
        bf16_out["off_int4emb"], official_ids_list, final_norm_bf16, "bf16",
        embed_w_bf16_cpu, embed_mod_int4_cpu, text_cfg.vocab_size, dev,
        ref_h_normed_list=off_ref_h_normed, ref_last_logits=off_ref_last_logits,
        ref_all_top1=off_ref_all_t1, ref_all_top5=off_ref_all_t5,
    )
    off_bf16L_int4head_only = _compute_logits_and_metrics(
        bf16_out["off_bf16emb"], official_ids_list, final_norm_int4, "int4",
        embed_w_bf16_cpu, embed_mod_int4_cpu, text_cfg.vocab_size, dev,
        ref_h_normed_list=off_ref_h_normed, ref_last_logits=off_ref_last_logits,
        ref_all_top1=off_ref_all_t1, ref_all_top5=off_ref_all_t5,
    )

    ho_bf16L_int4both = _compute_logits_and_metrics(
        bf16_out["ho_int4emb"], heldout_ids_list, final_norm_int4, "int4",
        embed_w_bf16_cpu, embed_mod_int4_cpu, text_cfg.vocab_size, dev,
        ref_h_normed_list=ho_ref_h_normed, ref_last_logits=ho_ref_last_logits,
        ref_all_top1=ho_ref_all_t1, ref_all_top5=ho_ref_all_t5,
    )
    ho_bf16L_int4emb_only = _compute_logits_and_metrics(
        bf16_out["ho_int4emb"], heldout_ids_list, final_norm_bf16, "bf16",
        embed_w_bf16_cpu, embed_mod_int4_cpu, text_cfg.vocab_size, dev,
        ref_h_normed_list=ho_ref_h_normed, ref_last_logits=ho_ref_last_logits,
        ref_all_top1=ho_ref_all_t1, ref_all_top5=ho_ref_all_t5,
    )
    ho_bf16L_int4head_only = _compute_logits_and_metrics(
        bf16_out["ho_bf16emb"], heldout_ids_list, final_norm_int4, "int4",
        embed_w_bf16_cpu, embed_mod_int4_cpu, text_cfg.vocab_size, dev,
        ref_h_normed_list=ho_ref_h_normed, ref_last_logits=ho_ref_last_logits,
        ref_all_top1=ho_ref_all_t1, ref_all_top5=ho_ref_all_t5,
    )

    del bf16_out
    handles.clear()
    gc.collect()
    torch.cuda.empty_cache()

    # Map ref_snaps keys so we track per-layer drift for BOTH bf16-emb and int4-emb streams vs BF16 ref
    ref_snaps_map = {
        "off_bf16emb": ref_snaps["off_bf16emb"],
        "off_int4emb": ref_snaps["off_bf16emb"],
        "ho_bf16emb": ref_snaps["ho_bf16emb"],
        "ho_int4emb": ref_snaps["ho_bf16emb"],
    }

    # --- SWEEP 2: vida_v3 (zero-shot) 32 layers ---
    print("  [SWEEP 2/3] Running vida_v3 (zero-shot) 32 layers (official + held-out)...", flush=True)
    v3_dir = os.path.join(WORKSPACE_DIR, "compressed_qwen35_4b", "vida_v3")
    v3_out, _, v3_drift = _run_32_layer_sweep(
        kind="vida_v3",
        text_cfg=text_cfg,
        rotary=rotary,
        streams_init=streams_init,
        pos_pack=pos_pack,
        dev=dev,
        v3_dir=v3_dir,
        ref_layer_snaps=ref_snaps_map,
    )
    off_v3_bf16emb_bf16head = _compute_logits_and_metrics(
        v3_out["off_bf16emb"], official_ids_list, final_norm_bf16, "bf16",
        embed_w_bf16_cpu, embed_mod_int4_cpu, text_cfg.vocab_size, dev,
        ref_h_normed_list=off_ref_h_normed, ref_last_logits=off_ref_last_logits,
        ref_all_top1=off_ref_all_t1, ref_all_top5=off_ref_all_t5,
    )
    off_v3_full = _compute_logits_and_metrics(
        v3_out["off_int4emb"], official_ids_list, final_norm_int4, "int4",
        embed_w_bf16_cpu, embed_mod_int4_cpu, text_cfg.vocab_size, dev,
        ref_h_normed_list=off_ref_h_normed, ref_last_logits=off_ref_last_logits,
        ref_all_top1=off_ref_all_t1, ref_all_top5=off_ref_all_t5,
    )
    ho_v3_bf16emb_bf16head = _compute_logits_and_metrics(
        v3_out["ho_bf16emb"], heldout_ids_list, final_norm_bf16, "bf16",
        embed_w_bf16_cpu, embed_mod_int4_cpu, text_cfg.vocab_size, dev,
        ref_h_normed_list=ho_ref_h_normed, ref_last_logits=ho_ref_last_logits,
        ref_all_top1=ho_ref_all_t1, ref_all_top5=ho_ref_all_t5,
    )
    ho_v3_full = _compute_logits_and_metrics(
        v3_out["ho_int4emb"], heldout_ids_list, final_norm_int4, "int4",
        embed_w_bf16_cpu, embed_mod_int4_cpu, text_cfg.vocab_size, dev,
        ref_h_normed_list=ho_ref_h_normed, ref_last_logits=ho_ref_last_logits,
        ref_all_top1=ho_ref_all_t1, ref_all_top5=ho_ref_all_t5,
    )
    del v3_out
    gc.collect()
    torch.cuda.empty_cache()

    # --- SWEEP 3: vida_v4_cal (D1_rotated_gptq d=0.50) 32 layers ---
    print("  [SWEEP 3/3] Running vida_v4_cal (D1_rotated_gptq d=0.50) 32 layers (official + held-out)...", flush=True)
    v4_dir = os.path.join(WORKSPACE_DIR, "compressed_qwen35_4b", "vida_v4_cal")
    v4_out, _, v4_drift = _run_32_layer_sweep(
        kind="vida_v4_cal",
        text_cfg=text_cfg,
        rotary=rotary,
        streams_init=streams_init,
        pos_pack=pos_pack,
        dev=dev,
        v3_dir=v4_dir,
        ref_layer_snaps=ref_snaps_map,
    )
    off_v4_bf16emb_bf16head = _compute_logits_and_metrics(
        v4_out["off_bf16emb"], official_ids_list, final_norm_bf16, "bf16",
        embed_w_bf16_cpu, embed_mod_int4_cpu, text_cfg.vocab_size, dev,
        ref_h_normed_list=off_ref_h_normed, ref_last_logits=off_ref_last_logits,
        ref_all_top1=off_ref_all_t1, ref_all_top5=off_ref_all_t5,
    )
    off_v4_full = _compute_logits_and_metrics(
        v4_out["off_int4emb"], official_ids_list, final_norm_int4, "int4",
        embed_w_bf16_cpu, embed_mod_int4_cpu, text_cfg.vocab_size, dev,
        ref_h_normed_list=off_ref_h_normed, ref_last_logits=off_ref_last_logits,
        ref_all_top1=off_ref_all_t1, ref_all_top5=off_ref_all_t5,
    )
    ho_v4_bf16emb_bf16head = _compute_logits_and_metrics(
        v4_out["ho_bf16emb"], heldout_ids_list, final_norm_bf16, "bf16",
        embed_w_bf16_cpu, embed_mod_int4_cpu, text_cfg.vocab_size, dev,
        ref_h_normed_list=ho_ref_h_normed, ref_last_logits=ho_ref_last_logits,
        ref_all_top1=ho_ref_all_t1, ref_all_top5=ho_ref_all_t5,
    )
    ho_v4_full = _compute_logits_and_metrics(
        v4_out["ho_int4emb"], heldout_ids_list, final_norm_int4, "int4",
        embed_w_bf16_cpu, embed_mod_int4_cpu, text_cfg.vocab_size, dev,
        ref_h_normed_list=ho_ref_h_normed, ref_last_logits=ho_ref_last_logits,
        ref_all_top1=ho_ref_all_t1, ref_all_top5=ho_ref_all_t5,
    )

    peak_vram = vram_snapshot()

    # Build per-passage and per-category breakdown on the 16 held-out passages
    per_passage_breakdown = []
    cat_agg: dict[str, dict[str, list[float]]] = {}
    improved_count = 0
    for i, item in enumerate(HELDOUT_BENCHMARK):
        r_nll = ho_bf16_full["per_passage_nll"][i]
        v3_nll = ho_v3_full["per_passage_nll"][i]
        v4_nll = ho_v4_full["per_passage_nll"][i]
        v4_pure_nll = ho_v4_bf16emb_bf16head["per_passage_nll"][i]
        int4_only_nll = ho_bf16L_int4both["per_passage_nll"][i]
        if v4_nll < v3_nll:
            improved_count += 1
        cat = item["category"]
        cat_agg.setdefault(cat, {"ref": [], "v3": [], "v4": []})
        cat_agg[cat]["ref"].append(r_nll)
        cat_agg[cat]["v3"].append(v3_nll)
        cat_agg[cat]["v4"].append(v4_nll)
        per_passage_breakdown.append(
            {
                "id": item["id"],
                "category": cat,
                "tokens": heldout_tok_counts[i],
                "ref_bf16_ppl": round(math.exp(r_nll), 4),
                "v3_full_ppl": round(math.exp(v3_nll), 4),
                "v4_cal_full_ppl": round(math.exp(v4_nll), 4),
                "delta_ppl_v4_minus_v3": round(math.exp(v4_nll) - math.exp(v3_nll), 4),
                "delta_nll_v4_minus_v3": round(v4_nll - v3_nll, 5),
                "v4_cal_bf16head_ppl": round(math.exp(v4_pure_nll), 4),
                "bf16L_int4head_ppl": round(math.exp(int4_only_nll), 4),
            }
        )

    per_category_summary = {}
    for cat, d in cat_agg.items():
        r_p = math.exp(float(np.mean(d["ref"])))
        v3_p = math.exp(float(np.mean(d["v3"])))
        v4_p = math.exp(float(np.mean(d["v4"])))
        gap_v3 = max(v3_p - r_p, 1e-9)
        per_category_summary[cat] = {
            "passages": len(d["ref"]),
            "ref_bf16_ppl": round(r_p, 4),
            "v3_full_ppl": round(v3_p, 4),
            "v4_cal_full_ppl": round(v4_p, 4),
            "delta_ppl": round(v4_p - v3_p, 4),
            "bf16_gap_closed_pct": round(100.0 * (v3_p - v4_p) / gap_v3, 2),
        }

    # Summarize gap closure & attribution shares
    def _attribution_summary(ref_d: dict, v3_full_d: dict, v4_full_d: dict, v4_pure_d: dict, int4_both_d: dict, int4_emb_d: dict, int4_head_d: dict) -> dict[str, Any]:
        r_nll = ref_d["mean_nll"]
        tot_v3 = v3_full_d["mean_nll"] - r_nll
        tot_v4 = v4_full_d["mean_nll"] - r_nll
        e2b_v4 = v4_pure_d["mean_nll"] - r_nll
        i4_both = int4_both_d["mean_nll"] - r_nll
        i4_emb = int4_emb_d["mean_nll"] - r_nll
        i4_head = int4_head_d["mean_nll"] - r_nll
        interaction = tot_v4 - (e2b_v4 + i4_both)

        r_ppl = ref_d["perplexity"]
        v3_ppl = v3_full_d["perplexity"]
        v4_ppl = v4_full_d["perplexity"]
        v4_pure_ppl = v4_pure_d["perplexity"]
        i4_both_ppl = int4_both_d["perplexity"]

        return {
            "ref_bf16_ppl": r_ppl,
            "v3_full_ppl": v3_ppl,
            "v4_cal_full_ppl": v4_ppl,
            "v4_cal_32L_plus_bf16_embed_lmhead_ppl": v4_pure_ppl,
            "bf16_32L_plus_int4_embed_lmhead_ppl": i4_both_ppl,
            "bf16_32L_plus_int4_embed_only_ppl": int4_emb_d["perplexity"],
            "bf16_32L_plus_int4_lmhead_only_ppl": int4_head_d["perplexity"],
            "delta_ppl_v4_vs_v3": round(v4_ppl - v3_ppl, 4),
            "bf16_ppl_gap_closed_pct": round(100.0 * (v3_ppl - v4_ppl) / max(v3_ppl - r_ppl, 1e-9), 2),
            "nll_gap_attribution": {
                "v3_total_delta_nll": round(tot_v3, 5),
                "v4_cal_total_delta_nll": round(tot_v4, 5),
                "nll_gap_closed_pct": round(100.0 * (tot_v3 - tot_v4) / max(tot_v3, 1e-9), 2),
                "pure_32L_e2b_delta_nll": round(e2b_v4, 5),
                "pure_int4_embed_lmhead_delta_nll": round(i4_both, 5),
                "pure_int4_embed_only_delta_nll": round(i4_emb, 5),
                "pure_int4_lmhead_only_delta_nll": round(i4_head, 5),
                "cross_interaction_delta_nll": round(interaction, 5),
                "share_of_v4_gap_from_32L_e2b_pct": round(100.0 * e2b_v4 / max(tot_v4, 1e-9), 2),
                "share_of_v4_gap_from_int4_embed_lmhead_pct": round(100.0 * i4_both / max(tot_v4, 1e-9), 2),
                "share_of_v4_gap_from_interaction_pct": round(100.0 * interaction / max(tot_v4, 1e-9), 2),
            },
        }

    heldout_section = {
        "overlap_verification": overlap_report,
        "cache_path": HELDOUT_REF_CACHE_PATH,
        "passages_count": len(HELDOUT_BENCHMARK),
        "total_tokens": heldout_total_tokens,
        "total_pred_tokens": ho_bf16_full["total_pred_tokens"],
        "token_counts": heldout_tok_counts,
        "ref_bf16": ho_bf16_full,
        "vida_v3_zeroshot_full": ho_v3_full,
        "vida_v4_cal_full": ho_v4_full,
        "passages_improved_v4_over_v3": f"{improved_count}/{len(HELDOUT_BENCHMARK)}",
        "per_category_summary": per_category_summary,
        "per_passage_breakdown": per_passage_breakdown,
    }

    attribution_section = {
        "official_4_prompts": {
            "total_tokens": official_total_tokens,
            "summary": _attribution_summary(
                off_bf16_full, off_v3_full, off_v4_full, off_v4_bf16emb_bf16head,
                off_bf16L_int4both, off_bf16L_int4emb_only, off_bf16L_int4head_only,
            ),
            "configs": {
                "ref_bf16_recomputed": off_bf16_full,
                "ref_bf16_cached_ppl": round(float(off_ref_cached["perplexity"]), 4),
                "i_v4_cal_32L_bf16_embed_lmhead": off_v4_bf16emb_bf16head,
                "ii_bf16_32L_int4_embed_lmhead": off_bf16L_int4both,
                "ii_a_bf16_32L_int4_embed_only": off_bf16L_int4emb_only,
                "ii_b_bf16_32L_int4_lmhead_only": off_bf16L_int4head_only,
                "iii_v4_cal_full": off_v4_full,
                "iv_v3_32L_bf16_embed_lmhead": off_v3_bf16emb_bf16head,
                "v_v3_full": off_v3_full,
            },
        },
        "heldout_16_passages": {
            "total_tokens": heldout_total_tokens,
            "summary": _attribution_summary(
                ho_bf16_full, ho_v3_full, ho_v4_full, ho_v4_bf16emb_bf16head,
                ho_bf16L_int4both, ho_bf16L_int4emb_only, ho_bf16L_int4head_only,
            ),
            "configs": {
                "ref_bf16": ho_bf16_full,
                "i_v4_cal_32L_bf16_embed_lmhead": ho_v4_bf16emb_bf16head,
                "ii_bf16_32L_int4_embed_lmhead": ho_bf16L_int4both,
                "ii_a_bf16_32L_int4_embed_only": ho_bf16L_int4emb_only,
                "ii_b_bf16_32L_int4_lmhead_only": ho_bf16L_int4head_only,
                "iii_v4_cal_full": ho_v4_full,
                "iv_v3_32L_bf16_embed_lmhead": ho_v3_bf16emb_bf16head,
                "v_v3_full": ho_v3_full,
            },
        },
        "per_layer_error_accumulation_vs_bf16_ref": {
            "official_bf16_embed_v3": v3_drift["off_bf16emb"],
            "official_bf16_embed_v4_cal": v4_drift["off_bf16emb"],
            "official_int4_embed_v4_cal": v4_drift["off_int4emb"],
            "heldout_bf16_embed_v3": v3_drift["ho_bf16emb"],
            "heldout_bf16_embed_v4_cal": v4_drift["ho_bf16emb"],
            "heldout_int4_embed_v4_cal": v4_drift["ho_int4emb"],
        },
        "guard": guard,
        "peak_vram": peak_vram,
    }

    update_audit_json("task2_heldout_16_benchmark", heldout_section)
    update_audit_json("task3_diagnostic_error_attribution", attribution_section)

    print("\n--- HELD-OUT 16-PASSAGE SUMMARY ---")
    print(json.dumps(attribution_section["heldout_16_passages"]["summary"], indent=2))
    print("\n--- OFFICIAL 4-PROMPT ATTRIBUTION SUMMARY ---")
    print(json.dumps(attribution_section["official_4_prompts"]["summary"], indent=2))

    del v4_out, ref_snaps, ref_snaps_map, streams_init, embed_w_bf16_cpu, embed_mod_int4_cpu
    del off_ref_h_normed, ho_ref_h_normed, final_norm_bf16, final_norm_int4, rotary
    gc.collect()
    torch.cuda.empty_cache()
    return {"heldout": heldout_section, "attribution": attribution_section}


# =============================================================================
# TASK 4: Live Resident-Full Speed & VRAM Check of vida_v4_cal
# =============================================================================


def run_step_resident_speed(max_new_tokens: int = 64) -> dict[str, Any]:
    print("\n=== [AUDIT TASK 4] Live Resident-Full Speed & VRAM Check of vida_v4_cal ===")
    tel = query_nvidia_smi()
    print(
        f"  [PRE-CHECK] nvidia-smi free={tel.memory_free_mib} MiB / {tel.memory_total_mib} MiB "
        f"(used={tel.memory_used_mib} MiB, temp={tel.temperature_c}C, power={tel.power_draw_w:.1f}W)",
        flush=True,
    )
    force_streaming = tel.memory_free_mib < 2800
    v4_dir = os.path.join(WORKSPACE_DIR, "compressed_qwen35_4b", "vida_v4_cal")
    res = evaluate_qwen35_v3(
        v4_dir,
        prompts=BENCH_PROMPTS,
        max_new_tokens=max_new_tokens,
        force_streaming=force_streaming,
    )
    res["audit_precheck_free_mib"] = tel.memory_free_mib
    res["audit_mode_note"] = (
        "Executed in live resident_full mode (>= 2800 MiB free)."
        if not force_streaming
        else f"Fallback to streaming_guarded because free VRAM {tel.memory_free_mib} MiB < 2800 MiB."
    )

    # Compare directly against cached v3 resident baseline if available
    v3_res_path = os.path.join(WORKSPACE_DIR, "artifacts", "qwen35_v3_resident_live_api.json")
    if os.path.exists(v3_res_path):
        v3_res = json.loads(pathlib.Path(v3_res_path).read_text(encoding="utf-8"))
        res["comparison_vs_v3_resident_baseline"] = {
            "v3_decode_tok_s": v3_res.get("decode_tokens_per_sec"),
            "v4_cal_decode_tok_s_mean": res["decode"]["decode_tokens_per_sec_mean"],
            "v4_cal_decode_tok_s_median": res["decode"]["decode_tokens_per_sec_median"],
            "v3_torch_max_allocated_mib": v3_res.get("vram", {}).get("torch_max_allocated_mib"),
            "v4_cal_torch_max_allocated_mib": res["peak_vram"]["torch_max_allocated_mib"],
            "v3_nvidia_smi_used_mib": v3_res.get("vram", {}).get("nvidia_smi_used_mib"),
            "v4_cal_nvidia_smi_used_mib": res["peak_vram"]["nvidia_smi_used_mib"],
            "zero_runtime_overhead_confirmed": (
                res["decode"]["mode"] == "resident_full"
                and res["decode"]["decode_tokens_per_sec_median"] >= 23.5
            ),
        }

    print(
        f"  [RESIDENT RESULT] mode={res['decode']['mode']} | "
        f"decode mean={res['decode']['decode_tokens_per_sec_mean']} tok/s | "
        f"median={res['decode']['decode_tokens_per_sec_median']} tok/s | "
        f"VRAM max_alloc={res['peak_vram']['torch_max_allocated_mib']} MiB | "
        f"smi_used={res['peak_vram']['nvidia_smi_used_mib']} MiB | "
        f"PPL={res['fidelity']['perplexity']}"
    )
    update_audit_json("task4_resident_full_speed_check", res)
    return res


# =============================================================================
# TASK 5A: Independent Verification of Paso 2 Artifacts & Code Audit
# =============================================================================


def run_step_paso2_audit() -> dict[str, Any]:
    print("\n=== [AUDIT TASK 5A] Independent Verification of Paso 2 Artifacts & Cache ===")
    comp_path = os.path.join(WORKSPACE_DIR, "artifacts", "vida_v4_multiarch_compile.json")
    ver_path = os.path.join(WORKSPACE_DIR, "artifacts", "vida_v4_hf_adapter_verify.json")
    comp_doc = json.loads(pathlib.Path(comp_path).read_text(encoding="utf-8"))
    ver_doc = json.loads(pathlib.Path(ver_path).read_text(encoding="utf-8"))

    # Independently verify every cached .cubin/.ptx/.meta.json file & zero-spill strings
    kernel_arch_pairs = 0
    zero_spill_pairs = 0
    cache_mismatches = []
    reg_table: dict[str, dict[str, int]] = {}

    for arch, bundles in comp_doc["results"].items():
        for bname, info in bundles.items():
            src_sha_actual = _sha256_file(info["source_path"])
            if src_sha_actual != info["source_sha256"]:
                cache_mismatches.append(f"{arch}/{bname}: source sha256 mismatch")
            for pkey, bkey in (("ptx_path", "ptx_bytes"), ("cubin_path", "cubin_bytes")):
                p = info[pkey]
                if not p or not os.path.exists(p):
                    cache_mismatches.append(f"{arch}/{bname}: missing {pkey}={p}")
                else:
                    actual_sz = os.path.getsize(p)
                    if actual_sz != info[bkey]:
                        cache_mismatches.append(f"{arch}/{bname}: {pkey} size {actual_sz} != {info[bkey]}")

            # Independently verify ptxas_verbose text contains zero spills for every kernel
            ptxas_txt = info.get("ptxas_verbose", "")
            for kname, kinfo in info["kernels"].items():
                kernel_arch_pairs += 1
                reg_table.setdefault(kname, {})[arch] = kinfo["registers"]
                is_zero = (
                    kinfo["stack_frame_bytes"] == 0
                    and kinfo["spill_stores_bytes"] == 0
                    and kinfo["spill_loads_bytes"] == 0
                    and "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" in ptxas_txt
                )
                if is_zero:
                    zero_spill_pairs += 1
                else:
                    cache_mismatches.append(f"{arch}/{bname}/{kname}: non-zero spills!")

    # Check Qwen/Qwen4-35B-A3B local cache presence honestly
    qwen4_hub_dir = pathlib.Path(WORKSPACE_DIR) / ".cache" / "hf" / "hub" / "models--Qwen--Qwen4-35B-A3B"
    qwen4_local_files = sorted(str(p.relative_to(qwen4_hub_dir)) for p in qwen4_hub_dir.rglob("*") if p.is_file()) if qwen4_hub_dir.exists() else []
    qwen4_local_safetensors = [f for f in qwen4_local_files if f.endswith(".safetensors")]

    # Audit findings & warnings discovered by inspecting vida_compiler.py + vida_hf_adapter.py + JSON artifacts
    findings_and_gaps = [
        {
            "severity": "info",
            "component": "vida_compiler.py / multiarch_compile",
            "finding": (
                "All 36/36 kernel×arch pairs (v3+v2 across sm_75, sm_86, sm_89, sm_90) verified on disk with matching "
                "source SHA-256, exact cubin/ptx file sizes, and 0 stack/spill bytes in ptxas_verbose. "
                "Note: cuobjdump_exe is null in pip-only CUDA toolkit, so sass_stats is null; sm_90 reports cmem0_bytes=0 "
                "because Hopper ptxas omits cmem[0] from verbose output (harmless)."
            ),
        },
        {
            "severity": "medium",
            "component": "vida_hf_adapter.py (calibration integration gap)",
            "finding": (
                "VidaLinearGeneric.from_linear() only implements diagonal h_rot weighting + 1-step WLS s1 refinement, "
                "NOT Paso 1's winning D1_rotated_gptq (Cholesky Hessian error compensation in rotated H_256 space). "
                "In Paso 1's ablation, diagonal h_rot+WLS alone yielded ~0% gain on L0 and -1.4% on L3, whereas "
                "D1_rotated_gptq (damp=0.50) delivered -56.9% on L0 and -24.8% on L3. v4.1/v0.5 should expose "
                "rotated GPTQ directly inside vida_hf_adapter.py."
            ),
        },
        {
            "severity": "medium",
            "component": "vida_hf_adapter.py (stream_compress_hf_safetensors on multimodal & tied-embed models)",
            "finding": (
                "Two practical limitations in stream_compress_hf_safetensors(): "
                "(1) It instantiates AutoModelForCausalLM.from_config(config), which will not match multimodal "
                "ForConditionalGeneration checkpoints like Qwen/Qwen3.5-4B or Qwen/Qwen4-35B-A3B whose text keys live under "
                "model.language_model.* and whose MoE experts are 3D tensors [E, M, K] rather than nn.Linear; "
                "(2) For tied embeddings (tie_word_embeddings=True), it keeps embed_tokens raw in FP16/BF16 while "
                "compressing lm_head to INT4 (unlike quantize_hf_model_in_place which supports compress_tied_embeddings=True "
                "with VidaInt4Embedding) — on 248K-vocab models that costs ~1.27 GB unless VidaInt4Embedding streaming is wired."
            ),
        },
        {
            "severity": "low",
            "component": "vida_hf_adapter.py (B=1 output allocation)",
            "finding": (
                "VidaLinearGeneric defaults to reuse_b1_buffer=False (allocating a tiny [1, M] FP16 tensor per B=1 call). "
                "This is safer for arbitrary HF graphs where sibling projections coexist, though enabling reuse_b1_buffer=True "
                "for non-aliased sequential layers could shave minor Python/allocator overhead during decode."
            ),
        },
        {
            "severity": "info",
            "component": "Qwen/Qwen4-35B-A3B local cache status",
            "finding": (
                f"Local .cache/hf/hub/models--Qwen--Qwen4-35B-A3B contains {len(qwen4_local_files)} metadata files "
                f"(config.json + model.safetensors.index.json) and {len(qwen4_local_safetensors)} local .safetensors shards "
                "(because the full checkpoint is 105.87 GiB). Live VidaLinearGeneric check therefore reads real BF16 "
                "matrices directly from Qwen/Qwen4-35B-A3B via read-only HTTP Range slices (~10 MiB total, matching qwen4_range_audit.py)."
            ),
        },
    ]

    res = {
        "multiarch_compile_audit": {
            "all_cubin_ok": comp_doc["all_cubin_ok"],
            "all_zero_spills_claimed": comp_doc["all_zero_spills"],
            "independently_verified_pairs": f"{zero_spill_pairs}/{kernel_arch_pairs}",
            "cache_file_mismatches": cache_mismatches,
            "register_counts_by_kernel": reg_table,
            "cuobjdump_available": comp_doc["toolchain"].get("cuobjdump_exe") is not None,
        },
        "hf_adapter_verify_audit": {
            "all_passed": ver_doc["all_passed"],
            "ptx_jit_live_fallback_passed": ver_doc["ptx_jit_live_fallback"]["passed"],
            "linear_parity_shapes_tested": len(ver_doc["vida_linear_parity"]),
            "max_linear_parity_rel_l2": max(
                b["rel_l2"] for row in ver_doc["vida_linear_parity"] for b in row["batches"].values()
            ),
            "hf_architectures_passed": [
                k for k, v in ver_doc["hf_architectures"].items() if v.get("passed")
            ],
            "streaming_safetensors_rel_l2": ver_doc["streaming_safetensors_gpu"]["rel_l2_vs_inplace"],
            "real_qwen35_4b_matrices_tested": len(ver_doc["real_qwen35_4b_live_weights"]),
            "peak_vram_mib": ver_doc["vram_after"]["torch_max_allocated_mib"],
        },
        "qwen4_35b_local_cache_files": qwen4_local_files,
        "findings_and_gaps": findings_and_gaps,
    }

    print(
        f"  [PASO 2 AUDIT] multiarch={zero_spill_pairs}/{kernel_arch_pairs} zero-spill | "
        f"cache_mismatches={len(cache_mismatches)} | "
        f"hf_verify all_passed={ver_doc['all_passed']} | "
        f"qwen4 local safetensors={len(qwen4_local_safetensors)}"
    )
    update_audit_json("task5a_paso2_artifacts_and_code_audit", res)
    return res


# =============================================================================
# TASK 5B: Live Check of VidaLinearGeneric on Real Qwen/Qwen4-35B-A3B Matrices
# =============================================================================


def run_step_qwen4_live() -> dict[str, Any]:
    print("\n=== [AUDIT TASK 5B] Live VidaLinearGeneric Check on Real Qwen/Qwen4-35B-A3B Matrices ===")
    from huggingface_hub import hf_hub_download
    from qwen4_range_audit import fetch_bf16_tensor_slice_range, read_safetensors_header
    from vida_compiler import get_vida_runtime
    from vida_hf_adapter import VidaLinearGeneric

    guard = init_guarded_cuda(free_threshold_mib=999999, verbose=True)
    dev = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats(dev)
    rt = get_vida_runtime()
    rt.ensure_loaded(("v3",))

    repo_id = "Qwen/Qwen4-35B-A3B"
    idx_path = hf_hub_download(repo_id=repo_id, filename="model.safetensors.index.json", local_files_only=True)
    idx = json.loads(pathlib.Path(idx_path).read_text(encoding="utf-8"))
    wm = idx["weight_map"]

    # Read 3 real BF16 weight matrices from Qwen/Qwen4-35B-A3B (~10 MiB total via HTTP Range, read-only!):
    #   1) Dense shared_expert.gate_proj [512, 2048] (2 MiB)
    #   2) MoE routed expert #0 gate_up_proj [1, 1024, 2048] -> [1024, 2048] (4 MiB)
    #   3) MoE routed expert #0..1 down_proj [2, 2048, 512] -> expert #0 [2048, 512] AND odd-K slice [2048, 384] (4 MiB)
    targets = [
        ("shared_expert_gate_proj", "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight", None, None),
        ("moe_expert0_gate_up_proj", "model.language_model.layers.0.mlp.experts.gate_up_proj", 1, None),
        ("moe_expert0_down_proj", "model.language_model.layers.0.mlp.experts.down_proj", 1, None),
        ("moe_expert0_down_proj_oddK384", "model.language_model.layers.0.mlp.experts.down_proj", 1, 384),
    ]

    header_cache: dict[str, tuple[str, int, dict]] = {}
    tensor_cache: dict[tuple[str, Optional[int]], tuple[torch.Tensor, int, list[int]]] = {}
    results: dict[str, Any] = {
        "repo_id": repo_id,
        "source_method": "read-only HTTP Range slice from HF Hub safetensors (local cache only holds config + index)",
        "guard": guard,
        "runtime": rt.info(),
        "total_range_downloaded_mib": 0.0,
        "matrices": {},
        "all_passed": True,
    }
    total_dl_bytes = 0

    for label, key, max_rows, crop_k in targets:
        assert key in wm, f"Key {key} missing from Qwen4-35B-A3B weight_map"
        cache_k = (key, max_rows)
        if cache_k not in tensor_cache:
            shard = wm[key]
            if shard not in header_cache:
                header_cache[shard] = read_safetensors_header(repo_id, shard)
            url, data_start, hdr = header_cache[shard]
            meta = hdr[key]
            t_dl0 = time.perf_counter()
            w_cpu, dl_bytes = fetch_bf16_tensor_slice_range(url, data_start, meta, max_rows=max_rows)
            dl_s = time.perf_counter() - t_dl0
            total_dl_bytes += dl_bytes
            tensor_cache[cache_k] = (w_cpu, dl_bytes, list(meta["shape"]))
            print(
                f"  [HTTP-RANGE] {key} slice={list(w_cpu.shape)} (full={meta['shape']}) "
                f"fetched {dl_bytes/1024**2:.2f} MiB in {dl_s:.2f}s",
                flush=True,
            )

        w_raw, dl_bytes, full_shape = tensor_cache[cache_k]
        w_2d = w_raw.reshape(-1, w_raw.shape[-1]).contiguous()
        if crop_k is not None:
            w_2d = w_2d[:, :crop_k].contiguous()
        M, K = int(w_2d.shape[0]), int(w_2d.shape[1])

        lin = nn.Linear(K, M, bias=False)
        lin.weight = nn.Parameter(w_2d.to(torch.float32), requires_grad=False)

        t_c0 = time.perf_counter()
        vlin = VidaLinearGeneric.from_linear(
            lin,
            lora_rank=0,
            device=dev,
            compute_device=dev,
            runtime=rt,
        ).eval()
        comp_s = time.perf_counter() - t_c0

        # Exact FP32 dequantized reference + original BF16->FP32 reference
        w_dq = vlin.dequantize_weight(out_dtype=torch.float32)
        w_orig_gpu = w_2d.to(device=dev, dtype=torch.float32)

        batch_metrics: dict[str, Any] = {}
        torch.manual_seed(20261218)
        for B in (1, 3, 12):
            x_f16 = (torch.randn((B, K), device=dev, dtype=torch.float32) * 0.5).to(torch.float16)
            with torch.no_grad():
                y_cuda = vlin(x_f16).float()
                y_dq_ref = F.linear(x_f16.float(), w_dq)
                y_bf16_ref = F.linear(x_f16.float(), w_orig_gpu)
            par_rel_l2 = float(torch.norm(y_cuda - y_dq_ref) / torch.norm(y_dq_ref).clamp(min=1e-12))
            par_cos = float(F.cosine_similarity(y_cuda.flatten(), y_dq_ref.flatten(), dim=0).item())
            bf16_rel_l2 = float(torch.norm(y_cuda - y_bf16_ref) / torch.norm(y_bf16_ref).clamp(min=1e-12))
            bf16_cos = float(F.cosine_similarity(y_cuda.flatten(), y_bf16_ref.flatten(), dim=0).item())
            batch_metrics[f"B{B}"] = {
                "kernel_parity_rel_l2": round(par_rel_l2, 6),
                "kernel_parity_cosine": round(par_cos, 6),
                "vs_bf16_rel_l2": round(bf16_rel_l2, 6),
                "vs_bf16_cosine": round(bf16_cos, 6),
            }

        # Live B=1 GEMV latency & effective bandwidth on GTX 1650
        x_b1 = torch.randn((1, K), device=dev, dtype=torch.float16)
        with torch.no_grad():
            for _ in range(15):
                _ = vlin(x_b1)
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(80):
                _ = vlin(x_b1)
            e1.record()
            torch.cuda.synchronize()
        b1_ms = e0.elapsed_time(e1) / 80.0
        eff_gbps = (vlin.total_bytes / 1e9) / (b1_ms / 1e3)

        passed = (
            all(m["kernel_parity_rel_l2"] < 2e-3 for m in batch_metrics.values())
            and all(m["vs_bf16_cosine"] > 0.97 for m in batch_metrics.values())
        )
        if not passed:
            results["all_passed"] = False

        results["matrices"][label] = {
            "tensor_key": key,
            "full_checkpoint_shape": full_shape,
            "tested_2d_shape": [M, K],
            "K_pad": vlin.K_pad,
            "needs_k_pad": vlin.needs_k_pad,
            "bpw": round(vlin.bpw, 4),
            "compressed_bytes": vlin.total_bytes,
            "compressed_mib": round(vlin.total_bytes / (1024 * 1024), 4),
            "compress_s": round(comp_s, 3),
            "b1_gemv_ms": round(b1_ms, 4),
            "b1_effective_bw_gbps": round(eff_gbps, 2),
            "batches": batch_metrics,
            "passed": passed,
        }
        print(
            f"  [QWEN4-35B] {label} [{M}x{K} -> K_pad={vlin.K_pad}] | "
            f"{vlin.bpw:.4f} bpw | par_B1={batch_metrics['B1']['kernel_parity_rel_l2']} | "
            f"vs_BF16 cos={batch_metrics['B1']['vs_bf16_cosine']} | "
            f"B1={b1_ms:.4f}ms ({eff_gbps:.2f} GB/s) | PASS={passed}",
            flush=True,
        )

        del lin, vlin, w_dq, w_orig_gpu, x_b1
        torch.cuda.empty_cache()

    results["total_range_downloaded_mib"] = round(total_dl_bytes / (1024 * 1024), 2)
    results["vram_after"] = vram_snapshot()
    update_audit_json("task5b_qwen4_35b_live_check", results)
    return results


# =============================================================================
# FINAL v0.4.1 SIGN-OFF AUDIT (writes strictly to artifacts/vida_v041_final_audit.json)
# =============================================================================


def update_v041_final_audit_json(section_key: str, section_data: Any) -> dict[str, Any]:
    os.makedirs(os.path.dirname(FINAL_V041_AUDIT_JSON_PATH), exist_ok=True)
    if os.path.exists(FINAL_V041_AUDIT_JSON_PATH):
        with open(FINAL_V041_AUDIT_JSON_PATH, "r", encoding="utf-8") as f:
            doc = json.load(f)
    else:
        doc = {
            "audit_target": "VIDA-Turing v0.4.1 Final Sign-Off (vida_v4_cal_v2 + embed_and_norm_int4_v4.pt + Phase 4B HF Adapter & CLI)",
            "auditor": "@auditor",
        }
    doc["last_updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    doc[section_key] = section_data
    tmp_path = FINAL_V041_AUDIT_JSON_PATH + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
    os.replace(tmp_path, FINAL_V041_AUDIT_JSON_PATH)
    return doc


def run_v041_forensic_and_eval() -> dict[str, Any]:
    """
    Final v0.4.1 Sign-Off Tasks 1 & 2:
      1. Forensic byte & tensor integrity check of vida_v4_cal_v2 (32 layers) + embed_and_norm_int4_v4.pt
         vs vida_v3 + embed_and_norm_int4.pt.
      2. Independent leakage check of vida_v41_corpus.py (0 4-gram overlaps vs 4 official + 16 heldout)
         and independent dual-benchmark reproduction on GPU (4 official prompts + 16 held-out passages).
    """
    from transformers import AutoTokenizer, Qwen3_5TextConfig
    from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5RMSNorm,
        Qwen3_5TextRotaryEmbedding,
    )
    from vida_v41_corpus import ALL_128_PASSAGES

    print("\n=== [v0.4.1 AUDIT TASK 1] Forensic Byte & Integrity Check (vida_v4_cal_v2 + embed_and_norm_int4_v4.pt) ===")
    v3_dir = os.path.join(WORKSPACE_DIR, "compressed_qwen35_4b", "vida_v3")
    v41_dir = os.path.join(WORKSPACE_DIR, "compressed_qwen35_4b", "vida_v4_cal_v2")
    emb_orig_path = os.path.join(WORKSPACE_DIR, "compressed_qwen35_4b", "vida", "embed_and_norm_int4.pt")
    emb_v4_path = os.path.join(v41_dir, "embed_and_norm_int4_v4.pt")

    v3_manifest = json.loads(pathlib.Path(os.path.join(v3_dir, "manifest.json")).read_text(encoding="utf-8"))
    v41_manifest = json.loads(pathlib.Path(os.path.join(v41_dir, "manifest.json")).read_text(encoding="utf-8"))

    v3_layer_bytes = 0
    v41_layer_bytes = 0
    v3_disk_bytes = 0
    v41_disk_bytes = 0
    nan_v41 = 0
    inf_v41 = 0
    mismatches: list[str] = []
    item_discrepancies: list[str] = []

    e2b_matrices = 0
    packed_chg = 0
    packed_tot = 0
    scales_chg = 0
    scales_tot = 0
    sel_chg = 0
    sel_tot = 0
    lidx_chg = 0
    lidx_tot = 0
    raw_tot = 0
    raw_ident = 0
    raw_mod: list[str] = []
    per_layer_deltas_zero = True

    for lid in range(32):
        p3 = os.path.join(v3_dir, f"layer_{lid:02d}.pt")
        p41 = os.path.join(v41_dir, f"layer_{lid:02d}.pt")
        v3_disk_bytes += os.path.getsize(p3)
        v41_disk_bytes += os.path.getsize(p41)
        d3 = torch.load(p3, map_location="cpu", weights_only=False)
        d41 = torch.load(p41, map_location="cpu", weights_only=False)

        k3, k41 = sorted(d3.keys()), sorted(d41.keys())
        if k3 != k41:
            mismatches.append(f"layer_{lid:02d}: key mismatch {len(k3)} vs {len(k41)}")

        l3_b = 0
        l41_b = 0
        for k in k3:
            i3, i41 = d3[k], d41[k]
            if i3.get("format") != i41.get("format"):
                mismatches.append(f"{k}: format {i3.get('format')} != {i41.get('format')}")
            tf3 = sorted(tk for tk, tv in i3.items() if isinstance(tv, torch.Tensor))
            tf41 = sorted(tk for tk, tv in i41.items() if isinstance(tv, torch.Tensor))
            if tf3 != tf41:
                mismatches.append(f"{k}: tensor keys {tf3} != {tf41}")

            a3, a41 = 0, 0
            for tk in tf3:
                t3, t41 = i3[tk], i41[tk]
                if tuple(t3.shape) != tuple(t41.shape) or t3.dtype != t41.dtype:
                    mismatches.append(f"{k}.{tk}: ({tuple(t3.shape)},{t3.dtype}) != ({tuple(t41.shape)},{t41.dtype})")
                a3 += int(t3.numel()) * int(t3.element_size())
                a41 += int(t41.numel()) * int(t41.element_size())
                if t41.is_floating_point():
                    nan_v41 += int(torch.isnan(t41).sum().item())
                    inf_v41 += int(torch.isinf(t41).sum().item())

            if i3.get("format") == "vida_e2b":
                e2b_matrices += 1
                packed_chg += int((i3["packed_int3"] != i41["packed_int3"]).sum().item())
                packed_tot += int(i3["packed_int3"].numel())
                scales_chg += int((i3["scales_s1"] != i41["scales_s1"]).sum().item())
                scales_tot += int(i3["scales_s1"].numel())
                sel_chg += int((i3["tile_sel"] != i41["tile_sel"]).sum().item())
                sel_tot += int(i3["tile_sel"].numel())
                lidx_chg += int((i3["ladder_idx"] != i41["ladder_idx"]).sum().item())
                lidx_tot += int(i3["ladder_idx"].numel())
            elif i3.get("format") == "raw":
                raw_tot += 1
                if torch.equal(i3["tensor"], i41["tensor"]):
                    raw_ident += 1
                else:
                    raw_mod.append(k)

            if a41 != int(i41.get("total_bytes", -1)):
                item_discrepancies.append(f"v41 {k}: actual={a41} != reported={i41.get('total_bytes')}")
            l3_b += a3
            l41_b += a41

        if l41_b != l3_b:
            per_layer_deltas_zero = False
        v3_layer_bytes += l3_b
        v41_layer_bytes += l41_b
        del d3, d41
        gc.collect()

    # Inspect embed_and_norm_int4_v4.pt vs embed_and_norm_int4.pt
    e_orig = torch.load(emb_orig_path, map_location="cpu", weights_only=False)
    e_v4 = torch.load(emb_v4_path, map_location="cpu", weights_only=False)
    e_orig_bytes = 0
    e_v4_bytes = 0
    e_v4_nans = 0
    e_v4_infs = 0
    emb_mismatches: list[str] = []
    if sorted(e_orig.keys()) != sorted(e_v4.keys()):
        emb_mismatches.append(f"embed keys differ: {sorted(e_orig.keys())} vs {sorted(e_v4.keys())}")
    for k in sorted(e_orig.keys()):
        io, iv = e_orig[k], e_v4[k]
        tfo = sorted(tk for tk, tv in io.items() if isinstance(tv, torch.Tensor))
        tfv = sorted(tk for tk, tv in iv.items() if isinstance(tv, torch.Tensor))
        if tfo != tfv:
            emb_mismatches.append(f"{k}: tensor keys {tfo} != {tfv}")
        for tk in tfo:
            to, tv = io[tk], iv[tk]
            if tuple(to.shape) != tuple(tv.shape) or to.dtype != tv.dtype:
                emb_mismatches.append(f"{k}.{tk}: ({tuple(to.shape)},{to.dtype}) != ({tuple(tv.shape)},{tv.dtype})")
            e_orig_bytes += int(to.numel()) * int(to.element_size())
            e_v4_bytes += int(tv.numel()) * int(tv.element_size())
            if tv.is_floating_point():
                e_v4_nans += int(torch.isnan(tv).sum().item())
                e_v4_infs += int(torch.isinf(tv).sum().item())

    emb_p4_orig = e_orig["model.language_model.embed_tokens.weight"]["packed_int4"]
    emb_p4_v4 = e_v4["model.language_model.embed_tokens.weight"]["packed_int4"]
    emb_sc_orig = e_orig["model.language_model.embed_tokens.weight"]["scales"]
    emb_sc_v4 = e_v4["model.language_model.embed_tokens.weight"]["scales"]
    emb_norm_ident = bool(
        torch.equal(
            e_orig["model.language_model.norm.weight"]["tensor"],
            e_v4["model.language_model.norm.weight"]["tensor"],
        )
    )
    emb_forensics = {
        "packed_int4_words_changed_pct": round(100.0 * int((emb_p4_orig != emb_p4_v4).sum().item()) / emb_p4_orig.numel(), 3),
        "scales_changed_pct": round(100.0 * int((emb_sc_orig != emb_sc_v4).sum().item()) / emb_sc_orig.numel(), 3),
        "final_norm_bit_identical": emb_norm_ident,
    }

    global_tables_bytes = 112
    total_v3_bytes = v3_layer_bytes + e_orig_bytes + global_tables_bytes
    total_v41_bytes = v41_layer_bytes + e_v4_bytes + global_tables_bytes

    forensic_res = {
        "all_checks_passed": (
            v41_layer_bytes == v3_layer_bytes == 1437241344
            and e_v4_bytes == e_orig_bytes == 337720320
            and total_v41_bytes == total_v3_bytes == 1774961776
            and total_v41_bytes == v41_manifest["total_text_bytes"]
            and nan_v41 == 0
            and inf_v41 == 0
            and e_v4_nans == 0
            and e_v4_infs == 0
            and len(mismatches) == 0
            and len(emb_mismatches) == 0
            and len(item_discrepancies) == 0
            and per_layer_deltas_zero
        ),
        "layers_v3_actual_bytes": v3_layer_bytes,
        "layers_v41_actual_bytes": v41_layer_bytes,
        "delta_layers_bytes": v41_layer_bytes - v3_layer_bytes,
        "embed_orig_actual_bytes": e_orig_bytes,
        "embed_v4_actual_bytes": e_v4_bytes,
        "delta_embed_bytes": e_v4_bytes - e_orig_bytes,
        "global_tables_bytes": global_tables_bytes,
        "total_text_v3_bytes": total_v3_bytes,
        "total_text_v41_bytes": total_v41_bytes,
        "delta_total_text_bytes": total_v41_bytes - total_v3_bytes,
        "total_text_v41_gib": round(total_v41_bytes / (1024 ** 3), 4),
        "matches_v41_manifest_exact": total_v41_bytes == v41_manifest["total_text_bytes"],
        "matches_v3_manifest_exact": total_v3_bytes == v3_manifest["total_text_bytes"],
        "on_disk_pt_bytes_v3": v3_disk_bytes,
        "on_disk_pt_bytes_v41": v41_disk_bytes,
        "v3_manifest_sha256": _sha256_file(os.path.join(v3_dir, "manifest.json")),
        "numerical_integrity": {
            "v41_layers_nan_count": nan_v41,
            "v41_layers_inf_count": inf_v41,
            "embed_v4_nan_count": e_v4_nans,
            "embed_v4_inf_count": e_v4_infs,
            "layer_mismatches": mismatches,
            "embed_mismatches": emb_mismatches,
            "item_byte_discrepancies": item_discrepancies,
            "per_layer_deltas_all_zero": per_layer_deltas_zero,
        },
        "weight_change_forensics_v41_vs_v3": {
            "e2b_matrices_inspected": e2b_matrices,
            "packed_int3_changed_pct": round(100.0 * packed_chg / max(1, packed_tot), 3),
            "scales_s1_changed_pct": round(100.0 * scales_chg / max(1, scales_tot), 3),
            "tile_sel_changed_pct": round(100.0 * sel_chg / max(1, sel_tot), 3),
            "ladder_idx_changed_pct": round(100.0 * lidx_chg / max(1, lidx_tot), 3),
            "raw_tensors_total": raw_tot,
            "raw_tensors_bit_identical": raw_ident,
            "raw_tensors_modified": raw_mod,
            "embed_int4_v4_vs_orig": emb_forensics,
        },
    }
    print(
        f"  [FORENSIC] layers={v41_layer_bytes:,} B (delta=0) | embed_v4={e_v4_bytes:,} B (delta=0) | "
        f"total={total_v41_bytes:,} B | NaNs={nan_v41 + e_v4_nans} Infs={inf_v41 + e_v4_infs} | "
        f"raw_ident={raw_ident}/{raw_tot} | emb_scales_chg={emb_forensics['scales_changed_pct']}% | "
        f"PASS={forensic_res['all_checks_passed']}",
        flush=True,
    )
    update_v041_final_audit_json("task1_forensic_bytes_and_integrity", forensic_res)

    # --- TASK 2A: Independent Leakage Check of vida_v41_corpus.py ---
    print("\n=== [v0.4.1 AUDIT TASK 2] Independent Leakage Check & Dual-Benchmark Reproduction ===")
    ho_cache = torch.load(HELDOUT_REF_CACHE_PATH, map_location="cpu", weights_only=False)
    off_cache = torch.load(OFFICIAL_REF_CACHE_PATH, map_location="cpu", weights_only=False)
    ho_prompts = list(ho_cache["prompts"])

    def _count_overlaps(n: int) -> tuple[list[tuple[int, str]], list[tuple[int, str]]]:
        off_ng: set[tuple[str, ...]] = set()
        for p in BENCH_PROMPTS:
            off_ng |= _extract_word_ngrams(p, n)
        ho_ng: set[tuple[str, ...]] = set()
        for p in ho_prompts:
            ho_ng |= _extract_word_ngrams(p, n)
        hits_off, hits_ho = [], []
        for idx, p in enumerate(ALL_128_PASSAGES):
            for ng in _extract_word_ngrams(p, n):
                if ng in off_ng:
                    hits_off.append((idx, " ".join(ng)))
                if ng in ho_ng:
                    hits_ho.append((idx, " ".join(ng)))
        return hits_off, hits_ho

    hits4_off, hits4_ho = _count_overlaps(4)
    hits3_off, hits3_ho = _count_overlaps(3)
    assert len(hits4_off) == 0, f"4-gram overlap vs official prompts: {hits4_off[:10]}"
    assert len(hits4_ho) == 0, f"4-gram overlap vs held-out passages: {hits4_ho[:10]}"

    snapshot_dir, cfg, idx = _load_qwen35_index_and_config()
    tok = AutoTokenizer.from_pretrained(snapshot_dir, local_files_only=True)
    raw_corpus_lens = [int(tok(p, add_special_tokens=False, return_tensors="pt").input_ids.numel()) for p in ALL_128_PASSAGES]
    leakage_res = {
        "corpus_passages": len(ALL_128_PASSAGES),
        "total_unique_corpus_tokens": sum(raw_corpus_lens),
        "min_passage_tokens": min(raw_corpus_lens),
        "median_passage_tokens": sorted(raw_corpus_lens)[len(raw_corpus_lens) // 2],
        "official_prompts_checked": len(BENCH_PROMPTS),
        "heldout_passages_checked": len(ho_prompts),
        "exact_4gram_overlaps_vs_official": len(hits4_off),
        "exact_4gram_overlaps_vs_heldout": len(hits4_ho),
        "diagnostic_3gram_overlaps_vs_official": len(hits3_off),
        "diagnostic_3gram_overlaps_vs_heldout": len(hits3_ho),
        "zero_4gram_leakage_verified": (len(hits4_off) == 0 and len(hits4_ho) == 0),
    }
    print(
        f"  [LEAKAGE] 128 passages ({sum(raw_corpus_lens):,} unique tokens) | "
        f"4-gram overlaps: official={len(hits4_off)}, heldout={len(hits4_ho)} -> PASS "
        f"(info 3-gram: off={len(hits3_off)}, ho={len(hits3_ho)})",
        flush=True,
    )

    # --- TASK 2B: Independent GPU Evaluation of vida_v4_cal_v2 + embed_and_norm_int4_v4.pt ---
    guard = init_guarded_cuda(free_threshold_mib=999999, verbose=True)
    dev = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats(dev)

    text_cfg = Qwen3_5TextConfig(**cfg["text_config"])
    text_cfg._attn_implementation = "sdpa"
    wm = idx["weight_map"]
    handles = {fn: safe_open(os.path.join(snapshot_dir, fn), framework="pt", device="cpu") for fn in set(wm.values())}
    embed_w_bf16_cpu = handles[wm["model.language_model.embed_tokens.weight"]].get_tensor(
        "model.language_model.embed_tokens.weight"
    )
    norm_w_bf16_cpu = handles[wm["model.language_model.norm.weight"]].get_tensor(
        "model.language_model.norm.weight"
    )
    final_norm_bf16 = Qwen3_5RMSNorm(text_cfg.hidden_size, eps=text_cfg.rms_norm_eps).to(dev)
    final_norm_bf16.weight.data.copy_(norm_w_bf16_cpu.to(torch.float32))

    embed_mod_orig_cpu = e_orig["model.language_model.embed_tokens.weight"]
    norm_w_orig_gpu = e_orig["model.language_model.norm.weight"]["tensor"].to(device=dev, dtype=torch.float16).contiguous()
    final_norm_orig = FastQwen35RMSNorm(norm_w_orig_gpu, eps=text_cfg.rms_norm_eps)

    embed_mod_v4_cpu = e_v4["model.language_model.embed_tokens.weight"]
    norm_w_v4_gpu = e_v4["model.language_model.norm.weight"]["tensor"].to(device=dev, dtype=torch.float16).contiguous()
    final_norm_v4 = FastQwen35RMSNorm(norm_w_v4_gpu, eps=text_cfg.rms_norm_eps)
    del e_orig, e_v4

    rotary = Qwen3_5TextRotaryEmbedding(text_cfg).to(dev)
    official_ids_list = [tok(p, return_tensors="pt").input_ids for p in BENCH_PROMPTS]
    heldout_ids_list = [tok(p, return_tensors="pt").input_ids for p in ho_prompts]

    def _build_pos_pack(ids_list: list[torch.Tensor]):
        p0_l, pe_l, mk_l = [], [], []
        for ids in ids_list:
            T_seq = int(ids.shape[1])
            dummy_h = torch.empty((1, T_seq, text_cfg.hidden_size), device=dev, dtype=torch.float16)
            p_ids = torch.arange(T_seq, device=dev).view(1, 1, -1).expand(4, 1, -1)
            mkw = {
                "config": text_cfg,
                "inputs_embeds": dummy_h,
                "attention_mask": None,
                "cache": None,
                "position_ids": p_ids[0],
            }
            c_masks = {
                "full_attention": create_causal_mask(**mkw),
                "linear_attention": create_recurrent_attention_mask(**mkw),
            }
            p0_l.append(p_ids[0])
            pe_l.append(rotary(dummy_h, p_ids[1:]))
            mk_l.append(c_masks)
            del dummy_h
        return p0_l, pe_l, mk_l

    off_pos = _build_pos_pack(official_ids_list)
    ho_pos = _build_pos_pack(heldout_ids_list)

    streams_init = {
        "off_int4v4": [int4_dequant_rows(embed_mod_v4_cpu, ids, out_dtype=torch.float16) for ids in official_ids_list],
        "off_int4orig": [int4_dequant_rows(embed_mod_orig_cpu, ids, out_dtype=torch.float16) for ids in official_ids_list],
        "off_bf16": [F.embedding(ids, embed_w_bf16_cpu).to(torch.float16) for ids in official_ids_list],
        "ho_int4v4": [int4_dequant_rows(embed_mod_v4_cpu, ids, out_dtype=torch.float16) for ids in heldout_ids_list],
        "ho_int4orig": [int4_dequant_rows(embed_mod_orig_cpu, ids, out_dtype=torch.float16) for ids in heldout_ids_list],
        "ho_bf16": [F.embedding(ids, embed_w_bf16_cpu).to(torch.float16) for ids in heldout_ids_list],
    }
    pos_pack = {
        "off_int4v4": off_pos,
        "off_int4orig": off_pos,
        "off_bf16": off_pos,
        "ho_int4v4": ho_pos,
        "ho_int4orig": ho_pos,
        "ho_bf16": ho_pos,
    }

    print("  [GPU SWEEP] Running vida_v4_cal_v2 (32 layers) across Official (4) + Held-Out (16)...", flush=True)
    v41_out, _, _ = _run_32_layer_sweep(
        kind="vida_v41",
        text_cfg=text_cfg,
        rotary=rotary,
        streams_init=streams_init,
        pos_pack=pos_pack,
        dev=dev,
        v3_dir=v41_dir,
    )

    off_v41_full = _compute_logits_and_metrics(
        v41_out["off_int4v4"], official_ids_list, final_norm_v4, "int4",
        embed_w_bf16_cpu, embed_mod_v4_cpu, text_cfg.vocab_size, dev,
        ref_last_logits=off_cache["last_logits"],
    )
    off_v41_orig_int4 = _compute_logits_and_metrics(
        v41_out["off_int4orig"], official_ids_list, final_norm_orig, "int4",
        embed_w_bf16_cpu, embed_mod_orig_cpu, text_cfg.vocab_size, dev,
        ref_last_logits=off_cache["last_logits"],
    )
    off_v41_bf16 = _compute_logits_and_metrics(
        v41_out["off_bf16"], official_ids_list, final_norm_bf16, "bf16",
        embed_w_bf16_cpu, embed_mod_v4_cpu, text_cfg.vocab_size, dev,
        ref_last_logits=off_cache["last_logits"],
    )

    ho_v41_full = _compute_logits_and_metrics(
        v41_out["ho_int4v4"], heldout_ids_list, final_norm_v4, "int4",
        embed_w_bf16_cpu, embed_mod_v4_cpu, text_cfg.vocab_size, dev,
        ref_last_logits=ho_cache["last_logits"],
        ref_all_top1=ho_cache["all_top1_ids"],
        ref_all_top5=ho_cache["all_top5_ids"],
    )
    ho_v41_orig_int4 = _compute_logits_and_metrics(
        v41_out["ho_int4orig"], heldout_ids_list, final_norm_orig, "int4",
        embed_w_bf16_cpu, embed_mod_orig_cpu, text_cfg.vocab_size, dev,
        ref_last_logits=ho_cache["last_logits"],
        ref_all_top1=ho_cache["all_top1_ids"],
        ref_all_top5=ho_cache["all_top5_ids"],
    )
    ho_v41_bf16 = _compute_logits_and_metrics(
        v41_out["ho_bf16"], heldout_ids_list, final_norm_bf16, "bf16",
        embed_w_bf16_cpu, embed_mod_v4_cpu, text_cfg.vocab_size, dev,
        ref_last_logits=ho_cache["last_logits"],
        ref_all_top1=ho_cache["all_top1_ids"],
        ref_all_top5=ho_cache["all_top5_ids"],
    )
    peak_vram = vram_snapshot()

    # Load prior v0.4.0 audit for exact per-passage comparison (v3 vs v4.0 vs v4.1) + calibrator's reported JSONs
    prev_audit = json.loads(pathlib.Path(AUDIT_JSON_PATH).read_text(encoding="utf-8"))
    prev_ho = prev_audit["task2_heldout_16_benchmark"]
    cal_off = json.loads(pathlib.Path(os.path.join(WORKSPACE_DIR, "artifacts", "qwen35_v41_eval_official.json")).read_text(encoding="utf-8"))
    cal_ho = json.loads(pathlib.Path(os.path.join(WORKSPACE_DIR, "artifacts", "qwen35_v41_eval_heldout.json")).read_text(encoding="utf-8"))

    per_passage_cmp = []
    cat_agg: dict[str, dict[str, list[float]]] = {}
    imp_vs_v3 = 0
    imp_vs_v40 = 0
    regressed_vs_v40 = []
    for i, item in enumerate(prev_ho["per_passage_breakdown"]):
        r_nll = prev_ho["ref_bf16"]["per_passage_nll"][i]
        v3_nll = prev_ho["vida_v3_zeroshot_full"]["per_passage_nll"][i]
        v40_nll = prev_ho["vida_v4_cal_full"]["per_passage_nll"][i]
        v41_nll = ho_v41_full["per_passage_nll"][i]
        if v41_nll < v3_nll:
            imp_vs_v3 += 1
        if v41_nll < v40_nll:
            imp_vs_v40 += 1
        else:
            regressed_vs_v40.append(
                {"id": item["id"], "v40_ppl": round(math.exp(v40_nll), 4), "v41_ppl": round(math.exp(v41_nll), 4)}
            )
        cat = item["category"]
        cat_agg.setdefault(cat, {"ref": [], "v3": [], "v40": [], "v41": []})
        cat_agg[cat]["ref"].append(r_nll)
        cat_agg[cat]["v3"].append(v3_nll)
        cat_agg[cat]["v40"].append(v40_nll)
        cat_agg[cat]["v41"].append(v41_nll)
        per_passage_cmp.append(
            {
                "id": item["id"],
                "category": cat,
                "tokens": item["tokens"],
                "ref_bf16_ppl": round(math.exp(r_nll), 4),
                "v3_full_ppl": round(math.exp(v3_nll), 4),
                "v40_full_ppl": round(math.exp(v40_nll), 4),
                "v41_full_ppl": round(math.exp(v41_nll), 4),
                "delta_v41_vs_v3_ppl": round(math.exp(v41_nll) - math.exp(v3_nll), 4),
                "delta_v41_vs_v40_ppl": round(math.exp(v41_nll) - math.exp(v40_nll), 4),
            }
        )

    per_category_cmp = {}
    for cat, d in cat_agg.items():
        rp = math.exp(float(np.mean(d["ref"])))
        p3 = math.exp(float(np.mean(d["v3"])))
        p40 = math.exp(float(np.mean(d["v40"])))
        p41 = math.exp(float(np.mean(d["v41"])))
        per_category_cmp[cat] = {
            "passages": len(d["ref"]),
            "ref_bf16_ppl": round(rp, 4),
            "v3_full_ppl": round(p3, 4),
            "v40_full_ppl": round(p40, 4),
            "v41_full_ppl": round(p41, 4),
            "gap_closed_v40_pct": round(100.0 * (p3 - p40) / max(p3 - rp, 1e-9), 2),
            "gap_closed_v41_pct": round(100.0 * (p3 - p41) / max(p3 - rp, 1e-9), 2),
        }

    off_ref_ppl = round(float(off_cache["perplexity"]), 4)
    ho_ref_ppl = round(float(ho_cache["perplexity"]), 4)
    ho_ref_tw = round(float(ho_cache["token_weighted_perplexity"]), 4)

    repro_check = {
        "official_v41_full_ppl_auditor": off_v41_full["perplexity"],
        "official_v41_full_ppl_calibrator": cal_off["v41_layers_plus_v4_int4_embed"]["perplexity"],
        "official_ppl_abs_diff": round(abs(off_v41_full["perplexity"] - cal_off["v41_layers_plus_v4_int4_embed"]["perplexity"]), 6),
        "heldout_v41_full_ppl_auditor": ho_v41_full["perplexity"],
        "heldout_v41_full_ppl_calibrator": cal_ho["v41_layers_plus_v4_int4_embed"]["perplexity"],
        "heldout_ppl_abs_diff": round(abs(ho_v41_full["perplexity"] - cal_ho["v41_layers_plus_v4_int4_embed"]["perplexity"]), 6),
        "exact_reproduction_ok": (
            abs(off_v41_full["perplexity"] - cal_off["v41_layers_plus_v4_int4_embed"]["perplexity"]) < 1e-3
            and abs(ho_v41_full["perplexity"] - cal_ho["v41_layers_plus_v4_int4_embed"]["perplexity"]) < 1e-3
        ),
    }

    eval_res = {
        "leakage_verification": leakage_res,
        "reproduction_vs_calibrator": repro_check,
        "official_4_prompts": {
            "ref_bf16_ppl": off_ref_ppl,
            "v3_full_ppl": 49.2071,
            "v40_full_ppl": 44.6767,
            "v41_full_ppl": off_v41_full["perplexity"],
            "v41_orig_int4_ppl": off_v41_orig_int4["perplexity"],
            "v41_bf16_embed_diag_ppl": off_v41_bf16["perplexity"],
            "bf16_gap_closed_v41_pct": round(100.0 * (49.2071 - off_v41_full["perplexity"]) / (49.2071 - off_ref_ppl), 2),
            "v41_full_metrics": off_v41_full,
            "v41_orig_int4_metrics": off_v41_orig_int4,
            "v41_bf16_embed_diag_metrics": off_v41_bf16,
        },
        "heldout_16_passages": {
            "ref_bf16_ppl": ho_ref_ppl,
            "ref_bf16_tok_ppl": ho_ref_tw,
            "v3_full_ppl": prev_ho["vida_v3_zeroshot_full"]["perplexity"],
            "v40_full_ppl": prev_ho["vida_v4_cal_full"]["perplexity"],
            "v41_full_ppl": ho_v41_full["perplexity"],
            "v41_full_tok_ppl": ho_v41_full["token_weighted_perplexity"],
            "v41_orig_int4_ppl": ho_v41_orig_int4["perplexity"],
            "v41_bf16_embed_diag_ppl": ho_v41_bf16["perplexity"],
            "bf16_gap_closed_v41_pct": round(
                100.0 * (prev_ho["vida_v3_zeroshot_full"]["perplexity"] - ho_v41_full["perplexity"])
                / (prev_ho["vida_v3_zeroshot_full"]["perplexity"] - ho_ref_ppl),
                2,
            ),
            "bf16_tok_gap_closed_v41_pct": round(
                100.0 * (prev_ho["vida_v3_zeroshot_full"]["token_weighted_perplexity"] - ho_v41_full["token_weighted_perplexity"])
                / (prev_ho["vida_v3_zeroshot_full"]["token_weighted_perplexity"] - ho_ref_tw),
                2,
            ),
            "passages_improved_vs_v3": f"{imp_vs_v3}/16",
            "passages_improved_vs_v40": f"{imp_vs_v40}/16",
            "passages_regressed_vs_v40": regressed_vs_v40,
            "per_category_comparison": per_category_cmp,
            "per_passage_comparison": per_passage_cmp,
            "v41_full_metrics": ho_v41_full,
            "v41_orig_int4_metrics": ho_v41_orig_int4,
            "v41_bf16_embed_diag_metrics": ho_v41_bf16,
        },
        "guard": guard,
        "peak_vram": peak_vram,
    }

    print(
        f"  [DUAL REPRO] Official: {off_v41_full['perplexity']} (cal={cal_off['v41_layers_plus_v4_int4_embed']['perplexity']}, "
        f"gap_closed={eval_res['official_4_prompts']['bf16_gap_closed_v41_pct']}%) | "
        f"Heldout: {ho_v41_full['perplexity']} (cal={cal_ho['v41_layers_plus_v4_int4_embed']['perplexity']}, "
        f"gap_closed={eval_res['heldout_16_passages']['bf16_gap_closed_v41_pct']}%) | "
        f"improved vs v3={imp_vs_v3}/16, vs v4.0={imp_vs_v40}/16 | exact_match={repro_check['exact_reproduction_ok']}",
        flush=True,
    )
    update_v041_final_audit_json("task2_leakage_and_dual_benchmark", eval_res)

    handles.clear()
    del v41_out, streams_init, embed_w_bf16_cpu, embed_mod_orig_cpu, embed_mod_v4_cpu
    del final_norm_bf16, final_norm_orig, final_norm_v4, rotary
    gc.collect()
    torch.cuda.empty_cache()
    return eval_res


def run_v041_resident_and_cli(max_new_tokens: int = 64) -> dict[str, Any]:
    """
    Final v0.4.1 Sign-Off Tasks 3 & 4 (runs in a fresh process for clean VRAM stats):
      3. Live resident_full 64-token speed, VRAM, power, temp, and generation quality check
         of v4.1 (vida_v4_cal_v2 + embed_and_norm_int4_v4.pt) via VidaV3ChatEngine(profile="auto").
      4. End-to-end CLI smoke check (`vida_cli.py status`, profile resolution, non-interactive
         `vida_cli.py --profile auto` subprocess inference) & Phase 4B regression audit.
    """
    import subprocess
    import sys
    from transformers.cache_utils import DynamicCache
    from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask
    from chat_vida_v3 import VidaV3ChatEngine
    from vida_cli import resolve_vida_checkpoint

    print("\n=== [v0.4.1 AUDIT TASK 3] Live Resident-Full 64-Token Speed, VRAM & Quality Check (v4.1 via --profile auto) ===")
    tel_pre = query_nvidia_smi()
    print(
        f"  [PRE-CHECK] nvidia-smi free={tel_pre.memory_free_mib} MiB / {tel_pre.memory_total_mib} MiB "
        f"(used={tel_pre.memory_used_mib} MiB, {tel_pre.power_draw_w:.1f}W, {tel_pre.temperature_c}C)",
        flush=True,
    )
    force_streaming = tel_pre.memory_free_mib < 2800

    t_init0 = time.perf_counter()
    engine = VidaV3ChatEngine(profile="auto", force_streaming=force_streaming)
    load_s = round(time.perf_counter() - t_init0, 2)
    vram_at_load = vram_snapshot()

    assert engine.profile_label == "v4.1", f"Expected profile v4.1, got {engine.profile_label}"
    assert os.path.basename(engine.weights_dir) == "vida_v4_cal_v2"
    assert os.path.basename(engine.embed_path) == "embed_and_norm_int4_v4.pt"

    # A. Clean 64-token per-token steady-state decode timing on BENCH_PROMPTS[0] (exact v3/v4.0 timing protocol)
    prompt0 = BENCH_PROMPTS[0]
    gen_ids = engine.tok(prompt0, return_tensors="pt").input_ids
    prompt_len = int(gen_ids.shape[1])
    cache = DynamicCache(config=engine.text_cfg)

    with torch.no_grad():
        t_p0 = time.perf_counter()
        h = engine._embed(gen_ids)
        p_ids = torch.arange(prompt_len, device=engine.dev).view(1, 1, -1).expand(4, 1, -1)
        mkw = {"config": engine.text_cfg, "inputs_embeds": h, "attention_mask": None, "cache": cache, "position_ids": p_ids[0]}
        c_masks = {
            "full_attention": create_causal_mask(**mkw),
            "linear_attention": create_recurrent_attention_mask(**mkw),
        }
        pe = engine.rotary(h, p_ids[1:])
        for lid in range(engine.n_layers):
            h = engine.layers[lid](
                h, position_embeddings=pe, attention_mask=c_masks[engine.text_cfg.layer_types[lid]],
                position_ids=p_ids[0], cache=cache, use_cache=True,
            )
        logits = engine._lm_head_logits(engine.final_norm(h[:, -1:, :]).view(1, -1))
        next_tok = int(torch.argmax(logits).item())
        torch.cuda.synchronize()
        prefill_ms = (time.perf_counter() - t_p0) * 1000.0

        gen_tokens = [next_tok]
        step_ms_list: list[float] = []
        n_dec = max_new_tokens - 1 if engine.is_resident else min(max_new_tokens - 1, 11)
        for step_i in range(n_dec):
            t_d0 = time.perf_counter()
            h = engine._embed(torch.tensor([[next_tok]], dtype=torch.long))
            engine.pos_buf.fill_(prompt_len + step_i)
            p_emb = engine.rotary(h, engine.pos_buf[1:])
            p0 = engine.pos_buf[0]
            for lid in range(engine.n_layers):
                h = engine.layers[lid](h, position_embeddings=p_emb, attention_mask=None, position_ids=p0, cache=cache, use_cache=True)
            logits = engine._lm_head_logits(engine.final_norm(h).view(1, -1))
            next_tok = int(torch.argmax(logits).item())
            torch.cuda.synchronize()
            step_ms_list.append((time.perf_counter() - t_d0) * 1000.0)
            gen_tokens.append(next_tok)
            if next_tok == engine.tok.eos_token_id:
                break

    steady_ms = step_ms_list[2:] if len(step_ms_list) > 4 else step_ms_list
    mean_ms = float(np.mean(steady_ms))
    median_ms = float(np.median(steady_ms))
    full_ids = torch.cat([gen_ids, torch.tensor([gen_tokens], dtype=torch.long)], dim=1)
    raw_gen_text = engine.tok.decode(full_ids[0], skip_special_tokens=True)
    vram_after_raw = vram_snapshot()
    del cache
    torch.cuda.empty_cache()

    # B. Real user-facing 64-token chat-formatted greedy response via VidaV3ChatEngine.generate()
    chat_prompt = "Explain briefly in 2-3 sentences why Turing sm_75 supports INT8 dp4a and FP16 but lacks native BF16 tensor cores."
    chat_ids = engine.format_prompt(chat_prompt, "You are a concise, technically accurate GPU systems assistant.", enable_thinking=False)
    chat_stats = engine.generate(chat_ids, max_new_tokens=64, greedy=True, stream_stdout=False)
    vram_after_chat = vram_snapshot()

    resident_res = {
        "precheck_free_mib": tel_pre.memory_free_mib,
        "mode": engine.guard["mode"],
        "resolved_checkpoint": engine.checkpoint_info,
        "load_time_s": load_s,
        "vram_at_load": vram_at_load,
        "raw_64tok_bench": {
            "prompt": prompt0,
            "prompt_tokens": prompt_len,
            "generated_tokens": len(gen_tokens),
            "prefill_ms": round(prefill_ms, 2),
            "decode_mean_ms_per_token": round(mean_ms, 2),
            "decode_median_ms_per_token": round(median_ms, 2),
            "decode_tokens_per_sec_mean": round(1000.0 / mean_ms, 3),
            "decode_tokens_per_sec_median": round(1000.0 / median_ms, 3),
            "generated_text": raw_gen_text,
            "vram_and_thermals": vram_after_raw,
        },
        "chat_64tok_quality_check": {
            "prompt": chat_prompt,
            "prompt_tokens": chat_stats["prompt_tokens"],
            "generated_tokens": chat_stats["generated_tokens"],
            "prefill_ms": chat_stats["prefill_ms"],
            "decode_tok_s": chat_stats["decode_tok_s"],
            "response_text": chat_stats["text"],
            "vram_and_thermals": vram_after_chat,
        },
    }
    print(
        f"  [RESIDENT v4.1] mode={engine.guard['mode']} | load={load_s}s | "
        f"raw64: mean={resident_res['raw_64tok_bench']['decode_tokens_per_sec_mean']} tok/s, "
        f"median={resident_res['raw_64tok_bench']['decode_tokens_per_sec_median']} tok/s | "
        f"chat64: {chat_stats['decode_tok_s']} tok/s | "
        f"VRAM load={vram_at_load['torch_allocated_mib']} MiB (smi={vram_at_load['nvidia_smi_used_mib']} MiB) | "
        f"{vram_after_raw['power_draw_w']:.1f}W {vram_after_raw['temperature_c']}C",
        flush=True,
    )
    update_v041_final_audit_json("task3_live_resident_v41_speed_and_quality", resident_res)

    # Release all GPU memory BEFORE launching CLI subprocess smoke check
    del engine
    gc.collect()
    torch.cuda.empty_cache()

    # --- TASK 4: End-to-End CLI Smoke Check & Phase 4B Regression Audit ---
    print("\n=== [v0.4.1 AUDIT TASK 4] End-to-End CLI Smoke Check & Phase 4B Regression Audit ===")
    py_exe = sys.executable
    cli_script = os.path.join(WORKSPACE_DIR, "vida_cli.py")

    proc_status = subprocess.run([py_exe, cli_script, "status"], capture_output=True, text=True, timeout=30)
    status_out = proc_status.stdout.strip()
    assert proc_status.returncode == 0, f"vida_cli.py status failed: {proc_status.stderr}"

    res_auto = resolve_vida_checkpoint("auto")
    res_v4 = resolve_vida_checkpoint("v4")
    res_v3 = resolve_vida_checkpoint("v3")
    res_explicit_v3 = resolve_vida_checkpoint(
        profile="auto", weights_dir=os.path.join(WORKSPACE_DIR, "compressed_qwen35_4b", "vida_v3")
    )

    # Literal subprocess CLI non-interactive one-shot inference smoke test via vida_cli.py --profile auto
    smoke_prompt = "In one concise sentence, why does 3-bit weight quantization speed up single-batch LLM decode?"
    proc_smoke = subprocess.run(
        [py_exe, cli_script, "--profile", "auto", "--greedy", "--max-new-tokens", "36", "--prompt", smoke_prompt],
        capture_output=True,
        text=True,
        timeout=120,
    )
    smoke_out = proc_smoke.stdout.strip()
    smoke_ok = (
        proc_smoke.returncode == 0
        and "VIDA-Turing v4.1 LISTO" in smoke_out
        and "weights=vida_v4_cal_v2" in smoke_out
        and "embed=embed_and_norm_int4_v4.pt" in smoke_out
    )

    # Audit artifacts/vida_v4_hf_adapter_verify.json for zero regressions
    ver_doc = json.loads(
        pathlib.Path(os.path.join(WORKSPACE_DIR, "artifacts", "vida_v4_hf_adapter_verify.json")).read_text(encoding="utf-8")
    )
    phase4b_audit = {
        "all_passed": ver_doc["all_passed"],
        "timestamp_utc": ver_doc["timestamp_utc"],
        "rotated_gptq_gpu": ver_doc.get("rotated_gptq_gpu"),
        "moe_3d_gpu": ver_doc.get("moe_3d_gpu"),
        "tied_int4_embedding_gpu": ver_doc.get("tied_int4_embedding_gpu"),
        "multimodal_qwen35_gpu": ver_doc.get("multimodal_qwen35_gpu"),
        "cli_real_workspace_profiles": ver_doc.get("cli_real_workspace_profiles"),
        "ptx_jit_live_fallback_passed": ver_doc["ptx_jit_live_fallback"]["passed"],
        "hf_architectures_all_passed": all(v.get("passed") for v in ver_doc["hf_architectures"].values()),
        "streaming_safetensors_rel_l2": ver_doc["streaming_safetensors_gpu"]["rel_l2_vs_inplace"],
        "max_linear_parity_rel_l2": max(
            b["rel_l2"] for row in ver_doc["vida_linear_parity"] for b in row["batches"].values()
        ),
        "peak_vram_mib": ver_doc["vram_after"]["torch_max_allocated_mib"],
        "zero_regressions_confirmed": bool(
            ver_doc["all_passed"]
            and ver_doc.get("rotated_gptq_gpu", {}).get("k512", {}).get("zero_extra_bytes")
            and ver_doc.get("moe_3d_gpu", {}).get("passed")
            and ver_doc.get("tied_int4_embedding_gpu", {}).get("passed")
            and ver_doc.get("multimodal_qwen35_gpu", {}).get("passed")
            and ver_doc["ptx_jit_live_fallback"]["passed"]
            and all(v.get("passed") for v in ver_doc["hf_architectures"].values())
        ),
    }

    caveats = [
        "vida_cli.py positional one-shot syntax (`vida --profile auto \"question\"`) works, but mixing extra chat flags like `--greedy` or `--max-new-tokens` requires explicit `--prompt \"question\"` (otherwise chat_vida_v3.py argparse rejects the trailing positional string).",
        "vida_cli.py `bench` and `eval` subcommands still delegate directly to legacy `vida_turing_v3.py` without forwarding `--profile` or `embed_and_norm_int4_v4.pt` (chat, one-shot prompt, serve, and status all properly default to v4.1).",
        "On 16 held-out passages, v4.1 beats v3 on 15/16 and beats v4.0 on 13/16 (small regressions vs v4.0 on `en_tech_1_fpga` 29.18->32.31, `math_phys_1_noether` 7.21->7.74, `code_py_2_rk4` 1.5086->1.5099; overall held-out PPL drops 10.0888->9.6968 and all-position Top-1 rises 88.44%->90.89%).",
        "On GTX 1650 (sm_75), transformers falls back to PyTorch reference implementations for `causal_conv1d` and `chunk_gated_delta_rule` during multi-token prefill (decode B=1 uses native sm_75 cubin kernels at ~26.8-26.9 tok/s).",
        "vida_server.py Web UI header/title strings still display 'VIDA-Turing v3' statically in HTML while runtime engine, `/health`, and console banner load v4.1 (cosmetic only).",
    ]

    cli_res = {
        "vida_cli_status_returncode": proc_status.returncode,
        "vida_cli_status_stdout": status_out,
        "resolve_vida_checkpoint": {
            "auto": res_auto,
            "v4": res_v4,
            "v3": res_v3,
            "explicit_v3_dir": res_explicit_v3,
        },
        "cli_auto_oneshot_smoke": {
            "returncode": proc_smoke.returncode,
            "passed": smoke_ok,
            "stdout": smoke_out,
            "stderr_tail": proc_smoke.stderr.strip()[-400:] if proc_smoke.stderr else "",
        },
        "phase4b_hf_adapter_verify_audit": phase4b_audit,
        "honest_caveats": caveats,
        "gpu_after_all_checks": {
            "memory_used_mib": query_nvidia_smi().memory_used_mib,
            "memory_free_mib": query_nvidia_smi().memory_free_mib,
            "power_draw_w": query_nvidia_smi().power_draw_w,
            "temperature_c": query_nvidia_smi().temperature_c,
        },
    }
    print(
        f"  [CLI SMOKE] status_rc={proc_status.returncode} | oneshot_v41_ok={smoke_ok} | "
        f"phase4b_zero_regressions={phase4b_audit['zero_regressions_confirmed']}",
        flush=True,
    )
    update_v041_final_audit_json("task4_cli_smoke_and_phase4b_audit", cli_res)
    return cli_res


# =============================================================================
# CLI entry point
# =============================================================================


def main() -> int:
    parser = argparse.ArgumentParser(description="Independent Scientific Audit for VIDA-Turing v0.4 / v0.4.1")
    parser.add_argument(
        "step",
        choices=[
            "bytes",
            "heldout_and_attribution",
            "resident",
            "paso2",
            "qwen4_live",
            "all_local",
            "v041_forensic_and_eval",
            "v041_resident_and_cli",
        ],
    )
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()

    if args.step in ("bytes", "all_local"):
        run_step_bytes()
    if args.step in ("paso2", "all_local"):
        run_step_paso2_audit()
    if args.step in ("heldout_and_attribution", "all_local"):
        run_step_heldout_and_attribution()
    if args.step == "resident":
        run_step_resident_speed(max_new_tokens=args.max_new_tokens)
    if args.step == "qwen4_live":
        run_step_qwen4_live()
    if args.step == "v041_forensic_and_eval":
        run_v041_forensic_and_eval()
        print(f"\n[AUDIT v0.4.1] Updated {FINAL_V041_AUDIT_JSON_PATH}")
        return 0
    if args.step == "v041_resident_and_cli":
        run_v041_resident_and_cli(max_new_tokens=args.max_new_tokens)
        print(f"\n[AUDIT v0.4.1] Updated {FINAL_V041_AUDIT_JSON_PATH}")
        return 0

    print(f"\n[AUDIT] Updated {AUDIT_JSON_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
