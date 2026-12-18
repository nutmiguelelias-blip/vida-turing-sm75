"""
vida_v4_calibrate.py - Paso 1 de VIDA-Turing v0.4:
Calibracion activation-aware sobre E2b + FWHT_256 con 0 bytes extra en VRAM
y 100% compatibilidad binaria con kernels/vida_turing_v3_sm75.cubin.

Acciones CLI:
  - ablate-l0-l3    : Ablacion honesta en Layer 0 (linear_attention) + Layer 3 (full_attention)
                      comparando baseline v3 zero-shot vs h_rot+WLS vs SmoothQuant/AWQ vs Rotated GPTQ,
                      midiendo error rel_l2 de salida real en split train-cal y held-out val.
  - compress-qwen35 : Comprime las 32 capas de Qwen/Qwen3.5-4B a compressed_qwen35_4b/vida_v4_cal/
                      bajo gpu_guard (<= 730 MiB VRAM), verificando 0 bytes extra vs v3.
  - verify-and-eval : Ejecuta verify_v3_parity() y evaluate_qwen35_v3(..., force_streaming=True)
                      de vida_turing_v3.py sin modificar nada de v3 y guarda artefactos JSON.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import time
from typing import Optional

import numpy as np
import psutil

from gpu_guard import (
    WORKSPACE_DIR,
    configure_workspace_env,
    init_guarded_cuda,
    vram_snapshot,
)

configure_workspace_env()

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from vida_turing_1650 import (
    _load_qwen35_index_and_config,
    _map_key_to_causallm,
    pack_int3_gpu,
)
from vida_turing_v2 import int4_dequant_rows
from vida_turing_v3 import (
    E2B_LADDERS_NP,
    LLOYD8_MIDS,
    LLOYD8_VALS,
    _e2b_quant_core_gpu,
    _release_layer_v3_vram,
    evaluate_qwen35_v3,
    fwht_256_tensor_gpu,
    get_e2b_tables_gpu,
    get_h256_gpu,
    load_layer_v3_to_gpu,
    verify_v3_parity,
    vida_e2b_compress_matrix_gpu,
    vida_e2b_dequant_rot_gpu,
)


# =============================================================================
# 0. Benchmark prompts (identicos a vida_turing_v3.py, solo para eval y check anti-leakage)
# =============================================================================

BENCH_PROMPTS = [
    "Explain briefly why Turing sm_75 supports INT8 dp4a and FP16 but lacks native BF16 tensor cores.",
    "En ingenieria de sistemas GPU, la diferencia entre ancho de banda de memoria y capacidad de computo consiste en",
    "Write a concise Python function using PyTorch to compute cosine similarity between two tensors:",
    "The capital of France is Paris, and the main physical bottleneck when streaming 4B LLM weights over PCIe Gen3 is",
]


# =============================================================================
# 1. Corpus de calibracion offline limpio (64 pasajes diversos, 0 leakage)
#    56 pasajes train-cal + 8 pasajes held-out val (cada uno >= 64 tokens).
# =============================================================================

CALIBRATION_PASSAGES: list[str] = [
    # --- English systems, CS, compilers, databases, networking (12) ---
    (
        "A relational database query optimizer transforms a declarative SQL statement into a physical execution plan "
        "by estimating table cardinalities, index selectivity, and join ordering costs. When statistics grow stale, "
        "a nested loop join may be selected over a hash join, causing disk I/O to spike dramatically under high concurrency."
    ),
    (
        "Modern operating systems rely on virtual memory page tables and translation lookaside buffers to isolate user "
        "processes while presenting each program with a contiguous address space. Whenever a TLB miss occurs, the hardware "
        "page walker traverses multi-level radix trees in main memory, adding latency that huge pages can substantially reduce."
    ),
    (
        "In compiler design, static single assignment form guarantees that every variable is assigned exactly once in the "
        "intermediate representation. Inserting phi nodes at control-flow merge points simplifies constant propagation, "
        "dead code elimination, and global value numbering before the backend maps virtual registers onto physical slots."
    ),
    (
        "Transport layer congestion control algorithms regulate the rate at which a sender injects packets into a shared "
        "network. Traditional loss-based schemes expand the congestion window until router queues overflow, whereas delay "
        "and pacing based controllers attempt to match the bottleneck link rate while keeping standing queue occupancy low."
    ),
    (
        "Distributed consensus protocols such as Raft separate leader election from log replication to make safety proofs "
        "easier to reason about. Every committed entry is guaranteed to appear in the log of any future leader because "
        "candidates must hold logs at least as up to date as a majority quorum of voting cluster nodes."
    ),
    (
        "Log-structured merge trees accelerate write-heavy storage workloads by appending mutations sequentially into an "
        "in-memory memtable and flushing immutable sorted runs to disk. Background compaction merges overlapping key ranges, "
        "reclaiming deleted tombstones while bloom filters prevent unnecessary reads across non-matching sorted string tables."
    ),
    (
        "Garbage collectors in managed runtimes trade throughput, pause latency, and memory overhead depending on application "
        "patterns. Generational collectors exploit the empirical observation that most allocated objects die young, scanning "
        "short-lived nurseries frequently while compacting long-lived tenured regions concurrently in background threads."
    ),
    (
        "Cryptographic hash functions map arbitrary byte strings into fixed-length digests that resist preimage and collision "
        "attacks. Merkle trees organize block hashes hierarchically so a lightweight client can verify that a single record "
        "belongs to a massive dataset using only a logarithmic number of sibling digests along the path to the root."
    ),
    (
        "Out-of-order superscalar processors extract instruction-level parallelism from sequential machine code by renaming "
        "architectural registers to eliminate false write-after-read hazards. Instructions wait in reservation stations until "
        "their source operands become ready, execute speculatively across predicted branches, and retire strictly in program order."
    ),
    (
        "Container orchestration platforms schedule stateless and stateful workloads across fleets of worker machines based on "
        "declared resource requests, placement constraints, and liveness probes. Control loops continuously reconcile desired "
        "cluster state against observed reality, replacing failed replicas and draining nodes safely during rolling upgrades."
    ),
    (
        "Event-driven web servers handle tens of thousands of simultaneous network connections inside a small pool of threads "
        "using non-blocking sockets and kernel readiness notifications. Careful backpressure management prevents fast producers "
        "from exhausting heap buffers when downstream clients consume streaming responses at uneven speeds."
    ),
    (
        "Version control systems track the history of software repositories as directed acyclic graphs of content-addressed "
        "snapshots. Three-way merge algorithms identify the nearest common ancestor of divergent branches, automatically "
        "combining non-overlapping edits while flagging conflicting hunks for manual review by the developer."
    ),
    # --- Spanish prose, science, engineering, history, culture (12) ---
    (
        "La arquitectura bioclimatica aprovecha la orientacion solar, la inercia termica de los muros y la ventilacion "
        "cruzada natural para reducir la demanda energetica de los edificios sin sacrificar el confort interior. Al integrar "
        "aleros calculados segun la latitud local, las fachadas bloquean la radiacion estival intensa y captan calor en invierno."
    ),
    (
        "Durante el siglo diecinueve, la expansion de las redes ferroviarias transformo radicalmente el comercio interior y la "
        "organizacion del tiempo civil. La necesidad de coordinar horarios precisos entre estaciones distantes impulso la "
        "adopcion de husos horarios estandarizados que sustituyeron la hora solar local de cada ciudad."
    ),
    (
        "En ingenieria hidraulica, el diseno de canales abiertos exige equilibrar la pendiente del terreno, la rugosidad del "
        "revestimiento y el caudal maximo esperado durante tormentas excepcionales. La ecuacion de Manning permite estimar "
        "la velocidad media del flujo y prevenir procesos erosivos que comprometan la estabilidad de los taludes."
    ),
    (
        "La fermentacion del pan de masa madre depende de una simbiosis estable entre levaduras silvestres y bacterias "
        "lacticas presentes en la harina integral. Mientras las levaduras producen dioxido de carbono que expande la red de "
        "gluten, las bacterias acidifican la masa, prolongando su conservacion natural y desarrollando aromas complejos."
    ),
    (
        "El ecosistema de los bosques nublados de montana actua como una esponja hidrologica capaz de captar humedad directa "
        "de la niebla a traves del follaje y las plantas epifitas. Esta precipitacion horizontal alimenta manantiales constantes "
        "que sostienen cuencas agricolas situadas cientos de metros por debajo durante la temporada seca."
    ),
    (
        "En derecho mercantil comparado, los contratos de suministro a largo plazo suelen incluir clausulas de ajuste de precios "
        "vinculadas a indices de materias primas y mecanismos de resolucion escalonada de controversias. Antes de acudir al "
        "arbitraje internacional, las partes acuerdan sesiones tecnicas de mediacion para preservar la relacion comercial."
    ),
    (
        "La metalurgia moderna controla las propiedades mecanicas del acero ajustando tanto la proporcion de elementos aleantes "
        "como las curvas de enfriamiento durante el tratamiento termico. Un temple rapido seguido de un revenido controlado "
        "transforma la austenita en martensita tenaz, combinando elevada dureza superficial con resistencia al impacto."
    ),
    (
        "En la literatura hispanoamericana del siglo veinte, la cronica periodistica funciono como un laboratorio narrativo donde "
        "la investigacion rigurosa convivia con recursos propios de la ficcion breve. Autores de distintas regiones emplearon "
        "escenas cotidianas para retratar tensiones urbanas, migraciones internas y transformaciones culturales profundas."
    ),
    (
        "La cartografia nautica antigua evoluciono desde los portulanos mediterraneos trazados con rumbos de brujula hasta las "
        "proyecciones matematicas capaces de representar rutas de rumbo constante como lineas rectas. Aunque la proyeccion de "
        "Mercator distorsiona las areas cercanas a los polos, simplifico enormemente la navegacion oceanica."
    ),
    (
        "El cultivo en terrazas desarrollado en laderas andinas demuestra un conocimiento sofisticado de microclimas, drenaje "
        "subterraneo y conservacion de suelos fertiles. Los muros de piedra absorben calor diurno y lo liberan durante la "
        "noche, protegiendo las siembras sensibles frente a las heladas frecuentes de gran altitud."
    ),
    (
        "En acustica de salas de conciertos, el tiempo de reverberacion optimo varia segun el repertorio interpretado y el "
        "volumen total del recinto. Los paneles difusores dispuestos en las paredes laterales distribuyen las reflexiones "
        "tempranas hacia la audiencia, generando sensacion de envolvimiento sin perder claridad en los pasajes rapidos."
    ),
    (
        "La gestion integral de residuos urbanos prioriza la reduccion en origen y la separacion selectiva de materia organica "
        "para compostaje industrial antes de considerar la valorizacion energetica. Cuando los municipios combinan recoleccion "
        "diferenciada con incentivos transparentes, disminuye notablemente la fraccion enviada a rellenos sanitarios."
    ),
    # --- Code: Python, Rust, C, SQL, JavaScript, Go (12) ---
    (
        "def dijkstra_shortest_paths(graph: dict[int, list[tuple[int, float]]], source: int) -> dict[int, float]:\n"
        "    import heapq\n"
        "    dist = {source: 0.0}\n"
        "    heap = [(0.0, source)]\n"
        "    while heap:\n"
        "        cur_d, node = heapq.heappop(heap)\n"
        "        if cur_d > dist.get(node, float('inf')):\n"
        "            continue\n"
        "        for nxt, weight in graph.get(node, []):\n"
        "            cand = cur_d + weight\n"
        "            if cand < dist.get(nxt, float('inf')):\n"
        "                dist[nxt] = cand\n"
        "                heapq.heappush(heap, (cand, nxt))\n"
        "    return dist\n"
    ),
    (
        "class LRUCache:\n"
        "    def __init__(self, capacity: int):\n"
        "        from collections import OrderedDict\n"
        "        self.capacity = max(1, capacity)\n"
        "        self.store = OrderedDict()\n\n"
        "    def get(self, key: str):\n"
        "        if key not in self.store:\n"
        "            return None\n"
        "        self.store.move_to_end(key)\n"
        "        return self.store[key]\n\n"
        "    def put(self, key: str, value) -> None:\n"
        "        self.store[key] = value\n"
        "        self.store.move_to_end(key)\n"
        "        if len(self.store) > self.capacity:\n"
        "            self.store.popitem(last=False)\n"
    ),
    (
        "pub fn merge_intervals(mut spans: Vec<(i64, i64)>) -> Vec<(i64, i64)> {\n"
        "    if spans.is_empty() {\n"
        "        return spans;\n"
        "    }\n"
        "    spans.sort_unstable_by_key(|item| item.0);\n"
        "    let mut merged = Vec::with_capacity(spans.len());\n"
        "    let mut active = spans[0];\n"
        "    for &(start, end) in &spans[1..] {\n"
        "        if start <= active.1 {\n"
        "            active.1 = active.1.max(end);\n"
        "        } else {\n"
        "            merged.push(active);\n"
        "            active = (start, end);\n"
        "        }\n"
        "    }\n"
        "    merged.push(active);\n"
        "    merged\n"
        "}\n"
    ),
    (
        "#include <stddef.h>\n"
        "#include <stdint.h>\n\n"
        "uint32_t crc32_compute(const uint8_t *buf, size_t len) {\n"
        "    uint32_t crc = 0xFFFFFFFFu;\n"
        "    for (size_t i = 0; i < len; ++i) {\n"
        "        crc ^= (uint32_t)buf[i];\n"
        "        for (int bit = 0; bit < 8; ++bit) {\n"
        "            uint32_t mask = -(crc & 1u);\n"
        "            crc = (crc >> 1) ^ (0xEDB88320u & mask);\n"
        "        }\n"
        "    }\n"
        "    return ~crc;\n"
        "}\n"
    ),
    (
        "WITH monthly_sales AS (\n"
        "    SELECT region_id, DATE_TRUNC('month', order_ts) AS month_start,\n"
        "           SUM(unit_price * quantity) AS gross_revenue,\n"
        "           COUNT(DISTINCT customer_id) AS active_buyers\n"
        "    FROM warehouse.order_lines\n"
        "    WHERE status = 'shipped' AND order_ts >= DATE '2025-01-01'\n"
        "    GROUP BY 1, 2\n"
        ")\n"
        "SELECT region_id, month_start, gross_revenue, active_buyers,\n"
        "       AVG(gross_revenue) OVER (PARTITION BY region_id ORDER BY month_start ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS rolling_3m_avg\n"
        "FROM monthly_sales\n"
        "ORDER BY region_id, month_start;\n"
    ),
    (
        "async function fetchWithRetry(url, options = {}, maxAttempts = 4) {\n"
        "  let delayMs = 150;\n"
        "  for (let attempt = 1; attempt <= maxAttempts; attempt++) {\n"
        "    try {\n"
        "      const resp = await fetch(url, options);\n"
        "      if (resp.ok || resp.status < 500) return resp;\n"
        "    } catch (err) {\n"
        "      if (attempt === maxAttempts) throw err;\n"
        "    }\n"
        "    await new Promise((resolve) => setTimeout(resolve, delayMs));\n"
        "    delayMs = Math.min(delayMs * 2, 2000);\n"
        "  }\n"
        "  throw new Error(`Request failed after ${maxAttempts} attempts`);\n"
        "}\n"
    ),
    (
        "def topological_sort(num_nodes: int, edges: list[tuple[int, int]]) -> list[int]:\n"
        "    from collections import deque\n"
        "    adj = [[] for _ in range(num_nodes)]\n"
        "    indeg = [0] * num_nodes\n"
        "    for src, dst in edges:\n"
        "        adj[src].append(dst)\n"
        "        indeg[dst] += 1\n"
        "    queue = deque(i for i in range(num_nodes) if indeg[i] == 0)\n"
        "    order = []\n"
        "    while queue:\n"
        "        u = queue.popleft()\n"
        "        order.append(u)\n"
        "        for v in adj[u]:\n"
        "            indeg[v] -= 1\n"
        "            if indeg[v] == 0:\n"
        "                queue.append(v)\n"
        "    return order if len(order) == num_nodes else []\n"
    ),
    (
        "type TokenBucket struct {\n"
        "    capacity   float64\n"
        "    tokens     float64\n"
        "    refillRate float64\n"
        "    lastRefill time.Time\n"
        "}\n\n"
        "func (tb *TokenBucket) Allow(now time.Time, cost float64) bool {\n"
        "    elapsed := now.Sub(tb.lastRefill).Seconds()\n"
        "    tb.tokens = math.Min(tb.capacity, tb.tokens + elapsed*tb.refillRate)\n"
        "    tb.lastRefill = now\n"
        "    if tb.tokens < cost {\n"
        "        return false\n"
        "    }\n"
        "    tb.tokens -= cost\n"
        "    return true\n"
        "}\n"
    ),
    (
        "def binary_search_first_true(lo: int, hi: int, predicate) -> int:\n"
        "    \"\"\"Returns the smallest integer x in [lo, hi] satisfying predicate(x), or hi + 1.\"\"\"\n"
        "    left, right = lo, hi + 1\n"
        "    while left < right:\n"
        "        mid = left + (right - left) // 2\n"
        "        if predicate(mid):\n"
        "            right = mid\n"
        "        else:\n"
        "            left = mid + 1\n"
        "    return left\n"
    ),
    (
        "def parse_csv_line(line: str) -> list[str]:\n"
        "    fields, current, in_quotes = [], [], False\n"
        "    i, n = 0, len(line)\n"
        "    while i < n:\n"
        "        ch = line[i]\n"
        "        if in_quotes:\n"
        "            if ch == '\"' and i + 1 < n and line[i + 1] == '\"':\n"
        "                current.append('\"')\n"
        "                i += 1\n"
        "            elif ch == '\"':\n"
        "                in_quotes = False\n"
        "            else:\n"
        "                current.append(ch)\n"
        "        elif ch == '\"':\n"
        "            in_quotes = True\n"
        "        elif ch == ',':\n"
        "            fields.append(''.join(current))\n"
        "            current.clear()\n"
        "        else:\n"
        "            current.append(ch)\n"
        "        i += 1\n"
        "    fields.append(''.join(current))\n"
        "    return fields\n"
    ),
    (
        "struct RingBuffer {\n"
        "    double *data;\n"
        "    size_t mask;\n"
        "    size_t head;\n"
        "    size_t tail;\n"
        "};\n\n"
        "int ring_push(struct RingBuffer *rb, double val) {\n"
        "    size_t next = (rb->head + 1) & rb->mask;\n"
        "    if (next == rb->tail) return -1;\n"
        "    rb->data[rb->head] = val;\n"
        "    rb->head = next;\n"
        "    return 0;\n"
        "}\n"
    ),
    (
        "def edit_distance(src: str, dst: str) -> int:\n"
        "    m, n = len(src), len(dst)\n"
        "    prev = list(range(n + 1))\n"
        "    for i in range(1, m + 1):\n"
        "        curr = [i] + [0] * n\n"
        "        for j in range(1, n + 1):\n"
        "            cost = 0 if src[i - 1] == dst[j - 1] else 1\n"
        "            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)\n"
        "        prev = curr\n"
        "    return prev[n]\n"
    ),
    # --- Mathematics, physics, biology, chemistry, economics (12) ---
    (
        "Let A be a symmetric positive definite real matrix of dimension n by n. By the spectral theorem, A admits an "
        "orthogonal diagonalization Q Lambda Q^T where every eigenvalue in Lambda is strictly positive. Consequently, the "
        "quadratic form x^T A x defines a valid inner product and Cholesky factorization A = L L^T exists uniquely."
    ),
    (
        "Bayes theorem updates a prior probability distribution over hypotheses whenever new observational evidence arrives. "
        "Because the marginal likelihood acts as a normalizing constant across competing models, conjugate priors allow closed "
        "form posterior updates in exponential families such as Beta-Binomial and Normal-Inverse-Gamma models."
    ),
    (
        "In statistical thermodynamics, the Helmholtz free energy F = U - T S determines the maximum useful work extractable "
        "from a closed system held at constant temperature and volume. Systems spontaneously evolve toward equilibrium states "
        "that minimize F, balancing lower internal energy against higher configurational entropy."
    ),
    (
        "Enzyme catalysis lowers the activation energy barrier of biochemical reactions without altering the overall Gibbs "
        "free energy change between substrates and products. Under Michaelis-Menten kinetics, reaction velocity approaches "
        "V_max asymptotically as substrate concentration exceeds the half-saturation constant K_m."
    ),
    (
        "The central limit theorem states that the standardized sum of independent identically distributed random variables "
        "with finite mean and nonzero finite variance converges in distribution to a standard normal law. However, heavy-tailed "
        "distributions lacking finite variance converge instead to non-Gaussian alpha-stable limit laws."
    ),
    (
        "Fourier analysis decomposes a periodic square-integrable signal into a countable sum of complex exponentials whose "
        "coefficients measure energy at discrete harmonic frequencies. Parseval identity guarantees that total signal energy "
        "integrated in the time domain equals the summed squared magnitudes of its spectral components."
    ),
    (
        "Convex optimization problems possess the decisive property that every local minimizer is also a global minimizer "
        "over the feasible set. When strong duality holds via Slater condition, primal-dual interior point methods track the "
        "central path using Newton steps to reach high precision in a small number of outer iterations."
    ),
    (
        "Plate tectonics explains continental drift, mid-ocean ridge volcanism, and deep seismic trenches through the motion "
        "of rigid lithospheric slabs riding atop the ductile asthenosphere. Subduction of dense oceanic crust recycles surface "
        "carbonates into the mantle and drives arc magmatism along convergent continental margins."
    ),
    (
        "Photosynthetic organisms harvest visible photons in thylakoid membrane complexes to split water molecules, releasing "
        "molecular oxygen while establishing a proton gradient across the lumen. ATP synthase uses that electrochemical "
        "potential to phosphorylate ADP, supplying energy for carbon fixation inside the Calvin cycle."
    ),
    (
        "In macroeconomics, central banks adjust short-term policy interest rates to stabilize inflation expectations while "
        "smoothing cyclical swings in aggregate employment. Transmission lags between monetary decisions and real investment "
        "activity mean policymakers monitor credit spreads, wage growth, and core price indices simultaneously."
    ),
    (
        "Kepler third law relates the square of a planet orbital period to the cube of its semi-major axis around the host "
        "star. Newton later derived this scaling directly from universal gravitation and conservation of angular momentum, "
        "showing that the proportionality constant depends on the combined mass of the two-body system."
    ),
    (
        "Ordinary differential equations describing damped harmonic oscillators exhibit three qualitatively distinct regimes "
        "determined by the discriminant of the characteristic polynomial. Underdamped systems ring with exponentially decaying "
        "envelopes, overdamped systems return sluggishly without overshoot, and critical damping settles fastest."
    ),
    # --- Multi-turn dialogue, instructions, Q&A in English & Spanish (8) ---
    (
        "User: Why does bread go stale faster in the refrigerator than at room temperature?\n"
        "Assistant: Staling is primarily caused by starch retrogradation rather than simple moisture evaporation. Between zero "
        "and ten degrees Celsius, amylopectin molecules recrystallize rapidly, making the crumb firm and dry. Freezing below "
        "minus eighteen degrees halts this crystallization effectively."
    ),
    (
        "User: How should I structure a post-incident review so engineers share root causes openly?\n"
        "Assistant: Adopt a blameless timeline focused on system conditions rather than individual mistakes. Document detection "
        "delays, contributing architectural assumptions, customer impact metrics, and concrete follow-up owners with realistic "
        "deadlines so every outage strengthens monitoring and recovery automation."
    ),
    (
        "Usuario: Cual es la diferencia practica entre calibrar un sensor de temperatura en un punto o en dos puntos?\n"
        "Asistente: Una calibracion de un solo punto corrige unicamente el desplazamiento constante o cero, util cuando la "
        "pendiente del instrumento es estable. La calibracion en dos puntos ajusta tanto el desplazamiento como la ganancia "
        "lineal en todo el rango operativo, reduciendo errores en los extremos."
    ),
    (
        "Usuario: Que factores conviene revisar antes de elegir paneles solares para una vivienda rural aislada?\n"
        "Asistente: Primero calcula el consumo diario real en kilovatios hora y los picos de arranque de bombas o motores. "
        "Luego dimensiona el banco de baterias para al menos tres dias de autonomia nublada, verifica la inclinacion del tejado "
        "libre de sombras y selecciona un inversor de onda senoidal pura."
    ),
    (
        "User: Can you explain why bicycles remain upright while moving forward even without a rider?\n"
        "Assistant: Self-stability comes from a combination of steering geometry, caster trail, mass distribution of the front "
        "fork, and gyroscopic precession of the spinning wheels. When the frame leans slightly right, the front wheel steers "
        "into the lean automatically, shifting the tire contact patch back underneath the center of mass."
    ),
    (
        "Usuario: Como puedo organizar un huerto urbano pequeno en un balcon con cuatro horas de sol directo?\n"
        "Asistente: Con cuatro horas de luz solar directa funcionan muy bien hortalizas de hoja como espinaca, lechuga, acelga "
        "y hierbas aromaticas como perejil o cilantro. Emplea sustrato ligero con fibra de coco y humus de lombriz, macetas "
        "con buen drenaje inferior y riego moderado a primera hora de la manana."
    ),
    (
        "User: What is the difference between precision and recall when evaluating a medical screening test?\n"
        "Assistant: Recall measures the fraction of truly affected patients correctly flagged by the test, which is critical "
        "when missing a diagnosis carries severe risk. Precision measures the fraction of positive alerts that are genuinely "
        "affected, helping clinicians manage follow-up workload and avoid unnecessary invasive procedures."
    ),
    (
        "Usuario: Por que los aviones comerciales suelen volar cerca de los diez mil metros de altitud?\n"
        "Asistente: A esa altitud la densidad del aire es considerablemente menor, lo que reduce la resistencia aerodinamica y "
        "permite ahorrar combustible a velocidad de crucero. Ademas, los motores turbofan operan con mayor eficiencia termica "
        "en aire frio y la aeronave evita la mayoria de los fenomenos meteorologicos turbulentos."
    ),
    # --- Held-out Validation Split (8 passages: indices 56..63, diverse EN/ES/code/math) ---
    (
        "Modern lithium-ion battery management systems continuously estimate state of charge and state of health by combining "
        "coulomb counting with extended Kalman filters over cell voltage and temperature measurements. Active balancing circuits "
        "redistribute energy across series-connected cells to prevent premature cutoff during charging and discharging."
    ),
    (
        "La fotografia astronomica de cielo profundo apila decenas de exposiciones largas calibradas con tomas oscuras y campos "
        "planos para elevar la relacion senal ruido. Al alinear estrellas subpixel antes de promediar, el ruido aleatorio del "
        "sensor se atenua mientras emergen nebulosas tenues invisibles en un disparo aislado."
    ),
    (
        "def kmp_search(text: str, pattern: str) -> list[int]:\n"
        "    if not pattern:\n"
        "        return []\n"
        "    lps = [0] * len(pattern)\n"
        "    k = 0\n"
        "    for i in range(1, len(pattern)):\n"
        "        while k > 0 and pattern[i] != pattern[k]:\n"
        "            k = lps[k - 1]\n"
        "        if pattern[i] == pattern[k]:\n"
        "            k += 1\n"
        "            lps[i] = k\n"
        "    hits, j = [], 0\n"
        "    for idx, ch in enumerate(text):\n"
        "        while j > 0 and ch != pattern[j]:\n"
        "            j = lps[j - 1]\n"
        "        if ch == pattern[j]:\n"
        "            j += 1\n"
        "            if j == len(pattern):\n"
        "                hits.append(idx - len(pattern) + 1)\n"
        "                j = lps[j - 1]\n"
        "    return hits\n"
    ),
    (
        "In algebraic graph theory, the eigenvalues of the normalized Laplacian matrix encode global connectivity properties "
        "including the number of connected components and Cheeger conductance bounds. A large spectral gap implies rapid mixing "
        "of random walks and strong expansion across vertex partitions."
    ),
    (
        "User: Why do stringed instruments use spruce wood for the soundboard and maple for the back and ribs?\n"
        "Assistant: Quarter-sawn spruce has an exceptionally high stiffness-to-weight ratio along the grain, allowing the top "
        "plate to vibrate responsively across a wide acoustic spectrum. Denser maple reflects internal sound waves efficiently "
        "while providing structural stability against string tension."
    ),
    (
        "En microbiologia industrial, los biorreactores de tanque agitado mantienen constantes el pH, el oxigeno disuelto y la "
        "temperatura mediante lazos cerrados de control y difusores porosos. La esterilizacion previa con vapor a presion "
        "evita contaminaciones que competirian con la cepa productora durante cultivos continuos."
    ),
    (
        "Acoustic echo cancellation in hands-free telephony models the room impulse response between loudspeaker and microphone "
        "using normalized least mean squares adaptive filters. Double-talk detectors freeze filter adaptation whenever the near "
        "end speaker talks simultaneously so voice energy does not corrupt the estimated echo path."
    ),
    (
        "Usuario: Que ventajas ofrece el diseno modular en maquinaria agricola para pequenos productores?\n"
        "Asistente: Un chasis comun con implementos intercambiables reduce el costo inicial de adquisicion y simplifica el "
        "mantenimiento preventivo con repuestos estandarizados. Ademas, permite adaptar rapidamente el equipo entre labores "
        "de labranza superficial, siembra de precision y transporte ligero en parcelas estrechas."
    ),
]


def verify_zero_leakage(passages: list[str], bench_prompts: list[str], ngram_n: int = 4) -> dict:
    """Comprueba estrictamente que no haya solapamiento de n-gramas (>=4 palabras) con los 4 prompts benchmark."""
    def _words(s: str) -> list[str]:
        return re.findall(r"[a-z0-9_]+", s.lower())

    bench_ngrams: set[tuple[str, ...]] = set()
    for bp in bench_prompts:
        ws = _words(bp)
        for i in range(len(ws) - ngram_n + 1):
            bench_ngrams.add(tuple(ws[i : i + ngram_n]))

    overlaps = []
    for idx, p in enumerate(passages):
        ws = _words(p)
        for i in range(len(ws) - ngram_n + 1):
            ng = tuple(ws[i : i + ngram_n])
            if ng in bench_ngrams:
                overlaps.append((idx, " ".join(ng)))
    assert len(overlaps) == 0, f"DATA LEAKAGE DETECTADO con bench prompts: {overlaps[:5]}"
    return {"passages": len(passages), "ngram_n": ngram_n, "overlaps": 0, "leakage_free": True}


def build_calibration_batches(
    tok,
    seq_len: int = 64,
    n_train: int = 56,
    n_val: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Tokeniza los 64 pasajes limpios en tensores exactos [n_train, seq_len] y [n_val, seq_len] sin padding."""
    leak_chk = verify_zero_leakage(CALIBRATION_PASSAGES, BENCH_PROMPTS, ngram_n=4)
    assert len(CALIBRATION_PASSAGES) >= n_train + n_val

    rows = []
    min_raw_len = 10**9
    for idx, p in enumerate(CALIBRATION_PASSAGES[: n_train + n_val]):
        ids = tok(p, add_special_tokens=False, return_tensors="pt").input_ids[0]
        min_raw_len = min(min_raw_len, int(ids.numel()))
        if ids.numel() < seq_len:
            # Si un pasaje quedara ligeramente corto (<64), concatenar con el mismo sin crear padding artificial
            reps = (seq_len + int(ids.numel()) - 1) // int(ids.numel())
            ids = ids.repeat(reps)[:seq_len]
        else:
            ids = ids[:seq_len]
        rows.append(ids)

    all_ids = torch.stack(rows, dim=0)  # [n_train + n_val, seq_len]
    train_ids = all_ids[:n_train].contiguous()
    val_ids = all_ids[n_train : n_train + n_val].contiguous()
    meta = {
        "n_train_passages": n_train,
        "n_val_passages": n_val,
        "seq_len": seq_len,
        "train_tokens": int(train_ids.numel()),
        "val_tokens": int(val_ids.numel()),
        "min_raw_passage_tokens": min_raw_len,
        "leakage_check": leak_chk,
    }
    return train_ids, val_ids, meta


# =============================================================================
# 2. Cuantizador rapido E2b con ponderacion h_rot, WLS s1 y Rotated GPTQ (0 bytes extra)
# =============================================================================

_M1 = 1.628173828125
_M2 = 3.4150390625
_M3 = 5.685546875
_V0 = 0.79736328125
_V1 = 2.458984375
_V2 = 4.37109375
_V3 = 7.0


def _fast_symmetric_lloyd8_wsse(
    abs_wt: torch.Tensor,
    sc: torch.Tensor,
    h_wt: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Calcula SSE (o SSE ponderado por h_wt) por tile [..., 16] sin torch.bucketize ni gathers int64.
    Bit-a-bit equivalente en distancia cuadratica a LLOYD8_VALS / LLOYD8_MIDS porque la tabla es simetrica.
    """
    inv_sc = 1.0 / sc.clamp(min=1e-12)
    a = abs_wt * inv_sc
    c_pos = torch.where(
        a <= _M2,
        torch.where(a <= _M1, _V0, _V1),
        torch.where(a <= _M3, _V2, _V3),
    )
    diff2 = (abs_wt - c_pos * sc).square()
    if h_wt is not None:
        diff2 = diff2 * h_wt
    return diff2.sum(dim=-1)


def _fit_e2b_group_params_gpu(
    Wt: torch.Tensor,
    h_grp: Optional[torch.Tensor] = None,
    alphas: tuple[float, ...] = (1.00, 0.94, 0.88, 0.82, 0.76, 0.70),
    wls_iters: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Encuentra (best_s1 [mc, n_grp] fp16, best_lidx [mc, n_grp] uint8, best_tiers [mc, n_grp, 16] int64)
    para Wt [mc, n_grp, 16, 16] FP32 minimizando SSE ponderado por h_grp [1, n_grp, 16, 16] (o unweighted si None).
    Incluye refinamiento cerrado WLS de s1 con re-seleccion conjunta de tiers.
    """
    mc, n_grp, _, _ = Wt.shape
    dev = Wt.device
    vals, mids, lads = get_e2b_tables_gpu(dev)  # [8], [7], [16, 4]

    abs_wt = Wt.abs()
    max_abs = abs_wt.amax(dim=(-2, -1)).clamp(min=1e-8)  # [mc, n_grp]

    best_grp_sse = torch.full((mc, n_grp), float("inf"), device=dev, dtype=torch.float32)
    best_s1 = torch.empty((mc, n_grp), device=dev, dtype=torch.float16)
    best_lidx = torch.zeros((mc, n_grp), device=dev, dtype=torch.uint8)
    best_tiers = torch.zeros((mc, n_grp, 16), device=dev, dtype=torch.int64)

    h_exp = h_grp.unsqueeze(0) if h_grp is not None else None  # [1, 1, n_grp, 16, 16]

    for alpha in alphas:
        s1_fp16 = (max_abs * (alpha / 7.0)).clamp(min=1e-8).to(torch.float16)
        s1_f32 = s1_fp16.to(torch.float32)  # [mc, n_grp]

        # Tier 0 (ratio=1.0) una vez por alpha
        sse_t0 = _fast_symmetric_lloyd8_wsse(abs_wt, s1_f32.view(mc, n_grp, 1, 1), h_grp)  # [mc, n_grp, 16]

        for li in range(16):
            r_sub = lads[li, 1:].view(3, 1, 1, 1, 1)
            sc_sub = s1_f32.view(1, mc, n_grp, 1, 1) * r_sub
            sse_sub = _fast_symmetric_lloyd8_wsse(abs_wt.unsqueeze(0), sc_sub, h_exp)  # [3, mc, n_grp, 16]

            sse4 = torch.cat([sse_t0.unsqueeze(0), sse_sub], dim=0)  # [4, mc, n_grp, 16]
            min_sse, tier_idx = sse4.min(dim=0)  # [mc, n_grp, 16]
            grp_sse = min_sse.sum(dim=-1)  # [mc, n_grp]

            better = grp_sse < best_grp_sse
            best_grp_sse = torch.where(better, grp_sse, best_grp_sse)
            best_s1 = torch.where(better, s1_fp16, best_s1)
            best_lidx = torch.where(better, torch.full_like(best_lidx, li), best_lidx)
            best_tiers = torch.where(better.unsqueeze(-1), tier_idx, best_tiers)

    # Refinamiento cerrado WLS de s1 (+ re-seleccion de tiers para el ladder ganador)
    if wls_iters > 0:
        lidx_i64 = best_lidx.to(torch.int64)
        lads_chosen = lads[lidx_i64]  # [mc, n_grp, 4]
        for _ in range(wls_iters):
            ratios = lads[lidx_i64.unsqueeze(-1), best_tiers]  # [mc, n_grp, 16]
            sc_cur = (best_s1.to(torch.float32).unsqueeze(-1) * ratios).unsqueeze(-1)  # [mc, n_grp, 16, 1]
            q_cur = torch.bucketize(Wt / sc_cur.clamp(min=1e-12), mids)
            u_val = ratios.unsqueeze(-1) * vals[q_cur]  # [mc, n_grp, 16, 16]
            if h_grp is not None:
                hw = h_grp * u_val
                num = (hw * Wt).sum(dim=(-2, -1))
                den = (hw * u_val).sum(dim=(-2, -1)).clamp(min=1e-12)
            else:
                num = (u_val * Wt).sum(dim=(-2, -1))
                den = (u_val * u_val).sum(dim=(-2, -1)).clamp(min=1e-12)
            s1_cand = (num / den).clamp(min=1e-8).to(torch.float16)
            s1_cand_f32 = s1_cand.to(torch.float32)

            # Re-evaluar los 4 tiers del ladder elegido con s1_cand
            sc4 = (s1_cand_f32.unsqueeze(-1) * lads_chosen).permute(2, 0, 1).unsqueeze(-1).unsqueeze(-1)  # [4, mc, n_grp, 1, 1]
            sse4 = _fast_symmetric_lloyd8_wsse(abs_wt.unsqueeze(0), sc4, h_exp)  # [4, mc, n_grp, 16]
            min_sse, cand_tiers = sse4.min(dim=0)
            cand_grp_sse = min_sse.sum(dim=-1)

            better = cand_grp_sse < best_grp_sse
            if not bool(better.any().item()):
                break
            best_grp_sse = torch.where(better, cand_grp_sse, best_grp_sse)
            best_s1 = torch.where(better, s1_cand, best_s1)
            best_tiers = torch.where(better.unsqueeze(-1), cand_tiers, best_tiers)

    return best_s1, best_lidx, best_tiers


def _pack_e2b_result(
    q_final: torch.Tensor,
    tile_sel_all: torch.Tensor,
    scales_s1_all: torch.Tensor,
    lidx_all: torch.Tensor,
    M_orig: int,
    K_orig: int,
    K_pad: int,
) -> dict:
    dev = q_final.device
    lflat = lidx_all.reshape(-1)
    if lflat.numel() % 2 == 1:
        lflat = torch.cat([lflat, torch.zeros(1, device=dev, dtype=torch.uint8)])
    lidx_packed = (lflat[0::2] | (lflat[1::2] << 4)).contiguous()
    packed_i32 = pack_int3_gpu(q_final)

    codes_bytes = packed_i32.numel() * 4
    sel_bytes = tile_sel_all.numel() * 4
    scales_bytes = scales_s1_all.numel() * 2 + lidx_packed.numel()
    total_bytes = codes_bytes + sel_bytes + scales_bytes
    n_params = M_orig * K_orig

    return {
        "format": "vida_e2b",
        "packed_int3": packed_i32,
        "tile_sel": tile_sel_all,
        "scales_s1": scales_s1_all,
        "ladder_idx": lidx_packed,
        "U": None,
        "V": None,
        "M_orig": M_orig,
        "K_orig": K_orig,
        "M_pad": M_orig,
        "K_pad": K_pad,
        "lora_rank": 0,
        "codes_bytes": codes_bytes,
        "sel_bytes": sel_bytes,
        "scales_bytes": scales_bytes,
        "lora_bytes": 0,
        "total_bytes": total_bytes,
        "bpw": (total_bytes * 8.0) / n_params,
    }


def _rotate_w_h256_gpu(W: torch.Tensor, dev: Optional[torch.device] = None) -> tuple[torch.Tensor, int, int, int]:
    M_orig, K_orig = W.shape
    K_pad = ((K_orig + 255) // 256) * 256
    target_dev = dev if dev is not None else W.device
    W_rot = torch.empty((M_orig, K_pad), device=target_dev, dtype=torch.float32)
    H = get_h256_gpu(target_dev)
    for r0 in range(0, M_orig, 1024):
        r1 = min(M_orig, r0 + 1024)
        mc = r1 - r0
        if K_pad != K_orig:
            blk = torch.zeros((mc, K_pad), device=target_dev, dtype=torch.float32)
            blk[:, :K_orig] = W[r0:r1].to(device=target_dev, dtype=torch.float32)
        else:
            blk = W[r0:r1].to(device=target_dev, dtype=torch.float32)
        W_rot[r0:r1] = torch.matmul(blk.reshape(mc, K_pad // 256, 256), H).reshape(mc, K_pad)
        del blk
    return W_rot, M_orig, K_orig, K_pad


def vida_e2b_compress_weighted_gpu(
    W: torch.Tensor,
    h_rot: Optional[torch.Tensor] = None,
    alphas: tuple[float, ...] = (1.00, 0.90, 0.81, 0.73),
    wls_iters: int = 2,
    chunk_rows: int = 256,
    dev: Optional[torch.device] = None,
) -> dict:
    """Comprime W [M, K] (CPU o GPU) a formato exacto vida_e2b minimizando SSE ponderado por h_rot + WLS s1 (0 bytes extra)."""
    target_dev = dev if dev is not None else W.device
    W_rot, M_orig, K_orig, K_pad = _rotate_w_h256_gpu(W, dev=target_dev)
    n_grp = K_pad // 256
    eff_chunk = min(chunk_rows, max(128, 2560 // n_grp))
    vals, mids, lads = get_e2b_tables_gpu(target_dev)
    shifts_sel = torch.arange(0, 32, 2, device=target_dev, dtype=torch.int64).view(1, 1, 16)

    h_grp = None
    if h_rot is not None:
        h_pad = torch.ones((K_pad,), device=target_dev, dtype=torch.float32)
        h_pad[: h_rot.numel()] = h_rot.to(device=target_dev, dtype=torch.float32).clamp(min=1e-12)
        h_grp = h_pad.reshape(1, n_grp, 16, 16)

    q_final = torch.empty((M_orig, K_pad), device=target_dev, dtype=torch.uint8)
    tile_sel_all = torch.empty((M_orig, n_grp), device=target_dev, dtype=torch.int32)
    scales_s1_all = torch.empty((M_orig, n_grp), device=target_dev, dtype=torch.float16)
    lidx_all = torch.empty((M_orig, n_grp), device=target_dev, dtype=torch.uint8)

    for r0 in range(0, M_orig, eff_chunk):
        r1 = min(M_orig, r0 + eff_chunk)
        mc = r1 - r0
        Wt = W_rot[r0:r1].reshape(mc, n_grp, 16, 16)
        best_s1, best_lidx, best_tiers = _fit_e2b_group_params_gpu(
            Wt, h_grp=h_grp, alphas=alphas, wls_iters=wls_iters
        )
        ratios = lads[best_lidx.to(torch.int64).unsqueeze(-1), best_tiers]
        sc_opt = (best_s1.to(torch.float32).unsqueeze(-1) * ratios).unsqueeze(-1)
        q_opt = torch.bucketize(Wt / sc_opt.clamp(min=1e-12), mids)
        q_final[r0:r1] = q_opt.reshape(mc, K_pad).to(torch.uint8)

        sel64 = torch.sum(best_tiers << shifts_sel, dim=-1)
        tile_sel_all[r0:r1] = torch.where(sel64 >= 0x80000000, sel64 - 0x100000000, sel64).to(torch.int32)
        scales_s1_all[r0:r1] = best_s1
        lidx_all[r0:r1] = best_lidx

    del W_rot
    return _pack_e2b_result(q_final, tile_sel_all, scales_s1_all, lidx_all, M_orig, K_orig, K_pad)


def compute_gptq_hinv(H_rot: torch.Tensor, damp: float = 0.01) -> tuple[torch.Tensor, float]:
    """
    Calcula factor triangular superior Hinv tal que H_d^{-1} = Hinv^T @ Hinv
    usando Cholesky inverso rapido: P H P = L_rev L_rev^T => Hinv = P L_rev^{-1} P.
    Trabaja en el dispositivo donde reside H_rot (GPU para K<=4096, CPU para K=9216).
    """
    K = H_rot.shape[0]
    dev = H_rot.device
    diag = torch.diagonal(H_rot)
    mean_diag = float(diag.mean().clamp(min=1e-6).item())

    used_damp = damp
    for attempt in range(7):
        H_d = H_rot.clone()
        H_d.diagonal().add_(used_damp * mean_diag)
        try:
            H_rev = H_d.flip(0, 1)
            L_rev = torch.linalg.cholesky(H_rev)
            del H_rev, H_d
            I_eye = torch.eye(K, device=dev, dtype=torch.float32)
            L_inv = torch.linalg.solve_triangular(L_rev, I_eye, upper=False)
            del L_rev, I_eye
            Hinv = L_inv.flip(0, 1).contiguous()
            del L_inv
            return Hinv, used_damp
        except RuntimeError:
            del H_d
            used_damp = max(used_damp * 2.0, 0.01)
    raise RuntimeError(f"Cholesky fallo incluso con damp={used_damp}")


def compute_hessian_rot(
    X_cpu: torch.Tensor,
    dev: torch.device,
    s_eff: Optional[torch.Tensor] = None,
    batch_toks: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Calcula H_rot = (2.0 / N) * (X_rot^T @ X_rot) y su diagonal h_rot = diag(H_rot) / 2 = E[X_rot^2].
    Acumula en GPU (<= 350 MiB incluso para K=9216, << cap 737 MiB) y mueve K>4096 a CPU antes de Cholesky.
    """
    N, K = X_cpu.shape
    assert K % 256 == 0
    keep_on_gpu = K <= 4096
    torch.cuda.empty_cache()
    H_gpu = torch.zeros((K, K), device=dev, dtype=torch.float32)
    inv_s_gpu = (1.0 / s_eff.to(device=dev, dtype=torch.float32)) if s_eff is not None else None

    for i0 in range(0, N, batch_toks):
        i1 = min(N, i0 + batch_toks)
        xb = X_cpu[i0:i1].to(device=dev, dtype=torch.float32)
        if inv_s_gpu is not None:
            xb.mul_(inv_s_gpu)
        x_rot = fwht_256_tensor_gpu(xb)
        del xb
        H_gpu.addmm_(x_rot.t(), x_rot)
        del x_rot

    H_gpu.mul_(2.0 / float(N))
    h_rot = (torch.diagonal(H_gpu).clone() * 0.5).clamp(min=1e-12)
    if keep_on_gpu:
        return H_gpu, h_rot
    H_cpu = H_gpu.cpu()
    h_rot_cpu = h_rot.cpu()
    del H_gpu, h_rot
    torch.cuda.empty_cache()
    return H_cpu, h_rot_cpu


def compute_block256_hinv_gpu(
    X_cpu: torch.Tensor,
    dev: torch.device,
    s_eff: Optional[torch.Tensor] = None,
    damp: float = 0.01,
    batch_toks: int = 512,
) -> tuple[torch.Tensor, float]:
    """
    Calcula factores Cholesky superiores Hinv_blk [n_grp, 256, 256] por bloque diagonal de 256 cols en GPU.
    Ventajas: N=3584 >> 256 (14x sobremuestreado, sin deficit de rango), < 10 MiB VRAM y < 5 ms incluso para K=9216!
    """
    N, K = X_cpu.shape
    assert K % 256 == 0
    n_grp = K // 256
    H_blk = torch.zeros((n_grp, 256, 256), device=dev, dtype=torch.float32)
    inv_s_gpu = (1.0 / s_eff.to(device=dev, dtype=torch.float32)) if s_eff is not None else None

    for i0 in range(0, N, batch_toks):
        i1 = min(N, i0 + batch_toks)
        xb = X_cpu[i0:i1].to(device=dev, dtype=torch.float32)
        if inv_s_gpu is not None:
            xb.mul_(inv_s_gpu)
        xr = fwht_256_tensor_gpu(xb).reshape(i1 - i0, n_grp, 256).permute(1, 0, 2)  # [n_grp, b, 256]
        del xb
        H_blk.baddbmm_(xr.transpose(1, 2), xr)
        del xr

    H_blk.mul_(2.0 / float(N))
    # Dampening proporcional a la media diagonal global de cada bloque
    diags = torch.diagonal(H_blk, dim1=-2, dim2=-1)  # [n_grp, 256]
    mean_d = diags.mean(dim=-1, keepdim=True).clamp(min=1e-6)  # [n_grp, 1]
    eye256 = torch.eye(256, device=dev, dtype=torch.float32).unsqueeze(0).expand(n_grp, 256, 256)

    used_damp = damp
    for _ in range(7):
        Hd = H_blk + (used_damp * mean_d).unsqueeze(-1) * eye256
        try:
            L_rev = torch.linalg.cholesky(Hd.flip(1, 2))
            L_inv = torch.linalg.solve_triangular(L_rev, eye256, upper=False)
            Hinv_blk = L_inv.flip(1, 2).contiguous()
            del Hd, L_rev, L_inv
            return Hinv_blk, used_damp
        except RuntimeError:
            del Hd
            used_damp = max(used_damp * 2.0, 0.01)
    raise RuntimeError(f"Block-256 Cholesky fallo incluso con damp={used_damp}")


def vida_e2b_compress_rotated_gptq_gpu(
    W: torch.Tensor,
    Hinv: torch.Tensor,
    alphas: tuple[float, ...] = (1.00, 0.90, 0.81, 0.73),
    wls_iters: int = 2,
    dynamic_tile_tier: bool = True,
    block_diag_only: bool = False,
    dev: Optional[torch.device] = None,
) -> dict:
    """
    Comprime W [M, K] (K % 256 == 0, CPU o GPU) en dominio rotado H_256 con Rotated GPTQ / Cholesky:
      - Si block_diag_only=False: Hinv es [K, K] (compensacion completa intra-grupo + inter-grupo).
      - Si block_diag_only=True : Hinv es [n_grp, 256, 256] (compensacion exacta intra-bloque 256 sin overfitting inter-bloque).
    Produce formato vida_e2b 100% identico (0 bytes extra, 100% compatible con vida_turing_v3_sm75.cubin).
    """
    target_dev = dev if dev is not None else W.device
    W_rot, M_orig, K_orig, K_pad = _rotate_w_h256_gpu(W, dev=target_dev)
    assert K_pad == K_orig
    dev = target_dev
    n_grp = K_pad // 256
    vals, mids, lads = get_e2b_tables_gpu(dev)
    shifts_sel = torch.arange(0, 32, 2, device=dev, dtype=torch.int64).view(1, 1, 16)

    q_final = torch.empty((M_orig, K_pad), device=dev, dtype=torch.uint8)
    tile_sel_all = torch.empty((M_orig, n_grp), device=dev, dtype=torch.int32)
    scales_s1_all = torch.empty((M_orig, n_grp), device=dev, dtype=torch.float16)
    lidx_all = torch.empty((M_orig, n_grp), device=dev, dtype=torch.uint8)

    fit_chunk = 1024

    for g in range(n_grp):
        c0 = g * 256
        c1 = c0 + 256
        W_blk = W_rot[:, c0:c1].clone()  # [M, 256]
        if block_diag_only:
            Hinv_row = None
            Hinv_blk = Hinv[g].to(device=dev, non_blocking=False)  # [256, 256]
        else:
            Hinv_row = Hinv[c0:c1, c0:].to(device=dev, non_blocking=False)  # [256, K - c0]
            Hinv_blk = Hinv_row[:, :256]  # [256, 256]
        hinv_diag = Hinv_blk.diagonal().clamp(min=1e-12)  # [256]
        h_curv = (1.0 / hinv_diag.square()).reshape(1, 1, 16, 16)

        g_s1 = torch.empty((M_orig,), device=dev, dtype=torch.float16)
        g_lidx = torch.empty((M_orig,), device=dev, dtype=torch.uint8)
        g_tiers = torch.empty((M_orig, 16), device=dev, dtype=torch.int64)
        for r0 in range(0, M_orig, fit_chunk):
            r1 = min(M_orig, r0 + fit_chunk)
            Wt = W_blk[r0:r1].reshape(r1 - r0, 1, 16, 16)
            bs1, blidx, btiers = _fit_e2b_group_params_gpu(
                Wt, h_grp=h_curv, alphas=alphas, wls_iters=wls_iters
            )
            g_s1[r0:r1] = bs1.squeeze(1)
            g_lidx[r0:r1] = blidx.squeeze(1)
            g_tiers[r0:r1] = btiers.squeeze(1)

        s1_f32 = g_s1.to(torch.float32)
        lads_row = lads[g_lidx.to(torch.int64)]
        sc_all4 = s1_f32.unsqueeze(1) * lads_row

        Err_blk = torch.empty((M_orig, 256), device=dev, dtype=torch.float32)
        h_curv_tiles = h_curv.reshape(16, 16)

        for t in range(16):
            t0 = t * 16
            t1 = t0 + 16
            if dynamic_tile_tier:
                abs_tile = W_blk[:, t0:t1].abs().unsqueeze(0)
                sc4_t = sc_all4.t().unsqueeze(-1)
                sse4 = _fast_symmetric_lloyd8_wsse(abs_tile, sc4_t, h_curv_tiles[t].view(1, 1, 16))
                tier_t = sse4.argmin(dim=0)
                g_tiers[:, t] = tier_t
            else:
                tier_t = g_tiers[:, t]

            sc_t = sc_all4.gather(1, tier_t.unsqueeze(1)).squeeze(1)
            inv_sc_t = 1.0 / sc_t.clamp(min=1e-12)

            for j in range(t0, t1):
                w_col = W_blk[:, j]
                q_col = torch.bucketize(w_col * inv_sc_t, mids)
                w_hat_col = vals[q_col] * sc_t
                q_final[:, c0 + j] = q_col.to(torch.uint8)

                err_col = (w_col - w_hat_col) / hinv_diag[j]
                Err_blk[:, j] = err_col
                if j + 1 < t1:
                    W_blk[:, j + 1 : t1].addr_(err_col, Hinv_blk[j, j + 1 : t1], alpha=-1.0)

            if t1 < 256:
                W_blk[:, t1:256].addmm_(Err_blk[:, t0:t1], Hinv_blk[t0:t1, t1:256], alpha=-1.0)

        if (not block_diag_only) and (c1 < K_pad):
            W_rot[:, c1:].addmm_(Err_blk, Hinv_row[:, 256:], alpha=-1.0)

        sel64 = torch.sum(g_tiers << shifts_sel.squeeze(1), dim=-1)
        tile_sel_all[:, g] = torch.where(sel64 >= 0x80000000, sel64 - 0x100000000, sel64).to(torch.int32)
        scales_s1_all[:, g] = g_s1
        lidx_all[:, g] = g_lidx

        del W_blk, Hinv_row, Hinv_blk, Err_blk

    del W_rot
    return _pack_e2b_result(q_final, tile_sel_all, scales_s1_all, lidx_all, M_orig, K_orig, K_pad)


# =============================================================================
# 3. SmoothQuant / AWQ con fusion exacta en Qwen3_5RMSNorm ((1 + w) * rms(x))
#    y fusion opcional up_proj -> down_proj (0 bytes extra)
# =============================================================================


def compute_exact_rmsnorm_fused_scale(
    norm_w_old: torch.Tensor,
    s_target: torch.Tensor,
    min_denom: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Qwen3_5RMSNorm usa y = rms(x) * (1.0 + w).
    Para escalar y -> y / s_eff sin error de redondeo FP16:
      1) w_new_fp16 = fp16((1.0 + w_old) / s_target - 1.0)
      2) s_eff = (1.0 + w_old) / (1.0 + float(w_new_fp16))
    En canales donde |1 + w_old| o |1 + w_new_fp16| es muy pequeno, se mantiene s_eff = 1.0.
    Garantiza (1 + w_new_fp16) * s_eff == (1 + w_old) con precision FP32 exacta.
    """
    w_old_f32 = norm_w_old.to(torch.float32)
    one_plus_old = 1.0 + w_old_f32
    s_t = s_target.to(device=w_old_f32.device, dtype=torch.float32)

    w_new_fp16 = (one_plus_old / s_t - 1.0).to(torch.float16)
    one_plus_new = 1.0 + w_new_fp16.to(torch.float32)

    safe = (one_plus_old.abs() >= min_denom) & (one_plus_new.abs() >= min_denom) & torch.isfinite(one_plus_new)
    w_old_fp16 = w_old_f32.to(torch.float16)
    w_new_final = torch.where(safe, w_new_fp16, w_old_fp16)
    one_plus_final = 1.0 + w_new_final.to(torch.float32)
    s_eff = torch.where(safe, one_plus_old / one_plus_final, torch.ones_like(w_old_f32))
    return w_new_final.contiguous(), s_eff.contiguous()


def build_smooth_scale_candidate(
    act_rms: torch.Tensor,
    w_rms: torch.Tensor,
    alpha: float,
    beta: float,
    s_min: float = 0.125,
    s_max: float = 8.0,
) -> torch.Tensor:
    """Construye escala SmoothQuant/AWQ s_j = clip(a^alpha / w^beta) normalizada a media geometrica 1 por bloque de 256."""
    K = act_rms.numel()
    assert K % 256 == 0
    if alpha == 0.0 and beta == 0.0:
        return torch.ones((K,), device=act_rms.device, dtype=torch.float32)
    log_a = torch.log(act_rms.to(torch.float32).clamp(min=1e-6))
    log_w = torch.log(w_rms.to(torch.float32).clamp(min=1e-6))
    log_s = (alpha * log_a - beta * log_w).reshape(K // 256, 256)
    log_s = log_s - log_s.mean(dim=-1, keepdim=True)
    return torch.exp(log_s).reshape(K).clamp(min=s_min, max=s_max)


def search_smooth_scale_for_group(
    X_cpu: torch.Tensor,
    weights_quant_cpu: list[torch.Tensor],
    dev: torch.device,
    norm_w_old: Optional[torch.Tensor] = None,
    subsample_rows: int = 512,
    subsample_toks: int = 1024,
) -> tuple[torch.Tensor, Optional[torch.Tensor], dict]:
    """
    Busca (alpha, beta) optimo que minimiza el error de salida real E2b (con h_rot + WLS)
    sobre los consumidores cuantizados del grupo. Siempre incluye (0, 0) (identidad) para no empeorar nunca.
    """
    N, K = X_cpu.shape
    # Submuestreo determinista de tokens y filas para busqueda ultrarapida (< 0.4s)
    tok_step = max(1, N // subsample_toks)
    X_sub = X_cpu[::tok_step][:subsample_toks].to(device=dev, dtype=torch.float32)
    act_rms = torch.sqrt(X_sub.square().mean(dim=0).clamp(min=1e-12))

    # Calcular w_rms ponderado por filas across consumidores cuantizados + submuestras W_sub
    w_sq_sum = torch.zeros((K,), device=dev, dtype=torch.float32)
    total_rows = 0
    W_subs = []
    Y_refs = []
    for W_c in weights_quant_cpu:
        M_c = W_c.shape[0]
        # RMS exacto de columnas sobre la matriz completa (en chunks en CPU para 0 VRAM)
        w_sq_sum += W_c.to(torch.float32).square().sum(dim=0).to(dev)
        total_rows += M_c
        r_step = max(1, M_c // subsample_rows)
        W_s = W_c[::r_step][:subsample_rows].to(device=dev, dtype=torch.float32)
        W_subs.append(W_s)
        Y_refs.append(X_sub @ W_s.t())

    w_rms = torch.sqrt((w_sq_sum / float(total_rows)).clamp(min=1e-12))
    ref_norm_sq = sum(float(y.square().sum().item()) for y in Y_refs)

    grid = [
        (0.0, 0.0),
        (0.25, 0.0),
        (0.50, 0.0),
        (0.75, 0.0),
        (0.35, 0.35),
        (0.50, 0.25),
        (0.50, 0.50),
        (0.65, 0.35),
    ]

    best_loss = float("inf")
    best_ab = (0.0, 0.0)
    best_s_eff = torch.ones((K,), device=dev, dtype=torch.float32)
    best_norm_w = norm_w_old.to(torch.float16).contiguous() if norm_w_old is not None else None
    base_loss = None

    for alpha, beta in grid:
        s_cand = build_smooth_scale_candidate(act_rms, w_rms, alpha, beta)
        if norm_w_old is not None:
            w_new_fp16, s_eff = compute_exact_rmsnorm_fused_scale(norm_w_old.to(dev), s_cand)
        else:
            w_new_fp16 = None
            s_eff = s_cand

        X_rot = fwht_256_tensor_gpu(X_sub / s_eff)
        h_rot = X_rot.square().mean(dim=0).clamp(min=1e-12)

        tot_err_sq = 0.0
        for W_s, Y_ref in zip(W_subs, Y_refs):
            W_sc = W_s * s_eff
            mod_q = vida_e2b_compress_weighted_gpu(
                W_sc, h_rot=h_rot, alphas=(1.00, 0.90, 0.80, 0.72), wls_iters=1, chunk_rows=512
            )
            W_rot_hat = vida_e2b_dequant_rot_gpu(mod_q, out_dtype=torch.float32, include_lora=False)
            Y_hat = X_rot @ W_rot_hat.t()
            tot_err_sq += float((Y_ref - Y_hat).square().sum().item())
            del W_sc, mod_q, W_rot_hat, Y_hat

        rel_l2 = math.sqrt(tot_err_sq / max(ref_norm_sq, 1e-12))
        if alpha == 0.0 and beta == 0.0:
            base_loss = rel_l2
        if rel_l2 < best_loss:
            best_loss = rel_l2
            best_ab = (alpha, beta)
            best_s_eff = s_eff.clone()
            if w_new_fp16 is not None:
                best_norm_w = w_new_fp16.cpu()

    del X_sub, W_subs, Y_refs
    info = {
        "best_alpha": best_ab[0],
        "best_beta": best_ab[1],
        "base_sub_rel_l2": round(float(base_loss), 6),
        "best_sub_rel_l2": round(float(best_loss), 6),
        "s_min": round(float(best_s_eff.min().item()), 4),
        "s_max": round(float(best_s_eff.max().item()), 4),
    }
    return best_s_eff.cpu(), best_norm_w, info


# =============================================================================
# 4. Streaming de capas BF16/FP16 y captura de activaciones exactas por capa
# =============================================================================


def load_ref_layer_to_gpu(
    text_cfg,
    lid: int,
    wm: dict,
    handles: dict,
    dev: torch.device,
) -> tuple[nn.Module, dict[str, torch.Tensor]]:
    """Carga una capa Qwen3_5DecoderLayer de referencia (FP16 + A_log/dt_bias FP32) en GPU y devuelve tensores CPU."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer

    prefix = f"model.language_model.layers.{lid}."
    raw_cpu: dict[str, torch.Tensor] = {}
    sub_sd: dict[str, torch.Tensor] = {}
    for k, shard_fn in wm.items():
        if k.startswith(prefix):
            ten = handles[shard_fn].get_tensor(k)
            raw_cpu[k] = ten
            dt = torch.float32 if ("A_log" in k or "dt_bias" in k) else torch.float16
            sub_sd[k[len(prefix) :]] = ten.to(device=dev, dtype=dt)

    with torch.device("meta"):
        layer_mod = Qwen3_5DecoderLayer(text_cfg, lid)
    layer_mod.load_state_dict(sub_sd, strict=True, assign=True)
    layer_mod.eval()
    del sub_sd
    return layer_mod, raw_cpu


def _free_ref_layer(layer_mod: nn.Module):
    for m in layer_mod.modules():
        for pname in list(m._parameters.keys()):
            if m._parameters[pname] is not None:
                m._parameters[pname] = None
        for bname in list(m._buffers.keys()):
            if m._buffers[bname] is not None:
                m._buffers[bname] = None


def run_layer_and_capture_acts(
    layer_mod: nn.Module,
    b_type: str,
    H_in_cpu: torch.Tensor,
    text_cfg,
    rotary: nn.Module,
    dev: torch.device,
    batch_size: int = 8,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """
    Ejecuta H_in_cpu [N_seq, T, 2560] (fp16) a traves de layer_mod en mini-batches y captura en CPU
    las 4 activaciones de entrada exactas:
      - input_ln   : [N_seq*T, 2560]
      - attn_out   : [N_seq*T, 4096]
      - post_ln    : [N_seq*T, 2560]
      - mlp_down   : [N_seq*T, 9216]
    """
    from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

    N_seq, T_seq, H_dim = H_in_cpu.shape
    caps: dict[str, list[torch.Tensor]] = {"input_ln": [], "attn_out": [], "post_ln": [], "mlp_down": []}

    def _hook_out(name):
        def _fn(_mod, _inp, out):
            caps[name].append(out.detach().reshape(-1, out.shape[-1]).to(device="cpu", dtype=torch.float16))
        return _fn

    def _hook_in(name):
        def _fn(_mod, inp):
            x = inp[0]
            caps[name].append(x.detach().reshape(-1, x.shape[-1]).to(device="cpu", dtype=torch.float16))
        return _fn

    handles_h = [
        layer_mod.input_layernorm.register_forward_hook(_hook_out("input_ln")),
        layer_mod.post_attention_layernorm.register_forward_hook(_hook_out("post_ln")),
        layer_mod.mlp.down_proj.register_forward_pre_hook(_hook_in("mlp_down")),
    ]
    if b_type == "linear_attention":
        handles_h.append(layer_mod.linear_attn.out_proj.register_forward_pre_hook(_hook_in("attn_out")))
    else:
        handles_h.append(layer_mod.self_attn.o_proj.register_forward_pre_hook(_hook_in("attn_out")))

    H_out_parts = []
    with torch.no_grad():
        for b0 in range(0, N_seq, batch_size):
            b1 = min(N_seq, b0 + batch_size)
            hb = H_in_cpu[b0:b1].to(device=dev, dtype=torch.float16)
            bsz = hb.shape[0]
            p_ids = torch.arange(T_seq, device=dev).view(1, 1, -1).expand(4, bsz, -1)
            mkw = {
                "config": text_cfg,
                "inputs_embeds": hb,
                "attention_mask": None,
                "cache": None,
                "position_ids": p_ids[0],
            }
            mask = (
                create_causal_mask(**mkw)
                if b_type == "full_attention"
                else create_recurrent_attention_mask(**mkw)
            )
            pe = rotary(hb, p_ids[1:])
            yb = layer_mod(hb, position_embeddings=pe, attention_mask=mask, position_ids=p_ids[0], cache=None, use_cache=False)
            H_out_parts.append(yb.detach().to(device="cpu", dtype=torch.float16))
            del hb, p_ids, mask, pe, yb

    for hh in handles_h:
        hh.remove()

    H_out_cpu = torch.cat(H_out_parts, dim=0)
    acts_cpu = {k: torch.cat(v, dim=0) for k, v in caps.items()}
    return H_out_cpu, acts_cpu


def run_layer_output_only(
    layer_mod: nn.Module,
    b_type: str,
    H_in_cpu: torch.Tensor,
    text_cfg,
    rotary: nn.Module,
    dev: torch.device,
    batch_size: int = 8,
) -> torch.Tensor:
    from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

    N_seq, T_seq, _ = H_in_cpu.shape
    out_parts = []
    with torch.no_grad():
        for b0 in range(0, N_seq, batch_size):
            b1 = min(N_seq, b0 + batch_size)
            hb = H_in_cpu[b0:b1].to(device=dev, dtype=torch.float16)
            bsz = hb.shape[0]
            p_ids = torch.arange(T_seq, device=dev).view(1, 1, -1).expand(4, bsz, -1)
            mkw = {
                "config": text_cfg,
                "inputs_embeds": hb,
                "attention_mask": None,
                "cache": None,
                "position_ids": p_ids[0],
            }
            mask = (
                create_causal_mask(**mkw)
                if b_type == "full_attention"
                else create_recurrent_attention_mask(**mkw)
            )
            pe = rotary(hb, p_ids[1:])
            yb = layer_mod(hb, position_embeddings=pe, attention_mask=mask, position_ids=p_ids[0], cache=None, use_cache=False)
            out_parts.append(yb.detach().to(device="cpu", dtype=torch.float16))
            del hb, p_ids, mask, pe, yb
    return torch.cat(out_parts, dim=0)


# =============================================================================
# 5. Compresion calibrada de una capa completa (soporta todos los metodos A/B/C/D)
# =============================================================================


def compress_single_layer_calibrated(
    lid: int,
    b_type: str,
    raw_cpu: dict[str, torch.Tensor],
    acts_train: dict[str, torch.Tensor],
    method: str,
    dev: torch.device,
    damp: float = 0.01,
) -> tuple[dict, dict]:
    """
    Comprime todos los tensores de la capa `lid` segun `method`:
      - A_v3_zeroshot
      - B_hrot_wls
      - C1_smooth_norm_hrot_wls
      - C2_smooth_all_hrot_wls
      - D1_rotated_gptq
      - D2_smooth_norm_rotated_gptq
      - D3_smooth_all_rotated_gptq
    Devuelve (unit_dict, meta_info) en formato exacto vida_v3 (0 bytes extra).
    """
    prefix = f"model.language_model.layers.{lid}."
    use_smooth_norm = method in (
        "C1_smooth_norm_hrot_wls", "C2_smooth_all_hrot_wls",
        "D2_smooth_norm_rotated_gptq", "D3_smooth_all_rotated_gptq",
        "D5_smooth_norm_blk256_gptq", "D6_smooth_all_blk256_gptq",
    )
    use_smooth_updown = method in ("C2_smooth_all_hrot_wls", "D3_smooth_all_rotated_gptq", "D6_smooth_all_blk256_gptq")
    use_blk256_gptq = method in ("D4_blk256_gptq", "D5_smooth_norm_blk256_gptq", "D6_smooth_all_blk256_gptq")
    use_full_gptq = method in ("D1_rotated_gptq", "D2_smooth_norm_rotated_gptq", "D3_smooth_all_rotated_gptq")
    use_gptq = use_full_gptq or use_blk256_gptq
    use_weighted = method != "A_v3_zeroshot"

    # Clonar diccionario de trabajo (referencias CPU, modificaremos solo los tensores transformados)
    work_w: dict[str, torch.Tensor] = {k: v for k, v in raw_cpu.items()}
    meta: dict = {"method": method, "smooth": {}, "gptq_damp": {}}

    # Grupos de consumidores por norma
    if b_type == "linear_attention":
        in_ln_quant_keys = [
            prefix + "linear_attn.in_proj_qkv.weight",
            prefix + "linear_attn.in_proj_z.weight",
        ]
        in_ln_raw_keys = [
            prefix + "linear_attn.in_proj_a.weight",
            prefix + "linear_attn.in_proj_b.weight",
        ]
        attn_out_key = prefix + "linear_attn.out_proj.weight"
    else:
        in_ln_quant_keys = [
            prefix + "self_attn.q_proj.weight",
            prefix + "self_attn.k_proj.weight",
            prefix + "self_attn.v_proj.weight",
        ]
        in_ln_raw_keys = []
        attn_out_key = prefix + "self_attn.o_proj.weight"

    post_ln_quant_keys = [
        prefix + "mlp.gate_proj.weight",
        prefix + "mlp.up_proj.weight",
    ]
    mlp_down_key = prefix + "mlp.down_proj.weight"
    in_ln_key = prefix + "input_layernorm.weight"
    post_ln_key = prefix + "post_attention_layernorm.weight"

    # 1. SmoothQuant/AWQ en input_layernorm y post_attention_layernorm
    s_in_ln = None
    s_post_ln = None
    s_updown = None

    if use_smooth_norm:
        s_in_ln, new_in_ln_w, info_in = search_smooth_scale_for_group(
            acts_train["input_ln"],
            [work_w[k] for k in in_ln_quant_keys],
            dev=dev,
            norm_w_old=work_w[in_ln_key],
        )
        work_w[in_ln_key] = new_in_ln_w
        for k in in_ln_quant_keys + in_ln_raw_keys:
            work_w[k] = (work_w[k].to(torch.float32) * s_in_ln.unsqueeze(0)).to(torch.float32)
        meta["smooth"]["input_layernorm"] = info_in

        s_post_ln, new_post_ln_w, info_post = search_smooth_scale_for_group(
            acts_train["post_ln"],
            [work_w[k] for k in post_ln_quant_keys],
            dev=dev,
            norm_w_old=work_w[post_ln_key],
        )
        work_w[post_ln_key] = new_post_ln_w
        for k in post_ln_quant_keys:
            work_w[k] = (work_w[k].to(torch.float32) * s_post_ln.unsqueeze(0)).to(torch.float32)
        meta["smooth"]["post_attention_layernorm"] = info_post
        torch.cuda.empty_cache()

    if use_smooth_updown:
        s_updown, _, info_ud = search_smooth_scale_for_group(
            acts_train["mlp_down"],
            [work_w[mlp_down_key]],
            dev=dev,
            norm_w_old=None,
            subsample_rows=1024,
        )
        # Escalar filas de up_proj por 1/s_updown y columnas de down_proj por s_updown (exacto!)
        up_key = prefix + "mlp.up_proj.weight"
        work_w[up_key] = (work_w[up_key].to(torch.float32) / s_updown.unsqueeze(1)).to(torch.float32)
        work_w[mlp_down_key] = (work_w[mlp_down_key].to(torch.float32) * s_updown.unsqueeze(0)).to(torch.float32)
        meta["smooth"]["up_to_down"] = info_ud
        torch.cuda.empty_cache()

    # 2. Mapa de activacion + escala s_eff por clave cuantizable
    key_to_act_group: dict[str, str] = {}
    for k in in_ln_quant_keys:
        key_to_act_group[k] = "input_ln"
    key_to_act_group[attn_out_key] = "attn_out"
    for k in post_ln_quant_keys:
        key_to_act_group[k] = "post_ln"
    key_to_act_group[mlp_down_key] = "mlp_down"

    group_scales = {
        "input_ln": s_in_ln,
        "attn_out": None,
        "post_ln": s_post_ln,
        "mlp_down": s_updown,
    }

    # 3. Precalcular estadisticas (h_rot o Hinv) una sola vez por grupo de activaciones
    unit_dict: dict = {}
    # Procesar por grupo de activaciones para liberar Hinv inmediatamente (pico VRAM minimo!)
    grouped_quant_keys: dict[str, list[str]] = {"input_ln": [], "attn_out": [], "post_ln": [], "mlp_down": []}
    raw_only_keys: list[str] = []

    for key in sorted(work_w.keys()):
        ten = work_w[key]
        should_quant = (ten.ndim == 2 and ten.numel() >= 65536 and min(ten.shape) >= 256 and ten.shape[1] % 256 == 0)
        if should_quant:
            grouped_quant_keys[key_to_act_group[key]].append(key)
        else:
            raw_only_keys.append(key)

    # Guardar tensores raw identicamente a vida_v3
    for key in raw_only_keys:
        ten = work_w[key]
        keep_dt = torch.float32 if ("A_log" in key or "dt_bias" in key) else torch.float16
        t_cpu = ten.to(keep_dt).contiguous()
        unit_dict[key] = {"format": "raw", "tensor": t_cpu, "total_bytes": t_cpu.numel() * t_cpu.element_size()}

    # Comprimir cada grupo de matrices cuantizables
    for gname in ("input_ln", "attn_out", "post_ln", "mlp_down"):
        keys_in_g = grouped_quant_keys[gname]
        if not keys_in_g:
            continue

        H_rot = None
        Hinv = None
        h_rot = None

        if use_blk256_gptq:
            Hinv, used_d = compute_block256_hinv_gpu(
                acts_train[gname], dev=dev, s_eff=group_scales[gname], damp=damp
            )
            meta["gptq_damp"][gname] = used_d
        elif use_full_gptq:
            H_rot, h_rot = compute_hessian_rot(acts_train[gname], dev=dev, s_eff=group_scales[gname])
            Hinv, used_d = compute_gptq_hinv(H_rot, damp=damp)
            meta["gptq_damp"][gname] = used_d
            del H_rot
            torch.cuda.empty_cache()
        elif use_weighted:
            # Solo necesitamos diagonal h_rot = E[(X_scaled @ H_256)^2] (sin matriz KxK!)
            X_c = acts_train[gname]
            N_c, K_c = X_c.shape
            h_acc = torch.zeros((K_c,), device=dev, dtype=torch.float32)
            inv_s = (1.0 / group_scales[gname].to(device=dev, dtype=torch.float32)) if group_scales[gname] is not None else None
            for i0 in range(0, N_c, 512):
                xb = X_c[i0 : min(N_c, i0 + 512)].to(device=dev, dtype=torch.float32)
                if inv_s is not None:
                    xb.mul_(inv_s)
                xr = fwht_256_tensor_gpu(xb)
                h_acc.add_(xr.square().sum(dim=0))
                del xb, xr
            h_rot = (h_acc / float(N_c)).clamp(min=1e-12)
            del h_acc

        for key in keys_in_g:
            if method == "A_v3_zeroshot":
                w_gpu = work_w[key].to(device=dev, dtype=torch.float32)
                g_mod = vida_e2b_compress_matrix_gpu(w_gpu, lora_rank=0, n_alt_iters=1)
                del w_gpu
            elif use_blk256_gptq:
                g_mod = vida_e2b_compress_rotated_gptq_gpu(work_w[key], Hinv=Hinv, block_diag_only=True, dev=dev)
            elif use_full_gptq:
                g_mod = vida_e2b_compress_rotated_gptq_gpu(work_w[key], Hinv=Hinv, block_diag_only=False, dev=dev)
            else:
                g_mod = vida_e2b_compress_weighted_gpu(work_w[key], h_rot=h_rot, dev=dev)
            c_mod = {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in g_mod.items()}
            unit_dict[key] = c_mod
            del g_mod
            torch.cuda.empty_cache()

        del Hinv, h_rot
        torch.cuda.empty_cache()

    return unit_dict, meta


# =============================================================================
# 6. Verificaciones matematicas (paridad fast Lloyd8, reverse Cholesky, SmoothQuant exacto)
# =============================================================================


def run_math_self_checks(dev: torch.device) -> dict:
    """Verifica equivalencia exacta de nuestras optimizaciones matematicas antes de la ablacion."""
    torch.manual_seed(2026)

    # 1. Paridad de _fast_symmetric_lloyd8_wsse vs torch.bucketize
    W_t = torch.randn((16, 2, 16, 16), device=dev, dtype=torch.float32) * 0.05
    vals, mids, _ = get_e2b_tables_gpu(dev)
    sc = (W_t.abs().amax(dim=(-2, -1), keepdim=True) / 7.0).clamp(min=1e-8)
    q_ref = torch.bucketize(W_t / sc, mids)
    sse_ref = ((W_t - vals[q_ref] * sc) ** 2).sum(dim=-1)
    sse_fast = _fast_symmetric_lloyd8_wsse(W_t.abs(), sc, None)
    lloyd_max_diff = float((sse_ref - sse_fast).abs().max().item())
    assert lloyd_max_diff < 1e-6, f"Fast Lloyd8 mismatch: {lloyd_max_diff}"

    # 2. Paridad de reverse-Cholesky Hinv vs chol -> cholesky_inverse -> chol(upper=True)
    A = torch.randn((512, 256), device=dev, dtype=torch.float32)
    H = (2.0 / 512.0) * (A.t() @ A)
    Hinv_fast, _ = compute_gptq_hinv(H, damp=0.01)
    H_d = H.clone()
    H_d.diagonal().add_(0.01 * H.diagonal().mean())
    L = torch.linalg.cholesky(H_d)
    Hinv_ref = torch.linalg.cholesky(torch.cholesky_inverse(L), upper=True)
    hinv_rel_err = float(torch.norm(Hinv_fast - Hinv_ref) / torch.norm(Hinv_ref))
    assert hinv_rel_err < 1e-5, f"Reverse Cholesky Hinv mismatch: {hinv_rel_err}"

    # 3. Equivalencia exacta de Qwen3_5RMSNorm fusionado ((1 + w_new_fp16) * s_eff == 1 + w_old)
    w_old = torch.randn((2560,), device=dev, dtype=torch.float32) * 0.3
    s_rand = torch.exp(torch.randn((2560,), device=dev, dtype=torch.float32) * 0.4).clamp(0.25, 4.0)
    w_new_16, s_eff = compute_exact_rmsnorm_fused_scale(w_old, s_rand)
    x = torch.randn((16, 2560), device=dev, dtype=torch.float32)
    W_lin = torch.randn((512, 2560), device=dev, dtype=torch.float32) * 0.04
    rms = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    y_old = (rms * (1.0 + w_old)) @ W_lin.t()
    y_new = (rms * (1.0 + w_new_16.float())) @ (W_lin * s_eff).t()
    norm_fuse_rel_err = float(torch.norm(y_old - y_new) / torch.norm(y_old))
    assert norm_fuse_rel_err < 1e-5, f"RMSNorm fusion equivalence failed: {norm_fuse_rel_err}"

    return {
        "fast_lloyd8_max_diff": lloyd_max_diff,
        "reverse_cholesky_rel_err": hinv_rel_err,
        "rmsnorm_fusion_fp32_rel_err": norm_fuse_rel_err,
        "all_ok": True,
    }


# =============================================================================
# 7. Accion 1: Ablacion honesta en L0 (linear_attention) + L3 (full_attention)
# =============================================================================


def ablate_l0_l3(damp: float = 0.01) -> dict:
    from transformers import AutoTokenizer, Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5DecoderLayer,
        Qwen3_5TextRotaryEmbedding,
    )

    guard = init_guarded_cuda(free_threshold_mib=999999, verbose=True)
    dev = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats(dev)

    self_checks = run_math_self_checks(dev)
    print("[Self-Checks]", json.dumps(self_checks))

    snapshot_dir, cfg, idx = _load_qwen35_index_and_config()
    text_cfg = Qwen3_5TextConfig(**cfg["text_config"])
    text_cfg._attn_implementation = "sdpa"
    wm = idx["weight_map"]
    handles = {fn: safe_open(os.path.join(snapshot_dir, fn), framework="pt", device="cpu") for fn in set(wm.values())}
    tok = AutoTokenizer.from_pretrained(snapshot_dir, local_files_only=True)
    rotary = Qwen3_5TextRotaryEmbedding(text_cfg).to(dev)

    train_ids, val_ids, corpus_meta = build_calibration_batches(tok, seq_len=64, n_train=56, n_val=8)
    print("[Corpus]", json.dumps(corpus_meta))

    # Embeddings BF16 reales para construir H_in de Layer 0 (train + val)
    emb_key = "model.language_model.embed_tokens.weight"
    emb_w_cpu = handles[wm[emb_key]].get_tensor(emb_key)
    H_train = F.embedding(train_ids, emb_w_cpu).to(torch.float16).contiguous()  # [56, 64, 2560]
    H_val = F.embedding(val_ids, emb_w_cpu).to(torch.float16).contiguous()      # [8, 64, 2560]
    del emb_w_cpu
    gc.collect()

    methods = [
        "A_v3_zeroshot",
        "B_hrot_wls",
        "C1_smooth_norm_hrot_wls",
        "C2_smooth_all_hrot_wls",
        "D1_rotated_gptq",
        "D2_smooth_norm_rotated_gptq",
        "D3_smooth_all_rotated_gptq",
    ]

    results = {
        "guard": guard,
        "self_checks": self_checks,
        "corpus": corpus_meta,
        "damp": damp,
        "layers": {},
    }

    # Propagar capas 0..3 en referencia FP16 para obtener entradas y salidas reales de L0 y L3
    for lid in range(4):
        b_type = text_cfg.layer_types[lid]
        layer_ref, raw_cpu = load_ref_layer_to_gpu(text_cfg, lid, wm, handles, dev)
        if lid in (0, 3):
            Y_train_ref, acts_train = run_layer_and_capture_acts(layer_ref, b_type, H_train, text_cfg, rotary, dev)
            Y_val_ref, acts_val = run_layer_and_capture_acts(layer_ref, b_type, H_val, text_cfg, rotary, dev)
        else:
            Y_train_ref = run_layer_output_only(layer_ref, b_type, H_train, text_cfg, rotary, dev)
            Y_val_ref = run_layer_output_only(layer_ref, b_type, H_val, text_cfg, rotary, dev)
            acts_train, acts_val = None, None

        _free_ref_layer(layer_ref)
        del layer_ref
        torch.cuda.empty_cache()

        if lid in (0, 3):
            layer_key = f"layer_{lid:02d}_{b_type}"
            print(f"\n=== Ablation {layer_key} (train_tok={corpus_meta['train_tokens']}, val_tok={corpus_meta['val_tokens']}) ===")
            layer_rows = []

            # Verificar pre-quantizacion equivalencia exacta de SmoothQuant real sobre esta capa
            # (incluye in_proj_a/b en L0 y q/k/v + gate/up + up->down)
            prefix = f"model.language_model.layers.{lid}."
            in_q = [prefix + "linear_attn.in_proj_qkv.weight", prefix + "linear_attn.in_proj_z.weight"] if b_type == "linear_attention" else [prefix + "self_attn.q_proj.weight", prefix + "self_attn.k_proj.weight", prefix + "self_attn.v_proj.weight"]
            in_r = [prefix + "linear_attn.in_proj_a.weight", prefix + "linear_attn.in_proj_b.weight"] if b_type == "linear_attention" else []
            s_chk, wn_chk, _ = search_smooth_scale_for_group(acts_train["input_ln"], [raw_cpu[k] for k in in_q], dev=dev, norm_w_old=raw_cpu[prefix + "input_layernorm.weight"])
            # Test exactness on full DecoderLayer with ONLY SmoothQuant applied (no E2b quant yet!)
            from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer
            with torch.device("meta"):
                dl_sq = Qwen3_5DecoderLayer(text_cfg, lid)
            sub_sd = {}
            for k, ten in raw_cpu.items():
                rel = k[len(prefix) :]
                dt = torch.float32 if ("A_log" in k or "dt_bias" in k) else torch.float16
                if k == prefix + "input_layernorm.weight":
                    sub_sd[rel] = wn_chk.to(device=dev, dtype=torch.float16)
                elif k in in_q + in_r:
                    sub_sd[rel] = (ten.to(torch.float32) * s_chk.unsqueeze(0)).to(device=dev, dtype=torch.float16)
                else:
                    sub_sd[rel] = ten.to(device=dev, dtype=dt)
            dl_sq.load_state_dict(sub_sd, strict=True, assign=True)
            dl_sq.eval()
            Y_val_sq = run_layer_output_only(dl_sq, b_type, H_val, text_cfg, rotary, dev)
            sq_prequant_rel_l2 = float(torch.norm(Y_val_ref.float() - Y_val_sq.float()) / torch.norm(Y_val_ref.float()))
            _free_ref_layer(dl_sq)
            del dl_sq, sub_sd, Y_val_sq, s_chk, wn_chk
            torch.cuda.empty_cache()
            print(f"  [Pre-quant SmoothQuant exactness on {layer_key}] val_rel_l2 = {sq_prequant_rel_l2:.6f}")

            for m_name in methods:
                t0 = time.perf_counter()
                unit_dict, c_meta = compress_single_layer_calibrated(
                    lid=lid, b_type=b_type, raw_cpu=raw_cpu, acts_train=acts_train, method=m_name, dev=dev, damp=damp
                )
                comp_s = time.perf_counter() - t0

                # Evaluar salida real de la capa completa con motores CUDA v3 (load_layer_v3_to_gpu)
                with torch.device("meta"):
                    dl_v3 = Qwen3_5DecoderLayer(text_cfg, lid)
                load_layer_v3_to_gpu(dl_v3, unit_dict, dev, fuse_ops=True)
                dl_v3.eval()
                Y_train_q = run_layer_output_only(dl_v3, b_type, H_train, text_cfg, rotary, dev)
                Y_val_q = run_layer_output_only(dl_v3, b_type, H_val, text_cfg, rotary, dev)

                train_rel_l2 = float(torch.norm(Y_train_ref.float() - Y_train_q.float()) / torch.norm(Y_train_ref.float()))
                val_rel_l2 = float(torch.norm(Y_val_ref.float() - Y_val_q.float()) / torch.norm(Y_val_ref.float()))
                val_cos = float(F.cosine_similarity(Y_val_ref.float().flatten(), Y_val_q.float().flatten(), dim=0).item())
                total_bytes = sum(v["total_bytes"] for v in unit_dict.values())

                _release_layer_v3_vram(dl_v3)
                del dl_v3, Y_train_q, Y_val_q, unit_dict
                torch.cuda.empty_cache()

                row = {
                    "method": m_name,
                    "train_layer_rel_l2": round(train_rel_l2, 6),
                    "val_layer_rel_l2": round(val_rel_l2, 6),
                    "val_layer_cos": round(val_cos, 6),
                    "layer_bytes": total_bytes,
                    "compress_s": round(comp_s, 2),
                    "meta": c_meta,
                }
                layer_rows.append(row)
                print(
                    f"  {m_name:28s} | val_rel_l2={val_rel_l2:.5f} | train_rel_l2={train_rel_l2:.5f} | "
                    f"val_cos={val_cos:.6f} | bytes={total_bytes} | time={comp_s:.2f}s"
                )

            # Calcular mejora relativa vs A_v3_zeroshot
            base_val = layer_rows[0]["val_layer_rel_l2"]
            for r in layer_rows:
                r["val_err_reduction_pct"] = round((1.0 - r["val_layer_rel_l2"] / base_val) * 100.0, 2)
                r["val_mse_gain_x"] = round((base_val / max(r["val_layer_rel_l2"], 1e-12)) ** 2, 3)

            results["layers"][layer_key] = {
                "prequant_smooth_val_rel_l2": round(sq_prequant_rel_l2, 6),
                "ablation": layer_rows,
            }

        # Avanzar estados ocultos de referencia a la siguiente capa
        H_train = Y_train_ref
        H_val = Y_val_ref
        del raw_cpu, acts_train, acts_val
        gc.collect()

    results["peak_vram"] = vram_snapshot()
    out_path = os.path.join(WORKSPACE_DIR, "artifacts", "qwen35_v4_cal_ablation.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("\nSaved ablation table:", out_path)
    return results


# =============================================================================
# 8. Accion 2: Compresion completa de 32 capas con el metodo ganador (0 bytes extra)
# =============================================================================


def compress_qwen35_v4_cal(
    out_dir: str,
    method: str,
    damp: float = 0.01,
    propagate_mode: str = "quant",
) -> dict:
    """
    Comprime las 32 capas de Qwen/Qwen3.5-4B en formato VIDA v3 exacto (0 bytes extra)
    usando calibracion streaming capa-por-capa (<= 730 MiB VRAM).
    propagate_mode:
      - 'quant': propaga las activaciones a traves de las capas YA cuantizadas (secuencial GPTQ real).
      - 'bf16' : propaga activaciones a traves de las capas FP16 de referencia.
    """
    from transformers import AutoTokenizer, Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5DecoderLayer,
        Qwen3_5TextRotaryEmbedding,
    )

    guard = init_guarded_cuda(free_threshold_mib=999999, verbose=True)
    dev = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats(dev)
    os.makedirs(out_dir, exist_ok=True)

    snapshot_dir, cfg, idx = _load_qwen35_index_and_config()
    text_cfg = Qwen3_5TextConfig(**cfg["text_config"])
    text_cfg._attn_implementation = "sdpa"
    n_layers = text_cfg.num_hidden_layers
    wm = idx["weight_map"]
    handles = {fn: safe_open(os.path.join(snapshot_dir, fn), framework="pt", device="cpu") for fn in set(wm.values())}
    tok = AutoTokenizer.from_pretrained(snapshot_dir, local_files_only=True)
    rotary = Qwen3_5TextRotaryEmbedding(text_cfg).to(dev)

    # Usar los 64 pasajes limpios completos (4096 tokens, 0 leakage) para la calibracion final!
    all_ids, _, corpus_meta = build_calibration_batches(tok, seq_len=64, n_train=64, n_val=0)
    print(f"[V4 Cal Compress] method={method} | propagate={propagate_mode} | tokens={corpus_meta['train_tokens']}")

    # Contabilidad exacta de embed_and_norm_int4.pt (identica a vida_v3)
    emb_int4_src = os.path.join(WORKSPACE_DIR, "compressed_qwen35_4b", "vida", "embed_and_norm_int4.pt")
    assert os.path.exists(emb_int4_src), "Falta embed_and_norm_int4.pt"
    emb_dict = torch.load(emb_int4_src, map_location="cpu", weights_only=False)
    emb_mod = emb_dict["model.language_model.embed_tokens.weight"]
    norm_mod = emb_dict["model.language_model.norm.weight"]
    emb_params = emb_mod["M_orig"] * emb_mod["K_orig"] + norm_mod["tensor"].numel()
    emb_bytes = emb_mod["total_bytes"] + norm_mod["total_bytes"]

    # Hidden states iniciales: si propagate_mode == 'quant', partir de embed INT4 real del runtime v3
    if propagate_mode == "quant":
        H_cur = int4_dequant_rows(emb_mod, all_ids, out_dtype=torch.float16).contiguous()
    else:
        emb_w_cpu = handles[wm["model.language_model.embed_tokens.weight"]].get_tensor("model.language_model.embed_tokens.weight")
        H_cur = F.embedding(all_ids, emb_w_cpu).to(torch.float16).contiguous()
        del emb_w_cpu
    del emb_dict, emb_mod, norm_mod
    gc.collect()

    accounting = {
        "mode": f"vida_v4_cal_{method}",
        "calibration_method": method,
        "propagate_mode": propagate_mode,
        "damp": damp,
        "calibration_corpus": corpus_meta,
        "lora_rank": 0,
        "global_tables_bytes": 112,
        "embed_int4_bytes": emb_bytes,
        "layers_params": 0,
        "layers_compressed_bytes": 0,
        "layers_codes_bytes": 0,
        "layers_sel_bytes": 0,
        "layers_scales_bytes": 0,
        "layers_lora_bytes": 0,
        "layers_non_quant_bytes": 0,
        "peak_rss_mib": 0.0,
        "layer_rel_l2_vs_ref": [],
    }
    proc = psutil.Process()
    t0 = time.perf_counter()

    for lid in range(n_layers):
        t_l = time.perf_counter()
        b_type = text_cfg.layer_types[lid]

        # 1. Cargar capa FP16 de referencia y capturar las 4 activaciones sobre H_cur
        layer_ref, raw_cpu = load_ref_layer_to_gpu(text_cfg, lid, wm, handles, dev)
        H_ref_out, acts_cur = run_layer_and_capture_acts(layer_ref, b_type, H_cur, text_cfg, rotary, dev)
        _free_ref_layer(layer_ref)
        del layer_ref
        torch.cuda.empty_cache()

        # 2. Comprimir capa lid con el metodo calibrado ganador
        unit_dict, c_meta = compress_single_layer_calibrated(
            lid=lid, b_type=b_type, raw_cpu=raw_cpu, acts_train=acts_cur, method=method, dev=dev, damp=damp
        )
        del acts_cur

        # Contabilidad de bytes y parametros
        for key, ten in raw_cpu.items():
            accounting["layers_params"] += int(ten.numel())
        for key, item in unit_dict.items():
            accounting["layers_compressed_bytes"] += item["total_bytes"]
            if item["format"] == "vida_e2b":
                accounting["layers_codes_bytes"] += item["codes_bytes"]
                accounting["layers_sel_bytes"] += item["sel_bytes"]
                accounting["layers_scales_bytes"] += item["scales_bytes"]
                accounting["layers_lora_bytes"] += item["lora_bytes"]
            else:
                accounting["layers_non_quant_bytes"] += item["total_bytes"]

        # 3. Guardar layer_{lid:02d}.pt
        torch.save(unit_dict, os.path.join(out_dir, f"layer_{lid:02d}.pt"))

        # 4. Propagar H_cur (cuantizado o ref) y medir error real de esta capa
        if propagate_mode == "quant":
            with torch.device("meta"):
                dl_q = Qwen3_5DecoderLayer(text_cfg, lid)
            load_layer_v3_to_gpu(dl_q, unit_dict, dev, fuse_ops=True)
            dl_q.eval()
            H_q_out = run_layer_output_only(dl_q, b_type, H_cur, text_cfg, rotary, dev)
            rel_l2 = float(torch.norm(H_ref_out.float() - H_q_out.float()) / torch.norm(H_ref_out.float()))
            accounting["layer_rel_l2_vs_ref"].append(round(rel_l2, 6))
            _release_layer_v3_vram(dl_q)
            del dl_q, H_ref_out
            H_cur = H_q_out
        else:
            H_cur = H_ref_out

        del unit_dict, raw_cpu
        gc.collect()
        torch.cuda.empty_cache()

        rss = proc.memory_info().rss / (1024 * 1024)
        if rss > accounting["peak_rss_mib"]:
            accounting["peak_rss_mib"] = round(rss, 1)

        vs = vram_snapshot()
        err_str = f" | layer_rel_l2={accounting['layer_rel_l2_vs_ref'][-1]:.5f}" if accounting["layer_rel_l2_vs_ref"] else ""
        print(
            f"[V4 Cal] Layer {lid:02d}/31 ({b_type[:6]}) lista ({time.perf_counter()-t_l:.2f}s){err_str} | "
            f"VRAM max={vs['torch_max_allocated_mib']} MiB | free={vs['nvidia_smi_free_mib']} MiB",
            flush=True,
        )

    handles.clear()
    total_text_params = accounting["layers_params"] + emb_params
    total_text_bytes = accounting["layers_compressed_bytes"] + emb_bytes + accounting["global_tables_bytes"]
    accounting["total_text_params"] = total_text_params
    accounting["total_text_bytes"] = total_text_bytes
    accounting["total_text_gib"] = round(total_text_bytes / (1024 ** 3), 4)
    accounting["total_text_bpw"] = round((total_text_bytes * 8.0) / total_text_params, 4)
    accounting["layers_only_bpw"] = round((accounting["layers_compressed_bytes"] * 8.0) / accounting["layers_params"], 4)
    accounting["elapsed_s"] = round(time.perf_counter() - t0, 2)
    accounting["guard"] = guard
    accounting["vram_after"] = vram_snapshot()

    # Verificar estrictamente 0 bytes extra vs vida_v3 (1774961776 B <= 1775003680 B)
    assert total_text_bytes <= 1774961776, f"Extra VRAM bytes detectados: {total_text_bytes} > 1774961776"

    man_p = os.path.join(out_dir, "manifest.json")
    with open(man_p, "w", encoding="utf-8") as f:
        json.dump(accounting, f, indent=2)
    print("Saved:", man_p)
    return accounting


# =============================================================================
# 9. Accion 3: Verificacion de paridad CUDA v3 y evaluacion completa 32 capas
# =============================================================================


def verify_and_eval_v4_cal(cal_dir: str) -> dict:
    parity = verify_v3_parity(cal_dir)
    par_path = os.path.join(WORKSPACE_DIR, "artifacts", "qwen35_v4_cal_parity.json")
    with open(par_path, "w", encoding="utf-8") as f:
        json.dump(parity, f, indent=2)
    print("Saved parity:", par_path)

    eval_res = evaluate_qwen35_v3(cal_dir, prompts=BENCH_PROMPTS, max_new_tokens=32, force_streaming=True)
    eval_res["v4_cal_dir"] = cal_dir
    eval_res["parity_summary"] = parity
    ev_path = os.path.join(WORKSPACE_DIR, "artifacts", "qwen35_v4_cal_eval.json")
    with open(ev_path, "w", encoding="utf-8") as f:
        json.dump(eval_res, f, indent=2)
    print("Saved eval:", ev_path)
    print(json.dumps(eval_res, indent=2))
    return eval_res


def ablate_gptq_reg() -> dict:
    """
    Ablacion quirurgica de regularizacion GPTQ en L0 + L3:
      Compara dampening (0.01, 0.05, 0.15, 0.30, 0.50), Block-256 GPTQ (sin overfitting inter-bloque),
      y combinacion con SmoothQuant (s_max=8), midiendo error rel_l2 en val held-out por proyeccion y capa completa.
    """
    from transformers import AutoTokenizer, Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5DecoderLayer,
        Qwen3_5TextRotaryEmbedding,
    )

    guard = init_guarded_cuda(free_threshold_mib=999999, verbose=True)
    dev = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats(dev)

    snapshot_dir, cfg, idx = _load_qwen35_index_and_config()
    text_cfg = Qwen3_5TextConfig(**cfg["text_config"])
    text_cfg._attn_implementation = "sdpa"
    wm = idx["weight_map"]
    handles = {fn: safe_open(os.path.join(snapshot_dir, fn), framework="pt", device="cpu") for fn in set(wm.values())}
    tok = AutoTokenizer.from_pretrained(snapshot_dir, local_files_only=True)
    rotary = Qwen3_5TextRotaryEmbedding(text_cfg).to(dev)

    train_ids, val_ids, corpus_meta = build_calibration_batches(tok, seq_len=64, n_train=56, n_val=8)
    emb_w_cpu = handles[wm["model.language_model.embed_tokens.weight"]].get_tensor("model.language_model.embed_tokens.weight")
    H_train = F.embedding(train_ids, emb_w_cpu).to(torch.float16).contiguous()
    H_val = F.embedding(val_ids, emb_w_cpu).to(torch.float16).contiguous()
    del emb_w_cpu
    gc.collect()

    configs = [
        ("A_v3_zeroshot", 0.01),
        ("C2_smooth_all_hrot_wls", 0.01),
        ("D4_blk256_gptq", 0.01),
        ("D4_blk256_gptq", 0.05),
        ("D5_smooth_norm_blk256_gptq", 0.05),
        ("D6_smooth_all_blk256_gptq", 0.05),
        ("D1_rotated_gptq", 0.05),
        ("D1_rotated_gptq", 0.15),
        ("D1_rotated_gptq", 0.35),
        ("D2_smooth_norm_rotated_gptq", 0.15),
        ("D3_smooth_all_rotated_gptq", 0.15),
        ("D2_smooth_norm_rotated_gptq", 0.35),
    ]

    reg_results = {"guard": guard, "corpus": corpus_meta, "layers": {}}

    for lid in range(4):
        b_type = text_cfg.layer_types[lid]
        layer_ref, raw_cpu = load_ref_layer_to_gpu(text_cfg, lid, wm, handles, dev)
        if lid in (0, 3):
            Y_train_ref, acts_train = run_layer_and_capture_acts(layer_ref, b_type, H_train, text_cfg, rotary, dev)
            Y_val_ref, acts_val = run_layer_and_capture_acts(layer_ref, b_type, H_val, text_cfg, rotary, dev)
        else:
            Y_train_ref = run_layer_output_only(layer_ref, b_type, H_train, text_cfg, rotary, dev)
            Y_val_ref = run_layer_output_only(layer_ref, b_type, H_val, text_cfg, rotary, dev)
            acts_train, acts_val = None, None
        _free_ref_layer(layer_ref)
        del layer_ref
        torch.cuda.empty_cache()

        if lid in (0, 3):
            layer_key = f"layer_{lid:02d}_{b_type}"
            print(f"\n=== GPTQ Regularization Sweep {layer_key} ===", flush=True)
            rows = []
            for m_name, d_val in configs:
                tag = f"{m_name}_d{d_val}" if "gptq" in m_name else m_name
                t0 = time.perf_counter()
                unit_dict, c_meta = compress_single_layer_calibrated(
                    lid=lid, b_type=b_type, raw_cpu=raw_cpu, acts_train=acts_train, method=m_name, dev=dev, damp=d_val
                )
                comp_s = time.perf_counter() - t0

                with torch.device("meta"):
                    dl_v3 = Qwen3_5DecoderLayer(text_cfg, lid)
                load_layer_v3_to_gpu(dl_v3, unit_dict, dev, fuse_ops=True)
                dl_v3.eval()
                Y_train_q = run_layer_output_only(dl_v3, b_type, H_train, text_cfg, rotary, dev)
                Y_val_q = run_layer_output_only(dl_v3, b_type, H_val, text_cfg, rotary, dev)

                train_rel_l2 = float(torch.norm(Y_train_ref.float() - Y_train_q.float()) / torch.norm(Y_train_ref.float()))
                val_rel_l2 = float(torch.norm(Y_val_ref.float() - Y_val_q.float()) / torch.norm(Y_val_ref.float()))
                val_cos = float(F.cosine_similarity(Y_val_ref.float().flatten(), Y_val_q.float().flatten(), dim=0).item())
                _release_layer_v3_vram(dl_v3)
                del dl_v3, Y_train_q, Y_val_q, unit_dict
                torch.cuda.empty_cache()

                rows.append({
                    "tag": tag,
                    "method": m_name,
                    "damp": d_val,
                    "train_layer_rel_l2": round(train_rel_l2, 6),
                    "val_layer_rel_l2": round(val_rel_l2, 6),
                    "val_layer_cos": round(val_cos, 6),
                    "compress_s": round(comp_s, 2),
                })
                print(
                    f"  {tag:36s} | val_rel_l2={val_rel_l2:.5f} | train_rel_l2={train_rel_l2:.5f} | "
                    f"val_cos={val_cos:.6f} | time={comp_s:.2f}s",
                    flush=True,
                )

            base_val = rows[0]["val_layer_rel_l2"]
            for r in rows:
                r["val_err_reduction_pct"] = round((1.0 - r["val_layer_rel_l2"] / base_val) * 100.0, 2)
                r["val_mse_gain_x"] = round((base_val / max(r["val_layer_rel_l2"], 1e-12)) ** 2, 3)
            reg_results["layers"][layer_key] = rows

        H_train = Y_train_ref
        H_val = Y_val_ref
        del raw_cpu, acts_train, acts_val
        gc.collect()

    reg_results["peak_vram"] = vram_snapshot()
    # Fusionar en artifacts/qwen35_v4_cal_ablation.json para mantener un unico expediente completo
    ab_path = os.path.join(WORKSPACE_DIR, "artifacts", "qwen35_v4_cal_ablation.json")
    if os.path.exists(ab_path):
        with open(ab_path, "r", encoding="utf-8") as f:
            prev = json.load(f)
    else:
        prev = {}
    prev["gptq_regularization_sweep"] = reg_results
    with open(ab_path, "w", encoding="utf-8") as f:
        json.dump(prev, f, indent=2)
    print("\nUpdated ablation artifact:", ab_path, flush=True)
    return reg_results


def main():
    parser = argparse.ArgumentParser(description="VIDA-Turing v0.4 Paso 1: Calibracion activation-aware (0 bytes extra)")
    parser.add_argument("action", choices=["ablate-l0-l3", "ablate-gptq-reg", "compress-qwen35", "verify-and-eval"])
    parser.add_argument("--out-dir", default=os.path.join(WORKSPACE_DIR, "compressed_qwen35_4b", "vida_v4_cal"))
    parser.add_argument("--method", default="D1_rotated_gptq")
    parser.add_argument("--damp", type=float, default=0.50)
    parser.add_argument("--propagate-mode", choices=["quant", "bf16"], default="quant")
    args = parser.parse_args()

    if args.action == "ablate-l0-l3":
        ablate_l0_l3(damp=args.damp)
    elif args.action == "ablate-gptq-reg":
        ablate_gptq_reg()
    elif args.action == "compress-qwen35":
        compress_qwen35_v4_cal(args.out_dir, method=args.method, damp=args.damp, propagate_mode=args.propagate_mode)
    elif args.action == "verify-and-eval":
        verify_and_eval_v4_cal(args.out_dir)


if __name__ == "__main__":
    main()
