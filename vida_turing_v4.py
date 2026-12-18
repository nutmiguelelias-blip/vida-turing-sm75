"""
vida_turing_v4.py - Motor VIDA-Turing v0.4 + ANTIVIDA regresivo con Hessiano real (N >> K)
sobre E2b + FWHT_256 a 0 bytes extra (100% compatible bit a bit con vida_turing_v3_sm75.cubin).

Subcomandos CLI:
  - phase1-layers   : Contraste controlado en las 7 capas reales (L0, L3, L31) de Qwen/Qwen3.5-4B
                      con activaciones reales BF16 (cal_train=3072, cal_val=1024, layer_test=1024 tokens):
                        1) v3_zeroshot      (E2b + FWHT_256 sin activaciones)
                        2) aw_e2b           (E2b + FWHT_256 ponderado por diag(H_rot), no regresivo)
                        3) antivida_b256    (E2b + FWHT_256 + Cholesky 256x256 por bloque, N/256 >= 12x)
                        4) antivida_full    (E2b + FWHT_256 + Cholesky KxK completo por bloques 256)
  - build-ref-testb : Calcula y guarda artifacts/qwen35_ref_heldout12.pt (referencia exacta BF16 en 12 prompts nuevos).
  - compress-v4     : Compresion secuencial de las 32 capas de Qwen/Qwen3.5-4B con propagacion de activaciones
                      reales (N=4096 tokens) hacia compressed_qwen35_4b/vida_v4/ (0 bytes extra vs vida_v3).
  - eval-compare    : Verifica paridad sm_75 y evalua vida_v3 vs vida_v4 lado a lado en GTX 1650 sobre
                      TEST-A (4 prompts / 93 tokens) y TEST-B (12 prompts nuevos) + velocidad residente tok/s.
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
from vida_turing_v2 import (
    FastQwen35RMSNorm,
    int4_dequant_gpu,
    int4_dequant_rows,
)
from vida_turing_v3 import (
    _e2b_quant_core_gpu,
    evaluate_qwen35_v3,
    fwht_256_tensor_gpu,
    get_e2b_tables_gpu,
    get_h256_gpu,
    load_layer_v3_to_gpu,
    verify_v3_parity,
    vida_e2b_compress_matrix_gpu,
    vida_e2b_dequant_rot_gpu,
    _release_layer_v3_vram,
)


# =============================================================================
# 1. Corpus disjuntos verificados: CAL (4096 tok + 1024 layer_test), TEST-A y TEST-B
# =============================================================================

TEST_A_PROMPTS = [
    "Explain briefly why Turing sm_75 supports INT8 dp4a and FP16 but lacks native BF16 tensor cores.",
    "En ingenieria de sistemas GPU, la diferencia entre ancho de banda de memoria y capacidad de computo consiste en",
    "Write a concise Python function using PyTorch to compute cosine similarity between two tensors:",
    "The capital of France is Paris, and the main physical bottleneck when streaming 4B LLM weights over PCIe Gen3 is",
]

TEST_B_PROMPTS = [
    "Derive the Euler-Lagrange equation for a simple harmonic oscillator with mass m and spring constant k, explaining each term clearly.",
    "En termodinamica estadistica, la relacion entre la entropia de Boltzmann y el numero de microestados accesibles implica que un proceso irreversible",
    "Implement an iterative binary search in Rust that returns Option<usize> for a sorted slice &[i64], handling empty slices and overflow safely:",
    "When designing a PostgreSQL B-tree index for a multi-tenant orders table filtered by tenant_id and sorted by created_at DESC, the optimal column order is",
    "Explica de manera rigurosa como funciona el protocolo de consenso Raft cuando el nodo lider pierde conectividad de red durante una particion asimetrica.",
    "In digital signal processing, applying a Hann window before computing a discrete Fourier transform reduces spectral leakage at the expense of",
    "Summarize the biochemical role of mitochondrial ATP synthase and explain how the proton electrochemical gradient across the inner membrane drives rotation.",
    "Escribe una consulta SQL con funciones de ventana (ROW_NUMBER y SUM OVER) para obtener los tres clientes con mayor facturacion mensual acumulada:",
    "Compare Runge-Kutta fourth-order integration against symplectic Verlet integration for long-horizon orbital mechanics simulations conserving energy.",
    "En derecho constitucional comparado, el principio de proporcionalidad suele estructurarse en tres subprincipios sucesivos que evaluan idoneidad,",
    "Give a step-by-step diagnosis checklist when a Linux TCP server enters SYN backlog saturation under burst traffic while CPU usage remains low.",
    "Demonstrate by mathematical induction that the sum of the first n odd positive integers equals n squared for every integer n >= 1.",
]

# Base multi-dominio completamente disjunta para construir secuencias de 128 tokens reales
_RAW_CAL_BLOCKS = [
    # 1. Compiladores y grafos SSA
    """Static single assignment form restructures intermediate compiler representations so that every virtual register is defined exactly once. At control-flow merge blocks, phi nodes select incoming values according to predecessor edges. Dominance frontiers determine minimal placement before register allocation colors interference graphs via iterated coalescing and spill cost heuristics on superscalar pipelines. Loop-invariant code motion hoists pure expressions outside preheaders whenever memory aliasing proofs confirm non-overlapping pointer provenance across iterations. Scalar evolution further normalizes induction variables to enable vectorization with masked remainder epilogues and prefetch distance tuning.""",
    # 2. Hidrologia y cuencas
    """La dinamica hidrologica de una cuenca montanosa depende de la infiltracion en suelos volcanicos, la interceptacion foliar del bosque nuboso y la pendiente media del cauce principal. Durante tormentas convectivas intensas, la escorrentia superficial responde con un hidrograma unitario cuyo pico se retrasa segun la rugosidad hidraulica de Manning y el almacenamiento temporal en llanuras aluviales. El balance anual integra precipitacion pluvial, evapotranspiracion potencial estimada mediante radiacion neta, recarga de acuiferos fracturados y caudal base medido en estaciones de aforo con vertederos triangulares calibrados.""",
    # 3. Codigo C estructuras lock-free y ring buffers
    """typedef struct { uint64_t head; uint64_t tail; uint32_t mask; void **slots; } ring_queue_t;
static inline int rq_try_push(ring_queue_t *q, void *item) {
    uint64_t h = __atomic_load_n(&q->head, __ATOMIC_RELAXED);
    uint64_t t = __atomic_load_n(&q->tail, __ATOMIC_ACQUIRE);
    if ((h - t) > q->mask) { return 0; }
    q->slots[h & q->mask] = item;
    __atomic_store_n(&q->head, h + 1, __ATOMIC_RELEASE);
    return 1;
}
static inline void *rq_try_pop(ring_queue_t *q) {
    uint64_t t = __atomic_load_n(&q->tail, __ATOMIC_RELAXED);
    uint64_t h = __atomic_load_n(&q->head, __ATOMIC_ACQUIRE);
    if (t == h) { return NULL; }
    void *val = q->slots[t & q->mask];
    __atomic_store_n(&q->tail, t + 1, __ATOMIC_RELEASE);
    return val;
}""",
    # 4. Algebra lineal numerica y subespacios de Krylov
    """Krylov subspace solvers approximate solutions to large sparse linear systems without factoring the matrix explicitly. Conjugate gradients require symmetry and positive definiteness, maintaining three-term recurrences that orthogonalize residuals in the energy inner product. For nonsymmetric operators, generalized minimal residual methods apply Arnoldi iterations with Givens rotations on upper Hessenberg projections, restarting periodically to bound orthogonalization memory. Incomplete LU or algebraic multigrid preconditioners cluster eigenvalues away from the origin so convergence depends on the square root of the preconditioned condition number.""",
    # 5. Fisiologia vegetal y fotosintesis C4
    """Las plantas con metabolismo fotosintetico de via C4 concentran dioxido de carbono alrededor de la enzima rubisco mediante una anatomia foliar en corona denominada estructura de Kranz. En las celulas del mesofilo, la fosfoenolpiruvato carboxilasa fija bicarbonato formando oxalacetato y malato sin afinidad competitiva por el oxigeno molecular. Posteriormente, el malato se transporta hacia la vaina vascular donde se descarboxila liberando concentraciones internas elevadas de carbono inorganico, suprimiendo casi por completo la fotorrespiracion bajo climas aridos y temperaturas foliares altas.""",
    # 6. Python algoritmos de grafos y flujo maximo
    """from collections import deque

def edmonds_karp_max_flow(capacity: list[list[int]], source: int, sink: int) -> int:
    n = len(capacity)
    residual = [row[:] for row in capacity]
    total_flow = 0
    while True:
        parent = [-1] * n
        parent[source] = source
        queue = deque([(source, 10**18)])
        bottleneck = 0
        while queue:
            u, flow = queue.popleft()
            for v in range(n):
                if parent[v] == -1 and residual[u][v] > 0:
                    parent[v] = u
                    next_flow = min(flow, residual[u][v])
                    if v == sink:
                        bottleneck = next_flow
                        queue.clear()
                        break
                    queue.append((v, next_flow))
        if bottleneck == 0:
            break
        total_flow += bottleneck
        cur = sink
        while cur != source:
            prev = parent[cur]
            residual[prev][cur] -= bottleneck
            residual[cur][prev] += bottleneck
            cur = prev
    return total_flow""",
    # 7. Optica instrumental y telescopios reflectores
    """Achromatic refractors suffer from residual secondary spectrum and gravitational lens sag at large apertures, motivating catadioptric and segmented reflector architectures. Ritchey-Chretien telescopes pair hyperbolic primary and secondary mirrors to eliminate both spherical aberration and off-axis coma across wide focal planes, leaving astigmatism and field curvature for corrective fused-silica doublets. Adaptive optics wavefront sensors sample atmospheric Kolmogorov turbulence using Shack-Hartmann lenslet arrays, driving deformable piezo actuators at kilohertz rates to restore diffraction-limited Airy disk resolution.""",
    # 8. Historia economica y contabilidad por partida doble
    """La difusion de la contabilidad por partida doble en las ciudades mercantiles mediterraneas del siglo quince transformo la administracion de sociedades navieras y bancos de cambio. Cada asiento registraba simultaneamente un cargo en el libro diario y un abono equivalente en el libro mayor, permitiendo conciliar inventarios de especias, letras de cambio en distintas monedas y participaciones de socios comanditarios. Esta trazabilidad aritmetica facilito separar el patrimonio domestico del capital comercial en giro y auditar perdidas por naufragio o mora cambiaria.""",
    # 9. Quimica de baterias de estado solido
    """Solid-state lithium batteries replace flammable carbonate electrolytes with inorganic ceramic or argyrodite sulfide superionic conductors. Interfacial chemo-mechanical stability remains challenging because volume expansion during stripping and plating nucleates lithium filaments along grain boundaries when current density exceeds the critical threshold. Thin protective interlayers of lithium niobium oxide buffer space-charge depletion against high-voltage layered cathode particles, reducing interfacial impedance growth across hundreds of charge-discharge cycles under moderate stack pressure.""",
    # 10. TypeScript parser recursivo de expresiones aritmeticas
    """interface ExprNode { kind: 'num' | 'bin'; value?: number; op?: string; left?: ExprNode; right?: ExprNode; }
export function parseAdditive(tokens: string[], pos: { i: number }): ExprNode {
    let node = parseMultiplicative(tokens, pos);
    while (pos.i < tokens.length && (tokens[pos.i] === '+' || tokens[pos.i] === '-')) {
        const op = tokens[pos.i++];
        const rhs = parseMultiplicative(tokens, pos);
        node = { kind: 'bin', op, left: node, right: rhs };
    }
    return node;
}
function parseMultiplicative(tokens: string[], pos: { i: number }): ExprNode {
    let node: ExprNode = { kind: 'num', value: Number(tokens[pos.i++]) };
    while (pos.i < tokens.length && (tokens[pos.i] === '*' || tokens[pos.i] === '/')) {
        const op = tokens[pos.i++];
        const rhs: ExprNode = { kind: 'num', value: Number(tokens[pos.i++]) };
        node = { kind: 'bin', op, left: node, right: rhs };
    }
    return node;
}""",
    # 11. Acustica arquitectonica y tiempos de reverberacion
    """El diseno acustico de una sala sinfonica equilibra claridad temprana para pasajes de cuerdas rapidas con envolvimiento espacial proveniente de reflexiones laterales difusas. La formula de Sabine relaciona el tiempo de reverberacion de sesenta decibelios con el volumen libre del recinto dividido entre el area equivalente de absorcion de butacas, paneles porosos de madera perforada y publico asistente. Los difusores cuadraticos basados en residuos numericos dispersan frentes de onda incidentes de forma uniforme evitando ecos flotantes entre muros paralelos.""",
    # 12. Teoria de codigos correctores Reed-Solomon
    """Reed-Solomon block codes view message payloads as polynomials over finite Galois fields GF(2^m) evaluated at distinct nonzero field elements. Because any degree k-1 polynomial is uniquely determined by k evaluations, appending 2t parity symbols achieves minimum Hamming distance 2t+1 and corrects up to t arbitrary symbol bursts. Syndrome calculation followed by the Berlekamp-Massey recursion locates error positions via Chien search, while Forney's derivative formula recovers exact error magnitudes in hardware storage controllers and deep-space telemetry links.""",
    # 13. Geologia estructural y zonas de subduccion
    """En los margenes convergentes donde una placa oceanica densa subduce bajo corteza continental, el aumento progresivo de presion y temperatura deshidrata minerales hidratados como serpentinita y clorita. Los fluidos liberados ascienden hacia la cuna del manto superior reduciendo su punto de fusion solidus y generando magmas calcoalcalinos ricos en silice y volatiles. Mientras tanto, el prisma de acrecion frontal acumula sedimentos marinos plegados mediante cabalgamientos imbricados que registran ciclos de deformacion sismica e intersismica.""",
    # 14. Sistemas operativos: planificacion y memoria virtual
    """Modern operating system kernels translate virtual addresses through multi-level page tables cached inside translation lookaside buffers tagged with address-space identifiers to avoid flushes across context switches. Copy-on-write fork semantics share physical frames read-only until a write page fault allocates a private page and updates page-table permissions atomically. Meanwhile, proportional-share CPU schedulers track per-thread virtual runtime in red-black trees or EEVDF deadlines so interactive tasks wake with low latency without starving batch compilation workloads.""",
    # 15. Estadistica bayesiana y muestreo Hamiltoniano
    """Hamiltonian Monte Carlo augments target parameter vectors with auxiliary Gaussian momentum variables to explore high-dimensional posterior distributions along level sets of total energy. Symplectic leapfrog integrators preserve phase-space volume while following log-posterior gradients, suppressing the random-walk diffusive behavior that cripples isotropic Metropolis proposals in correlated funnels. No-U-Turn samplers adaptively grow binary trajectories forward and backward in time until momentum inner products indicate orbital reversal, maintaining detailed balance via multinomial slice transitions.""",
    # 16. Ingenieria ferroviaria y cinematica de bogies
    """La estabilidad transversal de un tren sobre via balastada depende de la conicidad equivalente entre la llanta troncoconica de las ruedas caladas en eje rigido y el perfil bombeado del riel de acero. Al desplazarse ligeramente hacia el exterior de una curva, la rueda externa rueda sobre un radio mayor que la interna, generando un par de autocentrado diferencial sin necesidad de diferencial mecanico. Sin embargo, por encima de la velocidad critica de lazo, las fuerzas de fluencia de Kalker acoplan oscilaciones de guinada que requieren amortiguadores antilazo hidraulicos en el bogie.""",
    # 17. Criptografia de curvas elipticas y escalares constantes
    """Elliptic-curve Diffie-Hellman key agreement over prime fields such as Curve25519 represents projective Montgomery X-coordinates as ratios X:Z to eliminate modular inversions inside the scalar ladder loop. Every bit of the clamped secret scalar executes an identical sequence of differential additions and doublings combined with constant-time conditional swaps implemented through bitwise XOR masks. Avoiding secret-dependent branches and table lookups prevents cache-timing side channels during ephemeral TLS handshake establishment.""",
    # 18. Microbiologia del suelo y ciclo del nitrogeno
    """La fijacion biologica del nitrogeno atmosferico es catalizada exclusivamente por procariotas diazotrofos que expresan el complejo enzimatico nitrogenasa con cofactores de hierro y molibdeno. Dado que el oxigeno inactiva irreversiblemente este centro metalico, las bacterias simbioticas del genero Rhizobium inducen nodulos radiculares en leguminosas donde la leghemoglobina regula una presion parcial microaerofila optima. El amonio resultante se incorpora rapidamente en glutamina, enriqueciendo la fertilidad edafica antes de procesos ulteriores de nitrificacion y desnitrificacion.""",
    # 19. Go concurrencia con worker pools y cancelacion por contexto
    """package pipeline

import (
    "context"
    "sync"
)

func ProcessBatch(ctx context.Context, inputs []int, workers int, fn func(int) (int, error)) ([]int, error) {
    out := make([]int, len(inputs))
    jobs := make(chan int, len(inputs))
    for idx := range inputs {
        jobs <- idx
    }
    close(jobs)
    var wg sync.WaitGroup
    var once sync.Once
    var firstErr error
    ctx, cancel := context.WithCancel(ctx)
    defer cancel()
    for w := 0; w < workers; w++ {
        wg.Add(1)
        go func() {
            defer wg.Done()
            for idx := range jobs {
                if ctx.Err() != nil {
                    return
                }
                val, err := fn(inputs[idx])
                if err != nil {
                    once.Do(func() { firstErr = err; cancel() })
                    return
                }
                out[idx] = val
            }
        }()
    }
    wg.Wait()
    return out, firstErr
}""",
    # 20. Metalurgia fisica y diagramas hierro-carbono
    """El tratamiento termico de temple y revenido en aceros hipoeutectoides parte de una austenizacion completa por encima de la temperatura critica A3 para disolver carburos en una red cubica centrada en las caras. Un enfriamiento rapido en aceite o polimero impide la difusion del carbono hacia perlita laminar, forzando una transformacion displaciva sin difusion hacia martensita tetragonal sobresaturada de alta dureza pero comportamiento fragil. El revenido posterior entre trescientos y quinientos grados precipita carburos finos que restauran la tenacidad al impacto Charpy.""",
]


def _word_6grams(texts: list[str]) -> set[tuple[str, ...]]:
    grams: set[tuple[str, ...]] = set()
    for t in texts:
        words = re.findall(r"[a-z0-9_]+", t.lower())
        for i in range(0, max(0, len(words) - 5)):
            grams.add(tuple(words[i : i + 6]))
    return grams


def build_disjoint_token_batches(tok, seq_len: int = 128, n_cal_train: int = 24, n_cal_val: int = 8, n_layer_test: int = 8):
    """
    Construye tensores de tokens reales [1, seq_len] estrictamente disjuntos entre si y contra TEST-A / TEST-B:
      - cal_train : 24 x 128 = 3072 tokens
      - cal_val   :  8 x 128 = 1024 tokens  (total CAL = 32 x 128 = 4096 tokens)
      - layer_test:  8 x 128 = 1024 tokens  (para evaluar MSE_Y real en Fase 1 sin tocar CAL ni TEST-A/B)
    Verifica con assert 0 colisiones de 6-gramas contra TEST_A_PROMPTS y TEST_B_PROMPTS.
    """
    cal_6g = _word_6grams(_RAW_CAL_BLOCKS)
    ta_6g = _word_6grams(TEST_A_PROMPTS)
    tb_6g = _word_6grams(TEST_B_PROMPTS)
    overlap_a = cal_6g & ta_6g
    overlap_b = cal_6g & tb_6g
    overlap_ab = ta_6g & tb_6g
    assert len(overlap_a) == 0, f"Fuga CAL <-> TEST-A: {overlap_a}"
    assert len(overlap_b) == 0, f"Fuga CAL <-> TEST-B: {overlap_b}"
    assert len(overlap_ab) == 0, f"Solapamiento TEST-A <-> TEST-B: {overlap_ab}"

    # Separar bloques fuente sin reutilizar texto entre cal_train/val y layer_test:
    # Bloques 0..15 -> CAL (32 ventanas de 128 tokens = 4096 tokens)
    # Bloques 16..19 -> layer_test (8 ventanas de 128 tokens = 1024 tokens)
    cal_src_text = "\n\n".join(_RAW_CAL_BLOCKS[:16])
    ltest_src_text = "\n\n".join(_RAW_CAL_BLOCKS[16:])
    assert len(_word_6grams([cal_src_text]) & _word_6grams([ltest_src_text])) == 0, "Fuga CAL <-> layer_test"

    cal_ids_all = tok(cal_src_text, return_tensors="pt").input_ids[0]
    lt_ids_all = tok(ltest_src_text, return_tensors="pt").input_ids[0]

    need_cal = (n_cal_train + n_cal_val) * seq_len
    need_lt = n_layer_test * seq_len
    # Si faltan tokens, concatenar combinaciones con separador sin repetir ventanas identicas; verificar longitud
    while cal_ids_all.numel() < need_cal:
        # Permutar parrafos dentro de CAL[:16] de forma determinista
        perm_txt = "\n\n".join(_RAW_CAL_BLOCKS[15::-1])
        cal_ids_all = torch.cat([cal_ids_all, tok(perm_txt, return_tensors="pt").input_ids[0]], dim=0)
    while lt_ids_all.numel() < need_lt:
        perm_lt = "\n\n".join(_RAW_CAL_BLOCKS[19:15:-1])
        lt_ids_all = torch.cat([lt_ids_all, tok(perm_lt, return_tensors="pt").input_ids[0]], dim=0)

    cal_seqs = [cal_ids_all[i * seq_len : (i + 1) * seq_len].unsqueeze(0) for i in range(n_cal_train + n_cal_val)]
    cal_train = cal_seqs[:n_cal_train]
    cal_val = cal_seqs[n_cal_train : n_cal_train + n_cal_val]
    layer_test = [lt_ids_all[i * seq_len : (i + 1) * seq_len].unsqueeze(0) for i in range(n_layer_test)]

    return {
        "cal_train": cal_train,
        "cal_val": cal_val,
        "cal_full": cal_seqs,
        "layer_test": layer_test,
        "n_cal_train_tokens": n_cal_train * seq_len,
        "n_cal_val_tokens": n_cal_val * seq_len,
        "n_cal_full_tokens": (n_cal_train + n_cal_val) * seq_len,
        "n_layer_test_tokens": n_layer_test * seq_len,
    }


# =============================================================================
# 2. Cuantizadores a 0 bytes extra sobre E2b + FWHT_256:
#    (a) AW-E2b (ponderacion diagonal en dominio Hadamard)
#    (b) ANTIVIDA-B256 (Cholesky 256x256 por bloque con seleccion dinamica de tier)
#    (c) ANTIVIDA-Full (Cholesky KxK completo con propagacion lazy-block 256 + s1/tier dinamicos)
# =============================================================================


def _compute_cholesky_upper_from_gram(G_f64: torch.Tensor, n_tokens: int, damp: float = 0.04) -> torch.Tensor:
    """
    Dado G_f64 = X_rot^T @ X_rot (float64, [D, D] o [B, D, D]), calcula H = G/N + damp*mean(diag)*I
    y devuelve U = cholesky(H^-1, upper=True) en float32 tal que U^T @ U = H^-1 con exactitud ~1e-14.
    """
    H = G_f64 / float(max(1, n_tokens))
    if H.ndim == 2:
        D = H.shape[0]
        d_mean = float(torch.diagonal(H).mean().item())
        reg = max(d_mean * damp, 1e-8)
        H = H + torch.eye(D, device=H.device, dtype=torch.float64) * reg
        L_h = torch.linalg.cholesky(H)
        H_inv = torch.cholesky_inverse(L_h)
        # Asegurar simetria exacta antes de cholesky superior
        H_inv = 0.5 * (H_inv + H_inv.t())
        U = torch.linalg.cholesky(H_inv, upper=True)
        return U.to(torch.float32).contiguous()
    else:
        B, D, _ = H.shape
        diag = torch.diagonal(H, dim1=-2, dim2=-1)  # [B, D]
        d_mean = diag.mean(dim=-1, keepdim=True).clamp(min=1e-8)  # [B, 1]
        eye = torch.eye(D, device=H.device, dtype=torch.float64).unsqueeze(0)
        H = H + eye * (d_mean.unsqueeze(-1) * damp)
        L_h = torch.linalg.cholesky(H)
        H_inv = torch.cholesky_inverse(L_h)
        H_inv = 0.5 * (H_inv + H_inv.transpose(-1, -2))
        U = torch.linalg.cholesky(H_inv, upper=True)
        return U.to(torch.float32).contiguous()


def verify_cholesky_schur_identity() -> float:
    """Test algebraico rapido: comprueba que -U[j, j+1:]/U[j,j] iguala solve(H[j+1:,j+1:], H[j+1:,j])."""
    torch.manual_seed(17)
    A = torch.randn((512, 16), dtype=torch.float64) @ torch.randn((16, 16), dtype=torch.float64)
    G = A.t() @ A
    U = _compute_cholesky_upper_from_gram(G, n_tokens=512, damp=0.04).to(torch.float64)
    H = G / 512.0
    H = H + torch.eye(16, dtype=torch.float64) * (float(torch.diagonal(H).mean()) * 0.04)
    max_err = 0.0
    for j in range(15):
        exact = torch.linalg.solve(H[j + 1 :, j + 1 :], H[j + 1 :, j])
        chol_r = -U[j, j + 1 :] / U[j, j]
        err = float(torch.max(torch.abs(exact - chol_r)).item())
        if err > max_err:
            max_err = err
    assert max_err < 1e-5, f"Cholesky Schur mismatch: {max_err}"
    return max_err


def _choose_group_s1_and_ladder_weighted(
    W_blk: torch.Tensor,
    col_weights: torch.Tensor,
    vals: torch.Tensor,
    mids: torch.Tensor,
    lads: torch.Tensor,
    alphas: tuple[float, ...] = (1.03, 1.00, 0.92, 0.84),
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Elige (best_s1 [N_rows], best_lidx [N_rows]) para un bloque [N_rows, 256] minimizando
    el error cuadratico ponderado por col_weights ([1, 256] o [N_rows, 256]).
    """
    N_rows = W_blk.shape[0]
    dev = W_blk.device
    Wt = W_blk.view(N_rows, 16, 16)
    Cw = col_weights.view(-1, 16, 16)  # [1 o N_rows, 16, 16]
    max_abs = Wt.abs().amax(dim=(-2, -1)).clamp(min=1e-8)

    best_sse = torch.full((N_rows,), float("inf"), device=dev, dtype=torch.float32)
    best_s1 = torch.empty((N_rows,), device=dev, dtype=torch.float16)
    best_lidx = torch.zeros((N_rows,), device=dev, dtype=torch.uint8)

    # Procesar en sub-lotes de 2048 filas para mantener VRAM temporal muy baja (~20 MiB)
    step = 2048
    for r0 in range(0, N_rows, step):
        r1 = min(N_rows, r0 + step)
        mc = r1 - r0
        wt_c = Wt[r0:r1]  # [mc, 16, 16]
        cw_c = Cw if Cw.shape[0] == 1 else Cw[r0:r1]
        ma_c = max_abs[r0:r1]

        b_sse = best_sse[r0:r1]
        b_s1 = best_s1[r0:r1]
        b_li = best_lidx[r0:r1]

        for alpha in alphas:
            s1_16 = (ma_c * (alpha / 7.0)).clamp(min=1e-8).to(torch.float16)
            s1_32 = s1_16.to(torch.float32)

            inv_s0 = (1.0 / s1_32.clamp(min=1e-12)).view(mc, 1, 1)
            q0 = torch.bucketize(wt_c * inv_s0, mids)
            w0 = vals[q0] * s1_32.view(mc, 1, 1)
            sse_t0 = (cw_c * (wt_c - w0) ** 2).sum(dim=-1)  # [mc, 16]
            del q0, w0, inv_s0

            for li in range(16):
                r_sub = lads[li, 1:].view(3, 1, 1, 1)
                sc_sub = s1_32.view(1, mc, 1, 1) * r_sub  # [3, mc, 1, 1]
                q_sub = torch.bucketize(wt_c.unsqueeze(0) / sc_sub.clamp(min=1e-12), mids)
                w_sub = vals[q_sub] * sc_sub
                sse_sub = (cw_c.unsqueeze(0) * (wt_c.unsqueeze(0) - w_sub) ** 2).sum(dim=-1)  # [3, mc, 16]
                del q_sub, w_sub, sc_sub

                sse4 = torch.cat([sse_t0.unsqueeze(0), sse_sub], dim=0)  # [4, mc, 16]
                grp_sse = sse4.amin(dim=0).sum(dim=-1)  # [mc]
                better = grp_sse < b_sse
                b_sse = torch.where(better, grp_sse, b_sse)
                b_s1 = torch.where(better, s1_16, b_s1)
                b_li = torch.where(better, torch.full_like(b_li, li), b_li)
                del sse_sub, sse4, grp_sse, better
            del sse_t0, s1_16, s1_32

        best_sse[r0:r1] = b_sse
        best_s1[r0:r1] = b_s1
        best_lidx[r0:r1] = b_li

    return best_s1, best_lidx


def aw_e2b_compress_matrix_gpu(
    W: torch.Tensor,
    diag_h_rot: torch.Tensor,
    alphas: tuple[float, ...] = (1.00, 0.91, 0.83),
) -> dict:
    """
    AW-E2b (0 bytes extra, no regresivo): pondera la eleccion de s1, ladder_idx y tier 2-bit
    por la energia diagonal real en dominio Hadamard diag_h_rot [K].
    """
    M, K = W.shape
    assert K % 256 == 0
    dev = W.device
    n_grp = K // 256
    H256 = get_h256_gpu(dev)
    vals, mids, lads = get_e2b_tables_gpu(dev)
    shifts_sel = torch.arange(0, 32, 2, device=dev, dtype=torch.int64).view(1, 16)

    W_rot = torch.empty((M, K), device=dev, dtype=torch.float32)
    for r0 in range(0, M, 1024):
        r1 = min(M, r0 + 1024)
        W_rot[r0:r1] = torch.matmul(W[r0:r1].to(torch.float32).view(r1 - r0, n_grp, 256), H256).view(r1 - r0, K)

    dw = (diag_h_rot.to(device=dev, dtype=torch.float32) / diag_h_rot.mean().clamp(min=1e-12)).clamp(min=1e-6)

    q_final = torch.empty((M, K), device=dev, dtype=torch.uint8)
    tile_sel_all = torch.empty((M, n_grp), device=dev, dtype=torch.int32)
    scales_s1_all = torch.empty((M, n_grp), device=dev, dtype=torch.float16)
    lidx_all = torch.empty((M, n_grp), device=dev, dtype=torch.uint8)

    for gp in range(n_grp):
        c0, c1 = gp * 256, (gp + 1) * 256
        W_blk = W_rot[:, c0:c1]  # [M, 256]
        cw_blk = dw[c0:c1].view(1, 256)
        b_s1, b_li = _choose_group_s1_and_ladder_weighted(W_blk, cw_blk, vals, mids, lads, alphas=alphas)

        # Seleccionar el mejor tier 2-bit por cada tile 1x16 con pesos cw_blk
        Wt = W_blk.view(M, 16, 16)
        Cw = cw_blk.view(1, 16, 16)
        ratios_4 = lads[b_li.to(torch.int64)]  # [M, 4]
        sc_4 = (b_s1.to(torch.float32).unsqueeze(-1) * ratios_4).t().contiguous()  # [4, M]
        sc_4_exp = sc_4.view(4, M, 1, 1).clamp(min=1e-12)
        q_4 = torch.bucketize(Wt.unsqueeze(0) / sc_4_exp, mids)  # [4, M, 16, 16]
        w_4 = vals[q_4] * sc_4_exp
        sse_4 = (Cw.unsqueeze(0) * (Wt.unsqueeze(0) - w_4) ** 2).sum(dim=-1)  # [4, M, 16]
        tiers = sse_4.argmin(dim=0)  # [M, 16]

        chosen_ratios = torch.gather(ratios_4, 1, tiers)  # [M, 16]
        sc_opt = (b_s1.to(torch.float32).unsqueeze(-1) * chosen_ratios).unsqueeze(-1).clamp(min=1e-12)
        q_opt = torch.bucketize(Wt / sc_opt, mids).view(M, 256).to(torch.uint8)

        q_final[:, c0:c1] = q_opt
        sel64 = torch.sum(tiers << shifts_sel, dim=-1)
        tile_sel_all[:, gp] = torch.where(sel64 >= 0x80000000, sel64 - 0x100000000, sel64).to(torch.int32)
        scales_s1_all[:, gp] = b_s1
        lidx_all[:, gp] = b_li
        del Wt, q_4, w_4, sse_4, tiers, chosen_ratios, sc_opt, q_opt, sel64

    del W_rot
    lflat = lidx_all.reshape(-1)
    if lflat.numel() % 2 == 1:
        lflat = torch.cat([lflat, torch.zeros(1, device=dev, dtype=torch.uint8)])
    lidx_packed = (lflat[0::2] | (lflat[1::2] << 4)).contiguous()
    packed_i32 = pack_int3_gpu(q_final)
    del q_final, lidx_all, lflat

    codes_bytes = packed_i32.numel() * 4
    sel_bytes = tile_sel_all.numel() * 4
    scales_bytes = scales_s1_all.numel() * 2 + lidx_packed.numel()
    total_bytes = codes_bytes + sel_bytes + scales_bytes
    return {
        "format": "vida_e2b",
        "packed_int3": packed_i32,
        "tile_sel": tile_sel_all,
        "scales_s1": scales_s1_all,
        "ladder_idx": lidx_packed,
        "U": None,
        "V": None,
        "M_orig": M,
        "K_orig": K,
        "M_pad": M,
        "K_pad": K,
        "lora_rank": 0,
        "codes_bytes": codes_bytes,
        "sel_bytes": sel_bytes,
        "scales_bytes": scales_bytes,
        "lora_bytes": 0,
        "total_bytes": total_bytes,
        "bpw": (total_bytes * 8.0) / (M * K),
    }


def antivida_e2b_compress_matrix_gpu(
    W: torch.Tensor,
    U_chol: torch.Tensor,
    full_cross_block: bool = True,
    alphas: tuple[float, ...] = (1.03, 1.00, 0.92, 0.84),
) -> dict:
    """
    ANTIVIDA-E2b regresivo (0 bytes extra, 100% compatible con vida_turing_v3_sm75.cubin):
      - W: [M, K] pesos originales (BF16/FP32). Se rotan con H_256 a W_work [M, K].
      - U_chol:
          * Si full_cross_block=True : [K, K] triangular superior tal que U^T @ U = H_rot^-1.
          * Si full_cross_block=False: [K//256, 256, 256] triangular superior por bloque Hadamard.
      - En cada bloque gp (256 cols):
          1) Elige (s1, ladder_idx) sobre W_blk YA compensado por bloques previos, ponderando por 1/U_jj^2.
          2) Recorre los 16 tiles de 16 columnas evaluando los 4 tiers EN PARALELO con propagacion
             regresiva intra-tile exacta (-e_j / U_jj * U_{j, >j}), eligiendo el tier de menor costo
             funcional sum((w_j - wh_j)^2 / U_jj^2) y propagando el anti-error a los tiles restantes.
          3) Si full_cross_block=True, propaga el anti-error del bloque 256 hacia todas las columnas futuras
             mediante un solo GEMM FP32 (2.97 TFLOPS en GTX 1650).
    """
    M, K = W.shape
    assert K % 256 == 0
    dev = W.device
    n_grp = K // 256
    H256 = get_h256_gpu(dev)
    vals, mids, lads = get_e2b_tables_gpu(dev)
    shifts_sel = torch.arange(0, 32, 2, device=dev, dtype=torch.int64).view(1, 16)
    row_idx = torch.arange(M, device=dev, dtype=torch.int64)

    W_work = torch.empty((M, K), device=dev, dtype=torch.float32)
    for r0 in range(0, M, 1024):
        r1 = min(M, r0 + 1024)
        W_work[r0:r1] = torch.matmul(W[r0:r1].to(torch.float32).view(r1 - r0, n_grp, 256), H256).view(r1 - r0, K)

    q_final = torch.empty((M, K), device=dev, dtype=torch.uint8)
    tile_sel_all = torch.empty((M, n_grp), device=dev, dtype=torch.int32)
    scales_s1_all = torch.empty((M, n_grp), device=dev, dtype=torch.float16)
    lidx_all = torch.empty((M, n_grp), device=dev, dtype=torch.uint8)

    if not full_cross_block:
        # Ruta ultra-rapida B256: procesa todos los n_grp bloques Hadamard en paralelo [mc, n_grp, 256]
        u_diag = torch.diagonal(U_chol, dim1=-2, dim2=-1).clamp(min=1e-8)  # [n_grp, 256]
        col_imp = 1.0 / (u_diag * u_diag)
        col_imp = col_imp / col_imp.mean(dim=-1, keepdim=True).clamp(min=1e-12)  # [n_grp, 256]
        inv_udiag = 1.0 / u_diag  # [n_grp, 256]
        shifts_3d = shifts_sel.view(1, 1, 16)

        row_chunk = max(256, min(M, 16384 // max(1, n_grp)))
        W_bg = W_work.view(M, n_grp, 256)
        q_bg = q_final.view(M, n_grp, 256)

        for r0 in range(0, M, row_chunk):
            r1 = min(M, r0 + row_chunk)
            mc = r1 - r0
            n_bg = mc * n_grp
            W_sub = W_bg[r0:r1].reshape(n_bg, 256)
            cw_sub = col_imp.unsqueeze(0).expand(mc, n_grp, 256).reshape(n_bg, 256)

            b_s1, b_li = _choose_group_s1_and_ladder_weighted(W_sub, cw_sub, vals, mids, lads, alphas=alphas)
            scales_s1_all[r0:r1] = b_s1.view(mc, n_grp)
            lidx_all[r0:r1] = b_li.view(mc, n_grp)

            ratios_4 = lads[b_li.to(torch.int64)]  # [n_bg, 4]
            sc_t4 = (b_s1.to(torch.float32).unsqueeze(-1) * ratios_4).t().contiguous().view(4, mc, n_grp).clamp(min=1e-12)
            inv_sc_t4 = 1.0 / sc_t4

            W_blk3 = W_bg[r0:r1]  # [mc, n_grp, 256]
            tiers_grp = torch.empty((mc, n_grp, 16), device=dev, dtype=torch.int64)

            for t in range(16):
                j0, j1 = t * 16, (t + 1) * 16
                W_cand = W_blk3[:, :, j0:j1].unsqueeze(0).expand(4, mc, n_grp, 16).clone()
                loss_4 = torch.zeros((4, mc, n_grp), device=dev, dtype=torch.float32)
                q_4 = torch.empty((4, mc, n_grp, 16), device=dev, dtype=torch.uint8)
                err_4 = torch.empty((4, mc, n_grp, 16), device=dev, dtype=torch.float32)

                for dj in range(16):
                    j = j0 + dj
                    w_c = W_cand[:, :, :, dj]
                    q_c = torch.bucketize(w_c * inv_sc_t4, mids)
                    wh_c = vals[q_c] * sc_t4
                    en_c = (w_c - wh_c) * inv_udiag[:, j].view(1, 1, n_grp)
                    loss_4.addcmul_(en_c, en_c)
                    q_4[:, :, :, dj] = q_c.to(torch.uint8)
                    err_4[:, :, :, dj] = en_c
                    if dj + 1 < 16:
                        u_row = U_chol[:, j, j + 1 : j1].view(1, 1, n_grp, 16 - dj - 1)
                        W_cand[:, :, :, dj + 1 :].sub_(en_c.unsqueeze(-1) * u_row)

                best_t = loss_4.argmin(dim=0)  # [mc, n_grp]
                tiers_grp[:, :, t] = best_t
                idx_g = best_t.view(1, mc, n_grp, 1).expand(1, mc, n_grp, 16)
                q_win = torch.gather(q_4, 0, idx_g).squeeze(0)
                err_win = torch.gather(err_4, 0, idx_g).squeeze(0)
                q_bg[r0:r1, :, j0:j1] = q_win

                if j1 < 256:
                    upd = torch.bmm(err_win.permute(1, 0, 2), U_chol[:, j0:j1, j1:]).permute(1, 0, 2)
                    W_blk3[:, :, j1:].sub_(upd)
                del W_cand, loss_4, q_4, err_4, best_t, idx_g, q_win, err_win

            sel64 = torch.sum(tiers_grp << shifts_3d, dim=-1)
            tile_sel_all[r0:r1] = torch.where(sel64 >= 0x80000000, sel64 - 0x100000000, sel64).to(torch.int32)
            del tiers_grp, sel64, ratios_4, sc_t4, inv_sc_t4

        del W_work
        lflat = lidx_all.reshape(-1)
        if lflat.numel() % 2 == 1:
            lflat = torch.cat([lflat, torch.zeros(1, device=dev, dtype=torch.uint8)])
        lidx_packed = (lflat[0::2] | (lflat[1::2] << 4)).contiguous()
        packed_i32 = pack_int3_gpu(q_final)
        del q_final, lidx_all, lflat

        codes_bytes = packed_i32.numel() * 4
        sel_bytes = tile_sel_all.numel() * 4
        scales_bytes = scales_s1_all.numel() * 2 + lidx_packed.numel()
        total_bytes = codes_bytes + sel_bytes + scales_bytes
        return {
            "format": "vida_e2b",
            "packed_int3": packed_i32,
            "tile_sel": tile_sel_all,
            "scales_s1": scales_s1_all,
            "ladder_idx": lidx_packed,
            "U": None,
            "V": None,
            "M_orig": M,
            "K_orig": K,
            "M_pad": M,
            "K_pad": K,
            "lora_rank": 0,
            "codes_bytes": codes_bytes,
            "sel_bytes": sel_bytes,
            "scales_bytes": scales_bytes,
            "lora_bytes": 0,
            "total_bytes": total_bytes,
            "bpw": (total_bytes * 8.0) / (M * K),
        }

    Err_blk = torch.empty((M, 256), device=dev, dtype=torch.float32)

    for gp in range(n_grp):
        c0, c1 = gp * 256, (gp + 1) * 256
        W_blk = W_work[:, c0:c1]  # Vista directa [M, 256] ya compensada por bloques 0..gp-1
        U_blk = U_chol[c0:c1, c0:c1] if full_cross_block else U_chol[gp]  # [256, 256]

        u_diag = torch.diagonal(U_blk).clamp(min=1e-8)  # [256]
        col_imp = (1.0 / (u_diag * u_diag))
        col_imp = (col_imp / col_imp.mean().clamp(min=1e-12)).view(1, 256)

        # 1. Escala tope s1 y escalera 4-bit sobre el bloque ya actualizado
        b_s1, b_li = _choose_group_s1_and_ladder_weighted(W_blk, col_imp, vals, mids, lads, alphas=alphas)
        scales_s1_all[:, gp] = b_s1
        lidx_all[:, gp] = b_li

        ratios_4 = lads[b_li.to(torch.int64)]  # [M, 4]
        sc_t4 = (b_s1.to(torch.float32).unsqueeze(-1) * ratios_4).t().contiguous().clamp(min=1e-12)  # [4, M]
        inv_sc_t4 = 1.0 / sc_t4  # [4, M]

        tiers_grp = torch.empty((M, 16), device=dev, dtype=torch.int64)

        # 2. Recorrer los 16 tiles (16 columnas c/u) con decision dinamica de tier + anti-error regresivo
        for t in range(16):
            j0, j1 = t * 16, (t + 1) * 16
            W_cand = W_blk[:, j0:j1].unsqueeze(0).expand(4, M, 16).clone()  # [4, M, 16] (~2.3 MiB)
            loss_4 = torch.zeros((4, M), device=dev, dtype=torch.float32)
            q_4 = torch.empty((4, M, 16), device=dev, dtype=torch.uint8)
            err_4 = torch.empty((4, M, 16), device=dev, dtype=torch.float32)

            for dj in range(16):
                j = j0 + dj
                inv_ujj = 1.0 / float(U_blk[j, j].item())
                w_c = W_cand[:, :, dj]  # [4, M]
                q_c = torch.bucketize(w_c * inv_sc_t4, mids)  # [4, M]
                wh_c = vals[q_c] * sc_t4
                en_c = (w_c - wh_c) * inv_ujj  # [4, M]
                loss_4.addcmul_(en_c, en_c)
                q_4[:, :, dj] = q_c.to(torch.uint8)
                err_4[:, :, dj] = en_c
                if dj + 1 < 16:
                    u_row = U_blk[j, j + 1 : j1].view(1, 1, -1)
                    W_cand[:, :, dj + 1 :].sub_(en_c.unsqueeze(-1) * u_row)

            best_t = loss_4.argmin(dim=0)  # [M]
            tiers_grp[:, t] = best_t
            q_win = q_4[best_t, row_idx, :]    # [M, 16]
            err_win = err_4[best_t, row_idx, :]  # [M, 16]

            q_final[:, c0 + j0 : c0 + j1] = q_win
            Err_blk[:, j0:j1] = err_win

            # Propagar anti-error del tile ganador a los tiles futuros t+1..15 del bloque 256
            if j1 < 256:
                W_blk[:, j1:].addmm_(err_win, U_blk[j0:j1, j1:], beta=1.0, alpha=-1.0)

            del W_cand, loss_4, q_4, err_4, best_t, q_win, err_win

        sel64 = torch.sum(tiers_grp << shifts_sel, dim=-1)
        tile_sel_all[:, gp] = torch.where(sel64 >= 0x80000000, sel64 - 0x100000000, sel64).to(torch.int32)
        del tiers_grp, sel64, ratios_4, sc_t4, inv_sc_t4

        # 3. Propagar anti-error del bloque 256 completo hacia todas las columnas futuras c1..K
        if full_cross_block and c1 < K:
            W_work[:, c1:].addmm_(Err_blk, U_chol[c0:c1, c1:], beta=1.0, alpha=-1.0)

    del W_work, Err_blk
    lflat = lidx_all.reshape(-1)
    if lflat.numel() % 2 == 1:
        lflat = torch.cat([lflat, torch.zeros(1, device=dev, dtype=torch.uint8)])
    lidx_packed = (lflat[0::2] | (lflat[1::2] << 4)).contiguous()
    packed_i32 = pack_int3_gpu(q_final)
    del q_final, lidx_all, lflat

    codes_bytes = packed_i32.numel() * 4
    sel_bytes = tile_sel_all.numel() * 4
    scales_bytes = scales_s1_all.numel() * 2 + lidx_packed.numel()
    total_bytes = codes_bytes + sel_bytes + scales_bytes
    return {
        "format": "vida_e2b",
        "packed_int3": packed_i32,
        "tile_sel": tile_sel_all,
        "scales_s1": scales_s1_all,
        "ladder_idx": lidx_packed,
        "U": None,
        "V": None,
        "M_orig": M,
        "K_orig": K,
        "M_pad": M,
        "K_pad": K,
        "lora_rank": 0,
        "codes_bytes": codes_bytes,
        "sel_bytes": sel_bytes,
        "scales_bytes": scales_bytes,
        "lora_bytes": 0,
        "total_bytes": total_bytes,
        "bpw": (total_bytes * 8.0) / (M * K),
    }


# =============================================================================
# 3. Helpers de carga de capa BF16/FP16 y captura limpia de activaciones
# =============================================================================


def _load_bf16_decoder_layer_fp16(lid: int, text_cfg, wm: dict, handles: dict, dev: torch.device) -> nn.Module:
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer

    with torch.device("meta"):
        layer_mod = Qwen3_5DecoderLayer(text_cfg, lid)
    prefix = f"model.language_model.layers.{lid}."
    sub_sd = {}
    for k, shard_fn in wm.items():
        if k.startswith(prefix):
            sub_k = k[len(prefix):]
            ten = handles[shard_fn].get_tensor(k)
            dt = torch.float32 if ("A_log" in k or "dt_bias" in k) else torch.float16
            sub_sd[sub_k] = ten.to(device=dev, dtype=dt)
    layer_mod.load_state_dict(sub_sd, strict=True, assign=True)
    layer_mod.eval()
    return layer_mod


def _prepare_seq_states(ids_list: list[torch.Tensor], embed_fn, rotary, text_cfg, dev: torch.device):
    from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

    h_list, p0_list, pe_list, masks_list = [], [], [], []
    with torch.no_grad():
        for ids in ids_list:
            h = embed_fn(ids)
            T_seq = h.shape[1]
            p_ids = torch.arange(T_seq, device=dev).view(1, 1, -1).expand(4, 1, -1)
            mkw = {"config": text_cfg, "inputs_embeds": h, "attention_mask": None, "cache": None, "position_ids": p_ids[0]}
            c_masks = {
                "full_attention": create_causal_mask(**mkw),
                "linear_attention": create_recurrent_attention_mask(**mkw),
            }
            h_list.append(h)
            p0_list.append(p_ids[0])
            pe_list.append(rotary(h, p_ids[1:]))
            masks_list.append(c_masks)
    return h_list, p0_list, pe_list, masks_list


# =============================================================================
# 4. FASE 1: Contraste en las 7 capas reales de Qwen3.5-4B con activaciones BF16 reales
# =============================================================================


def run_phase1_layers() -> dict:
    guard = init_guarded_cuda(verbose=True)
    dev = torch.device("cuda:0")
    chol_err = verify_cholesky_schur_identity()
    print(f"[Check] Identidad Cholesky-Schur verificada: max_err={chol_err:.2e}")

    from transformers import AutoTokenizer, Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding

    snapshot_dir, cfg, idx = _load_qwen35_index_and_config()
    wm = idx["weight_map"]
    text_cfg = Qwen3_5TextConfig(**cfg["text_config"])
    text_cfg._attn_implementation = "sdpa"
    tok = AutoTokenizer.from_pretrained(snapshot_dir, local_files_only=True)

    corpora = build_disjoint_token_batches(tok, seq_len=128, n_cal_train=24, n_cal_val=8, n_layer_test=8)
    print(
        f"[Check] Corpus disjuntos OK: cal_train={corpora['n_cal_train_tokens']} tok | "
        f"cal_val={corpora['n_cal_val_tokens']} tok | layer_test={corpora['n_layer_test_tokens']} tok"
    )

    handles = {fn: safe_open(os.path.join(snapshot_dir, fn), framework="pt", device="cpu") for fn in set(wm.values())}
    embed_w_cpu = handles[wm["model.language_model.embed_tokens.weight"]].get_tensor("model.language_model.embed_tokens.weight")
    rotary = Qwen3_5TextRotaryEmbedding(text_cfg).to(dev)

    def bf16_embed(ids_cpu: torch.Tensor) -> torch.Tensor:
        return F.embedding(ids_cpu.cpu(), embed_w_cpu).to(device=dev, dtype=torch.float16)

    # Preparar los 3 conjuntos: cal_train (24x128), cal_val (8x128), layer_test (8x128)
    all_seqs = corpora["cal_train"] + corpora["cal_val"] + corpora["layer_test"]
    n_tr = len(corpora["cal_train"])
    n_va = len(corpora["cal_val"])
    n_te = len(corpora["layer_test"])
    h_all, p0_all, pe_all, masks_all = _prepare_seq_states(all_seqs, bf16_embed, rotary, text_cfg, dev)

    # Las 7 matrices objetivo identicas a vida_turing_v3.py bench-layers-v3
    targets_by_layer = {
        0: [
            ("L0_linear_in_proj_qkv", "linear_attn.in_proj_qkv", "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"),
            ("L0_linear_out_proj", "linear_attn.out_proj", "model.language_model.layers.0.linear_attn.out_proj.weight"),
            ("L0_mlp_gate_proj", "mlp.gate_proj", "model.language_model.layers.0.mlp.gate_proj.weight"),
            ("L0_mlp_down_proj", "mlp.down_proj", "model.language_model.layers.0.mlp.down_proj.weight"),
        ],
        3: [
            ("L3_full_attn_q_proj", "self_attn.q_proj", "model.language_model.layers.3.self_attn.q_proj.weight"),
            ("L3_full_attn_o_proj", "self_attn.o_proj", "model.language_model.layers.3.self_attn.o_proj.weight"),
        ],
        31: [
            ("L31_mlp_up_proj", "mlp.up_proj", "model.language_model.layers.31.mlp.up_proj.weight"),
        ],
    }

    rows = []
    damps_grid = (0.02, 0.05, 0.10)
    t_p1 = time.perf_counter()

    for lid in range(text_cfg.num_hidden_layers):
        layer_mod = _load_bf16_decoder_layer_fp16(lid, text_cfg, wm, handles, dev)
        b_type = text_cfg.layer_types[lid]

        if lid not in targets_by_layer:
            with torch.no_grad():
                for si in range(len(h_all)):
                    h_all[si] = layer_mod(
                        h_all[si], position_embeddings=pe_all[si],
                        attention_mask=masks_all[si][b_type], position_ids=p0_all[si],
                        cache=None, use_cache=False,
                    )
            del layer_mod
            torch.cuda.empty_cache()
            continue

        # Registrar hooks en los submodulos requeridos de esta capa
        captured: dict[str, list[torch.Tensor]] = {sub_p: [] for _, sub_p, _ in targets_by_layer[lid]}
        hook_handles = []
        for _, sub_p, _ in targets_by_layer[lid]:
            sub_m = layer_mod
            for attr in sub_p.split("."):
                sub_m = getattr(sub_m, attr)

            def _make_hook(key_name):
                def _hk(_mod, inp):
                    x_in = inp[0].detach().reshape(-1, inp[0].shape[-1]).to(torch.float16).cpu()
                    captured[key_name].append(x_in)
                return _hk

            hook_handles.append(sub_m.register_forward_pre_hook(_make_hook(sub_p)))

        with torch.no_grad():
            for si in range(len(h_all)):
                h_all[si] = layer_mod(
                    h_all[si], position_embeddings=pe_all[si],
                    attention_mask=masks_all[si][b_type], position_ids=p0_all[si],
                    cache=None, use_cache=False,
                )

        for hh in hook_handles:
            hh.remove()
        del layer_mod
        torch.cuda.empty_cache()

        # Evaluar las matrices objetivo de esta capa
        for label, sub_p, full_key in targets_by_layer[lid]:
            seq_acts = captured[sub_p]
            assert len(seq_acts) == n_tr + n_va + n_te
            X_tr = torch.cat(seq_acts[:n_tr], dim=0).to(device=dev, dtype=torch.float32)
            X_va = torch.cat(seq_acts[n_tr : n_tr + n_va], dim=0).to(device=dev, dtype=torch.float32)
            X_te = torch.cat(seq_acts[n_tr + n_va :], dim=0).to(device=dev, dtype=torch.float32)
            X_cal_full = torch.cat([X_tr, X_va], dim=0)
            del seq_acts

            X_tr_rot = fwht_256_tensor_gpu(X_tr)
            X_va_rot = fwht_256_tensor_gpu(X_va)
            X_te_rot = fwht_256_tensor_gpu(X_te)
            X_cal_rot = fwht_256_tensor_gpu(X_cal_full)
            del X_tr, X_va, X_cal_full

            W_gpu = handles[wm[full_key]].get_tensor(full_key).to(device=dev, dtype=torch.float32)
            M, K = W_gpu.shape
            n_grp = K // 256
            H256 = get_h256_gpu(dev)
            W_rot_true = torch.matmul(W_gpu.view(M, n_grp, 256), H256).view(M, K)

            Y_va_true = X_va_rot @ W_rot_true.t()
            Y_te_true = X_te_rot @ W_rot_true.t()

            def _eval_mod(mod_d: dict) -> tuple[float, float, float]:
                W_r_hat = vida_e2b_dequant_rot_gpu(mod_d, out_dtype=torch.float32, include_lora=False)
                mse_w = float(torch.mean((W_rot_true - W_r_hat) ** 2).item())
                mse_y_va = float(torch.mean((Y_va_true - (X_va_rot @ W_r_hat.t())) ** 2).item())
                mse_y_te = float(torch.mean((Y_te_true - (X_te_rot @ W_r_hat.t())) ** 2).item())
                del W_r_hat
                return mse_w, mse_y_va, mse_y_te

            # 1) Baseline VIDA v3 zero-shot (r=0, 3.203125 bpw)
            t0 = time.perf_counter()
            m_v3 = vida_e2b_compress_matrix_gpu(W_gpu, lora_rank=0)
            t_v3 = time.perf_counter() - t0
            mse_w_v3, mse_va_v3, mse_te_v3 = _eval_mod(m_v3)
            bytes_v3 = m_v3["total_bytes"]
            del m_v3

            # 2) AW-E2b diagonal en dominio Hadamard (usando CAL completo = 4096 tok)
            diag_h_cal = torch.mean(X_cal_rot * X_cal_rot, dim=0)
            t0 = time.perf_counter()
            m_aw = aw_e2b_compress_matrix_gpu(W_gpu, diag_h_cal)
            t_aw = time.perf_counter() - t0
            assert m_aw["total_bytes"] == bytes_v3
            mse_w_aw, mse_va_aw, mse_te_aw = _eval_mod(m_aw)
            del m_aw, diag_h_cal

            # 3) ANTIVIDA-B256: seleccionar damp en cal_val usando cal_train, luego re-entrenar en CAL completo (4096 tok)
            Xb_tr = X_tr_rot.view(X_tr_rot.shape[0], n_grp, 256).to(torch.float64)
            Gb_tr = torch.einsum("ngi,ngj->gij", Xb_tr, Xb_tr)
            del Xb_tr
            best_d_b256, best_va_b256 = 0.05, float("inf")
            for dmp in damps_grid:
                Ub_tr = _compute_cholesky_upper_from_gram(Gb_tr, n_tokens=X_tr_rot.shape[0], damp=dmp)
                m_tmp = antivida_e2b_compress_matrix_gpu(W_gpu, Ub_tr, full_cross_block=False)
                _, va_tmp, _ = _eval_mod(m_tmp)
                del Ub_tr, m_tmp
                if va_tmp < best_va_b256:
                    best_va_b256 = va_tmp
                    best_d_b256 = dmp
            del Gb_tr

            t0 = time.perf_counter()
            Xb_cal = X_cal_rot.view(X_cal_rot.shape[0], n_grp, 256).to(torch.float64)
            Gb_cal = torch.einsum("ngi,ngj->gij", Xb_cal, Xb_cal)
            del Xb_cal
            Ub_cal = _compute_cholesky_upper_from_gram(Gb_cal, n_tokens=X_cal_rot.shape[0], damp=best_d_b256)
            m_b256 = antivida_e2b_compress_matrix_gpu(W_gpu, Ub_cal, full_cross_block=False)
            t_b256 = time.perf_counter() - t0
            assert m_b256["total_bytes"] == bytes_v3
            mse_w_b256, _, mse_te_b256 = _eval_mod(m_b256)
            del Gb_cal, Ub_cal, m_b256

            # 4) ANTIVIDA-Full (KxK): seleccionar damp en cal_val usando cal_train, luego re-entrenar en CAL completo (4096 tok)
            Gf_tr = X_tr_rot.to(torch.float64).t() @ X_tr_rot.to(torch.float64)
            best_d_full, best_va_full = 0.05, float("inf")
            for dmp in damps_grid:
                Uf_tr = _compute_cholesky_upper_from_gram(Gf_tr, n_tokens=X_tr_rot.shape[0], damp=dmp)
                m_tmp = antivida_e2b_compress_matrix_gpu(W_gpu, Uf_tr, full_cross_block=True)
                _, va_tmp, _ = _eval_mod(m_tmp)
                del Uf_tr, m_tmp
                if va_tmp < best_va_full:
                    best_va_full = va_tmp
                    best_d_full = dmp
            del Gf_tr

            t0 = time.perf_counter()
            Gf_cal = X_cal_rot.to(torch.float64).t() @ X_cal_rot.to(torch.float64)
            Uf_cal = _compute_cholesky_upper_from_gram(Gf_cal, n_tokens=X_cal_rot.shape[0], damp=best_d_full)
            m_full = antivida_e2b_compress_matrix_gpu(W_gpu, Uf_cal, full_cross_block=True)
            t_full = time.perf_counter() - t0
            assert m_full["total_bytes"] == bytes_v3
            mse_w_full, _, mse_te_full = _eval_mod(m_full)
            del Gf_cal, Uf_cal, m_full

            # Regla ciega pre-fijada: el candidato ANTIVIDA elegido por cal_val (sin mirar layer_test!)
            chosen_kind = "antivida_full" if best_va_full <= best_va_b256 else "antivida_b256"
            mse_te_chosen = mse_te_full if chosen_kind == "antivida_full" else mse_te_b256
            mse_w_chosen = mse_w_full if chosen_kind == "antivida_full" else mse_w_b256

            red_aw_pct = 100.0 * (1.0 - mse_te_aw / mse_te_v3)
            red_b256_pct = 100.0 * (1.0 - mse_te_b256 / mse_te_v3)
            red_full_pct = 100.0 * (1.0 - mse_te_full / mse_te_v3)
            red_chosen_pct = 100.0 * (1.0 - mse_te_chosen / mse_te_v3)
            paradox_ok = bool((mse_w_chosen > mse_w_v3) and (mse_te_chosen < mse_te_v3))

            row = {
                "label": label,
                "shape": [M, K],
                "exact_bytes": bytes_v3,
                "exact_bpw": round((bytes_v3 * 8.0) / (M * K), 6),
                "cal_val_winner": chosen_kind,
                "best_damp_b256": best_d_b256,
                "best_damp_full": best_d_full,
                "mse_y_test": {
                    "v3_zeroshot": mse_te_v3,
                    "aw_e2b": mse_te_aw,
                    "antivida_b256": mse_te_b256,
                    "antivida_full": mse_te_full,
                    "antivida_chosen": mse_te_chosen,
                },
                "reduction_vs_v3_pct": {
                    "aw_e2b": round(red_aw_pct, 3),
                    "antivida_b256": round(red_b256_pct, 3),
                    "antivida_full": round(red_full_pct, 3),
                    "antivida_chosen": round(red_chosen_pct, 3),
                },
                "mse_w_rot": {
                    "v3_zeroshot": mse_w_v3,
                    "aw_e2b": mse_w_aw,
                    "antivida_b256": mse_w_b256,
                    "antivida_full": mse_w_full,
                    "antivida_chosen": mse_w_chosen,
                },
                "beats_aw_e2b": bool(mse_te_chosen < mse_te_aw),
                "paradox_worse_W_better_Y": paradox_ok,
                "time_s": {
                    "v3": round(t_v3, 3),
                    "aw_e2b": round(t_aw, 3),
                    "antivida_b256": round(t_b256, 3),
                    "antivida_full": round(t_full, 3),
                },
            }
            rows.append(row)
            print(
                f"[Phase1] {label} ({M}x{K}): AW={red_aw_pct:+.2f}% | B256={red_b256_pct:+.2f}% (d={best_d_b256}) | "
                f"Full={red_full_pct:+.2f}% (d={best_d_full}) | chosen={chosen_kind} ({red_chosen_pct:+.2f}%) | "
                f"beats_AW={row['beats_aw_e2b']} | paradox={paradox_ok}"
            )

            del W_gpu, W_rot_true, X_tr_rot, X_va_rot, X_te_rot, X_cal_rot, Y_va_true, Y_te_true
            torch.cuda.empty_cache()

        captured.clear()

    handles.clear()
    gm_ratio_b256 = float(np.exp(np.mean([math.log(r["mse_y_test"]["antivida_b256"] / r["mse_y_test"]["v3_zeroshot"]) for r in rows])))
    gm_ratio_full = float(np.exp(np.mean([math.log(r["mse_y_test"]["antivida_full"] / r["mse_y_test"]["v3_zeroshot"]) for r in rows])))
    gm_ratio_chosen = float(np.exp(np.mean([math.log(r["mse_y_test"]["antivida_chosen"] / r["mse_y_test"]["v3_zeroshot"]) for r in rows])))
    gm_ratio_aw = float(np.exp(np.mean([math.log(r["mse_y_test"]["aw_e2b"] / r["mse_y_test"]["v3_zeroshot"]) for r in rows])))

    summary = {
        "cholesky_schur_max_err": chol_err,
        "tokens": {
            "cal_train": corpora["n_cal_train_tokens"],
            "cal_val": corpora["n_cal_val_tokens"],
            "cal_full": corpora["n_cal_full_tokens"],
            "layer_test": corpora["n_layer_test_tokens"],
        },
        "geomean_mse_y_reduction_vs_v3_pct": {
            "aw_e2b": round(100.0 * (1.0 - gm_ratio_aw), 3),
            "antivida_b256": round(100.0 * (1.0 - gm_ratio_b256), 3),
            "antivida_full": round(100.0 * (1.0 - gm_ratio_full), 3),
            "antivida_chosen": round(100.0 * (1.0 - gm_ratio_chosen), 3),
        },
        "wins_chosen_vs_aw_e2b_count": sum(1 for r in rows if r["beats_aw_e2b"]),
        "paradox_count": sum(1 for r in rows if r["paradox_worse_W_better_Y"]),
        "total_layers_tested": len(rows),
        "elapsed_s": round(time.perf_counter() - t_p1, 2),
        "guard": guard,
        "vram_after": vram_snapshot(),
        "layers": rows,
    }
    out_p = os.path.join(WORKSPACE_DIR, "artifacts", "qwen35_v4_phase1_real_act.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("Saved:", out_p)
    print(json.dumps({k: v for k, v in summary.items() if k != "layers"}, indent=2))
    return summary


# =============================================================================
# 5. Referencia BF16 exacta para TEST-B (12 prompts nuevos)
# =============================================================================


def build_ref_testb() -> dict:
    guard = init_guarded_cuda(verbose=True)
    dev = torch.device("cuda:0")
    from transformers import AutoTokenizer, Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm, Qwen3_5TextRotaryEmbedding

    snapshot_dir, cfg, idx = _load_qwen35_index_and_config()
    wm = idx["weight_map"]
    text_cfg = Qwen3_5TextConfig(**cfg["text_config"])
    text_cfg._attn_implementation = "sdpa"
    tok = AutoTokenizer.from_pretrained(snapshot_dir, local_files_only=True)
    _ = build_disjoint_token_batches(tok)  # Verifica disyuncion estricta antes de correr

    handles = {fn: safe_open(os.path.join(snapshot_dir, fn), framework="pt", device="cpu") for fn in set(wm.values())}
    embed_w_cpu = handles[wm["model.language_model.embed_tokens.weight"]].get_tensor("model.language_model.embed_tokens.weight")
    norm_w_cpu = handles[wm["model.language_model.norm.weight"]].get_tensor("model.language_model.norm.weight")
    final_norm = Qwen3_5RMSNorm(text_cfg.hidden_size, eps=text_cfg.rms_norm_eps).to(dev)
    final_norm.weight.data.copy_(norm_w_cpu.to(torch.float32))
    rotary = Qwen3_5TextRotaryEmbedding(text_cfg).to(dev)

    input_ids_list = [tok(p, return_tensors="pt").input_ids for p in TEST_B_PROMPTS]
    total_toks = sum(int(x.shape[1]) for x in input_ids_list)

    def bf16_embed(ids_cpu: torch.Tensor) -> torch.Tensor:
        return F.embedding(ids_cpu.cpu(), embed_w_cpu).to(device=dev, dtype=torch.float16)

    t0 = time.perf_counter()
    h_list, p0_list, pe_list, masks_list = _prepare_seq_states(input_ids_list, bf16_embed, rotary, text_cfg, dev)

    for lid in range(text_cfg.num_hidden_layers):
        layer_mod = _load_bf16_decoder_layer_fp16(lid, text_cfg, wm, handles, dev)
        b_type = text_cfg.layer_types[lid]
        with torch.no_grad():
            for pi in range(len(h_list)):
                h_list[pi] = layer_mod(
                    h_list[pi], position_embeddings=pe_list[pi],
                    attention_mask=masks_list[pi][b_type], position_ids=p0_list[pi],
                    cache=None, use_cache=False,
                )
        del layer_mod
        torch.cuda.empty_cache()

    all_logits = []
    all_nll = []
    with torch.no_grad():
        for pi, ids in enumerate(input_ids_list):
            h_final = final_norm(h_list[pi]).to(torch.float32)
            T_seq = h_final.shape[1]
            V_vocab = text_cfg.vocab_size
            chunks = []
            for v0 in range(0, V_vocab, 16384):
                v1 = min(V_vocab, v0 + 16384)
                w_sub = embed_w_cpu[v0:v1].to(device=dev, dtype=torch.float32)
                chunks.append(F.linear(h_final, w_sub).cpu())
                del w_sub
            logits = torch.cat(chunks, dim=-1).squeeze(0)
            all_logits.append(logits[-1].clone())
            if T_seq > 1:
                nll = float(F.cross_entropy(logits[:-1, :], ids.squeeze(0)[1:].cpu(), reduction="mean").item())
                all_nll.append(nll)

    handles.clear()
    ppl = float(math.exp(np.mean(all_nll)))
    out_obj = {
        "prompts": TEST_B_PROMPTS,
        "total_tokens": total_toks,
        "last_logits": all_logits,
        "mean_nll": float(np.mean(all_nll)),
        "perplexity": ppl,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "guard": guard,
    }
    out_pt = os.path.join(WORKSPACE_DIR, "artifacts", "qwen35_ref_heldout12.pt")
    torch.save(out_obj, out_pt)
    print(f"[REF TEST-B] Guardado {out_pt} | 12 prompts ({total_toks} tok) | BF16 ppl={ppl:.4f} ({out_obj['elapsed_s']}s)")
    return out_obj


# =============================================================================
# 6. FASE 2: Compresion secuencial 32 capas (compressed_qwen35_4b/vida_v4)
# =============================================================================


def compress_qwen35_v4(out_dir: str, damp_small: float = 0.04, damp_wide: float = 0.08, force_mode: str = "auto") -> dict:
    """
    Comprime secuencialmente las 32 capas de Qwen/Qwen3.5-4B con propagacion real de estados ocultos
    cuantizados (GPTQ-style sequential activation propagation sobre CAL = 4096 tokens reales)
    en formato vida_e2b exacto (0 bytes extra vs vida_v3).
    """
    guard = init_guarded_cuda(verbose=True)
    dev = torch.device("cuda:0")
    os.makedirs(out_dir, exist_ok=True)

    from transformers import AutoTokenizer, Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5TextRotaryEmbedding

    snapshot_dir, cfg, idx = _load_qwen35_index_and_config()
    wm = idx["weight_map"]
    text_cfg = Qwen3_5TextConfig(**cfg["text_config"])
    text_cfg._attn_implementation = "sdpa"
    n_layers = text_cfg.num_hidden_layers
    tok = AutoTokenizer.from_pretrained(snapshot_dir, local_files_only=True)

    # Si existe el resultado de Fase 1 y force_mode=='auto', usar los damps ganadores en cal_val
    p1_path = os.path.join(WORKSPACE_DIR, "artifacts", "qwen35_v4_phase1_real_act.json")
    use_full_small = True
    use_full_wide = True
    if os.path.exists(p1_path) and force_mode == "auto":
        p1 = json.loads(open(p1_path, "r", encoding="utf-8").read())
        gm_b256 = p1["geomean_mse_y_reduction_vs_v3_pct"]["antivida_b256"]
        gm_full = p1["geomean_mse_y_reduction_vs_v3_pct"]["antivida_full"]
        # Para K=9216 (N=4096 < K), revisar L0_mlp_down_proj cal_val_winner
        down_rows = [r for r in p1["layers"] if r["shape"][1] > 4096]
        small_rows = [r for r in p1["layers"] if r["shape"][1] <= 4096]
        if down_rows:
            use_full_wide = (down_rows[0]["cal_val_winner"] == "antivida_full")
            damp_wide = down_rows[0]["best_damp_full"] if use_full_wide else down_rows[0]["best_damp_b256"]
        if small_rows:
            full_votes = sum(1 for r in small_rows if r["cal_val_winner"] == "antivida_full")
            use_full_small = (full_votes >= len(small_rows) / 2.0)
            d_list = [r["best_damp_full" if use_full_small else "best_damp_b256"] for r in small_rows]
            damp_small = float(np.median(d_list))
        print(
            f"[V4 AutoConfig from Phase1] K<=4096: full={use_full_small} damp={damp_small} | "
            f"K=9216: full={use_full_wide} damp={damp_wide} (Phase1 gm_full={gm_full}%, gm_b256={gm_b256}%)"
        )
    elif force_mode == "b256":
        use_full_small = False
        use_full_wide = False
    elif force_mode == "full":
        use_full_small = True
        use_full_wide = True

    corpora = build_disjoint_token_batches(tok, seq_len=128, n_cal_train=24, n_cal_val=8, n_layer_test=8)
    cal_seqs = corpora["cal_full"]  # 32 x 128 = 4096 tokens
    n_cal_tokens = corpora["n_cal_full_tokens"]

    emb_int4_src = os.path.join(WORKSPACE_DIR, "compressed_qwen35_4b", "vida", "embed_and_norm_int4.pt")
    emb_dict = torch.load(emb_int4_src, map_location="cpu", weights_only=False)
    emb_mod_cpu = emb_dict["model.language_model.embed_tokens.weight"]
    norm_mod = emb_dict["model.language_model.norm.weight"]
    emb_params = emb_mod_cpu["M_orig"] * emb_mod_cpu["K_orig"] + norm_mod["tensor"].numel()
    emb_bytes = emb_mod_cpu["total_bytes"] + norm_mod["total_bytes"]
    del norm_mod

    rotary = Qwen3_5TextRotaryEmbedding(text_cfg).to(dev)

    # Inicializar estados ocultos de calibracion con el mismo embed INT4 que usa el runtime!
    def runtime_embed(ids_cpu: torch.Tensor) -> torch.Tensor:
        return int4_dequant_rows(emb_mod_cpu, ids_cpu.cpu(), out_dtype=torch.float16).to(dev)

    # Agrupar las 32 secuencias de 128 tokens en 4 lotes de [8, 128] para acelerar 8x GatedDeltaNet!
    batched_cal_seqs = [torch.cat(cal_seqs[i : i + 8], dim=0) for i in range(0, len(cal_seqs), 8)]
    from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask
    h_cal, p0_cal, pe_cal, masks_cal = [], [], [], []
    with torch.no_grad():
        for ids_b in batched_cal_seqs:
            B_cur, T_seq = ids_b.shape
            hb = runtime_embed(ids_b)  # [B_cur, T_seq, 2560]
            p_ids = torch.arange(T_seq, device=dev).view(1, 1, T_seq).expand(4, B_cur, T_seq)
            mkw = {"config": text_cfg, "inputs_embeds": hb, "attention_mask": None, "cache": None, "position_ids": p_ids[0]}
            c_masks = {
                "full_attention": create_causal_mask(**mkw),
                "linear_attention": create_recurrent_attention_mask(**mkw),
            }
            h_cal.append(hb)
            p0_cal.append(p_ids[0])
            pe_cal.append(rotary(hb, p_ids[1:]))
            masks_cal.append(c_masks)
    del emb_dict, emb_mod_cpu

    groups: dict[str, list[str]] = {f"layer_{i:02d}": [] for i in range(n_layers)}
    for key in wm:
        if key.startswith("model.language_model.layers."):
            lid = int(key.split(".")[3])
            groups[f"layer_{lid:02d}"].append(key)

    handles = {fn: safe_open(os.path.join(snapshot_dir, fn), framework="pt", device="cpu") for fn in set(wm.values())}

    accounting = {
        "mode": "vida_v4_antivida_e2b",
        "lora_rank": 0,
        "n_cal_tokens": n_cal_tokens,
        "use_full_small": use_full_small,
        "use_full_wide": use_full_wide,
        "damp_small": damp_small,
        "damp_wide": damp_wide,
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
    }
    proc = psutil.Process()
    t0 = time.perf_counter()

    for lid in range(n_layers):
        t_l = time.perf_counter()
        b_type = text_cfg.layer_types[lid]

        # 1. Cargar capa BF16/FP16 para capturar los 4 Gramianos rotados exactos de entrada en esta capa
        bf16_layer = _load_bf16_decoder_layer_fp16(lid, text_cfg, wm, handles, dev)

        # Mapa de grupos de entrada compartida para no duplicar Gramianos ni Cholesky!
        if b_type == "linear_attention":
            probe_modules = {
                "attn_in": (bf16_layer.linear_attn.in_proj_qkv, 2560, use_full_small),
                "attn_out": (bf16_layer.linear_attn.out_proj, 4096, use_full_small),
                "mlp_in": (bf16_layer.mlp.gate_proj, 2560, use_full_small),
                "mlp_down": (bf16_layer.mlp.down_proj, 9216, use_full_wide),
            }
            key_to_probe = {
                "linear_attn.in_proj_qkv.weight": "attn_in",
                "linear_attn.in_proj_z.weight": "attn_in",
                "linear_attn.out_proj.weight": "attn_out",
                "mlp.gate_proj.weight": "mlp_in",
                "mlp.up_proj.weight": "mlp_in",
                "mlp.down_proj.weight": "mlp_down",
            }
        else:
            probe_modules = {
                "attn_in": (bf16_layer.self_attn.q_proj, 2560, use_full_small),
                "attn_out": (bf16_layer.self_attn.o_proj, 4096, use_full_small),
                "mlp_in": (bf16_layer.mlp.gate_proj, 2560, use_full_small),
                "mlp_down": (bf16_layer.mlp.down_proj, 9216, use_full_wide),
            }
            key_to_probe = {
                "self_attn.q_proj.weight": "attn_in",
                "self_attn.k_proj.weight": "attn_in",
                "self_attn.v_proj.weight": "attn_in",
                "self_attn.o_proj.weight": "attn_out",
                "mlp.gate_proj.weight": "mlp_in",
                "mlp.up_proj.weight": "mlp_in",
                "mlp.down_proj.weight": "mlp_down",
            }

        grams: dict[str, torch.Tensor] = {}
        hook_handles = []
        for p_name, (mod_obj, k_dim, is_full) in probe_modules.items():
            if is_full:
                grams[p_name] = torch.zeros((k_dim, k_dim), device=dev, dtype=torch.float64)
            else:
                grams[p_name] = torch.zeros((k_dim // 256, 256, 256), device=dev, dtype=torch.float64)

            def _mk_acc(pn, kd, full_flag):
                def _hk(_m, inp):
                    x2d = inp[0].detach().reshape(-1, kd).to(torch.float32)
                    xr = fwht_256_tensor_gpu(x2d).to(torch.float64)
                    if full_flag:
                        grams[pn].addmm_(xr.t(), xr)
                    else:
                        xrb = xr.view(-1, kd // 256, 256)
                        grams[pn].add_(torch.einsum("ngi,ngj->gij", xrb, xrb))
                return _hk

            hook_handles.append(mod_obj.register_forward_pre_hook(_mk_acc(p_name, k_dim, is_full)))

        with torch.no_grad():
            for si in range(len(h_cal)):
                _ = bf16_layer(
                    h_cal[si], position_embeddings=pe_cal[si],
                    attention_mask=masks_cal[si][b_type], position_ids=p0_cal[si],
                    cache=None, use_cache=False,
                )

        for hh in hook_handles:
            hh.remove()
        del bf16_layer
        torch.cuda.empty_cache()

        # Factorizar los 4 Cholesky superiores U_chol una sola vez para toda la capa!
        chol_map: dict[str, tuple[torch.Tensor, bool]] = {}
        for p_name, (_, k_dim, is_full) in probe_modules.items():
            dmp = damp_wide if k_dim > 4096 else damp_small
            chol_map[p_name] = (_compute_cholesky_upper_from_gram(grams[p_name], n_tokens=n_cal_tokens, damp=dmp), is_full)
        grams.clear()
        torch.cuda.empty_cache()

        # 2. Cuantizar cada matriz de la capa con ANTIVIDA-E2b (0 bytes extra!)
        unit_dict = {}
        prefix = f"model.language_model.layers.{lid}."
        for key in sorted(groups[f"layer_{lid:02d}"]):
            sub_k = key[len(prefix):]
            ten = handles[wm[key]].get_tensor(key)
            n_el = ten.numel()
            accounting["layers_params"] += n_el
            should_quant = (ten.ndim == 2 and n_el >= 65536 and min(ten.shape) >= 256 and ten.shape[1] % 256 == 0)
            if should_quant:
                w_gpu = ten.to(device=dev, dtype=torch.float32)
                if sub_k in key_to_probe:
                    u_c, is_f = chol_map[key_to_probe[sub_k]]
                    g_mod = antivida_e2b_compress_matrix_gpu(w_gpu, u_c, full_cross_block=is_f)
                else:
                    g_mod = vida_e2b_compress_matrix_gpu(w_gpu, lora_rank=0)
                c_mod = {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in g_mod.items()}
                del w_gpu, g_mod
                unit_dict[key] = c_mod
                accounting["layers_compressed_bytes"] += c_mod["total_bytes"]
                accounting["layers_codes_bytes"] += c_mod["codes_bytes"]
                accounting["layers_sel_bytes"] += c_mod["sel_bytes"]
                accounting["layers_scales_bytes"] += c_mod["scales_bytes"]
                accounting["layers_lora_bytes"] += c_mod["lora_bytes"]
            else:
                keep_dt = torch.float32 if ("A_log" in key or "dt_bias" in key) else torch.float16
                t_cpu = ten.to(keep_dt).contiguous()
                n_b = t_cpu.numel() * t_cpu.element_size()
                unit_dict[key] = {"format": "raw", "tensor": t_cpu, "total_bytes": n_b}
                accounting["layers_compressed_bytes"] += n_b
                accounting["layers_non_quant_bytes"] += n_b
            del ten

        chol_map.clear()
        torch.cuda.empty_cache()

        # 3. Propagar h_cal a traves de la capa RECIEN CUANTIZADA (compensacion secuencial inter-capa!)
        with torch.device("meta"):
            q_layer = Qwen3_5DecoderLayer(text_cfg, lid)
        load_layer_v3_to_gpu(q_layer, unit_dict, dev, fuse_ops=True)
        q_layer.eval()
        with torch.no_grad():
            for si in range(len(h_cal)):
                h_cal[si] = q_layer(
                    h_cal[si], position_embeddings=pe_cal[si],
                    attention_mask=masks_cal[si][b_type], position_ids=p0_cal[si],
                    cache=None, use_cache=False,
                )
        _release_layer_v3_vram(q_layer)
        del q_layer
        torch.cuda.empty_cache()

        torch.save(unit_dict, os.path.join(out_dir, f"layer_{lid:02d}.pt"))
        del unit_dict
        gc.collect()

        rss = proc.memory_info().rss / (1024 * 1024)
        if rss > accounting["peak_rss_mib"]:
            accounting["peak_rss_mib"] = round(rss, 1)

        vs = vram_snapshot()
        print(
            f"[V4 ANTIVIDA] Layer {lid:02d}/31 lista ({time.perf_counter()-t_l:.2f}s) | "
            f"VRAM max={vs['torch_max_allocated_mib']} MiB | free={vs['nvidia_smi_free_mib']} MiB"
        )

    handles.clear()
    del h_cal, p0_cal, pe_cal, masks_cal
    torch.cuda.empty_cache()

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

    man_p = os.path.join(out_dir, "manifest.json")
    with open(man_p, "w", encoding="utf-8") as f:
        json.dump(accounting, f, indent=2)
    print("Saved:", man_p)
    print(json.dumps(accounting, indent=2))
    return accounting


# =============================================================================
# 7. FASE 3: Evaluacion lado a lado vida_v3 vs vida_v4 en TEST-A y TEST-B + tok/s residente
# =============================================================================


def _eval_checkpoint_on_ref(ckpt_dir: str, prompts: list[str], ref_pt_path: str, max_new_tokens: int = 32, measure_decode: bool = True) -> dict:
    """
    Evalua un checkpoint en formato vida_e2b (v3 o v4) contra un archivo de referencia BF16 (ref_pt_path)
    en modo resident_full (si >=2800 MiB libres) usando exactamente el mismo runtime CUDA sm_75.
    """
    from transformers import AutoTokenizer, Qwen3_5TextConfig
    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5TextRotaryEmbedding
    from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask
    from vida_turing_v2 import FastInt4LmHead

    guard = init_guarded_cuda(verbose=False)
    is_resident = (guard["mode"] == "resident_full")
    dev = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats(dev)

    snapshot_dir, cfg, _ = _load_qwen35_index_and_config()
    text_cfg = Qwen3_5TextConfig(**cfg["text_config"])
    text_cfg._attn_implementation = "sdpa"
    n_layers = text_cfg.num_hidden_layers
    tok = AutoTokenizer.from_pretrained(snapshot_dir, local_files_only=True)

    emb_path = os.path.join(WORKSPACE_DIR, "compressed_qwen35_4b", "vida", "embed_and_norm_int4.pt")
    emb_dict = torch.load(emb_path, map_location="cpu", weights_only=False)
    embed_mod_cpu = emb_dict["model.language_model.embed_tokens.weight"]
    norm_w_gpu = emb_dict["model.language_model.norm.weight"]["tensor"].to(device=dev, dtype=torch.float16).contiguous()
    final_norm = FastQwen35RMSNorm(norm_w_gpu, eps=text_cfg.rms_norm_eps)
    rotary = Qwen3_5TextRotaryEmbedding(text_cfg).to(dev)

    t_l0 = time.perf_counter()
    layers = []
    cpu_layers = []
    embed_mod_gpu = None
    lm_head_fast = None
    if is_resident:
        embed_mod_gpu = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in embed_mod_cpu.items()}
        lm_head_fast = FastInt4LmHead(embed_mod_gpu)
        for lid in range(n_layers):
            ld = torch.load(os.path.join(ckpt_dir, f"layer_{lid:02d}.pt"), map_location="cpu", weights_only=False)
            with torch.device("meta"):
                dl = Qwen3_5DecoderLayer(text_cfg, lid)
            load_layer_v3_to_gpu(dl, ld, dev, fuse_ops=True)
            dl.eval()
            layers.append(dl)
            del ld
        torch.cuda.synchronize()
    else:
        for lid in range(n_layers):
            cpu_layers.append(torch.load(os.path.join(ckpt_dir, f"layer_{lid:02d}.pt"), map_location="cpu", weights_only=False))
    load_s = time.perf_counter() - t_l0

    def embed_lookup(ids_cpu: torch.Tensor) -> torch.Tensor:
        if is_resident and embed_mod_gpu is not None:
            return int4_dequant_rows(embed_mod_gpu, ids_cpu, out_dtype=torch.float16)
        return int4_dequant_rows(embed_mod_cpu, ids_cpu, out_dtype=torch.float16).to(dev)

    def eval_prompt_set(p_list: list[str], r_path: str) -> dict:
        ids_list = [tok(p, return_tensors="pt").input_ids for p in p_list]
        tot_tok = sum(int(x.shape[1]) for x in ids_list)
        all_logits, all_nll = [], []
        with torch.no_grad():
            h_list, p0_list, pe_list, masks_list = _prepare_seq_states(ids_list, embed_lookup, rotary, text_cfg, dev)
            for lid in range(n_layers):
                if is_resident:
                    lm = layers[lid]
                else:
                    with torch.device("meta"):
                        lm = Qwen3_5DecoderLayer(text_cfg, lid)
                    load_layer_v3_to_gpu(lm, cpu_layers[lid], dev, fuse_ops=True)
                    lm.eval()
                bt = text_cfg.layer_types[lid]
                for pi in range(len(h_list)):
                    h_list[pi] = lm(
                        h_list[pi], position_embeddings=pe_list[pi],
                        attention_mask=masks_list[pi][bt], position_ids=p0_list[pi],
                        cache=None, use_cache=False,
                    )
                if not is_resident:
                    _release_layer_v3_vram(lm)
                    del lm
                    torch.cuda.empty_cache()

            emb_src = embed_mod_gpu if (is_resident and embed_mod_gpu is not None) else embed_mod_cpu
            for pi, ids in enumerate(ids_list):
                hf = final_norm(h_list[pi]).to(torch.float32)
                T_s = hf.shape[1]
                V_v = text_cfg.vocab_size
                l_ch = []
                for v0 in range(0, V_v, 16384):
                    v1 = min(V_v, v0 + 16384)
                    sub_i4 = {
                        "packed_int4": emb_src["packed_int4"][v0:v1].to(dev),
                        "scales": emb_src["scales"][v0:v1].to(dev),
                        "K_orig": emb_src["K_orig"],
                        "group_size": emb_src["group_size"],
                    }
                    ws = int4_dequant_gpu(sub_i4, out_dtype=torch.float32)
                    l_ch.append(F.linear(hf, ws).cpu())
                    del sub_i4, ws
                lg = torch.cat(l_ch, dim=-1).squeeze(0)
                all_logits.append(lg[-1].clone())
                if T_s > 1:
                    all_nll.append(float(F.cross_entropy(lg[:-1, :], ids.squeeze(0)[1:].cpu(), reduction="mean").item()))

        res_ref = torch.load(r_path, map_location="cpu", weights_only=False)
        kls, coss, top1, top5, mses = [], [], [], [], []
        for lq, lr in zip(all_logits, res_ref["last_logits"]):
            p_ref = F.softmax(lr, dim=-1)
            kls.append(float(torch.sum(p_ref * (F.log_softmax(lr, dim=-1) - F.log_softmax(lq, dim=-1))).item()))
            coss.append(float(F.cosine_similarity(lq, lr, dim=0).item()))
            mses.append(float(torch.mean((lq - lr) ** 2).item()))
            top1.append(int(torch.argmax(lq) == torch.argmax(lr)))
            top5.append(int(int(torch.argmax(lq).item()) in set(torch.topk(lr, 5).indices.tolist())))
        return {
            "prompts_count": len(p_list),
            "total_tokens": tot_tok,
            "perplexity": round(float(math.exp(np.mean(all_nll))), 4),
            "mean_nll": round(float(np.mean(all_nll)), 5),
            "reference_bf16_perplexity": round(float(res_ref["perplexity"]), 4),
            "mean_kl": round(float(np.mean(kls)), 5),
            "mean_logit_mse": round(float(np.mean(mses)), 5),
            "mean_logit_cosine": round(float(np.mean(coss)), 6),
            "top1_match_rate": round(float(np.mean(top1)), 4),
            "top1_in_ref_top5_rate": round(float(np.mean(top5)), 4),
        }

    ref_a = os.path.join(WORKSPACE_DIR, "artifacts", "qwen35_ref_cache.pt")
    eval_a = eval_prompt_set(TEST_A_PROMPTS, ref_a)
    eval_b = eval_prompt_set(prompts, ref_pt_path)

    decode_info = None
    if measure_decode and is_resident and lm_head_fast is not None:
        cache = DynamicCache(config=text_cfg)
        gen_ids = tok(TEST_A_PROMPTS[0], return_tensors="pt").input_ids
        p_len = int(gen_ids.shape[1])
        pos_buf = torch.zeros((4, 1, 1), device=dev, dtype=torch.long)

        with torch.no_grad():
            t_p0 = time.perf_counter()
            hp = embed_lookup(gen_ids)
            pp = torch.arange(p_len, device=dev).view(1, 1, -1).expand(4, 1, -1)
            mkw = {"config": text_cfg, "inputs_embeds": hp, "attention_mask": None, "cache": cache, "position_ids": pp[0]}
            cm = {"full_attention": create_causal_mask(**mkw), "linear_attention": create_recurrent_attention_mask(**mkw)}
            pep = rotary(hp, pp[1:])
            h = hp
            for lid in range(n_layers):
                h = layers[lid](h, position_embeddings=pep, attention_mask=cm[text_cfg.layer_types[lid]], position_ids=pp[0], cache=cache, use_cache=True)
            nxt = int(torch.argmax(lm_head_fast.forward_b1(final_norm(h[:, -1:, :]).view(1, -1)).view(-1)).item())
            torch.cuda.synchronize()
            prefill_ms = (time.perf_counter() - t_p0) * 1000.0

            gen_toks = [nxt]
            dec_ms = []
            for si in range(max_new_tokens - 1):
                td0 = time.perf_counter()
                hd = embed_lookup(torch.tensor([[nxt]], dtype=torch.long))
                pos_buf.fill_(p_len + si)
                ped = rotary(hd, pos_buf[1:])
                p0d = pos_buf[0]
                for lid in range(n_layers):
                    hd = layers[lid](hd, position_embeddings=ped, attention_mask=None, position_ids=p0d, cache=cache, use_cache=True)
                nxt = int(torch.argmax(lm_head_fast.forward_b1(final_norm(hd).view(1, -1)).view(-1)).item())
                torch.cuda.synchronize()
                dec_ms.append((time.perf_counter() - td0) * 1000.0)
                gen_toks.append(nxt)
                if nxt == tok.eos_token_id:
                    break

        steady = dec_ms[3:] if len(dec_ms) > 5 else dec_ms
        mean_ms = float(np.mean(steady))
        med_ms = float(np.median(steady))
        full_ids = torch.cat([gen_ids, torch.tensor([gen_toks], dtype=torch.long)], dim=1)
        decode_info = {
            "mode": guard["mode"],
            "prefill_ms": round(prefill_ms, 2),
            "decode_mean_ms_per_token": round(mean_ms, 2),
            "decode_median_ms_per_token": round(med_ms, 2),
            "decode_tokens_per_sec_mean": round(1000.0 / mean_ms, 3),
            "decode_tokens_per_sec_median": round(1000.0 / med_ms, 3),
            "generated_text": tok.decode(full_ids[0], skip_special_tokens=True),
        }
        del cache

    peak_v = vram_snapshot()
    for dl in layers:
        _release_layer_v3_vram(dl)
    del layers, cpu_layers, embed_mod_gpu, lm_head_fast, final_norm, rotary, emb_dict
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "ckpt_dir": ckpt_dir,
        "load_time_s": round(load_s, 2),
        "test_a_93tok": eval_a,
        "test_b_12prompts": eval_b,
        "decode": decode_info,
        "peak_vram": peak_v,
    }


def eval_compare_v3_vs_v4(v3_dir: str, v4_dir: str, max_new_tokens: int = 32) -> dict:
    ref_b = os.path.join(WORKSPACE_DIR, "artifacts", "qwen35_ref_heldout12.pt")
    if not os.path.exists(ref_b):
        build_ref_testb()

    print("[1/3] Verificando paridad numerica sm_75 de vida_v4...")
    parity_v4 = verify_v3_parity(v4_dir)

    man_v3 = json.loads(open(os.path.join(v3_dir, "manifest.json"), "r", encoding="utf-8").read())
    man_v4 = json.loads(open(os.path.join(v4_dir, "manifest.json"), "r", encoding="utf-8").read())
    assert man_v3["total_text_bytes"] == man_v4["total_text_bytes"], (
        f"Presupuesto distinto! v3={man_v3['total_text_bytes']} vs v4={man_v4['total_text_bytes']}"
    )

    print("[2/3] Evaluando VIDA-Turing v3 (baseline zero-shot) en TEST-A y TEST-B + velocidad residente...")
    res_v3 = _eval_checkpoint_on_ref(v3_dir, TEST_B_PROMPTS, ref_b, max_new_tokens=max_new_tokens, measure_decode=True)

    print("[3/3] Evaluando VIDA-Turing v0.4 (ANTIVIDA Hessiano real, 0 B extra) en TEST-A y TEST-B + velocidad residente...")
    res_v4 = _eval_checkpoint_on_ref(v4_dir, TEST_B_PROMPTS, ref_b, max_new_tokens=max_new_tokens, measure_decode=True)

    out = {
        "exact_total_text_bytes_both": man_v4["total_text_bytes"],
        "exact_total_text_bpw_both": man_v4["total_text_bpw"],
        "exact_layers_only_bpw_both": man_v4["layers_only_bpw"],
        "extra_bytes_v4_vs_v3": man_v4["total_text_bytes"] - man_v3["total_text_bytes"],
        "parity_v4_sm75": parity_v4,
        "v3_zeroshot": res_v3,
        "v4_antivida_real": res_v4,
        "deltas_v4_minus_v3": {
            "test_a_ppl_delta": round(res_v4["test_a_93tok"]["perplexity"] - res_v3["test_a_93tok"]["perplexity"], 4),
            "test_a_kl_delta": round(res_v4["test_a_93tok"]["mean_kl"] - res_v3["test_a_93tok"]["mean_kl"], 5),
            "test_a_logit_mse_delta": round(res_v4["test_a_93tok"]["mean_logit_mse"] - res_v3["test_a_93tok"]["mean_logit_mse"], 5),
            "test_b_ppl_delta": round(res_v4["test_b_12prompts"]["perplexity"] - res_v3["test_b_12prompts"]["perplexity"], 4),
            "test_b_kl_delta": round(res_v4["test_b_12prompts"]["mean_kl"] - res_v3["test_b_12prompts"]["mean_kl"], 5),
            "test_b_logit_mse_delta": round(res_v4["test_b_12prompts"]["mean_logit_mse"] - res_v3["test_b_12prompts"]["mean_logit_mse"], 5),
        },
    }
    out_p = os.path.join(WORKSPACE_DIR, "artifacts", "qwen35_v4_vs_v3_eval.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("Saved:", out_p)
    print(json.dumps(out["deltas_v4_minus_v3"], indent=2))
    return out


def main():
    parser = argparse.ArgumentParser(description="VIDA-Turing v0.4 + ANTIVIDA regresivo con Hessiano real (0 B extra)")
    parser.add_argument("action", choices=["phase1-layers", "build-ref-testb", "compress-v4", "eval-compare", "all"])
    parser.add_argument("--v3-dir", default=os.path.join(WORKSPACE_DIR, "compressed_qwen35_4b", "vida_v3"))
    parser.add_argument("--v4-dir", default=os.path.join(WORKSPACE_DIR, "compressed_qwen35_4b", "vida_v4"))
    parser.add_argument("--force-mode", choices=["auto", "b256", "full"], default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=36)
    args = parser.parse_args()

    if args.action in ("phase1-layers", "all"):
        run_phase1_layers()
    if args.action in ("build-ref-testb", "all"):
        build_ref_testb()
    if args.action in ("compress-v4", "all"):
        compress_qwen35_v4(args.v4_dir, force_mode=args.force_mode)
    if args.action in ("eval-compare", "all"):
        eval_compare_v3_vs_v4(args.v3_dir, args.v4_dir, max_new_tokens=args.max_new_tokens)


if __name__ == "__main__":
    main()
