"""
bench_v2_vs_v1_sm75.py - Comparativa directa en GTX 1650 (bajo tope 0.18 <= 730 MiB si <2800 MiB libres)
de las capas reales de Qwen/Qwen3.5-4B:
  - Layer 0 (linear_attention GatedDeltaNet + MLP + 2x RMSNorm): v1 vs v2 vs v2 sin LoRA
  - Layer 3 (full_attention SDPA + MLP + 2x RMSNorm): v1 vs v2 vs v2 sin LoRA
  - lm_head real [248320, 2560]: v1 INT3 (241.6 MiB) vs v2 INT4 (322.1 MiB)
Reporta latencia medida por capa y estimacion transparente de 32 capas residentes (24*L0 + 8*L3 + lm_head).
"""
import json
import os
import time
import numpy as np

from gpu_guard import WORKSPACE_DIR, configure_workspace_env, init_guarded_cuda, vram_snapshot

configure_workspace_env()

import torch
from transformers import Qwen3_5TextConfig
from transformers.cache_utils import DynamicCache
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5TextRotaryEmbedding,
)
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

from vida_turing_1650 import _CUBIN_RT as _CUBIN_V1, _load_layer_dict_to_gpu, _load_qwen35_index_and_config
from vida_turing_v2 import FastInt4LmHead, VidaLinearV2, load_layer_v2_to_gpu


def bench_cuda(fn, warmup=15, iters=50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / iters


def main():
    guard = init_guarded_cuda(verbose=True)
    dev = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats(dev)

    _, cfg, _ = _load_qwen35_index_and_config()
    text_cfg = Qwen3_5TextConfig(**cfg["text_config"])
    text_cfg._attn_implementation = "sdpa"
    rotary = Qwen3_5TextRotaryEmbedding(text_cfg).to(dev)

    vida_dir = os.path.join(WORKSPACE_DIR, "compressed_qwen35_4b", "vida")
    results = {"guard": guard, "layers": {}}

    for lid in (0, 3):
        b_type = text_cfg.layer_types[lid]
        ld = torch.load(os.path.join(vida_dir, f"layer_{lid:02d}.pt"), map_location="cpu", weights_only=False)

        # --- v1 ---
        with torch.device("meta"):
            dl_v1 = Qwen3_5DecoderLayer(text_cfg, lid)
        _load_layer_dict_to_gpu(dl_v1, ld, dev)
        dl_v1.eval()
        c1 = DynamicCache(config=text_cfg)

        x_pre = torch.randn((1, 16, text_cfg.hidden_size), device=dev, dtype=torch.float16) * 0.3
        p_pre = torch.arange(16, device=dev).view(1, 1, -1).expand(4, 1, -1)
        m_pre = create_causal_mask(config=text_cfg, inputs_embeds=x_pre, attention_mask=None, cache=c1, position_ids=p_pre[0]) if b_type == "full_attention" else create_recurrent_attention_mask(config=text_cfg, inputs_embeds=x_pre, attention_mask=None, cache=c1, position_ids=p_pre[0])
        pe_pre = rotary(x_pre, p_pre[1:])
        with torch.no_grad():
            _ = dl_v1(x_pre, position_embeddings=pe_pre, attention_mask=m_pre, position_ids=p_pre[0], cache=c1, use_cache=True)

        x_d = torch.randn((1, 1, text_cfg.hidden_size), device=dev, dtype=torch.float16) * 0.3
        p_d = torch.full((4, 1, 1), 16, device=dev, dtype=torch.long)
        pe_d = rotary(x_d, p_d[1:])

        def step_v1():
            if b_type == "full_attention" and c1.get_seq_length(lid) > 64:
                c1.layers[lid].keys = c1.layers[lid].keys[:, :, :16, :].contiguous()
                c1.layers[lid].values = c1.layers[lid].values[:, :, :16, :].contiguous()
            with torch.no_grad():
                dl_v1(x_d, position_embeddings=pe_d, attention_mask=None, position_ids=p_d[0], cache=c1, use_cache=True)

        ms_v1 = bench_cuda(step_v1, warmup=10, iters=40)
        del dl_v1, c1
        torch.cuda.empty_cache()

        # --- v2 (all 6 fused CUDA kernels + LoRA rank-4) ---
        with torch.device("meta"):
            dl_v2 = Qwen3_5DecoderLayer(text_cfg, lid)
        load_layer_v2_to_gpu(dl_v2, ld, dev, fuse_ops=True)
        dl_v2.eval()
        c2 = DynamicCache(config=text_cfg)
        m_pre2 = create_causal_mask(config=text_cfg, inputs_embeds=x_pre, attention_mask=None, cache=c2, position_ids=p_pre[0]) if b_type == "full_attention" else create_recurrent_attention_mask(config=text_cfg, inputs_embeds=x_pre, attention_mask=None, cache=c2, position_ids=p_pre[0])
        with torch.no_grad():
            _ = dl_v2(x_pre, position_embeddings=pe_pre, attention_mask=m_pre2, position_ids=p_pre[0], cache=c2, use_cache=True)

        def step_v2():
            if b_type == "full_attention" and c2.get_seq_length(lid) > 64:
                c2.layers[lid].keys = c2.layers[lid].keys[:, :, :16, :].contiguous()
                c2.layers[lid].values = c2.layers[lid].values[:, :, :16, :].contiguous()
            with torch.no_grad():
                dl_v2(x_d, position_embeddings=pe_d, attention_mask=None, position_ids=p_d[0], cache=c2, use_cache=True)

        ms_v2 = bench_cuda(step_v2, warmup=15, iters=60)

        # Medir tambien desglose de tiempo interno en v2 (attn vs mlp vs rmsnorm) y costo de LoRA U@V
        with torch.no_grad():
            ms_rms = bench_cuda(lambda: dl_v2.input_layernorm(x_d), warmup=10, iters=60)
            ms_mlp = bench_cuda(lambda: dl_v2.mlp(x_d), warmup=10, iters=60)
            if b_type == "linear_attention":
                ms_attn = bench_cuda(lambda: dl_v2.linear_attn(x_d, cache=c2, attention_mask=None), warmup=10, iters=60)
            else:
                def run_fa():
                    if c2.get_seq_length(lid) > 64:
                        c2.layers[lid].keys = c2.layers[lid].keys[:, :, :16, :].contiguous()
                        c2.layers[lid].values = c2.layers[lid].values[:, :, :16, :].contiguous()
                    dl_v2.self_attn(x_d, attention_mask=None, position_ids=p_d[0], cache=c2, position_embeddings=pe_d)
                ms_attn = bench_cuda(run_fa, warmup=10, iters=60)

        # Medir v2 desactivando temporalmente LoRA U,V para aislar el overhead exacto de PyTorch mm/addmm_!
        saved_uv = []
        for m in dl_v2.modules():
            if isinstance(m, VidaLinearV2):
                saved_uv.append((m, m.V_t_16, m.U_t_16))
                m.V_t_16 = None
                m.U_t_16 = None
        ms_v2_nolora = bench_cuda(step_v2, warmup=15, iters=60)
        for m, vt, ut in saved_uv:
            m.V_t_16 = vt
            m.U_t_16 = ut

        results["layers"][f"layer_{lid:02d}_{b_type}"] = {
            "ms_v1": round(ms_v1, 4),
            "ms_v2_with_lora": round(ms_v2, 4),
            "ms_v2_no_lora": round(ms_v2_nolora, 4),
            "lora_overhead_ms": round(ms_v2 - ms_v2_nolora, 4),
            "speedup_v2_vs_v1": round(ms_v1 / ms_v2, 3),
            "breakdown_v2_ms": {
                "2x_rmsnorm": round(2.0 * ms_rms, 4),
                "attn": round(ms_attn, 4),
                "mlp": round(ms_mlp, 4),
            },
        }
        del dl_v2, c2, ld
        torch.cuda.empty_cache()

    # --- lm_head real [248320, 2560]: INT4 v2 vs INT3 v1 (cabe uno a la vez bajo cap 737 MiB!) ---
    x_lm = torch.randn((1, 2560), device=dev, dtype=torch.float16)

    emb4 = torch.load(os.path.join(vida_dir, "embed_and_norm_int4.pt"), map_location="cpu", weights_only=False)["model.language_model.embed_tokens.weight"]
    emb4_gpu = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in emb4.items()}
    lm4 = FastInt4LmHead(emb4_gpu)
    ms_lm4 = bench_cuda(lambda: lm4.forward_b1(x_lm), warmup=10, iters=30)
    lm4_bytes = emb4["total_bytes"]
    del lm4, emb4_gpu, emb4
    torch.cuda.empty_cache()

    emb3 = torch.load(os.path.join(vida_dir, "embed_and_norm.pt"), map_location="cpu", weights_only=False)["model.language_model.embed_tokens.weight"]
    emb3_gpu = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in emb3.items()}
    assert _CUBIN_V1.ensure_loaded()
    ms_lm3 = bench_cuda(lambda: _CUBIN_V1.gemv_half2(emb3_gpu, x_lm), warmup=10, iters=30)
    lm3_bytes = emb3["total_bytes"]
    del emb3_gpu, emb3
    torch.cuda.empty_cache()

    results["lm_head_248320x2560"] = {
        "v1_int3_mib": round(lm3_bytes / 1048576.0, 2),
        "v1_int3_ms": round(ms_lm3, 4),
        "v1_int3_bw_gbps": round((lm3_bytes / 1e9) / (ms_lm3 / 1e3), 2),
        "v2_int4_mib": round(lm4_bytes / 1048576.0, 2),
        "v2_int4_ms": round(ms_lm4, 4),
        "v2_int4_bw_gbps": round((lm4_bytes / 1e9) / (ms_lm4 / 1e3), 2),
        "speedup_v2_int4_vs_v1_int3": round(ms_lm3 / ms_lm4, 3),
    }

    # Proyeccion transparente (24 * L0 + 8 * L3 + lm_head)
    l0 = results["layers"]["layer_00_linear_attention"]
    l3 = results["layers"]["layer_03_full_attention"]
    tot_v1 = 24 * l0["ms_v1"] + 8 * l3["ms_v1"] + ms_lm3
    tot_v2 = 24 * l0["ms_v2_with_lora"] + 8 * l3["ms_v2_with_lora"] + ms_lm4
    tot_v2_nolora = 24 * l0["ms_v2_no_lora"] + 8 * l3["ms_v2_no_lora"] + ms_lm4
    results["projected_32layer_resident_decode"] = {
        "note": "Suma exacta de mediciones GPU reales 24*L0 + 8*L3 + lm_head (bajo carga GPU compartida actual)",
        "v1_total_ms": round(tot_v1, 2),
        "v1_est_tok_s": round(1000.0 / tot_v1, 2),
        "v2_with_lora_total_ms": round(tot_v2, 2),
        "v2_with_lora_est_tok_s": round(1000.0 / tot_v2, 2),
        "v2_no_lora_total_ms": round(tot_v2_nolora, 2),
        "v2_no_lora_est_tok_s": round(1000.0 / tot_v2_nolora, 2),
        "lora_32layer_overhead_ms": round(tot_v2 - tot_v2_nolora, 2),
        "speedup_v2_vs_v1": round(tot_v1 / tot_v2, 3),
    }
    results["vram_after"] = vram_snapshot()

    out_p = os.path.join(WORKSPACE_DIR, "artifacts", "qwen35_v2_vs_v1_layer_speed.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("Saved:", out_p)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
