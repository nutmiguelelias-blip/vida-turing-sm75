"""
profile_decode_sm75.py - Perfilador exacto por subcomponente de 1 paso decode (B=1)
de Qwen/Qwen3.5-4B residente en GTX 1650 (sm_75).
"""
import json
import os
import time
import torch
import torch.nn.functional as F

from gpu_guard import WORKSPACE_DIR, configure_workspace_env, init_guarded_cuda, vram_snapshot
configure_workspace_env()

from transformers import AutoTokenizer, Qwen3_5TextConfig
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5RMSNorm,
    Qwen3_5TextRotaryEmbedding,
)
from vida_turing_1650 import (
    _CUBIN_RT,
    _load_layer_dict_to_gpu,
    _load_qwen35_index_and_config,
    vida_dequant_rows_cpu,
)


def main():
    guard = init_guarded_cuda(verbose=True)
    assert guard["mode"] == "resident_full", f"Se requiere VRAM libre >= 2800 MiB (actual: {guard})"
    dev = torch.device("cuda:0")
    snapshot_dir, cfg, _ = _load_qwen35_index_and_config()
    text_cfg = Qwen3_5TextConfig(**cfg["text_config"])
    text_cfg._attn_implementation = "sdpa"
    tok = AutoTokenizer.from_pretrained(snapshot_dir, local_files_only=True)
    vida_dir = os.path.join(WORKSPACE_DIR, "compressed_qwen35_4b", "vida")

    emb_dict = torch.load(os.path.join(vida_dir, "embed_and_norm.pt"), map_location="cpu", weights_only=False)
    embed_mod = emb_dict["model.language_model.embed_tokens.weight"]
    embed_mod_gpu = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in embed_mod.items()}
    final_norm = Qwen3_5RMSNorm(text_cfg.hidden_size, eps=text_cfg.rms_norm_eps).to(dev)
    final_norm.weight.data.copy_(emb_dict["model.language_model.norm.weight"]["tensor"].to(torch.float32))
    rotary = Qwen3_5TextRotaryEmbedding(text_cfg).to(dev)

    layers = []
    for lid in range(text_cfg.num_hidden_layers):
        ld = torch.load(os.path.join(vida_dir, f"layer_{lid:02d}.pt"), map_location="cpu", weights_only=False)
        with torch.device("meta"):
            dl = Qwen3_5DecoderLayer(text_cfg, lid)
        _load_layer_dict_to_gpu(dl, ld, dev)
        dl.eval()
        layers.append(dl)
        del ld

    cache = DynamicCache(config=text_cfg)
    prompt = "Explain briefly why Turing sm_75 supports INT8 dp4a and FP16 but lacks native BF16 tensor cores."
    ids = tok(prompt, return_tensors="pt").input_ids

    # Prefill 1 vez para poblar cache
    def run_step(cur_ids, past_len, measure=False):
        t = {}
        t0 = time.perf_counter()
        emb = vida_dequant_rows_cpu(embed_mod, cur_ids, out_dtype=torch.float16).to(dev)
        if measure:
            torch.cuda.synchronize()
            t["embed_ms"] = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        seq_len = emb.shape[1]
        p_ids = (torch.arange(seq_len, device=dev) + past_len).view(1, 1, -1).expand(4, 1, -1)
        mask_kw = {"config": text_cfg, "inputs_embeds": emb, "attention_mask": None, "cache": cache, "position_ids": p_ids[0]}
        c_masks = {
            "full_attention": create_causal_mask(**mask_kw),
            "linear_attention": create_recurrent_attention_mask(**mask_kw),
        }
        p_emb = rotary(emb, p_ids[1:])
        if measure:
            torch.cuda.synchronize()
            t["masks_rotary_ms"] = (time.perf_counter() - t0) * 1000.0

        h = emb
        lin_attn_ms = 0.0
        full_attn_ms = 0.0
        mlp_ms = 0.0
        norm_ms = 0.0
        with torch.no_grad():
            for lid, layer in enumerate(layers):
                btype = text_cfg.layer_types[lid]
                if not measure:
                    h = layer(h, position_embeddings=p_emb, attention_mask=c_masks[btype], position_ids=p_ids[0], cache=cache, use_cache=True)
                    continue
                res = h
                ta = time.perf_counter()
                h_n = layer.input_layernorm(h)
                torch.cuda.synchronize()
                norm_ms += (time.perf_counter() - ta) * 1000.0

                tb = time.perf_counter()
                if btype == "linear_attention":
                    h_att = layer.linear_attn(hidden_states=h_n, cache=cache, attention_mask=c_masks[btype])
                    torch.cuda.synchronize()
                    lin_attn_ms += (time.perf_counter() - tb) * 1000.0
                else:
                    h_att, _ = layer.self_attn(hidden_states=h_n, attention_mask=c_masks[btype], position_ids=p_ids[0], cache=cache, position_embeddings=p_emb)
                    torch.cuda.synchronize()
                    full_attn_ms += (time.perf_counter() - tb) * 1000.0
                h = res + h_att

                res = h
                tc = time.perf_counter()
                h_n2 = layer.post_attention_layernorm(h)
                torch.cuda.synchronize()
                norm_ms += (time.perf_counter() - tc) * 1000.0

                td = time.perf_counter()
                h_m = layer.mlp(h_n2)
                torch.cuda.synchronize()
                mlp_ms += (time.perf_counter() - td) * 1000.0
                h = res + h_m

            te = time.perf_counter()
            h_last_16 = final_norm(h[:, -1:, :]).to(torch.float16).reshape(1, -1)
            lg = _CUBIN_RT.gemv_half2(embed_mod_gpu, h_last_16).view(-1)
            next_tok = int(torch.argmax(lg).item())
            if measure:
                torch.cuda.synchronize()
                t["lm_head_ms"] = (time.perf_counter() - te) * 1000.0
                t["24x_linear_attn_ms"] = lin_attn_ms
                t["8x_full_attn_ms"] = full_attn_ms
                t["32x_mlp_ms"] = mlp_ms
                t["64x_rmsnorm_ms"] = norm_ms
                t["total_ms"] = sum(t.values())
        return next_tok, t

    # Prefill + 2 warmup decode + 8 measured decode
    nxt, _ = run_step(ids, 0, measure=False)
    past = ids.shape[1]
    for _ in range(2):
        nxt, _ = run_step(torch.tensor([[nxt]]), past, measure=False)
        past += 1

    samples = []
    for _ in range(8):
        nxt, prof = run_step(torch.tensor([[nxt]]), past, measure=True)
        past += 1
        samples.append(prof)

    avg = {k: round(sum(s[k] for s in samples) / len(samples), 3) for k in samples[0]}
    avg["est_tokens_per_sec"] = round(1000.0 / avg["total_ms"], 3)
    print(json.dumps(avg, indent=2))
    out_p = os.path.join(WORKSPACE_DIR, "artifacts", "decode_profile_baseline_sm75.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump({"avg_ms": avg, "vram": vram_snapshot()}, f, indent=2)
    print("Saved:", out_p)


if __name__ == "__main__":
    main()
