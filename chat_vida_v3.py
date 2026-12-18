"""
chat_vida_v3.py - Chat interactivo en vivo con Qwen/Qwen3.5-4B sobre VIDA-Turing v3 (GTX 1650 sm_75).

Uso:
  - Modo interactivo: .venv\\Scripts\\python.exe chat_vida_v3.py
  - Un solo prompt:   .venv\\Scripts\\python.exe chat_vida_v3.py --prompt "Explica CUDA en 3 lineas"
  - Opciones:         --max-new-tokens 160 --temp 0.6 --top-p 0.9 --greedy --think --force-streaming
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time

import psutil

from gpu_guard import (
    WORKSPACE_DIR,
    configure_workspace_env,
    init_guarded_cuda,
    vram_snapshot,
)

configure_workspace_env()

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen3_5TextConfig
from transformers.utils import logging as hf_logging
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5TextRotaryEmbedding,
)

hf_logging.set_verbosity_error()

from vida_cli import resolve_vida_checkpoint
from vida_turing_1650 import _load_qwen35_index_and_config
from vida_turing_v2 import FastInt4LmHead, FastQwen35RMSNorm, int4_dequant_rows
from vida_turing_v3 import _release_layer_v3_vram, load_layer_v3_to_gpu


class VidaV3ChatEngine:
    """Motor interactivo VIDA-Turing v3/v0.4 (E2b + FWHT_256 + INT4 embed/lm_head) con streaming token-a-token."""

    def __init__(
        self,
        v3_dir: str | None = None,
        force_streaming: bool = False,
        profile: str = "auto",
        embed_path: str | None = None,
    ):
        self.checkpoint_info = resolve_vida_checkpoint(
            profile=profile, weights_dir=v3_dir, embed_path=embed_path
        )
        v3_dir = self.checkpoint_info["weights_dir"]
        emb_path = self.checkpoint_info["embed_path"]
        self.weights_dir = v3_dir
        self.embed_path = emb_path
        self.profile_label = self.checkpoint_info["profile"]

        self.guard = init_guarded_cuda(free_threshold_mib=999999 if force_streaming else 2800, verbose=True)
        self.is_resident = (self.guard["mode"] == "resident_full")
        self.dev = torch.device("cuda:0")

        snapshot_dir, cfg, _ = _load_qwen35_index_and_config()
        self.text_cfg = Qwen3_5TextConfig(**cfg["text_config"])
        self.text_cfg._attn_implementation = "sdpa"
        self.n_layers = self.text_cfg.num_hidden_layers
        self.tok = AutoTokenizer.from_pretrained(snapshot_dir, local_files_only=True)

        assert os.path.exists(emb_path), f"Falta {emb_path}"
        assert os.path.exists(os.path.join(v3_dir, "layer_00.pt")), f"Faltan capas en {v3_dir}"

        t0 = time.perf_counter()
        emb_dict = torch.load(emb_path, map_location="cpu", weights_only=False)
        self.embed_mod_cpu = emb_dict["model.language_model.embed_tokens.weight"]
        norm_w_gpu = emb_dict["model.language_model.norm.weight"]["tensor"].to(device=self.dev, dtype=torch.float16).contiguous()
        self.final_norm = FastQwen35RMSNorm(norm_w_gpu, eps=self.text_cfg.rms_norm_eps)
        self.rotary = Qwen3_5TextRotaryEmbedding(self.text_cfg).to(self.dev)

        self.embed_mod_gpu = None
        self.lm_head_fast = None
        self.layers: list[torch.nn.Module] = []
        self.cpu_layers: list[dict] = []

        if self.is_resident:
            self.embed_mod_gpu = {k: (v.to(self.dev) if isinstance(v, torch.Tensor) else v) for k, v in self.embed_mod_cpu.items()}
            self.lm_head_fast = FastInt4LmHead(self.embed_mod_gpu)
            for lid in range(self.n_layers):
                ld = torch.load(os.path.join(v3_dir, f"layer_{lid:02d}.pt"), map_location="cpu", weights_only=False)
                with torch.device("meta"):
                    dl = Qwen3_5DecoderLayer(self.text_cfg, lid)
                load_layer_v3_to_gpu(dl, ld, self.dev, fuse_ops=True)
                dl.eval()
                self.layers.append(dl)
                del ld
            torch.cuda.synchronize()
        else:
            for lid in range(self.n_layers):
                ld = torch.load(os.path.join(v3_dir, f"layer_{lid:02d}.pt"), map_location="cpu", weights_only=False)
                if (psutil.virtual_memory().available / (1024 ** 3)) > 2.5:
                    for _, item in ld.items():
                        for mk, mv in item.items():
                            if isinstance(mv, torch.Tensor):
                                item[mk] = mv.pin_memory()
                self.cpu_layers.append(ld)

        self.pos_buf = torch.zeros((4, 1, 1), device=self.dev, dtype=torch.long)
        vs = vram_snapshot()
        print(
            f"[VIDA-Turing {self.profile_label} LISTO] weights={os.path.basename(self.weights_dir)} | "
            f"embed={os.path.basename(self.embed_path)} | modo={self.guard['mode']} | carga={time.perf_counter()-t0:.2f}s | "
            f"VRAM PyTorch={vs['torch_allocated_mib']} MiB | GPU libre={vs['nvidia_smi_free_mib']} MiB | "
            f"{vs['power_draw_w']:.1f}W {vs['temperature_c']}C"
        )

    def _embed(self, ids_cpu: torch.Tensor) -> torch.Tensor:
        if self.is_resident and self.embed_mod_gpu is not None:
            return int4_dequant_rows(self.embed_mod_gpu, ids_cpu, out_dtype=torch.float16)
        return int4_dequant_rows(self.embed_mod_cpu, ids_cpu, out_dtype=torch.float16).to(self.dev)

    def _lm_head_logits(self, h_last_16: torch.Tensor) -> torch.Tensor:
        if self.is_resident and self.lm_head_fast is not None:
            return self.lm_head_fast.forward_b1(h_last_16).view(-1).float()
        chunks = []
        for v0 in range(0, self.text_cfg.vocab_size, 32768):
            v1 = min(self.text_cfg.vocab_size, v0 + 32768)
            sub_gpu = {
                "format": "vida_int4",
                "packed_int4": self.embed_mod_cpu["packed_int4"][v0:v1].to(self.dev),
                "scales": self.embed_mod_cpu["scales"][v0:v1].to(self.dev),
                "M_orig": v1 - v0, "K_orig": self.embed_mod_cpu["K_orig"],
                "M_pad": v1 - v0, "K_pad": self.embed_mod_cpu["K_pad"],
                "group_size": self.embed_mod_cpu["group_size"],
            }
            chunks.append(FastInt4LmHead(sub_gpu).forward_b1(h_last_16).view(-1).float().cpu())
            del sub_gpu
            torch.cuda.empty_cache()
        return torch.cat(chunks, dim=0)

    def _sample(self, logits: torch.Tensor, temp: float, top_p: float, greedy: bool) -> int:
        if greedy or temp <= 0.0:
            return int(torch.argmax(logits).item())
        scaled = logits / temp
        probs = F.softmax(scaled, dim=-1)
        if 0.0 < top_p < 1.0:
            sorted_probs, sorted_idx = torch.sort(probs, descending=True)
            cdf = torch.cumsum(sorted_probs, dim=-1)
            mask = (cdf - sorted_probs) > top_p
            sorted_probs[mask] = 0.0
            sorted_probs /= sorted_probs.sum()
            pick = int(torch.multinomial(sorted_probs, num_samples=1).item())
            return int(sorted_idx[pick].item())
        return int(torch.multinomial(probs, num_samples=1).item())

    def format_messages(self, messages: list[dict], enable_thinking: bool = False) -> torch.Tensor:
        try:
            text = self.tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
            )
        except TypeError:
            text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.tok(text, return_tensors="pt").input_ids

    def format_prompt(self, user_text: str, system_prompt: str, enable_thinking: bool) -> torch.Tensor:
        return self.format_messages(
            [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_text}],
            enable_thinking=enable_thinking,
        )

    def generate_stream(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 160,
        temp: float = 0.6,
        top_p: float = 0.9,
        greedy: bool = False,
    ):
        """Generador que emite tuplas ('delta', texto) por token y al final ('done', stats_dict)."""
        cache = DynamicCache(config=self.text_cfg)
        prompt_len = int(input_ids.shape[1])
        stop_ids = {self.tok.eos_token_id}
        im_end = self.tok.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            stop_ids.add(im_end)

        with torch.no_grad():
            t_p0 = time.perf_counter()
            h = self._embed(input_ids)
            p_ids = torch.arange(prompt_len, device=self.dev).view(1, 1, -1).expand(4, 1, -1)
            mkw = {"config": self.text_cfg, "inputs_embeds": h, "attention_mask": None, "cache": cache, "position_ids": p_ids[0]}
            c_masks = {
                "full_attention": create_causal_mask(**mkw),
                "linear_attention": create_recurrent_attention_mask(**mkw),
            }
            pe = self.rotary(h, p_ids[1:])
            for lid in range(self.n_layers):
                if self.is_resident:
                    layer_mod = self.layers[lid]
                else:
                    with torch.device("meta"):
                        layer_mod = Qwen3_5DecoderLayer(self.text_cfg, lid)
                    load_layer_v3_to_gpu(layer_mod, self.cpu_layers[lid], self.dev, fuse_ops=True)
                    layer_mod.eval()
                h = layer_mod(h, position_embeddings=pe, attention_mask=c_masks[self.text_cfg.layer_types[lid]], position_ids=p_ids[0], cache=cache, use_cache=True)
                if not self.is_resident:
                    _release_layer_v3_vram(layer_mod)
                    del layer_mod
                    torch.cuda.empty_cache()

            logits = self._lm_head_logits(self.final_norm(h[:, -1:, :]).view(1, -1))
            next_tok = self._sample(logits, temp, top_p, greedy)
            torch.cuda.synchronize()
            prefill_ms = (time.perf_counter() - t_p0) * 1000.0

            gen_tokens = []
            emitted_len = 0
            t_dec_start = time.perf_counter()

            for step_i in range(max_new_tokens):
                if next_tok in stop_ids:
                    break
                gen_tokens.append(next_tok)
                decoded = self.tok.decode(gen_tokens, skip_special_tokens=True)
                if len(decoded) > emitted_len:
                    yield ("delta", decoded[emitted_len:])
                    emitted_len = len(decoded)

                if step_i + 1 >= max_new_tokens:
                    break

                h = self._embed(torch.tensor([[next_tok]], dtype=torch.long))
                self.pos_buf.fill_(prompt_len + step_i)
                p_emb = self.rotary(h, self.pos_buf[1:])
                p0 = self.pos_buf[0]
                for lid in range(self.n_layers):
                    if self.is_resident:
                        layer_mod = self.layers[lid]
                    else:
                        with torch.device("meta"):
                            layer_mod = Qwen3_5DecoderLayer(self.text_cfg, lid)
                        load_layer_v3_to_gpu(layer_mod, self.cpu_layers[lid], self.dev, fuse_ops=True)
                        layer_mod.eval()
                    h = layer_mod(h, position_embeddings=p_emb, attention_mask=None, position_ids=p0, cache=cache, use_cache=True)
                    if not self.is_resident:
                        _release_layer_v3_vram(layer_mod)
                        del layer_mod
                        torch.cuda.empty_cache()
                logits = self._lm_head_logits(self.final_norm(h).view(1, -1))
                next_tok = self._sample(logits, temp, top_p, greedy)

            torch.cuda.synchronize()
            dec_s = max(time.perf_counter() - t_dec_start, 1e-6)

        n_gen = len(gen_tokens)
        tok_s = (max(n_gen - 1, 1) / dec_s) if n_gen > 1 else (1000.0 / prefill_ms)
        del cache
        torch.cuda.empty_cache()
        yield (
            "done",
            {
                "text": self.tok.decode(gen_tokens, skip_special_tokens=True),
                "prompt_tokens": prompt_len,
                "generated_tokens": n_gen,
                "prefill_ms": round(prefill_ms, 1),
                "decode_tok_s": round(tok_s, 2),
                "mode": self.guard["mode"],
                "vram": vram_snapshot(),
            },
        )

    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 160,
        temp: float = 0.6,
        top_p: float = 0.9,
        greedy: bool = False,
        stream_stdout: bool = True,
    ) -> dict:
        stats = None
        for kind, payload in self.generate_stream(input_ids, max_new_tokens=max_new_tokens, temp=temp, top_p=top_p, greedy=greedy):
            if kind == "delta" and stream_stdout:
                sys.stdout.write(payload)
                sys.stdout.flush()
            elif kind == "done":
                stats = payload
        if stream_stdout:
            sys.stdout.write("\n")
            sys.stdout.flush()
        return stats


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chat local en vivo con Qwen3.5-4B sobre VIDA-Turing v0.4.2 / v3 (GTX 1650)")
    parser.add_argument(
        "--profile",
        choices=("auto", "v4.1", "v4", "antivida", "v3"),
        default="auto",
        help="Perfil de pesos: auto (prefiere vida_v4_cal_v2 / vida_v4 con fallback a vida_v3), v4.1, v4, antivida, o v3",
    )
    parser.add_argument("--weights-dir", default=None, help="Directorio explicito de capas comprimidas (anula --profile)")
    parser.add_argument("--v3-dir", default=None, help="Alias legado de --weights-dir (compatibilidad v3)")
    parser.add_argument("--embed-path", default=None, help="Ruta explicita a embed_and_norm_int4[_v4].pt")
    parser.add_argument("--prompt", type=str, default=None, help="Ejecuta un solo prompt y sale")
    parser.add_argument("--system", type=str, default="Eres un asistente tecnico claro, util y conciso.")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temp", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--think", action="store_true", help="Activa modo razonamiento <think> de Qwen3.5")
    parser.add_argument("--force-streaming", action="store_true", help="Fuerza <= 730 MiB VRAM")
    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()

    chosen_dir = args.weights_dir or args.v3_dir
    engine = VidaV3ChatEngine(
        v3_dir=chosen_dir,
        force_streaming=args.force_streaming,
        profile=args.profile,
        embed_path=args.embed_path,
    )

    if args.prompt is not None:
        ids = engine.format_prompt(args.prompt, args.system, enable_thinking=args.think)
        print(f"\n[Qwen3.5-4B · VIDA-Turing {engine.profile_label}]")
        stats = engine.generate(ids, max_new_tokens=args.max_new_tokens, temp=args.temp, top_p=args.top_p, greedy=args.greedy, stream_stdout=True)
        print(
            f"\n[{stats['mode']} | {stats['generated_tokens']} tokens | prefill {stats['prefill_ms']} ms | "
            f"{stats['decode_tok_s']} tok/s | VRAM {stats['vram']['torch_max_allocated_mib']} MiB | "
            f"{stats['vram']['power_draw_w']:.1f}W {stats['vram']['temperature_c']}C]"
        )
        return

    print(f"\n=== Chat Local Qwen3.5-4B · VIDA-Turing {engine.profile_label} (GTX 1650 sm_75) ===")
    print("Escribe tu pregunta y pulsa Enter. Escribe 'salir' o Ctrl+C para terminar.\n")
    while True:
        try:
            user_msg = input("Tu> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nHasta luego.")
            break
        if not user_msg:
            continue
        if user_msg.lower() in ("salir", "exit", "quit", "/exit"):
            print("Hasta luego.")
            break
        ids = engine.format_prompt(user_msg, args.system, enable_thinking=args.think)
        sys.stdout.write(f"VIDA-{engine.profile_label}> ")
        sys.stdout.flush()
        stats = engine.generate(ids, max_new_tokens=args.max_new_tokens, temp=args.temp, top_p=args.top_p, greedy=args.greedy, stream_stdout=True)
        print(
            f"  [{stats['mode']} | {stats['generated_tokens']} tok | {stats['decode_tok_s']} tok/s | "
            f"VRAM {stats['vram']['torch_allocated_mib']} MiB | {stats['vram']['power_draw_w']:.1f}W {stats['vram']['temperature_c']}C]\n"
        )


if __name__ == "__main__":
    main()
