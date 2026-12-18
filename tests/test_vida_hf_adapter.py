"""
tests/test_vida_hf_adapter.py - Comprehensive test suite for VIDA-Turing v0.4 Paso 2:
  1. Cross-arch compilation via NVRTC + ptxas (sm_75, sm_86, sm_89, sm_90 -> 0 spills) + PTX JIT fallback.
  2. VidaLinearGeneric & FastInt4LmHead numerical parity vs FP32 reference for:
     - K % 256 == 0 (e.g. 2560, 4096) AND odd K % 256 != 0 (384, 640, 1100)
     - Even and odd out_features (M)
     - With and without bias
     - B=1 (fast GEMV), B=3 (multi-row GEMV), B=12 (unpack + GEMM prefill)
     - Optional h_rot activation-weighted calibration and lora_rank > 0
  3. Full HuggingFace AutoModelForCausalLM conversion + forward + KV-cached generate + save/reload
     + streaming safetensors roundtrip (zero downloads!) for:
     - LlamaForCausalLM (canonical + odd dims 384/640)
     - Qwen2ForCausalLM (with QKV biases)
     - Gemma2ForCausalLM (tied embeddings + embed_scale + logit softcapping)
     - MistralForCausalLM (Mistral/Nemotron-style GQA)

Usage:
  CPU-only (safe during GPU lock — ZERO torch.cuda / nvidia-smi calls!):
    python tests/test_vida_hf_adapter.py --cpu-only

  Full CUDA + CPU suite (run after GPU lock release; enforces gpu_guard.init_guarded_cuda):
    python tests/test_vida_hf_adapter.py --cuda --out artifacts/vida_v4_hf_adapter_verify.json
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import tempfile
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vida_compiler import (
    VidaCubinRuntime,
    compile_bundle,
    cross_compile_matrix,
    get_vida_runtime,
)
from vida_hf_adapter import (
    FastInt4LmHead,
    VidaInt4Embedding,
    VidaLinearGeneric,
    VidaMoEExpertsGeneric,
    compress_moe_3d_tensor,
    compute_hessian_rot,
    load_vida_hf_checkpoint,
    quantize_hf_model_in_place,
    save_vida_hf_checkpoint,
    stream_compress_hf_safetensors,
    verify_architectures,
)


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().cpu()
    bf = b.detach().float().cpu()
    return float(torch.norm(af - bf) / torch.norm(bf).clamp(min=1e-8))


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().cpu().reshape(1, -1)
    bf = b.detach().float().cpu().reshape(1, -1)
    return float(F.cosine_similarity(af, bf).item())


# =============================================================================
# 1. CPU-Only Tests (ZERO CUDA / GPU calls!)
# =============================================================================


def run_test_multiarch_ptxas_compilation() -> dict[str, Any]:
    """Verify sm_75, sm_86, sm_89, sm_90 compile cleanly with 0 spills, cache hit works, and PTX JIT fallback triggers on future arch."""
    archs = ["sm_75", "sm_86", "sm_89", "sm_90"]
    report = cross_compile_matrix(archs=archs, bundles=["v3", "v2"], force_recompile=False)
    assert report["all_cubin_ok"], f"Some archs failed cubin compilation: {report}"
    assert report["all_zero_spills"], f"Spills detected in ptxas output!"

    for arch in archs:
        v3_res = report["results"][arch]["v3"]
        v2_res = report["results"][arch]["v2"]
        assert v3_res["zero_spills"] and v3_res["ptxas_supported"]
        assert v2_res["zero_spills"] and v2_res["ptxas_supported"]
        for kname in ("fwht_256_sm75", "vida_e2b_gemv_v3_sm75", "vida_e2b_unpack_to_half_sm75"):
            assert kname in v3_res["kernels"], f"Missing kernel {kname} for {arch}"
            assert v3_res["kernels"][kname]["registers"] > 0
            assert v3_res["kernels"][kname]["zero_spills"]

    # Verify cache hit on immediate re-invocation
    hit_res = compile_bundle("v3", target_arch="sm_86", force_recompile=False)
    assert hit_res.cache_hit, "Expected cache hit on cached sm_86 cubin!"

    # Verify graceful PTX JIT fallback on a hypothetical future arch (sm_150) in a temp cache dir
    with tempfile.TemporaryDirectory() as tmpc:
        fut = compile_bundle("v3", target_arch="sm_150", cache_dir=tmpc, require_zero_spills=False)
        assert not fut.ptxas_supported, "sm_150 should not be natively supported by current ptxas"
        assert fut.jit_fallback_required, "sm_150 should trigger PTX JIT fallback flag"
        assert pathlib.Path(fut.ptx_path).exists() and fut.ptx_bytes > 1000
        assert fut.cubin_path is None

    return {
        "archs_verified": archs,
        "all_zero_spills": True,
        "cache_hit_verified": True,
        "future_arch_ptx_fallback_verified": True,
    }


def run_test_vida_linear_parity_cpu() -> dict[str, Any]:
    """Verify VidaLinearGeneric & FastInt4LmHead on CPU for 256-multiple and odd K, with/without bias, B=1/3/12, h_rot, LoRA."""
    torch.manual_seed(12345)
    cases = [
        (128, 512, False, 0),
        (128, 512, True, 0),
        (193, 384, True, 0),   # odd M AND odd K!
        (128, 640, False, 0),
        (96, 1100, True, 0),
        (128, 384, True, 4),   # odd K + LoRA rank 4!
    ]
    max_err = 0.0
    for M, K, use_bias, lora_r in cases:
        lin = nn.Linear(K, M, bias=use_bias).eval()
        vlin = VidaLinearGeneric.from_linear(lin, lora_rank=lora_r, device="cpu", compute_device="cpu")
        w_ref = vlin.dequantize_weight(torch.float32)
        b_ref = vlin.bias.float() if vlin.bias is not None else None
        for B in (1, 3, 12):
            x = torch.randn((B, K), dtype=torch.float32) * 0.5
            with torch.no_grad():
                y_vida = vlin(x)
                y_ref = F.linear(x, w_ref, b_ref)
            err = _rel_l2(y_vida, y_ref)
            max_err = max(max_err, err)
            assert err < 1e-4, f"CPU VidaLinear parity failed (M={M}, K={K}, bias={use_bias}, lora={lora_r}, B={B}): {err}"

    # Verify h_rot activation-weighted calibration lowers weighted output error on skewed channels
    M, K = 128, 512
    W = torch.randn((M, K), dtype=torch.float32) * 0.05
    # Create skewed activation distribution along rotated basis
    X_cal = torch.randn((64, K), dtype=torch.float32)
    scale_vec = torch.ones(K)
    scale_vec[:64] = 8.0
    from vida_hf_adapter import fwht_256_torch
    # Construct activations whose rotated coordinates have strong energy on first 64 cols
    X_rot_cal = torch.randn((64, K), dtype=torch.float32) * scale_vec
    X_cal = fwht_256_torch(X_rot_cal)
    h_rot = (X_rot_cal ** 2).mean(dim=0)

    lin_cal = nn.Linear(K, M, bias=False)
    lin_cal.weight.data.copy_(W)
    v_unw = VidaLinearGeneric.from_linear(lin_cal, device="cpu", compute_device="cpu")
    v_cal = VidaLinearGeneric.from_linear(lin_cal, h_rot=h_rot, device="cpu", compute_device="cpu")
    with torch.no_grad():
        y_true = F.linear(X_cal, W)
        err_unw = _rel_l2(v_unw(X_cal), y_true)
        err_cal = _rel_l2(v_cal(X_cal), y_true)
    assert err_cal < err_unw, f"Expected h_rot calibration to improve weighted error: cal={err_cal} vs unw={err_unw}"

    # Verify FastInt4LmHead on CPU for both K=512 and odd K=384
    for K_lm, use_bias in ((512, False), (384, True)):
        lm = nn.Linear(K_lm, 257, bias=use_bias).eval()
        flm = FastInt4LmHead.from_linear(lm, device="cpu", compute_device="cpu")
        w_lm_ref = flm.dequantize_weight(torch.float32)
        b_lm_ref = flm.bias.float() if flm.bias is not None else None
        for B in (1, 3, 12):
            x = torch.randn((B, K_lm), dtype=torch.float32) * 0.5
            err = _rel_l2(flm(x), F.linear(x, w_lm_ref, b_lm_ref))
            assert err < 1e-4, f"CPU FastInt4LmHead failed (K={K_lm}, B={B}): {err}"

    return {
        "cases_tested": len(cases),
        "max_rel_l2": round(max_err, 8),
        "h_rot_err_unweighted": round(err_unw, 6),
        "h_rot_err_calibrated": round(err_cal, 6),
        "h_rot_improved": True,
    }


def run_test_hf_models_cpu() -> dict[str, Any]:
    """Verify full HF AutoModelForCausalLM conversion + generate + save/reload + streaming safetensors on CPU."""
    from transformers import AutoModelForCausalLM, Gemma2Config, Qwen2Config

    arch_res = verify_architectures(device="cpu", use_gpu_guard=False)
    assert arch_res["all_passed"], f"CPU verify_architectures failed: {arch_res}"

    # Verify bpw range ~3.2-3.5 on all 4 canonical 256-multiple architectures
    for name in ("llama", "qwen2", "gemma2", "mistral_nemotron"):
        info = arch_res["architectures"][name]
        assert 3.15 <= info["quantized_bpw"] <= 3.55, f"{name} bpw out of range: {info['quantized_bpw']}"
        assert abs(info["e2b_bpw"] - 3.2031) < 0.01, f"{name} e2b_bpw mismatch: {info['e2b_bpw']}"

    # Verify streaming safetensors compression -> load_vida_hf_checkpoint roundtrip (Qwen2 w/ biases + Gemma2 w/ tied emb)
    streaming_results = {}
    for name, cfg in (
        (
            "qwen2_stream",
            Qwen2Config(
                vocab_size=256, hidden_size=512, intermediate_size=1024,
                num_hidden_layers=1, num_attention_heads=8, num_key_value_heads=4, tie_word_embeddings=False,
            ),
        ),
        (
            "gemma2_stream_tied",
            Gemma2Config(
                vocab_size=256, hidden_size=384, intermediate_size=640,
                num_hidden_layers=1, num_attention_heads=6, num_key_value_heads=2, head_dim=64, tie_word_embeddings=True,
            ),
        ),
    ):
        torch.manual_seed(777)
        orig = AutoModelForCausalLM.from_config(cfg).eval()
        with tempfile.TemporaryDirectory() as tmp_src, tempfile.TemporaryDirectory() as tmp_out:
            orig.save_pretrained(tmp_src, safe_serialization=True)
            man = stream_compress_hf_safetensors(
                model_dir=tmp_src,
                out_dir=tmp_out,
                min_params=32768,
                compress_lm_head_int4=True,
                device="cpu",
                use_gpu_guard=False,
                verbose=False,
            )
            loaded = load_vida_hf_checkpoint(tmp_out, device="cpu")
            # Compare against in-place quantized copy of orig
            quantize_hf_model_in_place(orig, min_params=32768, compress_lm_head_int4=True, device="cpu")
            inp = torch.tensor([[1, 5, 9, 13]], dtype=torch.long)
            with torch.no_grad():
                y_in = orig(inp, use_cache=False).logits.float()
                y_st = loaded(inp, use_cache=False).logits.float()
                g_in = orig.generate(inp, max_new_tokens=4, do_sample=False, use_cache=True, pad_token_id=0)
                g_st = loaded.generate(inp, max_new_tokens=4, do_sample=False, use_cache=True, pad_token_id=0)
            rel = _rel_l2(y_st, y_in)
            assert rel < 1e-5, f"{name} streaming vs in-place mismatch: {rel}"
            assert torch.equal(g_in, g_st), f"{name} streaming generate mismatch!"
            streaming_results[name] = {
                "quantized_layers": man["stats"]["quantized_layers_count"],
                "quantized_bpw": man["stats"]["quantized_bpw"],
                "rel_l2_vs_inplace": round(rel, 8),
                "generate_exact_match": True,
            }

    return {
        "architectures": arch_res["architectures"],
        "streaming_safetensors": streaming_results,
    }


def run_test_rotated_gptq_cpu() -> dict[str, Any]:
    """Verify Rotated-GPTQ (Cholesky in H_256 domain, 0 extra bytes) in VidaLinearGeneric & quantize_hf_model_in_place on CPU."""
    from transformers import AutoModelForCausalLM, LlamaConfig

    torch.manual_seed(2026041)
    # 1. Layer-level test on both 256-multiple K=512 and odd padded K=384 (K_pad=512)
    layer_report = {}
    for label, M, K in (("k512", 128, 512), ("k384_odd", 129, 384)):
        # Correlated low-rank + noise activations so off-diagonal Hessian structure is meaningful
        latent = torch.randn((512, 32), dtype=torch.float32)
        proj = torch.randn((32, K), dtype=torch.float32) * 0.5
        X_cal = latent @ proj + torch.randn((512, K), dtype=torch.float32) * 0.25
        X_val = torch.randn((128, 32), dtype=torch.float32) @ proj + torch.randn((128, K), dtype=torch.float32) * 0.25

        lin = nn.Linear(K, M, bias=True).eval()
        H_rot, _ = compute_hessian_rot(X_cal, device="cpu")

        v_zero = VidaLinearGeneric.from_linear(lin, device="cpu", compute_device="cpu")
        v_gptq = VidaLinearGeneric.from_linear(lin, H_rot=H_rot, gptq_damp=0.25, device="cpu", compute_device="cpu")
        v_blk = VidaLinearGeneric.from_linear(
            lin, H_rot=H_rot, gptq_damp=0.25, gptq_block_diag=True, device="cpu", compute_device="cpu"
        )

        # Exact 0 extra bytes!
        assert v_gptq.total_bytes == v_zero.total_bytes, f"GPTQ extra bytes! {v_gptq.total_bytes} vs {v_zero.total_bytes}"
        assert v_blk.total_bytes == v_zero.total_bytes

        with torch.no_grad():
            y_true = lin(X_val)
            y_zero = v_zero(X_val)
            y_gptq = v_gptq(X_val)
            y_blk = v_blk(X_val)
            # Exact parity vs dequantized weight
            par_gptq = _rel_l2(y_gptq, F.linear(X_val, v_gptq.dequantize_weight(torch.float32), v_gptq.bias.float()))

        err_zero = _rel_l2(y_zero, y_true)
        err_gptq = _rel_l2(y_gptq, y_true)
        err_blk = _rel_l2(y_blk, y_true)
        assert par_gptq < 1e-4, f"Rotated-GPTQ forward/dequant parity mismatch: {par_gptq}"
        assert err_gptq < err_zero, f"Rotated-GPTQ did not improve over zero-shot on {label}: {err_gptq} vs {err_zero}"
        assert err_blk < err_zero, f"Block-diag Rotated-GPTQ did not improve over zero-shot on {label}: {err_blk} vs {err_zero}"
        layer_report[label] = {
            "zero_shot_rel_l2": round(err_zero, 6),
            "rotated_gptq_rel_l2": round(err_gptq, 6),
            "block256_gptq_rel_l2": round(err_blk, 6),
            "zero_extra_bytes": True,
        }

    # 2. End-to-end quantize_hf_model_in_place(..., calibration_inputs=...) on odd-dim LlamaForCausalLM
    cfg = LlamaConfig(
        vocab_size=256, hidden_size=384, intermediate_size=512,
        num_hidden_layers=1, num_attention_heads=6, num_key_value_heads=2, tie_word_embeddings=False,
    )
    torch.manual_seed(4242)
    base_model = AutoModelForCausalLM.from_config(cfg).eval()
    import copy
    m_zero = copy.deepcopy(base_model)
    m_gptq = copy.deepcopy(base_model)

    cal_ids = torch.randint(1, 250, (8, 32), dtype=torch.long)
    val_ids = torch.randint(1, 250, (2, 24), dtype=torch.long)

    s_zero = quantize_hf_model_in_place(m_zero, min_params=32768, compress_lm_head_int4=False, device="cpu")
    s_gptq = quantize_hf_model_in_place(
        m_gptq, min_params=32768, compress_lm_head_int4=False, device="cpu",
        calibration_inputs=cal_ids, gptq_damp=0.50,
    )
    assert s_gptq["num_e2b_rotated_gptq"] == s_gptq["num_e2b_quantized"] > 0
    assert s_gptq["quantized_bytes"] == s_zero["quantized_bytes"]

    with torch.no_grad():
        logits_fp = base_model(val_ids, use_cache=False).logits.float()
        logits_z = m_zero(val_ids, use_cache=False).logits.float()
        logits_g = m_gptq(val_ids, use_cache=False).logits.float()
    err_m_zero = _rel_l2(logits_z, logits_fp)
    err_m_gptq = _rel_l2(logits_g, logits_fp)
    assert err_m_gptq < err_m_zero, f"Model Rotated-GPTQ failed to beat zero-shot: {err_m_gptq} vs {err_m_zero}"

    return {
        "layers": layer_report,
        "llama_odd_model": {
            "num_e2b_rotated_gptq": s_gptq["num_e2b_rotated_gptq"],
            "zero_shot_logit_rel_l2": round(err_m_zero, 6),
            "rotated_gptq_logit_rel_l2": round(err_m_gptq, 6),
            "zero_extra_bytes": True,
        },
    }


def run_test_multimodal_tied_moe_cli_cpu() -> dict[str, Any]:
    """
    Verify:
      (A) Multimodal Qwen3_5ForConditionalGeneration streaming (model.language_model.* + text_only extraction)
      (B) Tied VidaInt4Embedding streaming on Gemma2 (shared buffer pointer + embed_scale preserved)
      (C) 3D stacked MoE expert tensor compression, routing, GPTQ, and safetensors streaming
      (D) v0.4 CLI checkpoint profile resolution (vida_cli / chat_vida_v3 / vida_server, zero nvidia-smi!)
    """
    from safetensors.torch import save_file as sf_save
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, Gemma2Config, Qwen3_5Config

    # (A) Multimodal ForConditionalGeneration (model.language_model.* + model.visual.*)
    q35_cfg = Qwen3_5Config(
        text_config=dict(
            vocab_size=256, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, head_dim=64,
            linear_conv_kernel_dim=4, linear_key_head_dim=64, linear_value_head_dim=64,
            linear_num_key_heads=2, linear_num_value_heads=4,
            layer_types=["linear_attention", "full_attention"],
            tie_word_embeddings=True,
        ),
        vision_config=dict(
            depth=1, hidden_size=128, intermediate_size=256, num_heads=4,
            out_hidden_size=256, patch_size=14, temporal_patch_size=2,
            spatial_merge_size=2, num_position_embeddings=64,
        ),
        tie_word_embeddings=True,
    )
    torch.manual_seed(3501)
    mm_model = AutoModelForImageTextToText.from_config(q35_cfg).eval()
    inp_mm = torch.tensor([[1, 7, 15, 29]], dtype=torch.long)

    with tempfile.TemporaryDirectory() as tmp_src, tempfile.TemporaryDirectory() as tmp_full, tempfile.TemporaryDirectory() as tmp_txt:
        mm_model.save_pretrained(tmp_src, safe_serialization=True)

        # Full multimodal streaming (preserves model.language_model.* + model.visual.* + shared tied INT4 emb)
        man_full = stream_compress_hf_safetensors(
            model_dir=tmp_src, out_dir=tmp_full, min_params=16384,
            compress_lm_head_int4=True, compress_tied_embeddings=True,
            text_only=False, device="cpu", use_gpu_guard=False, verbose=False,
        )
        assert man_full["auto_model_class"] == "AutoModelForImageTextToText"
        assert man_full["stats"]["tied_embeddings_int4_shared"] is True
        lm_layers = [k for k in man_full["quantized_layers"] if k.startswith("model.language_model.")]
        assert len(lm_layers) > 0, "Expected model.language_model.* layers to be quantized!"

        loaded_full = load_vida_hf_checkpoint(tmp_full, device="cpu")
        assert isinstance(loaded_full.get_input_embeddings(), VidaInt4Embedding)
        assert isinstance(loaded_full.get_output_embeddings(), FastInt4LmHead)
        assert (
            loaded_full.get_input_embeddings().packed_int4.data_ptr()
            == loaded_full.get_output_embeddings().packed_int4.data_ptr()
        ), "Expected shared INT4 buffer between tied embed_tokens and lm_head!"
        with torch.no_grad():
            y_mm = loaded_full(input_ids=inp_mm, use_cache=False).logits
        assert y_mm.shape == (1, 4, 256) and torch.isfinite(y_mm).all()

        # Text-only extraction from multimodal ForConditionalGeneration -> pure AutoModelForCausalLM
        man_txt = stream_compress_hf_safetensors(
            model_dir=tmp_src, out_dir=tmp_txt, min_params=16384,
            compress_lm_head_int4=True, compress_tied_embeddings=True,
            text_only=True, device="cpu", use_gpu_guard=False, verbose=False,
        )
        assert man_txt["text_only_extracted"] is True
        assert man_txt["auto_model_class"] == "AutoModelForCausalLM"
        loaded_txt = load_vida_hf_checkpoint(tmp_txt, device="cpu")
        with torch.no_grad():
            y_txt = loaded_txt(input_ids=inp_mm, use_cache=False).logits
        assert _rel_l2(y_txt, y_mm) < 1e-4, f"Text-only extracted logits differ from full multimodal: {_rel_l2(y_txt, y_mm)}"

    # (B) Tied VidaInt4Embedding streaming on Gemma2 (embed_scale preserved!)
    g2_cfg = Gemma2Config(
        vocab_size=256, hidden_size=384, intermediate_size=640,
        num_hidden_layers=1, num_attention_heads=6, num_key_value_heads=2, head_dim=64, tie_word_embeddings=True,
    )
    torch.manual_seed(20262)
    g2_orig = AutoModelForCausalLM.from_config(g2_cfg).eval()
    with tempfile.TemporaryDirectory() as tmp_src, tempfile.TemporaryDirectory() as tmp_out:
        g2_orig.save_pretrained(tmp_src, safe_serialization=True)
        man_g2 = stream_compress_hf_safetensors(
            model_dir=tmp_src, out_dir=tmp_out, min_params=32768,
            compress_lm_head_int4=True, compress_tied_embeddings=True,
            device="cpu", use_gpu_guard=False, verbose=False,
        )
        assert man_g2["stats"]["tied_embeddings_int4_shared"] is True
        assert "model.embed_tokens.weight" not in man_g2["raw_params"]
        g2_loaded = load_vida_hf_checkpoint(tmp_out, device="cpu")
        assert isinstance(g2_loaded.model.embed_tokens, VidaInt4Embedding)
        assert g2_loaded.model.embed_tokens.embed_scale is not None
        assert g2_loaded.model.embed_tokens.packed_int4.data_ptr() == g2_loaded.lm_head.packed_int4.data_ptr()

        quantize_hf_model_in_place(
            g2_orig, min_params=32768, compress_lm_head_int4=True, compress_tied_embeddings=True, device="cpu"
        )
        with torch.no_grad():
            y_g2_st = g2_loaded(inp_mm, use_cache=False).logits.float()
            y_g2_in = g2_orig(inp_mm, use_cache=False).logits.float()
            g_g2_st = g2_loaded.generate(inp_mm, max_new_tokens=4, do_sample=False, use_cache=True, pad_token_id=0)
            g_g2_in = g2_orig.generate(inp_mm, max_new_tokens=4, do_sample=False, use_cache=True, pad_token_id=0)
        g2_rel = _rel_l2(y_g2_st, y_g2_in)
        assert g2_rel < 1e-4 and torch.equal(g_g2_st, g_g2_in), f"Gemma2 tied INT4 stream mismatch: {g2_rel}"

    # (C) 3D Stacked MoE Expert Tensor [E, M, K] (even & odd K + routing + Rotated-GPTQ + streaming)
    torch.manual_seed(3535)
    W_moe = torch.randn((4, 256, 512), dtype=torch.float32) * 0.04
    W_moe_odd = torch.randn((4, 193, 384), dtype=torch.float32) * 0.04
    moe_even = VidaMoEExpertsGeneric.from_tensor(W_moe, device="cpu", compute_device="cpu")
    moe_odd = VidaMoEExpertsGeneric.from_tensor(W_moe_odd, device="cpu", compute_device="cpu")
    assert abs(moe_even.bpw - 3.203125) < 1e-4

    x_m = torch.randn((6, 512), dtype=torch.float32) * 0.5
    topk_ids = torch.tensor([[0, 2], [1, 3], [0, 1], [2, 3], [1, 0], [3, 2]], dtype=torch.long)
    topk_wts = torch.full((6, 2), 0.5, dtype=torch.float32)
    y_routed = moe_even.forward_routed(x_m, topk_ids, topk_wts)
    y_ref = torch.zeros((6, 256), dtype=torch.float32)
    for t_i in range(6):
        for s_i in range(2):
            e_id = int(topk_ids[t_i, s_i].item())
            y_ref[t_i] += topk_wts[t_i, s_i] * F.linear(x_m[t_i : t_i + 1], moe_even.dequantize_expert(e_id))[0]
    moe_err = _rel_l2(y_routed, y_ref)
    assert moe_err < 1e-4, f"3D MoE routed parity mismatch: {moe_err}"

    x_mo = torch.randn((3, 384), dtype=torch.float32) * 0.5
    assert _rel_l2(moe_odd.forward_expert(2, x_mo), F.linear(x_mo, moe_odd.dequantize_expert(2))) < 1e-4

    # Streaming 3D MoE tensor detection inside safetensors
    with tempfile.TemporaryDirectory() as tmp_src, tempfile.TemporaryDirectory() as tmp_out:
        from transformers import LlamaConfig
        lcfg = LlamaConfig(
            vocab_size=256, hidden_size=256, intermediate_size=512,
            num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
        )
        lm_base = AutoModelForCausalLM.from_config(lcfg).eval()
        lm_base.save_pretrained(tmp_src, safe_serialization=True)
        # Inject a 3D stacked MoE expert tensor into model.safetensors
        sd_st = {}
        from safetensors import safe_open as _so
        with _so(os.path.join(tmp_src, "model.safetensors"), framework="pt", device="cpu") as h:
            for kk in h.keys():
                sd_st[kk] = h.get_tensor(kk)
        sd_st["model.layers.0.mlp.experts.down_proj.weight"] = W_moe
        sf_save(sd_st, os.path.join(tmp_src, "model.safetensors"))

        man_moe = stream_compress_hf_safetensors(
            model_dir=tmp_src, out_dir=tmp_out, min_params=32768,
            compress_3d_moe=True, device="cpu", use_gpu_guard=False, verbose=False,
        )
        assert man_moe["stats"]["num_3d_moe_quantized"] == 1
        moe_entry = man_moe["quantized_layers"]["model.layers.0.mlp.experts.down_proj"]
        assert moe_entry["format"] == "vida_e2b_moe_3d" and moe_entry["num_experts"] == 4
        assert abs(moe_entry["bpw"] - 3.203125) < 1e-3

    # (D) v0.4 CLI checkpoint resolution (pure filesystem, ZERO nvidia-smi!)
    from vida_cli import resolve_vida_checkpoint
    from chat_vida_v3 import build_arg_parser as chat_parser_fn
    from vida_server import build_arg_parser as srv_parser_fn

    with tempfile.TemporaryDirectory() as fake_ws:
        croot = pathlib.Path(fake_ws) / "compressed_qwen35_4b"
        (croot / "vida").mkdir(parents=True)
        (croot / "vida" / "embed_and_norm_int4.pt").write_bytes(b"v3emb")
        (croot / "vida_v3").mkdir(parents=True)
        (croot / "vida_v3" / "layer_00.pt").write_bytes(b"l0")

        # Only v3 exists -> auto picks v3
        r_v3 = resolve_vida_checkpoint("auto", workspace_dir=fake_ws)
        assert r_v3["profile"] == "v3" and r_v3["weights_dir"].endswith("vida_v3")

        # Add complete vida_v4_cal -> auto & v4 pick v4, v3 still picks v3
        (croot / "vida_v4_cal").mkdir(parents=True)
        (croot / "vida_v4_cal" / "layer_00.pt").write_bytes(b"l0")
        (croot / "vida_v4_cal" / "layer_31.pt").write_bytes(b"l31")
        (croot / "vida_v4_cal" / "manifest.json").write_text("{}", encoding="utf-8")
        assert resolve_vida_checkpoint("auto", workspace_dir=fake_ws)["profile"] == "v4"
        assert resolve_vida_checkpoint("v4", workspace_dir=fake_ws)["profile"] == "v4"
        assert resolve_vida_checkpoint("v3", workspace_dir=fake_ws)["profile"] == "v3"

        # Add INCOMPLETE vida_v4_cal_v2 (missing layer_31.pt / manifest) -> must still pick complete v4!
        (croot / "vida_v4_cal_v2").mkdir(parents=True)
        (croot / "vida_v4_cal_v2" / "layer_00.pt").write_bytes(b"l0")
        assert resolve_vida_checkpoint("auto", workspace_dir=fake_ws)["profile"] == "v4"

        # Complete vida_v4_cal_v2 + calibrated embed_and_norm_int4_v4.pt -> auto picks v4.1 + calibrated embed!
        (croot / "vida_v4_cal_v2" / "layer_31.pt").write_bytes(b"l31")
        (croot / "vida_v4_cal_v2" / "manifest.json").write_text("{}", encoding="utf-8")
        (croot / "vida_v4_cal_v2" / "embed_and_norm_int4_v4.pt").write_bytes(b"v4emb")
        r_v41 = resolve_vida_checkpoint("auto", workspace_dir=fake_ws)
        assert r_v41["profile"] == "v4.1" and r_v41["using_calibrated_embed"] is True
        # Legacy explicit --v3-dir still picks v3 + v3 embed
        r_exp = resolve_vida_checkpoint("auto", weights_dir=str(croot / "vida_v3"), workspace_dir=fake_ws)
        assert r_exp["profile"] == "v3" and not r_exp["using_calibrated_embed"]

    # Verify CLI argument parsers accept both new v0.4 and legacy v3 flags
    cp = chat_parser_fn().parse_args(["--profile", "v4", "--weights-dir", "/tmp/w", "--prompt", "hi"])
    assert cp.profile == "v4" and cp.weights_dir == "/tmp/w" and cp.prompt == "hi"
    sp = srv_parser_fn().parse_args(["--profile", "v3", "--v3-dir", "/tmp/v3", "--port", "11436"])
    assert sp.profile == "v3" and sp.v3_dir == "/tmp/v3" and sp.port == 11436

    return {
        "multimodal_qwen35_stream_ok": True,
        "multimodal_text_only_extract_ok": True,
        "gemma2_tied_int4_stream_rel_l2": round(g2_rel, 8),
        "moe_3d_routed_rel_l2": round(moe_err, 8),
        "moe_3d_stream_detected": True,
        "cli_profile_resolution_ok": True,
    }


# =============================================================================
# 2. CUDA Tests (ONLY run after GPU green light! Enforces gpu_guard!)
# =============================================================================


def run_test_cuda_suite(out_json: str | None = None) -> dict[str, Any]:
    """Full GPU parity, PTX JIT live fallback, and HuggingFace multi-architecture verification under gpu_guard."""
    from gpu_guard import init_guarded_cuda, vram_snapshot

    guard = init_guarded_cuda(verbose=True)
    dev = torch.device("cuda:0")
    rt = get_vida_runtime()
    assert rt.ensure_loaded(("v3", "v2")), "Failed to load VIDA CUDA runtime!"

    # 1. VidaLinearGeneric parity across K%256==0 (2560, 4096) AND odd K (384, 640, 1100), bias=F/T, B=1/3/12
    torch.manual_seed(20261217)
    linear_cases = [
        (512, 2560, False, 0),
        (512, 2560, True, 0),
        (256, 4096, False, 0),
        (257, 384, False, 0),   # odd M AND odd K!
        (257, 384, True, 0),    # odd M AND odd K + bias!
        (256, 640, False, 0),
        (256, 640, True, 0),
        (256, 1100, False, 0),
        (256, 1100, True, 0),
        (256, 384, True, 4),    # odd K + bias + LoRA rank 4!
    ]
    linear_report = []
    for M, K, use_bias, lora_r in linear_cases:
        lin = nn.Linear(K, M, bias=use_bias).to(device=dev, dtype=torch.float32).eval()
        vlin = VidaLinearGeneric.from_linear(lin, lora_rank=lora_r, device=dev, compute_device=dev, runtime=rt)
        w_ref = vlin.dequantize_weight(torch.float32)
        b_ref = vlin.bias.float() if vlin.bias is not None else None

        batch_errs = {}
        for B in (1, 3, 12):
            x = (torch.randn((B, K), device=dev, dtype=torch.float32) * 0.4).to(torch.float16)
            with torch.no_grad():
                y_cu = vlin(x).float()
                y_ref = F.linear(x.float(), w_ref, b_ref)
            err = _rel_l2(y_cu, y_ref)
            cos = _cosine(y_cu, y_ref)
            assert err < 3e-3, f"CUDA VidaLinear parity fail (M={M},K={K},bias={use_bias},lora={lora_r},B={B}): {err}"
            assert cos > 0.99995, f"CUDA VidaLinear cosine fail: {cos}"
            batch_errs[f"B{B}"] = {"rel_l2": round(err, 6), "cosine": round(cos, 6)}

        linear_report.append({
            "M": M, "K": K, "K_pad": vlin.K_pad, "bias": use_bias, "lora_rank": lora_r,
            "bpw": round(vlin.bpw, 4), "batches": batch_errs,
        })
        del lin, vlin, w_ref, b_ref
    torch.cuda.empty_cache()

    # 2. FastInt4LmHead CUDA parity for K=2560 (multiple of 256) and odd K=384
    int4_report = []
    for M, K, use_bias in ((2048, 2560, False), (513, 384, True)):
        lm = nn.Linear(K, M, bias=use_bias).to(device=dev, dtype=torch.float32).eval()
        flm = FastInt4LmHead.from_linear(lm, device=dev, compute_device=dev, runtime=rt)
        w_ref = flm.dequantize_weight(torch.float32)
        b_ref = flm.bias.float() if flm.bias is not None else None
        b_errs = {}
        for B in (1, 3, 12):
            x = (torch.randn((B, K), device=dev, dtype=torch.float32) * 0.4).to(torch.float16)
            with torch.no_grad():
                y_cu = flm(x).float()
                y_ref = F.linear(x.float(), w_ref, b_ref)
            err = _rel_l2(y_cu, y_ref)
            assert err < 3e-3, f"CUDA FastInt4LmHead fail (M={M},K={K},bias={use_bias},B={B}): {err}"
            b_errs[f"B{B}"] = round(err, 6)
        int4_report.append({"M": M, "K": K, "K_pad": flm.K_pad, "bias": use_bias, "bpw": round(flm.bpw, 4), "rel_l2": b_errs})
        del lm, flm, w_ref, b_ref
    torch.cuda.empty_cache()

    # 3. Live PTX JIT Fallback test on GPU (force_ptx_jit=True -> loads raw .ptx via cuModuleLoadData!)
    rt_jit = VidaCubinRuntime(force_ptx_jit=True)
    assert rt_jit.ensure_loaded(("v3", "v2")), "PTX JIT fallback failed to load!"
    assert rt_jit.load_modes == {"v3": "ptx_jit", "v2": "ptx_jit"}, f"Expected ptx_jit modes, got {rt_jit.load_modes}"
    lin_j = nn.Linear(384, 256, bias=True).to(device=dev, dtype=torch.float32).eval()
    vlin_j = VidaLinearGeneric.from_linear(lin_j, device=dev, compute_device=dev, runtime=rt_jit)
    w_jref = vlin_j.dequantize_weight(torch.float32)
    b_jref = vlin_j.bias.float()
    x_j1 = (torch.randn((1, 384), device=dev) * 0.4).to(torch.float16)
    x_j12 = (torch.randn((12, 384), device=dev) * 0.4).to(torch.float16)
    err_jit_b1 = _rel_l2(vlin_j(x_j1).float(), F.linear(x_j1.float(), w_jref, b_jref))
    err_jit_b12 = _rel_l2(vlin_j(x_j12).float(), F.linear(x_j12.float(), w_jref, b_jref))
    assert err_jit_b1 < 2e-3 and err_jit_b12 < 2e-3, f"PTX JIT parity failed: b1={err_jit_b1}, b12={err_jit_b12}"
    del lin_j, vlin_j, w_jref, b_jref
    torch.cuda.empty_cache()

    # 4. Full HuggingFace multi-architecture verification on GPU (Llama, Qwen2, Gemma2, Mistral, Llama-odd)
    arch_res = verify_architectures(device="cuda", use_gpu_guard=False)
    assert arch_res["all_passed"], f"CUDA verify_architectures failed: {arch_res}"
    for name in ("llama", "qwen2", "gemma2", "mistral_nemotron"):
        info = arch_res["architectures"][name]
        assert 3.15 <= info["quantized_bpw"] <= 3.55, f"{name} bpw out of range: {info['quantized_bpw']}"

    # 5. Streaming safetensors compression on GPU + reload on GPU
    from transformers import AutoModelForCausalLM, Qwen2Config

    cfg_st = Qwen2Config(
        vocab_size=512, hidden_size=512, intermediate_size=1024,
        num_hidden_layers=2, num_attention_heads=8, num_key_value_heads=4, tie_word_embeddings=False,
    )
    torch.manual_seed(999)
    orig_st = AutoModelForCausalLM.from_config(cfg_st, dtype=torch.float16).eval()
    with tempfile.TemporaryDirectory() as tmp_src, tempfile.TemporaryDirectory() as tmp_out:
        orig_st.save_pretrained(tmp_src, safe_serialization=True)
        man_st = stream_compress_hf_safetensors(
            model_dir=tmp_src,
            out_dir=tmp_out,
            min_params=32768,
            compress_lm_head_int4=True,
            device="cuda",
            use_gpu_guard=False,
            verbose=False,
        )
        loaded_st = load_vida_hf_checkpoint(tmp_out, device="cuda", runtime=rt)
        quantize_hf_model_in_place(orig_st, min_params=32768, compress_lm_head_int4=True, device="cuda", runtime=rt)
        inp = torch.tensor([[1, 7, 19, 42, 3]], device=dev, dtype=torch.long)
        with torch.no_grad():
            y_in = orig_st(inp, use_cache=False).logits.float()
            y_st = loaded_st(inp, use_cache=False).logits.float()
            g_in = orig_st.generate(inp, max_new_tokens=5, do_sample=False, use_cache=True, pad_token_id=0)
            g_st = loaded_st.generate(inp, max_new_tokens=5, do_sample=False, use_cache=True, pad_token_id=0)
        st_rel = _rel_l2(y_st, y_in)
        assert st_rel < 1e-4, f"CUDA streaming vs inplace mismatch: {st_rel}"
        assert torch.equal(g_in, g_st), "CUDA streaming generate mismatch!"
        del orig_st, loaded_st
    torch.cuda.empty_cache()

    # 6. Live check on real cached BF16 weights from Qwen/Qwen3.5-4B (read-only, under gpu_guard!)
    real_weights_report = {}
    qwen35_snaps = list((ROOT / ".cache" / "hf" / "hub" / "models--Qwen--Qwen3.5-4B" / "snapshots").glob("*"))
    if qwen35_snaps and (qwen35_snaps[0] / "model.safetensors.index.json").exists():
        from safetensors import safe_open

        snap = qwen35_snaps[0]
        wm = json.loads((snap / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        real_keys = [
            "model.language_model.layers.0.mlp.down_proj.weight",
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
            "model.language_model.layers.3.self_attn.q_proj.weight",
        ]

        def _bench_cuda(fn, warmup=10, iters=50) -> float:
            for _ in range(warmup):
                fn()
            torch.cuda.synchronize()
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(iters):
                fn()
            e1.record()
            torch.cuda.synchronize()
            return e0.elapsed_time(e1) / iters

        for rk in real_keys:
            if rk not in wm or not (snap / wm[rk]).exists():
                continue
            with safe_open(str(snap / wm[rk]), framework="pt", device="cpu") as h:
                w_bf16 = h.get_tensor(rk)
            M_r, K_r = int(w_bf16.shape[0]), int(w_bf16.shape[1])
            lin_r = nn.Linear(K_r, M_r, bias=False)
            lin_r.weight = nn.Parameter(w_bf16.float(), requires_grad=False)
            t_c0 = time.perf_counter()
            vlin_r = VidaLinearGeneric.from_linear(
                lin_r, device=dev, compute_device=dev, runtime=rt
            )
            comp_s = time.perf_counter() - t_c0

            w_dq = vlin_r.dequantize_weight(torch.float32)
            w_orig_gpu = w_bf16.to(device=dev, dtype=torch.float32)

            x1 = (torch.randn((1, K_r), device=dev) * 0.4).to(torch.float16)
            x12 = (torch.randn((12, K_r), device=dev) * 0.4).to(torch.float16)
            with torch.no_grad():
                y1_cu = vlin_r(x1).float()
                y1_dq = F.linear(x1.float(), w_dq)
                y1_bf16 = F.linear(x1.float(), w_orig_gpu)
                y12_cu = vlin_r(x12).float()
                y12_dq = F.linear(x12.float(), w_dq)

            err_b1_kernel = _rel_l2(y1_cu, y1_dq)
            err_b12_kernel = _rel_l2(y12_cu, y12_dq)
            err_b1_vs_bf16 = _rel_l2(y1_cu, y1_bf16)
            cos_b1_vs_bf16 = _cosine(y1_cu, y1_bf16)
            assert err_b1_kernel < 2e-3 and err_b12_kernel < 2e-3, f"Real Qwen3.5 weight parity fail {rk}"

            vlin_r.reuse_b1_buffer = True
            vlin_r._invalidate_bindings()
            ms_b1 = _bench_cuda(lambda: vlin_r(x1), warmup=10, iters=60)
            bw_gbps = (vlin_r.total_bytes / 1e9) / (ms_b1 / 1e3)

            real_weights_report[rk] = {
                "shape": [M_r, K_r],
                "bpw": round(vlin_r.bpw, 6),
                "compressed_mib": round(vlin_r.total_bytes / 1048576.0, 3),
                "compress_s": round(comp_s, 3),
                "kernel_parity_b1_rel_l2": round(err_b1_kernel, 6),
                "kernel_parity_b12_rel_l2": round(err_b12_kernel, 6),
                "vs_bf16_b1_rel_l2": round(err_b1_vs_bf16, 6),
                "vs_bf16_b1_cosine": round(cos_b1_vs_bf16, 6),
                "b1_gemv_ms": round(ms_b1, 4),
                "b1_effective_bw_gbps": round(bw_gbps, 2),
            }
            del w_bf16, lin_r, vlin_r, w_dq, w_orig_gpu, x1, x12
            torch.cuda.empty_cache()

        # Real lm_head / embed_tokens slice (8192 rows x 2560) via FastInt4LmHead
        emb_k = "model.language_model.embed_tokens.weight"
        if emb_k in wm and (snap / wm[emb_k]).exists():
            with safe_open(str(snap / wm[emb_k]), framework="pt", device="cpu") as h:
                w_emb = h.get_tensor(emb_k)[:8192]
            lin_e = nn.Linear(int(w_emb.shape[1]), int(w_emb.shape[0]), bias=False)
            lin_e.weight = nn.Parameter(w_emb.float(), requires_grad=False)
            flm_e = FastInt4LmHead.from_linear(lin_e, device=dev, compute_device=dev, runtime=rt)
            w_dq = flm_e.dequantize_weight(torch.float32)
            w_orig_gpu = w_emb.to(device=dev, dtype=torch.float32)
            x1 = (torch.randn((1, int(w_emb.shape[1])), device=dev) * 0.4).to(torch.float16)
            with torch.no_grad():
                y1_cu = flm_e(x1).float()
                y1_dq = F.linear(x1.float(), w_dq)
                y1_bf16 = F.linear(x1.float(), w_orig_gpu)
            err_k = _rel_l2(y1_cu, y1_dq)
            assert err_k < 2e-3, f"Real Qwen3.5 INT4 lm_head parity fail: {err_k}"
            ms_e = _bench_cuda(lambda: flm_e(x1), warmup=10, iters=60)
            real_weights_report[f"{emb_k}[:8192]"] = {
                "shape": [int(w_emb.shape[0]), int(w_emb.shape[1])],
                "format": "vida_int4",
                "bpw": round(flm_e.bpw, 4),
                "compressed_mib": round(flm_e.total_bytes / 1048576.0, 3),
                "kernel_parity_b1_rel_l2": round(err_k, 6),
                "vs_bf16_b1_rel_l2": round(_rel_l2(y1_cu, y1_bf16), 6),
                "vs_bf16_b1_cosine": round(_cosine(y1_cu, y1_bf16), 6),
                "b1_gemv_ms": round(ms_e, 4),
                "b1_effective_bw_gbps": round((flm_e.total_bytes / 1e9) / (ms_e / 1e3), 2),
            }
            del w_emb, lin_e, flm_e, w_dq, w_orig_gpu, x1
            torch.cuda.empty_cache()

    # 7. Phase 4B GPU checks: Rotated-GPTQ + 3D MoE CUDA kernels + Tied INT4 shared GPU buffer
    torch.manual_seed(42042)
    gptq_gpu_report = {}
    for label, M_g, K_g in (("k512", 256, 512), ("k384_odd", 257, 384)):
        latent = torch.randn((512, 32), device=dev, dtype=torch.float32)
        proj = torch.randn((32, K_g), device=dev, dtype=torch.float32) * 0.5
        X_cal = latent @ proj + torch.randn((512, K_g), device=dev, dtype=torch.float32) * 0.25
        X_val16 = (torch.randn((12, 32), device=dev) @ proj + torch.randn((12, K_g), device=dev) * 0.25).to(torch.float16)
        lin_g = nn.Linear(K_g, M_g, bias=True).to(device=dev, dtype=torch.float32).eval()
        H_rot, _ = compute_hessian_rot(X_cal, device=dev)
        v_z = VidaLinearGeneric.from_linear(lin_g, device=dev, compute_device=dev, runtime=rt)
        v_g = VidaLinearGeneric.from_linear(lin_g, H_rot=H_rot, gptq_damp=0.25, device=dev, compute_device=dev, runtime=rt)
        assert v_g.total_bytes == v_z.total_bytes
        with torch.no_grad():
            y_true = lin_g(X_val16.float())
            y_z = v_z(X_val16).float()
            y_g = v_g(X_val16).float()
            y_g_b1 = v_g(X_val16[:1]).float()
            y_dq_b1 = F.linear(X_val16[:1].float(), v_g.dequantize_weight(torch.float32), v_g.bias.float())
        err_z = _rel_l2(y_z, y_true)
        err_g = _rel_l2(y_g, y_true)
        par_b1 = _rel_l2(y_g_b1, y_dq_b1)
        assert par_b1 < 2e-3 and err_g < err_z, f"GPU Rotated-GPTQ check failed ({label}): par={par_b1}, g={err_g} vs z={err_z}"
        gptq_gpu_report[label] = {
            "zero_shot_rel_l2": round(err_z, 6),
            "rotated_gptq_rel_l2": round(err_g, 6),
            "b1_kernel_parity_rel_l2": round(par_b1, 6),
            "zero_extra_bytes": True,
        }
        del lin_g, H_rot, v_z, v_g, X_cal, X_val16

    W_moe_g = torch.randn((4, 256, 512), device=dev, dtype=torch.float32) * 0.04
    moe_g = VidaMoEExpertsGeneric.from_tensor(W_moe_g, device=dev, compute_device=dev, runtime=rt)
    x_mg = (torch.randn((4, 512), device=dev) * 0.4).to(torch.float16)
    tk_ids = torch.tensor([[0, 2], [1, 3], [2, 0], [3, 1]], device=dev, dtype=torch.long)
    tk_wts = torch.full((4, 2), 0.5, device=dev, dtype=torch.float16)
    with torch.no_grad():
        y_moe_cu = moe_g.forward_routed(x_mg, tk_ids, tk_wts).float()
        y_moe_ref = torch.zeros((4, 256), device=dev, dtype=torch.float32)
        for ti in range(4):
            for si in range(2):
                eid = int(tk_ids[ti, si].item())
                y_moe_ref[ti] += 0.5 * F.linear(x_mg[ti : ti + 1].float(), moe_g.dequantize_expert(eid))[0]
    moe_gpu_rel = _rel_l2(y_moe_cu, y_moe_ref)
    assert moe_gpu_rel < 2e-3, f"GPU VidaMoEExpertsGeneric parity fail: {moe_gpu_rel}"
    del W_moe_g, moe_g, x_mg
    torch.cuda.empty_cache()

    # 8. Live CUDA check: Tied VidaInt4Embedding (Gemma2) + Multimodal Qwen3_5ForConditionalGeneration + real workspace CLI profile resolution
    from transformers import AutoModelForImageTextToText, Gemma2Config, Qwen3_5Config
    from vida_cli import resolve_vida_checkpoint

    g2_gpu_cfg = Gemma2Config(
        vocab_size=256, hidden_size=384, intermediate_size=640,
        num_hidden_layers=1, num_attention_heads=6, num_key_value_heads=2, head_dim=64, tie_word_embeddings=True,
    )
    torch.manual_seed(42043)
    g2_gpu = AutoModelForCausalLM.from_config(g2_gpu_cfg, dtype=torch.float16).eval()
    with tempfile.TemporaryDirectory() as tmp_src, tempfile.TemporaryDirectory() as tmp_out:
        g2_gpu.save_pretrained(tmp_src, safe_serialization=True)
        man_g2_gpu = stream_compress_hf_safetensors(
            model_dir=tmp_src, out_dir=tmp_out, min_params=32768,
            compress_lm_head_int4=True, compress_tied_embeddings=True,
            device="cuda", use_gpu_guard=False, verbose=False,
        )
        g2_loaded = load_vida_hf_checkpoint(tmp_out, device="cuda", runtime=rt)
        assert isinstance(g2_loaded.model.embed_tokens, VidaInt4Embedding)
        assert isinstance(g2_loaded.lm_head, FastInt4LmHead)
        shared_ptr_ok = (
            g2_loaded.model.embed_tokens.packed_int4.data_ptr() == g2_loaded.lm_head.packed_int4.data_ptr()
            and g2_loaded.model.embed_tokens.packed_int4.is_cuda
        )
        assert shared_ptr_ok, "Tied GPU VidaInt4Embedding did not share CUDA tensor with FastInt4LmHead!"
        inp_g2 = torch.tensor([[1, 5, 11, 23]], device=dev, dtype=torch.long)
        with torch.no_grad():
            y_g2_cu = g2_loaded(inp_g2, use_cache=False).logits.float()
            gen_g2_cu = g2_loaded.generate(inp_g2, max_new_tokens=4, do_sample=False, use_cache=True, pad_token_id=0)
        assert torch.isfinite(y_g2_cu).all() and gen_g2_cu.shape == (1, 8)
        del g2_gpu, g2_loaded
    torch.cuda.empty_cache()

    q35_gpu_cfg = Qwen3_5Config(
        text_config=dict(
            vocab_size=256, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, head_dim=64,
            linear_conv_kernel_dim=4, linear_key_head_dim=64, linear_value_head_dim=64,
            linear_num_key_heads=2, linear_num_value_heads=4,
            layer_types=["linear_attention", "full_attention"],
            tie_word_embeddings=True,
        ),
        vision_config=dict(
            depth=1, hidden_size=128, intermediate_size=256, num_heads=4,
            out_hidden_size=256, patch_size=14, temporal_patch_size=2,
            spatial_merge_size=2, num_position_embeddings=64,
        ),
        tie_word_embeddings=True,
    )
    torch.manual_seed(42044)
    mm_gpu = AutoModelForImageTextToText.from_config(q35_gpu_cfg, dtype=torch.float16).eval()
    with tempfile.TemporaryDirectory() as tmp_src, tempfile.TemporaryDirectory() as tmp_mm, tempfile.TemporaryDirectory() as tmp_tx:
        mm_gpu.save_pretrained(tmp_src, safe_serialization=True)
        man_mm_gpu = stream_compress_hf_safetensors(
            model_dir=tmp_src, out_dir=tmp_mm, min_params=16384,
            compress_lm_head_int4=True, compress_tied_embeddings=True,
            text_only=False, device="cuda", use_gpu_guard=False, verbose=False,
        )
        man_tx_gpu = stream_compress_hf_safetensors(
            model_dir=tmp_src, out_dir=tmp_tx, min_params=16384,
            compress_lm_head_int4=True, compress_tied_embeddings=True,
            text_only=True, device="cuda", use_gpu_guard=False, verbose=False,
        )
        mm_loaded = load_vida_hf_checkpoint(tmp_mm, device="cuda", runtime=rt)
        tx_loaded = load_vida_hf_checkpoint(tmp_tx, device="cuda", runtime=rt)
        inp_mm = torch.tensor([[1, 7, 15, 29]], device=dev, dtype=torch.long)
        with torch.no_grad():
            y_mm_cu = mm_loaded(input_ids=inp_mm, use_cache=False).logits.float()
            y_tx_cu = tx_loaded(input_ids=inp_mm, use_cache=False).logits.float()
        mm_tx_rel = _rel_l2(y_mm_cu, y_tx_cu)
        assert mm_tx_rel < 1e-4 and torch.isfinite(y_mm_cu).all(), f"CUDA multimodal vs text_only mismatch: {mm_tx_rel}"
        del mm_gpu, mm_loaded, tx_loaded
    torch.cuda.empty_cache()

    # Real workspace checkpoint resolution verification (v4.1 > v4 > v3)
    cli_real = {
        "auto": resolve_vida_checkpoint("auto"),
        "v4": resolve_vida_checkpoint("v4"),
        "v3": resolve_vida_checkpoint("v3"),
    }
    assert cli_real["v3"]["profile"] == "v3" and cli_real["v3"]["weights_dir"].endswith("vida_v3")
    assert cli_real["auto"]["profile"] in ("v4.1", "v4")
    if os.path.exists(ROOT / "compressed_qwen35_4b" / "vida_v4_cal_v2" / "manifest.json"):
        assert cli_real["auto"]["profile"] == "v4.1" and cli_real["auto"]["using_calibrated_embed"] is True
        assert cli_real["v4"]["profile"] == "v4.1" and cli_real["v4"]["using_calibrated_embed"] is True

    full_report = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu_guard": guard,
        "runtime": rt.info(),
        "ptx_jit_live_fallback": {
            "load_modes": rt_jit.load_modes,
            "b1_rel_l2_k384": round(err_jit_b1, 6),
            "b12_rel_l2_k384": round(err_jit_b12, 6),
            "passed": True,
        },
        "vida_linear_parity": linear_report,
        "fast_int4_lm_head_parity": int4_report,
        "rotated_gptq_gpu": gptq_gpu_report,
        "moe_3d_gpu": {"bpw": 3.203125, "routed_kernel_parity_rel_l2": round(moe_gpu_rel, 6), "passed": True},
        "tied_int4_embedding_gpu": {
            "gemma2_shared_cuda_ptr": shared_ptr_ok,
            "tied_embeddings_int4_shared": man_g2_gpu["stats"]["tied_embeddings_int4_shared"],
            "passed": True,
        },
        "multimodal_qwen35_gpu": {
            "auto_model_class": man_mm_gpu["auto_model_class"],
            "text_only_class": man_tx_gpu["auto_model_class"],
            "quantized_layers_full": man_mm_gpu["stats"]["quantized_layers_count"],
            "quantized_layers_text_only": man_tx_gpu["stats"]["quantized_layers_count"],
            "full_vs_text_only_rel_l2": round(mm_tx_rel, 8),
            "passed": True,
        },
        "cli_real_workspace_profiles": {
            k: {
                "profile": v["profile"],
                "weights_dir": os.path.basename(v["weights_dir"]),
                "embed_file": os.path.basename(v["embed_path"]),
                "using_calibrated_embed": v["using_calibrated_embed"],
            }
            for k, v in cli_real.items()
        },
        "hf_architectures": arch_res["architectures"],
        "streaming_safetensors_gpu": {
            "quantized_layers": man_st["stats"]["quantized_layers_count"],
            "quantized_bpw": man_st["stats"]["quantized_bpw"],
            "rel_l2_vs_inplace": round(st_rel, 8),
            "generate_exact_match": True,
        },
        "real_qwen35_4b_live_weights": real_weights_report,
        "vram_after": vram_snapshot(),
        "all_passed": True,
    }
    if out_json:
        op = pathlib.Path(out_json)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    return full_report


# =============================================================================
# 3. Pytest entrypoints (respects VIDA_CPU_ONLY=1 during Phase 1 GPU Lock!)
# =============================================================================


def test_multiarch_ptxas_compilation() -> None:
    run_test_multiarch_ptxas_compilation()


def test_vida_linear_parity_cpu() -> None:
    run_test_vida_linear_parity_cpu()


def test_hf_models_roundtrip_cpu() -> None:
    run_test_hf_models_cpu()


def test_rotated_gptq_cpu() -> None:
    run_test_rotated_gptq_cpu()


def test_multimodal_tied_moe_cli_cpu() -> None:
    run_test_multimodal_tied_moe_cli_cpu()


def test_cuda_full_suite() -> None:
    if os.environ.get("VIDA_CPU_ONLY", "0") == "1":
        return
    run_test_cuda_suite()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="VIDA-Turing v0.4 Paso 2 Test Runner")
    parser.add_argument("--cpu-only", action="store_true", help="Run CPU-only + ptxas tests (ZERO GPU/CUDA calls).")
    parser.add_argument("--cuda", action="store_true", help="Run full CPU + CUDA suite (only after GPU lock release!).")
    parser.add_argument("--cuda-only", action="store_true", help="Run multi-arch ptxas + CUDA suite without repeating slow CPU HF tests.")
    parser.add_argument("--out", type=str, default="", help="Write verification JSON artifact (for --cuda/--cuda-only).")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    summary: dict[str, Any] = {}

    print("[1/5] Running multi-arch ptxas compilation test (sm_75/86/89/90 + future-arch fallback)...")
    summary["multiarch_compile"] = run_test_multiarch_ptxas_compilation()
    print("  PASS:", json.dumps(summary["multiarch_compile"]))

    if not args.cuda_only:
        print("[2/5] Running VidaLinearGeneric + FastInt4LmHead CPU parity & h_rot calibration tests...")
        summary["linear_cpu"] = run_test_vida_linear_parity_cpu()
        print("  PASS:", json.dumps(summary["linear_cpu"]))

        print("[3/5] Running Rotated-GPTQ (Cholesky in H_256) CPU tests (layer + odd K + LlamaForCausalLM)...")
        summary["rotated_gptq_cpu"] = run_test_rotated_gptq_cpu()
        print("  PASS:", json.dumps(summary["rotated_gptq_cpu"]))

        print("[4/5] Running Multimodal Qwen3.5 + Tied INT4 Embedding + 3D MoE + v0.4 CLI profile CPU tests...")
        summary["phase4b_cpu"] = run_test_multimodal_tied_moe_cli_cpu()
        print("  PASS:", json.dumps(summary["phase4b_cpu"]))

        print("[5/5] Running HuggingFace AutoModelForCausalLM (Llama/Qwen2/Gemma2/Mistral + streaming) CPU tests...")
        summary["hf_cpu"] = run_test_hf_models_cpu()
        print("  PASS: all CPU HF architectures + streaming safetensors passed!")

    if (args.cuda or args.cuda_only) and not args.cpu_only:
        print("[CUDA] Running guarded GPU parity + Rotated-GPTQ + 3D MoE + PTX JIT + HF multi-arch + real Qwen3.5-4B weights...")
        cuda_res = run_test_cuda_suite(out_json=args.out or None)
        summary["cuda"] = cuda_res
        print("  PASS: CUDA suite passed! Peak VRAM:", cuda_res["vram_after"]["torch_max_allocated_mib"], "MiB")
        if args.out:
            print(f"  Saved artifact -> {args.out}")

    print(f"ALL REQUESTED TESTS PASSED in {time.perf_counter() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
