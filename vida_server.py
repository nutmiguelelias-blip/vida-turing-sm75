"""
vida_server.py - Servidor local nativo OpenAI-compatible + Web UI offline para VIDA-Turing v0.4.2 (GTX 1650 sm_75).

Por defecto (`--profile auto`), carga el mejor checkpoint completo disponible (`vida_v4_cal_v2` / `vida_v4` ANTIVIDA-B256,
0 bytes extra, formato `vida_e2b` sobre `vida_turing_v3_sm75.cubin`), con fallback automatico a `compressed_qwen35_4b/vida_v3`.

Endpoints:
  GET  /                      -> Interfaz web local oscura con streaming y telemetria GTX 1650 en vivo
  GET  /health                -> Estado GPU, version (0.4.2), perfil activo, modo, VRAM, W, C
  GET  /v1/models             -> Lista OpenAI-compatible (vida-turing-v4.1/v4/v3-qwen3.5-4b)
  POST /v1/chat/completions   -> API OpenAI Chat Completions (stream=true SSE y stream=false JSON)
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from gpu_guard import WORKSPACE_DIR, query_nvidia_smi, vram_snapshot
from vida_cli import __version__, resolve_vida_checkpoint
from chat_vida_v3 import VidaV3ChatEngine

MODEL_ID = "vida-turing-v4-qwen3.5-4b"
LEGACY_MODEL_ID = "vida-turing-v3-qwen3.5-4b"

WEB_UI_HTML = r"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>VIDA-Turing __PROFILE__ · GTX 1650 Local AI</title>
<style>
  :root { --bg:#0b0f14; --panel:#121922; --border:#1f2b3a; --accent:#76b900; --text:#e6edf3; --muted:#8b9bb0; }
  * { box-sizing:border-box; }
  body { margin:0; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif; background:var(--bg); color:var(--text); display:flex; flex-direction:column; height:100vh; }
  header { padding:12px 20px; background:var(--panel); border-bottom:1px solid var(--border); display:flex; align-items:center; justify-content:space-between; gap:12px; flex-wrap:wrap; }
  .brand { display:flex; align-items:center; gap:10px; font-weight:700; letter-spacing:0.3px; }
  .dot { width:10px; height:10px; border-radius:50%; background:var(--accent); box-shadow:0 0 10px var(--accent); }
  .pill { font-size:12px; padding:4px 10px; border-radius:999px; background:#172230; border:1px solid var(--border); color:var(--muted); font-family:ui-monospace, Consolas, monospace; }
  .pill strong { color:var(--text); }
  main { flex:1; overflow-y:auto; padding:20px; max-width:900px; width:100%; margin:0 auto; display:flex; flex-direction:column; gap:14px; }
  .msg { padding:14px 16px; border-radius:12px; line-height:1.55; white-space:pre-wrap; word-break:break-word; }
  .user { background:#182433; border:1px solid #26384f; align-self:flex-end; max-width:85%; }
  .assistant { background:var(--panel); border:1px solid var(--border); align-self:flex-start; max-width:92%; }
  .meta { font-size:11px; color:var(--muted); margin-top:6px; font-family:ui-monospace, Consolas, monospace; }
  footer { padding:14px 20px; background:var(--panel); border-top:1px solid var(--border); }
  .bar { max-width:900px; margin:0 auto; display:flex; gap:10px; align-items:flex-end; }
  textarea { flex:1; resize:none; background:#0d131b; color:var(--text); border:1px solid var(--border); border-radius:10px; padding:12px; font-size:15px; font-family:inherit; min-height:48px; max-height:140px; }
  textarea:focus { outline:none; border-color:var(--accent); }
  button { background:var(--accent); color:#091100; border:none; border-radius:10px; padding:12px 18px; font-weight:700; cursor:pointer; font-size:14px; }
  button:disabled { opacity:0.45; cursor:not-allowed; }
  button.sec { background:#1b2635; color:var(--text); border:1px solid var(--border); font-weight:600; }
</style>
</head>
<body>
<header>
  <div class="brand"><span class="dot"></span>VIDA-Turing __PROFILE__ · Qwen3.5-4B (GTX 1650 sm_75)</div>
  <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;">
    <span class="pill" id="gpuPill">Cargando GPU...</span>
    <span class="pill">OpenAI API: <strong>/v1/chat/completions</strong></span>
    <button class="sec" onclick="clearChat()" style="padding:6px 12px;font-size:12px;">Limpiar</button>
  </div>
</header>
<main id="chat">
  <div class="msg assistant">Listo en tu GTX 1650 (kernels CUDA sm_75 nativos, 0 spills, 1.65 GB). Escribe cualquier pregunta o conecta cualquier app OpenAI a <strong>http://127.0.0.1:11435/v1</strong>.</div>
</main>
<footer>
  <div class="bar">
    <textarea id="input" rows="1" placeholder="Preguntale algo a tu GTX 1650 con esteroides... (Enter envia, Shift+Enter nueva linea)"></textarea>
    <button id="sendBtn" onclick="send()">Enviar</button>
  </div>
</footer>
<script>
const chatEl = document.getElementById('chat');
const inputEl = document.getElementById('input');
const sendBtn = document.getElementById('sendBtn');
const gpuPill = document.getElementById('gpuPill');
let history = [{role:'system', content:'Eres un asistente tecnico claro, util y directo.'}];

async function refreshHealth() {
  try {
    const r = await fetch('/health');
    const d = await r.json();
    gpuPill.innerHTML = `<strong>${d.mode}</strong> · Libre ${d.gpu.memory_free_mib} MiB · ${d.gpu.power_draw_w.toFixed(1)}W · ${d.gpu.temperature_c}°C`;
  } catch (e) {}
}
refreshHealth();
setInterval(refreshHealth, 4000);

function clearChat() {
  history = [{role:'system', content:'Eres un asistente tecnico claro, util y directo.'}];
  chatEl.innerHTML = '';
}

function addMsg(cls, text) {
  const div = document.createElement('div');
  div.className = 'msg ' + cls;
  div.textContent = text;
  chatEl.appendChild(div);
  chatEl.scrollTop = chatEl.scrollHeight;
  return div;
}

async function send() {
  const text = inputEl.value.trim();
  if (!text) return;
  inputEl.value = '';
  sendBtn.disabled = true;
  addMsg('user', text);
  history.push({role:'user', content:text});

  const aDiv = addMsg('assistant', '');
  const bodySpan = document.createElement('span');
  const metaDiv = document.createElement('div');
  metaDiv.className = 'meta';
  aDiv.appendChild(bodySpan);
  aDiv.appendChild(metaDiv);

  const t0 = performance.now();
  let full = '';
  let chunks = 0;
  try {
    const resp = await fetch('/v1/chat/completions', {
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify({model:'__MODEL_ID__', messages:history, stream:true, max_tokens:220, temperature:0.6})
    });
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = '';
    while (true) {
      const {value, done} = await reader.read();
      if (done) break;
      buf += decoder.decode(value, {stream:true});
      const lines = buf.split('\n');
      buf = lines.pop();
      for (const line of lines) {
        if (!line.startsWith('data: ')) continue;
        const payload = line.slice(6).trim();
        if (payload === '[DONE]') continue;
        const obj = JSON.parse(payload);
        const delta = obj.choices?.[0]?.delta?.content || '';
        if (delta) {
          full += delta;
          chunks++;
          bodySpan.textContent = full;
          chatEl.scrollTop = chatEl.scrollHeight;
        }
        if (obj.vida_stats) {
          metaDiv.textContent = `${obj.vida_stats.mode} · ${obj.vida_stats.generated_tokens} tok · ${obj.vida_stats.decode_tok_s} tok/s · prefill ${obj.vida_stats.prefill_ms} ms`;
        }
      }
    }
    history.push({role:'assistant', content:full});
    if (!metaDiv.textContent) {
      const dt = (performance.now() - t0) / 1000;
      metaDiv.textContent = `${chunks} chunks · ${dt.toFixed(1)}s`;
    }
  } catch (err) {
    bodySpan.textContent = 'Error: ' + err.message;
  } finally {
    sendBtn.disabled = false;
    inputEl.focus();
    refreshHealth();
  }
}

inputEl.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); }
});
</script>
</body>
</html>
"""


def make_handler(engine: VidaV3ChatEngine, lock: threading.Lock):
    active_profile = getattr(engine, "profile_label", "v4")
    active_model_id = f"vida-turing-{active_profile}-qwen3.5-4b"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, code: int, obj: dict):
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(data)

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.end_headers()

        def do_GET(self):
            if self.path == "/" or self.path.startswith("/?"):
                html = (
                    WEB_UI_HTML
                    .replace("__PROFILE__", active_profile)
                    .replace("__MODEL_ID__", active_model_id)
                )
                data = html.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif self.path == "/health":
                tel = query_nvidia_smi()
                self._send_json(200, {
                    "status": "ok",
                    "version": __version__,
                    "model": active_model_id,
                    "profile": active_profile,
                    "weights_dir": getattr(engine, "weights_dir", None),
                    "embed_path": getattr(engine, "embed_path", None),
                    "mode": engine.guard["mode"],
                    "gpu": {
                        "name": tel.name,
                        "memory_used_mib": tel.memory_used_mib,
                        "memory_free_mib": tel.memory_free_mib,
                        "memory_total_mib": tel.memory_total_mib,
                        "power_draw_w": tel.power_draw_w,
                        "temperature_c": tel.temperature_c,
                    },
                })
            elif self.path == "/v1/models":
                models_list = [{
                    "id": active_model_id,
                    "object": "model",
                    "created": 1797500000,
                    "owned_by": "vida-turing-sm75",
                }]
                for alias_id in (MODEL_ID, LEGACY_MODEL_ID):
                    if all(m["id"] != alias_id for m in models_list):
                        models_list.append({
                            "id": alias_id,
                            "object": "model",
                            "created": 1797500000,
                            "owned_by": "vida-turing-sm75",
                        })
                self._send_json(200, {
                    "object": "list",
                    "data": models_list,
                })
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            req = json.loads(raw.decode("utf-8"))

            messages = req.get("messages", [])
            if not messages:
                self._send_json(400, {"error": "messages required"})
                return
            max_tokens = int(req.get("max_tokens", 200))
            temp = float(req.get("temperature", 0.6))
            top_p = float(req.get("top_p", 0.9))
            stream = bool(req.get("stream", False))
            think = bool(req.get("enable_thinking", False))
            cid = "chatcmpl-" + uuid.uuid4().hex[:12]
            created = int(time.time())

            with lock:
                ids = engine.format_messages(messages, enable_thinking=think)
                if not stream:
                    stats = engine.generate(ids, max_new_tokens=max_tokens, temp=temp, top_p=top_p, greedy=(temp <= 0.0), stream_stdout=False)
                    self._send_json(200, {
                        "id": cid,
                        "object": "chat.completion",
                        "created": created,
                        "model": active_model_id,
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": stats["text"]},
                            "finish_reason": "stop",
                        }],
                        "usage": {
                            "prompt_tokens": stats["prompt_tokens"],
                            "completion_tokens": stats["generated_tokens"],
                            "total_tokens": stats["prompt_tokens"] + stats["generated_tokens"],
                        },
                        "vida_stats": stats,
                    })
                    return

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                try:
                    for kind, payload in engine.generate_stream(ids, max_new_tokens=max_tokens, temp=temp, top_p=top_p, greedy=(temp <= 0.0)):
                        if kind == "delta":
                            chunk = {
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": active_model_id,
                                "choices": [{"index": 0, "delta": {"content": payload}, "finish_reason": None}],
                            }
                            self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                        elif kind == "done":
                            end_chunk = {
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": active_model_id,
                                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                                "vida_stats": payload,
                            }
                            self.wfile.write(f"data: {json.dumps(end_chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                            self.wfile.write(b"data: [DONE]\n\n")
                            self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass

    return Handler


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=f"Servidor local OpenAI-compatible + Web UI de VIDA-Turing v{__version__}")
    parser.add_argument("--version", action="version", version=f"VIDA-Turing Server v{__version__}")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=11435)
    parser.add_argument(
        "--profile",
        choices=("auto", "v4.1", "v4", "antivida", "v3"),
        default="auto",
        help="Perfil de pesos: auto (prefiere vida_v4_cal_v2 / vida_v4 con fallback a vida_v3), v4.1, v4, antivida, o v3",
    )
    parser.add_argument("--weights-dir", default=None, help="Directorio explicito de capas comprimidas (anula --profile)")
    parser.add_argument("--v3-dir", default=None, help="Alias legado de --weights-dir (compatibilidad v3)")
    parser.add_argument("--embed-path", default=None, help="Ruta explicita a embed_and_norm_int4.pt")
    parser.add_argument("--force-streaming", action="store_true")
    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()

    chosen_dir = args.weights_dir or args.v3_dir
    ckpt = resolve_vida_checkpoint(
        profile=args.profile,
        weights_dir=chosen_dir,
        embed_path=args.embed_path,
    )
    engine = VidaV3ChatEngine(
        v3_dir=ckpt["weights_dir"],
        force_streaming=args.force_streaming,
        profile=args.profile,
        embed_path=ckpt["embed_path"],
    )
    lock = threading.Lock()
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(engine, lock))
    print(f"\n[VIDA-Turing v{__version__} ({engine.profile_label}) Server] Weights: {engine.weights_dir}")
    print(f"[VIDA-Turing v{__version__} ({engine.profile_label}) Server] Embed:   {engine.embed_path}")
    print(f"[VIDA-Turing v{__version__} ({engine.profile_label}) Server] Web UI:  http://{args.host}:{args.port}")
    print(f"[VIDA-Turing v{__version__} ({engine.profile_label}) Server] OpenAI:  http://{args.host}:{args.port}/v1/chat/completions")
    print(f"[VIDA-Turing v{__version__} ({engine.profile_label}) Server] Pulsa Ctrl+C para detener.\n")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nServidor detenido.")
        srv.server_close()


if __name__ == "__main__":
    main()
