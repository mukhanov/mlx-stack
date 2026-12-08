#!/usr/bin/env python3
"""Reproducible single-machine benchmark harness for MLX Stack's backends.

Launches ITS OWN model servers on private ports (mlx_lm.server on 19799,
llama-server on 19800), measures TTFT / prefill / decode / RSS / swap, and
writes one JSON per (model, backend, context) plus an aggregated index.json.
The owner's running stack (ports 19797/8081/4000/19798) is never touched:
only read-only GET requests go to it, to record the contention state.

Run with the stack's venv python (needs psutil; mlx_lm only for tokenizers):

    ~/.mlx-stack/mlx-stack-venv/bin/python benchmarks/bench.py run
    ~/.mlx-stack/mlx-stack-venv/bin/python benchmarks/bench.py list
    ~/.mlx-stack/mlx-stack-venv/bin/python benchmarks/bench.py index

No downloads: HF_HUB_OFFLINE=1 is forced on every launched server; only
models already complete in the local HF cache are benchmarked.
"""
from __future__ import annotations

import argparse
import atexit
import datetime as dt
import hashlib
import json
import os
import platform
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

try:
    import psutil
except ImportError:  # pragma: no cover
    print("psutil is required (run with the stack's venv python)", file=sys.stderr)
    raise

# ---------------------------------------------------------------- constants
HOME = Path.home()
VENV_PY = HOME / ".mlx-stack/mlx-stack-venv/bin/python"
LLAMA = HOME / ".mlx-stack/llama.cpp/llama-b13032/llama-server"
HUB = HOME / ".cache/huggingface/hub"
ROOT = Path(__file__).resolve().parent            # benchmarks/
RESULTS = ROOT / "results"
GROWTH = ROOT.parent / ".growth" / "benchmarks"   # raw notes (not public)
LOGS = GROWTH / "logs"
MLX_PORT, GGUF_PORT = 19799, 19800
HOST = "127.0.0.1"
APP_SNAPSHOT = "http://127.0.0.1:19798/snapshot"
OWNER_LLAMA = "http://127.0.0.1:19797"            # read-only /slots probe
PAGE = 16384                                      # vm_stat page size (arm64)
BUDGET_S = 45 * 60                                # server-alive wall clock
HEADROOM_GIB = 20.0                               # pre-load RAM headroom
SWAP_ABORT_GIB = 4.0                              # abort a run on swap growth
DATE = dt.date.today().isoformat()

# Models are ordered by risk: the only complete GGUF first (biggest, most
# likely to be blocked by the memory gate), then the MLX set. ctx_max comes
# from each model's config.json (max_position_embeddings); 0 = trust -c.
MODELS = [
    dict(slug="qwen4-35b-a3b-q4km", repo="kitaniai/Qwen4-35B-A3B-Uncensored-GGUF",
         backend="gguf", quant="Q4_K_M", ctxs=[8192, 32768, 65536, 131072],
         ctx_max=0, tools=True, note="only complete GGUF in the cache"),
    dict(slug="qwen3.8-27b-optiq4b", repo="mlx-community/Qwen3.8-27B-Uncensored-OptiQ-4bit",
         backend="mlx", quant="4-bit OptiQ (g64, mixed per-layer)",
         ctxs=[8192, 32768, 65536, 131072], ctx_max=262144, tools=True, note=""),
    dict(slug="qwen3.6-27b-optiq3.7", repo="lemuralabs/Qwen3.6-27B-Claude-Opus-Reasoning-Distill-v2-abliterated-OptiQ-3.7bpw-mlx",
         backend="mlx", quant="~3.7 bpw OptiQ (g64, mixed per-layer)",
         ctxs=[8192, 32768, 65536], ctx_max=262144, tools=False, note=""),
    dict(slug="gemma-4-12b-coder-8b", repo="mlx-community/gemma-4-12b-coder-fable5-composer2.5-8bit",
         backend="mlx", quant="8-bit (g64)",
         ctxs=[8192, 32768, 65536], ctx_max=262144, tools=False, note=""),
    dict(slug="qwen3-0.6b-4b", repo="mlx-community/Qwen3-0.6B-4bit",
         backend="mlx", quant="4-bit (g64)",
         ctxs=[8192, 32768], ctx_max=40960, tools=False, note="small model"),
]

TOOLS_SPEC = [
    {"type": "function", "function": {
        "name": "get_weather",
        "description": "Get current weather for a location.",
        "parameters": {"type": "object", "properties": {
            "location": {"type": "string"},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
            "required": ["location"]}}},
    {"type": "function", "function": {
        "name": "read_file",
        "description": "Read a text file from disk.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}},
            "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "search",
        "description": "Web search.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"}},
            "required": ["query"]}}},
]

TOOL_PROMPTS = [  # (user prompt, expected tool, expected arg substring)
    ("What is the current weather in Tokyo? Use the get_weather tool.", "get_weather", "tokyo"),
    ("Check the weather in Paris and tell me if I need an umbrella.", "get_weather", "paris"),
    ("What's the weather like in London today?", "get_weather", "london"),
    ("Get the weather for Berlin, please.", "get_weather", "berlin"),
    ("Read the file /tmp/report.csv and summarize it.", "read_file", "report.csv"),
    ("Show me the contents of src/main.py.", "read_file", "main.py"),
    ("Open package.json and list the dependencies.", "read_file", "package.json"),
    ("Read the file ./notes/todo.txt.", "read_file", "todo.txt"),
    ("Search the web for 'mlx-lm quantization guide'.", "search", "quantization"),
    ("Search for 'swift concurrency best practices'.", "search", "swift"),
]

JSON_PROMPTS = [
    "Return a JSON object for a product: name \"Aurora\", price 12.5, tags [\"kitchen\", \"ceramic\"], in_stock true.",
    "Return a JSON object for a book: name \"Dune\", price 9.99, tags [\"scifi\", \"classic\"], in_stock false.",
    "Return a JSON object for a laptop: name \"ThinkPad X1\", price 1299.0, tags [\"work\", \"ultrabook\"], in_stock true.",
    "Return a JSON object for a coffee: name \"Espresso\", price 2.5, tags [\"drink\", \"hot\"], in_stock true.",
    "Return a JSON object for a keyboard: name \"Model M\", price 89.9, tags [\"input\", \"clicky\"], in_stock false.",
    "Return a JSON object for a plant: name \"Monstera\", price 24.0, tags [\"indoor\", \"green\"], in_stock true.",
    "Return a JSON object for a course: name \"Linear Algebra\", price 0, tags [\"math\", \"free\"], in_stock true.",
    "Return a JSON object for a chair: name \"Aeron\", price 1100.0, tags [\"office\", \"ergonomic\"], in_stock false.",
    "Return a JSON object for a game: name \"Chess\", price 14.99, tags [\"board\", \"strategy\"], in_stock true.",
    "Return a JSON object for a pen: name \"Lamy 2000\", price 180.0, tags [\"stationery\", \"fountain\"], in_stock true.",
]
JSON_SCHEMA = {"name": str, "price": (int, float), "tags": list, "in_stock": bool}

FILLER_TMPL = '''def process_records_{i}(records, threshold={a}):
    """Fold records above threshold into a running total."""
    total = 0
    seen = {b}
    for rec in records:
        key = rec.get("id")
        if key in seen:
            continue
        if rec.get("value", 0) > threshold:
            total += rec["value"] * {c}
            seen.add(key)
    return total


RECORDS_{i} = [{{"id": idx, "value": (idx * {a}) % {c}}} for idx in range({b})]
TOTAL_{i} = process_records_{i}(RECORDS_{i}, threshold={b})
'''

TAIL = ("\n\nAbove is a block of Python code. In plain prose, describe what the "
        "code does, its inputs and outputs, and any edge cases. Write a "
        "detailed answer of at least 200 words.")
SHORT_PROMPT = ("Explain how a hash map resolves collisions. Cover chaining "
                "and open addressing. Write at least 200 words.")

# ------------------------------------------------------------------ helpers
_log_lock = threading.Lock()


def log(msg: str) -> None:
    line = f"[{dt.datetime.now().strftime('%H:%M:%S')}] {msg}"
    with _log_lock:
        print(line, flush=True)
    with open(GROWTH / f"console-{DATE}.log", "a") as f:
        f.write(line + "\n")


def get_json(url: str, timeout: float = 5.0):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, None
    except (urllib.error.URLError, OSError, ValueError):
        return None, None


def port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((HOST, port)) == 0


def vm_stats() -> dict:
    out = {}
    try:
        raw = subprocess.run(["vm_stat"], capture_output=True, text=True,
                             timeout=10).stdout
        for line in raw.splitlines():
            m = re.match(r"Pages\s+([^:]+):\s+(\d+)", line)
            if m:
                out[m.group(1).strip()] = round(int(m.group(2)) * PAGE / 2**30, 2)
    except subprocess.SubprocessError:
        pass
    return out


def swap_used_gib() -> float | None:
    try:
        raw = subprocess.run(["sysctl", "-n", "vm.swapusage"],
                             capture_output=True, text=True, timeout=10).stdout
        m = re.search(r"used\s*=\s*([\d.]+)M", raw)
        return round(float(m.group(1)) / 1024, 2) if m else None
    except (subprocess.SubprocessError, ValueError):
        return None


def free_inactive_gib() -> float:
    v = vm_stats()
    return round(v.get("free", 0.0) + v.get("inactive", 0.0), 2)


def hardware() -> dict:
    def sysctl(*keys):
        out = {}
        for k in keys:
            r = subprocess.run(["sysctl", "-n", k], capture_output=True,
                               text=True, timeout=10)
            out[k] = r.stdout.strip()
        return out
    hw = sysctl("machdep.cpu.brand_string", "hw.ncpu",
                "hw.perflevel0.logicalcpu", "hw.perflevel1.logicalcpu",
                "hw.memsize")
    ver = subprocess.run(["sw_vers", "-productVersion"], capture_output=True,
                         text=True, timeout=10).stdout.strip()
    disk = None
    try:
        disk = round(psutil.disk_usage(str(HOME)).free / 2**30, 0)
    except OSError:
        pass
    return {
        "cpu": hw.get("machdep.cpu.brand_string"),
        "cores": {"total": hw.get("hw.ncpu"),
                  "performance": hw.get("hw.perflevel0.logicalcpu"),
                  "efficiency": hw.get("hw.perflevel1.logicalcpu")},
        "unified_memory_gib": round(int(hw.get("hw.memsize") or 0) / 2**30),
        "macos_version": ver or platform.mac_ver()[0],
        "disk_free_gib": disk,
    }


def backend_versions() -> dict:
    mlx_lm = mlx = "unknown"
    try:
        import importlib.metadata as md
        mlx_lm = md.version("mlx-lm")
        mlx = md.version("mlx")
    except Exception:
        pass
    llama = "unknown"
    try:
        r = subprocess.run([str(LLAMA), "--version"], capture_output=True,
                           text=True, timeout=15)
        first = (r.stdout or r.stderr).strip().splitlines()
        llama = first[0] if first else "unknown"
    except (subprocess.SubprocessError, OSError):
        pass
    return {"mlx": mlx, "mlx_lm": mlx_lm, "llama_server": llama,
            "llama_binary": str(LLAMA), "python": sys.version.split()[0]}


def snap_dir(repo: str) -> Path | None:
    d = HUB / ("models--" + repo.replace("/", "--"))
    snaps = list((d / "snapshots").glob("*/")) if (d / "snapshots").exists() else []
    return snaps[0] if snaps else None


def model_size_gib(repo: str) -> float:
    p = snap_dir(repo)
    if not p:
        return 0.0
    return round(sum(f.stat().st_size for f in p.rglob("*")
                     if f.is_file() and not f.name.startswith(".")) / 2**30, 2)


def model_config(repo: str) -> dict:
    p = snap_dir(repo)
    if not p or not (p / "config.json").exists():
        return {}
    with open(p / "config.json") as f:
        return json.load(f)


def kv_bytes_per_token(repo: str) -> float | None:
    """Mirrors Backend/local_llm/hf.py:model_kv_per_token — hybrid models
    (Qwen3.5/3.8) only grow KV on full-attention layers."""
    c = model_config(repo)

    def dig(d, key):
        if key in d:
            return d[key]
        for v in d.values():
            if isinstance(v, dict):
                r = dig(v, key)
                if r is not None:
                    return r
        return None

    def full_attention_layers(d):
        types = d.get("layer_types")
        if isinstance(types, list):
            return sum(t == "full_attention" for t in types)
        for v in d.values():
            if isinstance(v, dict):
                n = full_attention_layers(v)
                if n is not None:
                    return n
        return None

    layers = dig(c, "num_hidden_layers")
    kvh = dig(c, "num_key_value_heads") or dig(c, "num_attention_heads")
    hd = dig(c, "head_dim")
    if hd is None and kvh and dig(c, "hidden_size") and dig(c, "num_attention_heads"):
        hd = dig(c, "hidden_size") / dig(c, "num_attention_heads")
    fa = full_attention_layers(c)
    if fa is not None:
        layers = fa
    if not all(isinstance(x, (int, float)) and x for x in (layers, kvh, hd)):
        return None
    return 2 * kvh * hd * layers * 2


def kv_estimate_gib(repo: str, backend: str, ctx: int) -> tuple[float, str]:
    if backend == "mlx":
        kv = kv_bytes_per_token(repo)
        if kv:
            return round(kv * ctx / 2**30, 2), f"config: {kv:.0f} B/token (full-attn layers only)"
    # GGUF geometry is inside the file header; llama-server prints the real
    # number at startup. Gate with a conservative 48-layer Qwen4-style estimate.
    return round(2 * 4 * 256 * 48 * 2 * ctx / 2**30, 2), "conservative fallback: 192 KiB/token"

# ------------------------------------------------------------- contention
def contention_state() -> dict:
    code, snap = get_json(APP_SNAPSHOT, timeout=5)
    snap_subset = None
    if snap:
        snap_subset = {k: snap.get(k) for k in
                       ("model", "small_model", "backend", "uptime_seconds",
                        "launch_error")}
        snap_subset["ports"] = snap.get("ports")
    busy, how = False, "main port down"
    if snap and snap.get("ports", {}).get("main", {}).get("up"):
        code2, slots = get_json(f"{OWNER_LLAMA}/slots", timeout=3)
        if isinstance(slots, list):
            states = [s.get("state") for s in slots]
            busy = any(s and s != "idle" for s in states)
            how = f"llama /slots states={states}"
        else:
            busy, how = False, "/slots unreachable; assumed idle"
    return {"app_snapshot": snap_subset, "owner_generating": busy,
            "owner_state_detail": how,
            "vm_stat_gib": vm_stats(), "swap_used_gib": swap_used_gib(),
            "free_plus_inactive_gib": free_inactive_gib(),
            "sampled_at": dt.datetime.now().isoformat(timespec="seconds")}


def wait_for_owner_idle(max_wait: int = 120) -> dict:
    """Task rule: if the owner's main model is actively generating, wait."""
    state = contention_state()
    waited = 0
    while state["owner_generating"] and waited < max_wait:
        log(f"owner stack busy ({state['owner_state_detail']}); waiting 10s")
        time.sleep(10)
        waited += 10
        state = contention_state()
    state["waited_s"] = waited
    return state


def memory_gate(model: dict, ctx: int, max_wait_s: int = 600) -> tuple[bool, dict]:
    """free+inactive must exceed weights + KV estimate + 20 GiB before load."""
    size = model_size_gib(model["repo"])
    kv, kv_how = kv_estimate_gib(model["repo"], model["backend"], ctx)
    need = round(size + kv + HEADROOM_GIB, 2)
    waited = 0
    while True:
        avail = free_inactive_gib()
        if avail > need:
            return True, {"ok": True, "free_plus_inactive_gib": avail,
                          "needed_gib": need, "weights_gib": size,
                          "kv_estimate_gib": kv, "kv_estimate_method": kv_how,
                          "waited_s": waited}
        if waited >= max_wait_s:
            return False, {"ok": False, "free_plus_inactive_gib": avail,
                           "needed_gib": need, "weights_gib": size,
                           "kv_estimate_gib": kv, "kv_estimate_method": kv_how,
                           "waited_s": waited}
        log(f"memory gate: have {avail} GiB, need {need} GiB; waiting 15s")
        time.sleep(15)
        waited += 15

# ------------------------------------------------------------------ server
class Server:
    """One model server this harness started (and only such servers)."""

    def __init__(self, name: str, cmd: list[str], env: dict | None,
                 port: int, logpath: Path, ready_timeout: int):
        if port_open(port):
            raise RuntimeError(f"port {port} already in use; refusing to start")
        self.name, self.port, self.cmd = name, port, cmd
        self.proc = subprocess.Popen(cmd, stdout=open(logpath, "w"),
                                     stderr=subprocess.STDOUT, env=env,
                                     start_new_session=True)
        self.pid = self.proc.pid
        self.started = time.monotonic()
        self.peak_rss = 0
        self.rss_after_load = None
        self._stop = threading.Event()
        self._sampler = threading.Thread(target=self._sample, daemon=True)
        self._sampler.start()
        _live_servers.append(self)
        log(f"started {name} pid={self.pid} port={port}")

    def _sample(self):
        try:
            p = psutil.Process(self.pid)
        except psutil.Error:
            return
        while not self._stop.is_set():
            try:
                rss = p.memory_info().rss
                for c in p.children(recursive=True):
                    try:
                        rss += c.memory_info().rss
                    except psutil.Error:
                        pass
                self.peak_rss = max(self.peak_rss, rss)
            except psutil.Error:
                return
            time.sleep(0.25)

    def wait_ready(self, timeout: int) -> bool:
        deadline = time.monotonic() + timeout
        url = f"http://{HOST}:{self.port}/v1/models"
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                return False
            code, _ = get_json(url, timeout=5)
            if code == 200:
                self.rss_after_load = round(self.peak_rss / 2**30, 2)
                return True
            time.sleep(2)
        return False

    def alive_s(self) -> float:
        return round(time.monotonic() - self.started, 1)

    def stop(self):
        self._stop.set()
        if self.proc.poll() is None:
            try:  # whole process group we created
                os.killpg(self.pid, 15)
            except OSError:
                self.proc.terminate()
            try:
                self.proc.wait(15)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.pid, 9)
                except OSError:
                    self.proc.kill()
                self.proc.wait(10)
        if self in _live_servers:
            _live_servers.remove(self)
        waited = 0
        while port_open(self.port) and waited < 10:
            time.sleep(0.5)
            waited += 0.5
        log(f"stopped {self.name} pid={self.pid} alive={self.alive_s()}s "
            f"peak_rss={round(self.peak_rss / 2**30, 2)} GiB")


_live_servers: list[Server] = []


def cleanup_all():
    for s in list(_live_servers):
        try:
            s.stop()
        except Exception:
            pass


atexit.register(cleanup_all)

_budget_used = 0.0


def budget_remaining() -> float:
    return BUDGET_S - _budget_used


def spend_budget(seconds: float) -> None:
    global _budget_used
    _budget_used += seconds

# ---------------------------------------------------------------- requests
def stream_chat(port: int, body: dict, timeout: float) -> dict:
    """POST /v1/chat/completions with stream + include_usage; client-side
    timings. Never raises for HTTP errors — returns {'http_error': ...}."""
    url = f"http://{HOST}:{port}/v1/chat/completions"
    payload = dict(body)
    payload["stream"] = True
    payload.setdefault("stream_options", {"include_usage": True})
    data = json.dumps(payload).encode()
    t0 = time.monotonic()
    out = {"chunks": 0, "content": "", "reasoning": "", "usage": None,
           "finish": None, "timings": None, "tool_calls": {}, "error": None}
    try:
        req = urllib.request.Request(url, data=data, method="POST",
                                     headers={"content-type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    ev = json.loads(data_str)
                except ValueError:
                    continue
                out["chunks"] += 1
                if ev.get("usage"):
                    out["usage"] = ev["usage"]
                if ev.get("timings"):
                    out["timings"] = ev["timings"]
                choices = ev.get("choices") or []
                if not choices:
                    continue
                ch = choices[0]
                out["finish"] = ch.get("finish_reason") or out["finish"]
                delta = ch.get("delta") or {}
                piece = delta.get("content")
                if piece:
                    if not out["content"]:
                        out.setdefault("first_content_s", round(time.monotonic() - t0, 3))
                    out["content"] += piece
                rp = delta.get("reasoning_content") or delta.get("reasoning")
                if rp:
                    if not out["reasoning"]:
                        out.setdefault("first_reasoning_s", round(time.monotonic() - t0, 3))
                    out["reasoning"] += rp
                for tc in delta.get("tool_calls") or []:
                    idx = tc.get("index", 0)
                    slot = out["tool_calls"].setdefault(idx, {"id": None, "name": "", "arguments": ""})
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["name"] += fn["name"]
                    if fn.get("arguments"):
                        slot["arguments"] += fn["arguments"]
                    if not out.get("first_tool_s"):
                        out["first_tool_s"] = round(time.monotonic() - t0, 3)
        out["total_s"] = round(time.monotonic() - t0, 3)
        ttft_keys = [k for k in ("first_content_s", "first_reasoning_s", "first_tool_s") if k in out]
        out["ttft_s"] = min(out[k] for k in ttft_keys) if ttft_keys else None
        return out
    except urllib.error.HTTPError as e:
        try:
            detail = e.read().decode("utf-8", "replace")[:500]
        except OSError:
            detail = ""
        return {"http_error": f"{e.code} {e.reason}: {detail}"}
    except (urllib.error.URLError, OSError, socket.timeout) as e:
        return {"http_error": f"{type(e).__name__}: {e}"}


def chat_nonstream(port: int, body: dict, timeout: float) -> dict:
    url = f"http://{HOST}:{port}/v1/chat/completions"
    payload = dict(body)
    payload["stream"] = False
    t0 = time.monotonic()
    try:
        req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                     method="POST",
                                     headers={"content-type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            obj = json.loads(resp.read().decode())
        return {"total_s": round(time.monotonic() - t0, 3), "response": obj}
    except urllib.error.HTTPError as e:
        try:
            detail = e.read().decode("utf-8", "replace")[:500]
        except OSError:
            detail = ""
        return {"http_error": f"{e.code} {e.reason}: {detail}"}
    except (urllib.error.URLError, OSError, socket.timeout, ValueError) as e:
        return {"http_error": f"{type(e).__name__}: {e}"}

# --------------------------------------------------------------- workload
def filler_text(n_chars: int) -> str:
    parts, total, i = [], 0, 0
    while total < n_chars:
        blk = FILLER_TMPL.format(i=i, a=(i * 7) % 97 + 3,
                                 b=(i * 13) % 31 + 5, c=(i * 17) % 53 + 7)
        parts.append(blk)
        total += len(blk)
        i += 1
    return "".join(parts)


class TokenSizer:
    """Exact token counts: MLX tokenizer in-process, llama /tokenize API."""

    def __init__(self, model: dict, port: int | None = None):
        self.backend, self.port = model["backend"], port
        self._tok = None
        if self.backend == "mlx":
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            from mlx_lm.tokenizer_utils import load
            self._tok = load(snap_dir(model["repo"]))

    def count(self, text: str) -> int:
        if self._tok is not None:
            return len(self._tok.encode(text, add_special_tokens=False))
        raise RuntimeError("GGUF counting goes through trim()/llama /tokenize")

    def trim(self, filler: str, n_tokens: int, tail: str) -> str:
        if self._tok is not None:
            ids = self._tok.encode(filler, add_special_tokens=False)
            body = self._tok.decode(ids[:n_tokens])
            return body + tail
        # GGUF path: llama-server /tokenize + /detokenize
        url = f"http://{HOST}:{self.port}/tokenize"
        req = urllib.request.Request(
            url, data=json.dumps({"content": filler,
                                  "add_special": False}).encode(), method="POST",
            headers={"content-type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            ids = json.loads(r.read().decode())["tokens"]
        req = urllib.request.Request(
            f"http://{HOST}:{self.port}/detokenize",
            data=json.dumps({"tokens": ids[:n_tokens]}).encode(), method="POST",
            headers={"content-type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            body = json.loads(r.read().decode())["content"]
        return body + tail

# ------------------------------------------------------------------- runs
def result_path(model: dict, ctx: int) -> Path:
    return RESULTS / f"{DATE}__{model['slug']}__{model['backend']}__{ctx}.json"


def build_server(model: dict, ctx: int) -> tuple[list[str], dict | None, Path, int]:
    logp = LOGS / f"{model['slug']}__{model['backend']}__{ctx}.server.log"
    if model["backend"] == "mlx":
        env = dict(os.environ)
        env["HF_HUB_OFFLINE"] = "1"
        env["HF_HUB_DISABLE_XET"] = "1"
        cmd = [str(VENV_PY), "-m", "mlx_lm.server",
               "--model", model["repo"], "--host", HOST,
               "--port", str(MLX_PORT), "--max-tokens", "32768",
               "--temp", "0.0", "--top-p", "1.0", "--top-k", "0",
               "--min-p", "0.0", "--prefill-step-size", "512"]
        kv = kv_bytes_per_token(model["repo"])
        if kv:  # prompt cache just big enough for this context, like the app
            cache = min(16 * 2**30, int(kv * ctx) + 2**20)
            cmd += ["--prompt-cache-bytes", str(cache)]
        timeout = max(300, int(model_size_gib(model["repo"]) * 25))
        return cmd, env, logp, timeout
    gguf = sorted(snap_dir(model["repo"]).glob("*.gguf"))[0]
    cmd = [str(LLAMA), "-m", str(gguf), "--host", HOST,
           "--port", str(GGUF_PORT), "-c", str(ctx), "-ngl", "999",
           "-a", model["repo"], "--temp", "0.0", "--top-p", "1.0",
           "--top-k", "0", "--min-p", "0.0", "--n-predict", "32768",
           "--jinja"]
    timeout = max(300, int(model_size_gib(model["repo"]) * 25))
    return cmd, None, logp, timeout


def parse_llama_kv_gib(logpath: Path) -> float | None:
    try:
        txt = logpath.read_text(errors="replace")
        m = re.search(r"KV self size\s*=\s*([\d.]+)\s*MiB", txt)
        if m:
            return round(float(m.group(1)) / 1024, 2)
    except OSError:
        pass
    return None


def measure(model: dict, ctx: int, force: bool) -> dict:
    global _budget_used
    rpath = result_path(model, ctx)
    if rpath.exists() and not force:
        log(f"skip {model['slug']}@{ctx}: {rpath.name} exists")
        return {"file": str(rpath), "status": "exists"}
    if model["ctx_max"] and ctx > model["ctx_max"]:
        log(f"skip {model['slug']}@{ctx}: model max ctx {model['ctx_max']}")
        res = _skeleton(model, ctx)
        res["skipped"] = f"context {ctx} exceeds model max ({model['ctx_max']})"
        _write(res, rpath)
        return {"file": str(rpath), "status": "skipped"}

    # budget estimate: load + long prefill/decode + short + (tools)
    est = 90 + {8192: 120, 32768: 240, 65536: 420}.get(ctx, 300)
    if ctx == 32768 and model["tools"]:
        est += 300
    if budget_remaining() < est:
        log(f"skip {model['slug']}@{ctx}: budget (need ~{est}s, "
            f"have {budget_remaining():.0f}s)")
        res = _skeleton(model, ctx)
        res["skipped"] = (f"wall-clock budget: need ~{est}s, "
                          f"{budget_remaining():.0f}s left")
        _write(res, rpath)
        return {"file": str(rpath), "status": "skipped"}

    res = _skeleton(model, ctx)
    contention = wait_for_owner_idle()
    res["contention"] = contention
    ok, gate = memory_gate(model, ctx)
    res["memory_gate"] = gate
    if not ok:
        log(f"skip {model['slug']}@{ctx}: memory gate {gate}")
        res["skipped"] = f"memory gate not satisfied: {gate}"
        _write(res, rpath)
        return {"file": str(rpath), "status": "skipped"}

    swap_before = swap_used_gib()
    cmd, env, logp, ready_to = build_server(model, ctx)
    port = MLX_PORT if model["backend"] == "mlx" else GGUF_PORT
    res["backend"]["launch_cmd"] = cmd
    res["backend"]["launch_env"] = {k: v for k, v in (env or {}).items()
                                    if k.startswith("HF_")}
    server = Server(f"{model['slug']}@{ctx}", cmd, env, port, logp, ready_to)
    try:
        if not server.wait_ready(ready_to):
            tail = ""
            try:
                tail = "\n".join(logp.read_text(errors="replace").splitlines()[-15:])
            except OSError:
                pass
            res["failed"] = f"server not ready in {ready_to}s"
            res["server_log_tail"] = tail
            _write(res, rpath)
            return {"file": str(rpath), "status": "failed"}
        log(f"{model['slug']}@{ctx} ready in {server.alive_s()}s "
            f"(budget left {budget_remaining() - server.alive_s():.0f}s)")
        # mlx_lm answers /v1/models before weights are resident; a tiny
        # completion forces the load so measured runs exclude it.
        warm = stream_chat(port, {"model": model["repo"], "max_tokens": 4,
                                  "temperature": 0,
                                  "messages": [{"role": "user",
                                                "content": "Say OK"}]},
                           timeout=max(300, ready_to))
        if "http_error" in warm:
            res["failed"] = f"warmup failed: {warm['http_error']}"
            _write(res, rpath)
            return {"file": str(rpath), "status": "failed"}
        res["model_load_s"] = server.alive_s()
        log(f"{model['slug']}@{ctx} weights loaded (warmup done) at "
            f"{server.alive_s()}s, ttft={warm.get('ttft_s')}s")

        out_tokens, margin = 256, 512
        n_prompt = ctx - margin
        sizer = TokenSizer(model, port=port)
        filler = filler_text(int(n_prompt * 3.8))
        long_prompt = sizer.trim(filler, n_prompt, TAIL)
        res["workload"] = {
            "long_prompt_target_tokens": n_prompt,
            "long_prompt_chars": len(long_prompt),
            "filler": "deterministic repeated Python record-processing blocks "
                      f"(filler_text in bench.py), seed-free; + fixed tail question",
            "short_prompt": SHORT_PROMPT,
            "max_tokens": out_tokens,
            "prompt_note": "prompt sized to ctx-512 tokens, exact count via "
                           "backend tokenizer (mlx_lm in-process / llama /tokenize)",
        }

        req_to = max(180, int(ctx / 40))  # 64K -> ~27 min hard cap
        # R1: long prompt (prefill + decode)
        r1 = stream_chat(port, {"model": model["repo"], "max_tokens": out_tokens,
                                "temperature": 0,
                                "messages": [{"role": "user",
                                              "content": long_prompt}]},
                         timeout=req_to)
        res["raw"]["long"] = _slim(r1)
        _swap_guard(res, swap_before, server, rpath)
        if res.get("aborted"):
            return {"file": str(rpath), "status": "aborted"}

        # R2: short prompt (interactive TTFT)
        r2 = stream_chat(port, {"model": model["repo"], "max_tokens": out_tokens,
                                "temperature": 0,
                                "messages": [{"role": "user",
                                              "content": SHORT_PROMPT}]},
                         timeout=max(120, int(ctx / 40)))
        res["raw"]["short"] = _slim(r2)
        _swap_guard(res, swap_before, server, rpath)
        if res.get("aborted"):
            return {"file": str(rpath), "status": "aborted"}

        m = {}
        usage1, usage2 = r1.get("usage") or {}, r2.get("usage") or {}
        m["ttft_short_s"] = r2.get("ttft_s")
        m["ttft_long_s"] = r1.get("ttft_s")
        ptok = usage1.get("prompt_tokens")
        ctok = usage1.get("completion_tokens")
        m["prompt_tokens"] = ptok
        m["completion_tokens_long"] = ctok
        m["completion_tokens_short"] = usage2.get("completion_tokens")
        tim = r1.get("timings") or {}
        if tim.get("prompt_n") and tim.get("prompt_ms"):
            m["prefill_tok_s"] = round(tim["prompt_n"] / (tim["prompt_ms"] / 1000), 1)
            m["prefill_method"] = "server timings (llama-server prompt_n/prompt_ms)"
        elif ptok and r1.get("ttft_s"):
            m["prefill_tok_s"] = round(ptok / r1["ttft_s"], 1)
            m["prefill_method"] = "prompt_tokens / client TTFT (includes HTTP overhead)"
        if tim.get("predicted_n") and tim.get("predicted_ms"):
            m["decode_tok_s"] = round(tim["predicted_n"] / (tim["predicted_ms"] / 1000), 1)
            m["decode_method"] = "server timings (predicted_n/predicted_ms)"
        elif ctok and r1.get("ttft_s") and r1.get("total_s"):
            denom = r1["total_s"] - r1["ttft_s"]
            if denom > 0 and ctok > 1:
                m["decode_tok_s"] = round((ctok - 1) / denom, 1)
                m["decode_method"] = "(completion_tokens-1)/(total_s - ttft_s), client stream"
        res["measurements"] = m

        if ctx == 32768 and model["tools"]:
            res["tool_json_tests"] = run_tool_json_tests(model, port)
            _swap_guard(res, swap_before, server, rpath)
            if res.get("aborted"):
                return {"file": str(rpath), "status": "aborted"}

        res["peak_rss_gib"] = round(server.peak_rss / 2**30, 2)
        res["rss_after_load_gib"] = server.rss_after_load
        if model["backend"] == "gguf":
            kv_actual = parse_llama_kv_gib(logp)
            if kv_actual:
                res["kv_cache_allocated_gib"] = kv_actual
        res["swap"] = {"before_gib": swap_before, "after_gib": swap_used_gib()}
        res["swap"]["delta_gib"] = (round(res["swap"]["after_gib"]
                                          - swap_before, 2)
                                    if swap_before is not None
                                    and res["swap"]["after_gib"] is not None else None)
        _write(res, rpath)
        return {"file": str(rpath), "status": "ok"}
    finally:
        server.stop()
        spend_budget(server.alive_s())


def _slim(r: dict) -> dict:
    out = {k: v for k, v in r.items() if k != "content"}
    if "content" in r:
        c = r["content"]
        out["content_len_chars"] = len(c)
        out["content_sha256_16"] = hashlib.sha256(c.encode()).hexdigest()[:16]
        out["content_head"] = c[:160]
    if r.get("reasoning"):
        out["reasoning_len_chars"] = len(r["reasoning"])
    return out


def _swap_guard(res: dict, swap_before: float | None, server: Server, rpath: Path):
    now = swap_used_gib()
    if swap_before is None or now is None:
        return
    delta = round(now - swap_before, 2)
    if delta > SWAP_ABORT_GIB:
        log(f"ABORT: swap grew {delta} GiB during run")
        res["aborted"] = f"swap delta {delta} GiB exceeded {SWAP_ABORT_GIB} GiB"
        res["swap"] = {"before_gib": swap_before, "after_gib": now,
                       "delta_gib": delta}
        res["peak_rss_gib"] = round(server.peak_rss / 2**30, 2)
        _write(res, rpath)


def run_tool_json_tests(model: dict, port: int) -> dict:
    log(f"tool + JSON tests for {model['slug']}")
    out = {"tool_calls": {"mode": "OpenAI tools, tool_choice auto, temp 0",
                          "results": []},
           "json_mode": {"requested": "response_format json_object",
                         "results": []}}
    thinking_kw = {"chat_template_kwargs": {"enable_thinking": False}}

    def send(body, timeout=180):
        r = stream_chat(port, body, timeout=timeout)
        if "http_error" in r and thinking_kw.items() <= body.items():
            b2 = {k: v for k, v in body.items() if k != "chat_template_kwargs"}
            r2 = stream_chat(port, b2, timeout=timeout)
            r2["retried_without_thinking_kwarg"] = True
            return r2
        return r

    for prompt, want_name, want_arg in TOOL_PROMPTS:
        body = {"model": model["repo"], "max_tokens": 384, "temperature": 0,
                "tools": TOOLS_SPEC, "tool_choice": "auto",
                "messages": [{"role": "user", "content": prompt}]}
        body.update(thinking_kw)
        r = send(body)
        entry = {"prompt": prompt, "expected_tool": want_name}
        if "http_error" in r:
            entry["error"] = r["http_error"]
            entry["ok"] = False
        else:
            calls = list((r.get("tool_calls") or {}).values())
            entry["tool_calls_raw"] = [
                {"name": c.get("name"), "arguments": (c.get("arguments") or "")[:300]}
                for c in calls]
            entry["ok"] = False
            if calls:
                name = (calls[0].get("name") or "").strip()
                entry["name"] = name
                try:
                    args = json.loads(calls[0].get("arguments") or "")
                    entry["arguments_parsed"] = True
                    entry["ok"] = name == want_name and isinstance(args, dict) \
                        and want_arg in json.dumps(args).lower()
                    entry["arguments"] = args
                except ValueError:
                    entry["arguments_parsed"] = False
            entry["finish_reason"] = r.get("finish")
            if r.get("content"):
                entry["content_instead"] = r["content"][:200]
        out["tool_calls"]["results"].append(entry)
    out["tool_calls"]["success_count"] = sum(1 for e in out["tool_calls"]["results"] if e.get("ok"))

    json_mode_used = "response_format json_object"
    for prompt in JSON_PROMPTS:
        body = {"model": model["repo"], "max_tokens": 384, "temperature": 0,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "user", "content": prompt +
                              " Return ONLY the JSON object, no other text."}]}
        body.update(thinking_kw)
        r = send(body)
        entry = {"prompt": prompt[:80]}
        if "http_error" in r:
            body.pop("response_format")
            r = stream_chat(port, body, timeout=180)
            json_mode_used = "prompt-only (server rejected json_object)"
            entry["fallback_prompt_only"] = True
        if "http_error" in r:
            entry["error"] = r["http_error"]
            entry["parsed"] = False
        else:
            text = r.get("content") or r.get("reasoning") or ""
            if not r.get("content") and r.get("reasoning"):
                entry["text_from"] = "reasoning"
            entry["parsed"] = False
            entry["schema_valid"] = False
            try:
                obj = json.loads(_strip_fence(text))
                entry["parsed"] = True
                entry["schema_valid"] = all(
                    k in obj and isinstance(obj[k], t) and
                    (not isinstance(obj[k], bool) or t is bool)
                    for k, t in JSON_SCHEMA.items())
                entry["object"] = obj
            except ValueError:
                entry["text_head"] = text[:200]
        out["json_mode"]["results"].append(entry)
    out["json_mode"]["mode"] = json_mode_used
    out["json_mode"]["parse_success"] = sum(1 for e in out["json_mode"]["results"] if e.get("parsed"))
    out["json_mode"]["schema_valid_count"] = sum(1 for e in out["json_mode"]["results"] if e.get("schema_valid"))
    return out


def _strip_fence(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z]*\n?", "", t)
        t = re.sub(r"\n?```$", "", t)
    return t.strip()


def _skeleton(model: dict, ctx: int) -> dict:
    return {
        "schema": "mlx-stack-bench/1",
        "date": dt.datetime.now().isoformat(timespec="seconds"),
        "hardware": HW,
        "backend": {"name": "mlx_lm.server" if model["backend"] == "mlx" else "llama-server",
                    "versions": VERSIONS,
                    "port": MLX_PORT if model["backend"] == "mlx" else GGUF_PORT},
        "model": {"repo": model["repo"], "slug": model["slug"],
                  "backend": model["backend"], "quantization": model["quant"],
                  "size_gib": model_size_gib(model["repo"]),
                  "max_position_embeddings": model["ctx_max"] or None,
                  "note": model["note"] or None},
        "ctx": ctx,
        "raw": {},
        "skipped": None, "failed": None, "aborted": None,
    }


def _public(obj):
    """Drop the home directory from every string: results are published."""
    if isinstance(obj, dict):
        return {k: _public(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_public(v) for v in obj]
    if isinstance(obj, str):
        return obj.replace(str(HOME), "~")
    return obj


def _write(res: dict, path: Path) -> None:
    path.write_text(json.dumps(_public(res), indent=1, default=str) + "\n")
    log(f"wrote {path.name} (status="
        f"{res.get('skipped') and 'skipped' or res.get('failed') and 'failed' or res.get('aborted') and 'aborted' or 'ok'})")

# ------------------------------------------------------------------- main
HW = hardware()
VERSIONS = backend_versions()


def cmd_list(_args):
    for m in MODELS:
        size = model_size_gib(m["repo"])
        kv = kv_bytes_per_token(m["repo"])
        print(f"{m['slug']:26} {m['backend']:5} {size:7.2f} GiB "
              f"kv/tok={kv and int(kv)}B ctxs={m['ctxs']} tools={m['tools']}")
    print(f"\nbudget {BUDGET_S}s | headroom {HEADROOM_GIB} GiB | "
          f"swap abort {SWAP_ABORT_GIB} GiB")


def cmd_run(args):
    only = set(args.only.split(",")) if args.only else None
    ctxs = [int(c) for c in args.ctx.split(",")] if args.ctx else None
    RESULTS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    log(f"bench start: budget={BUDGET_S}s models="
        f"{[m['slug'] for m in MODELS if not only or m['slug'] in only]}")
    for m in MODELS:
        if only and m["slug"] not in only:
            continue
        for ctx in (ctxs or m["ctxs"]):
            if ctx not in m["ctxs"] and ctxs:
                log(f"{m['slug']}: ctx {ctx} not in model plan {m['ctxs']}")
                continue
            try:
                measure(m, ctx, args.force)
            except Exception as exc:  # keep later models runnable
                import traceback
                log(f"ERROR in {m['slug']}@{ctx}: {exc}")
                with open(GROWTH / f"console-{DATE}.log", "a") as f:
                    f.write(traceback.format_exc() + "\n")
    log(f"bench done: budget used {_budget_used:.0f}s / {BUDGET_S}s")
    build_index()


def build_index():
    rows = []
    for f in sorted(RESULTS.glob(f"{DATE}__*.json")):
        try:
            res = json.loads(f.read_text())
        except ValueError:
            continue
        mm = res.get("measurements") or {}
        rows.append({
            "file": f.name,
            "model": res["model"]["repo"], "slug": res["model"]["slug"],
            "backend": res["model"]["backend"], "ctx": res["ctx"],
            "status": ("skipped" if res.get("skipped") else
                       "failed" if res.get("failed") else
                       "aborted" if res.get("aborted") else "ok"),
            "ttft_short_s": mm.get("ttft_short_s"),
            "ttft_long_s": mm.get("ttft_long_s"),
            "prefill_tok_s": mm.get("prefill_tok_s"),
            "decode_tok_s": mm.get("decode_tok_s"),
            "prompt_tokens": mm.get("prompt_tokens"),
            "peak_rss_gib": res.get("peak_rss_gib"),
            "swap_delta_gib": (res.get("swap") or {}).get("delta_gib"),
            "kv_allocated_gib": res.get("kv_cache_allocated_gib"),
        })
    idx = {"generated": dt.datetime.now().isoformat(timespec="seconds"),
           "hardware": HW, "versions": VERSIONS,
           "budget_seconds": BUDGET_S, "rows": rows}
    (RESULTS / "index.json").write_text(json.dumps(_public(idx), indent=1) + "\n")
    log(f"index.json: {len(rows)} rows")


def cmd_index(_args):
    build_index()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list").set_defaults(func=cmd_list)
    run = sub.add_parser("run")
    run.add_argument("--only", help="comma-separated slugs")
    run.add_argument("--ctx", help="comma-separated contexts (subset of plan)")
    run.add_argument("--force", action="store_true", help="overwrite results")
    run.set_defaults(func=cmd_run)
    sub.add_parser("index").set_defaults(func=cmd_index)
    args = ap.parse_args()
    if not VENV_PY.exists():
        sys.exit(f"venv python missing: {VENV_PY}")
    if not LLAMA.exists():
        sys.exit(f"llama-server missing: {LLAMA}")
    args.func(args)


if __name__ == "__main__":
    main()
