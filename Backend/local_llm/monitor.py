"""Telemetry readers for the app's Monitor: port status, the stack's
processes, log tails, and the perf state parsed from the servers' logs.

The tok/s numbers come from TOKPS lines that our mlx_lm.server wrapper
(local_llm.mlxwrap) prints into ~/.mlx-stack/logs/mlx-server.log and
~/.mlx-stack/logs/mlx-small.log ~once a second; GGUF stacks (llama-server)
have no wrapper — the request in flight is read from GET /slots and its
progress lines, and a finished request from its perf summary. A Phollama
stack is asked for its telemetry endpoint (GET /v1/telemetry)."""
import os
import re
import socket
import json
import time
import urllib.request

import psutil

from . import phollama
from .net import HOST


def _tail(path: str, window: int) -> str:
    """The last `window` bytes of a log file as text."""
    with open(path, "rb") as f:
        f.seek(max(0, os.path.getsize(path) - window))
        return f.read().decode("utf-8", "replace")


def top_eaters(k: int = 3, exclude_pids=()) -> list:
    """Top-k third-party processes by RSS as (rss, pid, name) — the kill
    candidates under memory pressure. Our own model processes are
    excluded: they are listed separately with their own RSS."""
    me = os.getpid()
    best = []
    for p in _safe_process_iter():
        try:
            if p.pid in (0, me) or p.pid in exclude_pids:
                continue
            rss = p.memory_info().rss
            if rss < 300 * 1024 * 1024:   # sub-300MB is not a lever
                continue
            best.append((rss, p.pid, os.path.basename(p.name() or "?")))
        except (psutil.Error, OSError, SystemError):
            continue
    best.sort(reverse=True)
    return best[:k]


def port_ok(port: int) -> bool:
    try:
        with socket.socket() as s:
            s.settimeout(0.4)
            return s.connect_ex((HOST, port)) == 0
    except OSError:
        return False


def _safe_process_iter():
    """psutil.process_iter() with no attrs, hardened: macOS denies
    sysctl(KERN_PROCARGS2) for other users' processes, and current
    psutil/macOS builds leak that as SystemError/PermissionError instead
    of the AccessDenied that as_dict() would skip — so attrs-based
    iteration dies mid-generator (and emptied the process list with it).
    Attrs must be fetched by the caller under try/except; instance
    caching still lives in process_iter, keeping cpu_percent() deltas."""
    it = psutil.process_iter()
    while True:
        try:
            p = next(it)
        except StopIteration:
            return
        except (psutil.Error, OSError, SystemError):
            continue   # one unreadable pid must not end the scan
        yield p


def watch_procs(small_port: int = 0, mlx_port: int = 0):
    """[(label, Process)] for the stack's model servers: "mlx_lm.server",
    "llama-server" or "Phollama" on mlx_port, "mlx-small" on small_port; 0
    accepts any port. A model server the user runs for something else is
    left out.
    process_iter caches instances, so cpu_percent() between frames yields
    meaningful deltas."""
    out = []
    for p in _safe_process_iter():
        try:
            cmd = " ".join(p.cmdline() or ())
        except (psutil.Error, OSError, SystemError):
            continue
        if "mlx_lm.server" in cmd or "local_llm.mlxwrap" in cmd:
            on_small = bool(small_port) and f"--port {small_port}" in cmd
            if on_small or not mlx_port or f"--port {mlx_port}" in cmd:
                out.append(("mlx-small" if on_small else "mlx_lm.server", p))
        elif "llama-server" in cmd and (not mlx_port or f"--port {mlx_port}" in cmd):
            out.append(("llama-server", p))
        elif _PHOLLAMA.search(cmd) and (not mlx_port or f"--port {mlx_port}" in cmd):
            out.append(("Phollama", p))
    return out


def tail_errors(path: str, k: int = 2):
    """Last k error lines of a log, skipping benign disconnect noise
    (a client dropping mid-response logs a scary-but-harmless
    BrokenPipeError traceback in the servers). Only the tail of the file
    is read — cheap on a live log, no multi-megabyte scans."""
    try:
        data = _tail(path, 65536)
    except OSError:
        return []
    tokens = ("ERROR", "CRITICAL", "Traceback", "Exception")
    benign = ("BrokenPipeError", "ConnectionResetError", "ConnectionAbortedError")
    hits = []
    # logging writes each record between dash separators — and the final
    # exception line of a traceback can land in the block after one, so
    # check the block and its successor before calling it a real error
    blocks = data.split("-" * 40)
    for i, block in enumerate(blocks):
        if not any(t in block for t in tokens):
            continue
        window = block + (blocks[i + 1] if i + 1 < len(blocks) else "")
        if any(b in l for l in window.splitlines() for b in benign):
            continue  # client hung up mid-response — the request was fine
        hits.extend(l for l in block.splitlines()
                    if any(t in l for t in tokens))
    return hits[-k:]


def tail_lines(path: str, k: int = 2, window: int = 262144):
    """Last k log lines (not only errors): generation progress, requests.
    Reads up to `window` bytes of tail — enough history for scrolling."""
    try:
        data = _tail(path, window)
    except OSError:
        return []
    lines = [l for l in data.splitlines() if l.strip()]
    return lines[-k:]


_TOKPS_LIVE = re.compile(r"^TOKPS live #(\d+) ([\d.]+)")
_TOKPS_PRE = re.compile(r"^TOKPS prefill #(\d+) (\d+)")
_TOKPS_DONE = re.compile(r"^TOKPS done (.+)")
_TOKPS_CONTEXT = re.compile(r"^TOKPS context (\d+)")
_TOKPS_ACTIVE = re.compile(r"^TOKPS active (\d+)")
_DONE_CONTEXT = re.compile(
    r"^(\d+) tok.*? prompt (\d+) tok, (\d+) cached"
    r"(?: \(([\d.]+)s to first\))?")
_PREFILL_CONTEXT = re.compile(r"Prompt processing progress: \d+/(\d+)")

# llama-server has no TOKPS lines. Its per-request summaries stand in for a
# finished request (format verified on builds b11899 and b13032); the request
# in flight is read from GET /slots and from its progress lines, because a
# summary only appears once the request is over. The prompt line is checked
# first — "prompt eval time" contains "eval time" as a substring.
_LLAMA_PRE = re.compile(r"prompt eval time =\s*[\d.]+ ms /\s*(\d+) tokens"
                        r".*?([^\s(,]+) tokens per second")
_LLAMA_EVAL = re.compile(r"(?<!prompt )eval time =\s*[\d.]+ ms /\s*(\d+)"
                         r" (?:runs|tokens).*?([^\s(,]+) tokens per second")
# b13032 prefixes slot lines with the slot and the task; older builds log the
# bare summary.
_LLAMA_SLOT_LINE = re.compile(r"slot print_timing: id\s+\d+ \| task (\d+) \| (.*)$")
_LLAMA_DECODING = re.compile(r"n_gen =\s*(\d+), tg =\s*[\d.]+ t/s, tg_3s =\s*([\d.]+) t/s")
_LLAMA_PREFILL = re.compile(r"prompt processing, n_tokens =\s*(\d+), progress = [\d.]+,"
                            r" t =\s*[\d.]+ s / ([^\s]+) tokens per second")

# The stack's own probes: the watchdog asks for one token, the warm-up for
# eight, from a prompt of a few tokens. A harness request carries a system
# prompt and tool schemas, so it is never this small — the rule mlxwrap
# applies to MLX traffic from its content.
_PROBE_PROMPT_TOKENS = 32
_PROBE_OUTPUT_TOKENS = 8

# A Phollama server carries no alias flag: the binary's name plus "serve"
# and --port tell one of this stack from a Phollama the user runs elsewhere
_PHOLLAMA = re.compile(r"phollama serve", re.IGNORECASE)


def _llama_perf(data: str):
    """Perf state plus the latest request's prompt+output context."""
    n_eval = n_pre = 0
    rate = pre_rate = 0.0
    summary = ""
    prompt = context = None
    for l in data.splitlines():
        if m := _LLAMA_PRE.search(l):
            n_pre += 1
            pre_rate = _safe_float(m[2])
            prompt = context = int(m[1])
        elif m := _LLAMA_EVAL.search(l):
            n_eval += 1
            rate = _safe_float(m[2])
            summary = f"{m[1]} tokens at {rate:.1f} tok/s"
            if prompt is not None:
                context = prompt + int(m[1])
    return n_eval, rate, n_pre, pre_rate, summary, context, None


def _safe_float(s: str) -> float:
    try:
        return float(s)          # "inf" (0-time prompt eval) -> 0, not a crash
    except ValueError:
        return 0.0


def tail_tokps(path: str):
    """Perf state plus the latest request's prompt+output context.

    The seq numbers advance ~1/s while the model generates, so an unchanged
    seq means "not generating right now". Prefill progress exposes the prompt
    size before completion; the done line adds generated tokens. GGUF runs
    fall back to llama-server perf lines (one tick per request)."""
    try:
        data = _tail(path, 16384)
    except OSError:
        return -1, 0.0, -1, 0.0, "", None, None
    live, pre = (-1, 0.0), (-1, 0.0)
    summary = ""
    context = active = None
    for l in data.splitlines():
        if m := _TOKPS_LIVE.match(l):
            live = (int(m[1]), float(m[2]))
        elif m := _TOKPS_PRE.match(l):
            pre = (int(m[1]), int(m[2]))
        elif m := _TOKPS_DONE.match(l):
            summary = m[1]
            if done := _DONE_CONTEXT.match(summary):
                context = int(done[1]) + int(done[2])
        elif m := _TOKPS_CONTEXT.match(l):
            context = int(m[1])
        elif m := _TOKPS_ACTIVE.match(l):
            active = int(m[1])
        elif m := _PREFILL_CONTEXT.search(l):
            context = int(m[1])
    if (live[0] < 0 and pre[0] < 0 and not summary
            and context is None and active is None):
        return _llama_perf(data)
    return live[0], live[1], pre[0], pre[1], summary, context, active


def _internal_completion(prompt_tokens: int, output_tokens: int) -> bool:
    """Whether a finished llama-server request was one of the stack's probes."""
    return (prompt_tokens <= _PROBE_PROMPT_TOKENS
            and output_tokens <= _PROBE_OUTPUT_TOKENS)


def _split_slot_line(line: str):
    """(task id or None, the rest of the line) of a llama-server log line."""
    m = _LLAMA_SLOT_LINE.search(line)
    return (m[1], m[2]) if m else (None, line)


def llama_completions(data: str, prompts: dict | None = None) -> int:
    """How many harness requests finished in a piece of llama-server log.
    `prompts`, when given, remembers each task's prompt size across calls, so
    the stack's probes are not counted."""
    prompts = {} if prompts is None else prompts
    count = 0
    for line in data.splitlines():
        task, rest = _split_slot_line(line)
        if m := _LLAMA_PRE.search(rest):
            if task is not None:
                prompts[task] = int(m[1])
                if len(prompts) > 256:
                    prompts.pop(next(iter(prompts)))
        elif m := _LLAMA_EVAL.search(rest):
            prompt = prompts.pop(task, None) if task is not None else None
            if prompt is not None and _internal_completion(prompt, int(m[1])):
                continue
            count += 1
    return count


def _llama_last_real(data: str) -> dict | None:
    """The last finished harness request in a llama-server log tail:
    {"pre_rate", "rate", "summary", "context"}; probes do not count."""
    prompts: dict[str, int] = {}
    pending = None            # the prompt line of the request being finished
    last = None
    for line in data.splitlines():
        task, rest = _split_slot_line(line)
        if m := _LLAMA_PRE.search(rest):
            if task is not None:
                prompts[task] = int(m[1])
            pending = (int(m[1]), _safe_float(m[2]))
        elif m := _LLAMA_EVAL.search(rest):
            prompt = prompts.pop(task, None) if task is not None else None
            output = int(m[1])
            if prompt is not None and _internal_completion(prompt, output):
                pending = None
                continue
            base, pre_rate = pending if pending else (0, 0.0)
            rate = _safe_float(m[2])
            last = {"pre_rate": pre_rate, "rate": rate,
                    "summary": f"{output} tokens at {rate:.1f} tok/s",
                    "context": (prompt if prompt is not None else base) + output}
            pending = None
    return last


def _llama_last_lines(data: str):
    """(decoding, prefill): the last progress line of each kind in a
    llama-server log tail, each as (task, tokens, rate)."""
    decoding = prefill = None
    for line in data.splitlines():
        task, rest = _split_slot_line(line)
        if task is None:
            continue
        if m := _LLAMA_DECODING.search(rest):
            decoding = (task, int(m[1]), _safe_float(m[2]))
        elif m := _LLAMA_PREFILL.search(rest):
            prefill = (task, int(m[1]), _safe_float(m[2]))
    return decoding, prefill


def _slot_prompt(slot: dict) -> int:
    return int(slot.get("n_prompt_tokens") or 0)


def _slot_decoded(slot: dict) -> int:
    """Tokens a slot has generated; `next_token` is a one-item list."""
    tokens = slot.get("next_token") or []
    first = tokens[0] if tokens and isinstance(tokens[0], dict) else {}
    return int(first.get("n_decoded") or 0)


def _slot_is_probe(slot: dict) -> bool:
    """A busy slot running one of the stack's probes (watchdog, warm-up)."""
    params = slot.get("params") or {}
    limit = params.get("n_predict", params.get("max_tokens"))
    return (_slot_prompt(slot) <= _PROBE_PROMPT_TOKENS
            and isinstance(limit, (int, float)) and limit <= _PROBE_OUTPUT_TOKENS)


class LlamaPerf:
    """What a llama-server is doing right now, sampled once per snapshot.

    GET /slots says which slot is busy, how large its prompt is and how much
    it has decoded; the server's progress lines give the rates. The two seq
    counters advance by one per sample while their phase lasts — the way the
    MLX wrapper's TOKPS lines do — so a long answer reads as generating on
    every tick and the context grows with it. One instance per server port."""

    def __init__(self, port: int):
        self.port = port
        self.live_seq = 0
        self.pre_seq = 0
        self._task = None          # the task last seen busy, and when it was first seen
        self._seen = 0.0
        self._decoding_since = None
        self._context = None       # the last finished request's context

    def _slots(self):
        try:
            with urllib.request.urlopen(f"http://{HOST}:{self.port}/slots",
                                        timeout=1) as r:
                slots = json.loads(r.read().decode("utf-8", "replace"))
        except (OSError, ValueError):
            return None
        return slots if isinstance(slots, list) else None

    def sample(self, path: str):
        """The perf tuple of tail_tokps() for a llama-server."""
        try:
            data = _tail(path, 16384)
        except OSError:
            data = ""
        slots = self._slots()
        if slots is None:                  # an older build, or the server is gone
            return tail_tokps(path)
        last = _llama_last_real(data)
        if last:
            self._context = last["context"]
        live, pre = (-1, 0.0), (-1, 0.0)
        context = self._context
        summary = last["summary"] if last else ""
        busy = [s for s in slots if isinstance(s, dict) and s.get("is_processing")
                and not _slot_is_probe(s)]
        if busy:
            slot = max(busy, key=lambda s: _slot_prompt(s) + _slot_decoded(s))
            task = str(slot.get("id_task"))      # the log names it as text too
            now = time.monotonic()
            if task != self._task:
                self._task, self._seen, self._decoding_since = task, now, None
            prompt = _slot_prompt(slot)
            processed = int(slot.get("n_prompt_tokens_processed") or 0)
            decoded = _slot_decoded(slot)
            context = prompt + decoded
            decoding, prefill = _llama_last_lines(data)
            if decoded == 0 and processed < prompt:       # reading the prompt
                self.pre_seq += 1
                rate = (prefill[2] if prefill and prefill[0] == task
                        else processed / max(now - self._seen, 0.001))
                pre = (self.pre_seq, rate)
            else:                                        # generating
                if self._decoding_since is None:
                    self._decoding_since = (now, decoded)
                self.live_seq += 1
                since, then = self._decoding_since
                rate = (decoding[2] if decoding and decoding[0] == task
                        else (decoded - then) / max(now - since, 0.001))
                live = (self.live_seq, rate)
        else:
            self._task = None
        return live[0], live[1], pre[0], pre[1], summary, context, len(busy)


# --- Phollama -----------------------------------------------------------------------
#
# A Phollama server logs almost nothing per request. Its telemetry endpoint
# (GET /v1/telemetry, it takes the stack key) names each slot's phase and how
# far the request is, and lists the requests that finished with their timings.

# Rates are measured over roughly this many seconds of samples, like
# llama-server's tg_3s rather than a single second's burst
_RATE_WINDOW = 3.0


def _slot_is_phollama_probe(slot: dict) -> bool:
    """A busy Phollama slot running one of the stack's probes (watchdog,
    warm-up): a few prompt tokens and a token limit no harness asks for."""
    limit = slot.get("max_tokens")
    return (int(slot.get("prompt_tokens") or 0) <= _PROBE_PROMPT_TOKENS
            and isinstance(limit, (int, float)) and limit <= _PROBE_OUTPUT_TOKENS)


def _phollama_harness(item: dict) -> bool:
    """A finished Phollama request that came from a harness: it was answered
    and is not one of the stack's probes."""
    prompt, output = item.get("prompt_tokens"), item.get("completion_tokens")
    return (item.get("http_status") == 200
            and isinstance(prompt, int) and isinstance(output, int)
            and not (prompt <= _PROBE_PROMPT_TOKENS
                     and output <= _PROBE_OUTPUT_TOKENS))


class PhollamaPerf:
    """What a Phollama server is doing right now, sampled once per snapshot:
    the tuple of tail_tokps(), plus the harness requests finished since the
    server came up.

    The two seq counters advance by one per sample while their phase lasts —
    the way the MLX wrapper's TOKPS lines do — so a long answer reads as
    generating on every tick and the context grows with it. One instance
    per model port."""

    def __init__(self, port: int, key: str):
        self.port, self.key = port, key
        self.live_seq = 0
        self.pre_seq = 0
        self.requests = 0
        self._newest = 0       # newest request id seen; ids start over when the server restarts
        self._seen: set = set()
        self._summary = ""
        self._context = None
        self._read: list[tuple[float, int, int]] = []     # (time, prompt, tokens) of recent samples

    def _finished(self, done: list) -> None:
        """Count the harness requests among the finished ones (newest first)
        and keep the newest of them for the summary."""
        ids = [item["id"] for item in done
               if isinstance(item, dict) and isinstance(item.get("id"), int)]
        newest = max(ids, default=0)
        if newest < self._newest:        # the server was restarted: ids start over
            self.requests, self._seen = 0, set()
        self._newest = max(newest, self._newest)
        for item in reversed(done):      # oldest first, so the newest is kept last
            if not isinstance(item, dict) or item.get("id") in self._seen:
                continue
            self._seen.add(item.get("id"))
            if _phollama_harness(item):
                self.requests += 1
                self._remember(item)

    def _remember(self, item: dict) -> None:
        """Summary and context of a finished request, in the shape of the
        MLX wrapper's done line (the window reads TTFT and uncached tokens
        from it)."""
        prompt, output = item["prompt_tokens"], item["completion_tokens"]
        cached = int(item.get("cached_prompt_tokens") or 0)
        self._summary = (f"{output} tok at {item.get('decode_tok_per_sec') or 0:.1f} tok/s"
                         f" · prompt {prompt} tok, {cached} cached"
                         f" ({(item.get('prefill_ms') or 0) / 1000:.1f}s to first)")
        self._context = prompt + output

    def _rate(self, now: float, tag: int, tokens: int) -> float | None:
        """Tokens per second over the recent samples of one phase of a
        request (`tag`: the prompt while generating, a negative one while
        it is read); None until there is a second sample."""
        self._read.append((now, tag, tokens))
        self._read = [s for s in self._read
                      if now - s[0] <= _RATE_WINDOW and s[1] == tag]
        since, _tag, start = self._read[0]
        return (tokens - start) / (now - since) if now > since else None

    def sample(self):
        """The perf tuple of tail_tokps() plus the request count."""
        data = phollama.telemetry(self.port, self.key)
        idle = (-1, 0.0, -1, 0.0, self._summary, self._context, None, self.requests)
        if not data:
            return idle
        engine = data.get("engine") if isinstance(data.get("engine"), dict) else {}
        done = data.get("recent_requests")
        self._finished(done if isinstance(done, list) else [])
        slots = [s for s in engine.get("slots") or [] if isinstance(s, dict)]
        busy = [s for s in slots
                if s.get("phase") not in (None, "idle") and not _slot_is_phollama_probe(s)]
        active = len(busy) + int(engine.get("pending_requests") or 0)
        live, pre, context = (-1, 0.0), (-1, 0.0), self._context
        if not busy:
            self._read.clear()
        else:
            slot = max(busy, key=lambda s: int(s.get("prompt_tokens") or 0)
                       + int(s.get("generated_tokens") or 0))
            prompt = int(slot.get("prompt_tokens") or 0)
            read = int(slot.get("prefill_done_tokens") or 0)
            generated = int(slot.get("generated_tokens") or 0)
            now = time.monotonic()
            context = prompt + generated
            if generated == 0 and read < prompt:     # reading the prompt
                self.pre_seq += 1
                pre = (self.pre_seq, self._rate(now, -prompt - 1, read) or 0.0)
            else:                                    # generating
                self.live_seq += 1
                live = (self.live_seq, self._rate(now, prompt, generated)
                        or float(slot.get("current_tok_per_sec") or 0))
        return (*live, *pre, self._summary, context, active, self.requests)
