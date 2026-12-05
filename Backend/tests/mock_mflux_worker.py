#!/usr/bin/env python3
"""A stand-in for local_llm/mflux_worker.py used by the automated tests.

Speaks the same newline-delimited JSON protocol, needs nothing but the
standard library, and never loads a model. MOCK_WORKER_BEHAVIOR selects what
it does during a generation:

  normal          stages, progress, a small PNG, done
  crash           exits (simulates a worker crash or an out-of-memory kill)
  hang            never reaches a step, so cancel needs the grace period
  ignore_cancel   keeps stepping after a cancel request
  fail_memory     reports an out-of-memory failure
  slow            3 steps of 0.6 s each (for progress and cancel mid-run)
"""
import json
import os
import struct
import sys
import threading
import time
import zlib

BEHAVIOR = os.environ.get("MOCK_WORKER_BEHAVIOR", "normal")
LOADED = None
CANCEL = threading.Event()
ACTIVE = {"job": None}


def slow_factor() -> float:
    """Tests slow the clock a job reports through a control file, without a
    worker restart (the behavior itself is read at start)."""
    path = os.environ.get("MOCK_CONTROL")
    try:
        return float(json.load(open(path)).get("slow_factor") or 1)
    except (OSError, ValueError, AttributeError):
        return 1.0


def emit(payload):
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def reply(rid, **payload):
    emit({"id": rid, "ok": not payload.get("error"), **payload})


def png(path):
    """A 64x64 image with a solid colour: a real file, no image library."""
    if path.endswith(".jpg"):
        try:
            from PIL import Image
            image = Image.new("RGB", (64, 64), (40, 120, 200))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            image.save(path + ".part", format="JPEG", quality=90)
            os.replace(path + ".part", path)
            return
        except ImportError:
            pass
    raw = b"".join(b"\x00" + bytes([40, 120, 200] * 64) for _ in range(64))
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff))
    body = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 64, 64, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".part", "wb") as f:
        f.write(body)
    os.replace(path + ".part", path)


def generate(args):
    job = args["job"]

    def run():
        ACTIVE["job"] = job
        CANCEL.clear()
        emit({"event": "stage", "job": job, "stage": "encoding_prompt"})
        if args.get("images") and LOADED["variant"] in ("edit", "fill"):
            emit({"event": "stage", "job": job, "stage": "processing_references"})
        if BEHAVIOR == "crash":
            time.sleep(0.05)          # let the request's reply reach the supervisor
            os._exit(9)
        if BEHAVIOR == "hang":
            while not CANCEL.is_set():
                time.sleep(30)
            return
        steps = int(args.get("steps") or 4)
        emit({"event": "stage", "job": job, "stage": "generating", "step": 0,
              "steps": steps, "width": args.get("width"), "height": args.get("height")})
        started = time.monotonic()
        for t in range(steps):
            if CANCEL.is_set() and BEHAVIOR != "ignore_cancel":
                emit({"event": "stage", "job": job, "stage": "interrupted", "step": t})
                emit({"event": "done", "job": job, "status": "cancelled"})
                ACTIVE["job"] = None
                return
            time.sleep(1.8 if BEHAVIOR == "slow" else 0.05)
            elapsed = time.monotonic() - started
            emit({"event": "progress", "job": job, "step": t + 1, "steps": steps,
                  "elapsed": round(elapsed, 2), "seconds_per_step": round(elapsed / (t + 1), 3),
                  "rss_bytes": 5000, "mlx_peak_bytes": 4000})
        emit({"event": "stage", "job": job, "stage": "decoding"})
        if BEHAVIOR == "fail_memory":
            emit({"event": "failed", "job": job, "kind": "memory",
                  "error": "Metal: out of memory"})
            ACTIVE["job"] = None
            return
        emit({"event": "stage", "job": job, "stage": "saving"})
        png(args["output"])
        factor = slow_factor()
        emit({"event": "done", "job": job, "status": "completed", "path": args["output"],
              "width": 64, "height": 64, "seconds": 0.3 * factor, "loop_seconds": 0.2 * factor,
              "steps": steps, "previews": 0, "mlx_peak_bytes": 4000,
              "peak_rss_bytes": 6000, "rss_bytes": 5000})
        ACTIVE["job"] = None

    threading.Thread(target=run, daemon=True).start()
    return {"started": job}


def main():
    global LOADED
    for line in sys.stdin:
        try:
            request = json.loads(line)
        except ValueError:
            continue
        rid, op = request.get("id"), request.get("op")
        args = request.get("args") or {}
        if op == "hello":
            reply(rid, versions={"mflux": "0.24.0-test", "mlx": "0.32.5"}, pid=os.getpid(),
                  metal=True)
        elif op == "describe":
            reply(rid, versions={"mflux": "0.24.0-test"}, variants={}, registry={})
        elif op == "load":
            if BEHAVIOR == "fail_load":
                reply(rid, error="checkpoint directory not found", kind="missing")
            else:
                LOADED = {k: args.get(k) for k in ("key", "family", "variant", "path")}
                LOADED.update(quantize=args.get("quantize"), lora=args.get("lora") or [],
                              fp16=bool(args.get("fp16")), load_seconds=0.2,
                              load_peak_rss_bytes=7000, mflux_version="0.24.0-test")
                reply(rid, loaded=LOADED)
        elif op == "generate":
            reply(rid, **generate(args))
        elif op == "cancel":
            if ACTIVE["job"] == args.get("job"):
                CANCEL.set()
            reply(rid, cancelled=ACTIVE["job"] == args.get("job"))
        elif op == "unload":
            LOADED = None
            reply(rid, unloaded=True)
        elif op == "memory":
            reply(rid, loaded=LOADED, mlx_peak_bytes=0, peak_rss_bytes=0, rss_bytes=0)
        elif op == "ping":
            reply(rid, pong=True, active=ACTIVE["job"])
        else:
            reply(rid, error=f"unknown op: {op}", kind="invalid")


if __name__ == "__main__":
    main()
