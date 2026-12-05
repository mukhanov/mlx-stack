#!/usr/bin/env python3
"""MFLUX worker: the thin adapter between MLX Stack and the MFLUX library.

It runs INSIDE the MFLUX environment (~/.mlx-stack/runtimes/mflux/venv),
which does not contain the local_llm package — so this file imports nothing
from it and is launched by path, never with `python -m`. It keeps ONE model
loaded and speaks newline-delimited JSON on stdin/stdout with the supervisor
(local_llm.imaging):

  request   {"id": 7, "op": "hello" | "describe" | "load" | "generate" |
                          "cancel" | "unload" | "memory"}
  reply     {"id": 7, "ok": true, ...}  or  {"id": 7, "ok": false, "error": "…",
                                             "kind": "invalid" | "missing" | "runtime"
                                             | "memory" | "cancelled"}
  event     {"event": "stage" | "progress" | "preview" | "done" | "failed" | "log",
             "job": "<job id>", ...}

Only protocol lines go to stdout. Everything MFLUX, torch or transformers
prints goes to stderr (the supervisor collects it in logs/mflux.log).

Cancellation: MFLUX has no cancel API, but every denoise loop catches
KeyboardInterrupt between steps, tells the interrupt callbacks and raises
StopImageGenerationException. The progress callback raises KeyboardInterrupt
when a cancel is pending, which takes exactly that path: the loop stops at
the next step boundary and the model stays loaded and usable.

Verified against mflux 0.24.0 — see docs/design/mflux-integration.md.
"""
import base64
import gc
import importlib
import inspect
import io
import json
import os
import resource
import sys
import threading
import time
import traceback

os.environ.setdefault("HF_HUB_OFFLINE", "1")      # the app downloads; we only read
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

OUT = threading.Lock()
CANCEL = threading.Event()
MODEL = None
LOADED = None                    # what `load` reported for the current MODEL
ACTIVE = {"job": None}           # the job generating right now

# (family, variant) -> "module:Class". The checkpoint's ModelConfig comes from
# MFLUX's own registry by key, so the geometry is the library's, not ours.
VARIANT_CLASS = {
    ("z-image", "txt2img"): "mflux.models.z_image.variants.z_image:ZImage",
    ("z-image", "controlnet"): "mflux.models.z_image.variants.controlnet:ZImageTurboControlnet",
    ("flux1", "txt2img"): "mflux.models.flux.variants.txt2img.flux:Flux1",
    ("flux1", "edit"): "mflux.models.flux.variants.kontext.flux_kontext:Flux1Kontext",
    ("flux1", "fill"): "mflux.models.flux.variants.fill.flux_fill:Flux1Fill",
    ("flux1", "controlnet"): "mflux.models.flux.variants.controlnet.flux_controlnet:Flux1Controlnet",
    ("flux2", "txt2img"): "mflux.models.flux2.variants.txt2img.flux2_klein:Flux2Klein",
    ("flux2", "edit"): "mflux.models.flux2.variants.edit.flux2_klein_edit:Flux2KleinEdit",
    ("flux3", "txt2img"): "mflux.models.flux3.variants.txt2img.flux3_klein:Flux3Klein",
    ("flux3", "edit"): "mflux.models.flux3.variants.edit.flux3_klein_edit:Flux3KleinEdit",
    ("qwen-image", "txt2img"): "mflux.models.qwen.variants.txt2img.qwen_image:QwenImage",
    ("qwen-image", "edit"): "mflux.models.qwen.variants.edit.qwen_image_edit:QwenImageEdit",
    ("qwen-image-2.1", "txt2img"): "mflux.models.qwen21.variants.txt2img.qwen_image_21:QwenImage21",
    ("qwen-image-2.1", "edit"): "mflux.models.qwen21.variants.edit.qwen_image_21_edit:QwenImage21Edit",
    ("qwen-image-2.1", "controlnet"): "mflux.models.qwen21.variants.controlnet.qwen_image_21_controlnet:QwenImage21Controlnet",
    ("krea2", "txt2img"): "mflux.models.krea2.variants.txt2img.krea2:Krea2",
    ("krea2", "controlnet"): "mflux.models.krea2.variants.controlnet.krea2_controlnet:Krea2Controlnet",
    ("seedvr2", "upscale"): "mflux.models.seedvr2.variants.upscale.seedvr2:SeedVR2",
}

# Latent creators the txt2img loops use, for step previews (the same objects
# MFLUX's own StepwiseHandler decodes with). Variants left out have not been
# verified to decode a preview this way and report no previews instead.
PREVIEW_CREATORS = {
    ("z-image", "txt2img"): "mflux.models.z_image.latent_creator:ZImageLatentCreator",
    ("flux1", "txt2img"): "mflux.models.flux.latent_creator.flux_latent_creator:FluxLatentCreator",
    ("flux2", "txt2img"): "mflux.models.flux2.latent_creator.flux2_latent_creator:Flux2LatentCreator",
    ("flux3", "txt2img"): "mflux.models.flux3.latent_creator.flux3_latent_creator:Flux3LatentCreator",
    ("flux3", "edit"): "mflux.models.flux3.latent_creator.flux3_latent_creator:Flux3LatentCreator",
    ("qwen-image", "txt2img"): "mflux.models.qwen.latent_creator.qwen_latent_creator:QwenLatentCreator",
    ("qwen-image", "edit"): "mflux.models.qwen.latent_creator.qwen_latent_creator:QwenLatentCreator",
    ("qwen-image-2.1", "txt2img"): "mflux.models.qwen21.latent_creator.qwen21_latent_creator:Qwen21LatentCreator",
    ("krea2", "txt2img"): "mflux.models.krea2.latent_creator.krea2_latent_creator:Krea2LatentCreator",
}
PREVIEW_INTERVAL = 1.5     # seconds between two decoded previews
PREVIEW_SIDE = 512         # longest side of a preview


class WorkerError(Exception):
    def __init__(self, error: str, kind: str = "invalid"):
        super().__init__(error)
        self.kind = kind


# --- protocol -------------------------------------------------------------------------


def emit(payload: dict) -> None:
    line = json.dumps(payload, separators=(",", ":"), default=str)
    with OUT:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()


def reply(rid, **payload) -> None:
    emit({"id": rid, "ok": not payload.get("error"), **payload})


def log(message: str) -> None:
    sys.stderr.write(f"{time.strftime('%H:%M:%S')} {message}\n")
    sys.stderr.flush()


def peak_rss() -> int:
    # ru_maxrss is bytes on macOS
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def mlx_peak() -> int:
    import mlx.core as mx
    return int(mx.get_peak_memory())


# --- introspection --------------------------------------------------------------------


def _versions() -> dict:
    import importlib.metadata as md
    return {"mflux": md.version("mflux"), "mlx": md.version("mlx"),
            "torch": md.version("torch"), "python": sys.version.split()[0]}


def hello() -> dict:
    return {"versions": _versions(), "pid": os.getpid(),
            "metal": bool(__import__("mlx.core", fromlist=["metal"]).metal.is_available())}


def _describe(family: str, variant: str) -> dict:
    spec = VARIANT_CLASS.get((family, variant))
    if spec is None:
        return {"error": f"no MFLUX variant for {family}/{variant}"}
    module, name = spec.split(":")
    cls = getattr(importlib.import_module(module), name)
    init = inspect.signature(cls.__init__).parameters
    gen = inspect.signature(cls.generate_image).parameters
    return {"class": spec, "init": sorted(k for k in init if k != "self"),
            "generate": sorted(gen),
            "generate_required": sorted(k for k, p in gen.items()
                                        if p.default is inspect.Parameter.empty
                                        and p.kind != p.VAR_KEYWORD)}


def describe(families: dict) -> dict:
    """Live capability contract of each variant class: the constructor and
    generate_image parameters the installed MFLUX actually accepts."""
    from mflux.models.common.config.model_config import AVAILABLE_MODELS
    from mflux.models.common.resolution.model_revisions import ModelRevisions
    out = {"versions": _versions(), "variants": {}, "registry": {}}
    for family, variants in families.items():
        for variant in variants:
            try:
                out["variants"][f"{family}/{variant}"] = _describe(family, variant)
            except Exception as exc:  # noqa: BLE001 — reported, not fatal
                out["variants"][f"{family}/{variant}"] = {"error": f"{type(exc).__name__}: {exc}"}
    for key, cfg in AVAILABLE_MODELS.items():
        out["registry"][key] = {"repo": cfg.model_name, "aliases": list(cfg.aliases),
                                "revision": ModelRevisions.get(cfg.model_name),
                                "supports_guidance": cfg.supports_guidance,
                                "controlnet": cfg.controlnet_model}
    return out


# --- model lifecycle ------------------------------------------------------------------


def _import_spec(spec: str):
    """"mflux.models.x.y:Name" -> the class (or module-level callable)."""
    module, name = spec.split(":")
    return getattr(importlib.import_module(module), name)


def _variant_class(family: str, variant: str):
    spec = VARIANT_CLASS.get((family, variant))
    if spec is None:
        raise WorkerError(f"no MFLUX variant for {family}/{variant}")
    return _import_spec(spec)


def load(args: dict) -> dict:
    """Load one checkpoint. `path` is a directory the supervisor prepared
    (a Hugging Face snapshot or the user's own checkpoint); nothing is ever
    downloaded here. Only kwargs the class accepts are passed, so a family
    without LoRA or float16 support simply ignores those."""
    global MODEL, LOADED
    if ACTIVE["job"]:
        raise WorkerError("a generation is running", "busy")
    t0 = time.monotonic()
    path = args.get("path")
    if not path or not os.path.isdir(path):
        raise WorkerError(f"checkpoint directory not found: {path}", "missing")
    from mflux.models.common.config.model_config import AVAILABLE_MODELS
    key = args.get("config") or args.get("key")
    if key not in AVAILABLE_MODELS:
        raise WorkerError(f"unknown MFLUX model config: {key}")
    cls = _variant_class(args["family"], args["variant"])
    init = inspect.signature(cls.__init__).parameters
    kw = {"model_path": path, "model_config": AVAILABLE_MODELS[key]}
    quantize = args.get("quantize")
    kw["quantize"] = int(quantize) if quantize else None
    if "lora_paths" in init and args.get("lora"):
        kw["lora_paths"] = [item["path"] for item in args["lora"]]
        kw["lora_scales"] = [float(item.get("scale", 1.0)) for item in args["lora"]]
        for item in args["lora"]:
            if not os.path.isfile(item["path"]):
                raise WorkerError(f"LoRA file not found: {item['path']}", "missing")
    if "compute_precision" in init and args.get("fp16"):
        import mlx.core as mx
        kw["compute_precision"] = mx.float16
    if MODEL is not None:      # a reload inside one process: drop the old one first
        MODEL = None
        gc.collect()
        import mlx.core as mx
        mx.clear_cache()
    emit({"event": "stage", "stage": "loading_model"})
    model = cls(**kw)
    model.callbacks.register(PROGRESS)
    import mlx.core as mx
    mx.clear_cache()
    MODEL = model
    LOADED = {"key": args.get("key"), "family": args["family"], "variant": args["variant"],
              "path": path, "quantize": getattr(model, "bits", kw["quantize"]),
              "mflux_version": _versions()["mflux"],
              "lora": args.get("lora") or [], "fp16": bool(args.get("fp16")),
              "load_seconds": round(time.monotonic() - t0, 2),
              "load_peak_mlx_bytes": mlx_peak(), "load_peak_rss_bytes": peak_rss(),
              "rss_bytes": int(_rss_now())}
    return dict(LOADED)


def _rss_now() -> int:
    try:
        import psutil  # not a dependency of mflux; used when present
        return psutil.Process().memory_info().rss
    except Exception:  # noqa: BLE001
        return 0


def unload() -> dict:
    global MODEL, LOADED
    if ACTIVE["job"]:
        raise WorkerError("a generation is running; cancel it first", "busy")
    MODEL = None
    LOADED = None
    gc.collect()
    import mlx.core as mx
    mx.clear_cache()
    return {"unloaded": True, "rss_bytes": _rss_now()}


def memory() -> dict:
    return {"loaded": LOADED, "mlx_peak_bytes": mlx_peak(), "peak_rss_bytes": peak_rss(),
            "rss_bytes": _rss_now()}


# --- generation -----------------------------------------------------------------------


class Progress:
    """MFLUX callbacks: real step progress, optional previews, and the
    cooperative cancel (see the module docstring).

    MFLUX has no unregister call, so ONE instance is registered per loaded
    model and re-armed for each job (begin()); a fresh instance per job would
    pile up callbacks that keep firing for finished jobs."""

    def __init__(self):
        self.begin(None, False, None)

    def begin(self, job, preview: bool, creator=None) -> None:
        self.job = job
        self.preview = preview
        self.creator = creator
        self.steps = None
        self.started = None
        self.last_preview = 0.0
        self.previews = 0


    def _cancel_check(self):
        if CANCEL.is_set():
            log(f"job {self.job}: cancel requested — stopping at the next step")
            raise KeyboardInterrupt()

    def call_before_loop(self, seed, prompt, latents, config, **_kw) -> None:
        self.steps = config.num_inference_steps
        self.started = time.monotonic()
        emit({"event": "stage", "job": self.job, "stage": "generating",
              "step": 0, "steps": self.steps, "width": config.width, "height": config.height})
        self._cancel_check()

    def call_in_loop(self, t, seed, prompt, latents, config, time_steps=None, **_kw) -> None:
        step = t + 1
        elapsed = time.monotonic() - (self.started or time.monotonic())
        emit({"event": "progress", "job": self.job, "step": step, "steps": self.steps,
              "elapsed": round(elapsed, 2), "seconds_per_step": round(elapsed / max(1, step), 3),
              "mlx_peak_bytes": mlx_peak(), "rss_bytes": _rss_now()})
        now = time.monotonic()
        if (self.preview and self.creator is not None and step < (self.steps or 0)
                and now - self.last_preview >= PREVIEW_INTERVAL):
            self.last_preview = now
            image = _decode_preview(MODEL, self.creator, latents, config)
            if image is not None:
                self.previews += 1
                emit({"event": "preview", "job": self.job, "step": step,
                      "image": image})
        self._cancel_check()

    def call_after_loop(self, seed, prompt, latents, config, **_kw) -> None:
        emit({"event": "stage", "job": self.job, "stage": "decoding"})

    def call_interrupt(self, t, seed, prompt, latents, config, time_steps=None, **_kw) -> None:
        emit({"event": "stage", "job": self.job, "stage": "interrupted", "step": t + 1})



PROGRESS = Progress()

def _decode_preview(model, creator, latents, config):
    """A small JPEG of the current latents (base64), decoded the way MFLUX's
    own StepwiseHandler does it; None when the decode is not possible."""
    try:
        import mlx.core as mx
        from mflux.utils.image_util import ImageUtil
        unpacked = creator.unpack_latents(latents=latents, height=config.height, width=config.width)
        vae = getattr(model, "vae", None)
        if vae is None:
            decoded = unpacked
        elif hasattr(vae, "decode_packed_latents") and unpacked.shape[1] > getattr(vae, "latent_channels", 32):
            decoded = vae.decode_packed_latents(unpacked)
        else:
            decoded = vae.decode(unpacked)
        image = ImageUtil.to_pil(decoded).convert("RGB")
        image.thumbnail((PREVIEW_SIDE, PREVIEW_SIDE))
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=80)
        return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception as exc:  # noqa: BLE001 — a preview must never fail a job
        log(f"preview decode unavailable: {type(exc).__name__}: {exc}")
        return None


def _generate_kwargs(spec: dict, sig, variant: str) -> dict:
    """The MFLUX call for one job: only what this variant's generate_image
    takes (an upscaler has no prompt, FLUX.2 no negative prompt, …)."""
    images = spec.get("images") or []
    kw = {"seed": int(spec["seed"])}
    if "prompt" in sig:
        kw["prompt"] = spec.get("prompt") or ""
    steps = spec.get("steps")
    if "num_inference_steps" in sig and steps:
        kw["num_inference_steps"] = int(steps)
    if "width" in sig and spec.get("width"):
        kw["width"], kw["height"] = int(spec["width"]), int(spec["height"])
    if "guidance" in sig and spec.get("guidance") is not None:
        kw["guidance"] = float(spec["guidance"])
    if "negative_prompt" in sig and spec.get("negative_prompt"):
        kw["negative_prompt"] = spec["negative_prompt"]
    if "scheduler" in sig and spec.get("scheduler"):
        kw["scheduler"] = spec["scheduler"]
    if variant == "txt2img":
        if images and "image_path" in sig:
            kw["image_path"] = images[0]
            if spec.get("image_strength") is not None and "image_strength" in sig:
                kw["image_strength"] = float(spec["image_strength"])
    elif variant == "edit":
        if images and "image_paths" in sig:
            kw["image_paths"] = list(images)
        elif images and "image_path" in sig:       # single-reference editing
            kw["image_path"] = images[0]
            if spec.get("image_strength") is not None and "image_strength" in sig:
                kw["image_strength"] = float(spec["image_strength"])
        if spec.get("mask") and "mask_image" in sig:
            kw["mask_image"] = spec["mask"]
            if "strength" in sig:
                kw["strength"] = float(spec.get("image_strength") or 1.0)
        if spec.get("output_resolution") and "output_resolution" in sig and not spec.get("width"):
            kw["output_resolution"] = int(spec["output_resolution"])
    elif variant == "fill":
        if not images or not spec.get("mask"):
            raise WorkerError("inpainting needs the image and a mask", "invalid")
        kw["image_path"], kw["masked_image_path"] = images[0], spec["mask"]
    elif variant == "upscale":
        if not images:
            raise WorkerError("upscaling needs an image", "invalid")
        kw["image_path"] = images[0]
        if spec.get("scale"):
            kw["resolution"] = f"{spec['scale']}x"
        elif spec.get("output_resolution"):
            kw["resolution"] = int(spec["output_resolution"])
        if "softness" in sig and spec.get("softness") is not None:
            kw["softness"] = float(spec["softness"])
    elif variant == "controlnet":
        if images and "controlnet_image_path" in sig:
            kw["controlnet_image_path"] = images[0]
        if "controlnet_strength" in sig and spec.get("controlnet_strength") is not None:
            kw["controlnet_strength"] = float(spec["controlnet_strength"])
    unknown = [k for k in kw if k not in sig]
    if unknown:
        raise WorkerError(f"{variant} does not take: {', '.join(unknown)}", "invalid")
    return kw


def prepare(spec: dict) -> dict:
    """Validate a generation and build the MFLUX call. Raises WorkerError
    for anything the loaded variant cannot do."""
    if MODEL is None:
        raise WorkerError("no model is loaded", "missing")
    if ACTIVE["job"]:
        raise WorkerError("a generation is running", "busy")
    for path in spec.get("images") or []:
        if not os.path.isfile(path):
            raise WorkerError(f"reference image not found: {path}", "missing")
    if spec.get("mask") and not os.path.isfile(spec["mask"]):
        raise WorkerError("mask image not found", "missing")
    sig = inspect.signature(MODEL.generate_image).parameters
    kw = _generate_kwargs(spec, sig, LOADED["variant"])
    # from here on a cancel is honoured: the callbacks check CANCEL
    CANCEL.clear()
    ACTIVE["job"] = spec["job"]
    return kw


def run(spec: dict, kw: dict) -> None:
    """Generate one image in the calling thread.

    MLX streams are thread-local: the model was loaded on this thread's
    streams, so the generation must run here too (evaluating from another
    thread fails with "There is no Stream(cpu, 0) in current thread"). The
    reader thread keeps answering `cancel` while this blocks."""
    import mlx.core as mx
    from mflux.utils.exceptions import StopImageGenerationException
    job = spec["job"]
    variant = LOADED["variant"]
    mx.reset_peak_memory()
    emit({"event": "stage", "job": job, "stage": "encoding_prompt"})
    if spec.get("images") and variant in ("edit", "fill", "controlnet"):
        emit({"event": "stage", "job": job, "stage": "processing_references"})
    creator = None
    if spec.get("preview"):
        spec_path = PREVIEW_CREATORS.get((LOADED["family"], variant))
        if spec_path:
            try:
                creator = _import_spec(spec_path)
            except Exception as exc:  # noqa: BLE001
                log(f"preview creator unavailable: {exc}")
    progress = PROGRESS
    progress.begin(job, bool(spec.get("preview")) and creator is not None, creator)
    t0 = time.monotonic()
    try:
        try:
            generated = MODEL.generate_image(**kw)
        except StopImageGenerationException as exc:
            if CANCEL.is_set():
                emit({"event": "done", "job": job, "status": "cancelled",
                      "reason": str(exc)})
            else:
                emit({"event": "failed", "job": job, "kind": "runtime",
                      "error": str(exc)})
            return
        emit({"event": "stage", "job": job, "stage": "saving"})
        image = generated.image
        if image.mode not in ("RGB", "RGBA", "L"):
            image = image.convert("RGB")
        fmt = (spec.get("format") or "png").lower()
        output = spec["output"]
        os.makedirs(os.path.dirname(output), exist_ok=True)
        tmp = output + ".part"
        if fmt == "jpeg":
            image.convert("RGB").save(tmp, format="JPEG",
                                      quality=int(spec.get("jpeg_quality") or 92))
        else:
            image.save(tmp, format="PNG")
        os.replace(tmp, output)
        seconds = time.monotonic() - t0
        steps = progress.steps or 0
        emit({"event": "done", "job": job, "status": "completed", "path": output,
              "width": image.width, "height": image.height, "mode": image.mode,
              "seconds": round(seconds, 2),
              "loop_seconds": round(time.monotonic() - progress.started, 2)
              if progress.started else None,
              "steps": steps, "previews": progress.previews,
              "mlx_peak_bytes": mlx_peak(), "peak_rss_bytes": peak_rss(),
              "rss_bytes": _rss_now()})
    except MemoryError as exc:
        emit({"event": "failed", "job": job, "kind": "memory", "error": str(exc)})
    except KeyboardInterrupt:
        # a cancel that hit outside MFLUX's own try (before the first step)
        emit({"event": "done", "job": job, "status": "cancelled",
              "reason": "cancelled before the first step"})
    except Exception as exc:  # noqa: BLE001 — reported to the supervisor
        text = f"{type(exc).__name__}: {exc}"
        log(traceback.format_exc())
        low = text.lower()
        kind = "memory" if ("out of memory" in low or ("memory" in low and "metal" in low)) \
            else "runtime"
        emit({"event": "failed", "job": job, "kind": kind, "error": text[:500]})
    finally:
        ACTIVE["job"] = None
        # Qwen-Image, Qwen-Image-2.1 and Krea 2 keep every prompt's text
        # features in a cache; a long-lived worker must bound it
        cache = getattr(MODEL, "prompt_cache", None)
        if isinstance(cache, dict):
            cache.clear()
        gc.collect()
        mx.clear_cache()


def cancel(job) -> dict:
    if ACTIVE["job"] != job:
        return {"cancelled": False, "active": ACTIVE["job"]}
    CANCEL.set()
    return {"cancelled": True}


# --- main loop -------------------------------------------------------------------------


def main() -> int:
    """The main thread owns the model (and so the MLX streams); a reader
    thread parses stdin, answers `cancel` and `ping` at once — they must
    work while a generation blocks — and queues everything else."""
    import queue
    commands: "queue.Queue" = queue.Queue()

    def reader():
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                request = json.loads(line)
            except ValueError:
                emit({"id": None, "ok": False, "error": "malformed request line"})
                continue
            op = request.get("op") if isinstance(request, dict) else None
            if op == "cancel":
                reply(request.get("id"), **cancel((request.get("args") or {}).get("job")))
            elif op == "ping":
                reply(request.get("id"), pong=True, active=ACTIVE["job"])
            else:
                commands.put(request)
        commands.put(None)

    threading.Thread(target=reader, name="mflux-worker-in", daemon=True).start()
    while True:
        request = commands.get()
        if request is None:
            break
        rid, op = request.get("id"), request.get("op")
        args = request.get("args") or {}
        try:
            if op == "hello":
                reply(rid, **hello())
            elif op == "describe":
                reply(rid, **describe(args.get("families") or {}))
            elif op == "load":
                reply(rid, loaded=load(args))
            elif op == "unload":
                reply(rid, **unload())
            elif op == "memory":
                reply(rid, **memory())
            elif op == "generate":
                kw = prepare(args)
                reply(rid, started=args["job"])
                run(args, kw)
            else:
                reply(rid, error=f"unknown op: {op}", kind="invalid")
        except WorkerError as exc:
            reply(rid, error=str(exc), kind=exc.kind)
        except MemoryError as exc:
            reply(rid, error=str(exc), kind="memory")
        except Exception as exc:  # noqa: BLE001
            log(traceback.format_exc())
            reply(rid, error=f"{type(exc).__name__}: {exc}"[:500], kind="runtime")
    return 0


if __name__ == "__main__":
    sys.exit(main())
