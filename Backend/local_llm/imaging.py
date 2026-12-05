"""Image generation: the MFLUX worker's supervisor, the job queue, the
model downloads, history and storage. Lives in the app's local API process.

One worker process holds one loaded model; jobs run one at a time (GPU work
is serialized); every job is persisted when it is created, so a crash or a
restart never loses the queue. Jobs that were not finished when the app last
stopped come back as `interrupted` — expensive generation is never restarted
on its own.

Memory: before a model is loaded, image_memory.decide compares the estimate
with what is free now, next to the text models that are running. With the
exclusive policy the text models are unloaded first, and only when the
request carried that approval; never while a text request is in flight.

Cancellation: the worker takes MFLUX's own interrupt path at the next step;
if it does not react within a grace period it is terminated, which unloads
the model — the next job reloads it.
"""
import io
import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import psutil
from PIL import Image, ImageOps

from . import hf, image_memory, image_models, llmfit
from .applog import log
from .config import write_json
from .image_memory import GB, MB, Estimate, Machine, decide, estimate
from .image_models import CONTROLNET, EDIT, FILL, TXT2IMG, UPSCALE, ImageModel, Repo
from .net import HOST
from .mflux_runtime import MfluxRuntime

QUEUED = "queued"
LOADING_MODEL = "loading_model"
ENCODING_PROMPT = "encoding_prompt"
PROCESSING_REFERENCES = "processing_references"
GENERATING = "generating"
DECODING = "decoding"
SAVING = "saving"
COMPLETED = "completed"
CANCELLED = "cancelled"
FAILED = "failed"
INTERRUPTED = "interrupted"
STATES = (QUEUED, LOADING_MODEL, ENCODING_PROMPT, PROCESSING_REFERENCES,
          GENERATING, DECODING, SAVING, COMPLETED, CANCELLED, FAILED, INTERRUPTED)
ACTIVE_STATES = (LOADING_MODEL, ENCODING_PROMPT, PROCESSING_REFERENCES,
                 GENERATING, DECODING, SAVING)
TERMINAL_STATES = (COMPLETED, CANCELLED, FAILED, INTERRUPTED)
WORKER_STAGES = {LOADING_MODEL, ENCODING_PROMPT, PROCESSING_REFERENCES,
                 GENERATING, DECODING, SAVING}

DEFAULTS = {
    "policy": image_memory.DEFAULT_POLICY,
    "margin_bytes": None,            # None = max(4 GB, 10 % of RAM)
    "idle_unload_seconds": 1800,     # 0 = keep the model loaded
    "history": True,
    "history_limit_mb": 2048,
    "history_retention_days": 30,
    "queue_timeout": 3600,           # a queued job fails after this long
    "generation_timeout": 1800,
    "cancel_grace_seconds": 10,
    "preview": False,
}
GENERATION_KEYS = ("width", "height", "steps", "guidance", "negative_prompt",
                   "image_strength", "quantize", "fp16", "format", "jpeg_quality",
                   "preview")
MIN_SIDE, MAX_SIDE = 256, 4096
MAX_IMAGES = 10
THUMB_SIDE = 512


class RequestError(ValueError):
    """A request the service refuses; `status` is the HTTP status to answer."""

    def __init__(self, message: str, status: int = 400, code: str = "invalid_request"):
        super().__init__(message)
        self.status = status
        self.code = code


class WorkerFailure(Exception):
    def __init__(self, message: str, kind: str = "runtime"):
        super().__init__(message)
        self.kind = kind


# --- settings -------------------------------------------------------------------------


def load_settings(home: Path) -> dict:
    settings = {**DEFAULTS, "models": {}, "measured": {}}
    try:
        saved = json.loads((home / "image-settings.json").read_text())
        if isinstance(saved, dict):
            for key in DEFAULTS:
                if key in saved and not isinstance(saved[key], dict):
                    settings[key] = saved[key]
            settings["models"] = {k: v for k, v in (saved.get("models") or {}).items()
                                  if isinstance(v, dict)}
            settings["measured"] = {k: v for k, v in (saved.get("measured") or {}).items()
                                    if isinstance(v, dict)}
    except (OSError, ValueError, AttributeError):
        pass
    return settings


def save_settings(home: Path, settings: dict) -> None:
    write_json(home / "image-settings.json", settings)


def model_settings(settings: dict, key: str, model: ImageModel) -> dict:
    """Per-model generation settings: the checkpoint's upstream defaults,
    overridden by what the user saved for it."""
    base = {"width": 1024, "height": 1024, "steps": model.steps or 4,
            "guidance": model.guidance, "negative_prompt": "", "image_strength": 0.6,
            "quantize": None if model.stored_quantize else 4, "fp16": False,
            "format": "png", "jpeg_quality": 92, "preview": None}
    return {**base, **settings["models"].get(key, {})}


def save_model_settings(home: Path, settings: dict, key: str, values: dict) -> dict:
    current = settings["models"].setdefault(key, {})
    for name in GENERATION_KEYS:
        if name in values:
            current[name] = values[name]
    save_settings(home, settings)
    return current


# --- validation -----------------------------------------------------------------------


def _side(value, name: str) -> int:
    if value is None:
        return None
    try:
        n = int(value)
    except (TypeError, ValueError):
        raise RequestError(f"{name} must be an integer") from None
    if n < MIN_SIDE or n > MAX_SIDE or n % 16:
        raise RequestError(f"{name} must be a multiple of 16 between {MIN_SIDE} and {MAX_SIDE}")
    return n


@dataclass
class JobSpec:
    model: ImageModel
    variant: str
    width: int = 1024
    height: int = 1024
    prompt: str = ""
    negative_prompt: str | None = None
    seed: int = 0
    steps: int | None = None
    guidance: float | None = None
    image_strength: float | None = None
    image_ids: list = field(default_factory=list)   # how the request named them
    mask_id: str | None = None
    quantize: int | None = None
    lora: list = field(default_factory=list)
    fp16: bool = False
    format: str = "png"
    jpeg_quality: int = 92
    preview: bool = False
    scale: float | None = None
    output_resolution: int | None = None
    controlnet_strength: float | None = None
    paths: dict = field(default_factory=dict)       # absolute paths, never published

    def level(self) -> int | None:
        return image_memory.effective_level(self.model, self.quantize)

    def public(self) -> dict:
        data = asdict(self)
        data.pop("model")
        data.pop("paths")
        data.update(level=self.level(), quantize=self.level())
        return data


PAYLOAD_FIELDS = {"model", "variant", "width", "height", "prompt", "negative_prompt",
                  "seed", "steps", "guidance", "image_strength", "images", "image",
                  "mask", "quantize", "lora", "fp16", "format", "jpeg_quality", "preview",
                  "scale", "output_resolution", "controlnet_strength", "unload_llm",
                  "force"}


def validate(payload: dict, home: Path, settings: dict, custom=(),
             resolve_image=None) -> JobSpec:
    """Turn a request into a JobSpec or raise RequestError saying what is
    wrong. `resolve_image(name)` maps an image reference (an uploaded id, or
    `job:<id>` for an earlier result) to a file this service stored."""
    if not isinstance(payload, dict):
        raise RequestError("the request body must be a JSON object")
    unknown = set(payload) - PAYLOAD_FIELDS
    if unknown:
        raise RequestError("unsupported fields: " + ", ".join(sorted(unknown)))
    model = image_models.resolve(str(payload.get("model") or ""), custom)
    if model is None:
        raise RequestError(f"unknown image model: {payload.get('model')!r}",
                           404, "model_not_found")
    prompt = payload.get("prompt", "")
    if not isinstance(prompt, str):
        raise RequestError("prompt must be a string")
    # an upscaler has no prompt; everything else needs one
    if not prompt.strip() and not payload.get("images"):
        raise RequestError("prompt is required")
    if len(prompt) > 8000:
        raise RequestError("prompt is too long (8000 characters at most)")
    negative = payload.get("negative_prompt")
    if negative and not model.negative:
        raise RequestError(f"{model.name} has no negative branch;"
                           " describe what you want instead")
    images = payload.get("images")
    if images is None and isinstance(payload.get("image"), str):
        images = [payload["image"]]
    images = images or []
    if not isinstance(images, list) or any(not isinstance(i, str) for i in images):
        raise RequestError("images must be a list of image references")
    mask = payload.get("mask")
    if mask is not None and not isinstance(mask, str):
        raise RequestError("mask must be an image reference")
    paths = {"images": [], "mask": None}
    for name in images:
        path = resolve_image(name) if resolve_image else None
        if not path:
            raise RequestError(f"unknown image reference: {name}", 404, "image_not_found")
        paths["images"].append(str(path))
    if len(paths["images"]) > MAX_IMAGES:
        raise RequestError(f"at most {MAX_IMAGES} reference images per request")
    if mask is not None:
        path = resolve_image(mask) if resolve_image else None
        if not path:
            raise RequestError(f"unknown mask reference: {mask}", 404, "image_not_found")
        paths["mask"] = str(path)
    has_images, has_mask = bool(paths["images"]), paths["mask"] is not None

    # which variant serves this request
    variant = payload.get("variant")
    if variant is not None and variant not in model.variants:
        raise RequestError(f"{model.name} has no {variant} variant; it offers: "
                           + ", ".join(model.variants))
    if variant is None:
        if has_mask and FILL in model.variants:
            variant = FILL
        elif has_mask and model.mask and EDIT in model.variants:
            variant = EDIT
        elif has_images and EDIT in model.variants:
            variant = EDIT
        elif has_images and model.img2img and TXT2IMG in model.variants:
            variant = TXT2IMG
        elif UPSCALE in model.variants:
            variant = UPSCALE
        elif TXT2IMG in model.variants:
            variant = TXT2IMG
        else:
            variant = model.variants[0]
    if variant == EDIT and not has_images:
        if not model.img2img:
            raise RequestError(f"{model.name} edits need a reference image")
        variant = TXT2IMG
    if variant == FILL and not (has_images and has_mask):
        raise RequestError("inpainting needs the image and a mask")
    if variant == UPSCALE and not has_images:
        raise RequestError("upscaling needs an image")
    if has_images and variant == TXT2IMG and not model.img2img:
        raise RequestError(f"{model.name} does not take reference images")
    if len(paths["images"]) > 1 and not (variant in (EDIT, FILL) and model.references != 1):
        raise RequestError(f"{model.name} takes one reference image"
                           if model.references == 1 else
                           f"{model.name} does not take multiple reference images")
    if variant == EDIT and model.references and len(paths["images"]) > model.references:
        raise RequestError(f"{model.name} takes at most {model.references} reference images")
    if has_mask and not (model.mask or FILL in model.variants):
        raise RequestError(f"{model.name} does not support masks")
    if has_mask and variant == EDIT and not model.mask:
        raise RequestError(f"{model.name} does not support masks")

    saved = model_settings(settings, model.key, model)
    spec = JobSpec(model=model, variant=variant, prompt=prompt.strip(),
                   negative_prompt=negative or None, image_ids=list(images), mask_id=mask,
                   paths=paths)
    if variant == UPSCALE:
        if payload.get("width") or payload.get("height"):
            raise RequestError("upscaling takes scale or output_resolution, not width/height")
        scale, resolution = payload.get("scale"), payload.get("output_resolution")
        if scale is not None and resolution is not None:
            raise RequestError("give scale or output_resolution, not both")
        if scale is not None:
            try:
                spec.scale = float(scale)
            except (TypeError, ValueError):
                raise RequestError("scale must be a number") from None
            if not 1.0 < spec.scale <= 4.0:
                raise RequestError("scale must be above 1 and at most 4")
        elif resolution is not None:
            try:
                spec.output_resolution = int(resolution)
            except (TypeError, ValueError):
                raise RequestError("output_resolution must be an integer") from None
            if not 256 <= spec.output_resolution <= MAX_SIDE:
                raise RequestError("output_resolution must be between 256 and 4096")
        else:
            spec.scale = 2.0
    else:
        spec.width = _side(payload.get("width", saved.get("width")), "width")
        spec.height = _side(payload.get("height", saved.get("height")), "height")
    steps = payload.get("steps", saved.get("steps"))
    if steps is not None:
        try:
            spec.steps = int(steps)
        except (TypeError, ValueError):
            raise RequestError("steps must be an integer") from None
        if not 1 <= spec.steps <= 200:
            raise RequestError("steps must be between 1 and 200")
    guidance = payload.get("guidance", saved.get("guidance"))
    if guidance is not None:
        try:
            spec.guidance = round(float(guidance), 2)
        except (TypeError, ValueError):
            raise RequestError("guidance must be a number") from None
        if model.guidance is None and variant != FILL:
            raise RequestError(f"{model.name} is guidance-distilled; it runs without guidance")
        if not 0 < spec.guidance <= 40:
            raise RequestError("guidance must be above 0 and at most 40")
    strength = payload.get("image_strength", saved.get("image_strength"))
    if strength is not None and has_images and variant in (TXT2IMG, EDIT):
        try:
            spec.image_strength = float(strength)
        except (TypeError, ValueError):
            raise RequestError("image_strength must be a number") from None
        if not 0 < spec.image_strength <= 1:
            raise RequestError("image_strength must be above 0 and at most 1")
    seed = payload.get("seed", saved.get("seed"))
    if seed is not None:
        try:
            spec.seed = int(seed)
        except (TypeError, ValueError):
            raise RequestError("seed must be an integer") from None
        if not 0 <= spec.seed < 2 ** 32:
            raise RequestError("seed must be between 0 and 4294967295")
    else:
        spec.seed = int.from_bytes(os.urandom(4), "big") % (2 ** 31)
    quantize = payload.get("quantize", saved.get("quantize"))
    if quantize in ("", "none", "bf16"):
        quantize = None
    if quantize is not None:
        try:
            spec.quantize = int(quantize)
        except (TypeError, ValueError):
            raise RequestError("quantize must be 3, 4, 5, 6, 8 or null") from None
        if spec.quantize not in image_models.QUANTIZE_LEVELS:
            raise RequestError("quantize must be 3, 4, 5, 6, 8 or null")
        if model.stored_quantize:
            raise RequestError(f"{model.name} is already quantized to "
                               f"{model.stored_quantize} bits")
    if payload.get("fp16", saved.get("fp16")):
        if not model.fp16:
            raise RequestError(f"{model.name} does not support float16 compute")
        spec.fp16 = True
    fmt = str(payload.get("format") or saved.get("format") or "png").lower()
    if fmt == "jpg":
        fmt = "jpeg"
    if fmt not in ("png", "jpeg"):
        raise RequestError("format must be png or jpeg")
    spec.format = fmt
    try:
        spec.jpeg_quality = int(payload.get("jpeg_quality", saved.get("jpeg_quality", 92)))
    except (TypeError, ValueError):
        raise RequestError("jpeg_quality must be an integer") from None
    if not 1 <= spec.jpeg_quality <= 100:
        raise RequestError("jpeg_quality must be between 1 and 100")
    lora = payload.get("lora")
    if lora:
        if not model.lora:
            raise RequestError(f"{model.name} does not take LoRA adapters")
        if not isinstance(lora, list) or len(lora) > 5:
            raise RequestError("lora must be a list of at most 5 adapters")
        for item in lora:
            path = (item or {}).get("path") if isinstance(item, dict) else None
            if not isinstance(path, str) or not Path(path).expanduser().is_file():
                raise RequestError("each LoRA needs the path of a local .safetensors file")
            try:
                scale = float(item.get("scale", 1.0))
            except (TypeError, ValueError):
                raise RequestError("LoRA scale must be a number") from None
            if not 0 < scale <= 2:
                raise RequestError("LoRA scale must be above 0 and at most 2")
            spec.lora.append({"path": str(Path(path).expanduser().resolve()), "scale": scale})
    spec.preview = payload.get("preview", settings.get("preview", False)) is True
    if variant != UPSCALE and (payload.get("scale") is not None
                               or payload.get("output_resolution") is not None):
        raise RequestError(f"{model.name} is not an upscaler; scale and output_resolution"
                           " do not apply")
    if payload.get("controlnet_strength") is not None:
        if variant != CONTROLNET:
            raise RequestError(f"{model.name} takes no controlnet_strength here")
        try:
            spec.controlnet_strength = float(payload["controlnet_strength"])
        except (TypeError, ValueError):
            raise RequestError("controlnet_strength must be a number") from None
    return spec



# --- storage --------------------------------------------------------------------------


class Store:
    """Files under ~/.mlx-stack/images and the job records."""

    def __init__(self, home: Path):
        self.root = home / "images"
        self.outputs = self.root / "outputs"
        self.thumbs = self.root / "thumbnails"
        self.refs = self.root / "references"
        self.meta = self.root / "metadata"
        for d in (self.outputs, self.thumbs, self.refs, self.meta):
            d.mkdir(parents=True, exist_ok=True)

    def new_id(self) -> str:
        return uuid.uuid4().hex[:20]

    def output_path(self, job_id: str, fmt: str) -> Path:
        return self.outputs / f"{job_id}.{'jpg' if fmt == 'jpeg' else 'png'}"

    def thumbnail(self, image_path: Path, job_id: str) -> str | None:
        """A 512 px JPEG for the history; None when the image cannot be read."""
        try:
            with Image.open(image_path) as im:
                im = im.convert("RGB")
                im.thumbnail((THUMB_SIDE, THUMB_SIDE))
                im.save(self.thumbs / f"{job_id}.jpg", format="JPEG", quality=85)
            return f"thumbnails/{job_id}.jpg"
        except Exception as exc:  # noqa: BLE001 — history works without it
            log.warning("images: thumbnail failed for %s: %s", job_id, exc)
            return None

    def save_image(self, data: bytes, max_bytes: int, mask: bool = False) -> tuple[str, Path]:
        """Decode an upload and store it as PNG (metadata stripped); returns
        (id, path). RequestError names what is wrong with the bytes. A mask
        upload follows the OpenAI convention (transparent = regenerate) or is
        a white-on-black image; both are stored white-means-regenerate."""
        if len(data) > max_bytes:
            raise RequestError(f"the image is larger than {max_bytes // MB} MB", 413,
                               "image_too_large")
        try:
            im = Image.open(io.BytesIO(data))
            im.load()
        except Exception:
            raise RequestError("the upload is not a readable image") from None
        if im.width * im.height > 64 * 1024 * 1024 or min(im.size) < 8:
            raise RequestError("the image has an unusable size")
        im = ImageOps.exif_transpose(im)
        if mask:
            im = _as_mask(im)
        else:
            im = im.convert("RGB") if im.mode not in ("RGB", "RGBA") else im
        image_id = uuid.uuid4().hex[:20]
        path = self.refs / f"{image_id}.png"
        im.save(path, format="PNG")
        return image_id, path

    def resolve(self, name: str) -> Path | None:
        """The file an image reference names: an upload id, or `job:<id>`
        for an earlier result. Only files this store wrote are ever given
        out — a path is never taken from the request."""
        if not isinstance(name, str) or not name:
            return None
        if name.startswith("job:"):
            job_id = name[4:]
            if not re.fullmatch(r"[a-f0-9]{20}", job_id):
                return None
            try:
                record = json.loads((self.meta / f"{job_id}.json").read_text())
            except (OSError, ValueError):
                return None
            rel = record.get("output") if isinstance(record, dict) else None
            if not isinstance(rel, str):
                return None
            path = (self.root / rel).resolve()
        else:
            if not re.fullmatch(r"[a-f0-9]{20}", name):
                return None
            found = list(self.refs.glob(f"{name}.*"))
            path = found[0].resolve() if found else None
        if path is None or not path.is_file():
            return None
        if self.root.resolve() not in path.parents:
            return None
        return path

    def load(self, job_id: str) -> dict | None:
        try:
            record = json.loads((self.meta / f"{job_id}.json").read_text())
        except (OSError, ValueError):
            return None
        return record if isinstance(record, dict) and record.get("id") == job_id else None

    def save(self, job: dict) -> None:
        # the event log (SSE replay, previews) lives in memory only
        write_json(self.meta / f"{job['id']}.json",
                   {k: v for k, v in job.items() if k != "events"})

    def all(self) -> list[dict]:
        out = []
        for f in self.meta.glob("*.json"):
            try:
                record = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            if isinstance(record, dict) and record.get("id") == f.stem:
                out.append(record)
        out.sort(key=lambda r: r.get("created", 0))
        return out

    def delete(self, job: dict) -> None:
        for rel in (job.get("output"), job.get("thumbnail")):
            if rel:
                try:
                    (self.root / rel).unlink(missing_ok=True)
                except OSError:
                    pass
        try:
            (self.meta / f"{job['id']}.json").unlink(missing_ok=True)
        except OSError:
            pass

    def history_bytes(self) -> int:
        return sum(f.stat().st_size for d in (self.outputs, self.thumbs)
                   for f in d.iterdir() if f.is_file())

    def prune_references(self) -> None:
        """Remove reference copies no record names (jobs may be deleted)."""
        used = set()
        for job in self.all():
            used.update(job.get("params", {}).get("images") or [])
            if job.get("params", {}).get("mask"):
                used.add(job["params"]["mask"])
        for f in self.refs.iterdir():
            try:
                if f.stem not in used and f.stat().st_mtime < time.time() - 3600:
                    f.unlink()
            except OSError:
                pass


def _as_mask(im: Image.Image) -> Image.Image:
    """White where the image is to be regenerated. An alpha channel marks it
    by being transparent (the OpenAI convention); otherwise the luminance is
    taken as it is (white = regenerate, as MFLUX expects)."""
    if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        alpha = rgba.getchannel("A")
        return Image.eval(alpha, lambda a: 255 - a).convert("L")
    return im.convert("L")


# --- the worker -----------------------------------------------------------------------


class Worker:
    """The MFLUX worker process: requests over stdin, replies and events on
    stdout, stderr into logs/mflux.log."""

    def __init__(self, cfg, runtime: MfluxRuntime, on_event, on_death):
        self.cfg = cfg
        self.runtime = runtime
        self.on_event = on_event
        self.on_death = on_death
        self.proc = None
        self.pending = {}
        self.lock = threading.Lock()
        self.next_id = 1
        self.dead = None                  # reason once the process ended
        self.logfile = None
        self.versions = {}
        self.released = None          # the process whose end was already handled
        # the worker adapter; tests point this at a stand-in
        self.script = Path(__file__).with_name("mflux_worker.py")

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None and self.dead is None

    def start(self) -> None:
        if self.alive():
            return
        self.dead = None
        (self.cfg.home / "logs").mkdir(parents=True, exist_ok=True)
        self.logfile = open(self.cfg.home / "logs" / "mflux.log", "ab")
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("HF_", "MLX_", "OLLMLX_"))}
        env.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                   HF_HUB_CACHE=str(self.cfg.hf_hub),
                   PATH="/usr/bin:/bin:/usr/sbin:/sbin",
                   PYTHONUNBUFFERED="1", PYTHONNOUSERSITE="1")
        self.logfile.write(f"\n=== {time.strftime('%Y-%m-%dT%H:%M:%S')} worker start\n".encode())
        self.logfile.flush()
        proc = subprocess.Popen(
            [self.runtime.python, str(self.script)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.logfile,
            env=env, cwd=str(self.cfg.home))
        self.proc = proc
        threading.Thread(target=self._read, args=(proc,), name="mflux-worker-out",
                         daemon=True).start()
        hello = self.request("hello", timeout=180)
        self.versions = hello.get("versions", {})
        log.info("images: worker up (pid %s, %s)", self.proc.pid, self.versions)

    def request(self, op: str, args: dict | None = None, timeout: float = 60) -> dict:
        """Send one request and wait for its reply. WorkerFailure carries the
        worker's own reason."""
        if not self.alive():
            raise WorkerFailure("the image worker is not running")
        with self.lock:
            rid = self.next_id
            self.next_id += 1
            event = threading.Event()
            self.pending[rid] = {"event": event, "reply": None}
            try:
                assert self.proc.stdin is not None
                self.proc.stdin.write((json.dumps({"id": rid, "op": op, "args": args or {}})
                                       + "\n").encode())
                self.proc.stdin.flush()
            except (BrokenPipeError, OSError):
                del self.pending[rid]
                raise WorkerFailure("the image worker closed its input") from None
        if not event.wait(timeout):
            with self.lock:
                self.pending.pop(rid, None)
            self.kill(f"no answer to {op} within {timeout:.0f}s")
            raise WorkerFailure(f"the image worker did not answer {op}"
                                f" within {timeout:.0f}s", "timeout")
        with self.lock:
            reply = self.pending.pop(rid)["reply"]
        if not reply or not reply.get("ok"):
            raise WorkerFailure((reply or {}).get("error", "no reply"),
                                (reply or {}).get("kind", "runtime"))
        return reply

    def kill(self, reason: str) -> None:
        """Terminate the worker: the loaded model is gone with it."""
        proc = self.proc
        if proc is None:
            return
        if self.alive():
            log.warning("images: worker killed (%s)", reason)
        self.dead = reason
        try:
            if proc.stdin:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=5)
            except (OSError, subprocess.SubprocessError):
                pass
        except OSError:
            pass
        self._release(proc, reason)

    def stop(self) -> None:
        if self.alive():
            self.kill("unloaded")

    def rss(self) -> int:
        if not self.alive():
            return 0
        try:
            return psutil.Process(self.proc.pid).memory_info().rss
        except psutil.Error:
            return 0

    def _read(self, proc) -> None:
        """Reader thread: replies go to waiting callers, events to the service."""
        assert proc.stdout is not None
        reason = None
        try:
            for raw in proc.stdout:
                try:
                    message = json.loads(raw)
                except ValueError:
                    continue
                if not isinstance(message, dict):
                    continue
                rid = message.get("id")
                if rid is not None and "event" not in message:
                    with self.lock:
                        waiting = self.pending.get(rid)
                        if waiting is not None:
                            waiting["reply"] = message
                            waiting["event"].set()
                    continue
                if message.get("event"):
                    try:
                        self.on_event(message)
                    except Exception:  # noqa: BLE001 — an event must not kill the reader
                        log.exception("images: event handler failed")
        except (OSError, ValueError):
            reason = "the image worker closed its output"
        finally:
            try:
                code = proc.wait(timeout=5)          # reap it: the real exit status
            except (OSError, subprocess.SubprocessError):
                code = proc.poll()
            if self.proc is proc:      # a newer process has its own reader thread
                self._release(proc, reason or f"the image worker exited with status {code}")

    def _release(self, proc, reason: str) -> None:
        """Handle the end of one process once, whether it ended by itself or
        was killed; the next process starts from a clean slate."""
        if self.released is proc:
            return
        self.released = proc
        if self.proc is proc and self.dead is None:
            self.dead = reason
        with self.lock:
            waiting = list(self.pending.values())
            self.pending.clear()
        for item in waiting:
            item["reply"] = {"ok": False, "error": self.dead, "kind": "runtime"}
            item["event"].set()
        if self.logfile:
            try:
                self.logfile.close()
            except OSError:
                pass
            self.logfile = None
        self.on_death(self.dead)


# --- model downloads ------------------------------------------------------------------


class ImageDownloads:
    """Checkpoint downloads through the app's own resumable downloader
    (hf.download with the pinned revision and the runtime's file patterns)."""

    def __init__(self, cfg, on_change):
        self.cfg = cfg
        self.on_change = on_change
        self.jobs: dict[str, dict] = {}
        self.lock = threading.Lock()

    def _spawn(self, key: str, model: ImageModel):
        repo = model.repos[0]
        spec = self.cfg.home / f"download-{key}.json"
        write_json(spec, {"allow_patterns": list(repo.patterns),
                          "revision": repo.revision})
        env = dict(os.environ)
        if self.cfg.hf_token:
            env["HF_TOKEN"] = self.cfg.hf_token
        try:
            proc = subprocess.Popen(
                [sys.executable, "-m", "local_llm.download_worker", repo.repo,
                 str(self.cfg.hf_hub), str(spec)], env=env)
        except OSError as exc:
            self.jobs[key].update(active=False, error=str(exc))
            self._save()
            return
        self.jobs[key]["proc"] = proc
        threading.Thread(target=self._run, args=(key, model), daemon=True).start()
        threading.Thread(target=self._watch, args=(key, model), daemon=True).start()

    def start(self, model: ImageModel):
        key = model.key
        if model.path:
            return 409, {"error": "this checkpoint is a local directory"}
        with self.lock:
            job = self.jobs.get(key)
            if job and job["active"]:
                return 202, {"downloading": key}
            self.jobs[key] = {"active": True, "error": None, "bytes": 0, "total": 0,
                              "rate": 0.0, "proc": None}
            self._save()
            self._spawn(key, model)
        self.on_change()
        return 202, {"downloading": key}

    def _run(self, key: str, model: ImageModel):
        proc = self.jobs[key].get("proc")
        if proc is None:
            return
        status = proc.wait()
        with self.lock:
            job = self.jobs.get(key)
            if job is None:
                return
            if status == 0:
                self.jobs.pop(key, None)
            elif not job.get("cancelled"):
                job.update(active=False, error=f"download exited with status {status}")
            self._save()
        self.on_change()

    def _watch(self, key: str, model: ImageModel):
        directory = hf.model_dir(self.cfg.hf_hub, model.repos[0].repo)
        last_done, last_t, rate = 0, time.monotonic(), 0.0
        while self.active(key):
            time.sleep(1)
            done, _blob, _files = hf._scan_download(directory)
            now = time.monotonic()
            instant = max(0, done - last_done) / max(1e-9, now - last_t)
            rate = instant if rate == 0 else 0.3 * instant + 0.7 * rate
            last_done, last_t = done, now
            with self.lock:
                if key in self.jobs:
                    self.jobs[key].update(bytes=done, rate=rate)

    def progress(self, key: str) -> dict:
        with self.lock:
            job = self.jobs.get(key) or {}
            return {"active": bool(job.get("active")), "error": job.get("error"),
                    "bytes": job.get("bytes", 0), "total": job.get("total", 0),
                    "rate": job.get("rate", 0.0)}

    def set_total(self, key: str, total: int):
        with self.lock:
            if key in self.jobs:
                self.jobs[key]["total"] = total

    def active(self, key: str) -> bool:
        with self.lock:
            return bool(self.jobs.get(key, {}).get("active"))

    def cancel(self, key: str):
        with self.lock:
            job = self.jobs.get(key)
            if not job:
                return 404, {"error": "this model is not downloading"}
            job["cancelled"] = True
            proc = job.get("proc")
            if proc and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
            self.jobs.pop(key, None)
            self._save()
        self.on_change()
        return 200, {"cancelled": key}

    def _save(self):
        try:
            write_json(self.cfg.home / "image-downloads.json",
                       {"models": sorted(k for k, j in self.jobs.items() if j["active"])})
        except OSError:
            pass

    def stop(self):
        with self.lock:
            procs = [j["proc"] for j in self.jobs.values()
                     if j.get("proc") and j["proc"].poll() is None]
        for proc in procs:
            proc.terminate()



# --- the service ----------------------------------------------------------------------


class ImageService:
    def __init__(self, cfg, llm_state=None, unload_llm=None, on_change=None):
        """`llm_state()` -> {active, reclaimable_bytes, reserve_bytes} for the
        text models; `unload_llm()` stops them (exclusive policy, approved).
        `on_change()` wakes the UI after a job changed."""
        self.cfg = cfg
        self.llm_state = llm_state or (lambda: {})
        self.unload_llm = unload_llm
        self.on_change = on_change or (lambda: None)
        self.store = Store(cfg.home)
        self.runtime = MfluxRuntime(cfg)
        self.downloads = ImageDownloads(cfg, self.on_change)
        self.settings = load_settings(cfg.home)
        self.worker = Worker(cfg, self.runtime, self._on_event, self._on_death)
        self.jobs: dict[str, dict] = {}
        self.cond = threading.Condition()
        self.wake = threading.Event()
        self.loaded = None            # what the worker holds (its load reply)
        self.load_error = None        # why the last explicit load failed
        self.worker_job = None        # the job the current worker process serves
        self.last_used = 0.0
        self.stopping = False
        self.custom = image_models.load_custom(cfg.home)
        self._hub_cache = {}
        self._recover()
        threading.Thread(target=self._run, name="image-queue", daemon=True).start()
        threading.Thread(target=self._idle, name="image-idle", daemon=True).start()
        threading.Thread(target=self._prefetch_sizes, name="image-hub-sizes", daemon=True).start()

    def _prefetch_sizes(self):
        """Ask the Hub for every checkpoint's file sizes in the background, so
        the catalog never waits on the network; rows show "—" until known."""
        for model in self.models():
            try:
                self.hub_files(model)
            except Exception:  # noqa: BLE001 — sizes are optional
                pass
            time.sleep(0.2)

    # --- catalog -------------------------------------------------------------------

    def models(self) -> list[ImageModel]:
        return image_models.all_models(self.cfg.home)

    def _hub_info(self, repo: Repo) -> dict | None:
        """The Hub listing of a repository at its revision (cached for this
        process; {} when the Hub cannot be reached)."""
        key = (repo.repo, repo.revision)
        if key not in self._hub_cache:
            info = hf._repo_info(repo.repo, self.cfg.hf_token, repo.revision)
            self._hub_cache[key] = info if info is not None else {}
        return self._hub_cache[key]

    def hub_files(self, model: ImageModel, wait: bool = True) -> dict:
        """{file: bytes} at the pinned revision. wait=False returns what is
        cached ({} when the Hub listing has not arrived yet)."""
        files = {}
        for repo in model.repos:
            key = (repo.repo, repo.revision)
            info = self._hub_cache.get(key) if not wait else self._hub_info(repo)
            files.update(image_models.repo_bytes(info or {}, repo.patterns)[1])
        return files

    def is_downloaded(self, model: ImageModel) -> bool:
        if model.path:
            return Path(model.path).is_dir()
        local = image_models.local_files(self.cfg.hf_hub, model)
        if not any(n.endswith(".safetensors") for n in local):
            return False
        want = self.hub_files(model, wait=False)
        if not want:                    # Hub not asked yet or unreachable: trust the snapshot
            return True
        return all(local.get(n) == s for n, s in want.items())

    def measured(self, model: ImageModel, level: int | None) -> tuple | None:
        row = (self.settings.get("measured") or {}).get(model.key, {}).get(str(level))
        return (row["peak_bytes"], row["width"], row["height"]) if row else None

    def measured_sps(self, model: ImageModel, level: int | None = None) -> float | None:
        """The fastest seconds per step measured on this Mac for a
        checkpoint at 1024×1024, over every level (speed hardly depends on
        the quantization); None before the first calm run."""
        levels = (self.settings.get("measured") or {}).get(model.key, {})
        values = [float(row["seconds_per_step"]) for row in levels.values()
                  if isinstance(row, dict) and row.get("seconds_per_step")]
        return min(values) if values else None

    def estimate_for(self, spec: JobSpec) -> Estimate:
        files = image_models.local_files(self.cfg.hf_hub, spec.model) or self.hub_files(spec.model)
        if spec.model.path:
            files = image_models.local_files(self.cfg.hf_hub, spec.model)
        return estimate(spec.model, spec.variant, spec.quantize, spec.width, spec.height,
                        files, len(spec.paths.get("images") or []),
                        self.measured(spec.model, spec.level()))

    def machine(self) -> Machine:
        vm = psutil.virtual_memory()
        llm = self.llm_state()
        return Machine(total_bytes=vm.total, available_bytes=vm.available,
                       margin_bytes=Machine.margin_for(vm.total, self.settings.get("margin_bytes")),
                       llm_reserve_bytes=int(llm.get("reserve_bytes") or 0),
                       llm_reclaimable_bytes=int(llm.get("reclaimable_bytes") or 0),
                       llm_active=bool(llm.get("active")),
                       policy=self.settings.get("policy") or image_memory.DEFAULT_POLICY)

    def catalog(self) -> dict:
        total = psutil.virtual_memory().total
        rows = []
        for model in self.models():
            local = image_models.local_files(self.cfg.hf_hub, model)
            files = local if model.path else (local or self.hub_files(model, wait=False))
            downloaded = self.is_downloaded(model)
            level = None if model.stored_quantize else 4
            sample = estimate(model, model.variants[0], level, 1024, 1024, files, 0)
            measured = self.measured_sps(model, level)
            rating = image_models.rate(
                model, total, max(sample.load_peak_bytes, sample.generation_peak_bytes),
                measured, bandwidth=llmfit.chip_bandwidth() if measured is None else None)
            loaded = bool(self.loaded and self.worker.alive()
                          and self.loaded.get("key") == model.key)
            rows.append({
                "id": model.key, "name": model.name, "family": model.family,
                "runtime": "mflux", "modality": "image",
                "repo": model.repos[0].repo if model.repos else None,
                "revision": model.repos[0].revision if model.repos else None,
                "path": model.path, "source": model.source,
                "variants": list(model.variants),
                "capabilities": image_models.capabilities(model),
                "steps": model.steps, "guidance": model.guidance,
                "negative_prompt": model.negative, "fp16": model.fp16, "lora": model.lora,
                "img2img": model.img2img, "references": model.references,
                "references_note": model.references_note, "mask": model.mask,
                "quantize_levels": [] if model.stored_quantize else list(image_models.QUANTIZE_LEVELS),
                "stored_quantize": model.stored_quantize,
                "license": model.license[0], "license_name": model.license[1],
                "license_url": model.license[2], "gated": model.gated,
                "params_b": model.params_b, "summary": model.summary,
                "size_bytes": sum(files.values()),
                "disk_bytes": sum(local.values()),
                "downloaded": downloaded, "loaded": loaded,
                "rating": rating,
                "download": self.downloads.progress(model.key),
                "min_ram_bytes": sample.min_ram_bytes,
                "fits": sample.min_ram_bytes <= total,
                "settings": model_settings(self.settings, model.key, model),
            })
        return {"models": rows, "runtime": self.runtime.summary(),
                "settings": self.public_settings(), "ram_bytes": total,
                "hf_token": bool(self.cfg.hf_token),
                # how coding agents reach the image queue over MCP (local_llm.mcp)
                "mcp": {"command": [sys.executable, "-m", "local_llm.mcp"],
                        "base": f"http://{HOST}:{self.cfg.widget_port}"}}

    def public_settings(self) -> dict:
        return {**{k: self.settings[k] for k in DEFAULTS},
                "ram_bytes": psutil.virtual_memory().total}

    def update_settings(self, payload: dict) -> dict:
        if not isinstance(payload, dict):
            raise RequestError("expected a JSON object")
        unknown = set(payload) - set(DEFAULTS)
        if unknown:
            raise RequestError("unknown settings: " + ", ".join(sorted(unknown)))
        with self.cond:
            for key in DEFAULTS:
                if key in payload:
                    self.settings[key] = payload[key]
            if self.settings.get("policy") not in image_memory.POLICIES:
                raise RequestError("policy must be one of " + ", ".join(image_memory.POLICIES))
            for key in ("idle_unload_seconds", "history_limit_mb", "history_retention_days",
                        "queue_timeout", "generation_timeout", "cancel_grace_seconds"):
                if not isinstance(self.settings.get(key), int) or self.settings[key] < 0:
                    raise RequestError(f"{key} must be a non-negative integer")
            for key in ("history", "preview"):
                if not isinstance(self.settings.get(key), bool):
                    raise RequestError(f"{key} must be true or false")
            if self.settings.get("margin_bytes") is not None and (
                    not isinstance(self.settings["margin_bytes"], int)
                    or self.settings["margin_bytes"] < 0):
                raise RequestError("margin_bytes must be a non-negative integer or null")
            save_settings(self.cfg.home, self.settings)
        self.on_change()
        return self.public_settings()

    def save_model_settings(self, key: str, values: dict) -> dict:
        model = image_models.resolve(key, self.custom)
        if model is None:
            raise RequestError(f"unknown image model: {key}", 404, "model_not_found")
        if not isinstance(values, dict) or set(values) - set(GENERATION_KEYS):
            raise RequestError("unknown settings: "
                               + ", ".join(sorted(set(values or {}) - set(GENERATION_KEYS))))
        with self.cond:
            return save_model_settings(self.cfg.home, self.settings, model.key, values)

    def add_custom(self, payload: dict) -> dict:
        allowed = {"base_model", "model_id", "name", "repo", "path", "stored_quantize",
                   "notes", "license"}
        if not isinstance(payload, dict) or set(payload) - allowed:
            raise RequestError("expected any of: " + ", ".join(sorted(allowed)))
        self._require_mflux_layout(payload)
        try:
            model = image_models.add_custom(self.cfg.home, **payload)
        except TypeError as exc:
            raise RequestError(str(exc)[len("add_custom() "):]) from None
        except ValueError as exc:
            raise RequestError(str(exc)) from None
        with self.cond:
            self.custom = image_models.load_custom(self.cfg.home)
        return {"id": model.key, "name": model.name}

    def _require_mflux_layout(self, payload: dict) -> None:
        """MFLUX loads a diffusion checkpoint: model_index.json beside
        transformer/vae/text_encoder. LLM and VLM conversions (a tokenizer and
        a chat template, e.g. prompt-rewriting models) cannot generate images;
        say so here instead of failing in the worker after a long download."""
        path = payload.get("path")
        repo = (payload.get("repo") or "").strip()
        if path:
            p = Path(path).expanduser()
            if p.is_dir() and not (p / "model_index.json").is_file():
                raise RequestError(f"{path} has no model_index.json: not an MFLUX "
                                   "checkpoint. Language and vision-language conversions "
                                   "cannot generate images")
            return
        if not repo:
            return
        snaps = self.cfg.hf_hub / ("models--" + repo.replace("/", "--")) / "snapshots"
        if snaps.is_dir() and any((s / "model_index.json").is_file()
                                  for s in snaps.iterdir()):
            return
        try:
            from huggingface_hub import HfApi
            files = HfApi(token=self.cfg.hf_token).list_repo_files(repo)
        except Exception as exc:  # offline or an unknown repository
            if snaps.is_dir():
                raise RequestError(f"{repo} is cached without model_index.json: not an "
                                   "MFLUX checkpoint. Language and vision-language "
                                   "conversions cannot generate images") from None
            raise RequestError(f"could not verify {repo}: {exc}") from None
        if "model_index.json" not in files:
            raise RequestError(f"{repo} has no model_index.json: not an MFLUX checkpoint. "
                               "Language and vision-language conversions cannot generate "
                               "images; register a diffusion checkpoint instead")

    def delete_model(self, key: str) -> None:
        """Delete a downloaded checkpoint (its Hugging Face cache directory)
        or unregister a custom one. A loaded model is refused."""
        model = image_models.resolve(key, self.custom)
        if model is None:
            raise RequestError(f"unknown image model: {key}", 404, "model_not_found")
        if self.loaded and self.worker.alive() and self.loaded.get("key") == model.key:
            raise RequestError("unload the image model before deleting it", 409)
        if self.downloads.active(model.key):
            raise RequestError("cancel the download before deleting it", 409)
        if model.path:
            image_models.remove_custom(self.cfg.home, model.key)
            with self.cond:
                self.custom = image_models.load_custom(self.cfg.home)
            return
        # entries that share a repository (SeedVR2 3B and 7B) share the cache
        # directory: deleting one leaves the other simply not downloaded
        for repo in model.repos:
            try:
                hf.delete_model(self.cfg.hf_hub, repo.repo)
            except OSError as exc:
                raise RequestError(str(exc), 500) from None
        if model.source != "upstream":
            image_models.remove_custom(self.cfg.home, model.key)
            with self.cond:
                self.custom = image_models.load_custom(self.cfg.home)
        self._hub_cache.pop((model.repos[0].repo, model.repos[0].revision), None)
        self.on_change()

    def remove_custom(self, key: str) -> None:
        if not image_models.remove_custom(self.cfg.home, key):
            raise RequestError(f"not a registered checkpoint: {key}", 404)
        with self.cond:
            self.custom = image_models.load_custom(self.cfg.home)

    # --- memory decision -----------------------------------------------------------

    def _same_loaded(self, spec: JobSpec) -> bool:
        loaded = self.loaded or {}
        return bool(self.worker.alive() and loaded
                    and loaded.get("key") == spec.model.key
                    and loaded.get("variant") == spec.variant
                    and loaded.get("quantize") == spec.level()
                    and loaded.get("lora") == spec.lora
                    and bool(loaded.get("fp16")) == spec.fp16)

    def plan(self, spec: JobSpec, force: bool = False, approved_unload: bool = False):
        """(estimate, decision): what the job needs and whether it may load
        now. A job that needs the text models unloaded is only allowed when
        the request carried that approval."""
        est = self.estimate_for(spec)
        decision = decide(self.machine(), est, already_loaded=self._same_loaded(spec),
                          force=force)
        if decision.needs_unload and not approved_unload:
            decision = replace(decision, allowed=False,
                               reason=decision.reason + " — approve unloading the text"
                               " model (unload_llm) to continue")
        return est, decision

    # --- queue -----------------------------------------------------------------------

    def _recover(self) -> None:
        for job in self.store.all():
            if job.get("state") not in TERMINAL_STATES:
                job.update(state=INTERRUPTED, updated=time.time(),
                           error="interrupted: MLX Stack was not running when this job"
                                 " was queued or generating", error_kind="interrupted")
                self.store.save(job)
            job["events"] = []
            job["seq"] = 0
            self.jobs[job["id"]] = job

    def create(self, payload: dict, source: str = "api") -> dict:
        settings = self.settings
        spec = validate(payload, self.cfg.home, settings, self.custom, self.store.resolve)
        force = payload.get("force") is True
        approved = payload.get("unload_llm") is True
        est, decision = self.plan(spec, force, approved)
        if not decision.allowed:
            raise RequestError(decision.reason, 422 if decision.force_required else 409,
                               "memory_budget")
        if not self.is_downloaded(spec.model):
            raise RequestError(f"{spec.model.name} is not downloaded; download it in MLX"
                               " Stack first (a request never downloads a model)", 409,
                               "model_not_downloaded")
        now = time.time()
        job_id = self.store.new_id()
        job = {
            "id": job_id, "created": now, "updated": now, "state": QUEUED,
            "source": source, "modality": "image",
            "model": spec.model.key, "model_name": spec.model.name,
            "repo": spec.model.repos[0].repo if spec.model.repos else None,
            "revision": spec.model.repos[0].revision if spec.model.repos else None,
            "runtime": None, "variant": spec.variant,
            "params": spec.public(), "paths": spec.paths,
            "output": None, "thumbnail": None, "width": None, "height": None,
            "progress": {"stage": QUEUED, "step": 0, "steps": spec.steps or 0, "elapsed": 0.0},
            "timing": {}, "memory": {"estimated_peak_bytes": est.generation_peak_bytes,
                                     "estimated": est.estimated},
            "error": None, "error_kind": None,
            "approved_unload": bool(approved and decision.needs_unload), "force": force,
            "events": [], "seq": 0,
        }
        self.store.save(job)
        with self.cond:
            self.jobs[job_id] = job
        self._emit(job, "state", state=QUEUED)
        log.info("images: job %s queued (%s %s %dx%d, %s)", job_id, spec.model.key,
                 spec.variant, spec.width, spec.height, source)
        self.wake.set()
        self.on_change()
        return self.public(job)

    def get(self, job_id: str) -> dict | None:
        with self.cond:
            return self.jobs.get(job_id)

    def _emit(self, job: dict, event: str, **data) -> None:
        """Append to the job's event log and wake SSE subscribers."""
        with self.cond:
            job["seq"] = job.get("seq", 0) + 1
            entry = {"seq": job["seq"], "event": event, "at": time.time(), **data}
            events = job.setdefault("events", [])
            events.append(entry)
            del events[:-200]
            job["updated"] = entry["at"]
            self.cond.notify_all()

    def _set_state(self, job: dict, state: str, **fields) -> None:
        with self.cond:
            changed = job["state"] != state
            job["state"] = state
            job["progress"]["stage"] = state
            job.update(fields, updated=time.time())
        self._emit(job, "state", state=state)
        if changed:
            self.store.save(job)
            self.on_change()

    def events(self, job_id: str, after: int, timeout: float = 25.0):
        """Events of a job after `after`, waiting up to `timeout` for new
        ones. Returns (events, done); (None, True) when there is no such job."""
        with self.cond:
            job = self.jobs.get(job_id)
            if job is None:
                return None, True
            events = [e for e in job.get("events", []) if e["seq"] > after]
            if not events and job["state"] not in TERMINAL_STATES:
                self.cond.wait(timeout)
                events = [e for e in job.get("events", []) if e["seq"] > after]
            return events, job["state"] in TERMINAL_STATES

    def public(self, job: dict) -> dict:
        out = {k: v for k, v in job.items() if k not in ("events", "paths")}
        out["path"] = str(self.store.root / job["output"]) if job.get("output") else None
        out["queue_position"] = self.position(job["id"])
        out["url"] = f"/images/jobs/{job['id']}/image"
        out["thumbnail_url"] = f"/images/jobs/{job['id']}/thumbnail"
        out["events_url"] = f"/images/jobs/{job['id']}/events"
        return out

    def position(self, job_id: str) -> int | None:
        with self.cond:
            job = self.jobs.get(job_id)
            if not job or job["state"] != QUEUED:
                return None
            return sum(1 for j in self.jobs.values()
                       if j["state"] == QUEUED and j["created"] < job["created"])

    def list_jobs(self, state: str | None = None, limit: int = 50, offset: int = 0) -> dict:
        with self.cond:
            jobs = list(self.jobs.values())
            queued = [j for j in jobs if j["state"] == QUEUED]
            active = [j for j in jobs if j["state"] in ACTIVE_STATES]
        if state:
            wanted = set(state.split(","))
            jobs = [j for j in jobs if j["state"] in wanted]
        ordered = (sorted(queued, key=lambda j: j["created"])
                   + sorted(active, key=lambda j: j["created"])
                   + sorted((j for j in jobs if j["state"] not in (QUEUED, *ACTIVE_STATES)),
                            key=lambda j: -j["created"]))
        offset = max(0, int(offset))
        limit = max(1, min(200, int(limit)))
        return {"jobs": [self.public(j) for j in ordered[offset:offset + limit]],
                "total": len(ordered), "active": sum(j["state"] in ACTIVE_STATES for j in jobs),
                "queued": sum(j["state"] == QUEUED for j in jobs),
                "history_bytes": self.store.history_bytes() if offset == 0 else None}

    def reorder(self, job_id: str, direction: str) -> dict:
        with self.cond:
            job = self.jobs.get(job_id)
            if job is None:
                raise RequestError("no such job", 404, "job_not_found")
            if job["state"] != QUEUED:
                raise RequestError("only queued jobs can be reordered", 409)
            queued = sorted((j for j in self.jobs.values() if j["state"] == QUEUED),
                            key=lambda j: j["created"])
            index = queued.index(job)
            target = {"up": index - 1, "down": index + 1, "top": 0,
                      "bottom": len(queued) - 1}.get(direction)
            if target is None:
                raise RequestError("direction must be up, down, top or bottom")
            if not 0 <= target < len(queued) or target == index:
                return self.public(job)
            other = queued[target]
            job["created"], other["created"] = other["created"], job["created"]
            self.store.save(job)
            self.store.save(other)
            result = self.public(job)
        self._emit(job, "reordered", position=result["queue_position"])
        return result

    def cancel(self, job_id: str) -> dict:
        with self.cond:
            job = self.jobs.get(job_id)
            if job is None:
                raise RequestError("no such job", 404, "job_not_found")
            state = job["state"]
            result = self.public(job)
        if state in TERMINAL_STATES:
            return result
        if state == QUEUED:
            self._finish(job, CANCELLED, error="cancelled while queued")
            return self.public(job)
        with self.cond:
            job["cancel_requested"] = time.time()
        self._emit(job, "cancel_requested")
        try:
            self.worker.request("cancel", {"job": job_id}, timeout=10)
        except WorkerFailure:
            pass
        return self.public(job)

    def delete(self, job_id: str) -> None:
        with self.cond:
            job = self.jobs.get(job_id)
            if job is None:
                raise RequestError("no such job", 404, "job_not_found")
            if job["state"] in ACTIVE_STATES:
                raise RequestError("cancel the job before deleting it", 409)
            self.jobs.pop(job_id, None)
        self.store.delete(job)
        self.on_change()

    def clear_history(self) -> int:
        with self.cond:
            done = [j for j in self.jobs.values() if j["state"] in TERMINAL_STATES]
            for j in done:
                self.jobs.pop(j["id"], None)
        for j in done:
            self.store.delete(j)
        self.on_change()
        return len(done)

    def unload(self) -> dict:
        if self.active_job():
            raise RequestError("a job is generating; cancel it first", 409)
        self.worker.stop()
        with self.cond:
            self.loaded = None
        self.on_change()
        return {"unloaded": True}

    def active_job(self) -> dict | None:
        with self.cond:
            for job in self.jobs.values():
                if job["state"] in ACTIVE_STATES:
                    return job
        return None

    def status(self) -> dict:
        """The monitor's image section — image metrics, kept apart from the
        token metrics of the text models."""
        with self.cond:
            jobs = list(self.jobs.values())
        active = next((j for j in jobs if j["state"] in ACTIVE_STATES), None)
        queued = [j for j in jobs if j["state"] == QUEUED]
        done = [j for j in jobs if j["state"] == COMPLETED]
        failed = [j for j in jobs if j["state"] in (FAILED, INTERRUPTED)]
        last = max(done, key=lambda j: j["created"]) if done else None
        loaded = self.loaded if self.worker.alive() else None
        progress = dict((active or {}).get("progress") or {})
        return {
            "runtime": self.runtime.summary(),
            "worker": {"running": self.worker.alive(),
                       "pid": self.worker.proc.pid if self.worker.alive() else None,
                       "rss_bytes": self.worker.rss(), "exit": self.worker.dead},
            "model": ({k: loaded.get(k) for k in ("key", "variant", "quantize", "fp16",
                                                   "load_seconds", "mflux_version")}
                      if loaded else None),
            "job": ({"id": active["id"], "model": active["model"], "state": active["state"],
                     "width": (active.get("params") or {}).get("width"),
                     "height": (active.get("params") or {}).get("height"),
                     "prompt": ((active.get("params") or {}).get("prompt") or "")[:80],
                     **progress} if active else None),
            "queue": {"queued": len(queued), "active": 1 if active else 0,
                      "completed": len(done), "failed": len(failed)},
            "last": ({k: last.get(k) for k in ("id", "model", "width", "height", "timing",
                                                "memory", "created")} if last else None),
            "policy": self.settings["policy"],
            "load_error": self.load_error,
        }

    def load_model(self, payload: dict) -> dict:
        """Load a model explicitly, without a job (the Models and Studio
        screens). Returns at once; the catalog's `loaded` field follows."""
        if not isinstance(payload, dict):
            raise RequestError("expected a JSON object")
        model = image_models.resolve(str(payload.get("model") or ""), self.custom)
        if model is None:
            raise RequestError(f"unknown image model: {payload.get('model')!r}",
                               404, "model_not_found")
        if self.active_job():
            raise RequestError("a job is generating; wait for it to finish", 409)
        if not self.is_downloaded(model):
            raise RequestError(f"{model.name} is not downloaded", 409, "model_not_downloaded")
        spec = validate({"model": model.key, "prompt": "load", **{
            k: v for k, v in payload.items() if k in ("variant", "quantize", "lora", "fp16")}},
            self.cfg.home, self.settings, self.custom, self.store.resolve)
        est, decision = self.plan(spec, payload.get("force") is True,
                                  payload.get("unload_llm") is True)
        if not decision.allowed:
            raise RequestError(decision.reason, 409, "memory_budget")
        approved = bool(payload.get("unload_llm") is True and decision.needs_unload)
        self.loaded = None

        def run():
            try:
                self._ensure_runtime(None)
                if approved and self.unload_llm:
                    self.unload_llm()
                    self._wait_memory_freed()
                self._load(None, spec)
            except Exception as exc:  # noqa: BLE001 — reported through the catalog
                log.error("images: explicit load of %s failed: %s", model.key, exc)
                self.load_error = str(exc)
            self.on_change()

        self.load_error = None
        threading.Thread(target=run, name="image-load", daemon=True).start()
        self.on_change()
        return {"loading": model.key, "needs_unload": decision.needs_unload,
                "estimate": est.as_dict()}

    # --- execution ------------------------------------------------------------------

    def prune_history(self) -> int:
        """Apply the storage limits: with history off only the newest
        completed job is kept; otherwise the oldest completed jobs go until
        the stored images fit history_limit_mb, and jobs older than
        history_retention_days go (0 keeps them forever). Returns the number
        of deleted jobs."""
        settings = self.settings
        with self.cond:
            done = sorted((j for j in self.jobs.values() if j["state"] in TERMINAL_STATES),
                          key=lambda j: -j["created"])
        doomed = []
        if not settings.get("history", True):
            doomed = [j for j in done if j["state"] == COMPLETED][1:] \
                + [j for j in done if j["state"] != COMPLETED]
        else:
            days = int(settings.get("history_retention_days") or 0)
            if days:
                cutoff = time.time() - days * 86400
                doomed += [j for j in done if j["created"] < cutoff]
            limit = int(settings.get("history_limit_mb") or 0) * MB
            if limit:
                total = self.store.history_bytes()
                for job in reversed(done):          # oldest first
                    if total <= limit or job in doomed:
                        continue
                    size = sum((self.store.root / rel).stat().st_size
                               for rel in (job.get("output"), job.get("thumbnail"))
                               if rel and (self.store.root / rel).exists())
                    if not size:
                        continue
                    total -= size
                    doomed.append(job)
        for job in doomed:
            with self.cond:
                self.jobs.pop(job["id"], None)
            self.store.delete(job)
        if doomed:
            self.on_change()
        return len(doomed)

    def _run(self) -> None:
        self._housekeeping()
        while not self.stopping:
            self.wake.wait()
            self.wake.clear()
            while not self.stopping:
                job = self._next()
                if job is None:
                    break
                self._execute(job)
            self._housekeeping()

    def _housekeeping(self) -> None:
        """Prune references and history; a directory that vanished under
        us (the home was removed) is not worth a traceback."""
        if self.stopping:
            return
        try:
            self.store.prune_references()
            self.prune_history()
        except OSError as exc:
            log.warning("images: housekeeping skipped: %s", exc)

    def _next(self) -> dict | None:
        with self.cond:
            if any(j["state"] in ACTIVE_STATES for j in self.jobs.values()):
                return None
            queued = [j for j in self.jobs.values() if j["state"] == QUEUED]
            if not queued:
                return None
            job = min(queued, key=lambda j: j["created"])
            limit = int(self.settings.get("queue_timeout") or 0)
            if limit and time.time() - job["created"] > limit:
                self._finish(job, FAILED, error="the job waited in the queue for too long",
                             error_kind="timeout")
                return None       # keep draining timed-out jobs
            self._set_state(job, LOADING_MODEL)
            return job

    def _execute(self, job: dict) -> None:
        try:
            self._run_job(job)
        except RequestError as exc:
            self._finish(job, FAILED, error=str(exc), error_kind=exc.code)
        except WorkerFailure as exc:
            # a reply that never came because the process died is a death
            dead = not self.worker.alive() and exc.kind == "runtime"
            self._finish(job, FAILED, error=str(exc),
                         error_kind="worker_died" if dead else exc.kind)
        except _JobOver:
            pass               # settled while it waited (a cancel)
        except Exception as exc:  # noqa: BLE001 — one bad job must not stop the queue
            log.exception("images: job %s failed", job["id"])
            self._finish(job, FAILED, error=f"{type(exc).__name__}: {exc}"[:400],
                         error_kind="runtime")

    def _finish(self, job: dict, state: str, only_if_active: bool = False,
                **fields) -> None:
        """Settle a job. only_if_active: a job another path already settled
        (a timeout that killed the worker, a cancel) keeps its verdict —
        the worker's death notification must not overwrite it."""
        if only_if_active:
            with self.cond:
                if job["state"] in TERMINAL_STATES:
                    return
        self._set_state(job, state, **fields)
        with self.cond:
            self.last_used = time.time()

    def _ensure_runtime(self, job: dict | None) -> None:
        state = self.runtime.status()
        if state["ready"]:
            return
        if state["status"] == "error":
            # a previous installation failed: say so instead of looping on it
            raise RequestError("the image runtime (MFLUX) is not installed: "
                               + str(state.get("error") or "the installation failed"),
                               503, "runtime_missing")
        self.runtime.ensure()             # not installed yet: install on demand
        state = self.runtime.status()
        if job is not None:
            self._emit(job, "runtime", status=state)
        deadline = time.time() + 1800
        while not self.runtime.ready() and time.time() < deadline and not self.stopping:
            state = self.runtime.status()
            if state["status"] == "error":
                break
            if job is not None and job.get("cancel_requested"):
                self._finish(job, CANCELLED, error="cancelled")
                raise _JobOver()
            time.sleep(1)
            if job is not None:
                self._emit(job, "runtime", status=self.runtime.status())
        if not self.runtime.ready():
            raise RequestError("the image runtime (MFLUX) is not installed: "
                               + str(self.runtime.status().get("error")
                                     or "the installation did not finish"), 503,
                               "runtime_missing")

    def _run_job(self, job: dict) -> None:
        model = image_models.resolve(job["model"], self.custom)
        if model is None:
            raise RequestError(f"the model {job['model']} is no longer registered")
        spec = _spec_from_job(model, job)
        self._ensure_runtime(job)
        if not self.is_downloaded(model):
            raise RequestError(f"{model.name} is not downloaded", 409, "model_not_downloaded")
        est, decision = self.plan(spec, job.get("force", False), job.get("approved_unload", False))
        if not decision.allowed:
            raise RequestError(decision.reason, 409, "memory_budget")
        self._emit(job, "memory", estimated_peak_bytes=est.generation_peak_bytes,
                   estimated=est.estimated, allowed=decision.allowed,
                   needs_unload=decision.needs_unload, warn=decision.warn)
        if decision.needs_unload:
            if not self.unload_llm:
                raise RequestError("the text models must be unloaded first", 409,
                                   "memory_budget")
            self._emit(job, "stage", stage="unloading_text_model")
            self.unload_llm()
            self._wait_memory_freed()
            _est, decision = self.plan(spec, job.get("force", False), True)
            if not decision.allowed:
                raise RequestError(decision.reason, 409, "memory_budget")
        if not self._same_loaded(spec):
            self._load(job, spec)
        self._generate(job, spec, est)

    @staticmethod
    def _wait_memory_freed(seconds: float = 20.0) -> None:
        """After the text models exit, wait until available memory stops
        growing (it is sampled, not assumed)."""
        last, stable = psutil.virtual_memory().available, 0
        deadline = time.time() + seconds
        while time.time() < deadline and stable < 3:
            time.sleep(0.5)
            now = psutil.virtual_memory().available
            stable = stable + 1 if now >= last else 0
            last = now

    def _checkpoint_path(self, model: ImageModel) -> str:
        if model.path:
            return model.path
        snap = image_models.snapshot_dir(self.cfg.hf_hub, model.repos[0])
        if snap is None:
            raise RequestError(f"{model.name} is not downloaded", 409, "model_not_downloaded")
        return str(snap)

    def _load(self, job: dict | None, spec: JobSpec) -> None:
        """Make the worker hold exactly this model: a fresh process when
        anything differs (checkpoint, variant, level, adapters, precision)."""
        self.worker.stop()
        self.worker.start()
        path = self._checkpoint_path(spec.model)
        reply = self.worker.request("load", {
            "key": spec.model.key, "config": spec.model.base_model or spec.model.key,
            "family": spec.model.family, "variant": spec.variant, "path": path,
            "quantize": spec.level(), "lora": spec.lora, "fp16": spec.fp16,
        }, timeout=max(120, 15 * 60))
        with self.cond:
            self.loaded = dict(reply.get("loaded") or {})
            self.loaded["key"] = spec.model.key
            self.loaded["variant"] = spec.variant
            self.last_used = time.time()
            if job is not None:
                job["runtime"] = f"mflux {self.loaded.get('mflux_version')}"
                job.setdefault("timing", {})["load_seconds"] = self.loaded.get("load_seconds")
                job.setdefault("memory", {})["load_peak_rss_bytes"] = self.loaded.get("load_peak_rss_bytes")
        log.info("images: loaded %s (%s, q=%s) in %ss", spec.model.key, spec.variant,
                 self.loaded.get("quantize"), self.loaded.get("load_seconds"))

    def _generate(self, job: dict, spec: JobSpec, est: Estimate) -> None:
        output = str(self.store.output_path(job["id"], spec.format))
        with self.cond:
            self.worker_job = job["id"]     # from here on the worker's death is its failure
        self.worker.request("generate", {
            "job": job["id"], "seed": spec.seed, "prompt": spec.prompt,
            "negative_prompt": spec.negative_prompt, "steps": spec.steps,
            "width": spec.width, "height": spec.height, "guidance": spec.guidance,
            "images": spec.paths["images"], "mask": spec.paths["mask"],
            "image_strength": spec.image_strength, "output": output,
            "format": spec.format, "jpeg_quality": spec.jpeg_quality,
            "preview": bool(spec.preview or self.settings.get("preview")),
            "scale": spec.scale, "output_resolution": spec.output_resolution,
            "controlnet_strength": spec.controlnet_strength,
        }, timeout=30)
        limit = int(self.settings.get("generation_timeout") or 0)
        grace = float(self.settings.get("cancel_grace_seconds") or 10)
        started = time.time()
        while True:
            with self.cond:
                state, cancel_at = job["state"], job.get("cancel_requested")
            if state in TERMINAL_STATES:
                break
            if cancel_at and time.time() - cancel_at > grace:
                # the worker did not reach its next step in time: end it, which
                # also unloads the model; the next job reloads it
                self.worker.kill("it did not react to cancel")
                self._finish(job, CANCELLED, error="cancelled; the model was unloaded")
                return
            if limit and time.time() - started > limit:
                self.worker.kill("generation timed out")
                raise WorkerFailure(f"the generation exceeded the timeout of {limit}s",
                                    "timeout")
            if not self.worker.alive():
                # the reader thread reports the death and settles the job; a
                # death the thread somehow missed is settled here
                settle = time.time() + 5
                while time.time() < settle and job["state"] not in TERMINAL_STATES:
                    time.sleep(0.05)
                if job["state"] not in TERMINAL_STATES:
                    self._finish(job, FAILED,
                                 error=f"the image worker stopped: {self.worker.dead or 'died'}",
                                 error_kind="worker_died")
                break
            time.sleep(0.1)
        with self.cond:
            self.worker_job = None
            job.setdefault("memory", {})["estimated_peak_bytes"] = est.generation_peak_bytes

    # --- worker events --------------------------------------------------------------

    def _on_event(self, message: dict) -> None:
        job_id = message.get("job")
        if not job_id:
            return
        with self.cond:
            job = self.jobs.get(job_id)
        if job is None:
            return
        kind = message.get("event")
        if kind == "stage":
            stage = message.get("stage")
            if stage in WORKER_STAGES:
                with self.cond:
                    job["progress"].update(
                        stage=stage,
                        steps=message.get("steps", job["progress"].get("steps")))
                self._set_state(job, stage)
            else:
                self._emit(job, "stage", stage=stage, step=message.get("step"))
            return
        if kind == "progress":
            step, steps = int(message.get("step") or 0), int(message.get("steps") or 0)
            elapsed = float(message.get("elapsed") or 0.0)
            sps = float(message.get("seconds_per_step") or 0.0)
            eta = (steps - step) * sps if steps > step >= 2 and sps else None
            with self.cond:
                job["progress"].update(stage=GENERATING, step=step, steps=steps,
                                       elapsed=elapsed, seconds_per_step=sps, eta=eta,
                                       rss_bytes=message.get("rss_bytes"))
                job["state"] = GENERATING
            self._emit(job, "progress", step=step, steps=steps, elapsed=elapsed,
                       seconds_per_step=sps, eta=eta)
            if step % 5 == 0 or step == steps:
                self.on_change()
            return
        if kind == "preview":
            self._emit(job, "preview", step=message.get("step"), image=message.get("image"))
            return
        if kind == "done":
            if message.get("status") == "cancelled":
                self._finish(job, CANCELLED, error="cancelled")
                return
            path = Path(message["path"])
            thumb = self.store.thumbnail(path, job_id)
            steps = int(message.get("steps") or 0)
            loop = float(message.get("loop_seconds") or 0.0)
            peak = max(message.get("peak_rss_bytes") or 0, message.get("mlx_peak_bytes") or 0)
            self._finish(job, COMPLETED, output=f"outputs/{path.name}", thumbnail=thumb,
                         width=message.get("width"), height=message.get("height"),
                         runtime=f"mflux {self.loaded.get('mflux_version')}" if self.loaded
                         else job.get("runtime"),
                         timing={"generation_seconds": message.get("seconds"),
                                 "loop_seconds": loop, "steps": steps,
                                 "steps_per_second": round(steps / loop, 3) if loop else None,
                                 "seconds_per_step": round(loop / steps, 3) if steps else None,
                                 "load_seconds": (job.get("timing") or {}).get("load_seconds")},
                         memory={**job.get("memory", {}), "peak_bytes": message.get("peak_rss_bytes"),
                                 "mlx_peak_bytes": message.get("mlx_peak_bytes"),
                                 "estimated": False})
            # after the finish: the timing the rating's speed estimate reads
            self._record_measurement(job, peak)
            return
        if kind == "failed":
            self._finish(job, FAILED, error=message.get("error"),
                         error_kind=message.get("kind"))

    def _record_measurement(self, job: dict, peak: int) -> None:
        """Remember, per (model, level), the measured peak memory and the
        best seconds per step (normalized to 1024×1024), so later estimates
        and the rating are grounded in them.

        The fastest run wins: a generation on a busy machine (another model
        serving, a compile) says nothing about what the Mac can do, and a
        run more than three times slower than the chip estimate is dropped
        for the same reason — the estimate stays until a calm run."""
        if not peak:
            return
        with self.cond:
            measured = self.settings.setdefault("measured", {})
            levels = measured.setdefault(job["model"], {})
            level = str((job.get("params") or {}).get("level"))
            params = job.get("params") or {}
            timing = job.get("timing") or {}
            row = levels.get(level) or {}
            sps = timing.get("seconds_per_step")
            updated = {}
            if peak > (row.get("peak_bytes") or 0):
                updated["peak_bytes"] = int(peak)
                updated.update(width=params.get("width"), height=params.get("height"))
            if sps:
                pixels = (params.get("width") or 1024) * (params.get("height") or 1024)
                per_image_megapixel = float(sps) * 1024 * 1024 / pixels
                model = image_models.resolve(job["model"], self.custom)
                estimate = (model.params_b * image_models._SECONDS_PER_STEP_PER_B
                            * (image_models._REFERENCE_BW / llmfit.chip_bandwidth())
                            if model and model.params_b else None)
                plausible = estimate is None or per_image_megapixel <= 3 * estimate
                if plausible and per_image_megapixel < (row.get("seconds_per_step") or 1e9):
                    updated["seconds_per_step"] = per_image_megapixel
            if updated:
                levels[level] = {**row, **updated}
                save_settings(self.cfg.home, self.settings)

    def _on_death(self, reason: str) -> None:
        """The worker process ended. Only the job it was serving fails — a
        job still waiting for its own (different) model is not affected."""
        with self.cond:
            self.loaded = None
            active = self.jobs.get(self.worker_job) if self.worker_job else None
            if active is not None and active["state"] not in ACTIVE_STATES:
                active = None
            self.worker_job = None
        if active is not None:
            if active.get("cancel_requested"):
                self._finish(active, CANCELLED, only_if_active=True,
                             error="cancelled; the model was unloaded")
            else:
                self._finish(active, FAILED, only_if_active=True,
                             error=f"the image worker stopped: {reason}",
                             error_kind="worker_died")
        self.on_change()

    def _idle(self) -> None:
        while not self.stopping:
            time.sleep(15)
            idle = int(self.settings.get("idle_unload_seconds") or 0)
            if idle and self.worker.alive() and not self.active_job():
                with self.cond:
                    last = self.last_used
                if last and time.time() - last > idle:
                    self.worker.stop()
                    with self.cond:
                        self.loaded = None
                    self.on_change()

    def stop(self) -> None:
        self.stopping = True
        self.wake.set()
        self.downloads.stop()
        self.worker.stop()


class _JobOver(Exception):
    """Raised to leave a job that was settled while it waited (a cancel
    during the runtime installation)."""


def _spec_from_job(model: ImageModel, job: dict) -> JobSpec:
    p = job.get("params") or {}
    return JobSpec(
        model=model, variant=job.get("variant") or TXT2IMG,
        width=p.get("width") or 1024, height=p.get("height") or 1024,
        prompt=p.get("prompt") or "", negative_prompt=p.get("negative_prompt"),
        seed=int(p.get("seed") or 0), steps=p.get("steps"), guidance=p.get("guidance"),
        image_strength=p.get("image_strength"), image_ids=list(p.get("image_ids") or []),
        mask_id=p.get("mask_id"), quantize=p.get("level"), lora=list(p.get("lora") or []),
        fp16=bool(p.get("fp16")), format=p.get("format") or "png",
        jpeg_quality=int(p.get("jpeg_quality") or 92), preview=bool(p.get("preview")),
        scale=p.get("scale"), output_resolution=p.get("output_resolution"),
        controlnet_strength=p.get("controlnet_strength"),
        paths=job.get("paths") or {"images": [], "mask": None})
