"""OpenAI-compatible Images API request handling (the semantics; the HTTP
plumbing is in images_api.py, the public route is the client proxy).

Two endpoints follow the official OpenAI Images API wherever the request and
response schemas apply, and refuse what they cannot honour instead of
ignoring it:

  POST /v1/images/generations   JSON
  POST /v1/images/edits         multipart/form-data

Supported: model, prompt, n (1–4), size ("WxH", "auto"), response_format
("b64_json"), output_format (png | jpeg), output_compression (jpeg quality),
and for edits: image (one or more), mask. Extensions, documented in the
README: negative_prompt, steps, guidance, seed, quantize, image_strength,
unload_llm, force. Everything else OpenAI accepts (quality, style,
background, moderation, user, partial_images, stream) is a 400 naming the
field — never silently dropped.

Masks follow OpenAI's convention: the editable region is transparent (alpha
0). They are converted to the white-means-regenerate form MFLUX expects; a
mask that is opaque everywhere is an error rather than an edit of nothing.

Asynchronous work is MLX Stack's own API under /v1/images/jobs (job creation,
status, SSE progress, cancellation, result retrieval).
"""
import base64
import json
import re
import time
from email import policy
from email.parser import BytesParser

from . import image_models
from .imaging import (COMPLETED, MAX_IMAGES, RequestError, TERMINAL_STATES, WorkerFailure)

GENERATIONS = "/v1/images/generations"
EDITS = "/v1/images/edits"
JOBS = "/v1/images/jobs"
MODELS = "/v1/images/models"
PREFIXES = (GENERATIONS, EDITS, JOBS, MODELS)

OPENAI_FIELDS = {"model", "prompt", "n", "size", "response_format", "output_format",
                 "output_compression", "background", "moderation", "partial_images",
                 "quality", "stream", "style", "user", "negative_prompt", "steps",
                 "guidance", "seed", "quantize", "image_strength", "unload_llm", "force"}
UNSUPPORTED = {
    "quality": "quality has no MFLUX equivalent; use `steps` and `guidance`",
    "style": "style has no MFLUX equivalent; describe the style in the prompt",
    "background": "background has no MFLUX equivalent; the model decides the alpha",
    "moderation": "moderation has no MFLUX equivalent; prompts are not filtered",
    "user": "user has no MFLUX equivalent",
    "partial_images": "partial_images is not supported; use the jobs API for progress events",
    "stream": "stream is not supported on this endpoint; use the jobs API for SSE progress",
}
EXTENSION_FIELDS = ("negative_prompt", "steps", "guidance", "seed", "quantize",
                    "image_strength", "unload_llm", "force")
SYNC_TIMEOUT = 1200          # the synchronous endpoints wait this long at most
_SIZE = re.compile(r"^(\d{3,4})x(\d{3,4})$")


def openai_error(status: int, message: str, error_type: str = "invalid_request_error",
                 code: str | None = None, param: str | None = None) -> tuple[int, dict]:
    return status, {"error": {"message": message, "type": error_type, "param": param,
                              "code": code}}


def _invalid(message: str, param: str | None = None, code: str | None = None):
    return openai_error(400, message, code=code, param=param)


# --- request parsing ------------------------------------------------------------------


def parse_generation(body: dict) -> dict:
    """OpenAI generations request -> a job payload for ImageService.create."""
    if not isinstance(body, dict):
        raise ValueError(_invalid("request body must be a JSON object"))
    unknown = set(body) - OPENAI_FIELDS
    if unknown:
        raise ValueError(_invalid("Unrecognized request argument(s): "
                                  + ", ".join(sorted(unknown)), code="unknown_parameter"))
    for name in ("quality", "style", "background", "moderation", "user", "partial_images",
                 "stream"):
        if body.get(name) not in (None, False):
            raise ValueError(_invalid(f"`{name}` is not supported here: {UNSUPPORTED[name]}",
                                      param=name, code="unsupported_parameter"))
    prompt = body.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(_invalid("prompt is required and must be a non-empty string",
                                  param="prompt", code="missing_required_parameter"))
    model = body.get("model")
    if not isinstance(model, str) or not model:
        raise ValueError(_invalid("model is required", param="model",
                                  code="missing_required_parameter"))
    n = body.get("n", 1)
    if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= 4:
        raise ValueError(_invalid("n must be an integer between 1 and 4", param="n"))
    fmt = body.get("response_format", "b64_json")
    if fmt != "b64_json":
        raise ValueError(_invalid("response_format must be 'b64_json': MLX Stack does not"
                                  " host image URLs", param="response_format"))
    size = body.get("size", "auto")
    payload = {"model": model, "prompt": prompt}
    if size not in (None, "auto"):
        m = _SIZE.match(str(size).strip().lower())
        if not m:
            raise ValueError(_invalid("size must look like '1024x1024' (multiples of 16)"
                                      " or 'auto'", param="size"))
        payload["width"], payload["height"] = int(m[1]), int(m[2])
    out_format = body.get("output_format", "png")
    if out_format not in ("png", "jpeg"):
        raise ValueError(_invalid("output_format must be 'png' or 'jpeg'", param="output_format"))
    payload["format"] = out_format
    compression = body.get("output_compression")
    if compression is not None:
        if not isinstance(compression, int) or not 0 <= compression <= 100:
            raise ValueError(_invalid("output_compression must be an integer from 0 to 100",
                                      param="output_compression"))
        payload["jpeg_quality"] = max(1, round(100 - compression))
    for name in EXTENSION_FIELDS:
        if name in body:
            payload[name] = body[name]
    return {"payload": payload, "n": n}


def parse_edit(fields: dict, files: list) -> dict:
    """Multipart edit request (parsed fields and file parts) -> a job payload
    and the list of (image bytes, mask?) to store first."""
    allowed = {"model", "prompt", "n", "size", "response_format", "output_format",
              "output_compression", "mask", "image", *EXTENSION_FIELDS}
    unknown = set(fields) - allowed
    if unknown:
        raise ValueError(_invalid("Unrecognized form field(s): " + ", ".join(sorted(unknown)),
                                  code="unknown_parameter"))
    body = {}
    for name in ("model", "prompt", "negative_prompt", "size", "response_format",
                 "output_format", "unload_llm", "force"):
        if name in fields:
            body[name] = fields[name]
    for name in ("n", "steps", "seed", "quantize", "output_compression"):
        if name in fields:
            try:
                body[name] = int(fields[name])
            except (TypeError, ValueError):
                raise ValueError(_invalid(f"{name} must be an integer", param=name)) from None
    for name in ("guidance", "image_strength"):
        if name in fields:
            try:
                body[name] = float(fields[name])
            except (TypeError, ValueError):
                raise ValueError(_invalid(f"{name} must be a number", param=name)) from None
    parsed = parse_generation(body)
    images = [data for data, is_mask in files if not is_mask]
    masks = [data for data, is_mask in files if is_mask]
    if not images:
        raise ValueError(_invalid("image is required (one file, or image[] for several)",
                                  param="image", code="missing_required_parameter"))
    if len(images) > MAX_IMAGES:
        raise ValueError(_invalid(f"at most {MAX_IMAGES} images per request", param="image"))
    if len(masks) > 1:
        raise ValueError(_invalid("one mask per request", param="mask"))
    parsed["images"] = images
    parsed["mask"] = masks[0] if masks else None
    return parsed


def parse_multipart(content_type: str, body: bytes, max_bytes: int) -> tuple[dict, list]:
    """(fields, [(bytes, is_mask)]) from a multipart/form-data body."""
    match = re.search(r'boundary="?([^";]+)"?', content_type or "")
    if not match:
        raise ValueError(_invalid("multipart/form-data with a boundary is required"))
    if len(body) > max_bytes:
        raise ValueError(openai_error(413, "the request body is too large", code="image_too_large"))
    header = f"Content-Type: multipart/form-data; boundary={match.group(1)}\r\n\r\n".encode()
    try:
        message = BytesParser(policy=policy.default).parsebytes(header + body)
    except Exception:
        raise ValueError(_invalid("the multipart body could not be parsed")) from None
    fields, files = {}, []
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        filename = part.get_filename()
        data = part.get_payload(decode=True) or b""
        if filename is None:
            fields[str(name)] = data.decode("utf-8", "replace")
        else:
            files.append((data, str(name) == "mask"))
    return fields, files


# --- running jobs synchronously -------------------------------------------------------


def run_sync(service, parsed: dict, source: str) -> tuple[int, dict]:
    """Create n jobs, wait for them, answer in OpenAI's shape. Errors follow
    OpenAI's error envelope; a job that fails takes the whole request down
    with a 500, as a failed generation does there."""
    payload, n = parsed["payload"], parsed["n"]
    image_ids = []
    for data in parsed.get("images") or []:
        image_id, _path = service.store.save_image(data, 16 * 1024 * 1024)
        image_ids.append(image_id)
    mask_id = None
    if parsed.get("mask"):
        mask_id, path = service.store.save_image(parsed["mask"], 16 * 1024 * 1024, mask=True)
        if not _mask_has_region(path):
            raise RequestError("the mask is opaque everywhere: nothing would be edited;"
                               " mark the region to regenerate as transparent", 400,
                               "empty_mask")
    if image_ids:
        payload["images"] = image_ids
    if mask_id:
        payload["mask"] = mask_id
    jobs = []
    try:
        for _ in range(n):
            jobs.append(service.create(payload, source=source))
    except RequestError as exc:
        raise exc
    deadline = time.time() + SYNC_TIMEOUT
    finished = []
    for job in jobs:
        after = job.get("seq", 0)
        while True:
            events, _done = service.events(job["id"], after, timeout=25)
            if events:
                after = events[-1]["seq"]
            current = service.get(job["id"])
            if current is None:
                raise WorkerFailure("the job disappeared")
            if current["state"] in TERMINAL_STATES:
                finished.append(current)
                break
            if time.time() > deadline:
                raise WorkerFailure("the request waited longer than "
                                    f"{SYNC_TIMEOUT}s for the image", "timeout")
    failed = next((j for j in finished if j["state"] != COMPLETED), None)
    if failed is not None:
        return openai_error(500, failed.get("error") or "image generation failed",
                            "api_error", code=failed.get("error_kind") or "generation_failed")
    data = []
    for job in finished:
        with open(service.store.root / job["output"], "rb") as f:
            data.append({"b64_json": base64.b64encode(f.read()).decode("ascii"),
                         "revised_prompt": None})
    return 200, {"created": int(time.time()), "data": data}


def _mask_has_region(path) -> bool:
    from PIL import Image
    with Image.open(path) as im:
        mask = im.convert("L")
        small = mask.resize((64, 64))
        return any(v > 16 for v in small.getdata())


def list_models(service) -> dict:
    rows = []
    for row in service.catalog()["models"]:
        rows.append({"id": row["id"], "object": "image_model", "owned_by": "mlx-stack",
                     "name": row["name"], "repo": row["repo"], "downloaded": row["downloaded"],
                     "loaded": row["loaded"], "capabilities": row["capabilities"],
                     "references": row["references"], "mask": row["mask"],
                     "license": row["license"], "size_bytes": row["size_bytes"]})
    return {"object": "list", "data": rows}


def normalize_model(service, model_id: str) -> str:
    model = image_models.resolve(model_id, service.custom)
    if model is None:
        raise RequestError(f"The model '{model_id}' does not exist or is not an image model;"
                           " see GET /v1/images/models", 404, "model_not_found")
    return model.key
