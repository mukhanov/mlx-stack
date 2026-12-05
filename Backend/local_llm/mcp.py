"""MCP server for coding agents: image generation through the app's own
job queue over the local API. stdio, JSON-RPC 2.0 (MCP protocol version
2025-06-18). No inference code lives here — every tool calls the same
/images/… API the Studio and the client proxy use.

    <venv>/bin/python -m local_llm.mcp

MLX_STACK_API overrides the local API base URL (default
http://127.0.0.1:19798). Agent configuration files are never modified by
MLX Stack; the Tools screen shows the command to register this server with
Claude Code, Codex, OMP and other stdio MCP clients.
"""
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.parse
from http.client import HTTPConnection
from pathlib import Path

from . import __version__
from .config import Config
from .net import HOST

PROTOCOL = "2025-06-18"
SERVER = {"name": "mlx-stack-images", "title": "MLX Stack image generation"}
MAX_IMAGE_BYTES = 16 * 1024 * 1024
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp")


def api_base() -> str:
    return os.environ.get("MLX_STACK_API") or f"http://{HOST}:{Config.from_env().widget_port}"


class ApiError(Exception):
    pass


def call(method: str, path: str, body: dict | bytes | None = None,
         content_type: str = "application/json", timeout: float = 60):
    """One request to the local API; returns (status, headers, body)."""
    url = urllib.parse.urlsplit(api_base() + path)
    data = None
    if isinstance(body, dict):
        data = json.dumps(body).encode()
    elif isinstance(body, bytes):
        data = body
    conn = HTTPConnection(url.hostname, url.port or 80, timeout=timeout)
    headers = {}
    if data is not None:
        headers["Content-Type"] = content_type
        headers["Content-Length"] = str(len(data))
    conn.request(method, url.path + ("?" + url.query if url.query else ""), body=data,
                 headers=headers)
    resp = conn.getresponse()
    payload = resp.read()
    conn.close()
    return resp.status, dict(resp.getheaders()), payload


def json_call(method: str, path: str, body: dict | bytes | None = None,
              content_type: str = "application/json"):
    status, _headers, payload = call(method, path, body, content_type)
    try:
        data = json.loads(payload) if payload else None
    except ValueError:
        data = None
    if not 200 <= status < 300:
        message = (data or {}).get("error") if isinstance(data, dict) else None
        raise ApiError(message or f"the local API answered {status}")
    return data


def text(content) -> dict:
    return {"content": [{"type": "text", "text": content if isinstance(content, str)
                         else json.dumps(content, indent=1)}]}


def image_block(data: bytes, mime: str) -> dict:
    return {"content": [{"type": "image", "data": base64.b64encode(data).decode("ascii"),
                         "mimeType": mime},
                        {"type": "text", "text": f"{len(data)} bytes, {mime}"}]}


def failure(message: str) -> dict:
    return {**text(message), "isError": True}


def _job_payload(args: dict) -> dict:
    payload = {k: v for k, v in args.items()
               if k in ("model", "prompt", "width", "height", "steps", "guidance", "seed",
                        "negative_prompt", "quantize", "image_strength", "format", "variant")
               and v is not None}
    if not payload.get("model") or not payload.get("prompt"):
        raise ApiError("generate_image needs a model and a prompt")
    return payload


def _wait(job_id: str, seconds: float) -> dict:
    deadline = time.time() + max(1, seconds)
    while True:
        job = json_call("GET", f"/images/jobs/{job_id}")
        if job["state"] in ("completed", "cancelled", "failed", "interrupted"):
            return job
        if time.time() >= deadline:
            return job
        time.sleep(1.0)


def _public(job: dict) -> dict:
    return {k: job.get(k) for k in ("id", "state", "model", "variant", "width", "height",
                                    "path", "error", "error_kind", "timing", "memory")}


def _upload(path: str) -> str:
    file = Path(path).expanduser()
    if file.suffix.lower() not in IMAGE_EXTENSIONS:
        raise ApiError(f"{path}: expected an image file ({', '.join(IMAGE_EXTENSIONS)})")
    if not file.is_file():
        raise ApiError(f"{path}: no such file")
    if file.stat().st_size > MAX_IMAGE_BYTES:
        raise ApiError(f"{path}: larger than 16 MB")
    uploaded = json_call("POST", "/images/references", file.read_bytes(), "image/png")
    return uploaded["id"]


# --- tools ----------------------------------------------------------------------------

def tool_list_models(_args):
    catalog = json_call("GET", "/images/catalog")
    models = [{"id": m["id"], "name": m["name"], "downloaded": m["downloaded"],
               "loaded": m["loaded"], "fits": m["fits"], "capabilities": m["capabilities"],
               "license": m["license"], "size_bytes": m["size_bytes"]}
              for m in catalog["models"]]
    return text({"runtime": catalog["runtime"]["status"], "models": models})


def tool_capabilities(args):
    catalog = json_call("GET", "/images/catalog")
    model = next((m for m in catalog["models"] if m["id"] == args.get("model")), None)
    if model is None:
        raise ApiError(f"unknown image model: {args.get('model')}")
    return text({k: model.get(k) for k in (
        "id", "name", "repo", "capabilities", "variants", "steps", "guidance",
        "negative_prompt", "fp16", "lora", "img2img", "references", "references_note",
        "mask", "quantize_levels", "license", "license_name", "license_url", "gated",
        "downloaded", "loaded", "size_bytes", "min_ram_bytes", "fits", "summary")})


def tool_generate(args):
    job = json_call("POST", "/images/jobs", _job_payload(args))
    job = _wait(job["id"], float(args.get("wait_seconds") or 300))
    if job["state"] == "completed":
        return text({"state": "completed", **_public(job),
                     "hint": "call get_generated_image with this id for the pixels"})
    return failure(f"job {job['id']} is {job['state']}: {job.get('error') or 'still running'}")


def tool_edit(args):
    payload = _job_payload(args)
    images = args.get("images") or ([args["image"]] if args.get("image") else [])
    if not images:
        raise ApiError("edit_image needs `image` or `images`: local image file paths")
    payload["images"] = [_upload(p) for p in images[:10]]
    if args.get("mask"):
        payload["mask"] = _upload(args["mask"])
    job = json_call("POST", "/images/jobs", payload)
    job = _wait(job["id"], float(args.get("wait_seconds") or 300))
    if job["state"] == "completed":
        return text({"state": "completed", **_public(job)})
    return failure(f"job {job['id']} is {job['state']}: {job.get('error') or 'still running'}")


def tool_status(args):
    return text(_public(json_call("GET", f"/images/jobs/{args['job_id']}")))


def tool_cancel(args):
    return text(_public(json_call("POST", f"/images/jobs/{args['job_id']}/cancel", {})))


def tool_image(args):
    job = json_call("GET", f"/images/jobs/{args['job_id']}")
    if not job.get("output"):
        return failure(f"job {args['job_id']} has no image ({job['state']})")
    status, headers, data = call("GET", f"/images/jobs/{args['job_id']}/image")
    if status != 200:
        return failure(f"the image could not be read (HTTP {status})")
    return image_block(data, headers.get("Content-Type", "image/png"))


TOOLS = {
    "list_image_models": (tool_list_models, {},
                          "List the image models MLX Stack offers, with what each can do."),
    "get_image_model_capabilities": (tool_capabilities, {
        "type": "object", "properties": {"model": {"type": "string"}},
        "required": ["model"]},
        "Capabilities of one image model: variants, reference-image limit, masks,"
        " quantization, licence, download state."),
    "generate_image": (tool_generate, {
        "type": "object",
        "properties": {"model": {"type": "string"}, "prompt": {"type": "string"},
                       "width": {"type": "integer"}, "height": {"type": "integer"},
                       "steps": {"type": "integer"}, "guidance": {"type": "number"},
                       "seed": {"type": "integer"}, "negative_prompt": {"type": "string"},
                       "quantize": {"type": "integer", "enum": [3, 4, 5, 6, 8]},
                       "wait_seconds": {"type": "number"}},
        "required": ["model", "prompt"]},
        "Generate an image from a prompt with a downloaded MLX Stack image model."
        " Sizes are multiples of 16. Waits for the result (wait_seconds, default 300)."),
    "edit_image": (tool_edit, {
        "type": "object",
        "properties": {"model": {"type": "string"}, "prompt": {"type": "string"},
                       "image": {"type": "string", "description": "local image file"},
                       "images": {"type": "array", "items": {"type": "string"}},
                       "mask": {"type": "string", "description": "local mask file"},
                       "width": {"type": "integer"}, "height": {"type": "integer"},
                       "steps": {"type": "integer"}, "guidance": {"type": "number"},
                       "seed": {"type": "integer"}, "image_strength": {"type": "number"},
                       "wait_seconds": {"type": "number"}},
        "required": ["model", "prompt"]},
        "Edit or combine local images with a prompt (image-to-image, multi-reference"
        " editing, masks where the model supports them)."),
    "get_image_job_status": (tool_status, {
        "type": "object", "properties": {"job_id": {"type": "string"}},
        "required": ["job_id"]},
        "State, progress and timings of an image job."),
    "cancel_image_job": (tool_cancel, {
        "type": "object", "properties": {"job_id": {"type": "string"}},
        "required": ["job_id"]},
        "Cancel a queued or running image job."),
    "get_generated_image": (tool_image, {
        "type": "object", "properties": {"job_id": {"type": "string"}},
        "required": ["job_id"]},
        "The image a completed job produced, as an image content block."),
}


def toolspec() -> list:
    return [{"name": name, "description": description, "inputSchema": {
        "type": "object", "properties": schema.get("properties", {}),
        "required": schema.get("required", [])}}
        for name, (_fn, schema, description) in TOOLS.items()]


# --- JSON-RPC over stdio ---------------------------------------------------------------

def dispatch(message: dict) -> dict | None:
    method, rid = message.get("method"), message.get("id")
    if method == "initialize":
        result = {"protocolVersion": PROTOCOL, "capabilities": {"tools": {"listChanged": False}},
                  "serverInfo": {**SERVER, "version": __version__},
                  "instructions": "Generate and edit images locally with MLX Stack. "
                                  "Call list_image_models first; downloaded models only."}
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": toolspec()}
    elif method == "tools/call":
        params = message.get("params") or {}
        name = params.get("name")
        spec = TOOLS.get(name)
        if spec is None:
            return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32602,
                                                            "message": f"unknown tool: {name}"}}
        try:
            result = spec[0](params.get("arguments") or {})
        except ApiError as exc:
            result = failure(str(exc))
        except (KeyError, TypeError, ValueError) as exc:
            result = failure(f"invalid arguments for {name}: {exc}")
        except (OSError, urllib.error.URLError) as exc:
            result = failure(f"the MLX Stack app is not reachable on {api_base()}: {exc}")
    elif method and method.startswith("notifications/"):
        return None
    elif rid is None:
        return None
    else:
        return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601,
                                                        "message": f"unknown method: {method}"}}
    return {"jsonrpc": "2.0", "id": rid, "result": result}


def serve(reader=None, writer=None) -> int:
    reader = reader or sys.stdin
    writer = writer or sys.stdout
    for line in reader:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except ValueError:
            reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700,
                                                             "message": "parse error"}}
        else:
            if isinstance(message, list):            # a batch
                replies = [r for r in (dispatch(m) for m in message if isinstance(m, dict)) if r]
                reply = replies if replies else None
            else:
                reply = dispatch(message) if isinstance(message, dict) else None
        if reply is not None:
            writer.write(json.dumps(reply) + "\n")
            writer.flush()
    return 0


def main() -> int:
    return serve()


if __name__ == "__main__":
    raise SystemExit(serve())
