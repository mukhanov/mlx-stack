"""The image API on the app's local port (/images/…).

It shares the local API's trust model (loopback Host, no Origin — see
net.py) and is never exposed: the public routes under /v1/images/* arrive
through the client proxy, which checks the API key and forwards them to
/images/openai/… here. Studio, MCP and the proxy all use this one API and
the one job queue behind it.

Body limits: JSON 4 MB, one upload 16 MB, multipart 32 MB. File responses
are always files this service stored under ~/.mlx-stack/images — the request
names a job or upload id, never a path.
"""
import json
import re
import threading
import urllib.parse
from pathlib import Path

from . import image_models, openai_images
from .applog import log
from .imaging import (ACTIVE_STATES, MB, QUEUED, RequestError, TERMINAL_STATES,
                      WorkerFailure, validate)

MAX_JSON = 4 * MB
MAX_UPLOAD = 16 * MB
MAX_MULTIPART = 32 * MB
MAX_DRAIN = 64 * MB                 # read and discard before answering 413
OPENAI = "/images/openai"


class OpenAIError(Exception):
    """An answer in OpenAI's error envelope: (status, payload)."""

    def __init__(self, status: int, message: str, error_type: str = "invalid_request_error",
                 code: str | None = None, param: str | None = None):
        super().__init__(message)
        self.status = status
        self.payload = {"error": {"message": message, "type": error_type, "param": param,
                                  "code": code}}
_ID = re.compile(r"^[a-z0-9][a-z0-9.-]{0,80}$")
_JOB = re.compile(r"^[a-f0-9]{20}$")


def handle(h, service, method: str) -> bool:
    """Route one request whose path starts with /images. Replies itself and
    returns True; False when the path is not ours."""
    url = urllib.parse.urlsplit(h.path)
    path = url.path
    if path != "/images" and not path.startswith("/images/"):
        return False
    if path == "/images/proxy-release":
        # servers.start_proxy asks the app API to free :4000 for a stack
        if method != "POST":
            h.send_error(405)
            return True
        released = service.proxy_release() if service.proxy_release else False
        _json(h, 200 if released else 409, {"released": released})
        return True
    if service is None:
        _json(h, 503, {"error": "the image service is not running", "code": "unavailable"})
        return True
    query = urllib.parse.parse_qs(url.query)
    try:
        _route(h, service, method, path, query)
    except RequestError as exc:
        _json(h, exc.status, {"error": str(exc), "code": exc.code})
    except OpenAIError as exc:
        _json(h, exc.status, exc.payload)
    except WorkerFailure as exc:
        _json(h, 503, {"error": str(exc), "code": exc.kind})
    except (BrokenPipeError, ConnectionResetError):
        pass            # the client left; the job goes on
    except Exception as exc:  # noqa: BLE001
        log.exception("images: request failed: %s %s", method, path)
        _json(h, 500, {"error": f"{type(exc).__name__}: {exc}"[:300], "code": "internal"})
    return True


def _route(h, service, method, path, query):
    parts = [urllib.parse.unquote(p) for p in path.split("/")[1:] if p]
    # parts[0] == "images"
    rest = parts[1:]
    if not rest:
        raise RequestError("unknown endpoint", 404)
    head = rest[0]

    if head == "openai":
        return _openai(h, service, method, rest[1:])
    if head == "catalog":
        _json(h, 200, service.catalog())
        return
    if head == "runtime":
        if method == "GET":
            _json(h, 200, service.runtime.status())
            return
        if method == "POST" and len(rest) == 2 and rest[1] in ("install", "repair", "remove"):
            op = rest[1]
            if op == "remove" and service.worker.alive():
                raise RequestError("unload the image model before removing the runtime", 409)
            if op == "remove":
                service.runtime.remove()
            elif op == "repair":
                service.worker.stop()
                with service.cond:
                    service.loaded = None
                service.runtime.repair()
            else:
                service.runtime.install()
            service.on_change()
            _json(h, 202, service.runtime.status())
            return
        raise RequestError("unknown endpoint", 404)
    if head == "settings":
        if method == "GET":
            _json(h, 200, service.public_settings())
            return
        if method in ("POST", "PUT"):
            _json(h, 200, service.update_settings(_body_json(h)))
            return
        raise RequestError("unknown endpoint", 404)
    if head == "estimate":
        _estimate(h, service, query)
        return
    if head == "models":
        return _models(h, service, method, rest[1:])
    if head in ("references", "masks"):
        return _references(h, service, method, head, rest[1:])
    if head == "jobs":
        return _jobs(h, service, method, rest[1:], query)


# --- models ------------------------------------------------------------------------


def _model(service, model_id: str):
    if not _ID.match(model_id or ""):
        raise RequestError("bad model id")
    model = image_models.resolve(model_id, service.custom)
    if model is None:
        raise RequestError(f"unknown image model: {model_id}", 404, "model_not_found")
    return model


def _models(h, service, method, rest):
    if rest == ["import"] and method == "POST":
        _json(h, 201, service.add_custom(_body_json(h)))
        return
    if rest == ["unload"] and method == "POST":
        _json(h, 200, service.unload())
        return
    if len(rest) == 1 and method == "POST":
        service.load_model({"model": rest[0], **_body_json(h)})
        _json(h, 202, {"loading": rest[0]})
        return
    if len(rest) == 1 and method == "DELETE":
        service.delete_model(rest[0])
        _json(h, 200, {"deleted": rest[0]})
        return
    if len(rest) == 2:
        model = _model(service, rest[0])
        if rest[1] == "download" and method == "POST":
            status, body = service.downloads.start(model)
            if status == 202:
                thread = threading.Thread(target=lambda: service.downloads.set_total(
                    rest[0], sum(service.hub_files(model).values())), daemon=True)
                thread.start()
            _json(h, status, body)
            return
        if rest[1] == "cancel-download" and method == "POST":
            _json(h, *service.downloads.cancel(rest[0]))
            return
        if rest[1] == "settings" and method == "POST":
            _json(h, 200, service.save_model_settings(rest[0], _body_json(h)))
            return
        if rest[1] == "unregister" and method == "POST":
            if model.source == "upstream":
                raise RequestError("catalog models cannot be unregistered", 409)
            service.remove_custom(rest[0])
            _json(h,200, {"unregistered": rest[0]})
            return
        if rest[1] == "settings" and method == "GET":
            _json(h, 200, service.settings["models"].get(model.key, {}))
            return
        if rest[1] == "load" and method == "POST":
            _json(h, 202, service.load_model({"model": rest[0], **_body_json(h)}))
            return
    raise RequestError("unknown endpoint", 404)


def _estimate(h, service, query):
    def arg(name, default=None):
        return query.get(name, [default])[0]
    model = _model(service, arg("model", ""))
    try:
        payload = {"model": model.key, "prompt": "estimate", "variant": arg("variant"),
                   "width": arg("width"), "height": arg("height"), "quantize": arg("quantize")}
    except TypeError:
        raise RequestError("bad parameters") from None
    spec = validate({k: v for k, v in payload.items() if v is not None},
                    service.cfg.home, service.settings, service.custom, service.store.resolve)
    est, decision = service.plan(spec, arg("force") == "1", arg("unload_llm") == "1")
    machine = service.machine()
    _json(h, 200, {"estimate": est.as_dict(), "decision": decision.as_dict(),
                   "available_bytes": machine.available_bytes, "margin_bytes": machine.margin_bytes,
                   "llm_reserve_bytes": machine.llm_reserve_bytes,
                   "llm_reclaimable_bytes": machine.llm_reclaimable_bytes,
                   "loaded": service._same_loaded(spec), "policy": machine.policy})


# --- uploads ------------------------------------------------------------------------


def _references(h, service, method, kind, rest):
    if rest == [] and method == "POST":
        data = _body_bytes(h, MAX_UPLOAD)
        image_id, path = service.store.save_image(data, MAX_UPLOAD, mask=(kind == "masks"))
        _json(h, 201, {"id": image_id, "path": str(path), **_dimensions(path)})
        return
    if len(rest) == 1 and method == "DELETE":
        if not re.fullmatch(r"[a-f0-9]{20}", rest[0]):
            raise RequestError("bad reference id")
        removed = False
        for f in service.store.refs.glob(f"{rest[0]}.*"):
            f.unlink(missing_ok=True)
            removed = True
        _json(h, 200, {"deleted": removed})
        return
    if len(rest) == 1 and method == "GET":
        path = service.store.resolve(rest[0])
        if not path or path.parent != service.store.refs.resolve():
            raise RequestError("unknown reference", 404, "image_not_found")
        _file(h, path)
        return
    raise RequestError("unknown endpoint", 404)


def _dimensions(path) -> dict:
    from PIL import Image
    try:
        with Image.open(path) as im:
            return {"width": im.width, "height": im.height}
    except Exception:  # noqa: BLE001
        return {}


# --- jobs ---------------------------------------------------------------------------


def _job(service, job_id: str) -> dict:
    if not _JOB.match(job_id or ""):
        raise RequestError("bad job id")
    job = service.get(job_id)
    if job is None:
        raise RequestError("no such job", 404, "job_not_found")
    return job


def _jobs(h, service, method, rest, query):
    if rest == []:
        if method == "POST":
            _json(h, 202, service.create(_body_json(h), source="studio"))
            return
        if method == "GET":
            _json(h, 200, service.list_jobs(query.get("state", [None])[0],
                                            int(query.get("limit", ["50"])[0]),
                                            int(query.get("offset", ["0"])[0])))
            return
        raise RequestError("unknown endpoint", 404)
    if rest == ["clear-history"] and method == "POST":
        _json(h, 200, {"deleted": service.clear_history()})
        return
    job = _job(service, rest[0])
    tail = rest[1:]
    if tail == []:
        if method == "GET":
            _json(h, 200, service.public(job))
            return
        if method == "DELETE":
            service.delete(rest[0])
            _json(h, 200, {"deleted": rest[0]})
            return
    elif tail == ["cancel"] and method == "POST":
        _json(h, 200, service.cancel(rest[0]))
        return
    elif tail == ["reorder"] and method == "POST":
        body = _body_json(h)
        _json(h, 200, service.reorder(rest[0], str(body.get("direction", ""))))
        return
    elif tail == ["events"] and method == "GET":
        _sse(h, service, rest[0], int(query.get("after", ["0"])[0]))
        return
    elif tail == ["image"] and method == "GET":
        if not job.get("output"):
            raise RequestError("the job has no image yet", 404, "image_not_found")
        _file(h, service.store.root / job["output"])
        return
    elif tail == ["thumbnail"] and method == "GET":
        rel = job.get("thumbnail") or job.get("output")
        if not rel:
            raise RequestError("the job has no image", 404, "image_not_found")
        _file(h, service.store.root / rel)
        return
    raise RequestError("unknown endpoint", 404)


# --- OpenAI-compatible routes (forwarded by the client proxy) ----------------------


def _openai(h, service, method, rest):
    """The proxy forwards /v1/images/X here as /images/openai/X."""
    path = "/" + "/".join(rest)
    generations, edits = "/" + openai_images.GENERATIONS.rsplit("/", 1)[1], \
        "/" + openai_images.EDITS.rsplit("/", 1)[1]
    jobs, models = "/" + openai_images.JOBS.rsplit("/", 1)[1], \
        "/" + openai_images.MODELS.rsplit("/", 1)[1]
    if path == generations and method == "POST":
        _openai_sync(h, service, _body_json(h, MAX_JSON), None)
        return
    if path == edits and method == "POST":
        ctype = h.headers.get("Content-Type", "")
        if "multipart/form-data" not in ctype:
            raise OpenAIError(400, "image edits take multipart/form-data"
                              " (image, prompt, model, …)")
        try:
            fields, files = openai_images.parse_multipart(ctype, _body_bytes(h, MAX_MULTIPART),
                                                          MAX_MULTIPART)
        except ValueError as exc:
            _json(h, *exc.args[0])
            return
        _openai_sync(h, service, {"fields": fields, "files": files}, edits=True)
        return
    if path == models and method == "GET":
        _json(h, 200, openai_images.list_models(service))
        return
    if path == jobs:
        if method == "POST":
            body = _body_json(h, MAX_JSON)
            openai_images.parse_generation({**body, "n": 1})   # same field rules
            body.pop("n", None)
            _json(h, 202, service.create(body, source="api"))
            return
        if method == "GET":
            _json(h, 200, service.list_jobs())
            return
    if rest[:1] == ["jobs"] and len(rest) >= 3:
        job_id, action = rest[1], rest[2]
        if not _JOB.match(job_id):
            raise OpenAIError(404, "no such job", code="job_not_found")
        if action == "events" and method == "GET":
            _sse(h, service, job_id, int(urllib.parse.parse_qs(urllib.parse.urlsplit(h.path).query)
                                         .get("after", ["0"])[0]))
            return
        if action == "image" and method == "GET":
            job = service.get(job_id)
            if not job or not job.get("output"):
                raise OpenAIError(404, "no image for this job", code="image_not_found")
            _file(h, service.store.root / job["output"])
            return
        if action == "cancel" and method == "POST":
            job = service.get(job_id)
            if job is None:
                raise OpenAIError(404, "no such job", code="job_not_found")
            _json(h, 200, service.cancel(job_id))
            return
    if len(rest) == 2 and rest[0] == "jobs" and method == "GET":
        if not _JOB.match(rest[1]):
            raise OpenAIError(404, "no such job", code="job_not_found")
        job = service.get(rest[1])
        if job is None:
            raise OpenAIError(404, "no such job", code="job_not_found")
        _json(h, 200, service.public(job))
        return
    raise OpenAIError(404, f"unknown endpoint: {path}", code="not_found")


def _openai_sync(h, service, body, edits):
    try:
        parsed = (openai_images.parse_edit(body["fields"], body["files"]) if edits
                  else openai_images.parse_generation(body))
    except ValueError as exc:
        status, payload = exc.args[0]
        _json(h, status, payload)
        return
    try:
        status, payload = openai_images.run_sync(service, parsed, source="api")
    except RequestError as exc:
        raise OpenAIError(exc.status, str(exc), code=exc.code) from None
    except WorkerFailure as exc:
        raise OpenAIError(503, str(exc), "api_error", code=exc.kind) from None
    _json(h, status, payload)


# --- HTTP helpers --------------------------------------------------------------------


def _body_bytes(h, limit: int) -> bytes:
    try:
        size = int(h.headers.get("Content-Length") or 0)
    except ValueError:
        raise RequestError("invalid Content-Length") from None
    if size <= 0:
        raise RequestError("a request body is required")
    if size > limit:
        if size <= MAX_DRAIN:      # swallow it so the client can read the 413
            remaining = size
            while remaining > 0:
                chunk = h.rfile.read(min(1 << 20, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
        else:
            h.close_connection = True
        raise RequestError(f"the request body exceeds {limit // MB} MB", 413, "too_large")
    data = h.rfile.read(size)
    if len(data) != size:
        raise RequestError("the request body was cut short")
    return data


def _body_json(h, limit: int = MAX_JSON) -> dict:
    raw = _body_bytes(h, limit)
    try:
        body = json.loads(raw)
    except ValueError:
        raise RequestError("invalid JSON") from None
    if not isinstance(body, dict):
        raise RequestError("expected a JSON object")
    return body


def _json(h, status: int, payload) -> None:
    body = json.dumps(payload).encode()
    h.send_response(status)
    h.send_header("Content-Type", "application/json")
    h.send_header("Cache-Control", "no-store")
    h.send_header("Content-Length", str(len(body)))
    h.end_headers()
    h.wfile.write(body)


def _file(h, path: Path) -> None:
    try:
        data = path.read_bytes()
    except OSError:
        raise RequestError("the file is gone", 404, "image_not_found") from None
    ctype = "image/jpeg" if path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
    h.send_response(200)
    h.send_header("Content-Type", ctype)
    h.send_header("Cache-Control", "no-store")
    h.send_header("Content-Length", str(len(data)))
    h.end_headers()
    h.wfile.write(data)


def _sse(h, service, job_id: str, after: int) -> None:
    """Progress events of one job as server-sent events: every event the
    job logs (state, progress, preview) with its sequence number, then a
    final `done` event; a comment heartbeat keeps idle connections alive."""
    h.send_response(200)
    h.send_header("Content-Type", "text/event-stream")
    h.send_header("Cache-Control", "no-cache")
    h.send_header("Connection", "close")
    h.end_headers()
    h.close_connection = True
    while True:
        events, done = service.events(job_id, after, timeout=15.0)
        if events is None:
            h.wfile.write(b"event: error\ndata: {\"error\": \"no such job\"}\n\n")
            h.wfile.flush()
            return
        for event in events:
            after = event["seq"]
            h.wfile.write(f"event: {event['event']}\ndata: {json.dumps(event)}\n\n".encode())
        if not events:
            h.wfile.write(b": keepalive\n\n")
        h.wfile.flush()
        if done and not events:
            h.wfile.write(b"event: done\ndata: {}\n\n")
            h.wfile.flush()
            return
