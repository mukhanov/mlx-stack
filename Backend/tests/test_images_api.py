"""The image API over HTTP (the app's local port) and the OpenAI-compatible
routes through the client proxy: validation, authentication, uploads, path
traversal, SSE, and backward compatibility of the chat routes."""
import base64
import io
import json
import os
import shutil
import socket
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
import urllib.error
import urllib.request
from http.client import HTTPConnection
from pathlib import Path

from local_llm import proxy, widget
from local_llm.config import Config
from local_llm.imaging import COMPLETED, QUEUED, ImageService
from test_imaging import MOCK, REPO, ServiceCase, wait_until

KEY = "sk-local-llm"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def request(port, method, path, body=None, headers=None, timeout=30):
    conn = HTTPConnection("127.0.0.1", port, timeout=timeout)
    conn.request(method, path, body=body, headers=headers or {})
    resp = conn.getresponse()
    data = resp.read()
    conn.close()
    return resp.status, dict(resp.getheaders()), data


def png_bytes(color=(10, 20, 30), size=(64, 64), mode="RGB"):
    from PIL import Image
    buf = io.BytesIO()
    Image.new(mode, size, color).save(buf, format="PNG")
    return buf.getvalue()


def multipart(fields, files):
    boundary = "----mlxstackboundary"
    out = io.BytesIO()
    for name, value in fields.items():
        out.write(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n".encode())
    for name, filename, data in files:
        out.write(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"; filename=\"{filename}\"\r\n"
                  f"Content-Type: image/png\r\n\r\n".encode() + data + b"\r\n")
    out.write(f"--{boundary}--\r\n".encode())
    return out.getvalue(), {"Content-Type": f"multipart/form-data; boundary={boundary}"}


class ApiCase(ServiceCase):
    def setUp(self):
        super().setUp()
        self.cfg.widget_port = free_port()
        self.cfg.proxy_port = free_port()
        self.cfg.api_key = KEY
        with mock.patch.object(widget.psutil, "process_iter", return_value=[]):
            self.controller = widget.StackController(self.cfg)
        self.downloads = widget.DownloadManager(self.cfg, self.controller.refresh_models)
        self.controller.downloads = self.downloads
        self.server = widget._make_server(self.cfg, self.controller, self.downloads,
                                          self.service, None)
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05},
                         daemon=True).start()
        self.port = self.cfg.widget_port
        self.access = []
        self.proxy = proxy.ProxyServer(self.cfg.proxy_port, {}, KEY, 60,
                                       self.access.append, images_port=self.port)
        threading.Thread(target=self.proxy.serve_forever, kwargs={"poll_interval": 0.05},
                         daemon=True).start()
        self.pport = self.cfg.proxy_port

    def tearDown(self):
        self.proxy.shutdown()
        self.proxy.server_close()
        self.server.shutdown()
        self.server.server_close()
        self.downloads.stop()
        self.controller.stop()
        super().tearDown()

    def api(self, method, path, body=None, headers=None):
        return request(self.port, method, path, body, headers)

    def json_api(self, method, path, payload=None, headers=None):
        body = json.dumps(payload).encode() if payload is not None else None
        headers = {"Content-Type": "application/json", **(headers or {})}
        status, _h, data = self.api(method, path, body, headers)
        return status, json.loads(data) if data else None

    def public(self, method, path, body=None, headers=None, key=KEY):
        headers = {"Authorization": f"Bearer {key}", **(headers or {})}
        status, head, data = request(self.pport, method, path, body, headers)
        try:
            payload = json.loads(data)
        except ValueError:
            payload = None
        return status, head, payload, data

    def completed(self, **payload):
        job = self.job(**payload)
        wait_until(lambda: self.state(job["id"]) == COMPLETED, what="completion")
        return self.service.get(job["id"])


class LocalApiTests(ApiCase):
    def test_catalog_and_runtime(self):
        status, catalog = self.json_api("GET", "/images/catalog")
        self.assertEqual(status, 200)
        self.assertTrue(any(r["id"] == "flux2-klein-4b" for r in catalog["models"]))
        self.assertEqual(catalog["runtime"]["status"], "installed")
        status, runtime = self.json_api("GET", "/images/runtime")
        self.assertEqual(runtime["ready"], True)
        status, _ = self.json_api("POST", "/images/runtime/remove")
        self.assertEqual(status, 202)
        self.assertFalse((self.home / "runtimes/mflux/venv").is_dir())

    def test_trust_model_applies(self):
        status, _h, _d = request(self.port, "GET", "/images/catalog",
                                 headers={"Host": "evil.example:80"})
        self.assertEqual(status, 403)
        status, _h, _d = request(self.port, "GET", "/images/catalog",
                                 headers={"Origin": "https://evil.example"})
        self.assertEqual(status, 403)

    def test_job_lifecycle_over_http_with_sse(self):
        status, job = self.json_api("POST", "/images/jobs",
                                    {"model": "flux2-klein-4b", "prompt": "a fox"})
        self.assertEqual(status, 202)
        self.assertEqual(job["state"], QUEUED)
        events = []

        def stream():
            conn = HTTPConnection("127.0.0.1", self.port, timeout=30)
            conn.request("GET", f"/images/jobs/{job['id']}/events")
            resp = conn.getresponse()
            self.assertEqual(resp.getheader("Content-Type"), "text/event-stream")
            buffer = b""
            while b"event: done" not in buffer:
                chunk = resp.read1(65536)
                if not chunk:
                    break
                buffer += chunk
            conn.close()
            events.append(buffer.decode())

        thread = threading.Thread(target=stream)
        thread.start()
        thread.join(20)
        text = events[0]
        self.assertIn("event: progress", text)
        self.assertIn('"state": "completed"', text)
        self.assertIn("event: done", text)
        status, _h, image = self.api("GET", f"/images/jobs/{job['id']}/image")
        self.assertEqual(status, 200)
        self.assertTrue(image.startswith(b"\x89PNG"))
        status, _h, thumb = self.api("GET", f"/images/jobs/{job['id']}/thumbnail")
        self.assertEqual(status, 200)
        self.assertTrue(thumb.startswith(b"\xff\xd8"))        # JPEG
        status, listing = self.json_api("GET", "/images/jobs?state=completed")
        self.assertEqual(listing["total"], 1)
        self.assertEqual(listing["jobs"][0]["url"], f"/images/jobs/{job['id']}/image")

    def test_upload_validation(self):
        headers = {"Content-Type": "image/png"}
        status, _h, data = self.api("POST", "/images/references", b"not an image", headers)
        self.assertEqual(status, 400)
        status, _h, data = self.api("POST", "/images/references", png_bytes(), headers)
        self.assertEqual(status, 201)
        ref = json.loads(data)
        self.assertEqual(ref["width"], 64)
        status, _h, data = self.api("POST", "/images/masks", png_bytes((0, 0, 0, 0), mode="RGBA"),
                                    headers)
        self.assertEqual(status, 201)
        from PIL import Image
        with Image.open(json.loads(data)["path"]) as mask:
            self.assertEqual(mask.mode, "L")
            self.assertEqual(mask.getpixel((5, 5)), 255)     # transparent → regenerate
        status, _h, data = self.api("POST", "/images/jobs", json.dumps(
            {"model": "flux2-klein-4b", "prompt": "x", "images": [ref["id"]]}).encode(),
            {"Content-Type": "application/json"})
        self.assertEqual(status, 202)

    def test_path_traversal_is_refused(self):
        for path in ("/images/jobs/../../etc/passwd/image", "/images/jobs/..%2F..%2Fetc/image",
                     "/images/references/../../../etc/passwd"):
            status, _h, _data = self.api("GET", path)
            self.assertIn(status, (400, 404), path)
        job = self.completed()
        self.service.store.resolve("../" + job["output"])     # never consults the request path

    def test_oversized_bodies_are_refused(self):
        headers = {"Content-Type": "application/json"}
        status, _h, _d = self.api("POST", "/images/jobs", b"{" + b" " * (5 * 1024 * 1024) + b"}",
                                  headers)
        self.assertEqual(status, 413)
        status, _h, _d = self.api("POST", "/images/references", b"x" * (17 * 1024 * 1024),
                                  {"Content-Type": "image/png"})
        self.assertEqual(status, 413)

    def test_settings_round_trip(self):
        status, settings = self.json_api("GET", "/images/settings")
        self.assertEqual(settings["policy"], "concurrent")
        status, settings = self.json_api("PUT", "/images/settings", {"policy": "exclusive",
                                                                     "idle_unload_seconds": 60})
        self.assertEqual(status, 200)
        self.assertEqual(settings["policy"], "exclusive")
        self.assertEqual(json.loads((self.home / "image-settings.json").read_text())["policy"],
                         "exclusive")
        status, _err = self.json_api("PUT", "/images/settings", {"policy": "yolo"})
        self.assertEqual(status, 400)
        status, _err = self.json_api("PUT", "/images/settings", {"bogus": 1})
        self.assertEqual(status, 400)

    def test_estimate(self):
        status, body = self.json_api("GET", "/images/estimate?model=flux2-klein-4b&width=1024"
                                             "&height=1024&quantize=4")
        self.assertEqual(status, 200)
        self.assertTrue(body["decision"]["allowed"])
        self.assertEqual(body["estimate"]["width"], 1024)

    def test_explicit_load_and_unload(self):
        status, body = self.json_api("POST", "/images/models/flux2-klein-4b/load",
                                     {"quantize": 8})
        self.assertEqual(status, 202)
        wait_until(lambda: self.service.loaded is not None, what="load")
        self.assertEqual(self.service.loaded["quantize"], 8)
        status, catalog = self.json_api("GET", "/images/catalog")
        row = next(r for r in catalog["models"] if r["id"] == "flux2-klein-4b")
        self.assertTrue(row["loaded"])
        status, _body = self.json_api("POST", "/images/models/unload", {})
        self.assertEqual(status, 200)
        self.assertIsNone(self.service.loaded)
        self.assertFalse(self.service.worker.alive())

    def test_chat_routes_are_untouched(self):
        status, head, data = request(self.port, "GET", "/snapshot")
        self.assertEqual(status, 200)
        snap = json.loads(data)
        self.assertIn("images", snap)
        self.assertEqual(snap["images"]["runtime"]["status"], "installed")
        self.assertEqual(snap["images"]["queue"]["completed"], 0)
        status, _h, data = self.api("POST", "/run", json.dumps({"model": "nope"}).encode(),
                                    {"Content-Type": "application/json"})
        self.assertEqual(status, 400)


class OpenAiTests(ApiCase):
    def test_generations_returns_base64_images(self):
        status, _h, body, _raw = self.public("POST", "/v1/images/generations",
                                             json.dumps({"model": "flux2-klein-4b",
                                                         "prompt": "a puffin", "n": 2,
                                                         "size": "1024x1024"}).encode(),
                                             {"Content-Type": "application/json"})
        self.assertEqual(status, 200, body)
        self.assertEqual(len(body["data"]), 2)
        for item in body["data"]:
            self.assertTrue(base64.b64decode(item["b64_json"]).startswith(b"\x89PNG"))
        self.assertIn("created", body)
        self.assertNotIn("usage", body)      # no token accounting for images

    def test_generations_by_alias_and_size(self):
        status, _h, body, _raw = self.public("POST", "/v1/images/generations",
                                             json.dumps({"model": REPO, "prompt": "x",
                                                         "size": "auto", "output_format": "jpeg",
                                                         "output_compression": 40,
                                                         "seed": 3}).encode(),
                                             {"Content-Type": "application/json"})
        self.assertEqual(status, 200, body)
        # the stand-in worker writes PNG only; the real one encodes the format
        job = self.service.list_jobs()["jobs"][0]
        self.assertTrue(job["output"].endswith(".jpg"))
        self.assertEqual((job["params"]["format"], job["params"]["jpeg_quality"]), ("jpeg", 60))
        self.assertEqual(job["params"]["seed"], 3)
        self.assertTrue(base64.b64decode(body["data"][0]["b64_json"]).startswith(b"\x89PNG"))

    def test_unsupported_openai_parameters_are_refused(self):
        for field, value in (("quality", "hd"), ("style", "vivid"), ("background", "transparent"),
                             ("moderation", "low"), ("user", "u1"), ("partial_images", 2),
                             ("stream", True), ("response_format", "url")):
            payload = {"model": "flux2-klein-4b", "prompt": "x", field: value}
            status, _h, body, _raw = self.public("POST", "/v1/images/generations",
                                                 json.dumps(payload).encode(),
                                                 {"Content-Type": "application/json"})
            with self.subTest(field=field):
                self.assertEqual(status, 400, body)
                self.assertIn(field, body["error"]["message"])
                self.assertEqual(body["error"]["type"], "invalid_request_error")
        status, _h, body, _raw = self.public("POST", "/v1/images/generations",
                                             json.dumps({"model": "flux2-klein-4b", "prompt": "x",
                                                         "n": 9}).encode(),
                                             {"Content-Type": "application/json"})
        self.assertEqual(status, 400)
        status, _h, body, _raw = self.public("POST", "/v1/images/generations",
                                             json.dumps({"model": "nope", "prompt": "x"}).encode(),
                                             {"Content-Type": "application/json"})
        self.assertEqual(status, 404)
        self.assertEqual(body["error"]["code"], "model_not_found")

    def test_model_specific_rules_apply_through_the_api(self):
        status, _h, body, _raw = self.public(
            "POST", "/v1/images/generations",
            json.dumps({"model": "z-image-turbo", "prompt": "x", "guidance": 3}).encode(),
            {"Content-Type": "application/json"})
        self.assertEqual(status, 400)
        self.assertIn("guidance-distilled", body["error"]["message"])
        status, _h, body, _raw = self.public(
            "POST", "/v1/images/generations",
            json.dumps({"model": "flux2-klein-4b", "prompt": "x", "steps": 4}).encode(),
            {"Content-Type": "application/json"})
        self.assertEqual(status, 200, body)

    def test_never_downloads_implicitly(self):
        status, _h, body, _raw = self.public(
            "POST", "/v1/images/generations",
            json.dumps({"model": "flux3-image-klein", "prompt": "x"}).encode(),
            {"Content-Type": "application/json"})
        self.assertEqual(status, 409)
        self.assertEqual(body["error"]["code"], "model_not_downloaded")

    def test_edits_with_multiple_references_and_mask(self):
        body, headers = multipart(
            {"model": "flux2-klein-4b", "prompt": "combine", "n": "1"},
            [("image", "a.png", png_bytes((200, 10, 10))), ("image", "b.png", png_bytes((10, 200, 10)))])
        status, _h, payload, _raw = self.public("POST", "/v1/images/edits", body, headers)
        self.assertEqual(status, 200, payload)
        job = self.service.list_jobs()["jobs"][0]
        self.assertEqual(job["variant"], "edit")
        self.assertEqual(len(job["params"]["image_ids"]), 2)
        body, headers = multipart({"model": "qwen-image-2.1", "prompt": "edit"},
                                  [("image", "a.png", png_bytes())])
        status, _h, payload, _raw = self.public("POST", "/v1/images/edits", body, headers)
        self.assertEqual(status, 409)            # not downloaded: never fetched by a request
        body, headers = multipart({"prompt": "edit"}, [])
        status, _h, payload, _raw = self.public("POST", "/v1/images/edits", body, headers)
        self.assertEqual(status, 400)
        status, _h, payload, _raw = self.public("POST", "/v1/images/edits", b"{}",
                                                {"Content-Type": "application/json"})
        self.assertEqual(status, 400)

    def test_jobs_api_create_status_cancel_result(self):
        status, _h, job, _raw = self.public("POST", "/v1/images/jobs",
                                            json.dumps({"model": "flux2-klein-4b",
                                                        "prompt": "async"}).encode(),
                                            {"Content-Type": "application/json"})
        self.assertEqual(status, 202)
        self.assertEqual(job["state"], QUEUED)
        job_id = job["id"]
        wait_until(lambda: self.state(job_id) == COMPLETED, what="completion")
        status, _h, shown, _raw = self.public("GET", f"/v1/images/jobs/{job_id}")
        self.assertEqual(status, 200)
        self.assertEqual(shown["state"], "completed")
        self.assertNotIn("paths", shown)
        status, head, _payload, image = self.public("GET", f"/v1/images/jobs/{job_id}/image")
        self.assertEqual(status, 200)
        self.assertEqual(head["Content-Type"], "image/png")
        self.assertTrue(image.startswith(b"\x89PNG"))
        status, _h, _p, _r = self.public("GET", "/v1/images/jobs/00000000000000000000")
        self.assertEqual(status, 404)
        status, _h, models, _raw = self.public("GET", "/v1/images/models")
        self.assertEqual(status, 200)
        self.assertEqual(models["object"], "list")
        self.assertTrue(all(set(m["capabilities"]) & {"image_generation", "image_editing",
                                                       "upscaling"}
                            for m in models["data"]))
        self.assertFalse(any(m["id"] == "local" for m in models["data"]))  # no text models

    def test_cancel_a_job_through_the_api(self):
        os.environ["MOCK_WORKER_BEHAVIOR"] = "slow"
        _status, _h, job, _raw = self.public("POST", "/v1/images/jobs",
                                             json.dumps({"model": "flux2-klein-4b",
                                                         "prompt": "slow", "steps": 30}).encode(),
                                             {"Content-Type": "application/json"})
        wait_until(lambda: self.state(job["id"]) in ("generating", "encoding_prompt"),
                   what="start")
        status, _h, body, _raw = self.public("POST", f"/v1/images/jobs/{job['id']}/cancel", b"{}",
                                             {"Content-Type": "application/json"})
        self.assertEqual(status, 200)
        wait_until(lambda: self.state(job["id"]) == "cancelled", what="cancellation")

    def test_authentication_and_host_checks(self):
        body = json.dumps({"model": "flux2-klein-4b", "prompt": "x"}).encode()
        status, _h, payload, _raw = self.public("POST", "/v1/images/generations", body,
                                                {"Content-Type": "application/json"}, key="wrong")
        self.assertEqual(status, 401)
        self.assertIn("error", payload)
        status, _h, _raw = request(self.pport, "POST", "/v1/images/generations", body,
                                   {"Authorization": f"Bearer {KEY}",
                                    "Host": "evil.example:4000",
                                    "Content-Type": "application/json"})
        self.assertEqual(status, 403)
        status, _h, _p, _raw = self.public("GET", "/v1/images/models")
        self.assertEqual(status, 200)

    def test_chat_routes_still_work(self):
        status, _h, payload, _raw = self.public("GET", "/v1/models")
        self.assertEqual(status, 200)
        self.assertEqual(payload["data"], [])            # no text model loaded
        status, _h, payload, _raw = self.public("POST", "/v1/chat/completions",
                                                json.dumps({"model": "local"}).encode(),
                                                {"Content-Type": "application/json"})
        self.assertEqual(status, 404)                    # unchanged behaviour
        status, _h, _payload, _raw = self.public("GET", "/v1/images/models")
        self.assertEqual(status, 200)
        self.assertTrue(any("/v1/images/models" in line for line in self.access))
        self.assertTrue(any("/v1/chat/completions" in line for line in self.access))


class McpTests(ApiCase):
    """The MCP server is a thin stdio bridge over the same local API."""

    def rpc(self, messages, base=None):
        from local_llm import mcp
        reader = io.StringIO("".join(json.dumps(m) + "\n" for m in messages))
        writer = io.StringIO()
        with mock.patch.object(mcp, "api_base",
                               lambda: base or f"http://127.0.0.1:{self.port}"):
            mcp.serve(reader, writer)
        return [json.loads(line) for line in writer.getvalue().splitlines()]

    def test_initialize_list_and_run_a_generation(self):
        replies = self.rpc([
            {"jsonrpc": "2.0", "id": 1, "method": "initialize"},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
             "params": {"name": "list_image_models", "arguments": {}}},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call",
             "params": {"name": "generate_image", "arguments": {
                 "model": "flux2-klein-4b", "prompt": "a puffin", "width": 512, "height": 512}}},
            {"jsonrpc": "2.0", "id": 5, "method": "tools/call",
             "params": {"name": "get_generated_image", "arguments": {"job_id": ""}}},
            {"jsonrpc": "2.0", "id": 6, "method": "tools/call",
             "params": {"name": "generate_image", "arguments": {"model": "nope", "prompt": "x"}}},
            {"jsonrpc": "2.0", "id": 7, "method": "bogus/method"},
            {"jsonrpc": "2.0", "id": 8, "method": "ping"},
        ])
        by_id = {r["id"]: r for r in replies}
        self.assertEqual(len(replies), 8)                 # the notification gets none
        init = by_id[1]["result"]
        self.assertEqual(init["protocolVersion"], "2025-06-18")
        self.assertEqual(init["serverInfo"]["name"], "mlx-stack-images")
        tools = [t["name"] for t in by_id[2]["result"]["tools"]]
        self.assertEqual(tools, ["list_image_models", "get_image_model_capabilities",
                                 "generate_image", "edit_image", "get_image_job_status",
                                 "cancel_image_job", "get_generated_image"])
        self.assertTrue(all(t["inputSchema"]["type"] == "object" for t in by_id[2]["result"]["tools"]))
        listed = json.loads(by_id[3]["result"]["content"][0]["text"])
        self.assertIn("flux2-klein-4b", [m["id"] for m in listed["models"]])
        # job_id "" was invalid: the id comes from the generation that follows
        self.assertTrue(by_id[5]["result"]["isError"])
        generated = json.loads(by_id[4]["result"]["content"][0]["text"])
        self.assertEqual(generated["state"], "completed")
        self.assertTrue(by_id[6]["result"]["isError"])
        self.assertIn("unknown image model", by_id[6]["result"]["content"][0]["text"])
        self.assertEqual(by_id[7]["error"]["code"], -32601)
        self.assertEqual(by_id[8]["result"], {})
        replies = self.rpc([
            {"jsonrpc": "2.0", "id": 9, "method": "tools/call",
             "params": {"name": "get_generated_image", "arguments": {"job_id": generated["id"]}}},
            {"jsonrpc": "2.0", "id": 10, "method": "tools/call",
             "params": {"name": "get_image_model_capabilities", "arguments": {"model": "krea-2"}}},
        ])
        block = replies[0]["result"]["content"][0]
        self.assertEqual((block["type"], block["mimeType"]), ("image", "image/png"))
        self.assertTrue(base64.b64decode(block["data"]).startswith(b"\x89PNG"))
        caps = json.loads(replies[1]["result"]["content"][0]["text"])
        self.assertIn("image_generation", caps["capabilities"])
        self.assertEqual(caps["license_name"], "Krea 2 Community License")

    def test_edit_uploads_local_images(self):
        source = self.tmp / "edit-source.png"
        source.write_bytes(png_bytes())
        self.assertTrue(source.exists())
        (self.tmp / "notes.txt").write_text("not an image")
        replies = self.rpc([
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
             "params": {"name": "edit_image", "arguments": {
                 "model": "flux2-klein-4b", "prompt": "warmer light", "image": str(source),
                 "width": 512, "height": 512}}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
             "params": {"name": "edit_image", "arguments": {
                 "model": "flux2-klein-4b", "prompt": "x", "image": str(self.tmp / "notes.txt")}}},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
             "params": {"name": "edit_image", "arguments": {"model": "flux2-klein-4b", "prompt": "x"}}},
        ])
        edited = json.loads(replies[0]["result"]["content"][0]["text"])
        self.assertEqual(edited["state"], "completed")
        job = self.service.get(edited["id"])
        self.assertEqual(job["variant"], "edit")          # FLUX.2 klein edits with references
        self.assertEqual(len(job["params"]["image_ids"]), 1)
        self.assertTrue(replies[1]["result"]["isError"])  # not an image
        self.assertTrue(replies[2]["result"]["isError"])  # no image given

    def test_unreachable_app_is_a_tool_error_not_a_crash(self):
        replies = self.rpc([{"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                             "params": {"name": "list_image_models", "arguments": {}}}],
                           base="http://127.0.0.1:1")
        self.assertTrue(replies[0]["result"]["isError"])
        self.assertIn("not reachable", replies[0]["result"]["content"][0]["text"])


if __name__ == "__main__":
    unittest.main()
