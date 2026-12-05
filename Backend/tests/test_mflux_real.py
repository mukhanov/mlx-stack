"""Real MFLUX inference on Apple Silicon — opt-in, never part of the normal
test run (it needs the installed runtime and a downloaded checkpoint):

    MLX_STACK_MFLUX_INTEGRATION=1 MLX_STACK_INTEGRATION_MODEL=flux2-klein-4b \\
        PYTHONPATH=Backend python -m unittest discover -s Backend/tests -p "test_mflux_real.py"

Uses the real worker (local_llm/mflux_worker.py) in the real runtime, the real
Hugging Face cache, and an isolated MLX_STACK_HOME (the runtime directory is
linked in). Covers the nine smoke tests of the design document; skipUnless
explains what is missing instead of failing.
"""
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
import uuid
from http.client import HTTPConnection
from pathlib import Path

from local_llm import hf, image_memory, image_models, imaging, proxy
from local_llm.config import Config
from local_llm.imaging import COMPLETED, ImageService
from local_llm.mflux_runtime import MfluxRuntime

OPT_IN = os.environ.get("MLX_STACK_MFLUX_INTEGRATION") == "1"
MODEL = os.environ.get("MLX_STACK_INTEGRATION_MODEL", "flux2-klein-4b")
REAL_HOME = Path("~/.mlx-stack").expanduser()
HUB = Path(os.environ.get("HF_HUB_CACHE", "~/.cache/huggingface/hub")).expanduser()
KEY = "sk-local-llm"


def _downloaded() -> bool:
    model = image_models.REGISTRY.get(MODEL)
    if model is None or not (REAL_HOME / "runtimes/mflux/venv/bin/python").exists():
        return False
    local = image_models.local_files(HUB, model)
    return any(n.endswith(".safetensors") for n in local) and bool(
        image_models.snapshot_dir(HUB, model.repos[0]))


def reason() -> str:
    if not OPT_IN:
        return "set MLX_STACK_MFLUX_INTEGRATION=1 to run real inference"
    if sys.platform != "darwin":
        return "needs Apple Silicon"
    if not (REAL_HOME / "runtimes/mflux/venv/bin/python").exists():
        return "the MFLUX runtime is not installed"
    if not _downloaded():
        return f"{MODEL} is not downloaded"
    return ""


def wait(predicate, timeout=900):
    deadline = time.time() + timeout
    while time.time() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.1)
    raise AssertionError("timed out")


def gib(n):
    return f"{n / 1024 ** 3:.1f} GiB"


@unittest.skipUnless(not reason(), reason())
class RealMfluxTests(unittest.TestCase):
    def setUp(self):
        import psutil
        self.psutil = psutil
        self.tmp = Path(tempfile.mkdtemp(prefix="mlx-mflux-real-"))
        self.home = self.tmp / "home"
        (self.home / "runtimes").mkdir(parents=True)
        (self.home / "runtimes" / "mflux").symlink_to(REAL_HOME / "runtimes" / "mflux")
        os.environ["MLX_STACK_HOME"] = str(self.home)
        os.environ["HF_HUB_CACHE"] = str(HUB)
        self.cfg = Config.from_env()
        self.before = psutil.virtual_memory().available
        self.llm = {"active": False, "reclaimable_bytes": 0, "reserve_bytes": 0}
        self.service = ImageService(self.cfg, llm_state=lambda: dict(self.llm),
                                    unload_llm=lambda: None)
        self.model = image_models.REGISTRY[MODEL]
        self.quant = int(os.environ.get("MLX_STACK_INTEGRATION_QUANT", "4"))
        self.events = []

    def tearDown(self):
        self.service.stop()
        for name in ("MLX_STACK_HOME", "HF_HUB_CACHE"):
            os.environ.pop(name, None)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def job(self, **payload):
        base = {"model": MODEL, "quantize": self.quant, "preview": True}
        base.update(payload)
        return self.service.create(base, source="integration")

    def run_job(self, timeout=900, **payload):
        job = self.job(**payload)
        result = wait(lambda: (j if (j := self.service.get(job["id"]))["state"] in
                               imaging.TERMINAL_STATES else None), timeout)
        return result

    # 1 -------------------------------------------------------------------------
    def test_1_text_to_image(self):
        available = self.psutil.virtual_memory().available
        t0 = time.time()
        job = self.run_job(prompt="A puffin standing on a cliff, photorealistic, soft light",
                           width=1024, height=1024, steps=4, seed=42)
        self.assertEqual(job["state"], COMPLETED, job.get("error"))
        self.assertEqual((job["width"], job["height"]), (1024, 1024))
        path = self.service.store.root / job["output"]
        self.assertTrue(path.is_file() and path.stat().st_size > 10_000)
        self.assertEqual(job["runtime"], "mflux 0.24.0")
        self.assertEqual(job["timing"]["steps"], 4)
        self.assertGreater(job["timing"]["steps_per_second"], 0)
        self.assertEqual(job["memory"]["estimated"], False)
        self.assertTrue(job["thumbnail"])
        kinds = [e["event"] for e in job["events"]]
        self.assertIn("progress", kinds)
        self.assertIn("preview", kinds)
        self.assertEqual([e["state"] for e in job["events"] if e["event"] == "state"][-1],
                         "completed")
        stages = {e["state"] for e in job["events"] if e["event"] == "state"}
        self.assertLessEqual({"loading_model", "generating", "decoding", "saving"}, stages)
        progress = [e for e in job["events"] if e["event"] == "progress"]
        self.assertEqual([p["step"] for p in progress], [1, 2, 3, 4])
        record = json.loads((self.service.store.meta / f"{job['id']}.json").read_text())
        self.assertEqual(record["revision"], self.model.repos[0].revision)
        self.assertEqual(record["params"]["prompt"][:6], "A puff")
        print(f"\n[1] load {job['timing']['load_seconds']}s, generation "
              f"{job['timing']['generation_seconds']}s, {job['timing']['steps_per_second']} steps/s, "
              f"peak RSS {gib(job['memory']['peak_bytes'])}, mlx peak "
              f"{gib(job['memory']['mlx_peak_bytes'])}, estimate was "
              f"{gib(job['memory']['estimated_peak_bytes'])}, total {time.time() - t0:.1f}s, "
              f"worker RSS now {gib(self.service.worker.rss())}, available "
              f"{gib(self.psutil.virtual_memory().available)} (was {gib(available)})")

    # 4 (runs after 1 in the same process: the model stays loaded) ---------------
    def test_4_second_request_reuses_the_loaded_model(self):
        first = self.run_job(prompt="a red bicycle", width=512, height=512, steps=4)
        self.assertEqual(first["state"], COMPLETED, first.get("error"))
        pid = self.service.worker.proc.pid
        t0 = time.time()
        second = self.run_job(prompt="a blue kayak on a lake", width=512, height=512, steps=4)
        self.assertEqual(second["state"], COMPLETED, second.get("error"))
        self.assertEqual(self.service.worker.proc.pid, pid)
        self.assertIsNone(second["timing"]["load_seconds"])   # no reload
        self.assertLess(time.time() - t0, 120)
        # same seed, same prompt → the same pixels: regeneration is reproducible
        again = self.run_job(prompt=first["params"]["prompt"], width=512, height=512,
                             steps=4, seed=first["params"]["seed"], preview=False)
        self.assertEqual(again["state"], COMPLETED, again.get("error"))
        self.assertEqual((self.service.store.root / again["output"]).read_bytes(),
                         (self.service.store.root / first["output"]).read_bytes())

    # 2, 3 -------------------------------------------------------------------------
    def test_2_and_3_image_to_image_and_multi_reference_edit(self):
        base = self.run_job(prompt="a lighthouse at dusk, wide shot", width=1024, height=1024)
        self.assertEqual(base["state"], COMPLETED, base.get("error"))
        # strength-based img2img is the txt2img variant with an input image;
        # without `variant` a checkpoint with an edit variant edits instead
        img2img = self.run_job(prompt="the same lighthouse at noon, bright sky",
                               images=[f"job:{base['id']}"], image_strength=0.7,
                               variant="txt2img", width=1024, height=1024)
        self.assertEqual(img2img["state"], COMPLETED, img2img.get("error"))
        self.assertEqual(img2img["variant"], "txt2img")
        other = self.run_job(prompt="a red sailboat", width=1024, height=1024)
        self.assertEqual(other["state"], COMPLETED, other.get("error"))
        edit = self.run_job(prompt="Put the red sailboat from the second image in front of"
                                   " the lighthouse from the first image",
                            images=[f"job:{base['id']}", f"job:{other['id']}"],
                            variant="edit", width=1024, height=1024)
        self.assertEqual(edit["state"], COMPLETED, edit.get("error"))
        self.assertEqual(edit["variant"], "edit")
        self.assertEqual(len(edit["params"]["image_ids"]), 2)
        self.assertGreater((self.service.store.root / edit["output"]).stat().st_size, 10_000)
        self.assertIn("processing_references",
                      [e["state"] for e in edit["events"] if e["event"] == "state"])
        # a fresh worker: the variant changed (txt2img → edit) with the same weights
        print(f"\n[2,3] img2img {img2img['timing']['generation_seconds']}s, "
              f"edit {edit['timing']['generation_seconds']}s, "
              f"load {edit['timing'].get('load_seconds')}s")

    # 5 -------------------------------------------------------------------------
    def test_5_cancel_an_active_generation(self):
        job = self.job(prompt="a detailed map of an imaginary city", width=1024, height=1024,
                       steps=60, preview=False)
        wait(lambda: (self.service.get(job["id"])["progress"]["step"] or 0) >= 2)
        pid = self.service.worker.proc.pid
        t0 = time.time()
        self.service.cancel(job["id"])
        done = wait(lambda: (j if (j := self.service.get(job["id"]))["state"] in
                             imaging.TERMINAL_STATES else None), 120)
        self.assertEqual(done["state"], "cancelled", done)
        self.assertLess(time.time() - t0, 30)          # at the next step boundary
        self.assertTrue(self.service.worker.alive())  # MFLUX's interrupt path keeps it
        self.assertEqual(self.service.worker.proc.pid, pid)
        self.assertIsNotNone(self.service.loaded)
        nxt = self.run_job(prompt="a green apple", width=512, height=512, steps=4)
        self.assertEqual(nxt["state"], COMPLETED, nxt.get("error"))
        self.assertEqual(self.service.worker.proc.pid, pid)
        print(f"\n[5] cancelled {time.time() - t0 - nxt['timing']['generation_seconds']:.1f}s"
              " after the request; model kept")

    # 6 -------------------------------------------------------------------------
    def test_6_unload_releases_the_memory(self):
        job = self.run_job(prompt="a yellow umbrella", width=512, height=512)
        self.assertEqual(job["state"], COMPLETED, job.get("error"))
        loaded_rss = self.service.worker.rss()
        self.assertGreater(loaded_rss, 2 * 1024 ** 3)
        pid = self.service.worker.proc.pid
        self.service.unload()
        self.assertFalse(self.service.worker.alive())
        self.assertIsNone(self.service.loaded)
        self.assertFalse(self.psutil.pid_exists(pid) or pid is None)
        wait(lambda: self.psutil.virtual_memory().available >= self.before - 2 * 1024 ** 3, 60)
        print(f"\n[6] worker RSS {gib(loaded_rss)} → 0; available back to "
              f"{gib(self.psutil.virtual_memory().available)} (before: {gib(self.before)})")

    # 7 -------------------------------------------------------------------------
    def test_7_next_to_a_running_text_model(self):
        """With the live stack serving a model (if one is up), the budget is
        evaluated against its real footprint and the job runs beside it."""
        import psutil
        up = {}
        for name, port in (("main", 19797), ("small", 8081)):
            with socket.socket() as s:
                s.settimeout(0.3)
                up[name] = s.connect_ex(("127.0.0.1", port)) == 0
        rss = 0
        for p in psutil.process_iter(["cmdline"]):
            try:
                cmd = " ".join(p.info["cmdline"] or [])
                if "mlx_lm.server" in cmd or "local_llm.mlxwrap" in cmd or "llama-server" in cmd:
                    rss += p.memory_info().rss
            except (psutil.Error, TypeError):
                pass
        self.llm.update(reclaimable_bytes=rss)
        spec = imaging.validate({"model": MODEL, "prompt": "x", "quantize": self.quant,
                                 "width": 512, "height": 512}, self.home, self.service.settings)
        est, decision = self.service.plan(spec)
        machine = self.service.machine()
        print(f"\n[7] text model up: {up}, its RSS {gib(rss)}, available "
              f"{gib(machine.available_bytes)}, need {gib(max(est.load_peak_bytes, est.generation_peak_bytes))}"
              f" → {'allowed' if decision.allowed else 'refused: ' + decision.reason}")
        self.assertTrue(decision.allowed, decision.reason)
        job = self.run_job(prompt="a ceramic mug on a wooden table", width=512, height=512)
        self.assertEqual(job["state"], COMPLETED, job.get("error"))
        for name, port in (("main", 19797), ("proxy", 4000)):
            if up.get(name) or name == "proxy":
                with socket.socket() as s:
                    s.settimeout(0.3)
                    self.assertEqual(s.connect_ex(("127.0.0.1", port)), 0,
                                     f"the live {name} port went down")

    # 8, 9 (through the real client proxy) ------------------------------------
    def test_8_and_9_openai_endpoints_through_the_proxy(self):
        self.cfg.api_key = KEY
        self.cfg.widget_port = self._free_port()
        self.cfg.proxy_port = self._free_port()
        self.cfg.client_timeout = 1800
        server = imaging_module_server(self.cfg, self.service)
        public = proxy.ProxyServer(self.cfg.proxy_port, {}, KEY, 1800, lambda line: None,
                                   images_port=self.cfg.widget_port)
        for s in (server, public):
            threading.Thread(target=s.serve_forever, kwargs={"poll_interval": 0.05},
                             daemon=True).start()
        try:
            body = json.dumps({"model": MODEL, "prompt": "A fox in the snow at dawn",
                               "n": 1, "size": "512x512", "steps": 4,
                               "quantize": self.quant}).encode()
            status, payload = self._call(public.server_address[1], "POST",
                                         "/v1/images/generations", body,
                                         {"Content-Type": "application/json"})
            self.assertEqual(status, 200, payload)
            import base64
            png = base64.b64decode(payload["data"][0]["b64_json"])
            self.assertTrue(png.startswith(b"\x89PNG"))
            self.server_port = server.server_address[1]
            edit = self._multipart({"model": MODEL, "prompt": "Make it a sunny afternoon",
                                    "size": "512x512", "steps": "4",
                                    "quantize": str(self.quant)},
                                   [("image", "fox.png", png)])
            status, payload = self._call(public.server_address[1], "POST", "/v1/images/edits",
                                         edit, {"Content-Type":
                                                "multipart/form-data; boundary=mlxedge"})
            self.assertEqual(status, 200, payload)
            edited = base64.b64decode(payload["data"][0]["b64_json"])
            self.assertTrue(edited.startswith(b"\x89PNG"))
            self.assertNotEqual(png, edited)
            jobs = self.service.list_jobs()["jobs"]
            self.assertEqual([j["variant"] for j in jobs], ["edit", "txt2img"])
            print(f"\n[8,9] generations and edits through the proxy: 200, "
                  f"{len(png) // 1024} KB and {len(edited) // 1024} KB")
        finally:
            public.shutdown()
            public.server_close()
            server.shutdown()
            server.server_close()

    @staticmethod
    def _free_port():
        import socket as s
        with s.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            return sock.getsockname()[1]

    @staticmethod
    def _call(port, method, path, body, headers, key=KEY):
        conn = HTTPConnection("127.0.0.1", port, timeout=1800)
        conn.request(method, path, body=body, headers={"Authorization": f"Bearer {key}",
                                                       "Content-Length": str(len(body)),
                                                       **headers})
        resp = conn.getresponse()
        data = resp.read()
        conn.close()
        return resp.status, json.loads(data)

    @staticmethod
    def _multipart(fields, files):
        out = io.BytesIO()
        for name, value in fields.items():
            out.write(f"--mlxedge\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n"
                      f"{value}\r\n".encode())
        for name, filename, data in files:
            out.write(f"--mlxedge\r\nContent-Disposition: form-data; name=\"{name}\"; "
                      f"filename=\"{filename}\"\r\n".encode())
            out.write(b"Content-Type: image/png\r\n\r\n" + data + b"\r\n")
        out.write(b"--mlxedge--\r\n")
        return out.getvalue()


def io_bytes():
    import io
    return io.BytesIO()


def imaging_module_server(cfg, service):
    """The internal image API on a real socket, with the app's trust checks."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from local_llm import images_api
    from local_llm.net import from_web_page, loopback_host

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def _trusted(self):
            return (loopback_host(self.headers, self.server.server_address[1])
                    and not from_web_page(self.headers))

        def _dispatch(self, method):
            if not self._trusted():
                self.send_error(403)
                return
            if not images_api.handle(self, service, method):
                self.send_error(404)

        def do_GET(self):
            self._dispatch("GET")

        def do_POST(self):
            self._dispatch("POST")

        def do_DELETE(self):
            self._dispatch("DELETE")

        def do_PUT(self):
            self._dispatch("PUT")

    return ThreadingHTTPServer(("127.0.0.1", cfg.widget_port), Handler)


if __name__ == "__main__":
    unittest.main()
