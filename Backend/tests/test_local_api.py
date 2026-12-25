"""The app's local API: bound to loopback, and closed to web pages."""
import json
import os
import shutil
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ["MLX_STACK_HOME"] = tempfile.mkdtemp(
    prefix="mlx-stack-api-test-")   # before the backend resolves its paths

from local_llm import widget  # noqa: E402
from local_llm.config import Config  # noqa: E402
from local_llm.net import HOST  # noqa: E402

GB = 1024**3
REFUSED = "the local API only answers programs on this machine"
SNAPSHOT_KEYS = {
    "model", "small_model", "launch_error", "backend", "uptime_seconds",
    "max_input", "config_home", "available_models", "can_switch", "ports",
    "cpu", "memory", "swap", "processes", "process_summary", "top_eaters",
    "main", "small", "clients", "config_backup", "logs",
}
SETTINGS_KEYS = {
    "settings", "defaults", "kv_bytes_per_token", "effective_ctx", "model_ctx",
    "available_bytes", "reclaimable_bytes", "is_loaded", "budget_available_bytes",
    "weights_bytes", "cache_limit_bytes", "config_preview", "disk",
}


class LocalAPITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(shutil.rmtree, os.environ["MLX_STACK_HOME"], True)
        cls.cfg = Config.from_env()
        cls.cfg.widget_port = 0                 # any free port
        # ports nothing of this machine's own stack listens on
        cls.cfg.mlx_port, cls.cfg.mlx_small_port = 29797, 28081
        cls.cfg.proxy_port = 24000
        # never look at this machine's processes: a stack the app is serving
        # must not be adopted (and so become stoppable) by a test run
        with patch.object(widget.psutil, "process_iter", return_value=[]):
            cls.controller = widget.StackController(cls.cfg)
        downloads = widget.DownloadManager(cls.cfg, cls.controller.refresh_models)
        cls.controller.downloads = downloads
        cls.server = widget._make_server(cls.cfg, cls.controller, downloads)
        cls.port = cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.addClassCleanup(cls.server.server_close)
        cls.addClassCleanup(cls.server.shutdown)

    def call(self, method, path, payload=None, headers=None):
        head = {"Content-Type": "application/json", **(headers or {})}
        body = json.dumps(payload).encode() if payload is not None else None
        conn = HTTPConnection(HOST, self.port, timeout=10)
        conn.request(method, path, body=body, headers=head)
        resp = conn.getresponse()
        data = resp.read()
        conn.close()
        try:
            return resp.status, json.loads(data)
        except ValueError:
            return resp.status, data

    def test_the_api_binds_loopback_only(self):
        self.assertEqual(HOST, "127.0.0.1")
        self.assertEqual(self.server.server_address[0], HOST)

    def test_the_app_gets_a_complete_snapshot(self):
        status, snapshot = self.call("GET", "/snapshot")
        self.assertEqual(status, 200)
        self.assertTrue(SNAPSHOT_KEYS <= set(snapshot), SNAPSHOT_KEYS - set(snapshot))
        self.assertEqual(snapshot["model"], "no model loaded")
        self.assertEqual(snapshot["ports"]["main"]["up"], False)
        self.assertEqual(snapshot["config_home"], str(self.cfg.home))
        self.assertGreater(snapshot["memory"]["total"], 0)
        self.assertGreater(len(snapshot["cpu"]["cores"]), 0)
        self.assertEqual({c["name"] for c in snapshot["clients"]},
                         {"pi", "omp", "opencode", "claude", "dsh"})

    def test_localhost_is_as_good_a_name_for_this_machine(self):
        status, _ = self.call("GET", "/snapshot",
                              headers={"Host": f"localhost:{self.port}"})
        self.assertEqual(status, 200)

    def test_a_page_reaching_the_port_by_dns_rebinding_is_refused(self):
        # the page's own site in Host: it could read the answers otherwise
        status, body = self.call("GET", "/snapshot",
                                 headers={"Host": f"evil.example:{self.port}"})
        self.assertEqual(status, 403)
        self.assertEqual(body, {"error": REFUSED})
        status, body = self.call("POST", "/stop", {"model": "org/model"},
                                 headers={"Host": f"evil.example:{self.port}"})
        self.assertEqual(status, 403)

    def test_a_cross_site_request_from_a_browser_is_refused(self):
        # browsers always name the page in Origin; URLSession never does
        page = {"Origin": "https://evil.example"}
        status, body = self.call("GET", "/snapshot", headers=page)
        self.assertEqual(status, 403)
        self.assertEqual(body, {"error": REFUSED})
        for path in ("/run", "/delete", "/download", "/stop"):
            with self.subTest(path=path):
                status, _ = self.call("POST", path, {"model": "org/model"},
                                      headers=page)
                self.assertEqual(status, 403)
        # and nothing was acted on
        self.assertIsNone(self.controller.proc)
        self.assertEqual(self.controller.downloads.all_progress(), {})

    def test_settings_are_per_model(self):
        status, body = self.call("GET", "/settings")
        self.assertEqual((status, body), (400, {"error": "expected a model name"}))
        status, body = self.call("GET", "/settings?model=org/model")
        self.assertEqual(status, 200)
        self.assertTrue(SETTINGS_KEYS <= set(body), SETTINGS_KEYS - set(body))
        self.assertEqual(body["is_loaded"], False)
        self.assertEqual(set(body["settings"]), set(body["defaults"]))
        self.assertEqual(body["reclaimable_bytes"], 0)

    def test_a_disk_model_is_queued_by_its_quantization_alone(self):
        # what the worker is started with is DownloadTests' business; here
        # nothing is started, so no thread of this job outlives the test
        shards = ["UD-IQ2_XXS/m-00001-of-00002.gguf", "UD-IQ2_XXS/m-00002-of-00002.gguf"]
        with patch.dict(widget.models.DISK_MODELS, {"org/model": "UD-IQ2_XXS"}), \
                patch.object(widget.hf, "disk_plan", return_value=(shards, 92 * GB)), \
                patch.object(widget.hf, "is_cached", return_value=False), \
                patch.object(widget.hf, "missing_files", return_value=shards), \
                patch.object(widget.shutil, "disk_usage",
                             lambda _path: SimpleNamespace(free=500 * GB)), \
                patch.object(widget.DownloadManager, "_spawn", lambda _manager, _model: None):
            self.addCleanup(self.controller.downloads.jobs.pop, "org/model", None)
            status, body = self.call("POST", "/download", {"model": "org/model"})
        self.assertEqual((status, body), (202, {"downloading": "org/model"}))
        job = self.controller.downloads.jobs["org/model"]
        self.assertEqual((job["patterns"], job["total"]), (shards, 92 * GB))

    def test_a_disk_model_the_disk_cannot_hold_is_refused_with_both_sizes(self):
        with patch.dict(widget.models.DISK_MODELS, {"org/model": "UD-IQ2_XXS"}), \
                patch.object(widget.hf, "disk_plan", return_value=(["a.gguf"], 280 * GB)), \
                patch.object(widget.hf, "is_cached", return_value=False), \
                patch.object(widget.shutil, "disk_usage",
                             lambda _path: SimpleNamespace(free=100 * GB)), \
                patch.object(widget.subprocess, "Popen",
                             side_effect=AssertionError("a refused download started a worker")):
            status, body = self.call("POST", "/download", {"model": "org/model"})
        self.assertEqual(status, 507)
        self.assertIn("free disk", body["error"])
        self.assertEqual(self.controller.downloads.all_progress(), {})

    def test_the_launch_form_of_a_disk_model_counts_what_sits_in_memory(self):
        with patch.dict(widget.models.DISK_MODELS, {"org/model": "UD-IQ2_XXS"}), \
                patch.object(widget.hf, "model_disk_bytes", return_value=280 * GB), \
                patch.object(widget.hf, "resident_bytes", return_value=24 * GB), \
                patch.object(widget.phollama, "moe_cache_mib", return_value=16384):
            status, body = self.call("GET", "/settings?model=org/model")
        self.assertEqual(status, 200)
        self.assertEqual(body["weights_bytes"], 24 * GB)      # not the 280 GiB file
        self.assertEqual(body["disk"], {"quant": "UD-IQ2_XXS", "weights_bytes": 280 * GB,
                                        "resident_bytes": 24 * GB, "cache_mib": 16384})

    def test_launch_settings_are_checked_before_they_are_saved(self):
        full = {"max_ctx": 110_000, "prompt_cache_bytes": 16 * 1024**3, "kv_bits": 0,
                "kv_group_size": 64, "load_timeout": 900, "client_timeout": 1800,
                "temperature": 0.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0,
                "max_tokens": 32768, "gguf_engine": "llama.cpp"}
        model = {"model": "org/model", **full}
        cases = [
            ({"model": "org/model"}, "expected all model launch settings"),
            ({"temperature": 0.5}, "expected a model name"),
            ({**model, "temperature": 2}, "temperature must be between 0 and 1"),
            ({**model, "kv_bits": 7}, "KV bits must be 0, 4 or 8"),
            ({**model, "max_ctx": 1024}, "context must be between 4K and 262K tokens"),
            ({**model, "gguf_engine": "vllm"}, "engine must be llama.cpp or phollama"),
        ]
        for payload, message in cases:
            with self.subTest(payload=payload):
                status, body = self.call("POST", "/settings", payload)
                self.assertEqual((status, body), (400, {"error": message}))
        self.assertFalse((self.cfg.home / "model-settings.json").exists())

    def test_run_requires_explicit_config_consent(self):
        previous = self.controller.models
        self.controller.models = ["org/model"]
        try:
            status, body = self.call("POST", "/run", {"model": "org/model"})
        finally:
            self.controller.models = previous
        self.assertEqual(status, 409)
        self.assertIn("approve agent configuration", body["error"])
        self.assertIsNone(self.controller.proc)

    def test_rollback_without_a_backup_is_an_error(self):
        status, body = self.call("POST", "/rollback", {})
        self.assertEqual(status, 409)
        self.assertEqual(body["error"], "no agent configuration backups")

    def test_favorite_route(self):
        status, body = self.call("POST", "/favorite", {"model": "org/a", "favorite": True})
        self.assertEqual((status, body), (200, {"favorites": ["org/a"]}))
        saved = json.loads((Path(os.environ["MLX_STACK_HOME"]) / "favorites.json").read_text())
        self.assertEqual(saved, {"models": ["org/a"]})
        status, body = self.call("POST", "/favorite", {"model": "org/a", "favorite": False})
        self.assertEqual((status, body), (200, {"favorites": []}))

    def test_account_login_validates_persists_and_logs_out(self):
        import urllib.error
        home = Path(os.environ["MLX_STACK_HOME"])
        with patch.dict(os.environ) as env:
            env.pop("HF_TOKEN", None)
            env.pop("HUGGINGFACE_HUB_TOKEN", None)
            status, body = self.call("GET", "/account")
            self.assertEqual((status, body["signed_in"]), (200, False))
            # a rejected token is never written to disk
            with patch.object(widget.hf, "whoami",
                              side_effect=urllib.error.HTTPError("u", 401, "m", {}, None)):
                status, _body = self.call("POST", "/account/login", {"token": "bad"})
                self.assertEqual(status, 401)
            self.assertFalse((home / "hf-token").exists())
            with patch.object(widget.hf, "whoami",
                              return_value={"name": "tester", "type": "user"}):
                status, body = self.call("POST", "/account/login", {"token": "good"})
                self.assertEqual((status, body), (200, {"signed_in": True, "name": "tester"}))
                status, body = self.call("GET", "/account")
                self.assertEqual((body["signed_in"], body["name"]), (True, "tester"))
            token_file = home / "hf-token"
            self.assertEqual(token_file.read_text().strip(), "good")
            self.assertEqual(token_file.stat().st_mode & 0o777, 0o600)
            status, body = self.call("POST", "/account/logout", {})
            self.assertEqual(body["signed_in"], False)
            self.assertFalse(token_file.exists())

    def test_the_catalog_answers_with_annotated_rows(self):
        with patch.dict(os.environ) as env:
            env.pop("HF_TOKEN", None)
            env.pop("HUGGINGFACE_HUB_TOKEN", None)
            status, body = self.call(
                "GET", "/models?local_only=1&query=&format=mlx&scope=community&sort=fit")
            self.assertEqual(status, 200)
            for key in ("ram_gb", "downloaded", "models", "images", "recommended"):
                self.assertIn(key, body)
            with patch.object(widget.hf, "scan_installed",
                              return_value=[("org/a", "1 GB", False)]), \
                    patch.object(widget.hf, "model_disk_bytes", return_value=1024):
                status, body = self.call(
                    "GET", "/models?local_only=1&query=&format=mlx&scope=community&sort=fit")
            self.assertEqual(status, 200)
            row = body["downloaded"][0]
            self.assertEqual(row["id"], "org/a")
            self.assertIsNone(row["liked"])          # no token: unknown, not an error
            self.assertFalse(row["favorite"])
            self.assertIsNone(row["measured_tps"])
            self.assertIn("released_at", row)
            self.assertIn("downloaded_at", row)

    def test_likes_refresh_route(self):
        status, body = self.call("POST", "/account/likes/refresh", {})
        self.assertEqual((status, body), (200, {"refreshed": True}))

    def test_stop_external_route(self):
        with patch.object(widget.servers, "stop_external", return_value=2) as stop:
            status, body = self.call("POST", "/stop-external", {})
            self.assertEqual((status, body), (200, {"stopped": 2}))
        stop.assert_called_once()

    def test_stop_unloads_instead_of_starting_a_download(self):
        # /stop once fell through to downloads.start(): the model kept
        # running and the answer was {"downloaded": …}.
        status, body = self.call("POST", "/stop", {"model": "org/a"})
        self.assertEqual((status, body), (200, {"stopped": True}))

    def test_malformed_requests_are_rejected(self):
        conn = HTTPConnection(HOST, self.port, timeout=10)
        conn.request("POST", "/run", body=b"[1, 2, 3]",
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        status, body = resp.status, json.loads(resp.read())
        conn.close()
        self.assertEqual((status, body), (400, {"error": "invalid JSON"}))
        self.assertEqual(self.call("GET", "/nowhere")[0], 404)
        self.assertEqual(self.call("POST", "/nowhere", {"model": "m"})[0], 404)


if __name__ == "__main__":
    unittest.main()
