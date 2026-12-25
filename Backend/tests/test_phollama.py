"""Phollama as an engine for GGUF models: the managed binary, the choice of
engine, what the proxy is told, and what the app reads off the stack."""
import contextlib
import hashlib
import io
import json
import os
import sys
import tarfile
import tempfile
import time
import unittest
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from local_llm import cli, llamacpp, phollama, proxy, servers, widget

GB = 1024**3
MODEL = "org/model"
GGUF = "/hub/models--org--model/snapshots/rev/model-Q4_K_M.gguf"


def macos(version):
    """What platform.mac_ver() returns on a given macOS."""
    return version, ("", "", ""), "arm64"


class PhollamaDownloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="mlx-stack-phollama-test-")
        self.addCleanup(self.tmp.cleanup)
        self.home = Path(self.tmp.name)
        payload = b"#!/bin/sh\necho phollama\n"
        archive = io.BytesIO()
        with tarfile.open(fileobj=archive, mode="w:gz") as tf:
            for name, data, mode in (("Phollama", payload, 0o755),
                                     ("LICENSE", b"MIT\n", 0o644),
                                     ("._Phollama", b"\x00\x05\x16\x07AppleDouble", 0o644)):
                info = tarfile.TarInfo(name)
                info.size, info.mode = len(data), mode
                tf.addfile(info, io.BytesIO(data))
        self.payload = payload
        self.archive = archive.getvalue()
        env = patch.dict(os.environ, {"MLX_STACK_HOME": str(self.home)})
        env.start()
        self.addCleanup(env.stop)

    def response(self):
        response = io.BytesIO(self.archive)
        response.headers = {"content-length": str(len(self.archive))}
        return response

    def download(self, sha256):
        with patch.object(llamacpp, "_fetch", lambda url, timeout: self.response()), \
                patch.object(phollama, "_SHA256", sha256), \
                contextlib.redirect_stdout(io.StringIO()):
            return phollama._download()

    def test_a_verified_archive_is_extracted_under_its_version(self):
        binary = Path(self.download(hashlib.sha256(self.archive).hexdigest()))
        self.assertEqual(binary, self.home / "phollama" / phollama.VERSION / "Phollama")
        self.assertEqual(binary.read_bytes(), self.payload)
        self.assertEqual(binary.stat().st_mode & 0o111, 0o111)
        self.assertEqual((binary.parent / "LICENSE").read_bytes(), b"MIT\n")
        self.assertFalse((binary.parent / "._Phollama").exists())    # macOS side file
        self.assertEqual(list(binary.parent.parent.glob("*.tar.gz")), [])

    def test_a_checksum_mismatch_is_not_extracted(self):
        with self.assertRaisesRegex(SystemExit, "sha256 mismatch"):
            self.download("0" * 64)
        self.assertFalse((self.home / "phollama" / phollama.VERSION).exists())
        self.assertEqual(list((self.home / "phollama").glob("*.tar.gz")), [])

    def test_the_installed_release_is_reused_and_an_override_must_be_a_file(self):
        installed = self.home / "phollama" / phollama.VERSION / "Phollama"
        installed.parent.mkdir(parents=True)
        installed.write_bytes(self.payload)
        with patch.object(phollama, "_download", side_effect=AssertionError("no download needed")):
            self.assertEqual(phollama.ensure_binary(""), str(installed))
        self.assertEqual(phollama.ensure_binary(str(installed)), str(installed))
        with self.assertRaisesRegex(SystemExit, "OLLMLX_PHOLLAMA=.+ — not a file"):
            phollama.ensure_binary("/nonexistent/Phollama")


class EngineGateTests(unittest.TestCase):
    def test_the_managed_release_needs_macos_27_and_an_override_needs_nothing(self):
        with patch.object(phollama.platform, "mac_ver", lambda: macos("27.3")):
            self.assertIsNone(phollama.unavailable())
        with patch.object(phollama.platform, "mac_ver", lambda: macos("26.1")):
            reason = phollama.unavailable()
            self.assertIsNone(phollama.unavailable("/opt/homebrew/bin/Phollama"))
        self.assertIn("macOS 27 or later", reason)
        self.assertIn("26.1", reason)
        self.assertIn("OLLMLX_PHOLLAMA", reason)

    def test_the_server_is_asked_for_its_model_list_with_the_key(self):
        listing = io.BytesIO(json.dumps({"data": [{"id": "Transformers Release"}]}).encode())
        with patch.object(phollama.urllib.request, "urlopen", return_value=listing) as asked:
            self.assertEqual(phollama.served_model(19797, "sk-local-llm"),
                             "Transformers Release")
        request = asked.call_args.args[0]
        self.assertEqual(request.full_url, "http://127.0.0.1:19797/v1/models")
        self.assertEqual(request.get_header("Authorization"), "Bearer sk-local-llm")

    def test_nothing_listed_or_a_refusal_reads_as_no_model(self):
        refused = urllib.error.HTTPError("u", 401, "unauthorized", {}, None)
        with patch.object(phollama.urllib.request, "urlopen", side_effect=refused):
            self.assertEqual(phollama.served_model(19797, "wrong-key"), "")
        for body in (b'{"data": []}', b'{"data": [{"id": 7}]}', b"not json", b"[]"):
            with self.subTest(body=body):
                answer = io.BytesIO(body)
                with patch.object(phollama.urllib.request, "urlopen", return_value=answer):
                    self.assertEqual(phollama.served_model(19797, "k"), "")


class EngineChoiceTests(unittest.TestCase):
    cfg = staticmethod(lambda engine: SimpleNamespace(gguf_engine=engine, phollama=""))

    def test_gguf_weights_run_on_the_engine_the_model_was_given(self):
        with patch.object(phollama, "unavailable", return_value=None) as gate:
            self.assertEqual(cli._gguf_engine(self.cfg("phollama"), MODEL, True, False),
                             "phollama")
            self.assertEqual(cli._gguf_engine(self.cfg("llama.cpp"), MODEL, True, False),
                             "llama.cpp")
            self.assertEqual(cli._gguf_engine(self.cfg("phollama"), MODEL, False, False),
                             "llama.cpp")     # MLX weights: the setting is not even read
        gate.assert_called_once_with("")

    def test_an_engine_nobody_knows_is_refused(self):
        with self.assertRaisesRegex(SystemExit, "OLLMLX_GGUF_ENGINE=vllm — expected"
                                                " llama.cpp or phollama"):
            cli._gguf_engine(self.cfg("vllm"), MODEL, True, False)

    def test_a_lora_alias_is_served_by_llamacpp_and_says_why(self):
        with patch.object(cli.ui, "warn") as warn:
            engine = cli._gguf_engine(self.cfg("phollama"), MODEL, True, True)
        self.assertEqual(engine, "llama.cpp")
        self.assertIn("cannot apply LoRA adapters", warn.call_args.args[0])

    def test_an_engine_this_mac_cannot_run_stops_the_boot_before_anything_starts(self):
        reason = "Phollama v0.13.0 needs macOS 27 or later; this Mac runs 26.1."
        with patch.object(phollama, "unavailable", return_value=reason):
            with self.assertRaises(SystemExit) as caught:
                cli._gguf_engine(self.cfg("phollama"), MODEL, True, False)
        self.assertEqual(caught.exception.code, f"   {reason}")


class ProxyAttachmentTests(unittest.TestCase):
    def test_the_proxy_learns_the_key_the_name_and_the_launch_defaults(self):
        cfg = SimpleNamespace(mlx_port=19797, api_key="sk-local-llm", temperature=0.0,
                              top_p=1.0, top_k=0, min_p=0.0, max_tokens=32768)
        server = proxy.ProxyServer(
            0, proxy.build_routes(MODEL, 19797, "org/small", 8081), "sk-local-llm", 5,
            lambda line: None)
        self.addCleanup(server.server_close)
        self.assertEqual((server.upstream_keys, server.chat_defaults), ({}, {}))
        with patch.object(servers, "_proxy", server):
            servers.attach_phollama(cfg, "Transformers Release")
            servers.attach_phollama(cfg, "Transformers Release")   # a watchdog restart
        served = (19797, "Transformers Release")
        self.assertEqual(server.routes, {MODEL: served, "local": served,
                                         "small": (8081, "org/small"),
                                         "org/small": (8081, "org/small")})
        self.assertEqual(server.upstream_keys, {19797: "sk-local-llm"})
        self.assertEqual(server.chat_defaults[19797],
                         {"temperature": 0.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0,
                          "max_tokens": 32768})

    def test_without_a_running_proxy_there_is_nothing_to_tell(self):
        servers.attach_phollama(SimpleNamespace(), "name")     # must not raise


class PhollamaBootTests(unittest.TestCase):
    """The whole boot with every server swapped for stubs: GGUF weights start
    the engine their launch settings name, and the record the window reads
    names the backend that loads."""

    def boot(self, engine):
        home = Path(tempfile.mkdtemp(prefix="mlx-stack-phollama-test-"))
        self.addCleanup(os.system, f"rm -rf {home}")
        weights = home / "model-Q4_K_M.gguf"
        weights.write_bytes(b"GGUF")
        cfg = SimpleNamespace(home=home, hf_hub=home / "hub", hf_token=None,
                              mlx_port=19797, mlx_small_port=8081, proxy_port=4000,
                              prompt_cache_bytes=0, max_ctx=8192, kv_bits=0,
                              small_model="org/small", claude_cfg="claude.json",
                              api_key="sk-local-llm", gguf_engine=engine, phollama="")
        started = []

        class Recorder(cli.LaunchProgress):
            def stage(self, name, **fields):
                started.append((name, fields))
                super().stage(name, **fields)

        def start_phollama(_cfg, gguf_path, max_input, **fields):
            started.append(("start_phollama", str(gguf_path), max_input, fields))
            return "phollama", "Transformers Release"

        def start_llama(_cfg, gguf_path, *_args, **_kwargs):
            started.append(("start_llama", str(gguf_path)))
            return "llama"

        nothing = lambda *_, **__: None   # noqa: E731
        stubs = [
            patch.object(phollama, "unavailable", return_value=None),   # whatever this Mac runs
            patch.object(cli, "_gguf_prepare", lambda *_a, **_k: weights),
            patch.object(cli.servers, "stop_stale", nothing),
            patch.object(cli.servers, "start_proxy", nothing),
            patch.object(cli.servers, "start_phollama", start_phollama),
            patch.object(cli.servers, "start_llama", start_llama),
            patch.object(cli.servers, "start_mlx", lambda *_a, **_k: "mlx"),
            patch.object(cli.servers, "start_mlx_small", lambda *_a, **_k: "small"),
            patch.object(cli.servers, "warmup", nothing),
            patch.object(cli.servers, "supervise", nothing),
            patch.object(cli.clients, "write_client_configs", nothing),
            patch.object(cli.hf, "is_cached", lambda *_: True),
            patch.object(cli.hf, "model_disk_bytes", lambda *_: 4 * GB),
            patch.object(cli.hf, "safe_context", lambda *_a, **_k: 8192),
            patch.object(cli.hf, "model_ctx", lambda *_: 8192),
            patch.object(cli.psutil, "virtual_memory",
                         lambda: SimpleNamespace(available=100 * GB)),
            patch.object(cli.sys.stdin, "isatty", return_value=False),
            patch.dict(os.environ, {cli.clients.CONFIG_CONSENT_ENV: "1"}),
        ]
        with contextlib.ExitStack() as stack:
            for stub in stubs:
                stack.enter_context(stub)
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            booted = cli._boot(cfg, MODEL, None, Recorder(cfg, MODEL))
        self.assertTrue(booted)
        self.assertFalse((home / "launch.json").exists())     # the stack serves
        return home, started

    def test_gguf_weights_with_the_phollama_setting_start_phollama(self):
        home, started = self.boot("phollama")
        self.assertEqual(started, [
            ("prepare", {}),
            ("weights", {"backend": "phollama"}),
            ("start_phollama", str(home / "model-Q4_K_M.gguf"), 8192, {"disk": False}),
            ("helper", {}),
            ("warmup", {}),
        ])

    def test_gguf_weights_stay_on_llamacpp_unless_the_model_says_otherwise(self):
        home, started = self.boot("llama.cpp")
        self.assertEqual(started, [
            ("prepare", {}),
            ("weights", {"backend": "llama"}),
            ("start_llama", str(home / "model-Q4_K_M.gguf")),
            ("helper", {}),
            ("warmup", {}),
        ])


class WindowReadsTests(unittest.TestCase):
    """What the app reads off a Phollama stack: the backend, the model, the load."""

    def setUp(self):
        self.home = Path(tempfile.mkdtemp(prefix="mlx-stack-phollama-test-"))
        self.addCleanup(os.system, f"rm -rf {self.home}")
        env = patch.dict(os.environ, {"MLX_STACK_HOME": str(self.home)})
        env.start()
        self.addCleanup(env.stop)
        self.cfg = SimpleNamespace(home=self.home, hf_hub=self.home / "hub")

    def test_the_backend_is_the_one_the_last_stack_start_named(self):
        log = self.home / "logs" / "app.log"
        self.assertEqual(widget._backend(), "mlx")           # nothing ever started
        log.parent.mkdir(parents=True, exist_ok=True)     # the first read already created it
        log.write_text(
            "2026-12-20 17:40:00 INFO stack start: model=org/a backend=llama mlx=:19797\n"
            "2026-12-20 17:50:00 INFO stack start: model=org/b backend=phollama mlx=:19797\n")
        self.assertEqual(widget._backend(), "phollama")
        self.assertEqual(widget._main_log("phollama"), servers.PHOLLAMA_LOG)
        self.assertEqual(widget._main_log("llama"), servers.LLAMA_LOG)
        self.assertEqual(widget._main_log("mlx"), servers.MLX_LOG)
        log.write_text("2026-12-20 18:00:00 INFO stack start: model=org/c backend=mlx\n")
        self.assertEqual(widget._backend(), "mlx")

    def test_the_model_is_the_repository_of_the_weights_on_the_command_line(self):
        def serving(*args):
            return [("Phollama", SimpleNamespace(cmdline=lambda: [
                "/Users/x/.mlx-stack/phollama/v0.13.0/Phollama", *args]))]
        self.assertEqual(widget._loaded_model(
            serving("serve", GGUF, "--port", "19797"), True, 19797), "org/model")
        # weights outside the HF cache are nobody's model
        self.assertIsNone(widget._loaded_model(
            serving("serve", "/tmp/loose.gguf"), False, 19797))

    def test_a_phollama_load_shows_no_percentage(self):
        path = self.home / "launch.json"
        record = {"model": MODEL, "pid": os.getpid(), "started": time.time(),
                  "stage": "weights", "backend": "phollama"}
        controller = SimpleNamespace(
            cmdline=lambda: f"{sys.executable} -m local_llm serve {MODEL}".split())
        with patch.object(widget.hf, "model_disk_bytes", return_value=10 * GB), \
                patch.object(widget.psutil, "Process", lambda _pid: controller):
            path.write_text(json.dumps(record))
            load = widget._launch_in_progress(self.cfg, 6 * GB)
            self.assertEqual((load["stage"], load["model"]), ("weights", MODEL))
            self.assertIsNone(load["fraction"])
            record.pop("backend")     # every other server's resident size is its weights
            path.write_text(json.dumps(record))
            self.assertAlmostEqual(widget._launch_in_progress(self.cfg, 6 * GB)["fraction"],
                                   0.55)

    def test_the_form_hears_whether_phollama_may_serve_a_model(self):
        self.cfg.phollama = ""
        gguf_files = lambda hub, model: [("m.gguf", 1)] if model == "org/weights" else []   # noqa: E731
        with patch.object(widget.hf, "local_gguf_files", gguf_files), \
                patch.object(widget.phollama, "unavailable", return_value=None):
            self.assertIsNone(widget._phollama_option(self.cfg, "org/mlx"))
            self.assertEqual(widget._phollama_option(self.cfg, "org/gguf-repo"),
                             {"available": True, "reason": None, "version": phollama.VERSION})
            self.assertEqual(widget._phollama_option(self.cfg, "org/weights")["available"], True)
            lora = next(iter(widget.models.GGUF_LORAS))
            self.assertEqual(widget._phollama_option(self.cfg, lora),
                             {"available": False,
                              "reason": "Phollama cannot apply LoRA adapters",
                              "version": phollama.VERSION})
        reason = "Phollama v0.13.0 needs macOS 27 or later; this Mac runs 26.1."
        with patch.object(widget.phollama, "unavailable", return_value=reason):
            self.assertEqual(widget._phollama_option(self.cfg, "org/gguf-repo"),
                             {"available": False, "reason": reason,
                              "version": phollama.VERSION})


if __name__ == "__main__":
    unittest.main()
