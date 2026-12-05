"""Runtime capability model, revision-aware downloads and the MFLUX runtime
installer's state machine — without network or uv."""
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from local_llm import hf, image_models, mflux_runtime, runtimes
from local_llm.config import Config


class RuntimeCapabilityTests(unittest.TestCase):
    def test_runtimes_declare_what_they_can_serve(self):
        self.assertTrue(runtimes.RUNTIMES["mflux"].supports("image_generation", "upscaling"))
        self.assertFalse(runtimes.RUNTIMES["mflux"].supports("text_generation"))
        self.assertTrue(runtimes.RUNTIMES["mlx-lm"].supports("text_generation", "vision_understanding"))
        self.assertFalse(runtimes.RUNTIMES["llama.cpp"].supports("image_generation"))

    def test_capabilities_are_the_intersection_in_display_order(self):
        claimed = ["lora", "text_generation", "image_generation", "upscaling"]
        self.assertEqual(runtimes.capabilities("mflux", claimed),
                         ["image_generation", "upscaling", "lora"])
        self.assertEqual(runtimes.capabilities("mlx-lm", claimed), ["text_generation"])
        self.assertEqual(runtimes.capabilities("unknown-runtime", claimed), [])
        self.assertEqual(runtimes.modality("mflux"), "image")
        self.assertEqual(runtimes.modality("mlx-lm"), "text")
        self.assertTrue(runtimes.is_image(["upscaling"]))
        self.assertFalse(runtimes.is_image(["text_generation", "lora"]))

    def test_only_capabilities_a_runtime_serves_are_declared(self):
        # nothing declares what no runtime provides: every named capability
        # is served by at least one runtime
        served = set().union(*(r.capabilities for r in runtimes.RUNTIMES.values()))
        self.assertEqual(served, set(runtimes.MODEL_CAPABILITIES))


class ImageRepoTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="mlx-hub-test-"))
        self.hub = self.tmp / "hub"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def snap(self, repo, revision, files):
        d = hf.model_dir(self.hub, repo) / "snapshots" / revision
        for name in files:
            (d / name).parent.mkdir(parents=True, exist_ok=True)
            (d / name).write_bytes(b"x" * 16)
        return d

    def test_diffusion_repositories_are_not_llms(self):
        self.snap("black-forest-labs/FLUX.2-klein-4B", "e7b7",
                  ["transformer/config.json", "text_encoder/config.json", "vae/config.json"])
        self.snap("krea/Krea-2-Turbo", "98e0", ["turbo.safetensors", "text_encoder/config.json", "vae/config.json"])
        self.snap("black-forest-labs/FLUX.1-dev", "3de6", ["model_index.json"])
        self.snap("mlx-community/Qwen3-8B-4bit", "abc", ["model.safetensors", "tokenizer.json", "config.json"])
        for repo in ("black-forest-labs/FLUX.2-klein-4B", "krea/Krea-2-Turbo", "black-forest-labs/FLUX.1-dev"):
            self.assertTrue(hf.is_image_repo(self.hub, repo), repo)
        self.assertFalse(hf.is_image_repo(self.hub, "mlx-community/Qwen3-8B-4bit"))
        # Krea 2 keeps weights at the root: without the layout test it would
        # have passed for an MLX LLM
        self.assertEqual([rid for rid, _s, _d in hf.scan_installed(self.hub)],
                         ["mlx-community/Qwen3-8B-4bit"])

    def test_snapshot_dir_prefers_the_pinned_revision(self):
        old = self.snap("org/repo", "aaaa", ["a.safetensors"])
        new = self.snap("org/repo", "bbbb", ["a.safetensors"])
        self.assertEqual(image_models.snapshot_dir(self.hub, image_models.Repo("org/repo", "aaaa", ())), old)
        pinned_missing = image_models.snapshot_dir(self.hub, image_models.Repo("org/repo", "ffff", ()))
        self.assertIsNone(pinned_missing)
        newest = image_models.snapshot_dir(self.hub, image_models.Repo("org/repo", None, ()))
        os.utime(new, (2_000_000_000, 2_000_000_000))
        newest = image_models.snapshot_dir(self.hub, image_models.Repo("org/repo", None, ()))
        self.assertEqual(newest, new)

    def test_download_passes_revision_and_patterns_everywhere(self):
        repo = image_models.REGISTRY["flux2-klein-4b"].repos[0]
        listing = {"siblings": [{"rfilename": "transformer/diffusion_pytorch_model.safetensors",
                                 "size": 7_750_000_000,
                                 "lfs": {"sha256": "a" * 64}},
                                {"rfilename": "tokenizer/tokenizer.json", "size": 2_000_000},
                                {"rfilename": "README.md", "size": 10}]}
        fake_hub = mock.Mock()
        calls = []

        def fake_ranged(repo_id, name, size, sha, token, hf_hub, revision=None):
            calls.append(("ranged", repo_id, name, revision))
            blobs = hf.model_dir(hf_hub, repo_id) / "blobs"
            blobs.mkdir(parents=True, exist_ok=True)
            (blobs / sha).write_bytes(b"x")
            link_dir = hf.model_dir(hf_hub, repo_id) / "snapshots" / revision / "transformer"
            link_dir.mkdir(parents=True, exist_ok=True)
            os.symlink(os.path.relpath(blobs / sha, link_dir), link_dir / Path(name).name)

        with mock.patch.object(hf, "_repo_info", return_value=listing), \
                mock.patch.object(hf, "install_doh"), \
                mock.patch.object(hf, "_fetch_lock", return_value=io.StringIO()), \
                mock.patch.object(hf, "_fetch_ranged", side_effect=fake_ranged), \
                mock.patch("huggingface_hub.snapshot_download",
                           side_effect=lambda **kw: calls.append(("snapshot", kw))) as snap, \
                mock.patch("sys.stdout", new_callable=io.StringIO):
            hf.download(repo.repo, "tok", hf_hub=self.hub, allow_patterns=list(repo.patterns),
                        revision=repo.revision)
        self.assertEqual(calls[0][:3], ("ranged", repo.repo, "transformer/diffusion_pytorch_model.safetensors"))
        self.assertEqual(calls[0][3], repo.revision)
        self.assertEqual(calls[1][0], "snapshot")
        self.assertEqual(calls[1][1]["revision"], repo.revision)
        self.assertEqual(calls[1][1]["allow_patterns"], list(repo.patterns))
        self.assertEqual(snap.call_count, 1)
        # the big shard is linked into the pinned revision's snapshot
        self.assertTrue((hf.model_dir(self.hub, repo.repo) / "snapshots" / repo.revision
                         / "transformer/diffusion_pytorch_model.safetensors").exists())

    def test_missing_files_respects_revision_and_patterns(self):
        listing = {"siblings": [{"rfilename": "vae/x.safetensors"}, {"rfilename": "tokenizer.json"},
                                {"rfilename": "other.safetensors"}]}
        self.snap("org/repo", "aaaa", ["vae/x.safetensors"])
        self.snap("org/repo", "bbbb", ["vae/x.safetensors", "tokenizer.json"])
        with mock.patch.object(hf, "_repo_info", return_value=listing), \
                mock.patch.object(hf, "install_doh"):
            self.assertEqual(hf.missing_files(self.hub, "org/repo", None, "aaaa"),
                             ["tokenizer.json", "other.safetensors"])
            self.assertEqual(hf.missing_files(self.hub, "org/repo", None, "bbbb", ["tokenizer*"]), [])
            self.assertEqual(hf.missing_files(self.hub, "org/repo", None, "cccc", ["vae/*"]),
                             ["vae/x.safetensors"])
        with mock.patch.object(hf, "_repo_info", return_value=None), \
                mock.patch.object(hf, "install_doh"):
            self.assertIsNone(hf.missing_files(self.hub, "org/repo", None, "aaaa"))

    def test_repo_size_and_stats_take_a_revision(self):
        listing = {"siblings": [{"rfilename": "a.safetensors", "size": 100},
                                {"rfilename": "b.json", "size": 10}],
                   "downloads": 5, "likes": 1}
        with mock.patch.object(hf, "_repo_info", return_value=listing), \
                mock.patch.object(hf, "install_doh") as doh:
            self.assertEqual(hf.repo_size("org/repo", None, "rev1", ["*.safetensors"]), 100)
            self.assertEqual(hf.fetch_stats("org/repo", None, "rev1")["size_bytes"], 110)
        with mock.patch("urllib.request.urlopen") as open_url, mock.patch.object(hf, "install_doh"):
            hf._repo_info("org/repo", "t", "cafe")
            self.assertIn("/api/models/org/repo/revision/cafe", open_url.call_args.args[0].full_url)
            hf._repo_info("org/repo", "t", None)
            self.assertIn("/api/models/org/repo?blobs=true", open_url.call_args.args[0].full_url)


class RuntimeInstallerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="mlx-runtime-test-"))
        self._home = os.environ.get("MLX_STACK_HOME")   # other suites set it at import
        os.environ["MLX_STACK_HOME"] = str(self.tmp)
        self.cfg = Config.from_env()
        self.state_path = self.tmp / "runtimes" / "mflux" / "state.json"
        self._uv = mflux_runtime.bundled_uv

    def tearDown(self):
        mflux_runtime.bundled_uv = self._uv
        if self._home is None:
            os.environ.pop("MLX_STACK_HOME", None)
        else:
            os.environ["MLX_STACK_HOME"] = self._home
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_fresh_runtime_is_not_installed_and_never_ready(self):
        runtime = mflux_runtime.MfluxRuntime(self.cfg)
        self.assertEqual(runtime.status()["status"], "not_installed")
        self.assertFalse(runtime.ready())
        self.assertFalse(runtime.ensure())        # starts an install in the background
        runtime.thread.join(60)

    def test_uv_output_becomes_progress_and_state(self):
        runtime = mflux_runtime.MfluxRuntime(self.cfg)
        runtime.state = {"status": "installing", "stage": "preparing"}   # what install() sets
        prog = {"sizes": {}, "done": set()}
        lines = ["Using CPython 3.12", "Resolved 83 packages in 7.5s",
                 "Downloading torch (138.6MiB)", "Downloading pygments (1.2MiB)",
                 " Downloaded pygments", " Downloaded torch", "Prepared 17 packages in 27s",
                 "Installed 17 packages in 100ms", " + torch==2.15.0"]
        for line in lines:
            runtime._progress(line, prog, [line])
        state = json.loads(self.state_path.read_text())
        total = int(138.6 * 1024 ** 2) + int(1.2 * 1024 ** 2)
        self.assertEqual(state["download_total"], total)
        self.assertEqual(state["download_bytes"], total)
        self.assertEqual(state["stage"], "verifying")
        self.assertEqual(state["status"], "installing")
        self.assertIn("installing packages", mflux_runtime.human_progress(
            {**state, "stage": "installing"}))

    def test_interrupted_install_is_reported_as_error(self):
        self.state_path.parent.mkdir(parents=True)
        self.state_path.write_text(json.dumps({"status": "installing"}))
        runtime = mflux_runtime.MfluxRuntime(self.cfg)
        self.assertEqual(runtime.status()["status"], "error")
        self.assertIn("interrupted", runtime.status()["error"])

    def test_installed_runtime_needs_the_right_version_and_stamp(self):
        venv = self.tmp / "runtimes" / "mflux" / "venv"
        (venv / "bin").mkdir(parents=True)
        (venv / "bin" / "python").write_text("#!/bin/sh\necho 0.24.0\n")
        (venv / "bin" / "python").chmod(0o755)
        stamp = mflux_runtime._stamp()
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps({"status": "installed", "version": "0.24.0",
                                               "stamp": stamp}))
        runtime = mflux_runtime.MfluxRuntime(self.cfg)
        self.assertTrue(runtime.ready())
        self.assertEqual(runtime.installed_version(), "0.24.0")
        self.state_path.write_text(json.dumps({"status": "installed", "version": "0.23.0",
                                               "stamp": stamp}))
        self.assertFalse(mflux_runtime.MfluxRuntime(self.cfg).ready())
        self.state_path.write_text(json.dumps({"status": "installed", "version": "0.24.0",
                                               "stamp": "stale"}))
        self.assertFalse(mflux_runtime.MfluxRuntime(self.cfg).ready())   # new lock → upgrade

    def test_remove_deletes_the_environment(self):
        venv = self.tmp / "runtimes" / "mflux" / "venv" / "lib"
        venv.mkdir(parents=True)
        runtime = mflux_runtime.MfluxRuntime(self.cfg)
        runtime.remove()
        self.assertFalse(venv.parent.exists())
        self.assertEqual(runtime.status()["status"], "not_installed")

    def test_hardware_check_names_what_is_missing(self):
        self.assertTrue(all("uv" not in p for p in mflux_runtime.hardware_check()))
        with mock.patch.object(mflux_runtime.platform, "machine", return_value="x86_64"):
            self.assertTrue(any("Apple Silicon" in p for p in mflux_runtime.hardware_check()))
        with mock.patch.object(mflux_runtime, "bundled_uv", return_value=None):
            self.assertTrue(any("uv is missing" in p for p in mflux_runtime.hardware_check()))

    def test_source_dir_follows_the_bundle_when_the_package_is_installed(self):
        # inside the app the package lives in the venv; the launcher exports
        # the backend directory so the lockfile is still found
        with mock.patch.dict(os.environ, {"MLX_STACK_BACKEND_DIR": str(self.tmp)}):
            self.assertEqual(mflux_runtime.source_dir(), self.tmp / "runtimes" / "mflux")
            self.assertEqual(mflux_runtime.bundled_uv(),
                             shutil.which("uv"))     # no bin/uv there → PATH
            (self.tmp.parent / "bin").mkdir(exist_ok=True)
        self.assertEqual(mflux_runtime.source_dir().parts[-3:], ("Backend", "runtimes", "mflux"))
        launcher = Path(mflux_runtime.__file__).resolve().parent.parent / "local-llm"
        self.assertIn("MLX_STACK_BACKEND_DIR=\"$APP_DIR\"", launcher.read_text())

    def test_runtime_project_pins_mflux(self):
        source = mflux_runtime.source_dir()
        self.assertIn(f'mflux=={mflux_runtime.PINNED_VERSION}', (source / "pyproject.toml").read_text())
        lock = (source / "uv.lock").read_text()
        self.assertIn('name = "mflux"', lock)
        self.assertIn(f'version = "{mflux_runtime.PINNED_VERSION}"', lock.split('name = "mflux"')[1][:80])


if __name__ == "__main__":
    unittest.main()
