"""Which processes the stack may kill, and when."""
import re
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import psutil

from local_llm import servers

MLX = ("/venv/bin/python -m local_llm.mlxwrap --model org/model --host 127.0.0.1"
       " --port 19797 --max-tokens 4096")
RAW_MLX = "/venv/bin/python -m mlx_lm.server --model org/model --port 19797"
LLAMA = ("/Users/x/.mlx-stack/llama.cpp/llama-b1/llama-server -m m.gguf"
         " --host 127.0.0.1 --port 19797 -ngl 999")
PHOLLAMA = ("/Users/x/.mlx-stack/phollama/v0.13.0/Phollama serve /hub/m.gguf"
            " --host 127.0.0.1 --port 19797 --api-key sk-local-llm")
OTHERS = [
    "/venv/bin/python -m local_llm.mlxwrap --model org/model --port 197970",
    "/venv/bin/python -m local_llm.mlxwrap --model mlx-community/small --port 8081",
    "/venv/bin/python -m mlx_lm.server --model org/model --port 11434",
    "/opt/homebrew/bin/llama-server -m other.gguf --port 8080",
    "/opt/homebrew/bin/Phollama serve",
    "/opt/homebrew/bin/Phollama serve /m.gguf --port 11435",
    "/venv/bin/python -m local_llm serve org/model",
    "/venv/bin/python -m local_llm.widget",
]


class StaleServerTests(unittest.TestCase):
    def matches(self, port, cmdline):
        return re.search(servers.stale_server_pattern(port), cmdline) is not None

    def test_the_pattern_names_the_stacks_servers_on_one_port_and_nothing_else(self):
        for ours in (MLX, RAW_MLX, LLAMA, PHOLLAMA):
            with self.subTest(ours=ours):
                self.assertTrue(self.matches(19797, ours))
                self.assertFalse(self.matches(19798, ours))
        for other in OTHERS:
            with self.subTest(other=other):
                self.assertFalse(self.matches(19797, other))

    def test_stop_sweeps_the_model_ports_and_waits_only_when_it_killed(self):
        cfg = SimpleNamespace(mlx_port=19797, mlx_small_port=8081)
        swept = []

        def pkill(pattern):
            swept.append(pattern)
            return pattern == servers.stale_server_pattern(19797)

        with patch.object(servers, "_pkill", pkill), \
                patch.object(servers.time, "sleep") as sleep:
            self.assertTrue(servers.stop_stale(cfg))
        self.assertEqual(swept, [servers.stale_server_pattern(19797),
                                 servers.stale_server_pattern(8081)])
        sleep.assert_called_once_with(1)   # the port is released as the process dies

        with patch.object(servers, "_pkill", return_value=False), \
                patch.object(servers.time, "sleep") as sleep:
            self.assertFalse(servers.stop_stale(cfg))
        sleep.assert_not_called()

    def test_a_child_that_ignores_sigterm_is_killed(self):
        class Stubborn:
            poll_calls = 0
            killed = False

            def poll(self):
                self.poll_calls += 1
                return None          # alive until SIGKILL

            def terminate(self):
                pass

            def wait(self, timeout=None):
                if not self.killed:
                    raise servers.subprocess.TimeoutExpired("stubborn", timeout)

            def kill(self):
                self.killed = True

        proc = Stubborn()
        servers._stop(proc)
        self.assertTrue(proc.killed)

        class Gone:
            def poll(self):
                return 0

            def terminate(self):
                raise AssertionError("a dead server needs no signal")

        servers._stop(Gone())


class ExternalStopTests(unittest.TestCase):
    def test_only_the_stack_on_our_ports_is_stopped_serve_first(self):
        cfg = SimpleNamespace(mlx_port=19797, mlx_small_port=8081)
        terminated = []

        def fake(cmd, pid):
            return SimpleNamespace(info={"pid": pid, "cmdline": cmd.split(" "),
                                   "create_time": 0},
                                   pid=pid,
                                   terminate=lambda: terminated.append(pid),
                                   wait=lambda timeout=None: 0)

        serve = fake("/venv/bin/python -m local_llm serve org/model --approve-configs", 100)
        worker = fake(MLX, 101)
        small = fake(MLX.replace("19797", "8081"), 102)
        other_port = fake(MLX.replace("19797", "9999"), 103)
        unrelated = fake("/usr/bin/python -m http.server", 104)
        phollama = fake(PHOLLAMA, 105)
        with patch.object(servers.psutil, "process_iter",
                          return_value=[serve, worker, small, other_port, unrelated, phollama]), \
                patch.object(servers.time, "sleep", lambda *_: None):
            count = servers.stop_external(cfg)
        self.assertEqual(count, 4)
        self.assertEqual(terminated, [100, 101, 102, 105])   # the serve parent first
        self.assertNotIn(103, terminated)               # another port survives
        self.assertNotIn(104, terminated)

    def test_nothing_is_touched_without_workers_on_our_ports(self):
        cfg = SimpleNamespace(mlx_port=19797, mlx_small_port=8081)
        serve = SimpleNamespace(
            info={"pid": 100, "cmdline": ["python", "-m", "local_llm", "serve", "org/model"]},
            pid=100,
            terminate=lambda: (_ for _ in ()).throw(AssertionError("must not terminate")))
        with patch.object(servers.psutil, "process_iter", return_value=[serve]):
            self.assertEqual(servers.stop_external(cfg), 0)


    def test_a_sigterm_immune_serve_is_killed(self):
        cfg = SimpleNamespace(mlx_port=19797, mlx_small_port=8081)
        events = []
        serve = SimpleNamespace(
            info={"pid": 100, "cmdline": ["python", "-m", "local_llm", "serve", "org/model"]},
            pid=100,
            terminate=lambda: events.append("terminate"),
            wait=lambda timeout=None: (_ for _ in ()).throw(psutil.TimeoutExpired(3)),
            kill=lambda: events.append("kill"))
        worker = SimpleNamespace(
            info={"pid": 101, "cmdline": MLX.split(" ")}, pid=101,
            terminate=lambda: events.append("worker-term"),
            wait=lambda timeout=None: 0,
            kill=lambda: events.append("worker-kill"))
        with patch.object(servers.psutil, "process_iter", return_value=[serve, worker]), \
                patch.object(servers.time, "sleep", lambda *_: None):
            self.assertEqual(servers.stop_external(cfg), 2)
        self.assertIn("kill", events)                # the stuck serve escalates
        self.assertNotIn("worker-kill", events)      # a clean worker needs no SIGKILL


    def test_a_lone_watchdog_parent_is_stopped_by_its_model(self):
        cfg = SimpleNamespace(mlx_port=19797, mlx_small_port=8081)
        events = []
        serve = SimpleNamespace(
            info={"pid": 100, "cmdline": ["python", "-m", "local_llm", "serve", "org/model"]},
            pid=100,
            terminate=lambda: events.append("terminate"),
            wait=lambda timeout=None: 0,
            kill=lambda: None)
        with patch.object(servers.psutil, "process_iter", return_value=[serve]), \
                patch.object(servers.time, "sleep", lambda *_: None):
            # no workers left: only the model match stops the watchdog parent
            self.assertEqual(servers.stop_external(cfg, model="org/model"), 1)
            self.assertEqual(servers.stop_external(cfg, model="org/other"), 0)
        self.assertEqual(events, ["terminate"])


if __name__ == "__main__":
    unittest.main()
