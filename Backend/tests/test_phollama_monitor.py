"""What the Monitor shows for a Phollama stack: the request in flight and
the finished harness requests, read from GET /v1/telemetry. The samples
below are abridged from a Phollama v0.13.0 server."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from local_llm import monitor

SUMMARY = "23796 tok at 54.2 tok/s · prompt 44729 tok, 16000 cached (2.5s to first)"


def telemetry(slots, done=(), pending=0):
    return {"engine": {"slots": list(slots), "pending_requests": pending},
            "recent_requests": list(done)}


def slot(phase="idle", prompt=0, read=0, generated=0, max_tokens=0, tps=0.0):
    return {"phase": phase, "prompt_tokens": prompt, "prefill_done_tokens": read,
            "generated_tokens": generated, "max_tokens": max_tokens,
            "prefill_ms": 0.0, "current_tok_per_sec": tps}


def request(rid, prompt, output, cached=0, status=200, prefill_ms=100.0, tps=100.0):
    """A finished request as telemetry lists them."""
    return {"id": rid, "http_status": status, "method": "POST",
            "path": "/v1/chat/completions", "prompt_tokens": prompt,
            "cached_prompt_tokens": cached, "completion_tokens": output,
            "prefill_ms": prefill_ms, "decode_tok_per_sec": tps}


def real(rid, output=23796):
    return request(rid, 44729, output, cached=16000, prefill_ms=2500.0, tps=54.2)


PROBE = request(1, 3, 8)


class SamplerTests(unittest.TestCase):
    def setUp(self):
        self.clock = iter(float(t) for t in range(100, 130))
        patcher = patch.object(monitor.time, "monotonic", side_effect=lambda: next(self.clock))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.telemetry = patch.object(monitor.phollama, "telemetry",
                                      return_value=telemetry([slot()])).start()
        self.addCleanup(patch.stopall)
        self.sampler = monitor.PhollamaPerf(19797, "sk-local-llm")

    def test_while_the_prompt_is_read_its_size_and_rate_show(self):
        self.telemetry.return_value = telemetry([slot("prefill", prompt=44729, read=8192)])
        first = self.sampler.sample()
        self.telemetry.return_value = telemetry([slot("prefill", prompt=44729, read=9012)])
        second = self.sampler.sample()
        self.assertEqual(first[:2], (-1, 0.0))          # not generating yet
        self.assertGreater(second[2], first[2])         # pre_seq advances every sample
        self.assertEqual(second[3], 820.0)              # 820 tokens in the second between samples
        self.assertEqual((second[5], second[6]), (44729, 1))
        self.assertEqual(first[4], "")                  # nothing finished yet

    def test_while_the_answer_is_generated_the_context_grows_and_the_rate_is_measured(self):
        self.telemetry.return_value = telemetry(
            [slot("decode", prompt=44729, read=44729, generated=28160, tps=50.0)],
            done=[real(9)])
        first = self.sampler.sample()
        self.telemetry.return_value = telemetry(
            [slot("decode", prompt=44729, read=44729, generated=28260, tps=51.0)])
        second = self.sampler.sample()
        self.assertGreater(second[0], first[0])         # live_seq advances every sample
        self.assertEqual(first[1], 50.0)                # the server's figure until a second sample
        self.assertEqual(second[1], 100.0)              # 100 tokens in the second between samples
        self.assertEqual(first[2], -1)                  # the prompt is read
        self.assertEqual(first[4], SUMMARY)
        self.assertEqual((first[5], first[6]), (44729 + 28160, 1))
        self.assertEqual(second[5], 44729 + 28260)

    def test_probes_are_neither_activity_nor_requests(self):
        self.telemetry.return_value = telemetry(
            [slot("decode", prompt=4, read=4, generated=1, max_tokens=1)],
            done=[PROBE, real(2)])
        perf = self.sampler.sample()
        self.assertEqual(perf[:4], (-1, 0.0, -1, 0.0))
        self.assertEqual(perf[4:], (SUMMARY, 44729 + 23796, 0, 1))

    def test_a_request_waiting_behind_the_running_one_counts_as_active(self):
        self.telemetry.return_value = telemetry(
            [slot("decode", prompt=44729, read=44729, generated=5)], pending=1)
        self.assertEqual(self.sampler.sample()[6], 2)

    def test_requests_count_once_and_start_over_with_the_server(self):
        self.telemetry.return_value = telemetry([slot()], done=[request(3, 900, 50),
                                                               request(2, 900, 50), PROBE])
        self.assertEqual(self.sampler.sample()[7], 2)
        self.telemetry.return_value = telemetry([slot()], done=[request(4, 900, 50),
                                                               request(3, 900, 50),
                                                               request(2, 900, 50)])
        self.assertEqual(self.sampler.sample()[7], 3)
        self.telemetry.return_value = telemetry([slot()], done=[request(1, 900, 50)])
        self.assertEqual(self.sampler.sample()[7], 1)   # restarted: ids start over

    def test_a_failed_request_is_not_a_served_one(self):
        self.telemetry.return_value = telemetry(
            [slot()], done=[request(5, 45015, 0, status=400)])
        perf = self.sampler.sample()
        self.assertEqual((perf[4], perf[5], perf[7]), ("", None, 0))

    def test_a_server_that_is_down_reads_as_idle_and_keeps_what_it_said(self):
        self.telemetry.return_value = telemetry([slot()], done=[request(2, 900, 50)])
        self.sampler.sample()
        self.telemetry.return_value = None
        self.assertEqual(self.sampler.sample(), (
            -1, 0.0, -1, 0.0,
            "50 tok at 100.0 tok/s · prompt 900 tok, 0 cached (0.1s to first)",
            950, None, 1))

    def test_the_summary_carries_what_the_window_reads_from_a_done_line(self):
        match = monitor._DONE_CONTEXT.match(SUMMARY)
        self.assertEqual(match.groups(), ("23796", "44729", "16000", "2.5"))


class ProcessTests(unittest.TestCase):
    def test_the_stacks_phollama_is_listed_and_a_foreign_one_is_not(self):
        def proc(*args):
            return SimpleNamespace(cmdline=lambda: list(args))
        ours = proc("/Users/x/.mlx-stack/phollama/v0.13.0/Phollama", "serve",
                    "/hub/models--org--model/snapshots/rev/m.gguf",
                    "--host", "127.0.0.1", "--port", "19797", "--api-key", "k")
        foreign = proc("/opt/homebrew/bin/Phollama", "serve")
        elsewhere = proc("/opt/homebrew/bin/phollama-custom", "serve", "/m.gguf", "--port", "11435")
        with patch.object(monitor, "_safe_process_iter", return_value=iter([ours, foreign, elsewhere])):
            self.assertEqual([name for name, _p in monitor.watch_procs(8081, 19797)],
                             ["Phollama"])


if __name__ == "__main__":
    unittest.main()
