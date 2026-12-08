"""What the Monitor shows for a GGUF stack: the request in flight, not the
stack's own probes. Lines below are copied from a llama-server b13032 log."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from local_llm import monitor, widget

P = "229.06.771.304 I slot print_timing: id  {slot} | task {task} | "

PROBE = (P.format(slot=2, task=84021)
         + "prompt eval time =      57.35 ms /     4 tokens"
           " (   14.34 ms per token,    69.75 tokens per second)\n"
         + P.format(slot=2, task=84021)
         + "       eval time =       0.00 ms /     1 tokens"
           " (    0.00 ms per token,    0.00 tokens per second)\n")


def real(slot=0, task=63028, prompt=16569, output=23796, rate=54.2):
    return (P.format(slot=slot, task=task)
            + f"prompt eval time =   10040.00 ms / {prompt:6d} tokens"
              f" (    0.61 ms per token,  1650.08 tokens per second)\n"
            + P.format(slot=slot, task=task)
            + f"       eval time =  440000.00 ms / {output:6d} tokens"
              f" (   18.50 ms per token,    {rate} tokens per second)\n")


def prefill_line(task, tokens, rate):
    return (P.format(slot=0, task=task)
            + f"prompt processing, n_tokens = {tokens:6d}, progress = 0.49,"
              f" t =   4.04 s / {rate} tokens per second\n")


def decoding_line(task, n_gen, tg_3s):
    return (P.format(slot=0, task=task)
            + f"n_gen = {n_gen:6d}, tg =  54.24 t/s, tg_3s = {tg_3s} t/s\n")


def slot(task, prompt, processed=0, decoded=0, processing=True, n_predict=32768):
    return {"id": 0, "is_processing": processing, "id_task": task,
            "n_prompt_tokens": prompt, "n_prompt_tokens_processed": processed,
            "n_ctx": 102400, "params": {"n_predict": n_predict},
            "next_token": [{"n_decoded": decoded}]}


class ProbeTests(unittest.TestCase):
    def test_a_probe_is_not_a_request(self):
        self.assertIsNone(monitor._llama_last_real(PROBE))
        self.assertEqual(monitor.llama_completions(PROBE), 0)

    def test_the_last_real_request_survives_a_later_probe(self):
        last = monitor._llama_last_real(real() + PROBE)
        self.assertEqual(last["context"], 16569 + 23796)
        self.assertEqual(last["summary"], "23796 tokens at 54.2 tok/s")
        self.assertEqual(last["pre_rate"], 1650.08)
        self.assertEqual(monitor.llama_completions(real() + PROBE), 1)

    def test_probes_between_real_requests_count_once_each_way(self):
        data = PROBE + real(task=1) + PROBE + real(task=2, prompt=900, output=50)
        self.assertEqual(monitor.llama_completions(data), 2)
        self.assertEqual(monitor._llama_last_real(data)["context"], 950)

    def test_older_logs_without_task_ids_still_parse(self):
        old = ("prompt eval time =    1234.56 ms /   120 tokens"
               " (   10.29 ms per token,    97.24 tokens per second)\n"
               "        eval time =    1600.00 ms /    80 tokens"
               " (   20.00 ms per token,    50.00 tokens per second)\n")
        self.assertEqual(monitor.llama_completions(old), 1)
        self.assertEqual(monitor._llama_last_real(old)["context"], 200)

    def test_a_request_remembers_its_prompt_size_across_reads(self):
        prompts = {}
        head = real(task=5).splitlines(keepends=True)[0]
        self.assertEqual(monitor.llama_completions(head, prompts), 0)
        self.assertEqual(monitor.llama_completions(real(task=5).splitlines(keepends=True)[1],
                                                   prompts), 1)
        self.assertEqual(monitor.llama_completions(PROBE.splitlines(keepends=True)[1], {}), 1)


class SamplerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = str(Path(self.tmp.name) / "llama-server.log")
        self.sampler = monitor.LlamaPerf(19797)
        self.slots = patch.object(monitor.LlamaPerf, "_slots", return_value=[]).start()
        self.addCleanup(patch.stopall)

    def log(self, text):
        with open(self.path, "w") as f:
            f.write(text)

    def test_while_the_prompt_is_read_the_prefill_rate_and_size_show(self):
        self.log(prefill_line(7, 8192, "2029.00"))
        self.slots.return_value = [slot(7, 44729, processed=8192)]
        first = self.sampler.sample(self.path)
        second = self.sampler.sample(self.path)
        self.assertEqual(first[:2], (-1, 0.0))          # not generating yet
        self.assertEqual(second[0], -1)
        self.assertGreater(second[2], first[2])         # pre_seq advances every sample
        self.assertEqual(first[3], 2029.0)
        self.assertEqual((first[5], first[6]), (44729, 1))
        self.assertEqual(first[4], "")                  # nothing finished yet

    def test_while_the_answer_is_generated_the_context_grows_with_it(self):
        self.log(real(task=6) + decoding_line(7, 28160, "54.51"))
        self.slots.return_value = [slot(7, 44729, processed=16569, decoded=28160)]
        first = self.sampler.sample(self.path)
        self.slots.return_value = [slot(7, 44729, processed=16569, decoded=28320)]
        second = self.sampler.sample(self.path)
        self.assertGreater(second[0], first[0])         # live_seq advances every sample
        self.assertEqual((first[1], first[5], first[6]), (54.51, 44729 + 28160, 1))
        self.assertEqual(second[5], 44729 + 28320)
        self.assertEqual(first[2], -1)                  # the prompt is read
        self.assertEqual(first[4], "23796 tokens at 54.2 tok/s")   # last finished request

    def test_a_probe_running_beside_the_request_is_ignored(self):
        self.log(PROBE + decoding_line(7, 100, "50.00"))
        self.slots.return_value = [slot(9, 4, n_predict=1), slot(7, 44729, processed=44729,
                                                                  decoded=100)]
        perf = self.sampler.sample(self.path)
        self.assertEqual((perf[5], perf[6]), (44729 + 100, 1))
        self.assertIsNone(monitor._llama_last_real(PROBE))

    def test_a_lone_probe_slot_reads_as_idle(self):
        self.log(real(task=6) + PROBE)
        self.slots.return_value = [slot(9, 4, n_predict=1)]
        perf = self.sampler.sample(self.path)
        self.assertEqual(perf[:4], (-1, 0.0, -1, 0.0))
        self.assertEqual((perf[4], perf[5], perf[6]),
                         ("23796 tokens at 54.2 tok/s", 16569 + 23796, 0))

    def test_idle_keeps_the_last_request_and_no_activity(self):
        self.log(real(task=6) + PROBE)
        self.slots.return_value = [slot(6, 16569, decoded=23796, processing=False)]
        perf = self.sampler.sample(self.path)
        self.assertEqual(perf[:4], (-1, 0.0, -1, 0.0))
        self.assertEqual((perf[5], perf[6]), (16569 + 23796, 0))

    def test_without_slots_the_log_alone_is_used_as_before(self):
        self.log(real(task=6) + PROBE)
        self.slots.return_value = None
        self.assertEqual(self.sampler.sample(self.path), monitor.tail_tokps(self.path))


class RequestCounterTests(unittest.TestCase):
    def test_watchdog_probes_are_not_harness_requests(self):
        with tempfile.TemporaryDirectory() as home:
            path = os.path.join(home, "llama-server.log")
            tracker = widget.RequestTracker()
            with open(path, "w") as f:
                f.write(real(task=1))
            self.assertEqual(tracker.count(path), 0)     # first read only registers the file
            with open(path, "a") as f:
                f.write(PROBE)
            self.assertEqual(tracker.count(path), 0)
            with open(path, "a") as f:
                f.write(PROBE + real(task=2, prompt=900, output=50))
            self.assertEqual(tracker.count(path), 1)

    def test_mlx_lines_are_counted_as_before(self):
        with tempfile.TemporaryDirectory() as home:
            path = os.path.join(home, "mlx-server.log")
            tracker = widget.RequestTracker()
            with open(path, "w") as f:
                f.write("TOKPS active 1\n")
            tracker.count(path)
            with open(path, "a") as f:
                f.write("TOKPS live #1 10.0\nTOKPS active 2\nTOKPS active 0\n")
            self.assertEqual(tracker.count(path), 2)


if __name__ == "__main__":
    unittest.main()
