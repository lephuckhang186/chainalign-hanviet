import json
import os
from pathlib import Path
import tempfile
import time
import unittest

from paper_experiments.runtime import measure


def prepare():
    return lambda: None


def prepare_slow():
    time.sleep(30)
    return lambda: None


def slow_sample():
    time.sleep(30)


def prepare_slow_sample():
    return slow_sample


def prepare_oom():
    raise MemoryError("fixture allocation failure")


def prepare_exit_after_two_samples():
    calls = 0

    def align():
        nonlocal calls
        calls += 1
        if calls == 7:
            os._exit(9)

    return align


class RuntimeTests(unittest.TestCase):
    def test_worker_exit_retains_samples_and_next_condition_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = measure(prepare_exit_after_two_samples, root / "exit",
                             preparation_timeout=5, sample_timeout=5)
            self.assertEqual(result["status"], "worker_exit")
            self.assertEqual(result["exitcode"], 9)
            self.assertEqual(result["successful_samples"], 2)
            self.assertIsNone(result["median_seconds"])
            samples = [json.loads(line) for line in (root / "exit/samples.jsonl").read_text().splitlines()]
            self.assertEqual([row["phase"] for row in samples], ["warmup"] * 4 + ["measured"] * 3)
            self.assertIsNone(samples[-1]["seconds"])
            result = measure(prepare, root / "next", preparation_timeout=5, sample_timeout=5)
            self.assertEqual(result["successful_samples"], 5)
            self.assertEqual(result["status"], "ok")
            self.assertIsNotNone(result["median_seconds"])

    def test_timeouts_and_positive_oom_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cases = (
                (prepare_slow, 0.1, 5, "timeout", "preparation"),
                (prepare_slow_sample, 5, 0.1, "timeout", "warmup"),
                (prepare_oom, 5, 5, "oom", "preparation"),
            )
            for worker, prep_timeout, sample_timeout, status, stage in cases:
                with self.subTest(worker=worker.__name__):
                    result = measure(worker, root / worker.__name__,
                                     preparation_timeout=prep_timeout, sample_timeout=sample_timeout)
                    self.assertEqual((result["status"], result["stage"]), (status, stage))
                    self.assertIsNone(result["median_seconds"])
