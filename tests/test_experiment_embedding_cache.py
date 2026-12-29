import tempfile
import unittest

import numpy as np

from encoders.cache import CachedSentenceEncoder


class FakeEncoder:
    def __init__(self, revision="one"):
        self.revision = revision
        self.calls = []

    def encode(self, texts):
        self.calls.append(tuple(texts))
        rows = []
        for text in texts:
            seed = sum((index + 1) * byte for index, byte in enumerate(text.encode("utf-8")))
            rows.append(np.asarray([seed + 1, seed + 2, seed + 3], dtype=np.float32))
        values = np.stack(rows)
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        return values / norms

    def metadata(self):
        return {"model_id": "fixture", "revision": self.revision, "device": "cpu"}


class CachedSentenceEncoderTests(unittest.TestCase):
    def test_cache_preserves_order_duplicates_and_vectors(self):
        uncached = FakeEncoder()
        expected = uncached.encode(["one", "two", "one"])

        with tempfile.TemporaryDirectory() as directory:
            first = FakeEncoder()
            with CachedSentenceEncoder(first, directory) as cache:
                actual = cache.encode(["one", "two", "one"])
                self.assertTrue(np.array_equal(actual, expected))
                self.assertEqual(first.calls, [("one", "two")])
                self.assertEqual(cache.report()["misses_this_process"], 2)

            second = FakeEncoder()
            with CachedSentenceEncoder(second, directory) as cache:
                reused = cache.encode(["two", "one", "two"])
                self.assertTrue(np.array_equal(reused, second.encode(["two", "one", "two"])))
                self.assertEqual(second.calls, [("two", "one", "two")])
                self.assertEqual(cache.report()["misses_this_process"], 0)
                self.assertEqual(cache.report()["vectors"], 2)

    def test_encoder_revision_is_part_of_cache_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            first = CachedSentenceEncoder(FakeEncoder("one"), directory)
            second = CachedSentenceEncoder(FakeEncoder("two"), directory)
            try:
                self.assertNotEqual(first.identity_sha256, second.identity_sha256)
                self.assertNotEqual(first.path, second.path)
            finally:
                first.close()
                second.close()


if __name__ == "__main__":
    unittest.main()
