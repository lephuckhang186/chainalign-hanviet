import tempfile
import unittest
from pathlib import Path

import numpy as np

from encoders.document_cache import DocumentSpanCache


class DocumentSpanCacheTests(unittest.TestCase):
    def cache(self, root, *, manifest="manifest-a", corpus="mac_test", document="chapter-1",
              source=("one", "two"), target=("un",), revision="rev-a"):
        return DocumentSpanCache(
            root,
            manifest_sha256=manifest,
            corpus=corpus,
            document_id=document,
            source_texts=source,
            target_texts=target,
            encoder={"model_id": "fixture", "revision": revision, "device": "cpu"},
        )

    def test_store_and_load_exact_document_span_key(self):
        source = {1: np.asarray([[1.0, 0.0], [0.0, 1.0]]),
                  2: np.asarray([[0.6, 0.8]])}
        target = {1: np.asarray([[0.8, 0.6]])}
        with tempfile.TemporaryDirectory() as temporary:
            cache = self.cache(temporary)
            stored = cache.store("generic", 2, ("one", "two"), ("un",), source, target)
            self.assertEqual(stored["status"], "miss-store")
            self.assertTrue(Path(stored["path"]).is_file())
            loaded = cache.load("generic", 2, ("one", "two"), ("un",))
            self.assertEqual(loaded["status"], "hit")
            self.assertEqual(loaded["entry_count"], 4)
            self.assertTrue(np.array_equal(loaded["source_embeddings"][2], source[2]))
            self.assertTrue(np.array_equal(loaded["target_embeddings"][1], target[1]))

    def test_mismatched_context_or_span_settings_cannot_reuse_entry(self):
        source = {1: np.asarray([[1.0, 0.0], [0.0, 1.0]])}
        target = {1: np.asarray([[0.8, 0.6]])}
        with tempfile.TemporaryDirectory() as temporary:
            self.cache(temporary).store("generic", 1, ("one", "two"), ("un",), source, target)
            self.assertIsNone(self.cache(temporary, manifest="manifest-b").load(
                "generic", 1, ("one", "two"), ("un",)))
            self.assertIsNone(self.cache(temporary, document="chapter-2").load(
                "generic", 1, ("one", "two"), ("un",)))
            self.assertIsNone(self.cache(temporary, revision="rev-b").load(
                "generic", 1, ("one", "two"), ("un",)))
            self.assertIsNone(self.cache(temporary).load(
                "sentalign", 1, ("one", "two"), ("un",)))
            self.assertIsNone(self.cache(temporary).load(
                "generic", 2, ("one", "two"), ("un",)))


if __name__ == "__main__":
    unittest.main()
