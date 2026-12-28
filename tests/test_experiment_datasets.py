import unittest
from pathlib import Path

from paper_experiments.datasets import Document, load_textberg, load_mac, load_opus


class DocumentTests(unittest.TestCase):
    def test_original_sentence_ids_are_preserved(self):
        doc = Document("book", ("source",), ("target",), (((0,), (0,)),),
                       ("original-source",), ("original-target",))
        left, right = doc.gold[0]
        self.assertEqual(doc.source_ids[left[0]], "original-source")
        self.assertEqual(doc.target_ids[right[0]], "original-target")

    def test_legacy_documents_receive_positional_ids(self):
        doc = Document("book", ("one", "two"), ("target",), (((1,), (0,)),))
        self.assertEqual(doc.source_ids, ("0", "1"))
        self.assertEqual(doc.target_ids, ("0",))

    def test_invalid_gold_and_duplicate_ids_are_rejected(self):
        with self.assertRaises(ValueError):
            Document("book", ("one",), ("target",), (((1,), (0,)),))
        with self.assertRaises(ValueError):
            Document("book", ("one", "two"), (), (), ("x", "x"))

    def test_real_corpora_gold_indices_resolve_to_original_ids(self):
        corpora = (
            (load_textberg, Path('data/Text-Berg/bertalign-main/text+berg'), 7),
            (load_mac, Path('data/MAC-Test/mac-main/test/intertext'), 24),
            (load_opus, Path('data/OPUS'), 7),
        )
        for loader, root, expected_count in corpora:
            with self.subTest(corpus=loader.__name__):
                if not root.exists():
                    self.skipTest(f'{root} is not present')
                documents = loader(root)
                self.assertEqual(len(documents), expected_count)
                for document in documents:
                    for source, target in document.gold:
                        for position in source:
                            self.assertTrue(document.source_ids[position])
                        for position in target:
                            self.assertTrue(document.target_ids[position])


class ManifestAuditTests(unittest.TestCase):
    def test_manifest_counts_hashes_and_documents(self):
        import tomllib
        from paper_experiments.datasets import audit_corpus
        manifest = tomllib.loads(Path('data/benchmarks/manifest.toml').read_text())
        for name in ('textberg', 'mac_test', 'opus_books'):
            with self.subTest(corpus=name):
                if not Path(manifest[name]['path']).exists():
                    self.skipTest('corpus not present')
                observed = audit_corpus(name, manifest[name])
                self.assertEqual(observed['documents'], manifest[name]['documents'])
                self.assertEqual(observed['source_sentences'], manifest[name]['source_sentences'])
                self.assertEqual(observed['target_sentences'], manifest[name]['target_sentences'])
                self.assertEqual(observed['gold_pairs'], manifest[name]['gold_pairs'])
                self.assertEqual(observed['gold_null'], manifest[name]['gold_null'])

    def test_checksum_failure_is_reported_before_loading(self):
        import tempfile
        from paper_experiments.datasets import audit_corpus
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'file'
            path.write_text('different')
            table = {'path': tmp, 'files': {str(path): '0' * 64}}
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                audit_corpus('textberg', table)


class OriginalIdRoundTripTests(unittest.TestCase):
    def test_every_xml_gold_link_round_trips_to_source_ids(self):
        import xml.etree.ElementTree as ET
        mac = Path('data/MAC-Test/mac-main/test/intertext')
        opus = Path('data/OPUS')
        for root, loader, kind in ((mac, load_mac, 'mac'), (opus, load_opus, 'opus')):
            with self.subTest(corpus=kind):
                if not root.exists():
                    self.skipTest('corpus not present')
                for doc in loader(root):
                    if kind == 'mac':
                        group = ET.parse(root / f'test-anno.{doc.id}_zh.{doc.id}_en.xml').getroot()
                    else:
                        pair, title = doc.id.split('/')
                        groups = ET.parse(root / f'{pair}.xml').getroot().iter('linkGrp')
                        group = next(g for g in groups if title in g.attrib['fromDoc'])
                    original = []
                    for link in group.iter('link'):
                        left, right = link.attrib['xtargets'].split(';')
                        if kind == 'mac':
                            left, right = right, left
                        original.append((tuple(left.split()), tuple(right.split())))
                    restored = [(tuple(doc.source_ids[i] for i in left),
                                 tuple(doc.target_ids[i] for i in right))
                                for left, right in doc.gold]
                    self.assertEqual(restored, original, doc.id)

    def test_textberg_line_indices_are_original_ids(self):
        root = Path('data/Text-Berg/bertalign-main/text+berg')
        if not root.exists():
            self.skipTest('corpus not present')
        for doc in load_textberg(root):
            self.assertEqual(doc.source_ids, tuple(map(str, range(len(doc.source)))))
            self.assertEqual(doc.target_ids, tuple(map(str, range(len(doc.target)))))
