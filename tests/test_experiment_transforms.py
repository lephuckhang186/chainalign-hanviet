import unittest
import json
from pathlib import Path
from paper_experiments.datasets import Document, load_textberg
from paper_experiments.transforms import insert_sentences, reorder_documents


class TransformTests(unittest.TestCase):
    def test_insertion_preserves_group_across_cut(self):
        doc = Document('a', ('s0', 's1', 's2', 's3'), ('t0',), (((1, 2), (0,)),))
        result = insert_sentences(doc, ('x', 'y'), 0.5, 0.5)
        self.assertEqual(result.document.source, ('s0', 's1', 'x', 'y', 's2', 's3'))
        self.assertEqual(result.document.gold, (((1, 4), (0,)), ((2,), ()), ((3,), ())))
        self.assertEqual(result.new_to_old, (0, 1, None, None, 2, 3))
        self.assertEqual(tuple(result.document.source_ids[i] for i in result.old_to_new), doc.source_ids)
        self.assertEqual(result.document.target_ids, doc.target_ids)
        self.assertEqual(len(set(result.document.source_ids)), 6)
        self.assertEqual(insert_sentences(doc, (), 0, 0.25).document, doc)
        with self.assertRaises(ValueError):
            insert_sentences(doc, (), 0.5, 0.5)

    def test_reordering_changes_target_offsets_only(self):
        a = Document('a', ('a0',), ('A', 'AA'), (((0,), (0, 1)),))
        b = Document('b', ('b0',), ('B',), (((0,), (0,)),))
        result = reorder_documents([a, b], ('b', 'a'))
        self.assertEqual(result.target, ('B', 'A', 'AA'))
        self.assertEqual(result.gold, (((0,), (1, 2)), ((1,), (0,))))
        self.assertEqual([json.loads(x) for x in result.source_ids], [['a', '0'], ['b', '0']])
        self.assertEqual([json.loads(x) for x in result.target_ids], [['b', '0'], ['a', '0'], ['a', '1']])
        with self.assertRaises(ValueError):
            reorder_documents([a, b], ('a', 'a'))

    def test_textberg_reordering_preserves_all_gold_groups(self):
        root = Path('data/Text-Berg/bertalign-main/text+berg')
        if not root.exists():
            self.skipTest('Text+Berg dataset is not present')
        documents = load_textberg(root)
        result = reorder_documents(documents, ('003', '001', '005', '002', '007', '004', '006'))
        self.assertEqual((len(result.source), len(result.target)), (991, 1011))
        source_refs = [tuple(json.loads(item)) for item in result.source_ids]
        target_refs = [tuple(json.loads(item)) for item in result.target_ids]
        expected = {
            (tuple((doc.id, doc.source_ids[i]) for i in left),
             tuple((doc.id, doc.target_ids[i]) for i in right))
            for doc in documents for left, right in doc.gold
        }
        actual = {
            (tuple(source_refs[i] for i in left), tuple(target_refs[i] for i in right))
            for left, right in result.gold
        }
        self.assertEqual(actual, expected)
