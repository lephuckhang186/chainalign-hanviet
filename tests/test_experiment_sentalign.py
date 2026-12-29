"""Checks for the SentAlign precomputed embedding adapter."""
import importlib.util
import unittest
from unittest.mock import patch
import numpy as np

from aligners.sentalign.aligner import align_from_embeddings


@unittest.skipUnless(importlib.util.find_spec('sentalign'), 'SentAlign reference environment not installed')
class SentAlignPrecomputedTests(unittest.TestCase):
    def test_whitespace_in_input_matches_prepared_vectors(self):
        spans = {1: np.eye(2, dtype=np.float32)}
        result = align_from_embeddings(
            [' first ', '\tsecond'], [' premier', 'deuxième '], spans, spans,
            max_concatenations=1, path_backend='python', num_proc=1,
        )
        self.assertEqual(result, [((0,), (0,)), ((1,), (1,))])

    def test_no_model_load_and_valid_shape(self):
        source = ['First sentence.', 'Second sentence.']
        target = ['Première phrase.', 'Deuxième phrase.']
        spans = {1: np.eye(2, dtype=np.float32),
                 2: np.array([[-1., 0.]], dtype=np.float32)}
        with patch('sentalign.scoring.embedding.EmbeddingScorer._encode', side_effect=AssertionError('encoded')):
            result = align_from_embeddings(source, target, spans, spans, path_backend='python', num_proc=1)
            reference = align_from_embeddings(source, target, spans, spans, path_backend='python',
                                              num_proc=1, independent_path=False)
        self.assertEqual(result, [((0,), (0,)), ((1,), (1,))])
        self.assertEqual(result, reference)

    def test_paper_2023_auto_keeps_small_documents_unsplit_above_node_delimiter(self):
        source = ['source alpha', 'source beta', 'source gamma', 'source delta']
        target = ['target alpha', 'target beta', 'target gamma', 'target delta']
        vectors = {1: np.eye(4, dtype=np.float32),
                   2: np.tile(np.array([[1., 0., 0., 0.]], dtype=np.float32), (3, 1)),
                   3: np.tile(np.array([[1., 0., 0., 0.]], dtype=np.float32), (2, 1)),
                   4: np.array([[1., 0., 0., 0.]], dtype=np.float32)}
        result, trace = align_from_embeddings(
            source, target, vectors, vectors, diagnostics=True, path_backend='python', num_proc=1,
            anchoring_delimiter=1,
        )
        reference = align_from_embeddings(
            source, target, vectors, vectors, path_backend='python', num_proc=1,
            anchoring_delimiter=1, independent_path=False,
        )
        self.assertEqual(trace['anchors'], [])
        self.assertEqual(trace['anchoring']['strategy'], 'none')
        self.assertEqual(result, reference)

    def test_file_anchor_splits_document_and_matches_reference(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        source = [f'source sentence {i}' for i in range(6)]
        target = [f'target sentence {i}' for i in range(6)]
        vectors = {1: np.eye(6, dtype=np.float32),
                   2: np.tile(np.array([[1., 0., 0., 0., 0., 0.]], dtype=np.float32), (5, 1)),
                   3: np.tile(np.array([[1., 0., 0., 0., 0., 0.]], dtype=np.float32), (4, 1)),
                   4: np.tile(np.array([[1., 0., 0., 0., 0., 0.]], dtype=np.float32), (3, 1))}
        with TemporaryDirectory() as directory:
            anchor_file = Path(directory) / 'anchors.tsv'
            anchor_file.write_text('3\t3\n', encoding='utf-8')
            options = dict(path_backend='python', num_proc=1, anchors=f'file:{anchor_file}')
            result, trace = align_from_embeddings(source, target, vectors, vectors,
                                                  diagnostics=True, **options)
            reference = align_from_embeddings(source, target, vectors, vectors,
                                              independent_path=False, **options)
        self.assertEqual(trace['anchors'], [[3, 3]])
        self.assertEqual(result, reference)
        source_seen = [position for left, _ in result for position in left]
        target_seen = [position for _, right in result for position in right]
        self.assertEqual(sorted(source_seen), list(range(len(source))))
        self.assertEqual(sorted(target_seen), list(range(len(target))))
        self.assertEqual(len(source_seen), len(set(source_seen)))
        self.assertEqual(len(target_seen), len(set(target_seen)))

    def test_test_threshold_activates_legacy_greedy_and_matches_reference(self):
        source = ['same repeated source sentence'] * 50
        target = ['same repeated target sentence'] * 50
        angles = np.linspace(-1.1, 1.1, 50, dtype=np.float32)
        vectors = {1: np.column_stack((np.cos(angles), np.sin(angles))).astype(np.float32),
                   2: np.tile(np.array([[1., 0.]], dtype=np.float32), (49, 1)),
                   3: np.tile(np.array([[1., 0.]], dtype=np.float32), (48, 1)),
                   4: np.tile(np.array([[1., 0.]], dtype=np.float32), (47, 1))}
        options = dict(path_backend='python', num_proc=1, anchoring_delimiter=500,
                       maximum_length_gale_church=2)
        result, trace = align_from_embeddings(source, target, vectors, vectors,
                                              diagnostics=True, **options)
        reference, reference_trace = align_from_embeddings(
            source, target, vectors, vectors, independent_path=False, diagnostics=True, **options)
        self.assertTrue(trace['anchors'])
        self.assertEqual(trace['anchoring']['strategy'], 'legacy-greedy')
        self.assertEqual(trace['anchors'], [anchor for anchor in reference_trace['anchors'][:-1]])
        self.assertEqual(result, reference)

    def test_local_path_does_not_call_reference_anchor_or_postprocess(self):
        from sentalign.aligner import Aligner
        from sentalign.legacy import align_anchors

        source = ['First sentence.', 'Second sentence.']
        target = ['Première phrase.', 'Deuxième phrase.']
        spans = {1: np.eye(2, dtype=np.float32),
                 2: np.array([[-1., 0.]], dtype=np.float32)}
        with patch.object(Aligner, 'find_anchors', side_effect=AssertionError('reference anchor selection used')):
            with patch.object(align_anchors, 'postprocess_path', side_effect=AssertionError('reference postprocess used')):
                result = align_from_embeddings(source, target, spans, spans,
                                               path_backend='python', num_proc=1)
        self.assertEqual(result, [((0,), (0,)), ((1,), (1,))])

    def test_rejects_incorrect_number_of_span_vectors(self):
        source = ['one', 'two']
        spans = {1: np.ones((1, 2)), 2: np.ones((1, 2))}
        with self.assertRaisesRegex(ValueError, 'span size 1'):
            align_from_embeddings(source, source, spans, spans, path_backend='python', num_proc=1)


class SentAlignNullNormalizationTests(unittest.TestCase):
    def test_adjacent_links_absorb_a_null_sentence_only_once(self):
        from aligners.sentalign.core import postprocess_path

        preferred = np.array([1., 0.], dtype=np.float32)
        single = np.array([.5, .5], dtype=np.float32)
        path, _ = postprocess_path(
            '[0:0]\n[:1]\n[1:2]\n', {}, 2, 3,
            {0: 'left', 1: 'right'}, {0: 'one', 1: 'extra', 2: 'two'},
            {'left': preferred, 'right': preferred},
            {'one': single, 'two': single, 'one extra': preferred, 'extra two': preferred},
            .4,
        )
        self.assertEqual(path, '[0:0,1]\n[1:2]\n')

    def test_repeated_chunk_nulls_are_removed_without_changing_links(self):
        from aligners.sentalign.aligner import normalize_chunk_nulls
        raw = [((0,), (0,)), ((0,), ()), ((), (0,)), ((1,), ()),
               ((1,), ()), ((2,), (1,))]
        self.assertEqual(normalize_chunk_nulls(raw), [((0,), (0,)), ((1,), ()), ((2,), (1,))])

    def test_conflicting_bilingual_links_remain_an_error(self):
        from aligners.sentalign.aligner import normalize_chunk_nulls
        with self.assertRaisesRegex(ValueError, 'reused'):
            normalize_chunk_nulls([((0,), (0,)), ((0,), (1,))])

    @unittest.skipUnless(importlib.util.find_spec('sentalign'), 'SentAlign reference environment not installed')
    def test_postprocess_port_matches_pinned_reference_for_multisentence_and_skip_path(self):
        from aligners.sentalign.core import postprocess_path
        from sentalign.legacy.align_anchors import postprocess_path as reference_postprocess

        source = {0: 'source alpha', 1: 'source beta', 2: 'source gamma'}
        target = {0: 'target alpha', 1: 'target beta'}
        source_embeddings = {
            'source alpha': np.array([1., 0.], dtype=np.float32),
            'source beta': np.array([0., 1.], dtype=np.float32),
            'source gamma': np.array([1., 1.], dtype=np.float32) / np.sqrt(2),
            'source alpha source beta': np.array([1., 1.], dtype=np.float32) / np.sqrt(2),
        }
        target_embeddings = {
            'target alpha': np.array([1., 0.], dtype=np.float32),
            'target beta': np.array([0., 1.], dtype=np.float32),
        }
        path = '[0,1:0]\n[2:]\n[:1]\n'
        args = (path, {}, 3, 2, source, target, source_embeddings, target_embeddings, .4)
        self.assertEqual(postprocess_path(*args), reference_postprocess(*args))


class SentAlignSpanPreparationTests(unittest.TestCase):
    def test_preparation_uses_reference_span_text_order(self):
        from aligners.sentalign.aligner import prepare_spans
        class Encoder:
            def encode(self, texts):
                self.texts = list(texts)
                return np.tile(np.array([[3.,4.]], dtype=np.float32), (len(texts),1))
        encoder = Encoder()
        result = prepare_spans([' one ', '', 'two'], 2, encoder)
        self.assertEqual(encoder.texts, ['one','BLANK_LINE','two','one BLANK_LINE','BLANK_LINE two'])
        self.assertEqual(result[1].shape, (3,2))
        self.assertEqual(result[2].shape, (2,2))
        np.testing.assert_allclose(np.linalg.norm(result[1],axis=1), 1.)

    def test_isolated_worker_gets_vectors_and_options(self):
        import json
        from pathlib import Path
        from types import SimpleNamespace
        from paper_experiments.sentalign_worker import align_isolated
        def fake_run(command, **kwargs):
            data = json.loads(Path(command[-3]).read_text())
            self.assertEqual(data['parameters']['score_cutoff'], .4)
            with np.load(command[-2]) as arrays:
                np.testing.assert_array_equal(arrays['s_1'], [[1.,0.]])
            Path(command[-1]).write_text('[[[0],[0]]]')
            return SimpleNamespace(returncode=0, stderr='', stdout='')
        with patch('subprocess.run', side_effect=fake_run):
            pairs=align_isolated(['a'],['b'],{1:np.array([[1.,0.]])},{1:np.array([[1.,0.]])},
                                 python_executable='python', score_cutoff=.4)
        self.assertEqual(pairs,[((0,),(0,))])
