"""Count operations at increasing edge counts without timing thresholds."""
import random
import unittest

from aligners.chainalign.chaining import ChainOperationCounts, maximum_weight_chain
from chaining_reference import exhaustive_chain
from test_chainalign_chaining import make_edge


class ChainComplexityTests(unittest.TestCase):
    def test_counts_on_shuffled_adjacent_edges(self) -> None:
        print("\nE DP_pairs heap_push heap_pop Fenwick_update Fenwick_query")
        for size in (32, 64, 128, 256):
            with self.subTest(size=size):
                edges = [make_edge(i, i, 1, 1, 1.0) for i in range(size)]
                random.Random(42).shuffle(edges)
                pairs: list[int] = []
                counts = ChainOperationCounts()
                reference = exhaustive_chain(edges, pair_counts=pairs)
                sparse = maximum_weight_chain(edges, counts=counts)
                self.assertEqual(sparse, reference)
                self.assertEqual(sparse, maximum_weight_chain(edges))
                self.assertEqual(pairs, [size * (size - 1) // 2])
                self.assertEqual(counts.heap_pushes, size)
                self.assertEqual(counts.heap_pops, size - 1)
                self.assertTrue(0 < counts.fenwick_update_visits <= (size - 1) * size.bit_length())
                self.assertTrue(0 < counts.fenwick_query_visits <= size * size.bit_length())
                print(size, pairs[0], counts.heap_pushes, counts.heap_pops,
                      counts.fenwick_update_visits, counts.fenwick_query_visits)
