import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from paper_experiments.config_io import load_config
from paper_experiments.systems import align_prepared


class SystemTests(unittest.TestCase):
    def test_sentalign_uses_isolated_worker_when_requested(self):
        with patch('paper_experiments.sentalign_worker.align_isolated', return_value=[((0,),(0,))]) as worker:
            result=align_prepared('sentalign',['a'],['b'],None,{},{},sentalign_python='/python',parameters={'num_proc':1})
        self.assertEqual(result.pairs,[((0,),(0,))])
        self.assertEqual(worker.call_args.kwargs['python_executable'],'/python')

    def test_chainalign_prepared_uses_sentence_positions(self):
        config=load_config(Path('configs/chainalign/parallel.toml'))
        vectors={1:np.array([[1.,0.]])}
        result=align_prepared('chainalign',['a'],['b'],config,vectors,vectors)
        self.assertEqual(result.pairs,[((0,),(0,))])
        self.assertEqual(result.metadata['counts']['pairs'],1)

    def test_p0_and_benchmark_settings_differ_only_in_input_selection(self):
        from paper_experiments.runner import read_effective, compare_effective
        names=['chainalign','bertalign','sentalign','vecalign-labse','vecalign-laser']
        for name in names:
            with self.subTest(system=name):
                a=read_effective(Path('configs/experiments/p0/exp01')/(name+'.toml'))
                b=read_effective(Path('configs/experiments/exp01')/(name+'.toml'))
                self.assertEqual(set(compare_effective(a,b)), {'corpus','documents'})
                self.assertEqual(a['documents'], ['short'])
                if a['encoder'] != 'laser':
                    self.assertEqual(a['alignment']['embedding']['revision'],
                                     '836121a0533e5664b21c7aacc5d22951f2b8b25b')
