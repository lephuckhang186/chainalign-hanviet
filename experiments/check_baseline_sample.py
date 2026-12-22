"""Compare the three experiment adapters on the six Han–Vietnamese pairs."""

import argparse
import importlib
import json
from pathlib import Path
import random
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np

from aligners.bertalign import aligner as bertalign
from aligners.sentalign import aligner as sentalign
from aligners.vecalign import aligner as vecalign


def vectors(texts, separator=" "):
    items = {"PAD": np.zeros(len(texts), np.float32)}
    for start in range(len(texts)):
        for end in range(start + 1, len(texts) + 1):
            vector = np.zeros(len(texts), np.float32)
            vector[start:end] = 1 / np.sqrt(end - start)
            items[separator.join(texts[start:end])] = vector
    return items


def blocks(texts, table):
    return {length: np.stack([table[" ".join(texts[i:i + length])]
                               for i in range(len(texts) - length + 1)])
            for length in range(1, 5)}


def normalize(pairs):
    return [[list(map(int, left)), list(map(int, right))] for left, right in pairs]


TRACE = {}


def check_bert(checkout, source, target, tables, embeddings, skip=-0.1):
    # The upstream package initializes LaBSE at import. Use its alignment
    # class and core with the already prepared vectors.
    package = ModuleType("bertalign")
    package.__path__ = [str(checkout / "bertalign")]
    package.model = None
    with patch.dict(sys.modules, {"bertalign": package, "bertalign.utils": ModuleType("bertalign.utils")}):
        module = importlib.import_module("bertalign.aligner")
        core = importlib.import_module("bertalign.corelib")
        reference = module.Bertalign.__new__(module.Bertalign)
        reference.max_align, reference.top_k, reference.win = 5, 3, 5
        reference.skip, reference.margin, reference.len_penalty = skip, True, True
        reference.src_lang, reference.tgt_lang = "zh", "vi"
        reference.src_num, reference.tgt_num = len(source), len(target)

        def pack(texts, table):
            rows = [
                ["PAD"] * (n - 1) + [" ".join(texts[i:i+n]) for i in range(len(texts) - n + 1)]
                for n in range(1, 5)
            ]
            return (np.array([[table[s] for s in row] for row in rows]),
                    np.array([[len(s.encode()) for s in row] for row in rows]))

        reference.src_vecs, reference.src_lens = pack(source, tables[0])
        reference.tgt_vecs, reference.tgt_lens = pack(target, tables[1])
        reference.char_ratio = reference.src_lens[0].sum() / reference.tgt_lens[0].sum()
        names = ("find_top_k_sents", "first_back_track", "find_second_search_path", "second_pass_align")
        records = {name: [] for name in names}
        wrappers = {}
        for name in names:
            original = getattr(core, name)
            def wrapped(*args, _name=name, _original=original, **kwargs):
                result = _original(*args, **kwargs)
                records[_name].append(result)
                return result
            wrappers[name] = wrapped
        with patch.multiple(core, **wrappers), patch.multiple(module, **wrappers):
            reference.align_sents()
            actual = bertalign.align(core, source, target, *embeddings, skip=skip)
        def same(a, b):
            if isinstance(a, (tuple, list)):
                return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
            return np.allclose(a, b, rtol=1e-6, atol=1e-7)
        TRACE.update({name: len(values) == 2 and same(values[0], values[1]) for name, values in records.items()})
    return actual, reference.result


def check_vec(source, target, tables, embeddings, threshold):
    from vecalign import dp_utils

    def pack(texts, table):
        return dp_utils.make_doc_embedding(
            {s: i for i, s in enumerate(table)}, np.stack(list(table.values())), texts, 4,
        )

    random.seed(42)
    np.random.seed(42)
    original = dp_utils.vecalign
    expected_stack = original(
        pack(source, tables[0]), pack(target, tables[1]), dp_utils.make_alignment_types(4),
        0.2, 7, threshold, 20000, 100,
    )
    captured = []
    def traced(*args, **kwargs):
        result = original(*args, **kwargs)
        captured.append(result)
        return result
    with patch.object(dp_utils, "vecalign", traced):
        actual = vecalign.align(source, target, *embeddings, max_size_full_dp=threshold, padding_embedding=tables[0]["PAD"])
    actual_stack = captured[0]
    for depth, expected in expected_stack.items():
        for field in ("n0", "n1", "del_penalty", "costs_1to1"):
            if field in expected and field in actual_stack[depth]:
                TRACE[f"{depth}:{field}"] = bool(np.allclose(expected[field], actual_stack[depth][field], rtol=1e-6, atol=1e-7))
    return actual, expected_stack[0]["final_alignments"]


def check_sent(source, target, tables, delimiter):
    from sentalign.api import SentAlign

    lookup = tables[0] | tables[1]

    class FixtureEncoder:
        def __init__(self, **options):
            pass

        def load(self):
            pass

        def encode(self, texts):
            return np.stack([lookup[text] for text in texts])

    embedding = SimpleNamespace(device="cpu", model_id="setu4993/LaBSE", revision=None,
                                max_sequence_length=512, batch_size=128)
    with patch("sentalign.aligner.get_encoder", return_value=FixtureEncoder):
        expected = SentAlign(compat="paper-2023", device="cpu", path_backend="python",
                             anchoring_delimiter=delimiter).align(source, target)
        actual = sentalign.align(source, target, embedding, anchoring_delimiter=delimiter)
    return actual, [(link.src, link.trg) for link in expected.links]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bertalign-checkout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--skip-case", action="store_true")
    parser.add_argument("--bert-skip", type=float, default=-0.1)
    parser.add_argument("--case", required=True, choices=(
        "bertalign", "vecalign_full", "vecalign_coarse", "sentalign", "sentalign_small_delimiter",
    ))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / "data/test"
    source, target = [[json.loads(line)["text"] for line in (root / f"dvsktt_{side}.jsonl").read_text().splitlines()]
                      for side in ("source", "target")]
    assert len(source) == len(target) == 6
    if args.real:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("sentence-transformers/LaBSE", revision="836121a0533e5664b21c7aacc5d22951f2b8b25b", device="cpu", token=False)
        model.max_seq_length = 256
        if args.skip_case:
            source = source[:3] + ["測試資料第" + str(i) + "項，描述與此文件完全無關的數學與天氣。" for i in range(8)] + source[3:]
        else:
            source = source[:1] + [source[1] + source[2]] + source[3:] + ["無關的句子。"]
        def encode(texts):
            strings = ["PAD"] + [" ".join(texts[i:j]) for i in range(len(texts)) for j in range(i+1, len(texts)+1)]
            values = model.encode(strings, normalize_embeddings=True, convert_to_numpy=True)
            return dict(zip(strings, values))
        tables = encode(source), encode(target)
    else:
        tables = vectors(source), vectors(target)
    embeddings = blocks(source, tables[0]), blocks(target, tables[1])
    cases = {
        "bertalign": lambda: check_bert(args.bertalign_checkout, source, target, tables, embeddings, args.bert_skip),
        "vecalign_full": lambda: check_vec(source, target, tables, embeddings, 300),
        "vecalign_coarse": lambda: check_vec(source, target, tables, embeddings, 3),
        "sentalign": lambda: check_sent(source, target, tables, 4000000),
        "sentalign_small_delimiter": lambda: check_sent(source, target, tables, 4),
    }
    output = {}
    for name, check in cases.items():
        if args.case and name != args.case:
            continue
        try:
            actual, expected = map(normalize, check())
            output[name] = {"match": actual == expected, "adapter": actual, "reference": expected, "intermediate": TRACE, "skip_observed": any(not left or not right for left, right in actual)}
        except Exception as exc:
            output[name] = {"match": False, "error": f"{type(exc).__name__}: {exc}"}
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output))
    return 0 if all(case["match"] for case in output.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
