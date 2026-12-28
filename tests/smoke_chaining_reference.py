"""Compare both Chain implementations on candidates seeded from the existing sample."""
import json
from pathlib import Path

from aligners.chainalign.chaining import maximum_weight_chain
from chainalign_cli.config_io import load_config
from encoders.sentence import LabseEncoder, build_span_embeddings
from chainalign_cli.io import read_sentences
from aligners.chainalign.seeding import generate_seed_edges
from chaining_reference import exhaustive_chain, validate_chain


def main() -> None:
    config_path = Path("configs/chainalign/parallel.toml")
    config = load_config(config_path)
    source, _ = read_sentences(Path("data/test/dvsktt_source.jsonl"))
    target, _ = read_sentences(Path("data/test/dvsktt_target.jsonl"))
    encoder = LabseEncoder(config)
    source_spans = build_span_embeddings(source, config.seed.max_total_sentences, encoder)
    target_spans = build_span_embeddings(target, config.seed.max_total_sentences, encoder)
    edges = generate_seed_edges(source, target, source_spans, target_spans, config.seed)
    reference = exhaustive_chain(edges)
    sparse = maximum_weight_chain(edges)
    for chain in (reference, sparse):
        validate_chain(edges, chain)
    if abs(reference.score - sparse.score) > 1e-9:
        raise AssertionError(f"DP score {reference.score} differs from sparse score {sparse.score}")
    print(json.dumps({
        "config": str(config_path),
        "source_sentences": len(source),
        "target_sentences": len(target),
        "seed_edges": len(edges),
        "empty_seed": not edges,
        "dp_score": reference.score,
        "sparse_score": sparse.score,
        "dp_anchors": len(reference.anchors),
        "sparse_anchors": len(sparse.anchors),
        "both_chains_valid": True,
    }, indent=2))


if __name__ == "__main__":
    main()
