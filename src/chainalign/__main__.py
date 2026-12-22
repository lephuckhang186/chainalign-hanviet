"""Command-line entry point for ChainAlign."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Callable, Sequence

from aligners.chainalign.config import AlignmentConfig
from encoders.sentence import LabseEncoder, SentenceEncoder
from paper_experiments.config_io import load_config

from .io import read_sentences, write_run_outputs
from .pipeline import align_sentences


EncoderFactory = Callable[[AlignmentConfig], SentenceEncoder]


def run_cli(
    argv: Sequence[str] | None = None,
    encoder_factory: EncoderFactory = LabseEncoder,
) -> int:
    parser = argparse.ArgumentParser(description="Align two sentence sequences with ChainAlign.")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    arguments = parser.parse_args(argv)

    try:
        if arguments.output_dir.exists():
            raise ValueError(f"output directory already exists: {arguments.output_dir}")
        config = load_config(arguments.config)
        source_sentences, source_sha256 = read_sentences(arguments.source)
        target_sentences, target_sha256 = read_sentences(arguments.target)
        encoder = (
            encoder_factory(config)
            if source_sentences and target_sentences
            else None
        )
        outcome = align_sentences(
            source_sentences,
            target_sentences,
            config,
            encoder,
            source_sha256,
            target_sha256,
            str(arguments.config),
        )
        write_run_outputs(
            arguments.output_dir,
            outcome.result,
            config,
            outcome.metadata,
        )
    except (OSError, RuntimeError, ValueError) as error:
        print(f"chainalign: {error}", file=sys.stderr)
        return 2
    return 0


def main() -> None:
    raise SystemExit(run_cli())


if __name__ == "__main__":
    main()
