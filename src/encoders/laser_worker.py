"""Run the LASER2 LSTM encoder on SentencePiece-tokenized spans."""

import sys
from pathlib import Path

import unicodedata


def tokenize(lines, tokenizer):
    from sacremoses import MosesPunctNormalizer
    normalizer = MosesPunctNormalizer('en', perl_parity=True)
    normalizer.substitutions[21] = ('‘', '"')
    normalizer.substitutions[22] = ('‚', '"')
    texts = []
    for line in lines:
        text = ''.join(' ' if unicodedata.category(char).startswith('C') else char for char in line.strip())
        texts.append(normalizer.normalize(text).lower())
    return [" ".join(tokenizer.encode(text, out_type=str)) for text in texts]


def main():
    mode, input_path, output_path, model = sys.argv[1:]
    lines = Path(input_path).read_text(encoding="utf-8").splitlines()
    if mode == "tokenize":
        import sentencepiece
        processor = sentencepiece.SentencePieceProcessor(model_file=model)
        Path(output_path).write_text("\n".join(tokenize(lines, processor)) + "\n", encoding="utf-8")
    elif mode == "encode":
        from laserembeddings.embedding import BPESentenceEmbedding
        vectors = BPESentenceEmbedding(model, cpu=True).embed_bpe_sentences(lines)
        vectors.astype("<f4").tofile(output_path)
    else:
        raise ValueError(f"unknown worker mode: {mode}")


if __name__ == "__main__":
    main()
