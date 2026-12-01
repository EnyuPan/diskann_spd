import argparse
import re
import struct
from pathlib import Path

import numpy as np


DEFAULT_DATASET = Path(__file__).with_name("wiki-100k.txt")
DEFAULT_OUTPUT = Path(__file__).with_name("wiki-100k-google-news.fvecs")
DEFAULT_VOCAB_OUTPUT = Path(__file__).with_name("wiki-100k-google-news.words.txt")


def read_words(dataset_path):
    words = []
    with open(dataset_path, encoding="utf-8") as dataset:
        for line in dataset:
            line = line.strip()
            if (
                not line
                or line.startswith("#")
                or line.startswith("Wiktionary:Frequency lists/")
                or re.fullmatch(r"\d+\s*-\s*\d+", line)
            ):
                continue
            fields = line.split()
            if len(fields) != 1:
                raise ValueError(f"Expected one word per line in {dataset_path}: {line!r}")
            words.append(fields[0])
    return words


def write_fvecs(words, keyed_vectors, output_path, vocab_path):
    dimension = keyed_vectors.vector_size
    in_vocabulary = [word for word in words if word in keyed_vectors]
    if not in_vocabulary:
        raise ValueError("No dataset words were found in the pre-trained model vocabulary")

    output_path = Path(output_path)
    vocab_path = Path(vocab_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    vocab_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "wb") as fvecs, open(vocab_path, "w", encoding="utf-8") as vocab:
        for word in in_vocabulary:
            vector = np.asarray(keyed_vectors[word], dtype="<f4")
            if vector.shape != (dimension,):
                raise ValueError(
                    f"Expected a {dimension}-dimensional vector for {word!r}, "
                    f"got shape {vector.shape}"
                )
            if not np.isfinite(vector).all():
                raise ValueError(f"Non-finite values in the vector for {word!r}")
            fvecs.write(struct.pack("<i", dimension))
            fvecs.write(vector.tobytes())
            vocab.write(f"{word}\n")

    return len(in_vocabulary)


def main():
    parser = argparse.ArgumentParser(
        description="Extract wiki-100k word vectors from Google's binary Word2Vec model."
    )
    parser.add_argument(
        "--model",
        default="GoogleNews-vectors-negative300.bin",
        help="Path to the uncompressed Google News Word2Vec binary",
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--vocab-output", type=Path, default=DEFAULT_VOCAB_OUTPUT)
    args = parser.parse_args()

    from gensim.models import KeyedVectors

    print(f"Loading Word2Vec model: {args.model}")
    model = KeyedVectors.load_word2vec_format(args.model, binary=True)
    words = read_words(args.dataset)
    written = write_fvecs(words, model, args.output, args.vocab_output)

    print(f"Dataset words: {len(words)}")
    print(f"Vectors written: {written} (out of vocabulary: {len(words) - written})")
    print(f"fvecs: {args.output}")
    print(f"Row-to-word mapping: {args.vocab_output}")


if __name__ == "__main__":
    main()
