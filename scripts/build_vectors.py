## { SCRIPT

##
## === DEPENDENCIES
##

## stdlib
import json
import sys
import time

from pathlib import Path

## third-party
import numpy

## local
from guess_words import build_vectors, find_phrases
from guess_words import load_articles

##
## === SETTINGS
##

MIN_WORD_COUNT = 60
NUM_VOCABULARY = 30_000
WINDOW = 5
NUM_DIMENSIONS = 128
STRENGTH_POWER = 0.25

##
## === PROGRAM MAIN
##


def main() -> None:
    """Turn a text file into word vectors: `build_vectors.py <corpus-path> <output-dir>`."""
    corpus_path, output_dir = Path(sys.argv[1]), Path(sys.argv[2])
    start_time = time.time()
    words, text_ids = load_articles.encode_corpus(
        corpus_path=corpus_path,
        min_count=MIN_WORD_COUNT,
    )
    print(f"{len(words)} words in {len(text_ids)} tokens ({time.time() - start_time:.0f} s)")
    phrase_pairs = find_phrases.find_phrases(
        words=words,
        text_ids=text_ids,
        num_common_words=150,
        min_count=150,
        min_score=30,
    )
    words, text_ids = find_phrases.join_phrases(
        words=words,
        text_ids=text_ids,
        phrase_pairs=phrase_pairs,
    )
    words, text_ids, word_counts = find_phrases.keep_most_common(
        words=words,
        text_ids=text_ids,
        num_kept=NUM_VOCABULARY,
    )
    print(f"{len(phrase_pairs)} phrases found ({time.time() - start_time:.0f} s)")
    neighbour_counts = build_vectors.count_neighbours(
        text_ids=text_ids,
        num_words=len(words),
        window=WINDOW,
    )
    surprise_matrix = build_vectors.weigh_by_surprise(neighbour_counts)
    print(f"{surprise_matrix.nnz} surprising pairs ({time.time() - start_time:.0f} s)")
    vectors = build_vectors.condense(
        surprise_matrix,
        num_dimensions=NUM_DIMENSIONS,
        strength_power=STRENGTH_POWER,
    )
    numpy.savez(
        output_dir / "vectors.npz",
        vectors=vectors,
        word_counts=word_counts,
    )
    (output_dir / "words.json").write_text(json.dumps(words), encoding="utf-8")
    print(f"vectors saved ({time.time() - start_time:.0f} s)")


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
