## { SCRIPT

##
## === DEPENDENCIES
##

## stdlib
import base64
import csv
import json
import sys

from pathlib import Path

## third-party
import numpy

## local
from guess_words import choose_rounds, load_articles

##
## === SETTINGS
##

NUM_GAME_WORDS = 24_000

##
## === PROGRAM MAIN
##


def save_records(
    *,
    records: list[list[str]],
    output_path: Path,
) -> None:
    """Save a JSON array with one record per line."""
    lines = [json.dumps(_record, ensure_ascii=False) for _record in records]
    file_text = "[\n" + ",\n".join(lines) + "\n]\n"
    output_path.write_text(file_text, encoding="utf-8")


def main() -> None:
    """
    Save what the game loads: `build_game_data.py <corpus-path> <data-dir> <game-dir>`.

    The pages and hidden words in `chosen_rounds.csv` were picked by eye from the suggestions of
    `choose_rounds.list_rounds`; this looks up their sentences again.
    """
    corpus_path, data_dir, game_dir = (Path(_arg) for _arg in sys.argv[1:4])
    words: list[str] = json.loads((data_dir / "words.json").read_text())
    vectors = numpy.load(data_dir / "vectors.npz")["vectors"]
    ## 1 byte per number keeps the download small; the game rescales each vector to length 1
    scales = numpy.abs(vectors).max(axis=1, keepdims=True)
    small_vectors = numpy.round(vectors / scales * 127).astype(numpy.int8)
    save_records(
        records=[
            [_word, base64.b64encode(_vector.tobytes()).decode()]
            for _word, _vector in zip(
                words[:NUM_GAME_WORDS],
                small_vectors[:NUM_GAME_WORDS],
                strict=True,
            )
        ],
        output_path=game_dir / "words.json",
    )
    word_ids = {_word: _index for _index, _word in enumerate(words[:NUM_GAME_WORDS])}
    with (data_dir / "chosen_rounds.csv").open(encoding="utf-8") as chosen_file:
        chosen_answers = {_row["title"]: _row["answer"] for _row in csv.DictReader(chosen_file)}
    records: dict[str, list[str]] = {}
    for article in load_articles.load_leads(corpus_path):
        if article.title not in chosen_answers or article.title in records:
            continue
        for possible_round in choose_rounds.list_rounds(
            article,
            word_ids=word_ids,
            vectors=vectors,
        ):
            if possible_round.answer == chosen_answers[article.title]:
                records[article.title] = [
                    choose_rounds.tidy_text(article.title),
                    possible_round.before,
                    possible_round.answer,
                    possible_round.after,
                ]
                break
    missing_titles = sorted(set(chosen_answers) - set(records))
    if missing_titles:
        raise ValueError(
            f"no sentence found for {missing_titles}; change their rows in `chosen_rounds.csv`.",
        )
    save_records(
        records=list(records.values()),
        output_path=game_dir / "rounds.json",
    )
    print(f"{len(records)} rounds and {len(word_ids)} words saved to {game_dir}")


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
