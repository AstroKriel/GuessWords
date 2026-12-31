## { SCRIPT

##
## === DEPENDENCIES
##

## stdlib
import json
import sys

from pathlib import Path

## third-party
import numpy

from scipy import stats as scipy_stats

##
## === PROGRAM MAIN
##


def main() -> None:
    """
    Compare the vectors with people's ratings: `check_against_people.py <data-dir> <ratings>...`.

    A ratings file has a word pair and a score per line, such as WordSim-353 or SimLex-999. The
    result is a rank correlation: 1 means the vectors order the pairs exactly as people do.
    """
    data_dir = Path(sys.argv[1])
    words = json.loads((data_dir / "words.json").read_text())
    word_ids = {_word: _index for _index, _word in enumerate(words)}
    vectors = numpy.load(data_dir / "vectors.npz")["vectors"]
    for ratings_path in sys.argv[2:]:
        closeness: list[float] = []
        ratings: list[float] = []
        for line in Path(ratings_path).read_text().splitlines():
            columns = line.lower().split("\t")
            line_is_rating = not line.startswith("#") and len(columns) >= 3
            if line_is_rating and columns[0] in word_ids and columns[1] in word_ids:
                first_vector = vectors[word_ids[columns[0]]]
                second_vector = vectors[word_ids[columns[1]]]
                closeness.append(float(first_vector @ second_vector))
                ratings.append(float(columns[2]))
        correlation = scipy_stats.spearmanr(closeness, ratings).statistic
        print(f"{Path(ratings_path).name}: {correlation:.2f} over {len(ratings)} pairs")


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
