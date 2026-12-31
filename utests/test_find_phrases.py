## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

## local
from guess_words import find_phrases
from guess_words.load_articles import GAP_ID

##
## === TEST SUITE
##


class TestFindPhrases_Pairs(unittest.TestCase):

    def test_repeated_pair_is_found_and_joined(
        self,
    ):
        words = ["the", "new", "york", "cat"]
        text_ids = numpy.array([0, 1, 2, GAP_ID, 3, 0, 1, 2, 0, 3, GAP_ID, 1, 2], dtype=numpy.int32)
        phrase_pairs = find_phrases.find_phrases(
            words=words,
            text_ids=text_ids,
            num_common_words=1,
            min_count=3,
            min_score=2,
        )
        self.assertEqual(phrase_pairs.tolist(), [[1, 2]])
        joined_words, joined_ids = find_phrases.join_phrases(
            words=words,
            text_ids=text_ids,
            phrase_pairs=phrase_pairs,
        )
        self.assertEqual(joined_words[-1], "new york")
        self.assertEqual(joined_ids.tolist(), [0, 4, GAP_ID, 3, 0, 4, 0, 3, GAP_ID, 4])

    def test_rare_words_become_gaps(
        self,
    ):
        kept_words, kept_ids, counts = find_phrases.keep_most_common(
            words=["a", "b", "c"],
            text_ids=numpy.array([1, 1, 0, GAP_ID, 1, 2, 2], dtype=numpy.int32),
            num_kept=2,
        )
        self.assertEqual(kept_words, ["b", "c"])
        self.assertEqual(kept_ids.tolist(), [0, 0, GAP_ID, GAP_ID, 0, 1, 1])
        self.assertEqual(counts.tolist(), [3, 2])


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
