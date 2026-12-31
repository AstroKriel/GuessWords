## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

## local
from guess_words import choose_rounds
from guess_words.load_articles import Article

##
## === TEST SUITE
##


class TestTidyText_Spacing(unittest.TestCase):

    def test_corpus_spacing_is_undone(
        self,
    ):
        tidy_text = choose_rounds.tidy_text('The city \'s " old town " ( 2 @,@ 000 people ) is well @-@ known .')
        self.assertEqual(tidy_text, 'The city\'s "old town" (2,000 people) is well-known.')


class TestListRounds_Choice(unittest.TestCase):

    def test_best_fit_comes_first_and_title_is_never_hidden(
        self,
    ):
        words = ["tree", "trunk", "leaves", "roots", "bark", "tuesday"]
        close_vector = [1.0, 0.0]
        far_vector = [0.0, 1.0]
        rounds = choose_rounds.list_rounds(
            Article(
                title="Tree",
                lead_paragraphs=("A tree has a trunk and leaves and roots and bark on any tuesday .",),
            ),
            word_ids={_word: _index for _index, _word in enumerate(words)},
            vectors=numpy.array([close_vector] * 5 + [far_vector]),
            rank_range=(0, 6),
        )
        answers = [_round.answer for _round in rounds]
        self.assertNotIn("tree", answers)
        self.assertEqual(answers[-1], "tuesday")
        self.assertEqual(rounds[-1].after, ".")


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
