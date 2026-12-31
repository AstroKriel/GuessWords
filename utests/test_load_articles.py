## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import tempfile
import unittest

from pathlib import Path

## local
from guess_words import load_articles

##
## === TEST SUITE
##

CORPUS_TEXT = """ = Tree = \n \n A ""tree"" has leaves . \n \n = = Parts = = \n \n Bark is rough . \n \n = Sea = \n \n The sea is salty . \n \n = = Tides = = \n"""


class TestSplitWords_Tokens(unittest.TestCase):

    def test_sentence_end_leaves_gap(
        self,
    ):
        words = load_articles.split_words("The sun set . Birds slept .")
        self.assertEqual(words, ["the", "sun", "set", "", "birds", "slept", "", ""])

    def test_unknown_word_leaves_gap(
        self,
    ):
        self.assertEqual(load_articles.split_words("a <unk> b"), ["a", "", "b", ""])


class TestLoadArticles_Corpus(unittest.TestCase):

    def setUp(
        self,
    ):
        temporary_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_dir.cleanup)
        self.corpus_path: Path = Path(temporary_dir.name) / "corpus.csv"
        self.corpus_path.write_text(CORPUS_TEXT, encoding="utf-8")

    def test_leads_stop_at_first_section(
        self,
    ):
        articles = load_articles.load_leads(self.corpus_path)
        self.assertEqual([_article.title for _article in articles], ["Tree", "Sea"])
        self.assertEqual(articles[0].lead_paragraphs, ('A "tree" has leaves .',))

    def test_byte_ranges_cover_each_line_once(
        self,
    ):
        num_bytes = self.corpus_path.stat().st_size
        all_lines = list(load_articles.load_lines(corpus_path=self.corpus_path))
        for split_byte in range(1, num_bytes):
            first_lines = load_articles.load_lines(
                corpus_path=self.corpus_path,
                end_byte=split_byte,
            )
            second_lines = load_articles.load_lines(
                corpus_path=self.corpus_path,
                start_byte=split_byte,
            )
            self.assertEqual([*first_lines, *second_lines], all_lines)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
