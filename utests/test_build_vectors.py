## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

## local
from guess_words import build_vectors
from guess_words.load_articles import GAP_ID

##
## === TEST SUITE
##


class TestCountNeighbours_Weights(unittest.TestCase):

    def test_weight_falls_with_distance(
        self,
    ):
        counts = build_vectors.count_neighbours(
            text_ids=numpy.array([0, 1, 2, GAP_ID, 0], dtype=numpy.int32),
            num_words=3,
            window=2,
        ).toarray()
        ## the last 0 is 2 places from 2, across the gap
        expected_counts = [[0, 1, 1], [1, 0, 1], [1, 1, 0]]
        self.assertEqual(counts.tolist(), expected_counts)


class TestCondense_Vectors(unittest.TestCase):

    def test_words_with_same_neighbours_point_the_same_way(
        self,
    ):
        ## 0 and 1 both sit between 2 and 3, and never meet; 4 and 5 only meet each other
        text_ids = numpy.array(
            [2, 0, 3, GAP_ID, 2, 1, 3, GAP_ID, 4, 5, GAP_ID] * 20,
            dtype=numpy.int32,
        )
        counts = build_vectors.count_neighbours(
            text_ids=text_ids,
            num_words=6,
            window=1,
        )
        vectors = build_vectors.condense(
            build_vectors.weigh_by_surprise(counts),
            num_dimensions=4,
        )
        numpy.testing.assert_allclose(numpy.linalg.norm(vectors, axis=1), 1, rtol=1e-5)
        self.assertGreater(vectors[0] @ vectors[1], 0.99)
        self.assertLess(abs(vectors[0] @ vectors[4]), 0.01)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
