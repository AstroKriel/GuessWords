## { MODULE

##
## === DEPENDENCIES
##

## third-party
import numpy

from scipy import sparse
from scipy.sparse import linalg as sparse_linalg

##
## === STEP 1: COUNT NEIGHBOURS
##


def count_neighbours(
    *,
    text_ids: numpy.ndarray,
    num_words: int,
    window: int,
    chunk_size: int = 8_000_000,
) -> sparse.csr_matrix:
    """
    Count how often each word appears near each other word.

    Entry (i, j) grows by 1 when word j is right next to word i, by 1/2 when it is two words
    away, and so on out to `window`. This table is everything the vectors will ever know.
    """
    counts = sparse.csr_matrix((num_words, num_words), dtype=numpy.float32)
    for distance in range(1, window + 1):
        left_ids = text_ids[:-distance]
        right_ids = text_ids[distance:]
        for start in range(0, len(left_ids), chunk_size):
            left_chunk = left_ids[start : start + chunk_size]
            right_chunk = right_ids[start : start + chunk_size]
            pair_is_known = (left_chunk >= 0) & (right_chunk >= 0)
            weights = numpy.full(pair_is_known.sum(), 1 / distance, dtype=numpy.float32)
            counts += sparse.csr_matrix(
                (weights, (left_chunk[pair_is_known], right_chunk[pair_is_known])),
                shape=(num_words, num_words),
            )
    return (counts + counts.T).tocsr()


##
## === STEP 2: WEIGH BY SURPRISE
##


def weigh_by_surprise(
    counts: sparse.csr_matrix,
    *,
    smoothing: float = 0.75,
) -> sparse.csr_matrix:
    """
    Replace each count with how surprising it is: log(observed / expected by chance).

    "The" is near everything, so being near "the" says nothing and scores about 0. "Orbit" near
    "planet" is far above chance and scores high. Below-chance pairs are set to 0. This is known
    as positive pointwise mutual information; `smoothing` stops rare words from scoring too high.
    """
    row_totals = numpy.asarray(counts.sum(axis=1)).ravel()
    smoothed_totals = row_totals**smoothing
    column_shares = smoothed_totals / smoothed_totals.sum()
    entries = counts.tocoo()
    expected_counts = row_totals[entries.row] * column_shares[entries.col]
    surprise = numpy.log(entries.data / expected_counts)
    surprise_matrix = sparse.csr_matrix(
        (surprise.clip(min=0).astype(numpy.float32), (entries.row, entries.col)),
        shape=counts.shape,
    )
    surprise_matrix.eliminate_zeros()
    return surprise_matrix


##
## === STEP 3: CONDENSE
##


def condense(
    surprise_matrix: sparse.csr_matrix,
    *,
    num_dimensions: int,
    strength_power: float = 0.5,
) -> numpy.ndarray:
    """
    Squeeze each word's long row of surprises into a short vector of length 1.

    A singular value decomposition finds the few directions that explain most of the table, so
    words with similar neighbours end up pointing the same way even if they never meet.
    `strength_power` sets how much the strongest directions dominate: 1 fully, 0 not at all.
    """
    directions, strengths, _ = sparse_linalg.svds(
        surprise_matrix,
        k=num_dimensions,
        rng=0,
    )
    vectors = directions * strengths**strength_power  # pyright: ignore[reportOperatorIssue]
    lengths = numpy.linalg.norm(
        vectors,
        axis=1,
        keepdims=True,
    )
    return (vectors / lengths.clip(min=1e-9)).astype(numpy.float32)


## } MODULE
