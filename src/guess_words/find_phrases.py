## { MODULE

##
## === DEPENDENCIES
##

## third-party
import numpy

## local
from guess_words.load_articles import GAP_ID

##
## === FIND PHRASES
##


def find_phrases(
    *,
    words: list[str],
    text_ids: numpy.ndarray,
    num_common_words: int,
    min_count: int,
    min_score: float,
) -> numpy.ndarray:
    """
    Find word pairs that sit side by side far more often than chance; one pair of ids per row.

    The score is how many times more often the pair occurs than it would if its two words were
    scattered at random. Pairs with one of the most common words ("of", "the") are skipped.
    """
    num_words = len(words)
    first_ids = text_ids[:-1].astype(numpy.int64)
    second_ids = text_ids[1:].astype(numpy.int64)
    pair_is_usable = (first_ids >= num_common_words) & (second_ids >= num_common_words)
    pair_codes = first_ids[pair_is_usable] * num_words + second_ids[pair_is_usable]
    unique_codes, pair_counts = numpy.unique(pair_codes, return_counts=True)
    pair_is_frequent = pair_counts >= min_count
    unique_codes = unique_codes[pair_is_frequent]
    pair_counts = pair_counts[pair_is_frequent]
    word_counts = numpy.bincount(text_ids[text_ids != GAP_ID], minlength=num_words)
    first_ids, second_ids = numpy.divmod(unique_codes, num_words)
    expected_counts = word_counts[first_ids] * word_counts[second_ids] / word_counts.sum()
    pair_is_phrase = pair_counts / expected_counts >= min_score
    return numpy.stack([first_ids[pair_is_phrase], second_ids[pair_is_phrase]], axis=1)


def join_phrases(
    *,
    words: list[str],
    text_ids: numpy.ndarray,
    phrase_pairs: numpy.ndarray,
) -> tuple[list[str], numpy.ndarray]:
    """Replace each phrase in the text with an id of its own, so it gets its own vector."""
    num_words = len(words)
    phrase_codes = phrase_pairs[:, 0] * num_words + phrase_pairs[:, 1]
    text_codes = text_ids[:-1].astype(numpy.int64) * num_words + text_ids[1:]
    text_codes[(text_ids[:-1] == GAP_ID) | (text_ids[1:] == GAP_ID)] = GAP_ID
    phrase_index = numpy.searchsorted(phrase_codes, text_codes).clip(max=len(phrase_codes) - 1)
    phrase_starts = phrase_codes[phrase_index] == text_codes
    ## in "new york city", "new york" and "york city" overlap: the first one wins
    phrase_starts[1:] &= ~phrase_starts[:-1]
    joined_ids = text_ids.copy()
    start_positions = numpy.flatnonzero(phrase_starts)
    joined_ids[start_positions] = num_words + phrase_index[start_positions]
    joined_ids = numpy.delete(joined_ids, start_positions + 1)
    phrases = [f"{words[_first]} {words[_second]}" for _first, _second in phrase_pairs]
    return words + phrases, joined_ids


def keep_most_common(
    *,
    words: list[str],
    text_ids: numpy.ndarray,
    num_kept: int,
) -> tuple[list[str], numpy.ndarray, numpy.ndarray]:
    """Keep the most common words and phrases, most common first; the rest become gaps."""
    counts = numpy.bincount(text_ids[text_ids != GAP_ID], minlength=len(words))
    kept_ids = numpy.argsort(-counts, kind="stable")[:num_kept]
    ## the extra last entry is what `GAP_ID` (-1) looks up
    new_ids = numpy.full(len(words) + 1, GAP_ID, dtype=numpy.int32)
    new_ids[kept_ids] = numpy.arange(len(kept_ids))
    return [words[_id] for _id in kept_ids], new_ids[text_ids], counts[kept_ids]


## } MODULE
