## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import re

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

## third-party
import numpy

## local
from guess_words import load_articles

##
## === DATA TYPES
##


@dataclass(frozen=True)
class Round:
    title: str
    before: str
    answer: str
    after: str
    fit: float


##
## === FIND WELL-KNOWN ARTICLES
##

## leaves out titles with digits, brackets or gaps, whose mentions cannot be counted fairly
PLAIN_TITLE_PATTERN = re.compile(r"[A-Z][^\W\d_]+(?:(?: | @-@ | ')[^\W\d_]+)*")


def _count_titles_in_range(
    job: tuple[Path, int, int, frozenset[tuple[str, ...]]],
) -> Counter[tuple[str, ...]]:
    corpus_path, start_byte, end_byte, titles = job
    title_starts = {_title[:1] for _title in titles}
    max_title_length = max(len(_title) for _title in titles)
    mention_counts: Counter[tuple[str, ...]] = Counter()
    for line in load_articles.load_lines(
        corpus_path=corpus_path,
        start_byte=start_byte,
        end_byte=end_byte,
    ):
        words = tuple(load_articles.split_words(line))
        ## a set, so that an article full of its own name counts once per paragraph
        titles_in_line: set[tuple[str, ...]] = set()
        for index in range(len(words)):
            word_starts_title = words[index : index + 1] in title_starts
            if word_starts_title:
                for length in range(1, max_title_length + 1):
                    candidate = words[index : index + length]
                    if candidate in titles:
                        titles_in_line.add(candidate)
        mention_counts.update(titles_in_line)
    return mention_counts


def count_title_mentions(
    *,
    corpus_path: Path,
    titles: list[str],
    num_processes: int = 4,
) -> dict[str, int]:
    """Count the paragraphs that mention each title: a home-made measure of how well known it is."""
    title_words = {
        _title: tuple(load_articles.split_words(_title)[:-1])
        for _title in titles
        if PLAIN_TITLE_PATTERN.fullmatch(_title)
    }
    num_bytes = corpus_path.stat().st_size
    edges = [num_bytes * _index // num_processes for _index in range(num_processes + 1)]
    wanted = frozenset(title_words.values())
    jobs = [
        (corpus_path, _start, _end, wanted)
        for _start, _end in zip(edges[:-1], edges[1:], strict=True)
    ]
    with ProcessPoolExecutor(num_processes) as pool:
        mention_counts = sum(pool.map(_count_titles_in_range, jobs), Counter())
    return {_title: mention_counts[_words] for _title, _words in title_words.items()}


##
## === CHOOSE THE WORD TO HIDE
##


def tidy_text(
    text: str,
) -> str:
    """Undo the spacing that the corpus puts around punctuation."""
    text = re.sub(r" @(.)@ ", r"\1", text)
    text = re.sub(r" ([,.;:?!)\]%])", r"\1", text)
    text = re.sub(r"([(\[$£]) ", r"\1", text)
    text = re.sub(r" (n't|'s|'re|'ve|'ll|'d|')(?= |$|[,.;:])", r"\1", text)
    text = re.sub(r'" ([^"]*?) "', r'"\1"', text)
    return text


def list_rounds(
    article: load_articles.Article,
    *,
    word_ids: dict[str, int],
    vectors: numpy.ndarray,
    rank_range: tuple[int, int] = (250, 7000),
    length_range: tuple[int, int] = (11, 34),
) -> list[Round]:
    """
    List an article's possible rounds, best first.

    A word fits when the rest of its sentence points at it: `fit` is its average closeness to
    the three nearest other words there.
    """
    title_stems = {_word[:4] for _word in load_articles.split_words(article.title) if _word}
    rounds: list[Round] = []
    for sentence in re.split(r"(?<= \.) (?=[A-Z])", " ".join(article.lead_paragraphs)):
        tokens = sentence.split()
        length_is_good = length_range[0] <= len(tokens) <= length_range[1]
        sentence_is_whole = "<unk>" not in sentence and sentence.endswith(".")
        if not length_is_good or not sentence_is_whole:
            continue
        for index, token in enumerate(tokens):
            word_id = word_ids.get(token, -1)
            others = {
                word_ids[_token.lower()]
                for _token in tokens
                if word_ids.get(_token.lower(), -1) >= rank_range[0] and _token[:4] != token[:4]
            }
            stem_count = sum(_token.lower()[:4] == token[:4] for _token in tokens)
            word_is_usable = (
                rank_range[0] <= word_id < rank_range[1]
                and len(token) >= 4
                and token.isalpha()
                and token[:4] not in title_stems
                and stem_count == 1
                and "@" not in "".join(tokens[max(index - 1, 0) : index + 2])
            )
            context_is_thin = len(others) < 4
            if not word_is_usable or context_is_thin:
                continue
            closeness = numpy.sort(vectors[sorted(others)] @ vectors[word_id])
            rounds.append(
                Round(
                    title=article.title,
                    before=tidy_text(" ".join(tokens[:index])),
                    answer=token,
                    after=tidy_text(" ".join(tokens[index + 1 :])),
                    fit=float(closeness[-3:].mean()),
                ),
            )
    return sorted(rounds, key=lambda _round: -_round.fit)


## } MODULE
