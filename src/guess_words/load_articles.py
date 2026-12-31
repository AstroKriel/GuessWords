## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import re

from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

## third-party
import numpy

##
## === PATTERNS
##

TITLE_PATTERN = re.compile(r"^ = ([^=].*[^=]) = $")
WORD_PATTERN = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?")

## marks a gap between tokens that must not be counted as neighbours
GAP_ID: int = -1

##
## === DATA TYPES
##


@dataclass(frozen=True)
class Article:
    title: str
    lead_paragraphs: tuple[str, ...]


##
## === LOAD TEXT
##


def load_lines(
    *,
    corpus_path: Path,
    start_byte: int = 0,
    end_byte: int | None = None,
) -> Iterator[str]:
    """Yield the lines that start in a byte range; the CSV's doubled quotes are undone."""
    with corpus_path.open("rb") as corpus_file:
        if start_byte > 0:
            corpus_file.seek(start_byte - 1)
            corpus_file.readline()
        while end_byte is None or corpus_file.tell() < end_byte:
            raw_line = corpus_file.readline()
            if not raw_line:
                return
            yield raw_line.decode("utf-8").rstrip("\n").replace('""', '"')


def load_leads(
    corpus_path: Path,
) -> list[Article]:
    """Read each article's title, and the paragraphs before its first section heading."""
    articles: list[Article] = []
    title: str | None = None
    paragraphs: list[str] = []
    for line in load_lines(corpus_path=corpus_path):
        title_match = TITLE_PATTERN.match(line)
        line_is_heading = line.startswith(" = ")
        line_is_filled = line.strip() != ""
        if line_is_heading and title is not None:
            articles.append(
                Article(
                    title=title,
                    lead_paragraphs=tuple(paragraphs),
                ),
            )
            title = None
        if title_match is not None:
            title = title_match.group(1)
            paragraphs = []
        elif title is not None and line_is_filled:
            paragraphs.append(line.strip())
    return articles


##
## === SPLIT TEXT INTO WORDS
##


def split_words(
    line: str,
) -> list[str]:
    """Split a line into lowercase words; a break in the text becomes an empty string."""
    line = line.replace(" @-@ ", " ").replace("<unk>", ".").lower()
    words: list[str] = []
    for token in line.split():
        if WORD_PATTERN.fullmatch(token):
            words.append(token)
        elif token in {".", ";", "?", "!", ":"}:
            words.append("")
    words.append("")
    return words


def _count_words_in_range(
    byte_range: tuple[Path, int, int],
) -> Counter[str]:
    corpus_path, start_byte, end_byte = byte_range
    word_counts: Counter[str] = Counter()
    for line in load_lines(
        corpus_path=corpus_path,
        start_byte=start_byte,
        end_byte=end_byte,
    ):
        word_counts.update(split_words(line))
    del word_counts[""]
    return word_counts


def _encode_range(
    job: tuple[tuple[Path, int, int], dict[str, int]],
) -> numpy.ndarray:
    (corpus_path, start_byte, end_byte), word_ids = job
    ids: list[int] = []
    for line in load_lines(
        corpus_path=corpus_path,
        start_byte=start_byte,
        end_byte=end_byte,
    ):
        ids.extend(word_ids.get(_word, GAP_ID) for _word in split_words(line))
    return numpy.array(ids, dtype=numpy.int32)


def encode_corpus(
    *,
    corpus_path: Path,
    min_count: int,
    num_processes: int = 4,
) -> tuple[list[str], numpy.ndarray]:
    """Return the words seen at least `min_count` times, and the text as positions in that list."""
    num_bytes = corpus_path.stat().st_size
    edges = [num_bytes * _index // num_processes for _index in range(num_processes + 1)]
    byte_ranges = [
        (corpus_path, _start, _end) for _start, _end in zip(edges[:-1], edges[1:], strict=True)
    ]
    with ProcessPoolExecutor(num_processes) as pool:
        word_counts: Counter[str] = sum(pool.map(_count_words_in_range, byte_ranges), Counter())
        words = [_word for _word, _count in word_counts.most_common() if _count >= min_count]
        word_ids = {_word: _index for _index, _word in enumerate(words)}
        encoded_ranges = pool.map(_encode_range, [(_range, word_ids) for _range in byte_ranges])
        text_ids = numpy.concatenate(list(encoded_ranges))
    return words, text_ids


## } MODULE
