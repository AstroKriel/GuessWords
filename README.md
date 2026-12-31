# GuessWords

Words that are used in similar ways have similar neighbours, so counting which words appear near each other is enough to say how close two words are in meaning. GuessWords turns those counts into a map of words and phrases, built from about 80 million words of Wikipedia without a language model, and a game played on it: guess the word missing from a Wikipedia sentence, and see how far off you are.

**Play it:** <https://astrokriel.github.io/GuessWords/>

---

## Getting set up

Playing needs nothing installed. To build the word vectors yourself, install [uv](https://docs.astral.sh/uv/), then the project:

```bash
git clone https://github.com/AstroKriel/GuessWords.git
cd GuessWords
uv sync
```

---

## Quick start

### Running the game locally

```bash
uv run python -m http.server --directory game
```

Then open <http://localhost:8000>.

### Building the word vectors

Download the text (190 MB), and build from it; this takes a few minutes:

```bash
curl -O https://s3.amazonaws.com/fast-ai-nlp/wikitext-103.tgz
tar -xzf wikitext-103.tgz -C /tmp
uv run scripts/build_vectors.py /tmp/wikitext-103/train.csv data
```

The three steps (count the neighbours, weigh them by surprise, condense) are in [`src/guess_words/build_vectors.py`](src/guess_words/build_vectors.py).

### Updating the game

```bash
uv run scripts/build_game_data.py /tmp/wikitext-103/train.csv data game
```

The pages and their hidden words are listed in [`data/chosen_rounds.csv`](data/chosen_rounds.csv).

### Checking the distances against people

```bash
uv run scripts/check_against_people.py data <ratings-path>
```

`<ratings-path>` is a table of word pairs that people scored, separated by tabs, such as WordSim-353 or SimLex-999. The current vectors reach a rank correlation of 0.64 on the first, which scores how related words are, and 0.29 on the second, which scores whether they mean the same.

> **Note:** opposites such as "hot" and "cold" land close together, because they are used in the same sentences.

---

## Running the test suite

```bash
uv run pytest
uv run basedpyright
```

---

## Project layout

```text
GuessWords/
├── src/guess_words/  # turns text into word vectors, and suggests words to hide
├── scripts/  # entry points that build and check the data
├── data/  # the pages and hidden words that were picked
├── game/  # the web page, and the data it loads
└── utests/  # unit tests
```

---

## Acknowledgements

- Sentences in `game/rounds.json` are from Wikipedia, by its contributors, under [CC BY-SA](https://creativecommons.org/licenses/by-sa/4.0/); one word in each is hidden.
- The text comes from WikiText-103, collected by Stephen Merity, Caiming Xiong, James Bradbury, and Richard Socher ([Pointer Sentinel Mixture Models](https://arxiv.org/abs/1609.07843)).

---

## License

The code is under the MIT License; see [`LICENSE`](LICENSE).
