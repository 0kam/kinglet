# Kinglet

**Find bird species and other sounds in field recordings, on an ordinary laptop.**

Kinglet listens to your recordings in 5-second pieces.
For each piece it scores bird species and sounds such as human voice or traffic.
It also gives an embedding, a list of numbers that describes the sound, to search for similar sounds.
It needs no graphics card: months of recordings take hours.
The models learned from Perch 2.0, a large bird-sound model from Google.

Documentation: English and Japanese (日本語), in [`docs/`](https://github.com/0kam/kinglet/tree/main/docs) (to be published on Read the Docs).

## Try it

```bash
pip install kinglet-bio
kinglet demo
```

You also need [ffmpeg](https://ffmpeg.org) to read audio
(Windows: `winget install Gyan.FFmpeg`, macOS: `brew install ffmpeg`, Ubuntu: `sudo apt install ffmpeg`).

`kinglet demo` downloads the model and three 20-second public recordings from Germany and Poland.
It analyses them and checks the result against the expected one:

```text
file                               start_s end_s  scientific_name            score
BIAL_20210420_071504_0-20s.flac        0.0   5.0  Phylloscopus collybita     0.624
BIAL_20210420_071504_0-20s.flac        0.0   5.0  Turdus philomelos          0.230
BIAL_20210420_071504_0-20s.flac        5.0  10.0  Turdus philomelos          0.900
...
OK: all 19 detections match the expected ones (scores within 0.01).
```

Then analyse a folder of recordings. The demo prints the folder of its recordings; on that folder:

```bash
kinglet analyze DEMO_FOLDER
```

The result is a table, `kinglet_detections.csv`, with one row per species and 5-second window:

```text
file,start_s,end_s,label,scientific_name,japanese_name,score,common_name
BIAL_20210420_071504_0-20s.flac,0.0,5.0,Phylloscopus collybita,Phylloscopus collybita,,0.624,Common Chiffchaff
BIAL_20210420_071504_0-20s.flac,0.0,5.0,Turdus philomelos,Turdus philomelos,,0.230,Song Thrush
```

Without `--species`, Kinglet reports every class it knows (14,795, worldwide),
so birds from other continents can appear by mistake. Give a list of the species of your area:

```bash
kinglet analyze recordings/ --species JP               # the 317 bird species of Japan
kinglet analyze recordings/ --species my_species.csv   # your own list: a scientific_name column is enough
kinglet analyze recordings/ --species JP --names ja    # common names in Japanese (default: English)
```

From Python:

```python
import kinglet
model = kinglet.load("s", species="JP")
result = model.analyze("recording.wav")   # result.detections, result.embeddings, result.group_scores
```

## Check before you trust

A score is the model's probability, not proof.
Kinglet keeps species that score at least 0.1, the value used in its evaluations.
Listen to a sample of detections for each species before you report results.
Kinglet writes files that Raven and Audacity open next to the recording:

```bash
kinglet analyze recordings/ --species my_species.csv --format kinglet,raven,audacity --out results/
```

`--format birdnet` writes the columns of BirdNET-Analyzer's CSV.
See [Checking detections and thresholds](https://github.com/0kam/kinglet/blob/main/docs/en/checking-detections.md).

## Choosing a model

| model | speed on a 2018 laptop* | WABAD cmAP** | BirdSet cmAP vs Perch 2.0*** |
|---|---|---|---|
| `--model b` | 158x realtime | 0.283 (97%) | 90–103% |
| `--model s` (default) | 307x realtime | 0.269 (93%) | 86–97% |
| `--model xs` | 565x realtime | 0.259 (89%) | 82–96% |
| *Perch 2.0 (teacher)* | 10.7x realtime | 0.291 | |

Use `s` unless you have a reason not to. Use `xs` on slow computers, `b` when accuracy matters most.
Models are downloaded on first use (about 130–140 MB each); `kinglet download s` fetches one ahead of time.

\* End to end (audio decoding, windowing and the model) on 4 CPU threads of a 2018 business laptop
(Intel Core i7-8565U), 10-minute 32 kHz WAV. On the same laptop BirdNET V2.4 runs at 66x and BirdNET+ V3.0 at
34x realtime. Over three laptops (this one, an Apple M4 Pro and an AMD Ryzen AI 7 PRO 350), Kinglet-B, -S and -XS
ran 8–15x, 17–29x and 21–53x faster than Perch 2.0; per-machine values are in [MODEL_CARD.md](https://github.com/0kam/kinglet/blob/main/MODEL_CARD.md).

\*\* Class-mean average precision on [WABAD](https://zenodo.org/records/17293588) (60,158 5-s windows,
1,189 species, 72 sites on six continents), in parentheses relative to Perch 2.0.

\*\*\* Range over the seven [BirdSet](https://huggingface.co/datasets/DBD-research-group/BirdSet) test sets
(POW, HSN, NES, PER, SNE, SSW, UHH), from the per-set values in [MODEL_CARD.md](https://github.com/0kam/kinglet/blob/main/MODEL_CARD.md),
rounded to the nearest percent. None of the benchmark recordings were used in training.

## What else it does

- **Sound groups.** Rows for `human_voice`, `vehicle`, `geophony` (rain, wind), `gunshot` and `domestic_animal`,
  each with its own threshold.
- **Embeddings.** `--embeddings emb/` saves 1,536 numbers per window, close to those of
  [Perch 2.0](https://github.com/google-research/perch): search for sounds like an example, or train your own
  classifier. See [Searching with embeddings](https://github.com/0kam/kinglet/blob/main/docs/en/embeddings.md).
- **Perch-Hoplite.** `kinglet export-perch` writes the model in the file layout of Perch 2.0's ONNX version,
  so Google's [Perch-Hoplite](https://github.com/google-research/perch-hoplite) can use it.
  See [Use with Perch-Hoplite](https://github.com/0kam/kinglet/blob/main/docs/en/perch-hoplite.md).
- **Large batches.** Unreadable files are skipped and listed. Long files are read in pieces.
  Recorders that reuse file names in their own folders stay apart.

## Limits

- Kinglet approximates Perch 2.0. It is a little less accurate (see the table), and B is closest.
- `human_voice` catches clear voices only: about half of the audible voices in WABAD.
  It is not a privacy mask on its own. `geophony` and `vehicle` are provisional and miss quiet events.
- Accuracy was measured on WABAD and BirdSet. For regions and taxa they do not cover,
  it rests on Perch 2.0's own generality. Some classes had no training recordings at all;
  their detections are untested ([MODEL_CARD.md](https://github.com/0kam/kinglet/blob/main/MODEL_CARD.md), reliability tiers).
- A species that is missing from your list is never reported.
- Kinglet analyses full 5-second windows only, so up to the last 5 seconds of each file are skipped.

[MODEL_CARD.md](https://github.com/0kam/kinglet/blob/main/MODEL_CARD.md) describes the models, their files, their evaluation and their known issues.
[CHANGELOG.md](https://github.com/0kam/kinglet/blob/main/CHANGELOG.md) lists the changes between versions.

## Tests and demonstration data

```bash
pip install -e ".[mcu]"          # onnx builds the toy models of the tests
kinglet demo                     # end-to-end check; also puts the model in the cache for tests/test_demo.py
kinglet export-perch --model s --out kinglet-s-perch.onnx   # fetches the waveform model for tests/test_perch.py
python -m unittest discover tests -v
```

The tests check against hand-computed values or exact identities: the FFT front end against a direct DFT
(`test_frontend.py`); decoding, windows, piecewise decoding of long files, the detection tables and output formats,
skipped files and folder-relative names (`test_analyze.py`); the model cache, the checked download and
`kinglet.load` (`test_load.py`); species lists and packs, the exact pack against the full softmax, and the compact
pack against Eq. (S3) of the paper's Supporting Information and against the exact pack when its "other" row is
exact (`test_region.py`); the embedding recovered from a stored feature (`test_restore.py`); the reader of the
board's card (`test_boardlog.py`); the common-name tables (`test_names.py`); the Perch-layout
export against Kinglet itself (`test_perch.py`); and the scoring functions of `paper/` (`test_paper_scoring.py`,
skipped unless `pandas scikit-learn scipy torch` are installed). With Kinglet-S in the cache, `test_demo.py`
runs it on the demonstration recordings; after `kinglet export-perch --model s --out x.onnx` (which also fetches the
waveform model), `test_perch.py` checks the released export too. The CI workflow does both.
GitHub Actions runs them on Linux, Windows and macOS (`.github/workflows/tests.yml`).

**Demonstration data.** `demo/audio/` holds three 20-s excerpts of WABAD soundscapes from Germany and Poland
(source, licence (CC BY-NC 4.0) and changes: `demo/ATTRIBUTION.md`) and `demo/annotations.csv` the experts'
annotations of them. `kinglet demo` downloads the same files from this repository at a fixed commit; they are not
part of the Python package. `demo/expected_detections.csv` holds the 19 detections of Kinglet-S v0.4.0 with the
paper's German list (`paper/results/regionlist_de.csv`). Next to the annotations: in the Polish excerpt Common
Chiffchaff and Song Thrush are detected and Common Chaffinch is missed; in `SCHF` Song Thrush is detected in all
four windows and European Robin in two of its three, Eurasian Blackcap is missed, and Eurasian Blackbird and Great
Bittern are reported without an annotation; in `SCHG` Eurasian Skylark is detected in three of four windows,
Common Nightingale is missed and Greylag Goose is reported without an annotation. The excerpts show how to run
the tool, not its accuracy, which the paper measures on all of WABAD and BirdSet.

The package (`kinglet/`), the tests, the documentation, the files in `demo/` and the test workflow were written
with a large language model (Claude, Anthropic; October–December 2026) under the author's direction, as was the
code in `paper/` (see `paper/README.md`). The Python files of the package, of the tests and of `paper/` and the test
workflow each carry a note to that effect.

## Citation and license

See [CITATION.cff](https://github.com/0kam/kinglet/blob/main/CITATION.cff). Contributions are welcome: [CONTRIBUTING.md](https://github.com/0kam/kinglet/blob/main/CONTRIBUTING.md).

[Apache License 2.0](https://github.com/0kam/kinglet/blob/main/LICENSE). Kinglet models are distilled from Perch 2.0 (Apache-2.0, Google);
see [NOTICE](https://github.com/0kam/kinglet/blob/main/NOTICE) and [MODEL_CARD.md](https://github.com/0kam/kinglet/blob/main/MODEL_CARD.md) for training-data provenance.
