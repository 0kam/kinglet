# Kinglet

Kinglet analyses field recordings on an ordinary laptop without a graphics card.
It checks 5-second sections, called windows, for bird species, human voices and other sounds.
Its table lists each detection with the recording name, start and end times, and score.
You can also search for calls that sound like one you choose.

Read the guide in [English](https://0kam.github.io/kinglet/) or [日本語 (Japanese)](https://0kam.github.io/kinglet/ja/).

## Install Kinglet and try the demo

If you are new to Python or the terminal, start with the [step-by-step guide to your first analysis](https://0kam.github.io/kinglet/first-analysis/).

You need Python 3.10 or newer. Kinglet uses [ffmpeg](https://ffmpeg.org) to read audio files.
Open a terminal and run the command for your system.

| System | Command to install ffmpeg |
|---|---|
| Windows | `winget install Gyan.FFmpeg` |
| macOS with [Homebrew](https://brew.sh) | `brew install ffmpeg` |
| Ubuntu or Debian | `sudo apt install ffmpeg` |

Open a new terminal so your system can find ffmpeg. Run these commands to install Kinglet and try it.

```bash
pip install kinglet-bio
kinglet demo
```

Kinglet downloads a model the first time you use it (about 130–140 MB per model).
The demo also downloads three public 20-second recordings from Germany and Poland.
It prints a table and checks the detections. Look for this line.

```text
OK: all 19 detections match the expected ones (scores within 0.01).
```

## Analyse your recordings with a species list

Give Kinglet a list of the species you might hear at your site.
Without a list, it considers 14,795 classes: species and other sounds from around the world.
It can then report a similar-sounding bird from another continent.

1. Put your recordings in a folder called `recordings`. You can keep subfolders for each recorder.
2. Make a spreadsheet with a column called `scientific_name`. Enter one scientific name per row.
3. Save the list as `my_species.csv` beside the `recordings` folder. In Excel, choose **CSV UTF-8**.
4. Open a terminal in the folder containing both. Run this command.

```bash
kinglet analyze recordings/ --species my_species.csv
```

For Japan, Kinglet includes a list of 317 bird species.
Use `kinglet analyze recordings/ --species JP`.

### Read the output table

Without `--out`, the command above writes `kinglet_detections.csv` in the current folder.
With `--out results/`, it writes `results/detections.csv`.
Each row describes one species or sound group in one 5-second window.
In the Polish demo recording, Kinglet reports Common Chiffchaff in the first 5 seconds.
Its score is 0.624.

| Column | What it tells you |
|---|---|
| `file` | The recording name and its location inside your recordings folder. |
| `start_s` | Where the window starts, in seconds from the start of the recording. |
| `end_s` | Where the window ends, in seconds from the start of the recording. |
| `label` | The short code eBird uses for the species, or the scientific name if your list has no code. For sound groups, the group name. |
| `scientific_name` | The scientific name of the species. Empty for a sound group. |
| `japanese_name` | The Japanese name from your species list, if you supplied one. It stays empty with `--species JP`. Use `--names ja` for Japanese names in `common_name`. |
| `score` | The probability Kinglet gives the species or sound group, from 0 to 1. |
| `common_name` | The name from your list or the chosen language (English by default). Empty for groups or species without a common name. |

## Check before you trust

A high score can still point to the wrong species.
The chance of a correct detection depends on the species, site and recorder.
By default, Kinglet reports up to 3 species per window with scores of at least 0.1.

Sound groups appear only in the Kinglet table. The Raven, Audacity and BirdNET files list species only.
To check the detections in Raven or Audacity, run this command.

```bash
kinglet analyze recordings/ --species my_species.csv --format kinglet,raven,audacity --out results/
```

For `recorder1/rec.wav`, open the recording in Raven and load `results/recorder1/rec.wav.selection.table.txt`. In Audacity, open the recording and choose **File > Import > Labels** for `results/recorder1/rec.wav.labels.txt`.
For each species, listen to a random sample of detections before reporting results.
If too many are wrong, open `results/detections.csv` in a spreadsheet.
Filter to that species, then filter the `score` column to keep values at or above your higher minimum.
See [Checking detections and thresholds](https://0kam.github.io/kinglet/checking-detections/).

Use `--format birdnet --out results/` to write `results/detections.birdnet.csv` with BirdNET-Analyzer's columns.
The `Confidence` column holds Kinglet scores. A threshold chosen for BirdNET confidence does not carry over.
See [Output columns](https://0kam.github.io/kinglet/output-columns/).

## Choose a model

Kinglet's models learned to match Google's bird-sound model, [Perch 2.0](https://github.com/google-research/perch).
WABAD and BirdSet are collections of field recordings used to test accuracy.
Higher values mean better accuracy. Percentages compare each model with Perch 2.0 on the same recordings.

| Model | Hours of audio per hour on a 2018 laptop | WABAD accuracy (% of Perch 2.0) | BirdSet accuracy range (% of Perch 2.0) |
|---|---|---|---|
| `--model b` | 158 | 0.283 (97%) | 90–103% |
| `--model s` (default) | 307 | 0.269 (93%) | 86–97% |
| `--model xs` | 565 | 0.259 (89%) | 82–96% |
| Perch 2.0 | 10.7 | 0.291 | |

Start with `s`. Choose `xs` for speed or `b` for accuracy.

### How these were measured

Speed includes reading, splitting and analysing a 10-minute, 32 kHz WAV recording.
The 2018 business laptop (Intel Core i7-8565U) used 4 processor threads working in parallel.
BirdNET V2.4 ran at 66x playback speed on this laptop and BirdNET+ V3.0 at 34x.
Tests also used an Apple M4 Pro and an AMD Ryzen AI 7 PRO 350.
Across the three laptops, `b` ran 8–15 times as fast as Perch 2.0.
Model `s` ran 17–29 times as fast. Model `xs` ran 21–53 times as fast.
See [speeds by laptop](https://github.com/0kam/kinglet/blob/main/MODEL_CARD.md).

Accuracy measures how well a model ranks windows containing a species above other windows.
Each species counts equally in the average.
The accuracy tests used the v0.3.2 model files. The current files keep the same weights.
[WABAD](https://zenodo.org/records/17293588) covered 60,158 5-second windows, 1,189 species and 72 sites on six continents.
The [BirdSet](https://huggingface.co/datasets/DBD-research-group/BirdSet) ranges cover seven test sets (POW, HSN, NES, PER, SNE, SSW, UHH).
The WABAD percentages use the unrounded accuracy figures. The table rounds percentages to the nearest percent.
See the [results for each set](https://github.com/0kam/kinglet/blob/main/MODEL_CARD.md).
Kinglet used separate recordings for training.
The tests for false detections used a threshold of 0.1 for species scores.

## What else it does

- Check voices, vehicles, rain and wind, gunshots and domestic animals. Each sound group has its own minimum score. [Sound groups](https://0kam.github.io/kinglet/checking-detections/#sound-groups)
- With `--embeddings emb/`, Kinglet saves an embedding for each window. Its 1,536 numbers describe the sound in those 5 seconds. Use them to find similar calls or teach a model to recognise a new sound. On WABAD, the mean cosine similarity to Perch 2.0 for the same window was 0.868 (`b`), 0.861 (`s`) and 0.834 (`xs`). [Search for similar sounds](https://0kam.github.io/kinglet/embeddings/)
- Use Kinglet with Perch-Hoplite, Google's toolkit for searching and labelling large sound collections. The export needs the `onnx` package and an output file name. [Use with Perch-Hoplite](https://0kam.github.io/kinglet/perch-hoplite/)

  ```bash
  pip install "kinglet-bio[mcu]"
  kinglet export-perch --model s --out kinglet-s-perch.onnx
  ```

- Kinglet reads long files in pieces and lists any files it cannot read. Files with matching names stay separate if you keep them in different folders. [Working with large folders](https://0kam.github.io/kinglet/first-analysis/#what-to-know-about-long-runs)
- Use Kinglet from a Python program. [Python examples](https://0kam.github.io/kinglet/python-api/)
- Try Kinglet XS on a desk with the kit for the Grove Vision AI Module V2, a small computer board. [Choose a kit for Japan or one of 38 other regions](https://0kam.github.io/kinglet/board-kit/#region-kits). Each ZIP includes the firmware, model and a web page for viewing results. [日本語の手順](https://0kam.github.io/kinglet/ja/board-kit/#region-kits)

## Limits

- Kinglet generally scores below Perch 2.0 in the accuracy tests. Of the Kinglet models, `b` comes closest overall.
- Kinglet reports only species on the list you give it. Include every species you might hear.
- Kinglet detects clear voices and misses about half the audible voices in WABAD. Use a separate voice detector when privacy matters.
- The rain and wind group and the `vehicle` group miss most quiet sounds. Treat these detections as provisional.
- WABAD and BirdSet cover only some regions and species. Elsewhere, accuracy depends on what Perch 2.0 learned. The tests included few of the species that had no training recordings. See the [model card](https://github.com/0kam/kinglet/blob/main/MODEL_CARD.md).
- Kinglet skips up to the last 5 seconds when a recording ends with an incomplete window. If the whole recording is shorter than 5 seconds, Kinglet adds silence to analyse it.

## Documentation

- For installation and a worked example, see [Your first analysis](https://0kam.github.io/kinglet/first-analysis/).
- To build a list for your site, see [Your own species list](https://0kam.github.io/kinglet/species-lists/).
- To download the default model before going into the field, run `kinglet download s`. For help with downloads or errors, see [Common problems](https://0kam.github.io/kinglet/troubleshooting/).
- For model files, accuracy tests and known issues, see the [model card](https://github.com/0kam/kinglet/blob/main/MODEL_CARD.md).
- For changes between versions, see the [changelog](https://github.com/0kam/kinglet/blob/main/CHANGELOG.md).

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
workflow each carry a note to that effect. Before version 0.5.0 a second model (Codex, OpenAI; GPT-6.2 Astra, December 2026)
reviewed the package and wrote, to briefs by Claude, the fixes that followed that review, the documentation
workflow and the present wording of this README above this section.

## Citation and license

See [CITATION.cff](https://github.com/0kam/kinglet/blob/main/CITATION.cff). Contributions are welcome: [CONTRIBUTING.md](https://github.com/0kam/kinglet/blob/main/CONTRIBUTING.md).

[Apache License 2.0](https://github.com/0kam/kinglet/blob/main/LICENSE). Kinglet models are distilled from Perch 2.0 (Apache-2.0, Google);
see [NOTICE](https://github.com/0kam/kinglet/blob/main/NOTICE) and [MODEL_CARD.md](https://github.com/0kam/kinglet/blob/main/MODEL_CARD.md) for training-data provenance.
