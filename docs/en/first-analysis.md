# Your first analysis

This page takes you from nothing to a table of detections.

## 1. Install Python and ffmpeg

You need Python 3.10 or newer.
You also need **ffmpeg**. Kinglet uses it to read audio files of any format.

| system | command |
|---|---|
| Windows | `winget install Gyan.FFmpeg` |
| macOS | `brew install ffmpeg` (needs [Homebrew](https://brew.sh)) |
| Ubuntu, Debian | `sudo apt install ffmpeg` |
| conda (any system) | `conda install -c conda-forge ffmpeg` |

Open a new terminal afterwards, so that the system finds the new program.

## 2. Install Kinglet

```bash
pip install kinglet-bio
```

A virtual environment keeps Kinglet apart from your other Python packages:

```bash
python -m venv kinglet-env
source kinglet-env/bin/activate      # Windows: kinglet-env\Scripts\activate
pip install kinglet-bio
```

## 3. Run the demo

```bash
kinglet demo
```

The first run downloads the model (about 140 MB) and three 20-second recordings.
The recordings come from WABAD, a public dataset of soundscapes.
Two are from Germany, one is from Poland.

The demo prints a table and checks it against the expected result:

```text
file                               start_s end_s  scientific_name            score
BIAL_20210420_071504_0-20s.flac        0.0   5.0  Phylloscopus collybita     0.624
BIAL_20210420_071504_0-20s.flac        0.0   5.0  Turdus philomelos          0.230
BIAL_20210420_071504_0-20s.flac        5.0  10.0  Turdus philomelos          0.900
...
OK: all 19 detections match the expected ones (scores within 0.01).
```

If you see `OK`, Kinglet works on your computer.

## 4. Analyse your own recordings

Put your recordings in a folder. Subfolders are fine.
Kinglet reads WAV, FLAC, MP3, OGG, M4A, WMA, AAC and Opus files.

```bash
kinglet analyze recordings/
```

Kinglet writes `kinglet_detections.csv` in the current folder.
It prints one line per file while it works.

Without a species list, Kinglet reports every class it knows.
Birds from other continents can then appear by mistake.
Add a list of the species of your area as soon as you can:

```bash
kinglet analyze recordings/ --species JP              # the 317 species of Japan
kinglet analyze recordings/ --species my_species.csv  # your own list
```

[Your own species list](species-lists.md) explains how to make one.

## 5. Read the result

Each row is one species, or one sound group, in one 5-second window.
For example, the demo recordings with the demo's German species list (both are in the folder the demo prints):

```bash
kinglet analyze DEMO_FOLDER --species DEMO_FOLDER/regionlist_de.csv
```

```text
file,start_s,end_s,label,scientific_name,japanese_name,score,common_name
BIAL_20210420_071504_0-20s.flac,0.0,5.0,comchi1,Phylloscopus collybita,,0.624,Common Chiffchaff
BIAL_20210420_071504_0-20s.flac,0.0,5.0,sonthr1,Turdus philomelos,,0.230,Song Thrush
```

- `file`: the recording, as a path inside the folder you gave.
- `start_s`, `end_s`: where the window starts and ends, in seconds.
- `label`: the species code from your list (or the name, if the list has none), or a sound group such as `human_voice`.
- `score`: a probability between 0 and 1.
- `common_name`: the common name, in English unless you add `--names ja` (or another language).

By default Kinglet keeps at most 3 species per window, each with a score of at least 0.1.
`--top-k` and `--min-score` change this.
[Output columns](output-columns.md) describes every column and format.

A score is not proof. Listen to a sample of the detections before you use them.
[Checking detections and thresholds](checking-detections.md) shows how.

## Choose the model and the output

```bash
kinglet analyze recordings/ --model xs                               # the fastest model
kinglet analyze recordings/ --format raven,audacity --out results/   # files to open in Raven or Audacity
kinglet analyze recordings/ --embeddings emb/                        # also save embeddings
```

## What to know about long runs

- **Windows of 5 seconds.** A window starts every 5 seconds (`--hop` changes this).
  Only full windows are analysed, so up to the last 5 seconds of a file are skipped.
  A 22-second file gives 4 windows; its last 2 seconds are not analysed.
  A file shorter than 5 seconds is padded with silence to one window.
- **Unreadable files are skipped.** Kinglet lists them at the end and continues with the others.
  The command then ends with an error status, so scripts notice.
  macOS metadata files (`._*.wav` on SD cards) are not treated as recordings.
- **Long files are fine.** Kinglet reads a file in pieces.
  Memory use does not grow with the length of the file.
- **Same names in different folders are fine.** The `file` column keeps the folder,
  for example `recorder1/20240501_050000.wav` and `recorder2/20240501_050000.wav`.
- **No internet in the field?** Run `kinglet download s` once where you have a connection.
  See [Common problems](troubleshooting.md).
