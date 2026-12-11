# Your first analysis

Use this guide the first time you analyse bird recordings on your computer.
You will check Kinglet with three example recordings, then make a table for your own recordings.

## 1. Open a terminal and install Python and ffmpeg { #open-a-terminal }

> **Open a terminal in a folder.** On macOS or Linux, open Terminal.
> Type `cd "/path/to/folder"`, using the full path to your folder, and press Enter.
> On Windows, open Command Prompt. Type `cd /d "C:\path\to\folder"` with your folder's path and press Enter.
> Keep the quotation marks if the path contains spaces. Commands you enter now run in that folder.

Install Python 3.10 or newer from [python.org](https://www.python.org/downloads/).

Kinglet uses **ffmpeg** to read audio files. Run the install command for your system.

| system | command |
|---|---|
| Windows | `winget install Gyan.FFmpeg` |
| macOS | `brew install ffmpeg` (needs [Homebrew](https://brew.sh)) |
| Ubuntu, Debian | `sudo apt install ffmpeg` |
| conda (any system) | `conda install -c conda-forge ffmpeg` |

Open a new terminal afterwards, so that the system finds the new program.

## 2. Install Kinglet

Create a virtual environment to keep Kinglet and its packages together. Activate it in the same terminal.

On macOS or Linux, run these two lines.

```bash
python3 -m venv kinglet-env
. kinglet-env/bin/activate
```

On Windows, run these two lines in Command Prompt.

```bat
python -m venv kinglet-env
kinglet-env\Scripts\activate.bat
```

With the environment active, `python` and `pip` use that environment. Install Kinglet there.

```bash
pip install kinglet-bio
```

If you open a new terminal later, return to this folder and run the activation line again.

## 3. Run the demo

```bash
kinglet demo
```

The first run downloads the model, the part of Kinglet that recognises sounds (about 130–140 MB).
It also downloads three 20-second recordings from WABAD, a public collection of field recordings.
Two are from Germany, one is from Poland.

The demo prints a table and checks it against the expected result. Here is part of one run.

```text
file                               start_s end_s  scientific_name            score
BIAL_20210420_071504_0-20s.flac        0.0   5.0  Phylloscopus collybita     0.624
BIAL_20210420_071504_0-20s.flac        0.0   5.0  Turdus philomelos          0.230
BIAL_20210420_071504_0-20s.flac        5.0  10.0  Turdus philomelos          0.900
...

OK: all 19 detections match the expected ones (scores within 0.01).
The recordings are in /tmp/kinglet-guide/kinglet/demo (WABAD excerpts, CC BY-NC 4.0).
Recording credits: /tmp/kinglet-guide/kinglet/demo/ATTRIBUTION.md
Next: kinglet analyze YOUR_FOLDER --species JP   (or --species your_list.csv)
```

If you see `OK`, Kinglet works on your computer.
In your own output, copy the folder path between `The recordings are in` and `(WABAD excerpts`.
Keep any spaces inside the path. You will use it in step 5.

## 4. Analyse your own recordings

Put your recordings in a folder called `recordings`. Subfolders are fine.
Kinglet reads WAV, FLAC, MP3, OGG, M4A, WMA, AAC and Opus files.
Run the command from the folder that contains `recordings`.

```bash
kinglet analyze recordings/
```

Kinglet writes `kinglet_detections.csv` in the current folder.
It prints one line per file while it works.

Without a species list, Kinglet considers all the species and other sounds it knows.
Birds from other continents can then appear by mistake.
Choose a species list for your area. For Japan, use the built-in list of 317 species.

```bash
kinglet analyze recordings/ --species JP
```

If you have your own list, save it as `my_species.csv` beside the `recordings` folder.
Then use this command. [Your own species list](species-lists.md) explains how to make the file.

```bash
kinglet analyze recordings/ --species my_species.csv
```

## 5. Read the result

Kinglet checks one 5-second section, called a window, at a time.
Each row reports one species or one group of sounds, such as human voices.
The demo uses the list for Germany, `regionlist_de.csv`, for all three recordings, including the Polish one.
Use the same list to reproduce its results.
Replace `DEMO_FOLDER` in both places with the folder path you copied in step 3.
This command writes the demo table to `results/detections.csv`.

```bash
kinglet analyze "DEMO_FOLDER" --species "DEMO_FOLDER/regionlist_de.csv" --out results/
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
- `common_name`: the common name, in English by default. Add `--names ja` for Japanese names.

By default Kinglet keeps at most 3 species per window, each with a score of at least 0.1.
`--top-k` and `--min-score` change this.
[Output columns](output-columns.md) describes every column and format.

A score is not proof. Listen to a sample of the detections before you use them.
[Checking detections and thresholds](checking-detections.md) shows how.

## Choose the model and the output

Use `xs` for speed. To check detections, save files for Raven or Audacity.
You can also save embeddings, lists of numbers that describe the sound in each window.

```bash
kinglet analyze recordings/ --model xs
kinglet analyze recordings/ --format raven,audacity --out results/
kinglet analyze recordings/ --embeddings emb/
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

**Next:** [Your own species list](species-lists.md) · [Checking detections and thresholds](checking-detections.md)
