# Common problems

If Kinglet stops or a result looks wrong, look for the message or symptom below.
Each entry explains what happened and what to check.

## `ffmpeg not found`

Kinglet needs ffmpeg to read audio. Install it:

| system | command |
|---|---|
| Windows | `winget install Gyan.FFmpeg` |
| macOS | `brew install ffmpeg` |
| Ubuntu, Debian | `sudo apt install ffmpeg` |
| conda (any system) | `conda install -c conda-forge ffmpeg` |

Then open a new terminal. Check with `ffmpeg -version`.

## The download fails, or there is no internet

Kinglet downloads a model the first time you use it.
To use Kinglet on a computer without internet, download the models you need elsewhere first.

```bash
kinglet download s xs b
```

The files go to Kinglet's cache folder; the command prints where it is.
Copy that folder to the same place on the other computer,
or point the environment variable `KINGLET_CACHE` to a copy.
A download that arrives damaged, or stops half-way, is not kept. Run the command again.
`cannot write to ...`: the cache folder is read-only. Set `KINGLET_CACHE` to a folder you can write to.

## `model file not found`

The path after `--model` does not exist.
For the released models, write just `--model s`, `--model xs` or `--model b`.

## Species list errors

- `a species list needs a scientific_name column`: add that column, spelled exactly so.
- `is not UTF-8 text`: in Excel, save the file as "CSV UTF-8".
- `WARNING: ... species are not in the model's vocabulary`: these names were not found.
  Check the spelling, or try another name for the species.
  See [Your own species list](species-lists.md).
- `has no species`: the file has a header but no rows.
- `WARNING: listed more than once, kept once`: two rows name the same species. Kinglet keeps the first.
- `vocab_index ... is outside the vocabulary`: the number is not a row of the vocabulary. Remove it or fix it.

## `files could not be read and were skipped`

ffmpeg could not read these files. The others were analysed.
The files may be empty, damaged, or still being copied.
Open one in an audio player to check.
If you write into the folder of an earlier run, the earlier files of these recordings are not deleted.
The message names them, so you can remove them yourself.

## Names look garbled in Excel

Kinglet writes UTF-8 text. Excel on Windows may open it with another encoding,
and names with accents or Japanese characters then look garbled.
Open the file from Excel instead of double-clicking it:
**Data > From Text/CSV**, then choose "65001: Unicode (UTF-8)" as the file origin.

## Results differ slightly between computers

Scores can differ in the last digit between processors and ONNX Runtime versions.
The demo allows a difference of 0.01.

## The end of a recording is missing

Kinglet analyses full 5-second windows only, so up to the last 5 seconds of a file are skipped.
See [Your first analysis](first-analysis.md#what-to-know-about-long-runs).

## Still stuck?

Open an issue on [GitHub](https://github.com/0kam/kinglet/issues).
Include the output of `kinglet --version`, your operating system,
the command you ran and the full error message.

**Next:** [Home](index.md)
