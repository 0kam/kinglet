# Output columns

Use this page to read a Kinglet table or open detections in another program.
You can find the file you need and look up what each column means.

`kinglet analyze` writes one or more formats. Choose them with `--format`, separated by commas:

```bash
kinglet analyze recordings/ --format kinglet,birdnet,raven,audacity --out results/
```

| format | file | content |
|---|---|---|
| `kinglet` (default) | one table: `detections.csv` | species and sound groups |
| `birdnet` | one table: `detections.birdnet.csv` | species, in the columns of BirdNET-Analyzer |
| `raven` | one file per recording: `<recording>.selection.table.txt` | species |
| `audacity` | one file per recording: `<recording>.labels.txt` | species |

**Where the files go.** `--out` is either a file or a folder.

- A name with an extension (`det.csv`, `det.tsv`) is a file, as in Kinglet v0.4.
  A file holds one table: `--format kinglet` (the default) or `--format birdnet`.
  The table is always comma-separated, whatever the extension.
  Without `--out`, the Kinglet table goes to `kinglet_detections.csv`.
- To write to a folder, give a name without an extension (such as `results`) or the path to an existing folder.
  A folder holds any formats. Without `--out`, other formats go to `kinglet_results/`.
  Files for each recording keep the folders of the input:
  `results/recorder1/20240501_050000.wav.selection.table.txt`.

All files are UTF-8 text.

**Running again into the same folder.** Kinglet overwrites the files of every recording it reads.
It deletes nothing. If a recording cannot be read this time, its files from the earlier run stay,
and the summary at the end names them.

## Which rows are written

For every 5-second window, Kinglet writes:

- the species with the highest scores, at most `--top-k` (default 3),
  each with a score of at least `--min-score` (default 0.1), best first;
- then each sound group whose score passes the group's own threshold
  (see [Checking detections](checking-detections.md#sound-groups)).
  Sound groups are written to the Kinglet table only.

Without a species list, "species" means every class Kinglet knows, apart from the sound groups.
This includes frogs, insects and mammals, and some sounds such as musical instruments.

## `kinglet`: the Kinglet table

| column | content |
|---|---|
| `file` | the recording, as a path inside the folder you gave (`/` between folders) |
| `start_s` | start of the window, in seconds |
| `end_s` | end of the window, in seconds (`start_s` + 5) |
| `label` | the `ebird_code` from the species list, else the scientific name; or the name of a sound group |
| `scientific_name` | scientific name (empty for a sound group) |
| `japanese_name` | from the species list, if it has this column (Kinglet does not fill it itself) |
| `score` | probability, 3 decimals for species and 4 for sound groups |
| `common_name` | the common name: from the species list if it has one, else in English or in the `--names` language ([Common names](species-lists.md#common-names)); empty for a sound group or a class without a name |

## `birdnet`: BirdNET-Analyzer columns

`Start (s)`, `End (s)`, `Scientific name`, `Common name`, `Confidence`, `File`.
These are the column names of BirdNET-Analyzer's CSV output,
so tools written for that format can read the table.
`Common name` is the common name (as in the Kinglet table), else the list's `japanese_name`, else the scientific name.
`File` is the path of the recording as Kinglet found it.

Kinglet scores are not BirdNET confidences. A threshold that suits BirdNET does not suit Kinglet.

## `raven`: Raven selection tables

One tab-separated file per recording, with the columns
`Selection`, `View`, `Channel`, `Begin Time (s)`, `End Time (s)`, `Low Freq (Hz)`, `High Freq (Hz)`,
`Species Code`, `Scientific Name`, `Common Name`, `Confidence`.
Each detection covers the whole window and the whole frequency range (0–16,000 Hz).
16,000 Hz is the highest frequency the model hears: it works on audio at 32 kHz.

## `audacity`: Audacity labels

One tab-separated file per recording, without a header:
start time, end time and a label such as `Turdus philomelos 0.900` (name and score).

## Embeddings

`--embeddings DIR` writes one `.npz` file per recording. It contains the arrays `t_start` (seconds) and `embedding`.
Each embedding row holds 1,536 numbers stored as 16-bit floats. They are scaled to unit length, so their squares add up to about 1. See [Searching with embeddings](embeddings.md).

**Next:** [Common problems](troubleshooting.md)
