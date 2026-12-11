# Python API

Use these examples if you want to analyse a recording from a Python program.
Kinglet's API is the set of functions your program can call to get detections.

The command line and Python use the same code.
Everything `kinglet analyze` writes comes from `Kinglet.analyze`.

## Load a model and analyse a file

```python
import kinglet

model = kinglet.load("s", species="JP")        # downloaded on first use
result = model.analyze("field_recording.wav")

for d in result.detections:
    print(d["start_s"], d["scientific_name"], round(d["score"], 3))
```

`kinglet.load(model="s", species=None, threads=4, names="en", names_file=None)`

- `model`: `"s"`, `"xs"` or `"b"`.
- `species`: `None` for every class, `"JP"` for the 317 species of Japan,
  the path of a species CSV (see [Your own species list](species-lists.md)),
  or a list of dicts with the same keys as the CSV columns.
- `threads`: CPU threads for the model.
- `names`: the language of the common names, `"en"` (comes with Kinglet) or, for example, `"ja"`;
  `names_file`: the path of the multilingual names file, if you have it
  (see [Common names](species-lists.md#common-names)). A `common_name` in the species list is kept.

`model.analyze(path, hop_s=5.0, top_k=3, min_score=0.1)` reads one audio file with ffmpeg,
a block of windows at a time. It raises `RuntimeError` if ffmpeg cannot read the file.
It returns a `Result` with four fields:

| field | content |
|---|---|
| `starts` | window start times in seconds, shape (n,) |
| `embeddings` | one embedding per window, shape (n, 1536). The squared values in each row add up to 1 (unit length). |
| `detections` | a list of dicts, one per row of the Kinglet table |
| `group_scores` | a dict: group name → scores, shape (n,), for every sound group |

Each detection has the keys `start_s`, `end_s`, `label`, `scientific_name`, `japanese_name`,
`common_name`, `score` and `group` (`True` for a sound-group row).

Sound-group thresholds are in `model.group_thresholds`:

```python
voice = result.group_scores["human_voice"] >= model.group_thresholds["human_voice"]
```

## Lower-level functions

These are the functions of Kinglet v0.4. They keep working.

```python
from kinglet import Kinglet, decode, windows

m = Kinglet("kinglet-s-v0.4.0.power.onnx", "jp.npz")       # a model and a pack for the chosen species
starts, wins = windows(decode("field_recording.wav"))      # 5-s windows at 32 kHz, mono
embeddings, scores, groups = m.run(wins)                   # (n, 1536), (n, species), {group: (n,)}
```

| function | what it does |
|---|---|
| `kinglet.decode(path)` | any audio file → mono float32 samples at 32 kHz (needs ffmpeg). A sample is one measurement of the sound. |
| `kinglet.windows(audio, hop_s=5.0)` | samples → (start times, windows of 160,000 samples) |
| `kinglet.stream(path, hop_s=5.0)` | like `windows(decode(path))`, but yields blocks of at most 128 windows |
| `Kinglet(model_path, pack_path)` | a model file plus a pack (a `.npz` file, or the fields from `kinglet.pack.fold`); also takes `names` and `names_file` |
| `Kinglet.run(wins)` | windows → embeddings, species scores, group scores |
| `Kinglet.classes` | one `(code, scientific_name, japanese_name)` per species; `Kinglet.common_names` |
| `kinglet.common_names(lang="en", path=None)` | the common names: `{vocabulary index: name}`, `{scientific name: name}` |
| `kinglet.fetch(name)` | the local path of a released file, downloaded on first use |
| `kinglet.cache_dir()` | where downloads are kept (`KINGLET_CACHE` changes it) |
| `kinglet.DownloadError` | raised when a download fails; its message says what to do |
| `kinglet.pack.read_species_csv(path)` | read a species list |
| `kinglet.pack.fold(headpack, species)` | the model output for a species list, in memory |
| `kinglet.pack.build_pack(headpack, species, out)` | the same, written to a file |
| `kinglet.perch.export_perch(model, headpack, out)` | the Perch-layout ONNX file ([Perch-Hoplite](perch-hoplite.md)) |
| `kinglet.embedding_from_feature(model, log["feature"], log["scale"], log["zero_point"])` | rebuild embeddings from the board's 8-bit features using the scale and zero point stored with them |
| `kinglet.boardlog.read(folder)`, `kinglet.boardlog.read_wav(path)` | read the microSD card of the board kit ([Reading a board's card](board-log.md)) |

`export_perch` and `embedding_from_feature` need the onnx package: `pip install "kinglet-bio[mcu]"`.

The [model card](https://github.com/0kam/kinglet/blob/main/MODEL_CARD.md) describes the model files,
their inputs and outputs, and the pack format.

**Next:** [Output columns](output-columns.md)
