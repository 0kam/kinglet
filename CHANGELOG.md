# Changelog

## Regional board kits (board-regions-v1)

- [Choose from 38 regional samples](https://0kam.github.io/kinglet/board-kit/#region-kits)
  alongside the separate Japan kit. Each ZIP pairs a Grove image with its Kinglet XS model.
- The board page recognizes the regional IDs. Each sample includes its own display names,
  species list, source credits and an offline copy of the page.
- [Build a custom kit](https://0kam.github.io/kinglet/board-region/) from the tagged source
  and the published board inputs. The source includes a table of 78 scientific-name changes.
- The Python package on PyPI stays at 0.5.0.

## 0.5.0 (2026-12-11)

The models are unchanged (release v0.4.0 files); the numbers they give are unchanged.

New:

- `kinglet demo`: downloads three public recordings and the model, analyses them and checks the result.
- Models are downloaded on first use from the v0.4.0 GitHub release, checked by SHA-256 and kept in the
  user's cache folder (`KINGLET_CACHE` overrides it); `kinglet download s xs b` fetches them ahead of time.
- `kinglet analyze --model s|xs|b --species JP|LIST.csv|ebird:REGION`; the exact head is folded in memory, so
  `build-pack` is no longer needed on a computer. Without `--species` every class is reported.
- `--format kinglet,birdnet,raven,audacity`: the BirdNET-Analyzer CSV columns, Raven selection tables and
  Audacity labels (species rows only; sound groups stay in the Kinglet table). A `common_name` column of the
  species list is passed through.
- Python: `kinglet.load(...)` and `Kinglet.analyze(path)` -> `Result` (`starts`, `embeddings`, `detections`,
  `group_scores`); the CLI writes its tables from the same detections. `Kinglet.group_thresholds`,
  `Kinglet.common_names`, `kinglet.stream`, `kinglet.fetch`, `kinglet.cache_dir`, `kinglet.pack.fold`.
- `kinglet export-perch` / `kinglet.perch.export_perch`: the model in the input/output layout of the community
  Perch 2.0 ONNX, tested with Perch-Hoplite 1.0.2.
- `kinglet --version`; documentation in English and Japanese (`docs/`); tests on Linux, Windows and macOS.
- `kinglet.boardlog`: reads the microSD card written by Kinglet XS on a Grove Vision AI Module V2 (window
  times, stored features, audio); with `embedding_from_feature` it gives the embeddings. The board's firmware,
  the clock and Bluetooth link (a XIAO nRF52840) and a ready-made kit are in `paper/mcu`; the kit is the
  "Board kit" pre-release. Docs: "Reading a board's card".
- **Common names.** Every species row gets a common name: English by default, from a table that ships with
  the package (IOC World Bird List v15.2, CC BY 3.0; Wikidata, CC0; FSD50K class names; credits in `NOTICE`).
  `--names LANG` (`kinglet.load(..., names="ja")`) picks another language from a separate multilingual file
  adapted from BirdNET+ Taxonomy v0.5-Nov2026 (CC BY-SA 4.0, not under the package's licence), downloaded on
  first use and checked by SHA-256 (`--names-file` for a local copy); without it Kinglet falls back to English
  with a one-line warning. `kinglet.common_names`. The tables are built by `names/build_names.py` from pinned
  public files.
  A species row uses its own `common_name`, then the name for its `scientific_name`, then the name at its `vocab_index`.

Fixed:

- Files with the same name in different folders no longer share a `file` value or overwrite each other's
  embedding file.
- An unreadable file no longer stops the run: it is skipped and listed at the end (exit status 1).
- Long files are decoded and scored in blocks of 128 windows. The CLI holds decoded audio one block at a time,
  and results are kept until the file is written.
  The windows are exactly those of v0.4.
- A missing ffmpeg or model file gives a one-line message (with an install hint for ffmpeg).
- Species lists saved by Excel as "CSV UTF-8" (with a byte-order mark) are read; lists may hold scientific
  names only; a missing column or another encoding stops with a clear message; species pinned to
  `vocab_index` -1 are reported as unmatched. Tables are written as UTF-8 on every OS.

Also fixed: concurrent downloads of the same file no longer collide; failed downloads give a one-line
message; a hop under one sample is refused (it looped for ever); `kinglet export-perch` checks for onnx before
downloading; console output cannot stop a run over a character it cannot show.

### Changes a v0.4.0 user will notice

Detections and scores are the same as in v0.4.0 for the same model, list and options. What changes:

- **Output encoding.** Tables are UTF-8 on every OS, without a byte-order mark. v0.4 used the system's
  encoding, so on Japanese Windows it wrote cp932 (Shift-JIS); Excel may now show names garbled when the file is
  double-clicked (see the docs, "Common problems").
- **Species-list encoding.** Lists are read as UTF-8 (with or without the byte-order mark). A Shift-JIS list,
  which v0.4 read on Japanese Windows, now stops with a message to save it as "CSV UTF-8".
- **`file` column.** It holds the path relative to the folder given on the command line
  (`recorder1/rec.wav`), not the bare file name. For a flat folder nothing changes.
- **Embedding file names.** Named after the whole file name, in the input's folders:
  `emb/recorder1/rec.wav.npz` (v0.4: `emb/rec.npz`).
- **Exit status.** `kinglet analyze` exits with status 1 when any file was skipped (v0.4 stopped at the first
  unreadable file).
- **Default model.** `--model` defaults to `s`, downloaded on first use; `--pack` is optional, and without
  `--species` every class is reported. `--model FILE --pack FILE` works as before.
- **`--out` without an extension.** A name with an extension (`det.csv`, `det.tsv`) is a file, as before. A name
  without one (`det`), or an existing folder, is now a folder holding `detections.csv` (v0.4 wrote a file named
  `det`).
- **Species lists.** A species listed twice is kept once (v0.4 reported it twice, using two of the top-k places);
  spaces around names are ignored (v0.4 found no match); `vocab_index` -1, an empty list or an out-of-range
  index now give a warning or a message.
- **Inputs.** macOS `._*` files are no longer read as recordings, and a file given twice is analysed once.
- **Messages.** The summary line counts all detections; warnings are one line; build-pack's eBird message names
  "an eBird region".
- **`common_name` column.** The Kinglet table always ends with a `common_name` column (v0.4: only when the
  species list had one), filled with English names unless `--names` gives another language; a `common_name` in
  the species list still wins. The `Common name` of the BirdNET, Raven and Audacity outputs is now that name
  where v0.4 showed the scientific name.
- **Pheasants in `JP`.** The model has one class for *Phasianus versicolor* and *P. colchicus*; `--species JP` now
  reports it as *P. versicolor* (Green Pheasant, the species native to Japan).
- **Japanese names.** Kinglet no longer ships the Japanese names of the Check-list of Japanese Birds. `JP` is now
  a list inside the package with scientific names and codes only, so the `japanese_name` column stays empty
  with `--species JP`; use `--names ja` for Japanese common names (in `common_name`). The v0.4.0 release
  assets are unchanged: `kinglet-v0.4.0.species-jp.csv` and the prebuilt `.pack-jp.npz` packs still hold those
  names, so `--pack kinglet-s-v0.4.0.pack-jp.npz` still fills `japanese_name`. `kinglet download` no longer
  fetches the species-jp file.

## 0.4.0 (2026-11-17)

The trunk weights, the headpacks, the prebuilt Japan packs, the species list, the reliability table
and the sound-group thresholds are identical to v0.3.2 (renamed). Changed:

- **Embeddings are L2-normalised by default** (breaking). `Kinglet.run`,
  `kinglet.embedding_from_feature` and `kinglet analyze --embeddings` return unit-length
  embeddings; `normalize=False` gives the raw output of v0.3. The raw embedding is about 8–12 times
  as long as a Perch 2.0 embedding and varies in length between windows, which cost up to 8.5 points
  of the retrieval ratio to Perch when ranked by inner product (the Perch Hoplite search index) and
  weakened the effective penalty of classifiers fitted on it. Directions, and so cosine
  similarities, are unchanged. When combining Kinglet with Perch 2.0 embeddings, L2-normalise the
  Perch embeddings too.
- **FFT front end**: `.power.onnx` trunks take the power spectrogram, which
  `kinglet.power_spectrogram` computes with numpy; `Kinglet` accepts either input. On 2,048 WABAD
  windows they match the training pipeline at embedding cosine ≥ 0.9999997.
- **Waveform trunks re-exported** (fix): the v0.3 `.onnx` trunks computed the angles of their DFT
  basis in float32. On a loud, clipped window with empty high bands this moved the spectrogram
  enough to lower the embedding cosine to the training pipeline to 0.9990–0.9999 (one of 2,048
  WABAD windows). The v0.4.0 `.onnx` trunks use a float64 basis and agree with the `.power.onnx`
  trunks at cosine ≥ 0.9999998. The `.gemm-mel.onnx` trunks were not affected.
- **`kinglet build-pack` writes exact packs by default** (the full 14,795-way softmax read at the
  listed species); `--compact` keeps the ~2 MB approximate pack. Existing packs keep working.

## 0.3.2 (2026-11-13)

The trunks, the species rows of every pack and the sound-group thresholds are identical to v0.3.1,
and v0.3.1 packs keep working. Rebuilt or added:

- **packs and headpacks** are rebuilt: the calibration features behind the "other" row are
  held-out validation recordings of the public training corpora. On the WABAD windows the v0.3.1
  and v0.3.2 Japan packs differ on "any species ≥ 0.1" in 0.8–1.0% of windows.
- **the `music` group is removed**: it proved unreliable. Its classes fold into "other"
  (v0.3.1 packs still report a `music` score — ignore it).
- `kinglet.embedding_from_feature` restores the Perch-space embedding from a stored trunk feature,
  and `kinglet build-pack --region` fetches a regional species list.
- The sound-group and open-set measurements in this card are now made on public data.

## 0.3.1 (2026-11-06)

Every pack carries the sound groups with operating thresholds (see MODEL_CARD.md, Sound groups).

## 0.3.0 (2026-11-06): full-vocabulary distillation + regional folding (changes since 0.2.0)

v0.2 distilled the teacher's softmax already folded onto 317 Japanese species + background, so the
student only ever knew Japan. v0.3 distills the **unfolded 14,795-class softmax** (teacher targets
only, no human labels; training data grew from ~76k to ~460k recordings by adding BirdSet XCL) and
folds at deployment time. Folding a pack takes seconds on a laptop (`kinglet build-pack`) and needs
no audio: species rows slice exactly from the full head; the "other" row is a ridge fit of the exact
out-of-pack logsumexp on calibration trunk features shipped with the release.

Folding at deployment time adds:

- **any-region deployment**: fold the same trunk onto any species list. On BirdSet soundscapes
  (regions never seen by our pipeline, scored with folded packs): Powdermill (48 spp, dawn chorus)
  cmAP B 0.484 / S 0.463 / XS 0.445; High Sierra (21 spp) 0.518 / 0.501 / 0.487. Teacher folded
  the same way: 0.540 / 0.527. BirdNET V2.4: 0.576 / 0.498. Kinglet-B reaches ~94% of the folded
  teacher's mean; capacity ordering is monotone (XS < S < B on every region metric).
- **sound groups** (below), including a human-voice flag that needs no extra training.
