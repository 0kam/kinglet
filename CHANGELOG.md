# Changelog

## 0.5.0.dev0 (unreleased)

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

Fixed:

- Files with the same name in different folders no longer share a `file` value or overwrite each other's
  embedding file.
- An unreadable file no longer stops the run: it is skipped and listed at the end (exit status 1).
- Long files are decoded and scored in blocks of 128 windows; memory no longer grows with file length.
  The windows are exactly those of v0.4.
- A missing ffmpeg or model file gives a one-line message (with an install hint for ffmpeg).
- Species lists saved by Excel as "CSV UTF-8" (with a byte-order mark) are read; lists may hold scientific
  names only; a missing column or another encoding stops with a clear message; species pinned to
  `vocab_index` -1 are reported as unmatched. Tables are written as UTF-8 on every OS.

Changed (noticeable for v0.4 users):

- The `file` column holds the path relative to the folder given on the command line
  (`recorder1/rec.wav`), not the bare file name. For a flat folder nothing changes.
- Embedding files are named after the whole file name and keep the input folders:
  `emb/recorder1/rec.wav.npz` (v0.4: `emb/rec.npz`).
- `--model` defaults to `s` (a downloaded model) and `--pack` is optional; `--model FILE --pack FILE` works
  as before.
- `kinglet analyze` exits with status 1 if any file was skipped.
- The summary line counts all detections; build-pack's eBird message names "an eBird region".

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
