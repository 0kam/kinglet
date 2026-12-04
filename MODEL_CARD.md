# Kinglet Model Card (models v0.4.0)

## Overview

The models are those of release v0.4.0; package v0.5 runs them unchanged. Changes between versions
are in CHANGELOG.md.

Kinglet models are CPU-first bioacoustic models knowledge-distilled from Perch 2.0 (Google,
Apache-2.0). Since v0.3 a model is a **trunk** plus a **regional head pack** ("distill once, fold
anywhere"): the trunk ONNX maps a 5 s / 32 kHz mono waveform to (a) a 1536-d embedding trained to
match the Perch 2.0 embedding and (b) a trunk feature; the pack is a linear head folding the full
**14,795-class Perch vocabulary** (iNat2024 taxa + FSD50K sound classes) onto your region's
species, a set of sound groups (human voice, vehicles, geophony, ...), and an explicit
background/"other" channel. Scores are softmax probabilities over the pack rows; the evaluated
species operating threshold is **0.1**, the operating point used by the Perch ecosystem.

| tier | backbone | params (trunk) | Intel Core i7-8565U (2018 laptop)* | Apple M4 Pro* | AMD Ryzen AI 7 PRO 350* |
|---|---|---|---|---|---|
| Kinglet-B | RegNetY-016 | 11.7 M | 158x realtime | 349x | 296x |
| Kinglet-S | EfficientNet-Lite0 | 5.3 M | 307x | 695x | 583x |
| Kinglet-XS | MobileNetV4-Conv-S | 4.5 M | 565x | 1,163x | 746x |
| *Perch 2.0 (teacher)* | | | 10.7x | 33.7x | 35.3x |
| *BirdNET V2.4* | | | 66.0x | 267x | 175x |
| *BirdNET+ V3.0* | | | 33.5x | 93.5x | 75.4x |

\* End to end — decoding a 10-minute 32 kHz 16-bit WAV with ffmpeg, windowing and the model — at
4 threads, laptops on mains power; median of five passes after a warm-up, each model as distributed
in its own process. Kinglet: FFT front end and the exact Japan pack (full 14,795-class head, read
at the listed species); the compact pack runs within 5% of it. BirdNET: consecutive 3-s segments,
as used by default. The ratio to Perch 2.0 depends on the machine: 8–15x (B), 17–29x (S) and
21–53x (XS). Values vary by about 10% with the state of a machine.

## Sound groups

Of the vocabulary's 198 FSD50K sound classes (+ Homo sapiens), 146 ship pre-assigned to 6 groups:
`human_voice` (20 classes), `vehicle` (24), `geophony` (15: rain, wind, thunder, water, fire),
`gunshot` (1; fireworks/explosion are deliberately kept out as classic confusers),
`domestic_animal` (10), `other_anthrophony` (76). 18 classes that overlap bird/wildlife species or
are source-ambiguous onomatopoeia stay ungrouped, and the 35 musical-instrument classes are left
out since the `music` group was removed in v0.3.2. A group's score is the sum of its members'
softmax probabilities; every pack carries the group rows.

**human_voice flags clear voices only.** The shipped threshold is 0.005, a fixed operating point
that flags 0.6% of the 60,158 WABAD windows. Measured on public data — LibriSpeech speech embedded
in WABAD soundscape windows at a given signal-to-noise ratio (B / S / XS):

| | clean speech | SNR 0 dB | −6 dB | −12 dB |
|---|---|---|---|---|
| detected at 0.005 | 1.00 / 1.00 / 1.00 | 0.56 / 0.58 / 0.68 | 0.41 / 0.42 / 0.49 | 0.24 / 0.27 / 0.28 |

Of the 352 WABAD windows in which two independent speech detectors (PANNs CNN14 and Silero VAD)
both find speech, the flag catches 48–50% at 0.005. Lowering the threshold to about 0.002 raises
that to 78–80% and flags 2.5% of all windows. **Do not use it as the only privacy mask**: at the
shipped threshold it misses about half of the audible voices. Where privacy matters, add a
dedicated voice activity detector — in the same embedded-speech test Silero VAD (default 0.5)
detected 0.94 / 0.73 / 0.47 at 0 / −6 / −12 dB while flagging 0.7% of the WABAD windows.

**The other groups** use fixed thresholds of the same kind. Measured on public data with the
v0.3.2 packs — FSD50K *eval* clips carrying a member label (uploader-disjoint from the training
source; 59–400 clips per group), clean and embedded at 0 dB in WABAD soundscape windows
(B / S / XS):

| group | threshold | detected, clean | detected, SNR 0 dB | WABAD windows flagged |
|---|---|---|---|---|
| gunshot | 0.0003 | 0.98 / 0.98 / 0.98 | 0.73 / 0.68 / 0.59 | 0.3–0.4% |
| domestic_animal | 0.003 | 0.84 / 0.78 / 0.82 | 0.56 / 0.53 / 0.50 | 0.3–0.4% |
| geophony (provisional) | 0.1 | 0.64 / 0.59 / 0.49 | 0.12 / 0.10 / 0.06 | 0.1% |
| vehicle (provisional) | 0.05 | 0.69 / 0.67 / 0.68 | 0.14 / 0.13 / 0.11 | 0.1% |

All thresholds are fixed operating points set during development, not confidence levels.
**geophony and vehicle are provisional features with limited performance**: they catch events
that dominate the window and miss most events no louder than the background (6–14% at 0 dB).
WABAD carries no labels for these sounds, so the flagged share mixes true events and false alarms.
Treat group rows as flags for review, not verdicts — loud impulsive events can co-flag
gunshot/vehicle — and re-tune the thresholds against your own deployment. `other_anthrophony` is
a catch-all and ships without a threshold (score exposed in the Python API; the CLI skips it).

## Files

Per tier: `kinglet-<t>-v0.4.0.power.onnx` (trunk, power-spectrogram input; use from Python),
`.onnx` (waveform input) and `.gemm-mel.onnx` (waveform input, faster on some ARM CPUs), `.pack-jp.npz`
(prebuilt compact Japan pack: 317 species + 146 group rows + other), `.headpack.npz` (full head +
calibration features). Shared:
`kinglet-v0.4.0.species-jp.csv` (the JP species list with authoritative vocabulary indices),
`kinglet-v0.4.0.reliability.csv` (per-class reliability tiers, below).
v0.2 single-file models (logits in the graph) are not supported by the v0.3 package and later.

Since v0.5 the package downloads what it needs from the GitHub release on first use (the `.power.onnx`
trunk and the `.headpack.npz`, checked by SHA-256) and folds the exact head in memory. The JP list now ships
inside the package, with scientific names, codes and vocabulary indices only (no Japanese names):

```
kinglet analyze recordings/ --model s --species JP      # or --species my_list.csv; no list: every class
```

`kinglet build-pack` still writes a pack file: the exact pack by default (the full head, 26–38 MB;
scores are the full softmax read at the listed species), or with `--compact` the ~2 MB approximate pack
with the ridge "other" row (as the prebuilt `.pack-jp.npz`) for microcontrollers and low-memory use.
`kinglet analyze --model FILE --pack FILE` runs any trunk with any pack, as in v0.4.

## Model inputs and outputs

- Input `waveform`: float32 `(batch, 160000)` — 5 s, 32 kHz, mono, amplitude in [-1, 1]; or, for the
  `.power.onnx` trunks, `power`: float32 `(batch, 501, 513)` — the power spectrogram of that window,
  `kinglet.power_spectrogram(waveform)` (1024-point FFT, hop 320, periodic Hann, centred frames with
  reflect padding). Same network and outputs; in Python the FFT is faster than the waveform trunk's
  in-graph DFT matrix product. `Kinglet` accepts either trunk.
- Output `embedding`: `(batch, 1536)` — projection into the Perch 2.0 embedding space. Since v0.4.0
  `Kinglet.run`, `Kinglet.analyze`, `kinglet.embedding_from_feature` and `kinglet analyze --embeddings` return it
  **L2-normalised** (unit length). The network's raw output (the ONNX `embedding` tensor, or
  `normalize=False`) is about 8–12 times as long as a Perch 2.0 embedding and varies in length
  between windows: ranked by raw inner product, as the Perch Hoplite search index ranks, Kinglet
  retrieval on WABAD lost up to 8.5 points of its ratio to Perch, and classifiers fitted on raw
  Kinglet embeddings with a fixed penalty kept 86–91% of Perch's cmAP instead of 96–101%. Unit
  length removes both; cosine similarities do not change. When you combine the two models (a shared
  archive, a classifier trained on Perch), L2-normalise the Perch 2.0 embeddings too.
- Output `feature`: `(batch, d)` — the trunk feature; scores = `softmax(feature @ W.T + b)` with
  `W, b` from the pack `.npz`, background column dropped (this is what `Kinglet.run` does).
  Row order: pack `codes` (species, then group-member classes, then "other"). An exact pack
  stores the full head as `W, b` and the full-head column of each pack row in `cols`; its scores
  are `softmax(feature @ W.T + b)[:, cols]`. `kinglet.pack.fold` returns the same fields in memory.
- A device that stores the trunk feature instead of the embedding (e.g. a microcontroller build
  logging the int8 feature, 1 byte per dimension) loses nothing: the embedding is one linear layer
  on top of the feature, and `kinglet.embedding_from_feature` applies it on the host
  (`pip install kinglet-bio[mcu]`):

  ```python
  import kinglet
  emb = kinglet.embedding_from_feature("kinglet-xs-v0.4.0.power.onnx", feature_int8, scale, zero_point)  # (n, 1536)
  ```

  `scale` and `zero_point` are the quantisation parameters of the device model's feature tensor
  (omit both for float features). Measured for Kinglet-XS with an int8 trunk on the 60,158 WABAD
  windows: cosine 0.990 between the restored and the fp32 embedding, and few-shot retrieval,
  linear-probe and cross-space readouts all within 1.5% of the fp32 model.
- `kinglet export-perch` (`kinglet.perch.export_perch`) writes a waveform trunk and its full head as one
  ONNX file in the input/output layout of the community Perch 2.0 ONNX: input `inputs` (batch, 160000);
  outputs `embedding` (unit length), `spatial_embedding` (the trunk's last feature map), `spectrogram`
  (the trunk's log-mel spectrogram, frames x mel bins) and `label` (logits over the 14,795 classes).

## Per-class reliability tiers

The tiers record how many training recordings each vocabulary class had. A training species is
assigned to a class by its eBird code and, failing that, its scientific name, and every recording
is counted once; 168 training species (4,514 of 428,484 recordings) have no class in the vocabulary.

| tier | training recordings | vocabulary classes | of the 317 JP classes |
|---|---|---|---|
| high | ≥ 100 | 996 | 237 |
| medium | 10–99 | 4,486 | 74 |
| low | 1–9 | 4,089 | 5 |
| softlabel_only | 0 | 5,224 | 1 (shtalb: dead row) |

The table shipped with v0.3.0 and v0.3.1 matched by eBird 2024 name only: it listed 87 classes
without recordings that had some, and counted a recording once per list it appeared in.

`softlabel_only` classes were never the labelled species of a training recording — the student
knows them only through the probabilities the teacher assigns to them on other sounds. 4,488 of
them are not birds (frogs, insects, mammals and sound classes) and 736 are.

The tiers say how much a class was heard, not how accurate it is. On the public benchmarks (WABAD
and seven BirdSet sets) accuracy relative to Perch 2.0 did not fall steadily with fewer training recordings:
the ratio of mean AP was 0.98 / 0.94 / 0.91 (B / S / XS) for `high`, 0.97 / 0.92 / 0.88 for `medium`
and 1.01 / 1.00 / 0.94 for `low` species, and 1.02 / 0.97 / 0.95 for the 12 WABAD species without
any training recording (95% intervals 0.75–1.30). Twelve species cannot settle the question,
though, and the benchmarks contain no other `softlabel_only` class: apart from the sound groups,
the accuracy of these classes is untested. Treat their detections as unverified.
`kinglet-v0.4.0.reliability.csv` (identical to v0.3.2) has the per-class table.

## Evaluation on public benchmarks (higher is better)

Class-mean average precision (cmAP) on [WABAD](https://zenodo.org/records/17293588) (60,158 5-s
windows, 1,189 species, 72 sites) and the seven [BirdSet](https://huggingface.co/datasets/DBD-research-group/BirdSet)
test sets, scored by folding the full-vocabulary output onto each benchmark's species list. No
benchmark recording was used in training. Two BirdSet sets, POW and HSN, served as development
gates; WABAD and the other five sets were scored only after the models had been frozen.

| | WABAD | POW | HSN | NES | PER | SNE | SSW | UHH |
|---|---|---|---|---|---|---|---|---|
| Perch 2.0 (teacher) | 0.291 | 0.540 | 0.527 | 0.404 | 0.229 | 0.350 | 0.473 | 0.383 |
| Kinglet-B v0.3.2 | 0.283 | 0.484 | 0.518 | 0.401 | 0.233 | 0.360 | 0.481 | 0.363 |
| Kinglet-S v0.3.2 | 0.269 | 0.463 | 0.501 | 0.393 | 0.215 | 0.338 | 0.459 | 0.353 |
| Kinglet-XS v0.3.2 | 0.259 | 0.445 | 0.487 | 0.386 | 0.207 | 0.323 | 0.452 | 0.348 |

Capacity ordering is monotone (XS < S < B) on all eight benchmarks. On WABAD, pooled AUPRC is
0.328 (B) / 0.312 (S) / 0.308 (XS) against 0.324 for Perch 2.0, and per site Kinglet-B stays within
±0.06 AUPRC of Perch 2.0 at all 72 sites (71 within ±0.05; median difference −0.009, S −0.020,
XS −0.025). The largest gap, POW, is the densest set (dawn chorus, 2.8 species per window).

Embedding compatibility with Perch 2.0 on the WABAD windows: mean cosine between the two models'
embeddings of the same window 0.868 (B) / 0.861 (S) / 0.834 (XS). Few-shot retrieval (k = 1, 5)
with Perch exemplars against a Kinglet archive reaches 99–100% (B), 97–98% (S), 95% (XS) of Perch's
own retrieval mAP, and 93–99% in the reverse direction. A linear probe trained on Perch embeddings
and applied unchanged to Kinglet embeddings keeps 93% (B) / 92% (S) / 86% (XS) of its cmAP with
per-dimension standardisation, and 100% / 98% / 96% with L2-normalised embeddings on both sides
(the v0.4.0 default for Kinglet); refitting it on standardised Kinglet embeddings recovers
100% / 100% / 97%.

Open-set false detections: the 317-species Japan list scored on the same eight test sets (381,911
windows), where almost no listed species occurs (69 of them are annotated in WABAD, 0–5 in each
BirdSet set), so nearly every bird is outside the list. A false detection is a listed species above
the threshold that is not annotated in that window. Kinglet is scored through the v0.3.2 Japan
pack, Perch 2.0 through its full-vocabulary softmax sliced to the list.

| | false detections per window | windows with any | recall on annotated listed species (WABAD) |
|---|---|---|---|
| Perch 2.0, p > 0.1 | 0.034 | 3.3% | 0.40 |
| Kinglet-B, p > 0.1 | 0.027 | 2.7% | 0.40 |
| Kinglet-S, p > 0.1 | 0.027 | 2.7% | 0.38 |
| Kinglet-XS, p > 0.1 | 0.021 | 2.0% | 0.36 |
| BirdNET+ V3, confidence > 0.1 / > 0.25 | 0.025 / 0.011 | 2.4% / 1.0% | 0.62 / 0.51 |
| BirdNET V2.4, confidence > 0.1 / > 0.25 | 0.017 / 0.004 | 1.6% / 0.4% | 0.23 / 0.15 |

These are single operating points, not a ranking. The rate depends on the avifauna: for Kinglet it
runs from under 0.002 per window (PER) to 0.05–0.07 (UHH), and close relatives of listed species
account for much of it (Goldcrest fires on 1–3% of the Sierra Nevada windows, where Golden-crowned
Kinglet lives). A real but unannotated call counts as a false detection for every model alike.
BirdNET has 313 (V3) and 299 (V2.4) of the 317 classes; a missing class cannot fire.

Mean embedding cosine to the teacher on held-out focal validation recordings: 0.871 (B),
0.868 (S), 0.842 (XS); v0.2 measured 0.880 / 0.864 / 0.829.

Pack-vs-exact-fold equivalence (the ridge "other" row vs computing the full 14,795-way softmax):
on held-out focal validation recordings (7,171 windows) the mean per-species probability error is
≤ 7e-5 and detections at 0.1 disagree on 1.9–2.3% of windows. On the 60,158 WABAD windows, "any
species ≥ 0.1" differs between pack and exact fold on 1.7–2.0% of windows with the Japan pack (a
foreign list there), and on 5.6–5.8% with packs built for each site's own species list — almost
always the pack missing a window the exact fold flags (about one in ten of the windows the exact
fold flags). The public benchmark results above use the exact fold.

## Known issues / limitations (v0.4.0)

- The ridge "other" row is an approximation: on bird-dense windows a single species probability
  can shift by up to ~0.5 vs the exact fold, and with a pack for the local species list about one
  in ten windows that the exact fold would flag at 0.1 falls below the threshold (see Evaluation).
  This applies to compact packs only (`--compact`, the prebuilt `.pack-jp.npz`); on a computer
  use `kinglet analyze --species` (or an exact pack from `kinglet build-pack`).
- human_voice catches clear voices and misses faint ones: about half of the audible voices in
  WABAD pass undetected at the shipped threshold (see Sound groups). It reduces privacy exposure
  but does not remove it; use a dedicated voice activity detector when that matters.
- Group TPRs were measured on FSD50K eval clips (the closest public match to the training
  distribution), not on field recordings of the events themselves. geophony and vehicle are
  provisional features with limited performance: they miss faint events by design.
- Species outside your species list fold into "other" and are never reported; list every species
  you may encounter. Without a list every class is reported, including species of other regions.
- Region folding is evaluated on WABAD (72 sites) and seven BirdSet soundscape sets; for regions
  and taxa they do not cover, the claim rests on the teacher's own generality. The reliability
  tiers show which classes had training recordings, not how accurate they are.
- Embeddings approximate Perch 2.0; for embedding-critical analyses prefer Kinglet-B, or Perch
  itself when compute allows.

## License and provenance

Apache-2.0 (see LICENSE, NOTICE). Distilled from Perch 2.0; most training audio carries
non-commercial Creative Commons licenses and the Macaulay Library research license — following the
precedent of Perch itself, the released weights are licensed Apache-2.0 with this provenance
disclosed. Training additionally uses BirdSet XCL (Xeno-canto-derived). Audio is not
redistributed; the headpacks contain trunk feature vectors (not audio) of 31,171 validation
windows from these recordings, used to fit the "other" row. Contact: Ryotaro Okamoto.
