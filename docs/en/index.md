# Kinglet

Kinglet finds bird species and other sounds in audio recordings.
It runs on an ordinary laptop, without a graphics card.
It is small and fast: months of recordings take hours, not weeks.

Kinglet gives three things for every 5-second piece of a recording:

- **species scores**: how likely each species is to be calling;
- **sound-group scores**: human voice, vehicles, rain and wind, and a few more;
- **an embedding**: 1,536 numbers that describe the sound, for search and for your own classifiers.

The models learned from [Perch 2.0](https://github.com/google-research/perch), a large model from Google.
They know the same 14,795 classes: birds, frogs, insects, mammals and everyday sounds.

## Start here

```bash
pip install kinglet-bio
kinglet demo
```

The second command downloads the model and three short public recordings.
It analyses them and checks the result.
Then read [Your first analysis](first-analysis.md).

You also need **ffmpeg**, a free program that reads audio files.
[Your first analysis](first-analysis.md) shows how to install it.

## Choosing a model

There are three models. They give the same kinds of output.

| model | speed on a 2018 laptop | accuracy on WABAD (Perch 2.0: 0.291) | first download |
|---|---|---|---|
| `s` (default) | 307x realtime | 0.269 | about 140 MB |
| `xs` | 565x realtime | 0.259 | about 140 MB |
| `b` | 158x realtime | 0.283 | about 130 MB |

Speed is end to end, on 4 threads of an Intel Core i7-8565U.
Accuracy is class-mean average precision on the WABAD soundscapes (72 sites, six continents).
Higher is better. The [model card](https://github.com/0kam/kinglet/blob/main/MODEL_CARD.md) has the details.

Use `s` unless you have a reason not to.
Use `xs` on slow computers. Use `b` when accuracy matters more than time.

## Pages

- [Your first analysis](first-analysis.md): install, run, read the result.
- [Your own species list](species-lists.md): report only the species of your area.
- [Checking detections and thresholds](checking-detections.md): listen before you trust a result.
- [Searching with embeddings](embeddings.md): find sounds like an example.
- [Use with Perch-Hoplite](perch-hoplite.md): Kinglet inside Google's search and labelling tools.
- [Output columns](output-columns.md): every file Kinglet writes.
- [Python API](python-api.md): Kinglet from your own scripts.
- [Common problems](troubleshooting.md): what an error means and what to do.

Kinglet is free software (Apache License 2.0).
The code is on [GitHub](https://github.com/0kam/kinglet).
