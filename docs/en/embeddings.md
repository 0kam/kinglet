# Searching with embeddings

Use this page to find calls that sound like an example you choose.
An embedding is a list of 1,536 numbers describing one 5-second section of a recording.
The search lists the sections, called windows, in order of similarity to your example.

Windows that sound alike have embeddings that point the same way.
You can use them to find more calls like an example,
or to train a classifier for a sound that Kinglet does not know.

## Save the embeddings

Use the folder that holds your recordings. To try the demo, replace `recordings/` with the folder printed by `kinglet demo`.

```bash
kinglet analyze "recordings/" --embeddings emb/
```

Kinglet writes one file per recording into `emb/`, in the same folders as the recordings:
`emb/recorder1/20240501_050000.wav.npz`.
Each file holds two arrays:

- `t_start`: the start time of every window, in seconds;
- `embedding`: one row of 1,536 numbers per window, stored as 16-bit floats.
  Each row is scaled to **unit length**. If you square its numbers and add them up, you get about 1.

## Find windows like an example

This script ranks all windows by their similarity to one window.
It needs only numpy.

```python
from pathlib import Path

import numpy as np

files, starts, embs = [], [], []
for path in sorted(Path("emb").rglob("*.npz")):
    with np.load(path) as z:
        files += [path.relative_to("emb").as_posix()[: -len(".npz")]] * len(z["t_start"])
        starts.append(z["t_start"])
        embs.append(z["embedding"].astype(np.float32))
starts, embs = np.concatenate(starts), np.concatenate(embs)

query = embs[1]                      # an example: the second window of the first file
similarity = embs @ query            # unit-length embeddings: the dot product is the cosine similarity
for i in np.argsort(-similarity)[:5]:
    print(f"{files[i]}  {starts[i]:5.1f} s  {similarity[i]:.3f}")
```

With embeddings from the three demo recordings, the script prints these matches.

```text
BIAL_20210420_071504_0-20s.flac    5.0 s  1.000
BIAL_20210420_071504_0-20s.flac   10.0 s  0.755
BIAL_20210420_071504_0-20s.flac    0.0 s  0.753
BIAL_20210420_071504_0-20s.flac   15.0 s  0.750
SCHF_20230422_045610_0-20s.flac   10.0 s  0.652
```

The query window itself comes first, with similarity 1.
Listen to the windows at the top of the list to judge the result.
For many recordings, use a search index such as [Perch-Hoplite](perch-hoplite.md).

## Using Kinglet and Perch 2.0 together

Kinglet's embeddings are close to those of Perch 2.0.
WABAD contains soundscapes, recordings of the mix of sounds at a place.
On these recordings, the mean cosine similarity between the two models' embeddings
of the same window is 0.87 (`b`), 0.86 (`s`) and 0.83 (`xs`).
So you can, for example, search a Kinglet archive with Perch examples.
In few-shot retrieval this kept 93–100% of Perch's own retrieval accuracy.

Kinglet returns unit-length embeddings. When you mix the two models,
scale the Perch 2.0 embeddings to unit length too:

```python
perch = perch / np.linalg.norm(perch, axis=1, keepdims=True)
```

The [model card](https://github.com/0kam/kinglet/blob/main/MODEL_CARD.md) has the measurements.

**Next:** [Use with Perch-Hoplite](perch-hoplite.md)
