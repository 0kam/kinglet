# Use with Perch-Hoplite

[Perch-Hoplite](https://github.com/google-research/perch-hoplite) is Google's toolkit
for searching and labelling large audio collections with embeddings.
It can read a Perch 2.0 model in ONNX format.
Kinglet can write itself in the same format, so Perch-Hoplite can use Kinglet instead.

Tested with Perch-Hoplite 1.0.2 (`pip install "perch-hoplite[onnx]"`, no TensorFlow), Python 3.12, Linux.

## 1. Write the model file

```bash
pip install "kinglet-bio[mcu]"          # adds the onnx package that writes the file
kinglet export-perch --model s --out kinglet-s-perch.onnx
```

This writes two files:

- `kinglet-s-perch.onnx`: input `inputs` (batch, 160000), that is 5 s at 32 kHz;
  outputs `embedding`, `spatial_embedding`, `spectrogram` and `label`,
  the names and order of the community Perch 2.0 ONNX file;
- `kinglet-s-perch.labels.csv`: the 14,795 class names.

From Python: `kinglet.perch.export_perch(model_file, headpack_file, out)`.

## 2. Load it in Perch-Hoplite

```python
from perch_hoplite.taxonomy import namespace
from perch_hoplite.zoo import models_onnx

with open("kinglet-s-perch.labels.csv") as f:
    classes = namespace.ClassList.from_csv(f)
model = models_onnx.TaxonomyModelOnnx(
    model_path="kinglet-s-perch.onnx", sample_rate=32000, target_peak=None,
    output_map={"embedding": "embedding", "logits": "label", "frontend": "spectrogram"},
    class_list={classes.namespace: classes})

outputs = model.embed(audio)   # audio: mono float32 at 32 kHz, e.g. kinglet.decode("rec.flac")
outputs.embeddings             # (windows, 1, 1536)
outputs.logits["kinglet"]      # (windows, 14795); their softmax gives Kinglet's scores
```

On a demo recording, these embeddings matched Kinglet's own (cosine similarity at least 0.9999997).
The softmax of the logits matched Kinglet's scores to within 7 × 10⁻⁷.

**Use `target_peak=None`.** By default Perch-Hoplite scales every window to a peak of 0.25.
Kinglet was not trained that way, and its scores and embeddings then change a little.

## 3. Build a database and search it

```python
from ml_collections import config_dict
from perch_hoplite.agile import embed, source_info
from perch_hoplite.db import brutalism, db_loader, score_functions

sources = source_info.AudioSources(audio_globs=(source_info.AudioSourceConfig(
    dataset_name="demo", base_path="recordings", file_glob="*.flac",
    min_audio_len_s=0.0, target_sample_rate_hz=32000),))
cfg = config_dict.ConfigDict()
cfg.model_path, cfg.sample_rate = "kinglet-s-perch.onnx", 32000
model_config = embed.ModelConfig(model_key="kinglet_s_perch_layout", embedding_dim=1536, model_config=cfg)
db = db_loader.create_new_usearch_db(db_path="kinglet_db", embedding_dim=1536)
worker = embed.EmbedWorker(audio_sources=sources, model_config=model_config, db=db,
                           embedding_model=model)   # the model from step 2
worker.process_all()

query = outputs.embeddings[1, 0]
results = brutalism.brute_search(db, query, search_list_size=3,
                                 score_fn=score_functions.get_score_fn("dot"))
for r in results:                    # best first
    window = db.get_window(r.window_id)
    print(db.get_recording(window.recording_id).filename, window.offsets, round(r.sort_score, 3))
```

With the three demo recordings this stored 12 windows.
The search returned the query window first, with score 1.0.

## Limits

- **Not tested:** the Perch-Hoplite notebooks.
  They reload the model by its `model_key`, and Perch-Hoplite does not know a Kinglet key.
  Pass the model yourself, as above.
- Perch-Hoplite reads the audio itself, not through ffmpeg.
  At sample rates other than 32 kHz its resampling may differ slightly from Kinglet's.
- `spatial_embedding` and `spectrogram` are Kinglet's own feature map and log-mel spectrogram.
  They do not have the shapes of the Perch 2.0 outputs.
- Other programs may show the model as "Perch". Label your results as Kinglet.
