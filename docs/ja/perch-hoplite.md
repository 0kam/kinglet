# Perch-Hoplite で使う

Perch-Hoplite は、大量の録音を検索したりラベルを付けたりするための Google のツールです。
埋め込みという、区間ごとの音を表す数値の並びを使います。
以下の手順で Perch-Hoplite に Kinglet を読み込み、自分の録音を検索できます。[Perch-Hoplite のサイト](https://github.com/google-research/perch-hoplite)

Perch-Hoplite は、ONNX 形式の Perch 2.0 モデルを読めます。
Kinglet は自分自身を同じ形式で書き出せます。そのため Perch-Hoplite は、Perch 2.0 の代わりに Kinglet を使えます。

Perch-Hoplite 1.0.2（`pip install "perch-hoplite[onnx]"`、TensorFlow なし）、Python 3.12、Linux で確かめました。

## 1. モデルのファイルを書き出す

Kinglet の仮想環境に `[mcu]` を追加します。ファイルの書き出しに必要な onnx パッケージが入ります。

```bash
pip install "kinglet-bio[mcu]"
kinglet export-perch --model s --out kinglet-s-perch.onnx
```

これで 2 つのファイルができます。

- `kinglet-s-perch.onnx`: 入力は `inputs`（batch, 160000）です。音を 1 回測った値をサンプルと呼びます。
  ここでは 1 秒あたり 32,000 サンプル（32 kHz）なので、5 秒で 160,000 サンプルです。
  出力は `embedding`、`spatial_embedding`、`spectrogram`、`label` です。
  名前と順番は、コミュニティが作った Perch 2.0 の ONNX ファイルと同じです。
- `kinglet-s-perch.labels.csv`: 14,795 のクラスの名前です。

Python からは `kinglet.perch.export_perch(model_file, headpack_file, out)` で書き出せます。

## 2. Perch-Hoplite で読み込む

`rec.flac` を自分の録音ファイルのパスに置き換えてください。

```python
from kinglet import decode
from perch_hoplite.taxonomy import namespace
from perch_hoplite.zoo import models_onnx

with open("kinglet-s-perch.labels.csv") as f:
    classes = namespace.ClassList.from_csv(f)
model = models_onnx.TaxonomyModelOnnx(
    model_path="kinglet-s-perch.onnx", sample_rate=32000, target_peak=None,
    output_map={"embedding": "embedding", "logits": "label", "frontend": "spectrogram"},
    class_list={classes.namespace: classes})

audio = decode("rec.flac")     # 32 kHz・モノラルの float32
outputs = model.embed(audio)
outputs.embeddings             # (windows, 1, 1536)
outputs.logits["kinglet"]      # (windows, 14795)。そのソフトマックスが Kinglet のスコアになる
```

デモの録音 1 本では、これらの埋め込みは Kinglet 自身の埋め込みと一致しました（コサイン類似度 0.9999997 以上）。
スコアは、その種や音グループが聞こえる可能性をモデルが 0 から 1 の値で表したものです。
ロジットのソフトマックスは、Kinglet のスコアと 7 × 10⁻⁷ 以内で一致しました。

**`target_peak=None` を使ってください。** 既定では、Perch-Hoplite はどの区間もピークが 0.25 になるように音量を変えます。
Kinglet はそのようには学習していません。そのため、スコアと埋め込みが少し変わってしまいます。

## 3. データベースを作って検索する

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
                           embedding_model=model)   # 手順 2 のモデル
worker.process_all()

query = outputs.embeddings[1, 0]
results = brutalism.brute_search(db, query, search_list_size=3,
                                 score_fn=score_functions.get_score_fn("dot"))
for r in results:                    # 良いものから順に
    window = db.get_window(r.window_id)
    print(db.get_recording(window.recording_id).filename, window.offsets, round(r.sort_score, 3))
```

デモの録音 3 本では、12 の区間が保存されました。
検索では、見本にした区間が類似度 1.0 で先頭に来ました。

## 制限

- **確かめていないもの:** Perch-Hoplite のノートブック。
  ノートブックはモデルを `model_key` で読み込み直します。Perch-Hoplite は Kinglet のキーを知りません。
  上の例のように、モデルを自分で渡してください。
- Perch-Hoplite は、音声を ffmpeg を通さず自分で読みます。
  32 kHz 以外のサンプリングレートでは、リサンプリングの結果が Kinglet と少し違うことがあります。
- `spatial_embedding` と `spectrogram` は、Kinglet 独自の特徴マップと対数メルスペクトログラムです。
  Perch 2.0 の出力とは形が違います。
- 他のプログラムでは、モデルが「Perch」と表示されることがあります。結果には Kinglet と記してください。

**次へ：** [Python API](python-api.md)
