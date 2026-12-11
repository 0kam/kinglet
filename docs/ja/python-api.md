# Python API

Python のプログラムから録音を解析したい方のための使用例です。
Kinglet の API は、プログラムから呼び出して検出結果などを得るための関数の集まりです。

コマンドラインと Python は、同じコードを使います。
`kinglet analyze` が書き出すものは、すべて `Kinglet.analyze` から来ています。

## モデルを読み込んでファイルを解析する

```python
import kinglet

model = kinglet.load("s", species="JP")        # 初回にダウンロード
result = model.analyze("field_recording.wav")

for d in result.detections:
    print(d["start_s"], d["scientific_name"], round(d["score"], 3))
```

`kinglet.load(model="s", species=None, threads=4, names="en", names_file=None)`

- `model`: `"s"`、`"xs"`、`"b"` のどれかです。
- `species`: すべてのクラスなら `None`、日本の 317 種なら `"JP"` です。
  種リストの CSV のパス（[自分の種リスト](species-lists.md) を見てください）も使えます。
  CSV の列と同じキーを持つ dict のリストも使えます。
- `threads`: モデルが使う CPU のスレッド数です。
- `names`: 一般名の言語です。`"en"`（Kinglet に付いています）か、たとえば `"ja"` です。
  `names_file`: 多言語の名前ファイルが手元にあれば、そのパスです
  （[自分の種リスト](species-lists.md) の「一般名」を見てください）。種リストの `common_name` はそのまま使います。

`model.analyze(path, hop_s=5.0, top_k=3, min_score=0.1)` は、音声ファイル 1 つを ffmpeg で読みます。
読むときは、区間をひとまとまりずつ読みます。ffmpeg がファイルを読めないときは `RuntimeError` を出します。
4 つのフィールドを持つ `Result` を返します。

| フィールド | 内容 |
|---|---|
| `starts` | 区間の始まりの時刻（秒）。形は (n,) |
| `embeddings` | 区間ごとの埋め込み。形は (n, 1536)。各行の値をそれぞれ 2 乗して足すと 1 になります（長さ 1）。 |
| `detections` | dict のリスト。Kinglet の表の 1 行が 1 つの dict です |
| `group_scores` | dict。グループ名 → スコア（形は (n,)）。すべての音グループについて入ります |

それぞれの検出は、キー `start_s`、`end_s`、`label`、`scientific_name`、`japanese_name`、
`common_name`、`score`、`group`（音グループの行なら `True`）を持ちます。
スコアは、その種や音グループが聞こえる可能性をモデルが 0 から 1 の値で表したものです。

音グループのしきい値は `model.group_thresholds` にあります。

```python
voice = result.group_scores["human_voice"] >= model.group_thresholds["human_voice"]
```

## 低レベルの関数

これらは Kinglet v0.4 の関数です。今でも使えます。

```python
from kinglet import Kinglet, decode, windows

m = Kinglet("kinglet-s-v0.4.0.power.onnx", "jp.npz")       # モデルと、選んだ種のためのパック
starts, wins = windows(decode("field_recording.wav"))      # 32 kHz・モノラルの 5 秒区間
embeddings, scores, groups = m.run(wins)                   # (n, 1536), (n, species), {group: (n,)}
```

| 関数 | 働き |
|---|---|
| `kinglet.decode(path)` | 音声ファイルを 32 kHz・モノラルの float32 のサンプルにします（ffmpeg が必要）。1 サンプルは、ある瞬間の音を数値で表したものです。 |
| `kinglet.windows(audio, hop_s=5.0)` | サンプル → （始まりの時刻、160,000 サンプルの区間） |
| `kinglet.stream(path, hop_s=5.0)` | `windows(decode(path))` と同じですが、最大 128 区間ずつのまとまりで返します |
| `Kinglet(model_path, pack_path)` | モデルのファイルとパック（`.npz` ファイル、または `kinglet.pack.fold` が返すフィールド）。`names` と `names_file` も取ります |
| `Kinglet.run(wins)` | 区間 → 埋め込み、種のスコア、グループのスコア |
| `Kinglet.classes` | 種ごとに 1 つの `(code, scientific_name, japanese_name)`。`Kinglet.common_names` もあります |
| `kinglet.common_names(lang="en", path=None)` | 一般名: `{語彙の番号: 名前}` と `{学名: 名前}` |
| `kinglet.fetch(name)` | リリースされたファイルの、手元でのパス。初回にダウンロードします |
| `kinglet.cache_dir()` | ダウンロードしたファイルの置き場所（`KINGLET_CACHE` で変えられます） |
| `kinglet.DownloadError` | ダウンロードに失敗したときに出ます。メッセージに、どうすればよいかが書かれます |
| `kinglet.pack.read_species_csv(path)` | 種リストを読みます |
| `kinglet.pack.fold(headpack, species)` | 種リストに合わせたモデルの出力を、メモリ上に作ります |
| `kinglet.pack.build_pack(headpack, species, out)` | 同じものを、ファイルに書き出します |
| `kinglet.perch.export_perch(model, headpack, out)` | Perch と同じ構成の ONNX ファイル（[Perch-Hoplite で使う](perch-hoplite.md)） |
| `kinglet.embedding_from_feature(model, log["feature"], log["scale"], log["zero_point"])` | ボードに保存された 8 ビットの特徴量と、その尺度とゼロ点を使って埋め込みを復元します |
| `kinglet.boardlog.read(folder)`、`kinglet.boardlog.read_wav(path)` | ボードのキットの microSD カードを読みます（[ボードのカードを読む](board-log.md)） |

`export_perch` と `embedding_from_feature` には onnx パッケージが必要です: `pip install "kinglet-bio[mcu]"`。

モデルのファイル、その入力と出力、パックの形式は、[モデルカード](https://github.com/0kam/kinglet/blob/main/MODEL_CARD.md) で説明しています。

**次へ：** [出力の列](output-columns.md)
