# 埋め込みで探す

見本に選んだ鳴き声と似た音を録音から探す方法を説明します。
埋め込みは、録音の 5 秒間の区間を表す 1,536 個の数値の並びです。
検索すると、見本の音に似ている順に区間が表示されます。

似た音の区間は、同じ向きを指す埋め込みになります。
埋め込みを使うと、例と似た鳴き声をさらに見つけられます。
また、Kinglet が知らない音の分類器を学習させることもできます。

## 埋め込みを保存する

録音の入ったフォルダーを指定します。デモを試す場合は、`recordings/` を `kinglet demo` が表示したフォルダーのパスに置き換えてください。

```bash
kinglet analyze "recordings/" --embeddings emb/
```

Kinglet は、録音ごとに 1 つのファイルを `emb/` に書き出します。フォルダーの構成は録音と同じです。
たとえば `emb/recorder1/20240501_050000.wav.npz` です。
それぞれのファイルには、2 つの配列が入っています。

- `t_start`: それぞれの区間の始まりの時刻です。単位は秒です。
- `embedding`: 区間ごとに 1 行、1,536 個の数値が 16 ビットの浮動小数点数で入ります。
  各行は**長さ 1** にそろえてあります。行内の値をそれぞれ 2 乗して足すと、約 1 になります。

## 例と似た区間を探す

このスクリプトは、すべての区間を、ある 1 つの区間との類似度の順に並べます。
必要なのは numpy だけです。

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

query = embs[1]                      # 例: 最初のファイルの 2 つ目の区間
similarity = embs @ query            # 長さ 1 の埋め込みなので、内積がコサイン類似度になる
for i in np.argsort(-similarity)[:5]:
    print(f"{files[i]}  {starts[i]:5.1f} s  {similarity[i]:.3f}")
```

デモの録音 3 本の埋め込みで検索すると、次のように表示されます。

```text
BIAL_20210420_071504_0-20s.flac    5.0 s  1.000
BIAL_20210420_071504_0-20s.flac   10.0 s  0.755
BIAL_20210420_071504_0-20s.flac    0.0 s  0.753
BIAL_20210420_071504_0-20s.flac   15.0 s  0.750
SCHF_20230422_045610_0-20s.flac   10.0 s  0.652
```

探すもとにした区間そのものが、類似度 1 で最初に来ます。
結果の良し悪しは、一覧の上のほうの区間を聞いて判断してください。
録音が多いときは、[Perch-Hoplite](perch-hoplite.md) のような検索用のインデックスを使ってください。

## Kinglet と Perch 2.0 を一緒に使う

Kinglet の埋め込みは、Perch 2.0 の埋め込みに近いものです。
WABAD は、ある場所で聞こえる音をまとめて録音したもの（サウンドスケープ）を集めたデータです。
同じ区間に対する 2 つのモデルの埋め込みのコサイン類似度の平均は、
0.87（`b`）、0.86（`s`）、0.83（`xs`）でした。
そのため、たとえば Kinglet で作った埋め込みの集まりを、Perch の例で検索できます。
少数の例による検索（few-shot retrieval）では、Perch 自身の検索精度の 93–100% を保ちました。

Kinglet は長さ 1 の埋め込みを返します。2 つのモデルを混ぜて使うときは、
Perch 2.0 の埋め込みも長さ 1 にそろえてください。

```python
perch = perch / np.linalg.norm(perch, axis=1, keepdims=True)
```

測定結果は [モデルカード](https://github.com/0kam/kinglet/blob/main/MODEL_CARD.md) にあります。

**次へ：** [Perch-Hoplite で使う](perch-hoplite.md)
