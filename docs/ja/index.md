# ホーム

Kinglet は、野外で録った音から鳥の種やそのほかの音を見つけるソフトウェアです。
グラフィックボードのないノートパソコンで、録音を 5 秒ずつ解析します。
このガイドでは、いつ、何の音が検出されたかを表にする方法を説明します。

## Kinglet の 2 つの使い方

1. コンピューターで、すでに録音してある音を解析します。これが主な使い方です。
2. 小さなボードで、内蔵マイクが拾った音をその場で判別します。
   このキットは、小さなボードで音を判別できることを確かめるための試作品です。今のところは机の上で遊ぶおもちゃです。

どちらも同じ系列のモデルを使います。ボードで動くのは、いちばん小さい Kinglet XS です。

## 何をしたいですか？

- [ノートパソコンで録音を解析する](first-analysis.md)
- [調査地域の種だけを報告する](species-lists.md)
- [検出結果が正しいか確かめる](checking-detections.md)
- [見本に似た音を探す](embeddings.md)
- [Perch-Hoplite で Kinglet を使い、録音を検索してラベルを付ける](perch-hoplite.md)
- [小さなボードで Kinglet を試す](microcontroller.md)
- [39 地域からボードキットを選ぶ](board-kit.md#region-kits)
- [ボードがカードに書き込んだ内容を読む](board-log.md)
- [Python から Kinglet を使う](python-api.md)

## Kinglet を入れてデモを試す

Python 3.10 以降と、音声ファイルを読むためのプログラム ffmpeg が必要です。
[はじめての解析](first-analysis.md) の手順で、Python の仮想環境を作って有効にしてください。
その環境で次の 2 行を入力すると、Kinglet をインストールし、録音例 3 本で結果を確かめられます。

```bash
pip install kinglet-bio
kinglet demo
```

**次へ：** [Kinglet とは](about.md)
