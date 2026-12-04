# はじめての解析

このページでは、何もない状態から、検出結果の表を得るまでを説明します。

## 1. Python と ffmpeg を入れる

Python 3.10 以降が必要です。
**ffmpeg** も必要です。Kinglet は、どの形式の音声ファイルも ffmpeg で読みます。

| システム | コマンド |
|---|---|
| Windows | `winget install Gyan.FFmpeg` |
| macOS | `brew install ffmpeg`（[Homebrew](https://brew.sh) が必要） |
| Ubuntu, Debian | `sudo apt install ffmpeg` |
| conda（どのシステムでも） | `conda install -c conda-forge ffmpeg` |

入れたあとは、新しいターミナルを開いてください。新しいプログラムをシステムが見つけられるようにするためです。

## 2. Kinglet を入れる

```bash
pip install kinglet-bio
```

仮想環境を使うと、Kinglet を他の Python パッケージと分けておけます。

```bash
python -m venv kinglet-env
source kinglet-env/bin/activate      # Windows: kinglet-env\Scripts\activate
pip install kinglet-bio
```

## 3. デモを動かす

```bash
kinglet demo
```

初回は、モデル（約 140 MB）と 20 秒の録音 3 本をダウンロードします。
録音は、サウンドスケープの公開データセット WABAD のものです。
2 本はドイツ、1 本はポーランドで録られました。

デモは表を表示し、それを期待される結果と照らし合わせます。

```text
file                               start_s end_s  scientific_name            score
BIAL_20210420_071504_0-20s.flac        0.0   5.0  Phylloscopus collybita     0.624
BIAL_20210420_071504_0-20s.flac        0.0   5.0  Turdus philomelos          0.230
BIAL_20210420_071504_0-20s.flac        5.0  10.0  Turdus philomelos          0.900
...
OK: all 19 detections match the expected ones (scores within 0.01).
```

`OK` と出れば、Kinglet はあなたのコンピュータで動いています。

## 4. 自分の録音を解析する

録音を 1 つのフォルダに入れてください。サブフォルダがあってもかまいません。
Kinglet は WAV、FLAC、MP3、OGG、M4A、WMA、AAC、Opus のファイルを読めます。

```bash
kinglet analyze recordings/
```

Kinglet は、今いるフォルダに `kinglet_detections.csv` を書き出します。
処理中は、ファイルごとに 1 行を表示します。

種リストがないと、Kinglet は知っているすべてのクラスを出します。
そのため、他の大陸の鳥が誤って出ることがあります。
できるだけ早く、調査地域の種のリストを加えてください。

```bash
kinglet analyze recordings/ --species JP              # 日本の 317 種
kinglet analyze recordings/ --species my_species.csv  # 自分のリスト
```

リストの作り方は [自分の種リスト](species-lists.md) で説明しています。

## 5. 結果を読む

1 行は、5 秒の区間 1 つの中の、1 つの種または 1 つの音グループです。
たとえば、デモの録音を、デモのドイツの種リストで解析すると次のようになります（どちらもデモが表示するフォルダにあります）。

```bash
kinglet analyze DEMO_FOLDER --species DEMO_FOLDER/regionlist_de.csv
```

```text
file,start_s,end_s,label,scientific_name,japanese_name,score,common_name
BIAL_20210420_071504_0-20s.flac,0.0,5.0,comchi1,Phylloscopus collybita,,0.624,Common Chiffchaff
BIAL_20210420_071504_0-20s.flac,0.0,5.0,sonthr1,Turdus philomelos,,0.230,Song Thrush
```

- `file`: 録音です。指定したフォルダの中でのパスで示します。
- `start_s`, `end_s`: 区間の始まりと終わりです。単位は秒です。
- `label`: リストにある種のコード（リストにコードがなければ名前）です。または `human_voice` のような音グループです。
- `score`: 0 から 1 の間の確率です。
- `common_name`: 一般名です。既定では英語で、`--names ja` を加えると和名になります。

既定では、Kinglet は 1 つの区間につき最大 3 種を残します。どれもスコアが 0.1 以上のものです。
これは `--top-k` と `--min-score` で変えられます。
すべての列と形式は [出力の列](output-columns.md) で説明しています。

スコアは証拠ではありません。使う前に、検出の一部を聞いて確かめてください。
やり方は [検出の確認としきい値](checking-detections.md) にあります。

## モデルと出力を選ぶ

```bash
kinglet analyze recordings/ --model xs                               # 一番速いモデル
kinglet analyze recordings/ --format raven,audacity --out results/   # Raven や Audacity で開けるファイル
kinglet analyze recordings/ --embeddings emb/                        # 埋め込みも保存する
```

## 長い処理について知っておくこと

- **区間は 5 秒です。** 区間は 5 秒ごとに始まります（`--hop` で変えられます）。
  5 秒そろった区間だけを解析します。そのため、ファイルの最後の最大 5 秒は飛ばされます。
  22 秒のファイルからは 4 つの区間ができます。最後の 2 秒は解析されません。
  5 秒より短いファイルは、無音で埋めて 1 つの区間にします。
- **読めないファイルは飛ばします。** Kinglet は最後にそれらを一覧で示し、他のファイルの処理を続けます。
  そのあと、コマンドはエラーの状態で終わります。スクリプトがそれに気づけるようにするためです。
  macOS が SD カードに作るメタデータのファイル（`._*.wav`）は、録音として扱いません。
- **長いファイルでも大丈夫です。** Kinglet はファイルを少しずつ読みます。
  ファイルが長くなっても、使うメモリは増えません。
- **別のフォルダに同じ名前のファイルがあっても大丈夫です。** `file` の列にはフォルダも残ります。
  たとえば `recorder1/20240501_050000.wav` と `recorder2/20240501_050000.wav` です。
- **調査地でインターネットが使えない場合は、** 接続できる場所で一度 `kinglet download s` を実行してください。
  [よくある問題](troubleshooting.md) を見てください。
