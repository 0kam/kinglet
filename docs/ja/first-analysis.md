# はじめての解析

自分のパソコンで初めて鳥の録音を解析する方のための手順です。
まず録音例 3 本で Kinglet の動作を確かめ、次に自分の録音から検出結果の表を作ります。

## 1. ターミナルを開いて Python と ffmpeg を入れる { #open-a-terminal }

> **指定したフォルダーでターミナルを開くには**　macOS と Linux では「ターミナル」を開きます。
> `cd "/path/to/folder"` の引用符の中をフォルダーのフルパスに置き換えて入力し、Enter キーを押します。
> Windows では「コマンド プロンプト」を開きます。`cd /d "C:\path\to\folder"` の引用符の中を同じように置き換えて入力し、Enter キーを押します。
> パスに空白がある場合は、引用符を付けたままにしてください。これで、そのフォルダーでコマンドを実行できます。

[python.org](https://www.python.org/downloads/) から Python 3.10 以降をインストールします。

Kinglet は **ffmpeg** というソフトで音声ファイルを読みます。お使いのシステムに合うコマンドでインストールしてください。

| システム | コマンド |
|---|---|
| Windows | `winget install Gyan.FFmpeg` |
| macOS | `brew install ffmpeg`（[Homebrew](https://brew.sh) が必要） |
| Ubuntu, Debian | `sudo apt install ffmpeg` |
| conda（どのシステムでも） | `conda install -c conda-forge ffmpeg` |

入れたあとは、新しいターミナルを開いてください。新しいプログラムをシステムが見つけられるようにするためです。

## 2. Kinglet を入れる

Kinglet と必要なパッケージをまとめて入れるために、仮想環境を作ります。そのまま同じターミナルで有効にします。

macOS と Linux では次の 2 行を実行します。

```bash
python3 -m venv kinglet-env
. kinglet-env/bin/activate
```

Windows では「コマンド プロンプト」で次の 2 行を実行します。

```bat
python -m venv kinglet-env
kinglet-env\Scripts\activate.bat
```

有効にすると、`python` と `pip` はその環境で動きます。ここに Kinglet をインストールします。

```bash
pip install kinglet-bio
```

あとで新しいターミナルを開いたら、このフォルダーに戻り、環境を有効にする 2 行目だけをもう一度実行します。

## 3. デモを動かす

```bash
kinglet demo
```

初回は、Kinglet が音を識別するために使うモデル（約 130～140 MB）をダウンロードします。
野外の録音を集めた公開データセット WABAD から、20 秒の録音例も 3 本ダウンロードします。
2 本はドイツ、1 本はポーランドで録られました。

デモは検出結果の表を表示し、見本と照合します。以下は実行例の一部です。

```text
file                               start_s end_s  scientific_name            score
BIAL_20210420_071504_0-20s.flac        0.0   5.0  Phylloscopus collybita     0.624
BIAL_20210420_071504_0-20s.flac        0.0   5.0  Turdus philomelos          0.230
BIAL_20210420_071504_0-20s.flac        5.0  10.0  Turdus philomelos          0.900
...

OK: all 19 detections match the expected ones (scores within 0.01).
The recordings are in /tmp/kinglet-guide/kinglet/demo (WABAD excerpts, CC BY-NC 4.0).
Recording credits: /tmp/kinglet-guide/kinglet/demo/ATTRIBUTION.md
Next: kinglet analyze YOUR_FOLDER --species JP   (or --species your_list.csv)
```

`OK` と出れば、Kinglet はお使いのコンピューターで動いています。
自分の画面で、`The recordings are in` と `(WABAD excerpts` の間にあるフォルダーのパスをコピーしてください。
パスに含まれる空白はそのままにします。手順 5 で使います。

## 4. 自分の録音を解析する

録音を `recordings` というフォルダーに入れてください。サブフォルダーがあってもかまいません。
Kinglet は WAV、FLAC、MP3、OGG、M4A、WMA、AAC、Opus のファイルを読めます。
`recordings` が入っているフォルダーで、次のコマンドを実行します。

```bash
kinglet analyze recordings/
```

Kinglet は、今いるフォルダーに `kinglet_detections.csv` を書き出します。
処理中は、ファイルごとに 1 行を表示します。

種リストがないと、Kinglet が識別できるすべての種や音が候補になります。
そのため、他の大陸の鳥が誤って出ることがあります。
調査地に合う種リストを選んでください。日本の録音には、付属の 317 種のリストを使えます。

```bash
kinglet analyze recordings/ --species JP
```

自分の種リストを使う場合は、`recordings` フォルダーと同じ場所に `my_species.csv` として保存します。
ファイルが用意できたら、次のコマンドで解析します。リストの作り方は [自分の種リスト](species-lists.md) で説明しています。

```bash
kinglet analyze recordings/ --species my_species.csv
```

## 5. 結果を読む

Kinglet は録音を 5 秒の区間に分けて調べます。
表の 1 行は、その区間で見つかった 1 種、または「人の声」などの音グループを表します。
デモでは、ポーランドの録音も含め、3 本とも同じドイツの種リスト（`regionlist_de.csv`）で解析します。
同じ結果を得るには、次のコマンドの `DEMO_FOLDER` の 2 か所に、手順 3 でコピーしたフォルダーのパスを入れてください。
このコマンドは、デモの結果を `results/detections.csv` に書き出します。

```bash
kinglet analyze "DEMO_FOLDER" --species "DEMO_FOLDER/regionlist_de.csv" --out results/
```

```text
file,start_s,end_s,label,scientific_name,japanese_name,score,common_name
BIAL_20210420_071504_0-20s.flac,0.0,5.0,comchi1,Phylloscopus collybita,,0.624,Common Chiffchaff
BIAL_20210420_071504_0-20s.flac,0.0,5.0,sonthr1,Turdus philomelos,,0.230,Song Thrush
```

- `file`: 録音です。指定したフォルダーの中でのパスで示します。
- `start_s`, `end_s`: 区間の始まりと終わりです。単位は秒です。
- `label`: リストにある種のコード（リストにコードがなければ名前）です。または `human_voice` のような音グループです。
- `score`: スコアは、その種や音グループが聞こえる可能性をモデルが 0 から 1 の値で表したものです。
- `common_name`: 一般名です。既定では英語で、`--names ja` を加えると和名になります。

既定では、Kinglet は 1 つの区間につき最大 3 種を残します。どれもスコアが 0.1 以上のものです。
これは `--top-k` と `--min-score` で変えられます。
すべての列と形式は [出力の列](output-columns.md) で説明しています。

スコアは証拠ではありません。使う前に、検出の一部を聞いて確かめてください。
やり方は [検出の確認としきい値](checking-detections.md) にあります。

## モデルと出力を選ぶ

速く解析したいときは `xs` を選びます。検出を聞いて確かめるときは、Raven や Audacity 用のファイルを保存できます。
区間ごとの音を数値の並びで表した「埋め込み」も保存できます。

```bash
kinglet analyze recordings/ --model xs
kinglet analyze recordings/ --format raven,audacity --out results/
kinglet analyze recordings/ --embeddings emb/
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
- **別のフォルダーに同じ名前のファイルがあっても大丈夫です。** `file` の列にはフォルダーも残ります。
  たとえば `recorder1/20240501_050000.wav` と `recorder2/20240501_050000.wav` です。
- **調査地でインターネットが使えない場合は、** 接続できる場所で一度 `kinglet download s` を実行してください。
  [よくある問題](troubleshooting.md) を見てください。

**次へ：** [自分の種リスト](species-lists.md) · [検出の確認としきい値](checking-detections.md)
