# 出力の列

Kinglet の表を読むときや、別のソフトで検出結果を開くときに使うページです。
必要なファイルと、各列が何を表すかを調べられます。

`kinglet analyze` は、1 つまたは複数の形式で書き出します。形式は `--format` で、カンマで区切って選びます。

```bash
kinglet analyze recordings/ --format kinglet,birdnet,raven,audacity --out results/
```

| 形式 | ファイル | 内容 |
|---|---|---|
| `kinglet`（既定） | 表 1 つ: `detections.csv` | 種と音グループ |
| `birdnet` | 表 1 つ: `detections.birdnet.csv` | 種。BirdNET-Analyzer の列で書きます |
| `raven` | 録音ごとに 1 ファイル: `<recording>.selection.table.txt` | 種 |
| `audacity` | 録音ごとに 1 ファイル: `<recording>.labels.txt` | 種 |

**ファイルの置き場所。** `--out` にはファイルかフォルダーを指定します。

- 拡張子のある名前（`det.csv`、`det.tsv`）はファイルです。Kinglet v0.4 と同じです。
  ファイルには、表を 1 つだけ入れます。`--format kinglet`（既定）か `--format birdnet` です。
  拡張子にかかわらず、表はいつもカンマ区切りです。
  `--out` がないと、Kinglet の表は `kinglet_detections.csv` に書かれます。
- フォルダーに書き出すには、`results` のように拡張子のない名前を指定します。すでにあるフォルダーのパスも指定できます。
  フォルダーには、どの形式でも入れられます。`--out` がないと、他の形式は `kinglet_results/` に書かれます。
  録音ごとのファイルは、入力のフォルダー構成を保ちます。
  たとえば `results/recorder1/20240501_050000.wav.selection.table.txt` です。

どのファイルも UTF-8 のテキストです。

**同じフォルダーにもう一度書くとき。** Kinglet は、読めた録音のファイルを上書きします。
何も削除しません。今回読めなかった録音では、前回のファイルが残ります。最後のまとめに、その名前が出ます。

## どの行が書かれるか

スコアは、その種や音グループが聞こえる可能性をモデルが 0 から 1 の値で表したものです。
Kinglet は、5 秒の区間ごとに次の行を書きます。

- スコアの高い種。最大 `--top-k` 種（既定は 3）で、
  どれもスコアが `--min-score`（既定は 0.1）以上のものです。スコアの高い順に並びます。
- 次に、スコアがそのグループ独自のしきい値を超えた音グループ
  （[検出の確認としきい値](checking-detections.md) を見てください）。
  音グループは Kinglet の表にだけ書かれます。

種リストがない場合、「種」は音グループ以外の、Kinglet が知っているすべてのクラスを指します。
これには、カエル、昆虫、哺乳類や、楽器などの音も含まれます。

## `kinglet`: Kinglet の表

| 列 | 内容 |
|---|---|
| `file` | 録音です。指定したフォルダーの中でのパスで示します（フォルダーの区切りは `/`） |
| `start_s` | 区間の始まり。単位は秒 |
| `end_s` | 区間の終わり。単位は秒（`start_s` + 5） |
| `label` | 種リストの `ebird_code`。なければ学名。音グループの場合はグループの名前 |
| `scientific_name` | 学名（音グループでは空） |
| `japanese_name` | 種リストにこの列があれば、そこから取ります（Kinglet 自身はこの列を埋めません） |
| `score` | モデルのスコア。種は小数第 3 位まで、音グループは第 4 位まで |
| `common_name` | 一般名です。種リストにあればそれを、なければ英語か `--names` の言語の名前を入れます（[自分の種リスト](species-lists.md) の「一般名」）。音グループと、名前のないクラスでは空です |

## `birdnet`: BirdNET-Analyzer の列

`Start (s)`、`End (s)`、`Scientific name`、`Common name`、`Confidence`、`File` です。
これは BirdNET-Analyzer の CSV 出力の列名です。
そのため、この形式向けに作られた道具でこの表を読めます。
`Common name` には、一般名（Kinglet の表と同じもの）が入ります。なければリストの `japanese_name`、それもなければ学名が入ります。
`File` は、Kinglet が見つけたときの録音のパスです。

Kinglet のスコアは、BirdNET の確信度（confidence）とは違います。BirdNET に合うしきい値は、Kinglet には合いません。

## `raven`: Raven の選択テーブル

録音ごとに 1 つの、タブ区切りのファイルです。列は次のとおりです。
`Selection`、`View`、`Channel`、`Begin Time (s)`、`End Time (s)`、`Low Freq (Hz)`、`High Freq (Hz)`、
`Species Code`、`Scientific Name`、`Common Name`、`Confidence`。
それぞれの検出は、区間全体と、周波数の全範囲（0–16,000 Hz）を覆います。
16,000 Hz は、モデルが聞ける最も高い周波数です。モデルは 32 kHz の音声で動くためです。

## `audacity`: Audacity のラベル

録音ごとに 1 つの、タブ区切りのファイルです。見出し行はありません。
始まりの時刻、終わりの時刻、ラベルが入ります。ラベルは `Turdus philomelos 0.900` のように、名前とスコアです。

## 埋め込み

`--embeddings DIR` は、録音ごとに 1 つの `.npz` ファイルを書き出します。配列は `t_start`（秒）と `embedding` です。
埋め込みの各行には 1,536 個の値が 16 ビットの浮動小数点数で入ります。
各行の長さは 1 です。行内の値をそれぞれ 2 乗して足すと、約 1 になります。[埋め込みで探す](embeddings.md)

**次へ：** [よくある問題](troubleshooting.md)
