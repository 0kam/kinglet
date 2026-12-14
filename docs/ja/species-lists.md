# 自分の種リスト

種リストは、調査地にどの種がいる可能性があるかを Kinglet に伝えます。
表計算ソフトで自分の種リストを作り、録音の解析に使えます。
Kinglet は、その種だけを出すようになります。

## リストが役立つ理由

Kinglet は、世界中の 14,795 のクラスを知っています。
リストがないと、調査地の種に似た声の、他の大陸の種を出すことがあります。
リストを使うと、こうした誤りがなくなります。リストにある種のスコアは変わりません。
スコアは、その種や音グループが聞こえる可能性をモデルが 0 から 1 の値で表したものです。

## Kinglet に付いているリスト

```bash
kinglet analyze recordings/ --species JP
```

`JP` は、日本の鳥 317 種のリストです。Kinglet に付いています。
中身は学名とコードだけです。和名がほしいときは `--names ja` を加えてください（下の「一般名」）。

## 自分のリストを作る

リストは CSV ファイルです。必要な列は `scientific_name` の 1 つだけです。

```text
scientific_name,common_name
Turdus philomelos,Song Thrush
Phylloscopus collybita,Common Chiffchaff
Erithacus rubecula,European Robin
```

```bash
kinglet analyze recordings/ --species my_species.csv
```

必須でない列:

| 列 | 働き |
|---|---|
| `ebird_code` | 短いコードです。`label` の列に書かれます（ない場合は学名を使います） |
| `common_name` | その種に付ける自分の名前です。Kinglet が付ける名前の代わりに使われます（下の「一般名」） |
| `japanese_name` | `japanese_name` の列に書かれます（Kinglet 自身はこの列を埋めません） |
| `vocab_index` | Perch 2.0 の語彙の中での、その種の行です。`-1` は語彙にない種を表します |

**Excel から保存するとき。** 「CSV UTF-8」を選んでください。他の文字コードでは、Kinglet はメッセージを出して止まります。

名前の前後の空白は無視します。2 回書かれた種は 1 回として扱います。

PyPI で配布している Kinglet 0.5.0 は、リストの学名を Perch 2.0 の語彙から探します。
[地域別ボードのビルド](board-region.md)では、さらに学名の変更 78 件をまとめた対応表を使います。
たとえば *Schoeniclus schoeniclus*（オオジュリン）は、モデルの *Emberiza schoeniclus* に対応します。
キットの `species.csv` には元の学名と ID が残り、モデル側の学名が `class_name` に入ります。
分割された種は個別に確認してください。パソコンで解析するときに対応するクラスが見つからないと、次のような警告が出ます。

```text
WARNING: 1 species are not in the model's vocabulary and are never detected: macbus1
```

綴りを確かめるか、その種の別の名前を試してください。
語彙にない種は、決して検出されません。

## eBird からのリスト

eBird から、どの国や地域の種リストも得られます。
無料の eBird API キーが必要です。<https://ebird.org/api/keygen> で取得できます。

```bash
kinglet analyze recordings/ --species ebird:US-CA --ebird-key YOUR_KEY
```

キーは、環境変数 `EBIRD_API_KEY` に一度設定しておくこともできます。
Kinglet は、受け取ったリストを出力の隣に `kinglet_detections.species.csv` として保存します。
それを編集して、`--species` でもう一度使えます。

## 一般名

Kinglet は、出力するすべての種に一般名を付けます。
Kinglet の表では最後の列（`common_name`）に、
BirdNET、Raven、Audacity の出力では名前の欄に入ります。

一般名は、既定では英語です。英語の名前は Kinglet に付いています。
他の言語の名前は別のファイルにあります。言語を指定したとき、Kinglet が初回にダウンロードします。
和名を表示するには、次のコマンドを使います。

```bash
kinglet analyze recordings/ --species JP --names ja
```

名前のファイルがすでに手元にあれば、`--names-file` でその場所を指定します。次の例ではドイツ語の名前を使います。

```bash
kinglet analyze recordings/ --names de --names-file kinglet-names-v1.csv.gz
```

このファイルは、モデルと同じフォルダーに保存されます（`kinglet download` ではダウンロードしません）。
ファイルにその言語の名前がない種には、英語の名前を付けます。
ファイルをダウンロードできないときは、Kinglet はそのことを 1 行で伝え、英語の名前を使います。

種リストの行に `common_name` があれば、その名前を使います。空欄の場合は、まず名前の表でその行の
`scientific_name` を探します。一致する名前がなければ、次に `vocab_index` で探します。

### `JP` リストでの和名

和名は名前のファイルから取ります。日本鳥類目録の和名ではありません。
そのため `JP` リストの一部の種では、日本で使われる名前と違う名前が出ます。

| リストの学名 | 表示される名前 | 日本での名前 |
|---|---|---|
| *Anthus rubescens* | アメリカタヒバリ | タヒバリ |
| *Hirundo tahitica* | タヒチツバメ | リュウキュウツバメ |
| *Saxicola stejnegeri* | シベリアノビタキ | ノビタキ |
| *Anser fabalis* | オオヒシクイ | ヒシクイ |
| *Columba livia* | カワラバト | カワラバト（ドバト） |

*Butorides striata*（ササゴイ）は、ファイルに和名がないので英名で出ます。
*Phoebastria albatrus*（アホウドリ）は、モデルのクラスにないので検出されません。
リストにあるキジ類 2 種は、モデルでは 1 つのクラスです。
Kinglet はこれを *Phasianus versicolor*（キジ）として報告し、`rinphe1`（*P. colchicus*）について「listed more than once, kept once」という警告を出します。
自分の名前を出したいときは、リストをコピーして `common_name` の列を足してください。

一般名のないクラスもあります。たとえば多くの昆虫やカエルです。その `common_name` は空になり、
他の形式では代わりに学名を示します。

**名前の出典。**

- 英語: 鳥は [IOC World Bird List](https://www.worldbirdnames.org) v15.2
  （Gill, Donsker & Rasmussen, CC BY 3.0）、鳥以外の動物は [Wikidata](https://www.wikidata.org)（CC0）、
  音のクラスは FSD50K の名前です。英語の表は Kinglet の一部（Apache-2.0）で、クレジットは `NOTICE` ファイルにあります。
- 他の言語: *BirdNET+ Taxonomy v0.5-Nov2026, https://birdnet.cornell.edu/taxonomy, CC BY-SA 4.0* を改変したものです。
  このファイルは Kinglet の一部ではなく、Kinglet のライセンスの対象でもありません。
  ファイルの先頭に書かれた独自のライセンス（CC BY-SA 4.0）に従います。
  このファイルやその改変版を人に渡すときは、そのライセンスとクレジットの行を残してください。

## マイコン用のリスト

**パック**とは、種リストに合わせてスコアを計算するためのファイルです。
`kinglet build-pack` で作れます。種リストに合わせてまとめた出力を、英語で *folded* と呼びます。リストにない種は「その他」にまとめます。
`--compact` を付けると、マイコン用の小さなパックを作れます。Kinglet v0.4 で作ったパックも使えます。
コンピューターでは、`--species` で種リストを指定するだけです。

ボードでは、まず[地域別のキット一覧](board-kit.md#region-kits)からキットを選びます。自分の地域のキットがない場合や種リストを編集したい場合は、[使いたいリストでファームウェアとモデルを作ります](board-region.md)。

**次へ：** [検出の確認としきい値](checking-detections.md)
