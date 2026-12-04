# 自分の種リスト

種リストは、調査地にどの種がいる可能性があるかを Kinglet に伝えます。
Kinglet は、その種だけを出すようになります。

## リストが役立つ理由

Kinglet は、世界中の 14,795 のクラスを知っています。
リストがないと、調査地の種に似た声の、他の大陸の種を出すことがあります。
リストを使うと、こうした誤りがなくなります。リストにある種のスコアは変わりません。

## Kinglet に付いているリスト

```bash
kinglet analyze recordings/ --species JP
```

`JP` は、リリースに付いている日本の鳥 317 種のリストです。
モデルと一緒にダウンロードされます。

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
| `common_name` | BirdNET、Raven、Audacity の出力に示される名前です。Kinglet の表にも加わります |
| `japanese_name` | `japanese_name` の列に書かれます |
| `vocab_index` | Perch 2.0 の語彙の中での、その種の行です。`-1` は語彙にない種を表します |

**Excel から保存するとき。** 「CSV UTF-8」を選んでください。他の文字コードでは、Kinglet はメッセージを出して止まります。

名前の前後の空白は無視します。2 回書かれた種は 1 回として扱います。

**名前は一致している必要があります。** Kinglet は、それぞれの学名を Perch 2.0 の語彙の中で探します。
名前が違うと見つかりません。たとえば、同じ種の古い名前や新しい名前の場合です。
このとき Kinglet は警告を出します。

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
eBird の名前は Perch 2.0 の語彙より新しいので、見つからない種があるかもしれません。
Kinglet はそれらを一覧で示します。

## マイコン用のリスト

`kinglet build-pack` は、種リストに合わせてまとめた（folded）モデルの出力をファイルに書き出します。
これが必要なのは、マイコンのような小さな機器（`--compact`）で使う場合だけです。
または、Kinglet v0.4 で作ったパックを使い続ける場合です。
コンピュータの上では `--species` のほうが簡単で、結果も同じです。
