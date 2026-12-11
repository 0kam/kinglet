# ボードのカードを読む

Kinglet XS は、マイコンボード（Grove Vision AI Module V2）でも動きます。
配布しているキットを使うと、このボードを机の上で試せます。
ボードは 5.12 秒の窓ごとに判別を行い、結果を microSD カードに書きます。
このページでは、そのカードをパソコンで読む方法を説明します。

キットと手順書は[リリースのページ](https://github.com/0kam/kinglet/releases)にあります（「Board kit」）。
[キットのウェブページ](https://0kam.github.io/kinglet/board/)では、Bluetooth でボードの時計を合わせたり、判別結果を確認したりできます。
ファームウェアとビルドの記録は、リポジトリの
[`paper/mcu`](https://github.com/0kam/kinglet/tree/main/paper/mcu) にあります。

キットは、机の上で試すためのものです。
野外用の機器ではありません。筐体はなく、長時間の動作は確かめていません。

## カードの中身

ボードは、電源が入るたびに新しいフォルダを作ります。`KL0000`、`KL0001` と続きます。

| ファイル | 中身 |
|---|---|
| `A0000.WAV` | ボードが聞いた音。約 31,250 Hz、1 チャンネル |
| `D0000.CSV` | 確率 0.1 以上で見つかった種ごとに 1 行 |
| `F0000.BIN` | 窓ごとに 1 レコード。保存された特徴と時刻 |

長く動かすと、`A0001.WAV`、`D0001.CSV`、`F0001.BIN` と続きます。

`D0000.CSV` は表計算ソフトで開けます。
`code` の列は eBird の種コードです。
`unix_ms` の列は、1970 年からのミリ秒で表した時刻（UTC）です。
時計を合わせる前の窓では 0 です。

## Python でフォルダを読む

```bash
pip install "kinglet-bio[mcu]"
```

```python
import kinglet
from kinglet import boardlog

log = boardlog.read("/media/card/KL0000")   # Windows では、たとえば "E:/KL0000"
log["window"]    # 窓の番号。フォルダ全体での通し番号です
log["first_xfer"] # 各窓の始まり（音声の転送の番号）。差が 25 を超えていれば、保存されなかった音があります
log["time"]      # 各窓の開始時刻（UTC）。カードに時刻の情報がまったくなければ None
log["unix_ms"]   # 各窓に保存された時計の値。ないところは 0
log["skipped"]   # 読めなかったものの数: 壊れたレコード、途切れたバイト、空のファイル
```

ボード自身は時計を持ちません。
時刻の正しさは、キットのウェブページから合わせた時計の正しさで決まります。

## カードから埋め込みを作る

ボードは、窓ごとに 1,280 個の特徴を 8 ビットの数で保存します。
`embedding_from_feature` は、それを 1,536 個の数の埋め込みに直します。
同じ入力をパソコンの Kinglet XS にかけたときの埋め込みに近いものですが、同じではありません。
512 個の窓で確かめたところ、コサイン類似度の平均は 0.990（最小 0.958）でした。
また、ボードは自分のマイクと自分のサンプリング周波数で音を聞きます。
同じ場面を別の機器で録った音とは、数値は一致しません。

```python
model = kinglet.fetch("kinglet-xs-v0.4.0.power.onnx")   # 初回にダウンロードします
emb = kinglet.embedding_from_feature(model, log["feature"], log["scale"], log["zero_point"])
```

`log["scale"]` と `log["zero_point"]` は、保存された 8 ビットの数をふつうの数に戻すための値です。
上のとおりに渡してください。
`emb` は、[埋め込みで探す](embeddings.md)と同じように使えます。

## 音声

```python
rate, audio = boardlog.read_wav("/media/card/KL0000/A0000.WAV")
```

フォルダの最後のファイルは、音声プレーヤーではなく `read_wav` で開いてください。
ボードは窓ごとに保存するので、このファイルは閉じられておらず、ヘッダには「空」と書かれています。
`read_wav` は、ファイルの大きさから長さを求めます。

`i` 行目の音声は、`log["chunk"][i]` が示す番号の WAV ファイルにあります（たとえば 2 なら `A0002.WAV`）。
`slot = log["slot"][i]`、`n = log["header"]["window_samples"]` とすると、その窓の音声は `audio[slot * n : (slot + 1) * n]` です。
`slot` はファイルごとに 0 から数えます。壊れたレコードも数に含むので、読み飛ばしても音声との対応はずれません。
