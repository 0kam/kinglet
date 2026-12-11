# ボードのカードを読む

Kinglet XS は、マイコンボード（Grove Vision AI Module V2）でも動きます。
配布しているキットを使うと、このボードを机の上で試せます。
ボードは 5.12 秒の窓ごとに判別を行い、結果を microSD カードに書きます。
このページでは、そのカードをパソコンで読む方法を説明します。

キットと手順書は[リリースのページ](https://github.com/0kam/kinglet/releases)にあります（「Board kit」）。
ファームウェアとビルドの記録は、リポジトリの
[`paper/mcu`](https://github.com/0kam/kinglet/tree/main/paper/mcu) にあります。

キットは、机の上で試すためのものです。
野外用の機器ではありません。筐体はなく、長時間の動作は確かめていません。

## カードの中身

ボードは、電源が入るたびに新しいフォルダを作ります。`KL0000`、`KL0001` と続きます。

| ファイル | 中身 |
|---|---|
| `A0000.WAV` | ボードが聞いた音。31,250 Hz、1 チャンネル |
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
log["window"]    # 窓の番号。番号が飛んでいれば、ボードが落とした窓です
log["time"]      # 各窓の開始時刻（UTC）。時計を一度も合わせていなければ None
log["unix_ms"]   # 各窓に保存された時計の値。ないところは 0
log["skipped"]   # チェックサムが合わなかったレコードの数
```

ボード自身は時計を持ちません。
時刻の正しさは、キットのウェブページから合わせた時計の正しさで決まります。

## カードから埋め込みを作る

ボードは、窓ごとに 1,280 個の特徴を 8 ビットの数で保存します。
`embedding_from_feature` は、それを 1,536 個の数の埋め込みに直します。
同じ音をパソコンの Kinglet XS にかけたときの埋め込みと、丸めの範囲で同じものです。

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

ファイルの *k* 番目の窓は、その音声の *k* × 160,000 番目から (*k* + 1) × 160,000 番目までのサンプルです。
