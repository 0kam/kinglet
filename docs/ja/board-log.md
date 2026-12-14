# ボードのカードを読む

[Grove Vision AI Module V2](microcontroller.md) は、Kinglet XS で鳥の鳴き声を判別する小さなボードです。
ボードは音声と判別結果を microSD カードに書き込みます。
このカードをパソコンで開いて、検出結果とそのときの音を照らし合わせます。

## カードの中身

![組み立てたキットの下のボードに差し込まれた microSD カード](assets/assembled.jpg)

*カードが入っているのは下の [Grove ボード](https://wiki.seeedstudio.com/grove_vision_ai_v2/)です。
上に載っている小さな [XIAO](https://wiki.seeedstudio.com/XIAO_BLE/) は時計の役目を果たします。*

ボードは電源をつなぐたびに新しいフォルダーを作ります。最初が `KL0000`、次が `KL0001` です。
このフォルダーには、マイクで聞いた音が 5.12 秒の**区間**ごとにすべて保存されます。
ボードは**特徴量**も保存します。特徴量は、区間ごとの音からモデルが計算した数値です。

| ファイル | 中身 |
|---|---|
| `A0000.WAV` | 音声。1 チャンネルで、1 秒あたり約 31,250 サンプルです。1 サンプルは、ある瞬間の音を数値で表したものです。各サンプルを 16 ビットで保存します。 |
| `D0000.CSV` | 区間ごとに、スコアが 0.1 以上の種につき 1 行。 |
| `F0000.BIN` | 各区間の特徴量と、その区間で読み取った時計の値。 |

720 区間（約 61 分）ごとに、同じフォルダーに新しいファイルの組ができます。
次の組は `A0001.WAV`、`D0001.CSV`、`F0001.BIN` です。

## 表計算ソフトで検出結果を見る

検出結果の表（`D*.CSV`）を表計算ソフトで開きます。先頭の行には次の列名が並びます。

```text
window,first_xfer,class,code,prob,unix_ms
```

`window` はフォルダー全体の区間の通し番号です。`first_xfer` は、その区間の最初の音声転送の番号です。
`class` はモデルが種に付けた番号です。`code` は種を識別するコードです。日本用キットでは eBird の種コード（たとえばキクイタダキは `goldcr1`）、GBIF の地域別サンプルでは `k` で始まる Kinglet の短い ID が入ります。
キットの `app/names.json` でコードを引くと、学名と、登録されていれば和名や英名が分かります。
`prob` はスコアの列です。スコアは、その種や音グループが聞こえる可能性をモデルが 0 から 1 の値で表したものです。
ボードは**区間の終わり**に時計を読みます。`unix_ms` は、1970 年 1 月 1 日 0 時（協定世界時、UTC）からその時刻までのミリ秒数です。
時計を合わせる前など、時刻を読めなかった区間の値は 0 です。
日時を表示するには、空いているセルに `=A1/86400000+DATE(1970,1,1)` と入力します。
`A1` は 0 以外の `unix_ms` が入ったセルに置き換えます。結果の表示形式を日時にすると、UTC で読めます。

聞いてみたい検出結果を選び、`window` 列の番号を控えます。

## カードを読むソフトを入れる

[ボードキットの手順 2](board-kit.md#2)で作った仮想環境 `.venv` を使います。
新しいターミナルを使う場合は、キットのフォルダーで開き、この環境をもう一度有効にします。
この環境に `kinglet-bio[mcu]` の 0.5.0 以降が入っていなければ、次のコマンドで入れます。
`[mcu]` を付けると、特徴量から埋め込みを復元するためのソフトも入ります。

```bash
pip install -U "kinglet-bio[mcu]"
```

## 検出した区間の音を聞く { #listen }

次のプログラムは、選んだ区間の音を取り出して、音声プレーヤーで開けるファイルに保存します。
テキストエディターで新しいファイルを作り、次のコードをコピーします。
コンピューターにあるキットのフォルダーに `listen.py` という名前で保存します。

```python
import sys
import wave
from pathlib import Path

import numpy as np
from kinglet import boardlog

folder = Path(sys.argv[1])
number = int(sys.argv[2])
log = boardlog.read(folder)
matches = np.flatnonzero(log["window"] == number)
if not matches.size:
    sys.exit(f"Window {number} was not found in {folder}.")

i = matches[0]
source = folder / f"A{log['chunk'][i]:04d}.WAV"
rate, audio = boardlog.read_wav(source)
n = log["header"]["window_samples"]
start = int(log["slot"][i]) * n
clip = audio[start : start + n]
if len(clip) != n:
    sys.exit(f"Window {number} is incomplete in {source.name}.")

output = Path(__file__).with_name(f"window-{number}.wav")
with wave.open(str(output), "wb") as wav:
    wav.setnchannels(1)
    wav.setsampwidth(2)
    wav.setframerate(rate)
    wav.writeframes(clip.tobytes())

print(f"{output.name} ({source.name} + {start / rate:.2f} s)")
```

同じターミナルで次のコマンドを実行します。パスは、選んだ CSV が入っているフォルダーに置き換えてください。
Linux での例は `/media/card/KL0000`、Windows では `E:/KL0000` です。
macOS での例は、カードの名前が `CARD` なら `/Volumes/CARD/KL0000` です（未確認）。
`12` のところに、控えた区間の番号を入れます。

```bash
python listen.py "/media/card/KL0000" 12
```

表示されたファイル（たとえば `window-12.wav`）をキットのフォルダーから開いて聞きます。
ファイル名の横には、元の `A*.WAV` の名前と、そのファイルの先頭から区間の始まりまでの秒数が出ます。
プログラムはファイルの番号と、その中での区間の位置を使います。壊れた記録を読み飛ばしても位置はずれません。

各フォルダーの最後の WAV ファイルは、電源を抜いたときに書き込み中だった場合があります。
その場合、ヘッダー（ファイルの先頭にある情報）では音声の長さが 0 のままです。音声プレーヤーによっては開けません。
`read_wav` は実際のファイルサイズから音声の長さを求めます。

## Python でフォルダーを読む

同じターミナルに `python` と入力し、Enter キーを押します。
次の例のパスは、自分のカードのフォルダーに置き換えてください。

```python
import numpy as np
import kinglet
from kinglet import boardlog

log = boardlog.read("/media/card/KL0000")
print(log["time"][:3] if log["time"] is not None else None)
print(log["window"][:3])
print(log["first_xfer"][:3])
```

次は、あるフォルダーでの表示例です。最初の 3 区間の開始時刻、区間番号、`first_xfer` の値が順に出ます。
時刻が記録されていなければ、開始時刻の代わりに `None` と出ます。

```text
['2026-12-05T01:00:02.662' '2026-12-05T01:00:07.782'
 '2026-12-05T01:00:12.902']
[0 1 2]
[13 38 63]
```

| Python で読む値 | 意味 |
|---|---|
| `log["window"]` | 検出結果の表の `window` と同じ区間番号です。 |
| `log["first_xfer"]` | 隣り合う区間の値の差が 25 を超えると、その間の音が一部保存されず、音声が途切れています。修復の必要はありません。 |
| `log["time"]` | 各区間の**開始時刻**。キットの時計を合わせてあれば UTC で、`unix_ms` の時刻より約 5.12 秒前です。 |
| `log["unix_ms"]` | 検出結果の表の `unix_ms` と同じ時刻の値です。 |
| `log["chunk"]` | 区間が入っているファイルの番号です。音声なら、2 は `A0002.WAV` を指します。 |
| `log["slot"]` | ファイル内の区間の位置です。先頭を 0 と数えます。 |
| `log["header"]` | ヘッダーがある最初のファイルから読み取った設定です。`window_samples` で、1 区間分の音声のサンプル数がわかります。 |
| `log["skipped"]` | 壊れた記録の数、末尾で途切れた部分のバイト数、短すぎて読めなかったファイルの数です。 |

Grove ボードは XIAO から時刻を受け取ります。XIAO の時計は[キットのウェブページ](https://0kam.github.io/kinglet/board/)で合わせます。
カードから読む時刻の正しさは、その時計の正しさで決まります。

WAV ファイルの音声をすべて読むには、次の例のパスを自分のカードのファイルに置き換えます。

```python
rate, audio = boardlog.read_wav("/media/card/KL0000/A0000.WAV")
```

`rate` は 1 秒あたりのサンプル数、`audio` は音声のサンプルです。

## カードから埋め込みを作る

**埋め込み**は、1 つの区間の音を表す数値の並びです。似た音を探すのに使えます。
ボードは区間ごとに 1,280 個の特徴量を 8 ビットの数値として保存します。
コンピューターで `embedding_from_feature` を使うと、この特徴量から 1,536 個の数値の埋め込みを復元できます。
次の例の 1 行目は、初回に XS モデルをダウンロードします。

```python
model = kinglet.fetch("kinglet-xs-v0.4.0.power.onnx")
emb = kinglet.embedding_from_feature(model, log["feature"], log["scale"], log["zero_point"])
```

`log["scale"]` と `log["zero_point"]` は、保存された 8 ビットの数値をモデルが使う尺度に戻すための値です。
上の例のとおり、両方を渡します。

同じ音をコンピューターの Kinglet XS に与えると、復元した埋め込みと近い結果になります。
2 つの埋め込みの向きがどのくらい近いかを表すのがコサイン類似度です。向きが一致すると 1 です。
512 区間で調べたところ、平均は 0.990、最低は 0.958 でした。
また、音を拾うマイクと、1 秒あたりに音を読み取る回数は、使う機器によって異なります。
同じ場面でも、別の機器で録音すると数値が変わることがあります。

最初の区間と似た音を探すには、その区間の埋め込みを `emb` の残りの行と比べます。
各行の長さは 1 です。行内の値をそれぞれ 2 乗して足すと 1 になります。
この場合、内積（`@`）でコサイン類似度を計算できます。
次の 3 行で、最も似ている 3 区間の番号が、似ている順に出ます。

```python
similarity = emb[1:] @ emb[0]
matches = np.argsort(-similarity)[:3] + 1
print(log["window"][matches])
```

[地域別のキット一覧](board-kit.md#region-kits)から、カードに書き込んだときと同じキットを選び、その種名表を使ってください。
ファームウェア（ボードで動くプログラム）とその作り方は [`paper/mcu`](https://github.com/0kam/kinglet/tree/main/paper/mcu) にあります。

**次へ：** [埋め込みで探す](embeddings.md)
