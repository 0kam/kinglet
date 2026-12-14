# ボードキットを組み立てて試す

初めてボードに触れる方は、次の 5 つの手順を順番に進めてください。
2 枚のボードにプログラムを書き込み、組み立てて、ウェブページで Kinglet の判別結果を見ます。
最後に、カードをパソコンで開き、表計算ソフトで検出結果を見ます。

ファームウェアをボードに書き込む作業を、英語では flashing（フラッシュ）といいます。
作者が書き込みを試したのは Linux だけです。macOS と Windows のコマンドも使える見込みですが、未確認です。

## 1. 部品をそろえてキットを展開する

このキットは机の上で Kinglet を試すためのものです。マイクも時計も調査用の試験はしていません。
キットで何を確かめられるかは、[マイコンボードで使う Kinglet](microcontroller.md) で説明しています。

| 用意するもの | 確かめること |
|---|---|
| [Seeed Studio Grove Vision AI Module V2](https://wiki.seeedstudio.com/grove_vision_ai_v2/) | 大きい方を、ここでは **Grove ボード** と呼びます。マイク、計算を行うプロセッサー、microSD カードの差し込み口、小さいボードを載せるソケットが付いています。 |
| [Seeed Studio XIAO nRF52840 または XIAO nRF52840 Sense](https://wiki.seeedstudio.com/XIAO_BLE/) | どちらも使えます。小さい方のボードが **XIAO** です。時計と Bluetooth 通信を受け持ちます。ソケットに差すには 2 列のピンが必要です。 |
| はんだごてとはんだ | XIAO のピンヘッダーが別添えの場合だけ必要です。 |
| microSD カード | FAT32 または exFAT 形式のカードを購入時のまま使えます。音声の容量は 1 時間あたり約 225 MB です。 |
| データ通信ができる USB-C ケーブル 1 本 | 充電専用のケーブルではプログラムを書き込めません。 |
| Python 3.10 以降を入れたパソコン | プログラムの書き込みとカードの読み取りに使います。 |
| Bluetooth を使えるパソコンまたは Android スマートフォン | ボードのウェブページには Chrome または Edge を使います。Safari、Firefox と、iPhone、iPad のブラウザーではボードに接続できません。 |

Grove ボードにはソケットが取り付けてあります。XIAO の**ピンヘッダー**は、7 本のピンが並んだ部品です。
2 列とも別添えになっている場合は、XIAO にはんだ付けが必要です。金属カバーを上にすると、ピンの先が下を向きます。
はんだ付けが初めてなら、経験のある人に手伝ってもらってください。

### 地域に合うキットを選ぶ { #region-kits }

表の **ZIP** を選ぶと、その地域のキットをダウンロードできます。日本を含む 39 地域から選べます。どれもコンパイルは不要です。

ZIP を地域ごとに別のフォルダーに展開してください。Grove ボードのファームウェアと Kinglet XS モデルは、必ず同じ ZIP の組み合わせで使います。XIAO のファームウェアは全地域で共通です。

表の右端は、リストにあってもモデルで検出できない種の数です。たとえばドイツ用は 576 種のうち 575 種に対応します。ほかの音は `other`（その他）にまとめます。

#### アフリカ

| 地域 | 入手先 | リストの種数 | モデルにクラスがない種数 |
|---|---|---:|---:|
| エチオピア | [ZIP · ET](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-et.zip) | 836 | 22 |
| ガーナ | [ZIP · GH](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-gh.zip) | 667 | 21 |
| ケニア | [ZIP · KE](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-ke.zip) | 1,142 | 30 |
| モロッコ | [ZIP · MA](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-ma.zip) | 496 | 1 |
| ナイジェリア | [ZIP · NG](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-ng.zip) | 765 | 26 |
| 南アフリカ | [ZIP · ZA](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-za.zip) | 880 | 27 |
| タンザニア | [ZIP · TZ](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-tz.zip) | 1,102 | 31 |
| ウガンダ | [ZIP · UG](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-ug.zip) | 1,006 | 31 |

#### アジア

| 地域 | 入手先 | リストの種数 | モデルにクラスがない種数 |
|---|---|---:|---:|
| 北京 | [ZIP · CN-11](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-cn-11.zip) | 514 | 9 |
| インド | [ZIP · IN](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-in.zip) | 1,410 | 28 |
| インドネシア | [ZIP · ID](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-id.zip) | 1,650 | 139 |
| 日本 | [ZIP · JP](https://github.com/0kam/kinglet/releases/download/board-kit-v0.1/kinglet-board-kit.zip) | 317 | 1 |
| マレーシア | [ZIP · MY](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-my.zip) | 847 | 25 |
| ネパール | [ZIP · NP](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-np.zip) | 853 | 5 |
| フィリピン | [ZIP · PH](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-ph.zip) | 727 | 43 |
| シンガポール | [ZIP · SG](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-sg.zip) | 598 | 9 |
| 韓国 | [ZIP · KR](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-kr.zip) | 524 | 8 |
| スリランカ | [ZIP · LK](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-lk.zip) | 466 | 6 |
| 台湾 | [ZIP · TW](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-tw.zip) | 750 | 10 |
| タイ | [ZIP · TH](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-th.zip) | 1,111 | 22 |
| ベトナム | [ZIP · VN](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-vn.zip) | 848 | 11 |

#### ヨーロッパ

| 地域 | 入手先 | リストの種数 | モデルにクラスがない種数 |
|---|---|---:|---:|
| フランス | [ZIP · FR](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-fr.zip) | 672 | 5 |
| ドイツ | [ZIP · DE](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-de.zip) | 576 | 1 |
| オランダ | [ZIP · NL](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-nl.zip) | 580 | 1 |
| スペイン | [ZIP · ES](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-es.zip) | 779 | 9 |
| スウェーデン | [ZIP · SE](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-se.zip) | 535 | 3 |
| 英国 | [ZIP · GB](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-gb.zip) | 862 | 10 |

#### 北アメリカ

| 地域 | 入手先 | リストの種数 | モデルにクラスがない種数 |
|---|---|---:|---:|
| カリフォルニア州 | [ZIP · US-CA](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-us-ca.zip) | 889 | 21 |
| カナダ | [ZIP · CA](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-ca.zip) | 793 | 17 |
| ニューヨーク州 | [ZIP · US-NY](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-us-ny.zip) | 592 | 9 |
| テキサス州 | [ZIP · US-TX](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-us-tx.zip) | 781 | 7 |

#### オセアニア

| 地域 | 入手先 | リストの種数 | モデルにクラスがない種数 |
|---|---|---:|---:|
| オーストラリア | [ZIP · AU](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-au.zip) | 937 | 34 |
| ニュージーランド | [ZIP · NZ](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-nz.zip) | 388 | 29 |

#### 南アメリカ

| 地域 | 入手先 | リストの種数 | モデルにクラスがない種数 |
|---|---|---:|---:|
| アルゼンチン | [ZIP · AR](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-ar.zip) | 1,083 | 11 |
| ブラジル | [ZIP · BR](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-br.zip) | 1,858 | 26 |
| チリ | [ZIP · CL](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-cl.zip) | 614 | 21 |
| コロンビア | [ZIP · CO](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-co.zip) | 1,970 | 35 |
| エクアドル | [ZIP · EC](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-ec.zip) | 1,715 | 30 |
| ペルー | [ZIP · PE](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-pe.zip) | 1,904 | 33 |

[地域別キットの配布ページ](https://github.com/0kam/kinglet/releases/tag/board-regions-v1)に、38 個の ZIP のチェックサム（`SHA256SUMS`）があります。[日本用キット](https://github.com/0kam/kinglet/releases/tag/board-kit-v0.1)は別のページにあります。

#### 実機で確認した範囲

日本用（再ビルド版）、ドイツ用、コロンビア用を実機で試しました。3 つとも起動時の自己診断に合格しました。どのキットでも約 5.12 秒ごとに 3 回続けて判別結果が出て、microSD カードへの書き込み完了を確認できました。これは短時間の動作確認です。地域ごとの識別精度は評価していません。

#### 種リストの出典

日本用は Kinglet 付属の種リストを使います。ほかの 38 地域では、GBIF の [eBird 観察データ](https://doi.org/10.15468/aomfnb)から、2025 年までにその地域で 1 件以上の記録がある種を選びました。まれに飛来する鳥も含まれます。

種リストの出典は Cornell Lab of Ornithology の EOD（Imani et al. 2026、2026 年 12 月 14 日取得、[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）です。地域ごとに学名をまとめ、各種に Kinglet の ID を付けました。

表にない地域では、まず近くの地域のキットで試せます。検出の対象を変えたいときは、[種リストを編集してビルドし直します](board-region.md)。キットをそのまま試すには、ZIP ファイルを展開し、`flash_board.py` が入っているフォルダーを開いてください。

![microSD カードを差した Grove ボードと、ピンヘッダーをはんだ付けした XIAO](assets/parts.jpg)

*組み立てる前の 2 枚のボード。左が Grove ボードで、microSD カードを差してあります。上側の黒い 2 列がソケットです。右が XIAO で、ピンヘッダーをはんだ付けしてあります。*

#### 組み立てたキットの地域を変える

Kinglet を書き込んだ XIAO はそのまま使えます。XIAO の USB-C ケーブルを抜き、新しく展開したフォルダーで[手順 2](#2)の Grove ボードへの書き込みまでを行います。`Firmware upgrade completed` と出たら、XIAO への書き込みと組み立てを省き、[手順 4](#4)で時計を合わせます。元の地域に戻すには、元のフォルダーで同じ操作をします。

## 2. それぞれのボードにプログラムを書き込む

`flash_board.py` が入っているキットのフォルダーで、[ターミナルを開きます](first-analysis.md#open-a-terminal)。
パソコンで `sha256sum` が使えれば、ダウンロードしたファイルを同梱の一覧と照合できます。

```bash
sha256sum -c SHA256SUMS
```

書き込みに使うツールを専用のフォルダーに入れるため、仮想環境を作って有効にします。
macOS と Linux では次の 2 行を実行します。

```bash
python3 -m venv .venv
. .venv/bin/activate
```

Windows では、コマンドプロンプトで次の 2 行を実行します。

```text
python -m venv .venv
.venv\Scripts\activate.bat
```

有効にした仮想環境に、書き込みに使うツールを入れます。

```bash
pip install -r requirements.txt adafruit-nrfutil
```

### Grove ボードに書き込む

**2 つの USB-C 端子には絶対に同時にケーブルをつながないでください。2 枚のボードは電源を共有します。**
XIAO には何もつながず、Grove ボードの USB-C 端子をパソコンにつなぎます。

Linux では、ボードと通信するために、自分のアカウントが `dialout` グループに属している必要があります。
グループに加えるには、次を実行してからログアウトし、もう一度ログインしてください。
新しいターミナルを開いたら、キットのフォルダーに戻り、仮想環境を再び有効にします。

```bash
sudo usermod -aG dialout $USER
```

次のコマンドで Grove ボードに書き込みます。

```bash
python flash_board.py
```

ターミナルには、まずファームウェア（`grove_kinglet_xs.img`）、次に末尾が `_vela.tflite` のモデルファイルを送信していることが表示されます。
最初のファイルが送信されずに待ち続けるときは、Grove ボードの小さなリセットボタンを 1 回押します。
数分後に `Firmware upgrade completed` と出れば完了です。
転送に失敗した場合は、Grove ボードをリセットしてから同じフォルダーで `python flash_board.py` をもう一度実行し、両方のファイルを書き直してください。

### XIAO に書き込む

1. Grove ボードのケーブルを抜きます。今度は XIAO 自身の USB-C 端子をパソコンにつなぎます。
2. リセットボタンを押す前に、下のコマンドを実行します。シリアルポートという通信用の接続先の名前が一覧に出ます。
3. XIAO のリセットボタンを素早く 2 回押します。XIAO が USB ドライブとして現れます。もう一度同じコマンドを実行します。新しく現れたポートが XIAO です。

```bash
python -m serial.tools.list_ports -v
```

次の `/dev/ttyACM0` を、見つけたポート名に置き換えて実行します。
macOS では `/dev/cu.usbmodem` で始まる名前が目印です（未確認の例）。Windows なら、たとえば `COM5` です。

```bash
adafruit-nrfutil dfu serial --package xiao_kinglet_dfu.zip -p /dev/ttyACM0 -b 115200 --singlebank
```

数秒後に `Device programmed.` と出れば完了です。
このあと XIAO はパソコンの USB 接続先に表示されなくなります。これが正常です。
書き込み直すときは、リセットボタンを 2 回押すところから始めます。

リセットボタンを 2 回押したあと、`xiao_kinglet.uf2` を USB ドライブにコピーする方法もあります。
中身は同じファームウェアです。キットの作者はこの方法を試していません。

## 3. ボードを組み立てて電源を入れる

1. 両方のボードからケーブルを抜きます。
2. Grove ボードの USB-C 端子と反対の端に、カードの差し込み口があります。ソケットと同じ面です。microSD カードのラベルを上にして差し込みます。
3. Grove ボードの長い辺に沿って 2 列の穴が並んでいます。このソケットに、金属カバーを上にして XIAO を差します。2 つの USB-C 端子は同じ向きにそろえます。
4. 14 本のピンがすべて穴に入ったか確認します。写真のように、白い Grove コネクタの上に XIAO が載ります。

![Grove ボードのソケットに差した XIAO。上下の USB-C 端子は同じ向きです。](assets/assembled.jpg)

*下が microSD カードを差した Grove ボードです。上のソケットに XIAO が載っています。上下に USB-C 端子が一つずつ見えます。定規の目盛りの単位は cm です。*

ボードは人の声も含め、周囲の音をすべて記録します。
近くにいる人に伝え、使う場所のルールに従ってください。

**2 つの USB-C 端子には絶対に同時にケーブルをつながないでください。2 枚のボードは電源を共有します。**
組み立てたキットに電源を入れるには、Grove ボードか XIAO のどちらか一方の USB-C 端子にケーブルをつなぎます。
作者が XIAO の端子から電源を入れて試したところ、キットは動きました。
スマートフォン用の充電器で動きます。ここからはパソコンにつながずに使えます。

電源を入れると、数秒でボードが動き始めます。スイッチを押す必要はありません。
音を 5.12 秒ずつの**区間** に分けて判別し、すべての区間をカードに書き込みます。
設定項目はありません。次の手順で書き込みを確認できます。

あとで Grove ボードに書き込み直すときは、手順 2 と同じく Grove ボードの USB-C 端子を使います。
XIAO はソケットに差したままで構いません。XIAO の USB-C 端子にはつながないでください。

## 4. 時計を合わせて結果を見る

Grove ボードには時計がありません。XIAO は、電源が入っている間だけ時刻を保ちます。
電源を入れるたびに、スマートフォンやパソコンの時刻に合わせます。

1. パソコンまたは Android スマートフォンの Bluetooth をオンにします。Chrome か Edge で[ボードのウェブページ](https://0kam.github.io/kinglet/board/)を開きます。このページは XIAO と直接通信します。サーバーには何も送りません。
2. 初めて開いたら、ページ上部の「Page language」で日本語（Japanese）を選びます。選ぶと、項目名が「ページの言語」に変わります。
3. 「セットアップ」（Set up）で「接続して時刻を設定」（Connect and set the clock）を押し、一覧から **Kinglet** を選びます。接続すると、下の画面のようにボタンが「時刻を再設定」（Set the clock again）に変わります。
4. 次の 3 行すべてで、値の先頭に「正常」（OK）と出るのを待ちます。

| 行 | 確かめること |
|---|---|
| **時計**（Clock） | 時計を合わせた時刻が出ます。 |
| **ボード**（Board） | 区間の番号とボードの時刻が出たら、判別結果が届いています。このページの「ウィンドウ」（window）は、このガイドでいう「区間」です。 |
| **カード**（Card） | `KL0000` などのフォルダー名と、書き込み中の内容が出ます。「埋め込みベクトル」（embeddings）は、カードに保存される特徴量のことです。音声と検出結果も表示されます。 |

![セットアップのタブ。時計、ボード、カードの 3 行がすべて「正常」と表示されている](assets/page-setup-ja.png){ width="300" }

*接続したあとの「セットアップ」タブ（スマートフォン、ページの言語を日本語にした場合）。3 行とも「正常」です。*

**特徴量**は、ある区間の音からモデルが求めた数値です。
パソコン上で特徴量から**埋め込み**（その音を表す数値の並び）を復元できます。

3 行とも正常ならページを閉じて構いません。ボードは書き込みを続けます。
結果を見続けたいときは「ライブ」（Live）を開きます。区間ごとに結果が届きます。
「種名の表示」（Species names）では、「日本語」、「英語」（English）、「学名」（Scientific）のいずれかを選べます。
ウェブページもキット内のページ（種名表は `app/names.json`）も、和名や英名があればその名前を、なければ学名を表示します。自作リストの ID が種名表にない場合は、コードがそのまま出ます。
ボードを接続していないときは、「ボードなしでデモを試す」（Demo without a board）を押すと、架空の判別結果が 5.12 秒ごとに表示されます。

![ライブのタブ。約 5 秒ごとに 1 区間が並び、キクイタダキとエナガが出ている](assets/page-live-ja.png){ width="300" }

*「ライブ」タブ。枠 1 つが 1 区間です。該当する種がない区間には「確率 0.1 以上の検出はありません」と出ます。*

時計を合わせる前の区間も保存されています。
カードを読むとき、Kinglet は初めて時刻が付いた区間からさかのぼって時刻を求めます。
一度も時計を合わせなかった場合も、音と判別結果はカードに残ります。時刻は付きません。

ペアリング（機器同士の事前登録）もパスワードもありません。
Bluetooth が届く範囲では誰でも接続でき、結果を見たり時計を合わせたりできます。

### ネットワークを使わずに同じページを開く

`app/` にある同じページを開くには、パソコンでキットのフォルダーから次を実行します。

```bash
python -m http.server -d app 8000
```

同じパソコンの Chrome か Edge で `http://localhost:8000` を開くと、同じページが表示されます。
ブラウザーで Bluetooth を使えるのは、`localhost` または `https://` のアドレスです。
ページを使い終えたら、ターミナルで Ctrl+C を押してサーバーを止めます。

## 5. ボードを止めてカードを読む

USB-C ケーブルを抜いてから、カードを取り出します。ボードは区間ごとに保存します。
ケーブルを抜いたときに失われるのは、多くても最後の 1 区間です。

パソコンでカードを開きます。電源を入れるたび、`KL0000`、`KL0001` と順にフォルダーができます。

- `A*.WAV` は音声ファイルです。
- `D*.CSV` は検出結果の表です。
- `F*.BIN` は特徴量のファイルです。

`D*.CSV` は表計算ソフトで開けます。

**次へ：** [ボードのカードを読む](board-log.md)

## うまくいかないとき

| 症状 | 確かめること |
|---|---|
| `flash_board.py` がボードを 0 台と表示する | データ通信ができる USB-C ケーブルを使います。Linux では自分のアカウントが `dialout` グループに属しているか確認します。 |
| ブラウザーの一覧に **Kinglet** が出ない | Bluetooth がオンか、XIAO に電源が入っているか、ファームウェアを書き込んだか確認します。macOS では「システム設定」→「プライバシーとセキュリティ」→「Bluetooth」で Chrome に許可を与えます。 |
| **ボード**の行に「ウィンドウを受信していません」と出る | Grove ボードに電源が入っているか、XIAO がソケットに差さっているか確認します。 |
| **ボード**の行に「ボードの時刻は未設定」と出る | 「時刻を再設定」を押します。 |
| **カード**の行に「書き込み停止」と出る | カードがない、読み取れない、または空きがない可能性があります。 |
| カードにフォルダーはあるが時刻がない | 電源を入れている間に時計を合わせていなかった可能性があります。電源を入れるたびに合わせてください。 |

Grove ボードは、USB 経由でパソコンにメッセージを送ります。
メッセージの意味は[ファームウェアの作成手順](https://github.com/0kam/kinglet/blob/main/paper/mcu/BUILD.md)の第 5 節と第 9 節で説明しています。

## キットのフォルダーに入っているファイル

| ファイル | 用途 |
|---|---|
| `README.md`、`assembled.jpg` | キットの説明書と組み立てたときの写真です。 |
| `flash_board.py` | Grove ボードにファームウェアとモデルを書き込みます。 |
| `grove_kinglet_xs.img`、`*_vela.tflite` | Grove ボード用のファームウェアと、地域に合わせたモデルです。 |
| `species.csv`（同梱されている場合） | 種リストです。`no_class` 欄が `1` の種はモデルで検出できません。 |
| `xiao_kinglet.uf2`、`xiao_kinglet_dfu.zip` | 同じ XIAO 用ファームウェアを 2 つの形式で収めています。 |
| `xmodem_send.py`、`requirements.txt` | ボードメーカーの書き込みツールと、必要なパッケージの一覧です。 |
| `app/` | 手順 4 で開くウェブページです。 |
| `SHA256SUMS` | 手順 2 でダウンロードしたファイルを照合するための値の一覧です。 |
| `NOTICE`、`LICENSE.*` | ライセンスです。`NOTICE` にはファームウェアに含まれる第三者のコードを記載しています。 |

Kinglet 独自のコードと元のモデルには Apache License 2.0 が適用されます。日本以外の地域別キットの和名には Kinglet の `names-v1` を使います。和名は [BirdNET+ Taxonomy v0.5-Nov2026](https://birdnet.cornell.edu/taxonomy)（[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)）をもとに調整しています。英名は Kinglet の `names_en.csv.gz` から取り、出典は Gill、Donsker、Rasmussen による [IOC World Bird List v15.2](https://doi.org/10.14344/IOC.ML.15.2)（[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)）と Wikidata（[CC0](https://creativecommons.org/publicdomain/zero/1.0/)）です。詳しい出典はキットの `NOTICE` にあります。
ファームウェアを自分で作るには、[ファームウェアの作成手順](https://github.com/0kam/kinglet/blob/main/paper/mcu/BUILD.md)を参照してください。
