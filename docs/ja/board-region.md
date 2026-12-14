# ボードで別の地域の種リストを使う

ビルド済みのキットを試すには、[地域別のキット一覧](board-kit.md#region-kits)から選んでください。日本用のほか、GBIF の記録を使った海外 38 地域のサンプルがあります。Grove ボードで検出する種を変えたいときは、ドイツ用の `species.csv` を編集するか、自分の種リストを用意します。ファームウェアには種の ID がリスト順に入り、Kinglet XS のモデルは採用した各行と、それ以外の音（`other`）のスコアを出します。このため、Linux パソコンでファームウェアとモデルを一緒に作ります。

実機で動作を確認したのは、ビルドし直した日本版と、GBIF 版のうちドイツ（DE）とコロンビア（CO）のビルド済みキットです。ドイツ版とコロンビア版はどちらも起動時のチェックに合格し、マイクからの音声を 3 区間連続で処理しました。各区間の終了時に microSD カードへの書き込みが同期されたことも確認しました。別途、選んだ PCM 音声でも動作を確認しました。種の識別精度は評価の対象外です。

## 用意するもの

[日本用キット](https://github.com/0kam/kinglet/releases/tag/board-kit-v0.1)を[組み立てて動作を確認](board-kit.md)してから始めます。日本用のフォルダーと書き込みに使った `.venv` は、元に戻せるように残します。
次に[ドイツ用キットの ZIP](https://github.com/0kam/kinglet/releases/download/board-regions-v1/kinglet-board-kit-de.zip) を `Downloads` に展開します。独自のリストを使う場合も、手順 6 でこのキットの転送ツールを使います。作業は最後まで同じ Bash 端末で進めてください。

- GNU C ライブラリー（glibc）が入った x86-64 の Linux パソコン（Intel または AMD 製のプロセッサー）を使います。モデルを変換するツールには 64 ビット版の CPython 3.12 が必要です。変換環境の作成には Python 3.12.3 と uv 0.11.7 を使いました。CPU だけでビルドできます。
- 作業フォルダー用に約 8 GB の空き容量を用意してください。
- GitHub、PyPI、`download-r2.pytorch.org`、`developer.arm.com` に接続できることを確認してください。eBird から種リストを取得する場合は eBird API（`api.ebird.org`）にも接続します。初回は数 GB の Python パッケージをダウンロードするため、キャッシュがある場合より時間がかかります。
- Git、GNU Make、xz 形式を展開できる tar が必要です。ビルドに使ったパソコンには Ubuntu 24.04.5、glibc 2.39、Git 2.43.0、GNU Make 4.3、GNU tar 1.35、xz 5.4.5 が入っています。
- Grove ボードのプログラムをコンパイルする Arm GNU Toolchain **13.2.Rel1** を用意します。[Arm の Linux x86-64 用 `arm-none-eabi` アーカイブ](https://developer.arm.com/-/media/Files/downloads/gnu/13.2.rel1/binrel/arm-gnu-toolchain-13.2.rel1-x86_64-arm-none-eabi.tar.xz)（171 MB）を、ホームフォルダーの `Downloads` に保存します。

Ubuntu 24.04 では、足りないツールを `sudo apt install git make tar xz-utils python3.12 python3.12-venv` でインストールできます。`python3.12 --version` を実行して、Python 3.12 が表示されることを確認してください。

**展開した日本用キット**の `flash_board.py` があるフォルダーで端末を開きます。キットの外に作業フォルダーを作り、地域別キットのタグを指定してビルドスクリプトを取得します。

```bash
KIT="$PWD"
WORK="$HOME/kinglet-region"
REPO="$WORK/kinglet"
MAIN="$WORK/main_env"
INPUTS="$WORK/inputs_v1"
mkdir -p "$WORK/arm" "$WORK/lists" "$INPUTS"
git clone --branch board-regions-v1 https://github.com/0kam/kinglet.git "$REPO"
cd "$REPO"
ls paper/mcu/build_region.py
tar -xJf "$HOME/Downloads/arm-gnu-toolchain-13.2.rel1-x86_64-arm-none-eabi.tar.xz" \
    --strip-components=1 -C "$WORK/arm"
export PATH="$WORK/arm/bin:$PATH"
arm-none-eabi-gcc --version
```

スクリプト名と、コンパイラーのバージョン `13.2.1 20231009` が表示されます。

ここでビルド用の Python 環境を作ります。この環境で Kinglet を実行し、モデルとファームウェア用のデータを作ります。次のコマンドでは、ビルドに使った環境で確認したバージョンを指定し、CPU 版のパッケージを入れます。

```bash
python3.12 -m venv "$MAIN"
"$MAIN/bin/python" -m pip install uv==0.11.7
export PATH="$MAIN/bin:$PATH"
uv pip install --python "$MAIN/bin/python" --torch-backend cpu -e . \
    torch==2.10.0 torchaudio==2.10.0 torchvision==0.25.0 timm==1.0.30 \
    numpy==2.4.2 pandas==3.0.0 tensorflow==2.20.0 onnxruntime==1.31.0
"$MAIN/bin/kinglet" --version
```

この版の Kinglet では、最後に `kinglet 0.5.0` と表示されます。手順 3 でも、この環境に入れた `uv` を使います。上の `export PATH="$MAIN/bin:$PATH"` の行を、必ずこの端末で実行してください。変換用の環境を作るときに、`uv` が自分で使う Python 3.12 をダウンロードすることがあります。

地域用のビルドに必要なファイル一式は リリース [Board build inputs v1](https://github.com/0kam/kinglet/releases/tag/board-inputs-v1) からダウンロードしてください（約 264 MB）。すべて同じ `$INPUTS` フォルダーに保存します。ビルドに必要なのは次の 3 ファイルです。

| ファイル | ビルドで使う内容 | ライセンス |
|---|---|---|
| `kinglet-xs_pub.pt` | Kinglet XS の学習済みの重み、クラスの設定、入力の正規化に使う値。 | Apache-2.0（リポジトリのライセンス） |
| `headpack_focal.npz` | 録音の対象種に合わせた出力層、クラス名、地域ごとの「その他」の出力を求めるための特徴量。 | Apache-2.0（リポジトリのライセンス） |
| `calib.npz` | 8 ビットモデルが扱う数値の範囲を決める、正規化済みの 5 秒間の対数メルスペクトログラム。 | CC BY 4.0。各録音の作者と元のライセンスを記載した `calib_ATTRIBUTION.csv` を一緒に保管してください。 |

最初の日本用キットの作成には別の校正データを使いました。リポジトリの `paper/mcu/calib_deployed_windows.csv` には当時の 512 区間の録音 ID、開始位置、元のライセンスが載っています。ここでは出典を同梱した校正データを使います。

同梱の `README.md`、`LICENSE`、`NOTICE`、`SHA256SUMS` も同じフォルダーに置き、ビルド前にダウンロードしたファイルを確認します。

```bash
(cd "$INPUTS" && sha256sum -c SHA256SUMS)
```

8 ビットモデルと元の精度のモデルでスコアを比較する場合は、手順 4 の直前にある任意の手順で WABAD から 4 つ目のファイル `parity.npz` を作ります。`$INPUTS` にこのファイルがあれば自動的に比較し、3 ファイルでビルドした場合は報告に `"parity": null` と記録します。

## 1. 種リストを作る

以下の 3 つの方法から 1 つ選びます。ドイツ用キットを使う例では `NAME=de` とします。独自のリストには `de-local` など別の名前を付けてください。半角英数字で始め、半角英数字、ハイフン、アンダースコアの合計 19 文字以内にします。

```bash
NAME=de
LIST="$WORK/lists/$NAME.species.csv"
OUT="$WORK/builds/$NAME"
```

### ドイツ用キットの種リストを使う

種リストを作業フォルダーにコピーしてください。

```bash
cp "$HOME/Downloads/kinglet-board-kit-de/species.csv" "$LIST"
```

ドイツ版のリストには **576 種が載っており、うち 575 種がモデルのクラスに対応します**。GBIF を通じて取得した eBird Observation Dataset のうち、2025 年までの記録を使っています。コピーをそのまま使うか、対象から外したい種の行を削除します。残す種の学名と ID の組み合わせはそのままにしてください。GBIF 版では、`ebird_code` 列に **Kinglet の ID** が入っています。`model_row`、`no_class`、`class_name` はビルド時に更新されます。出典とライセンスを記載したキットの `NOTICE` は取っておいてください。次は「種リストを確認する」に進みます。

### 自分で CSV を作る

UTF-8 の CSV を `$LIST` に保存します。1 行に 1 種を書き、列名には下の 2 つを使ってください。ボード用のビルドにはどちらも必要です。`scientific_name` の学名でモデルのクラスを探し、`ebird_code` をボードの検出結果に記録する ID として使います。各行に異なる ID を付けてください。使える文字は半角英数字とアンダースコアです。`other` は予約語です。

```csv
ebird_code,scientific_name
robin,Erithacus rubecula
blackbird,Turdus merula
```

### eBird API から取得する場合

eBird の種リストを使う場合は、上で `LIST` と `OUT` を設定するときに `NAME` に別の名前を付け、`REGION` に eBird の地域コードを指定します。次のコマンドでリストが `$LIST` に保存されます。[無料の eBird API キー](https://ebird.org/api/keygen)を取得し、入力を求められたら貼り付けてください。キーは画面に表示されません。

API から取得した元のリストは再配布できません。商用利用には Cornell の事前の書面による許可が必要です。ファームウェアにも種コードが入るため、共有する前に利用条件を確認してください。[eBird API の利用規約](https://www.birds.cornell.edu/home/ebird-api-terms-of-use/)・[データ利用規約](https://www.birds.cornell.edu/home/ebird-data-access-terms-of-use/)

```bash
REGION=DE
if [ -z "${EBIRD_API_KEY:-}" ]; then
    read -rs -p 'eBird API key: ' EBIRD_API_KEY
    echo
fi
export EBIRD_API_KEY
"$MAIN/bin/kinglet" build-pack --headpack "$INPUTS/headpack_focal.npz" \
    --region "$REGION" --out "$WORK/lists/$NAME.npz"
```

eBird の分類表にないコードは、学名が空欄のまま CSV に残り、ビルド時にクラスのない種として報告されます。保存された CSV を確認し、必要に応じて編集してください。手順 4 ではこの CSV を直接読みます。

### 種リストを確認する

`head "$LIST"` で列名と先頭の数行を確認します。複数の行が同じモデルのクラスに対応する場合、出力が割り当てられるのは先頭の行だけです。対応するクラスがない種にも出力の行は残りますが、スコアはほぼ 0 になります。次のコマンドは、クラスがない種の ID と学名を表示します。ドイツ版をそのまま使えば、`k5fa84c1997 Ciconia abdimii` の 1 行です。

```bash
"$MAIN/bin/python" - "$LIST" "$INPUTS/headpack_focal.npz" <<'PY'
import sys
import numpy as np
from kinglet.pack import read_species_csv, species_rows

with np.load(sys.argv[2]) as headpack:
    classes = {name: i for i, name in enumerate(headpack["labels"])}
rows, indices, _, _ = species_rows(read_species_csv(sys.argv[1]), classes)
for row, index in zip(rows, indices):
    if index == -1:
        print(row["ebird_code"], row["scientific_name"])
PY
```

## 2. ボードの SDK を取得する

SDK は、ファームウェアをビルドして署名するためにボードのメーカーが提供しているソフトウェアです。ボードが起動できるのはメーカー指定の形式の署名が付いたイメージだけです。署名は SDK のツールが付けます。ビルド中に SDK 内の Kinglet のプログラムを書き換えるので、新しい書き込み可能なコピーを用意します。動作確認に使った版を取得し、Kinglet に必要な変更（パッチ）を適用します。

```bash
SDK="$WORK/sdk"
git clone https://github.com/HimaxWiseEyePlus/Seeed_Grove_Vision_AI_Module_V2 "$SDK"
cd "$SDK"
git checkout d3265e20d75fe20faccbf185d24454ad08b2fda8
git apply "$REPO/paper/mcu/firmware/sdk.patch"
git rev-parse HEAD
git diff --name-only
cd "$REPO"
```

上記のコミット番号に続いて、変更した 3 つのファイルが表示されます。

```text
EPII_CM55M_APP_S/app/main.c
EPII_CM55M_APP_S/makefile
EPII_CM55M_APP_S/middleware/fatfs/port/mmc_spi/mmc_we2_spi.c
```

## 3. 変換用の環境を作る

変換ツールはモデルを 8 ビットに変換します。続いて Vela というコンパイラーが、Grove ボードの演算用チップに合わせてモデルを処理します。`requirements-convert.txt` に指定されているバージョンを、2 つ目の Python 環境に入れます。この環境では CPU 版の PyTorch 2.9.1、litert-torch 0.8.0、Vela 5.2.0 を使います。

```bash
CONVERT="$WORK/convert_env"
uv venv --python 3.12 "$CONVERT"
uv pip sync --python "$CONVERT/bin/python" paper/mcu/requirements-convert.txt
"$CONVERT/bin/vela" --version
```

最後に `5.2.0` と表示されます。

### 任意の手順：WABAD でスコアを比較する

手元で比較に使う `parity.npz` を作る場合は、ffmpeg をインストールし、追加の空き容量を確保します。ビルドに使ったパソコンでは観測地点ごとの ZIP が約 20 GiB、5 秒単位に切り出した音声が約 24 GiB で、ほかに一時展開用の空き容量も必要でした。下記のコマンドで [WABAD v3（Zenodo 17293588）](https://zenodo.org/records/17293588) の ZIP と注釈を取得します。先に [Cornell の 2024 年版ダウンロードページ](https://www.birds.cornell.edu/clementschecklist/introduction/updateindex/october-2024/2024-citation-checklist-downloads/) から **eBird Taxonomy v2024** の CSV を `Downloads` に保存してください。

```bash
export WABAD_SRC="$WORK/wabad-17293588"
export DATA_ROOT="$WORK/benchmark-data"
export AUDIO_ROOT="$WORK/audio"
mkdir -p "$AUDIO_ROOT/taxonomy"
cp "$HOME/Downloads/eBird_taxonomy_v2024.csv" "$AUDIO_ROOT/taxonomy/ebird_taxonomy_v2024.csv"
uv pip install --python "$MAIN/bin/python" pyarrow soundfile
bash paper/data_prep/download/download_zenodo.sh wabad
"$MAIN/bin/python" paper/data_prep/prepare_wabad.py
PREP="$WORK/parity-prep/$NAME"
EXPORT=(paper/mcu/export_int8.py --ckpt "$INPUTS/kinglet-xs_pub.pt"
        --species "$LIST" --tag "$NAME" --out "$PREP")
"$MAIN/bin/python" "${EXPORT[@]}" --stage pack
"$MAIN/bin/python" "${EXPORT[@]}" --stage prep --calib "$INPUTS/calib.npz" --make-parity
cp "$PREP/parity.npz" "$INPUTS/"
```

準備スクリプトは、観測地点と区間 ID の順に並べた 5 秒区間から等間隔に 2,048 区間を選びます。WABAD を準備済みなら、`wabad/test.parquet` が入ったフォルダーを `DATA_ROOT` に設定し、表に記録されたパスから音声を読める状態で `PREP=` の行から実行してください。地域ごとのビルドでは保存したメルスペクトログラムを使い、その地域のクラスで比較用のスコアを計算し直します。`parity.npz` は手元でのみ使用します。

## 4. ボード用のイメージとモデルを作る

同じ端末で、Kinglet のリポジトリから次のコマンドを実行します。`$INPUTS` から入力ファイルを読み、モデルの作成、ファームウェアのビルド、ボード用イメージへの署名を順に行います。

```bash
"$MAIN/bin/python" paper/mcu/build_region.py \
    --species "$LIST" --name "$NAME" --sdk "$SDK" \
    --converter-python "$CONVERT/bin/python" \
    --inputs "$INPUTS" --out "$OUT"
```

各段階でログのパスが表示され、ビルドが正常に終了すると最後に `$OUT/report.json` のパスが表示されます。ドイツの例でボードに書き込むのは、`$OUT/output.img`（署名済みファームウェア）と `$OUT/kinglet-xs_pub-de-int8_vela.tflite`（コンパイル済みのモデル）です。

## 5. ビルドの報告を読む

`cat "$OUT/report.json"` を実行します。ドイツ用の CSV をそのまま使った場合、`species_in_list` は 576、`classes` は 577 です。クラスが見つからなかった種の行も残り、さらに `other` が加わります。

| 確認すること | 項目の読み方 |
|---|---|
| どの種に出力が割り当てられたか | `$OUT/species.csv` の `model_row` が出力の行番号です。空欄はクラスが重複した行で、その ID は `duplicates_dropped` に載ります。 |
| どの種に対応するクラスがないか | `unmatched` に ID が載り、出力 CSV では `no_class=1` になります。旧学名を使って照合できた種は、`class_name` にモデル側の学名が入ります。 |
| 両方のファイルが収まるか | モデルは `0 < model_bytes <= flash_limit_bytes`、署名済みイメージは `0 < image_bytes <= image_limit_bytes` を満たす必要があります。 |
| メモリーにどのくらい余裕があるか | `flash_margin_bytes` はモデルの保存領域の空き容量、`arena_margin_after_overhead_bytes` は作業用メモリーの推定空き容量です。どちらかが負ならビルドは停止します。 |
| 8 ビット化でスコアがどのくらい変わるか | `parity.npz` があれば、同じ音声区間で元の精度のモデルと比較します。`parity` には検出結果を表示するしきい値 0.1 で判定が分かれた割合などが入ります。比較を省くと `null` になります。 |

## 6. キットにファイルをコピーして Grove ボードに書き込む

地域用のファイルを入れるフォルダーを作ります。ドイツ用キットの書き込みツールをコピーします。このツールは地域ごとのモデルのファイル名を認識し、転送に失敗すると停止します。

```bash
REGIONAL_KIT="$WORK/kit-$NAME"
mkdir -p "$REGIONAL_KIT"
cp "$HOME/Downloads/kinglet-board-kit-de/"{xmodem_send.py,flash_board.py} "$REGIONAL_KIT/"
cp "$OUT/output.img" "$REGIONAL_KIT/grove_kinglet_xs.img"
cp "$OUT/kinglet-xs_pub-${NAME}-int8_vela.tflite" "$OUT/species.csv" "$REGIONAL_KIT/"
(cd "$REGIONAL_KIT" && ls grove_kinglet_xs.img *_vela.tflite)
```

ドイツの例では、`ls` で `grove_kinglet_xs.img` と `kinglet-xs_pub-de-int8_vela.tflite` の 2 つが表示されます。このフォルダーに置くモデルは 1 つだけです。ビルドし直したときは、イメージとモデルを一緒にコピーしてください。

[Grove ボードに書き込む](board-kit.md#grove)の手順に従って接続し、日本用キットの Python 環境から地域用のスクリプトを実行して両方のファイルを送ります。転送中に地域用モデルの名前が表示され、最後に `Firmware upgrade completed` と出ることを確認してください。書き込むのは Grove ボードだけです。

```bash
"$KIT/.venv/bin/python" "$REGIONAL_KIT/flash_board.py"
```

**日本用に戻すには**、元のキットのスクリプトを実行します。元の `grove_kinglet_xs.img` と `kinglet-xs_pub-jp-int8_vela.tflite` が送られます。同じ完了メッセージが表示されるまで待ってください。

```bash
"$KIT/.venv/bin/python" "$KIT/flash_board.py"
```

## 7. ウェブページで種名を見る

[ボードのウェブページ](https://0kam.github.io/kinglet/board/)では、和名、英名、学名を選べます。今回のタグに含まれる種名表をオフラインで使うには、次の 4 ファイルをコピーし、手元のパソコンでサーバーを起動します。

```bash
mkdir -p "$REGIONAL_KIT/app"
cp "$REPO/paper/mcu/app/"{index.html,app.mjs,parse.mjs,names.json} "$REGIONAL_KIT/app/"
"$KIT/.venv/bin/python" -m http.server -d "$REGIONAL_KIT/app" 8000
```

同じパソコンで `http://localhost:8000` を開いてください。選んだ名前がない場合は英名、次に学名が表示されます。種名表に ID がない場合は、ID がそのまま表示されます。`$OUT/species.csv` の `ebird_code` 列でその ID を探すと、対応する行を確認できます。表示名がなくても、モデルに対応するクラスがあれば検出の対象になります。

## うまくいかないとき

端末で最後に表示された処理名を確認します。その処理で失敗した場合は、処理名の横に表示されたパスのログを開いてください。原因を直し、その手順をやり直します。最後に `report.json` のパスが表示されたビルドのファイルを使ってください。

| メッセージ（抜粋） | 対処 |
|---|---|
| `eBird returned no species for region` | 手順 1 の eBird の地域コードを確認します。 |
| `invalid or reserved ebird_code` または `ebird_code must be unique` | `pack.log` を読み、CSV を開きます。コードが空、不正、予約語の `other`、または重複している行を直します。 |
| `add the Arm GNU toolchain bin directory to PATH` | この端末で手順どおりに `PATH` を設定し、`arm-none-eabi-gcc --version` を確認します。 |
| `bytes, flash slot is` または `exceeds arena` | モデルが保存領域に収まらないか、作業用メモリーの推定量が上限を超えています。CSV の種を減らしてビルドし直します。 |
| `expected one *_vela.tflite` | `flash_board.py` のあるキットのフォルダーには、今回のイメージと組み合わせる地域用モデルだけを置きます。 |

**次へ：** [ボードのカードを読む](board-log.md)
