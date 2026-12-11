# よくある問題

Kinglet が止まったときや結果がおかしいときは、当てはまるメッセージや症状を探してください。
何が起きたのか、どこを確かめればよいかが分かります。

## `ffmpeg not found`

Kinglet は、音声を読むために ffmpeg を必要とします。入れてください。

| システム | コマンド |
|---|---|
| Windows | `winget install Gyan.FFmpeg` |
| macOS | `brew install ffmpeg` |
| Ubuntu, Debian | `sudo apt install ffmpeg` |
| conda（どのシステムでも） | `conda install -c conda-forge ffmpeg` |

そのあと、新しいターミナルを開いてください。`ffmpeg -version` で確かめられます。

## ダウンロードに失敗する、またはインターネットがない

Kinglet は、モデルを初めて使うときにダウンロードします。
インターネットにつながらないコンピューターで使う場合は、必要なモデルを先に別の場所でダウンロードしてください。

```bash
kinglet download s xs b
```

ファイルは Kinglet のキャッシュフォルダーに入ります。その場所はコマンドが表示します。
そのフォルダーを、もう一方のコンピューターの同じ場所にコピーしてください。
または、環境変数 `KINGLET_CACHE` でコピーの場所を指定してください。
壊れた状態で届いたダウンロードや、途中で止まったダウンロードは残しません。コマンドをもう一度実行してください。
`cannot write to ...`: キャッシュフォルダーに書き込めません。書き込めるフォルダーを `KINGLET_CACHE` で指定してください。

## `model file not found`

`--model` のあとのパスが存在しません。
リリースされたモデルなら、`--model s`、`--model xs`、`--model b` とだけ書いてください。

## 種リストのエラー

- `a species list needs a scientific_name column`: その列を加えてください。綴りはこのとおりにしてください。
- `is not UTF-8 text`: Excel で、ファイルを「CSV UTF-8」として保存してください。
- `WARNING: ... species are not in the model's vocabulary`: これらの名前は見つかりませんでした。
  綴りを確かめるか、その種の別の名前を試してください。
  [自分の種リスト](species-lists.md) を見てください。
- `has no species`: ファイルに見出しの行はありますが、種の行がありません。
- `WARNING: listed more than once, kept once`: 2 つの行が同じ種を指しています。Kinglet は最初の行を使います。
- `vocab_index ... is outside the vocabulary`: その番号は語彙の行ではありません。消すか、直してください。

## `files could not be read and were skipped`

ffmpeg がこれらのファイルを読めませんでした。他のファイルは解析されました。
ファイルが空か、壊れているか、まだコピーの途中かもしれません。
1 つを音声プレーヤーで開いて確かめてください。
前回の解析と同じフォルダーに書いた場合、これらの録音の前回のファイルは削除されません。
メッセージにその名前が出るので、必要なら自分で消してください。

## Excel で名前が文字化けする

Kinglet は UTF-8 のテキストを書きます。Windows の Excel は、別の文字コードで開くことがあります。
すると、アクセントのある名前や日本語の名前が文字化けします。
ファイルをダブルクリックせず、Excel から開いてください。
**データ > テキストまたは CSV から** を選び、文字コードを「65001: Unicode (UTF-8)」にします。

## コンピューターによって結果が少し違う

スコアは、その種や音グループが聞こえる可能性をモデルが 0 から 1 の値で表したものです。
使うプロセッサーや ONNX Runtime のバージョンによって、スコアの最後の桁が違うことがあります。
デモでは 0.01 までの違いを許しています。

## 録音の最後が抜けている

Kinglet は 5 秒そろった区間だけを解析します。そのため、ファイルの最後の最大 5 秒は飛ばされます。
[はじめての解析](first-analysis.md) を見てください。

## それでも解決しないとき

[GitHub](https://github.com/0kam/kinglet/issues) に issue を立ててください。
`kinglet --version` の出力、お使いの OS、
実行したコマンド、エラーメッセージの全文を書いてください。

**次へ：** [ホーム](index.md)
