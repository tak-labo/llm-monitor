# llm-monitor

ローカルの LLM サーバー (Strata、llama.cpp、vLLM、手前の LiteLLM) を 1 ページで見る Web ダッシュボードです。
バックエンドは Python の標準ライブラリだけ、画面は HTML 1 枚です。CDN もビルドもありません。

![画面 (架空のデータ)](docs/screenshot.png)

上の画面は `python3 tools/demo.py` が出す **架空のデータ** です。実在の機械やモデルのものではありません。

## 見えるもの

- **エンジン** (複数を同時に): 段階 (入力の処理 / 思考 / 回答 / ツール呼び出し)、生成と入力の処理の tok/s、
  実行中と待ちのリクエスト、コンテキストと KV キャッシュの埋まり具合、スロットごとの状態
- **GPU**: 使用率、VRAM、電力と上限、温度、クロック、PCIe の世代と幅と転送量、クロック制限の理由
- **ホスト**: CPU、RAM、swap、major page fault、メモリ圧迫 (MoE を CPU / RAM に分けて載せるときの目安)
- **LiteLLM**: モデルごとのリクエスト数とエラー
- **履歴**: SQLite (WAL) に保存してグラフ表示 (既定 14 日)
- **`/metrics`**: Prometheus 形式。VictoriaMetrics などで取得できます

## ベンチマーク (`/bench`)

速度とコードの正答率を順位表とグラフで見るページです。画面右上の「ベンチマーク」から開くか、ファイル 1 つの
静的 HTML に書き出します (データ埋め込み、外部への通信なし。どの静的ホスティングにも置けます)。

![ベンチマーク (架空のデータ)](docs/bench-screenshot.png)

```sh
# 結果 (.jsonl) を LLM_MONITOR_BENCH (既定 ./bench-results) に置くと /bench に出ます
python3 -m llm_monitor bench import results.jsonl --manifest manifest.json -o bench-results/speed.jsonl
python3 -m llm_monitor bench render bench-results -o bench.html
```

結果の形式は [docs/bench-schema.md](docs/bench-schema.md) です。順位表とグラフは、同じモデル・エンジンの結果を
`config` (設定の呼び名) で区別し、調整の前後比較ができます。

### コードの正答率 (HumanEval+ pass@1)

```sh
python3 -m llm_monitor bench eval --url http://127.0.0.1:8080 --model MODEL --engine llama.cpp \
  --quant Q4 --hardware TAG --config default --samples samples.jsonl -o bench-results/quality.jsonl
```

- データは [HumanEval+](https://github.com/evalplus/evalplus) v0.1.10 の 164 問で、SHA-256 を固定しています
  (初回に `~/.cache/llm-monitor` へ取得)。`--limit N` で、`--seed` で決まる一部だけにできます。
- temperature 0、seed 固定。同じ結果を保証するものではありません (並列実行やエンジンによって揺れます)。
  `--parallel` を増やすと速くなりますが、揺れやすくなります。
- 思考するモデルは `--max-tokens` (既定 4096) を使い切ることがあります。切れた件数は `truncated` に残ります。
- API キーは環境変数 `BENCH_API_KEY` (`--api-key-env` で変更) で渡します。
- 採点は EvalPlus と同じ差分テストです。ただし `HumanEval/32` は、模範解答でも浮動小数点の誤差で解けない入力を
  除いて判定します。公式の EvalPlus の数字と 1 問ぶん違うことがあります。

**モデルが書いたコードを実行します。** Docker (ネットワークなし、読み取り専用、権限なし、メモリと PID の制限、
ダイジェスト固定の `python:3.12-slim`) か bubblewrap の中でだけ動かし、どちらも使えなければ実行しません。
始める前にネットワークが遮断されていることも確かめます。それでもカーネルを攻撃するコードまでは防げません。
壊れて困る機械や秘密のある利用者では動かさないでください。また、わざと採点をだますコードは想定していません。

## 動かす

Linux と Python 3.11 以上が必要です。GPU の表示には `nvidia-smi` を使います。

```sh
python3 -m llm_monitor          # http://127.0.0.1:8765/
python3 tools/demo.py           # GPU もエンジンもなしで画面を試す
```

常駐させる場合は [deploy/llm-monitor.service](deploy/llm-monitor.service) (推奨) か [Dockerfile](Dockerfile) を使います。

## 設定

環境変数で指定します。

| 変数 (`LLM_MONITOR_` + ) | 既定 | 内容 |
|---|---|---|
| `BIND` / `PORT` | `127.0.0.1` / `8765` | 待ち受け |
| `ALLOWED_HOSTS` | (なし) | ホスト名でアクセスする場合に許可する名前 (カンマ区切り) |
| `ENGINES` | `auto` | `種類=URL` のカンマ区切り。種類は `strata` `llamacpp` `vllm`。URL だけなら自動判別。`auto` は 127.0.0.1 の 8080、8081、8000、8001 |
| `API_KEY`、`STRATA_API_KEY` など | (なし) | エンジンの API キー (`LLAMACPP_API_KEY`、`VLLM_API_KEY` も同様)。`…_FILE` でファイルから読めます |
| `STRATA_LOG` | (なし) | `journal:ユニット名`、`docker:コンテナ名`、`file:パス` |
| `LITELLM_URL` / `LITELLM_KEY` | `http://127.0.0.1:4000` / (なし) | 応答がなければパネルを出しません |
| `DB` / `RETENTION_DAYS` | `llm-monitor.sqlite3` / `14` | 履歴 |
| `POLL_S` / `RECORD_S` / `HOLD_S` | `2` / `10` / `600` | 取得間隔、記録間隔、直前の値を残す秒数 |
| `RAM_BANDWIDTH_GBS` | (なし) | 参考表示する RAM 帯域の理論値 |
| `BENCH` | `bench-results` | `/bench` に出す結果の `.jsonl` かディレクトリ |
| `NVIDIA_SMI` | `nvidia-smi` | コマンドのパス |

## エンジン側の準備

| エンジン | 必要なこと |
|---|---|
| Strata | API キーを使っている場合はキーを渡す (`/metrics` を読みます) |
| llama.cpp | `--metrics` を付ける。`/slots` は有効のまま (`--no-slots` にしない) |
| vLLM | そのまま (`/metrics` と `/v1/models`) |
| LiteLLM | 設定に `litellm_settings: {callbacks: [prometheus]}` を足す。`/metrics` に認証があればキーも渡す |

API キーは、種類を付けて指定した URL (または `ENGINES` に書いた URL) にだけ送ります。自動判別の探索には付けず、
リダイレクトにも従いません。
そのため、キーが必要なエンジンは自動判別では出ません。`ENGINES=strata=http://127.0.0.1:8080` のように種類を付けて
指定してください。

## 数字の読み方

- **全体 / 1 スロット平均**: 「全体」はサーバー全体の tok/s です。llama.cpp の `/slots` が使えないときや、
  終わったリクエストの累計から計算するときは「1スロット平均」と表示します (同時に動くと、全体より小さくなります)。
- **直前の値**: エンジンは動いている間しか速度を出せません。止まった後は、直前の値を薄い色で「◯秒前」と
  一緒に残します (`HOLD_S` まで)。エンジンが落ちるかモデルが変わると消します。履歴と `/metrics` には
  直前の値を入れないので、グラフの切れ目は仕事がなかった時間です。
- **vLLM の段階**: vLLM は段階を出さないので、トークンが出ていれば「生成」、実行中なのに出ていなければ
  「入力の処理」とします。
- **RAM 帯域**: 実測していません (CPU の性能カウンターには特権が必要なため)。major fault、メモリ圧迫、
  PCIe の転送量を手がかりにしてください。
- **LiteLLM の数**: LiteLLM が起動してからの累計です。

## セキュリティ

認証はありません。表示は読み取り専用ですが、モデル名や負荷が分かります。既定では 127.0.0.1 だけで待ち受けます。
他の機械から見る場合は、SSH のポート転送か、認証のあるリバースプロキシを使ってください。`BIND` を広げる場合は
ファイアウォールで接続元を絞り、名前でアクセスするなら `ALLOWED_HOSTS` を指定します (DNS rebinding 対策)。

## 確認した範囲

テストは架空の fixture に対するものです。指標名と形式は各プロジェクトのソースを読んで合わせましたが、
**実際に動いているエンジンにはまだつないでいません**。

```sh
pip install pytest ruff && ruff check . && pytest
```

## 参考にしたプロジェクト

次の 2 つ (どちらも MIT License) から、何を見せると役に立つかを学びました。コードはコピーせず書き直しています。

- [Forge-the-Kingdom/llm-serve-dashboard](https://github.com/Forge-the-Kingdom/llm-serve-dashboard): llama.cpp / vLLM と
  GPU の表示、PCIe リンクと制限の理由、直前の値に経過時間を付ける考え方、スロットごとの速度の注意
- [aynair/strata-monitor](https://github.com/aynair/strata-monitor): Strata の段階表示、並列スロット、SQLite の履歴と
  canvas のグラフ

## ライセンス

[MIT License](LICENSE)
