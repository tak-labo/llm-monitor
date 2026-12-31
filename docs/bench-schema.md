# ベンチマーク結果の形式 (version 1)

JSON Lines (1 行 1 レコード) です。`schema` と `version` は必須で、知らない版の行は読みません。
ここにない項目は読み込み時に捨てます (静的ページは公開されることがあるためです)。
項目の意味を変えるときは `version` を上げます。項目の追加は版を変えません。

## 共通

| 項目 | 型 | 内容 |
|---|---|---|
| `model` | 文字列 (必須) | モデル名。速度と品質はこの名前と `engine`、`quant`、`hardware` で結び付きます |
| `engine` | 文字列 (必須) | `llama.cpp`、`vLLM`、`Strata` など |
| `quant` / `file` / `engine_version` | 文字列 | 量子化、モデルファイル、エンジンの版 |
| `config` / `flags` | 文字列 | 設定の呼び名 (前後比較に使う) と起動オプション |
| `hardware` | 文字列 | 機械の種類を表すタグ (ホスト名は書かない) |
| `timestamp` | 文字列 | ISO 8601 |

## 速度: `"schema": "llm-monitor/speed"`

| 項目 | 単位 | 内容 |
|---|---|---|
| `concurrency` (必須) | 本 | 同時リクエスト数 |
| `prompt_target` / `prompt_tokens` | token | 狙った入力の長さと、実際の 1 本の入力 |
| `context_window` | token | サーバーに設定したコンテキスト長 |
| `output_tokens` | token | 1 本の出力 |
| `prefill_tps` | tok/s | 全入力トークン ÷ 最初のトークンまでの時間 (最も遅い 1 本) |
| `decode_tps` | tok/s | 1 本あたりの生成速度 |
| `total_decode_tps` | tok/s | 全出力 ÷ 生成していた時間 |
| `total_tps` | tok/s | 全出力 ÷ 全体の時間 (入力の処理を含む実効値) |
| `ttft_s` | 秒 | 最初のトークンまでの時間 (平均) |
| `vram_mib` / `power_w` / `temp_c` | MiB / W / ℃ | VRAM 最大、GPU 電力の平均、温度の最高 |
| `ok` / `errors` | 件 | 成功数とエラーの種類数 |
| `experiment` | 真偽 | 調整の実験。画面では既定で隠します (前後比較には出ます) |

## 品質: `"schema": "llm-monitor/quality"`

| 項目 | 内容 |
|---|---|
| `eval`、`eval_version`、`dataset_sha256` | 評価セットと固定した版 |
| `subset` | `all`、または `random-<件数>-seed<シード>` |
| `n`、`passed`、`pass_at_1` (必須は `n` と `pass_at_1`) | 件数、合格数、合格率 (0〜1) |
| `errors`、`truncated` | 応答が取れなかった件数 (不合格に数える)、出力上限で切れた件数 |
| `seed`、`temperature`、`max_tokens`、`extra_body` | 生成の条件 |
| `sandbox` | コードを実行した隔離の種類 |

## bench.py の出力の取り込み

`{"label", "prompt_target", "conc", "pp_tps", ...}` という行はそのまま読めます。この形式にはモデル名や
エンジンが入っていないので、ラベルごとの説明を `--manifest` で渡します
([examples/bench-manifest.json](../examples/bench-manifest.json))。

```sh
llm-monitor bench import results.jsonl --manifest manifest.json -o speed.jsonl
```

対応は `pp_tps`→`prefill_tps`、`tg_tps_per_req`→`decode_tps`、`tg_tps_total`→`total_decode_tps`、
`e2e_output_tps`→`total_tps`、`gpu.vram_max_mib`→`vram_mib`、`gpu.power_avg_w`→`power_w`、
`gpu.temp_max_c`→`temp_c` です。
