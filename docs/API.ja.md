# APIリファレンス

*[English](./API.md) | 日本語*

open-genie-server が提供する全エンドポイントを、用途ごとにまとめたもの。概念と設定は
[MANUAL.ja.md](./MANUAL.ja.md) にあり、本ファイルは契約(インタフェース)を扱う。

以下 `base_url = http://<ホスト>:8080`。

| グループ | エンドポイント |
|---|---|
| [OpenAI互換](#openai互換エンドポイント) | `GET /v1/models` · `GET /v1/models/{id}` · `POST /v1/completions` · `POST /v1/chat/completions` |
| [サーバの状態と制御](#サーバの状態と制御) | `GET /v1/server/status` · `GET /v1/server/idle` · `GET\|POST /v1/server/performance_policy` · `GET\|POST /v1/server/prompt_logprobs` · `GET /v1/server/profile` |
| [Prefix KVキャッシュ](#prefix-kvキャッシュ) | `GET /v1/prefix/cache` · `DELETE /v1/prefix/cache?scope=` · `DELETE /v1/prefix/cache/{key}` · `POST /v1/prefix/warmup` |
| [モデルとLoRA](#モデルとlora) | `POST /v1/models/switch` · `POST /v1/lora/apply` · `POST /v1/lora/strength` · `POST /v1/lora/release` · `GET /v1/lora/current` |
| [エラー](#エラー形式) | 全ての失敗が使う共通エンベロープ |

全体に共通する規約:

- OpenAI互換エンドポイントは **`/v1` プレフィックス無しでも登録されている**
  (`/models`、`/completions`、`/chat/completions`)。base URL の設定を誤った
  クライアント向け。
- `GET /health` と `GET /v1/health` は `{"status": "ok"}` を返す
  (livenessプローブ。vLLM互換の形状)。
- `GET /ready` と `GET /v1/ready` は readiness プローブ。VLM スロットを含む
  全スロットがモデルを持っていれば `200` `{"status": "ready", "slots":
  [{"name", "loaded"}, ...]}`、持っていないスロットがあれば `503` で
  `"status": "not ready"` と `not_loaded` の一覧を返す。`numpy` または `Pillow` が
  なくて起動できなかった設定済み VLM スロットや、`unload_first` の切り替え中や
  失敗後に空のスロットも含む。これらの場合も `/health` は `200` を返し得る。
  readiness の応答は状態を示す形式で返す。
  `?slot=<名前>` を付けるとそのスロットだけを判定する(知らない名前は `404`)。
  付けなければ、空のスロットが 1 つでもあるとサーバ全体が not ready になり、
  複数スロットのサーバではロードバランサが全スロットを振り分け対象から外す。
  **分かるのはモデルがロードされているかだけ。** 素の 2.49.x / 2.50.x のライブラリで
  恒久故障したスロットも ready と出る。本サーバはその故障を検出しない
  ([QAIRT バージョン別の問題点](./QAIRT_VERSIONS.ja.md)を参照)。
- リクエストの本文は、`Content-Type: application/json`(`application/*+json` も可)で送る
  JSON でなければならない。それ以外の型、または Content-Type 無しは `415`。これらは、
  ブラウザが事前の問い合わせなしに別オリジンへ送れる本文だからです。`MAX_REQUEST_BODY_MB`
  (既定 64 MB)を超える本文は `413`。CORS ヘッダは、呼び出し元のオリジンが
  `CORS_ALLOW_ORIGINS` に載っているときだけ返します。

最初のグループ以外は本サーバ独自のものであり、OpenAIクライアントが目にすることはない。

## OpenAI互換エンドポイント

### GET /v1/models

利用可能なモデル一覧。固定の `genie-local`(lm_eval互換用プレースホルダ)と、**全スロット**の実際にロード中のモデルID(`active_model_id`)を返します。

```bash
curl $base_url/v1/models
```

```json
{"object": "list", "data": [{"id": "genie-local", ...}, {"id": "tool-model", ...}, {"id": "general", ...}]}
```

### GET /v1/models/{model_id}

任意の `model_id` を受け付け、そのままモデルオブジェクトとして返します(検証用の固定許可リストは存在しません)。

### POST /v1/completions

生テキスト補完（`lm_eval` の `local-completions` 用）。チャットの整形とホスト側の prefix 検索を省き、全文を送ります。SDK キャッシュは利用される場合があります。`slot` または `model` でスロットを選びます。

| フィールド | 型 | 説明 |
|---|---|---|
| `prompt` | string \| string[] \| int[] \| int[][] | 必須。文字列配列の場合は各プロンプトを**順番に**処理し、プロンプトごとに1つのchoiceを返す(`index` 0..n-1。非ストリーミングのみ)。トークンID配列(`lm_eval`の`local-completions`が`tokenizer_backend=huggingface`で送る形式)はスロット自身のトークナイザでデコードされる。トークナイザがない場合や ID が無効な場合は HTTP 400 を返します。[機能別の依存条件](./MANUAL.ja.md#機能別の依存条件)を参照してください。 |
| `model` | string | どのスロットに送るか選択(`SlotManager.select`)。一致するスロットが無ければプライマリスロット(`genie-local` 以外の名前は WARNING で 1 回だけログに出るので、typo を見つけられる。画像付きリクエストが最初の VLM スロットに回る場合も同様)。**レスポンスにはこの文字列をechoしません** — 応答本体もストリーミングチャンクも、**実際に応答したモデルのID**(選択されたスロットが現在保持しているもの)を返します。エイリアス(`genie-local`、lm_evalの固定プレースホルダ等)で振り分けた場合と、ホットスワップ後に `env_config.json` の記載と異なるモデルが載っている場合に、両者は食い違います。 |
| `slot` | string | 任意。スロット**名**を明示指定(例: `"chat"`) — `model`より優先されます。同じモデルディレクトリを複数スロットにロードしている場合、`model`だけでは区別できないために必要([制約事項](./MANUAL.ja.md#制約事項)参照)。存在しない名前は`404`。 |
| `stream` | bool | 既定 `false`。 |
| `max_completion_tokens` / `max_tokens` | int | 生成時は 1〜4294967295 の整数。0 はプロンプト採点でのみ有効。上限を超えるとストリーミングの開始前に HTTP 400 を返す。前者が優先(OpenAIの非推奨方針に準拠)。どちらも未指定の場合、`genie_config.json`の`dialog.context.size`からプロンプトのトークン数を引いた値(=残りコンテキスト容量)がデフォルトになる — Qualcomm自身のqai-appbuilderリファレンスサーバと同じ挙動。`DEFAULT_MAX_TOKENS`(`env_config.json`)を正の値に設定した場合は、その値と残りコンテキスト容量のうち小さい方が使われる。詳細は[トラブルシューティング](./MANUAL.ja.md#トラブルシューティング)参照。 |
| `stop` | string \| string[] | 停止シーケンス。マッチングはSDK内で行われ、ストリーミング中は部分一致テキストをホールドバックし、一致した停止シーケンス自体は出力からトリムされる(OpenAIセマンティクス)。per-layer embedding の無いスライディングウィンドウのバンドル(LFM3 型)では、素の libGenie(2.51・2.52。2.53 もソース上は同じ)は停止シーケンスが一致した後、スロットを読み込み直すまで以後のリクエストをすべて失敗させる — [QAIRT_VERSIONS § D7](QAIRT_VERSIONS.ja.md#d7--batching-スケジューラの経路では停止系列がスライディングウィンドウのダイアログを壊す)。 |
| `temperature` / `top_p` / `top_k` | number | 省略した項目にはモデルの既定値を送ります。`temperature=0` で貪欲デコード(SDKのランタイムサンプラ設定はtemp=0を受け付けないため、`top-k=1`として実装)。範囲は `temperature` ≥ 0、`top_p` 0〜1、`top_k` 0 以上の整数(0 = top-k の制限なし。同じ意味の vLLM の `-1` も受け付け、0 として送る。SDK は top-k を符号なしで読むため)。`top_k` が 0 で `top_p` が 1 未満だと、SDK は残ったトークンを一様に抽出します([D13](./QAIRT_VERSIONS.ja.md#d13--top-k-なしの-top-p-は候補を一様に抽出する))。それ以外(文字列を含む)は `400`。 |
| `seed` | int | サンプリングのシード。省略時にはリクエストごとに新しい乱数シードを送ります。バンドルの sampler 設定にある `seed` は、ダイアログ作成時に一度だけ使われる。出力を再現したい場合は `seed` を指定する。0〜2³¹−1 の整数。 |
| `logprobs` | int (0-20) | `{"prompt":"hi","logprobs":0}` では logprobs は無効です。1〜20 では生成トークンごとの対数確率と最大で指定数の候補を返します。`"echo":true` を加えると[プロンプト採点](./MANUAL.ja.md#logprobs)に切り替わります。採点には `POST /v1/server/prompt_logprobs` または `PROMPT_LOGPROBS` での有効化が必要です。いずれも非ストリーミングのテキスト専用です。必要なコールバックが呼ばれない場合は HTTP 400 `logprobs_not_supported` を返します。 |
| `suffix` / `best_of` | — | 非対応 → `400`。 |
| `echo` | bool | logprobs が無効なら入力を応答の先頭に付けます（ストリーミングでは最初のチャンク）。有効なら入力を採点します。`max_tokens: 0` は採点時のみ指定できます。 |
| `n` | int | `1` のみサポート。`>1` は `400`。 |
| `stream_options.include_usage` | bool | trueなら `[DONE]` 直前に `usage` を含む `text_completion` chunkを送出。 |
| `response_format` / `structured_outputs` | object | grammar で出力を制約する(QAIRT 2.51.0 以降)。[構造化出力](#構造化出力response_formatstructured_outputs)を参照。プロンプトのスコアリング(`echo` + `logprobs`)とは併用できない。 |

```bash
curl $base_url/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"prompt": "The capital of Japan is", "max_tokens": 16, "temperature": 0}'

# 2番目のスロット(chatスロットにロードされたモデル)を明示的に狙う場合
curl $base_url/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "general", "prompt": "...", "max_tokens": 16}'
```

`finish_reason` のセマンティクス(本エンドポイントと`/v1/chat/completions`共通): 自然終了・停止シーケンス一致は`"stop"`、`max_tokens`到達またはコンテキスト超過は`"length"`、function callingの応答は`"tool_calls"`(chatのみ、後述)。`max_tokens: 0`は`echo`+`logprobs`(プロンプトスコアリング)との組み合わせでのみ有効。

**両エンドポイントでの設定失敗**　テキスト生成で明示した上限（`max_tokens` または `max_completion_tokens`）、`stop`（`[]` を含む）、サンプラーの設定を SDK が拒否すると、推論開始前に HTTP 500 を返します。SSE では成功を示す終了理由を送らず `server_error` と `[DONE]` を返します。VLM もサンプラー（`temperature`、`top_p`、`top_k`、`seed`）は同じ扱いです。VLM のリクエスト単位の生成上限と停止列は従来どおり無視します。

既定値だけの失敗は警告を出して続行します。SDK に以前の設定が残る可能性があります。SDK がサンプラーの設定全体を拒否した場合は、その中の全項目が失敗したと判定します。貪欲法（`temperature: 0`）には `top-k=1` の適用が必要です。logprobs や採点では対応するサンプラーの設定、採点ではさらに正確なステップ数の設定も必要です。

プロンプト採点と旧方式の logprobs ではカスタムサンプラーを使います。処理後に通常のサンプラー（`basic`）への復元に失敗した場合は、警告を記録し、完了した処理の結果を返します。次の通常生成やネイティブ logprobs では、サンプリング設定をすべて省略していても `basic` への切替が必要です。切り替えられなければ、推論開始前に HTTP 500 または SSE の `server_error` を返します。以後のリクエストで再試行できます。

### POST /v1/chat/completions

チャット補完(`lm_eval` の `local-chat-completions` バックエンド、Open WebUI、OpenAI SDK用)。テンプレート適用・prefixキャッシュ適用あり。`model` でスロットを選択します。ストリーミング処理は `/v1/completions` と共通の実装(`engine.py` + `_sse_stream`)を使い、chunk形式(chat vs. text_completion)だけが異なります。

メッセージの`content`はプレーン文字列と、OpenAIのparts配列(`[{"type": "text", ...}]`、Open WebUIが送る形式)のどちらでも受け付けます。テキストパーツは自動でフラット化され、`image_url`または`video_url`パーツがあるとVLMスロットにルーティングされます([VLM(マルチモーダル)対応](./MANUAL.ja.md#vlmマルチモーダル対応)参照)。

`messages` の各要素はオブジェクトです。ツールを呼び出す場合など、assistant の発話では
`content` を省略するか `null` にできます。テキストパーツの `text` は文字列です。
画像・動画は `image_url` または `video_url` に、文字列の `url` を持つオブジェクトを指定します。
メッセージの型が不正な場合は生成前に `400` を返し、`error.param` に `messages`、
`error.message` に該当箇所を示します。追加のフィールドも受け付けます。

`chat_template_kwargs` はオブジェクト、`tools` はオブジェクトの配列で指定します。
ツール定義と assistant の呼び出しで `type` を指定する場合は `"function"` のみ有効です。
いずれも関数の `name` には空白以外の文字を含む文字列が必要です。
定義に `parameters` を指定する場合はオブジェクトにします。
`chat_template_kwargs`、`tools`、`parameters` は省略するか `null` を指定することもできます。
`tool_choice` の適用やストリーミングの開始前に型を検査し、不正な場合は HTTP 400 を返します。
`error.param` に項目名、`error.message` に `tools[1].function.parameters` などの該当箇所を示します。

VLM スロット未設定時の画像・動画要求には `400` を返します。設定済みで依存関係の
不足により VLM が起動できない場合は `503` を返します。

`video_url`はクライアント側で抽出済みのフレーム列を運びます(`video/jpeg`メディアタイプの下にbase64 JPEGをカンマで連結した、vLLMがクライアント側前処理に使う形式)。フレームのタイムスタンプの元になる`fps`/`frames_indices`は`media_io_kwargs.video`(ボディ直下。OpenAIクライアントからは`extra_body`)で渡します。タイムスタンプは`qwen3_vl`スロットでは`<t seconds>`マーカー、`gemma4`スロットでは`mm:ss`で、`fps`が無ければどちらも書きません。この経路に固有のリクエストエラーは6つで、いずれも`400`です:

- **`video/jpeg`以外のメディアタイプ**。本サーバにデマルチプレクサは無いので、コンテナ(`data:video/mp4;base64,...`)は中途半端に扱わず拒否します。
- **リモートの`http(s)` URL**。画像と同じく取りに行きません。
- **フレームが1つも入っていない`video_url`**。
- **base64 ではないペイロード**。改行は無視し、それ以外の base64 の文字でないものは拒否します(Python の既定のデコーダのように読み飛ばしません)。
- **`VLM_MAX_IMAGE_PIXELS` を超える画像・フレーム、または画像とフレームの合計が `VLM_MAX_TOTAL_PIXELS` を超えるリクエスト**(既定は 4096 × 4096 と、その 64 倍。1 枚の上限に収まる画像なら 64 枚まで必ず通ります)。どちらも画像のヘッダから判定し、デコードの前に断ります。エンコーダはどれも入力を数百画素四方に縮めるので、クライアント側で縮めても失うものはありません。`image_url` にも適用します。
- **生成用の領域を確保した後の予算を超える視覚入力**。`VLM_VISION_BUDGET_GUARD`がONのときだけで、既定はOFFです。メッセージは何ステップ入るのかとその理由を示します。OFF(既定)のときに何が起きるかは[視覚入力の上限](./MANUAL.ja.md#視覚入力の上限)を参照 — 綺麗には落ちません。

`/v1/completions` のフィールドに加えて:

| フィールド | 型 | 説明 |
|---|---|---|
| `messages` | array | 必須、非空。`{"role": "...", "content": "..."}` の配列。 |
| `enable_thinking` / `chat_template_kwargs.enable_thinking` | bool | 既定 `true`(`qwen3_5` のスロットでは `false` で、切り替えは `/no_think` ではなくテンプレート自身の `<think>` ブロック。[MANUAL](./MANUAL.ja.md#チャットテンプレートの選択ルール) を参照)。OpenAI標準フィールドではなく、Qwen3向けの独自拡張。トップレベルの`enable_thinking`、または`chat_template_kwargs`にネストした形式(vLLM/SGLangの流儀 — このdictをそのままHFの`apply_chat_template()`に渡す実装で、`enable_thinking`はQwen3自身のチャットテンプレートが読むkwarg名そのもの。両方指定時は`chat_template_kwargs`側が優先)のどちらでも受け付ける。`false`を指定すると、systemプロンプトに文字列`/no_think`をそのまま追記する(systemメッセージが無ければ新規作成する) — Qwen3自身が公式にドキュメント化しているチャットテンプレート向けのソフトスイッチで、モデルは自前の推論をスキップして直接回答する。**空の`<think>\n\n</think>\n\n`ブロックを事前に埋め込む方式(HuggingFaceのチャットテンプレートの仕組み)では実装していない** — Qualcommの公式リファレンスサーバ(`qai-appbuilder/samples/genie/c++/Service`)が実機検証で、この方式だと短いプロンプトでQwen3が退化する(直前のターンをそのまま繰り返した直後に終了する)ことを確認しているため、本サーバは彼らが検証済みの`/no_think`方式に合わせている。Qwen3系以外のテンプレート/モデルには影響しない(単なるプロンプト文字列であり、SDK側に推論ON/OFFの切り替え機能自体が存在しないため)。画像・動画のリクエストでは、`qwen3_5_vl`のスロットは`qwen3_5`のテキストスロットと同じに扱い(既定`false`、テンプレート自身の`<think>`ブロック)、`qwen3_vl`と`gemma4`のスロットは無視して`/no_think`も書かない([MANUAL § VLM](./MANUAL.ja.md#vlmマルチモーダル対応)参照)。 |
| `tools` | array | OpenAI function callingのツール定義 — 後述の[Function calling](#function-calling-tools)参照。 |
| `tool_choice` | string | `"auto"`(既定)と`"none"`(ツール注入を無効化)のみ。`"required"` および `{"type":"function", ...}` の関数指定形式は**`400`で拒否**する — どちらもOpenAIのセマンティクスでは呼び出しを保証するもので、本サーバは呼び出しを強制しない(`tools` を grammar に変換しない)ため。`"auto"`を使い、応答に実際に`tool_calls`が入っているかを確認すること。 |
| `logprobs` / `top_logprobs` | bool / int (0-20) | `{"logprobs":true,"top_logprobs":0}` では採用トークンの対数確率を `choices[0].logprobs.content` に返し、各 `top_logprobs` は空配列になります。`top_logprobs` を省略した場合も同じです。候補も取得する場合は 1〜20 を指定します。非ストリーミングのテキスト専用です。必要なコールバックが呼ばれない場合は HTTP 400 `logprobs_not_supported` を返します。[Logprobs](./MANUAL.ja.md#logprobs) を参照してください。 |
| `response_format` / `structured_outputs` | object | grammar で出力を制約する(QAIRT 2.51.0 以降)。[構造化出力](#構造化出力response_formatstructured_outputs)を参照。 |

```bash
curl $base_url/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
        "model": "genie-local",
        "messages": [
          {"role": "system", "content": "あなたは親切なアシスタントです。"},
          {"role": "user", "content": "こんにちは"}
        ],
        "stream": true,
        "max_tokens": 128
      }'
```

ストリーミング応答はSSE(`text/event-stream`)、OpenAI仕様通り最初に `delta.role="assistant"` の空チャンクを送出します。

#### 構造化出力(`response_format`、`structured_outputs`)

`/v1/chat/completions` と `/v1/completions` では、リクエストごとに grammar で出力を制約できます。書き方は 2 通りで、OpenAI の `response_format` と、vLLM の `structured_outputs`(OpenAI SDK では `extra_body` のフィールド)です。サーバは `GenieDialog_setGrammar` でスロットの dialog に grammar をコンパイルさせます。これには **QAIRT 2.51.0 以降と、grammar のバックエンドが入った `libGenie.so`** が要ります。挙動・コスト・注意点は [MANUAL § grammar制約デコーディング](./MANUAL.ja.md#grammar制約デコーディング)。

| リクエスト | SDK がコンパイルする grammar |
|---|---|
| `response_format: {"type": "json_schema", "json_schema": {"name": ..., "schema": {...}}}` | JSON Schema。`strict` は読まない(どちらでもスキーマを強制する) |
| `response_format: {"type": "json_object"}` | JSON Schema `{"type": "object"}` |
| `response_format: {"type": "text"}` | 無し |
| `structured_outputs: {"json": {...}}`(オブジェクト、または JSON の文字列) | JSON Schema |
| `structured_outputs: {"json_object": true}` | JSON Schema `{"type": "object"}` |
| `structured_outputs: {"regex": "..."}` | 正規表現 |
| `structured_outputs: {"choice": ["a", "b"]}` | EBNF `root ::= "a" \| "b"` |
| `structured_outputs: {"grammar": "root ::= ..."}` | EBNF をそのまま渡す。vLLM と同じ XGrammar の方言 |

**Qwen3.5 のテキストチャット**では thinking と `structured_outputs.choice` を併用できます。文法で制約できるのは生成トークンです。テンプレートがその前に `<think>\n` を付けるため、`yes` が選ばれた場合の `content` は `<think>\nyes` になります。ストリーミングでも同様です。本文を選択肢と直接照合する場合は `"chat_template_kwargs": {"enable_thinking": false}` を指定してください。

```bash
curl $base_url/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
        "model": "genie-local",
        "messages": [{"role": "user", "content": "Capital of Japan, as JSON."}],
        "chat_template_kwargs": {"enable_thinking": false},
        "response_format": {"type": "json_schema", "json_schema": {"name": "city",
          "schema": {"type": "object", "properties": {"city": {"type": "string"}},
                     "required": ["city"]}}}
      }'
```

**制約なしで答えずに `400` で断るもの:**

| 場合 | `error.code` |
|---|---|
| スロットが grammar を設定できない: 2.51.0 より前の QAIRT、grammar のバックエンドが無いライブラリ、grammar を実装していない dialog 型。どれかはメッセージに出る | `grammar_not_supported` |
| 画像・動画を含むリクエスト | `grammar_not_supported` |
| `structural_tag`(どちらの書き方でも) | — |
| SDK に渡せない `structured_outputs` のオプション: `disable_any_whitespace`、`disable_additional_properties`、`whitespace_pattern` を既定値以外にしたもの | — |
| `structured_outputs` の未知のキー、その中の複数の制約、2 通りの書き方の同時指定 | — |
| vLLM の `guided_json`、`guided_regex`、`guided_choice`、`guided_grammar` など(vLLM v0.12.0 で削除済み) | — |
| grammar つきのプロンプトのスコアリング(`echo` + `logprobs`) | — |
| Qwen3.5 のテキストチャットで `enable_thinking: true` と JSON 文法を併用した場合。バンドル既定の JSON 文法も対象。JSON では thinking を無効にする。リクエストの regex や EBNF で既定の文法を上書きし、思考部分を含めることは可能 | — |
| SDK がコンパイルできない grammar。query は走らず、SDK のメッセージはサーバのログに出る。stream では `invalid_request_error` 型の `error` イベントになる | — |

`structured_outputs.disable_fallback` は受け付けて無視します(vLLM 自身のバックエンドの間の切り替えのため)。

どちらのフィールドも無いリクエストでは、バンドル自身の grammar(`genie_config.json` の `dialog.context.grammar`)、無ければ無し、になります。**素のライブラリでは応答の末尾にモデルの終端トークンがテキストで付きます**(`<|im_end|>`)。SDK の欠陥で、サーバは隠しません([D4](./QAIRT_VERSIONS.ja.md#d4--grammar-が終端トークンを本文に漏らす))。

#### Function calling (`tools`)

OpenAIの `tools` はワイヤーフォーマットであってプロンプトフォーマットではありません。そこでサーバは、**そのスロットのモデルが学習している方言**でsystemプロンプトに描画します。実装済みの方言は3つで、スロットは自身のチャットテンプレートから選びます(`TOOL_FORMAT` で上書き可 — [MANUAL](./MANUAL.ja.md#設定-env_configjson) 参照):

| 方言 | 対象スロット | 宣言 | 呼び出し |
|---|---|---|---|
| `hermes`(既定) | `gemma4` と `qwen3_5` 以外の全テンプレート | `<tools>` … `</tools>` | `<tool_call>{"name": …, "arguments": …}</tool_call>` |
| `gemma4` | `gemma4` テンプレート | `<\|tool>declaration:NAME{...}<tool\|>` | `<\|tool_call>call:NAME{...}<tool_call\|>` |
| `qwen3_xml` | `qwen3_5` テンプレート | system テキストの前の `# Tools` / `<tools>` … `</tools>` | `<tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>` |

Hermes は Qwen3系モデルが実際に学習しているフォーマットで、Qualcomm自身の `qai-appbuilder` GenieAPIService リファレンスと同じアプローチです。gemma4 の方は Google 自身のもので、**JSONではありません** — 文字列は `<\|"\|>` で囲まれ、キーは dictsort 順に並びます。**送受信するワイヤー形式はどちらでもOpenAIのまま**で、違うのはプロンプトと解析だけです。以下は Hermes を基準に説明し、gemma4 が異なる箇所を都度示します。

- 関数シグネチャは `<tools></tools>` XMLタグでsystemプロンプト末尾に追記されます(systemメッセージが無ければ新規作成)。このブロックはキャッシュ可能なsystem prefixの一部なので、prefix KVキャッシュの恩恵を受けます。gemma4 も同じくsystemターンに宣言を置きます(gemma4 では `system` が独立ターンなのでこれができます)。
- ツールの引数定義では、入れ子のオブジェクトや配列も含めて `properties`、`required`、`items`、`type`、`anyOf`、`oneOf` の型を検査します。`anyOf` と `oneOf` は1件以上のスキーマを含む配列で指定します。不正な場合は推論前に HTTP 400 を返し、`error.param` に `tools` を設定します。検査の対象はテンプレートが参照する項目です。Qwen3.5 では `{"city": true}` のような真偽値のプロパティ定義を、型の指定がないものとして扱います。
- Gemma 4 は `postal code` や `origin:city` のように空白やコロンを含む引数名を引用します。従来の引用なしの `postal code` も読み取れます。真偽値のプロパティ定義を宣言に残し、`["integer", "null"]` などの複数型は型名の配列で表します。
- Gemma 4 の不正な呼び出しは、括弧の欠落や不一致も含めて、復元が有効でも `<tool_call|>` までを `content` に残します。その後に続く呼び出しは読み取ります。文字列の区切りは `<|"|>` だけです。引数の中の通常の引用符、インチ記号、アポストロフィは、後に続くマーカーを保護しません。`<|"|>` で始まる文字列が未完の場合は、応答の末尾までを `content` に残します。括弧が対応しない場合は、次の終了マーカーまでを残します。そのマーカーが後続の呼び出しのものであっても同じです。
- **Hermes と Gemma 4** では、引数の値が欠けていたり同名項目の値が矛盾したりする呼び出しは、マーカーの復元を有効にしても `content` に残ります。同じ値の重複は1回だけ受理します。Hermes は空でない文字列の `name` と、オブジェクトまたはその JSON 文字列の `arguments` を必要とします。引数なしの場合は `{}` を指定します。Gemma 4 は空文字列も含めて文字列を `<|"|>` で囲みます。関数名にハイフンを使用でき、`type` や `required` も引数名として宣言に残ります。
- モデル出力中の `<tool_call>{"name": ..., "arguments": ...}</tool_call>` ブロックはOpenAIの `message.tool_calls`(`call_...` idを生成)にパースされ、`finish_reason` は `"tool_calls"` になります。複数ブロックは複数(並列)ツール呼び出しに。JSONとしてパースできないブロックは黙って捨てずに `content` に残します。
- **モデルが開いたまま閉じなかったブロックはテキストのまま残る**(`TOOL_CALL_RECOVERY` が ON のときだけ回収する)。小さいモデルは`</tool_call>`を落としてJSON直後にEOSを出すことがある(`qwen3_0_6b` w4a16 で観測。gemma4 も自身のマーカーで同じことをする)。**回収は可能**だが — 生成は終わっており JSON も完全 — **自分の呼び出しを閉じないモデルには、開きマーカーを化けさせるのと同種の欠陥がある**。既定で修復すると、回収の余地が無い `/v1/completions` に比べてこのエンドポイントでだけバンドルの成績が良く見えることになる。`max_tokens`でJSONの途中で切れた場合は、どちらの設定でも`content`に残る(引数を捏造しないため)。
- **マーカーが化けた・欠落した呼び出しも、その`name`がこのリクエストで宣言されたツール名なら回収する**(`TOOL_CALL_RECOVERY`、**既定OFF** — 計測対象のバンドルの欠陥を隠すものであり、しかもこのエンドポイントにしか効かず `/v1/completions` には効かないため)。SA8255Pのモデル2つがこれを必要とする。`qwen3_4b_instruct_2507`のw4a16は`<tool_call>`トークンの代わりにキリル文字(`ФРАГМЕНТ`、`Флагорное`など、**リクエストごとに違う文字列**)を出し、`temperature: 0`・20プロンプトの実測で呼び出しの**約半数**を失う。`qwen3_0_6b`はタグ自体を出さずthinkブロックの後に裸のJSONを置き、約4分の1を失う。どちらも呼び出しの中身は正しいので、この機能が無ければ、クライアントのコードが`message.tool_calls`を読んでいるのに`finish_reason: "stop"`のプレーンテキストが返る。`qwen3_1_7b`は喪失0%でこの機能を必要としない。
- **Hermes のマーカー復元**は既定で無効です。有効時は、タグなしの JSON オブジェクトに正しい引数と `tools[].function.name` または `tools[].name` で宣言した関数名があれば復元します。配列の要素は `content` に残します。途中で切れた配列も対象です。本文中のオブジェクトを引用符で囲んでも、例示とはみなしません。単独行の呼び出しの直前・直後が同じ一語だけの行であれば、両方の行を壊れたマーカーとみなして除去します。対象は32文字以下で、JSON ではなく、制御タグも含まない語に限ります。本文でも同じ語を前後に置くと除去されることがあります。
- **Hermes と Qwen3.5 の思考区間**は `content` に残します。`<think>` から最初の `</think>` までが思考区間で、閉じなければ応答の末尾まで続きます。入れ子にはなりません。思考区間内の呼び出しは復元が有効でも例示として扱い、区間の後の呼び出しは `tool_calls` に入れます。本文や思考の中のタグは、引用符、コード、JSON の中にあってもタグとして扱います。そのため、モデルが思考の中で `</think>` を引用すると、その後の呼び出しは `tool_calls` に入ります。タグを文字列として扱うのは呼び出しの引数の中だけです。Hermes では JSON 文字列、Qwen3.5 では完結した引数の値が該当します。
- **Qwen3.5 の会話履歴**で `reasoning_content` が省略された場合も、同じ規則で応答の先頭にある思考区間を識別します。思考の中に文字列としての `</think>` が入り得る場合は、思考を `reasoning_content` で渡してください。開始タグのない `</think>` は JSON などの回答の一部として次のターンでも保持します。
- **ツール定義**で同じ関数名を使う場合、内容が同一なら1件にまとめます。`type: "function"` の省略も許可します。定義の順番で引数の型が変わることを防ぐため、同名で異なる定義は推論前に HTTP 400 を返します。1つの呼び出しの中で `id` や `function` などの JSON フィールドが異なる値で重複した場合も HTTP 400 です。
- **呼び出し ID**（`tool_calls[].id`）は省略できます。指定する場合は空白以外の文字を含む文字列にします。対応する `tool_call_id` を持つ `tool` メッセージより前に同じ ID を使うと HTTP 400 を返します。結果を受け取った後は再利用できます。
- **ツール呼び出しの履歴**では、`tool_calls[].function.arguments` にオブジェクトまたはその JSON 文字列を指定します。異なる値の重複や非有限数があれば、配列内のものも含め、推論前に HTTP 400（`error.param` は `messages`）を返します。同じ値の重複は1つにまとめます。省略、`null`、空白のみの文字列、空文字列は引数なしとして扱います。JSON として解析できない文字列をそのまま履歴に残せるのは Hermes だけです。
- ChatML と Llama 3 では、履歴中の assistant の呼び出しを `<tool_call>` ブロックに変換します。`role: "tool"` の結果には ChatML では `<tool_response>` ブロック、Llama 3 では `ipython` ターンを使います。Gemma 4 では呼び出しを `<\|tool_call>call:NAME{...}<tool_call\|>`、結果を `<\|tool_response>response:NAME{...}<tool_response\|>` を含む user ターンに変換します。関数名には tool メッセージの `name`、または `tool_call_id` に対応する呼び出しの関数名を使います。関数名を特定できない場合や、明示した名前が空白のみ、または ID に対応する関数名と異なる場合は HTTP 400 を返します。
- **llama2 と Gemma 2/3 のスロットは、ツールの履歴を `400` で断ります。** これらのチャットテンプレートにはツール呼び出しにもツール結果にも形がありません。以前は llama2 がツール結果を丸ごと捨て、両方とも呼び出しを捨てていたので、モデルは欠けた往復を見ていました。llama2 のスロットは、`system`・`user`・`assistant` 以外のロールも、捨てずに断ります。
- **Hermes の引数**では、JSON 文字列に `<tool_call>` や `</tool_call>` を含められます。通常応答とストリーミングのどちらでも、文字列をそのまま保持します。
- **`tools` を付けたストリーミング**では、3つの方言とも本文を生成と同時に配信します。保留するのは、タグや呼び出しの可能性がある部分だけです。不正な呼び出しは終わりが確定した時点で本文として送り、後続の独立した呼び出しも読み取ります。生成に成功すると完全な呼び出しを生成順に `delta.tool_calls` で送り、`finish_reason: "tool_calls"` で終わります。通常応答の本文と呼び出しも同じ内容ですが、本文の先頭と末尾の空白は除きます。
- **`TOOL_CALL_RECOVERY` が有効なストリーミング**では、Hermes は先頭の本文を順に配信し、呼び出し候補、JSON オブジェクト、配列のいずれかが最初に現れた位置から後の出力を生成完了まで保持します。これにより、タグ付きの呼び出しと復元した呼び出しが混在しても順序を保ちます。壊れたマーカーの可能性がある32文字以下の行も、次の行で判別できるまで保留します。
- **Qwen3.5（`qwen3_xml`）** は宣言された型に従って XML の引数を読み取ります。`tools[].function.parameters` と、フラット形式の `tools[].parameters` の両方で型を指定できます。`["integer", "null"]` の場合、`42` は数値、`null` または `None` は JSON の null になります。文字列も許可されている場合は、許可された null を判別した後、`007` などの文字列をそのまま残します。型指定がなければ `{` または `[` で始まる値だけを JSON として読みます。
- Qwen3.5 は引数直下の `type` を優先します。`anyOf` と `oneOf` の片方があり、取り得る各候補に型が明示されていれば、それらを型の判定に使います。例えば `{"anyOf":[{"type":"string"},{"type":"null"}]}` では `[draft] Title` も `[1]` も文字列です。制約のない候補や型指定のない参照を含む場合は型指定なしとして扱います。スキーマ全体に対するモデル出力の検証は行いません。
- XML が未完、同じ引数に異なる値がある、内部の JSON が不正、非有限数を含む、指定の型で値を読み取れないといった場合は、該当する呼び出し全体を `content` に残します。型名は JSON Schema の標準に従い、例えば `number` では `0.5`、`integer` では `3` と書きます。型が `float` だけの場合、`number` に対する `.5`、`integer` に対する `3.0` では呼び出しが本文に残ります。閉じタグの後に独立した呼び出しが続けば、その呼び出しは読み取ります。未完の引数内に現れた開始タグは本文に残します。同じ引数に同一の文字列が繰り返された場合は1回だけ受理します。ストリーミングでも同様です。連続する `role: "tool"` の結果は1つの user ターンにまとめます。

```bash
curl $base_url/v1/chat/completions -H "Content-Type: application/json" -d '{
  "messages": [{"role": "user", "content": "東京の天気は?"}],
  "tools": [{"type": "function", "function": {
    "name": "get_weather",
    "description": "指定した都市の現在の天気を取得",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                   "required": ["city"]}}}]
}'
```

Function callingはQwen3系(chatml)モデルで最もよく機能します。llama3系・llama2系には固有の方言を実装していないため、同じHermesブロックをベストエフォートで注入します。整形式の呼び出しを実際に出力するかどうかはモデル側の性質であり、サーバは保証しません — そしてその差は大きく、実測した `gemma4-e2b` バンドルは自身の方言こそ正しく話すものの、呼ぶ関数を頻繁に間違えます([examples/bfcl](../examples/bfcl/README.ja.md#gemma4) 参照)。

## サーバの状態と制御

### GET /v1/server/status

非ブロッキングな現在状態の取得。`bench_ttft.py` 等が最上位の `phase`/`detail` を参照する前提のため、これらは**プライマリスロット(`slots[0]`)の値**を維持したまま返します。加えて `slots` に全スロットの内訳が入ります。

```json
{
  "phase": "idle",
  "detail": "",
  "active_model": "tool-model",
  "active_lora": "",
  "context_occupancy": 128,
  "slots": [
    {"name": "tool_call", "device_id": 0, "active_model": "tool-model", "active_lora": "",
     "loaded": true, "phase": "idle", "detail": "", "context_occupancy": 128,
     "grammar": {"per_request": true, "reason": null, "bundle": null}},
    {"name": "chat", "device_id": 1, "active_model": "general", "active_lora": "finetune-v2",
     "loaded": true, "phase": "idle", "detail": "", "context_occupancy": 0,
     "grammar": {"per_request": false, "reason": "this libGenie has no GenieDialog_setGrammar (QAIRT 2.51.0 or later is required)", "bundle": null}}
  ],
  "vlm_slots": [
    {"name": "vision", "device_id": 1, "active_model": "qwen3-vl", "spec": "qwen3_vl",
     "layout": "metadata.json genie.pipeline"}
  ]
}
```

- 各スロットの `context_occupancy` は、そのスロットのロックが即時取得できた場合のみ `GenieDialog_getValue(GENIE_DIALOG_PARAM_CONTEXT_OCCUPANCY)` で取得(取得できなければ `null`)。推論中でも本エンドポイント自体はブロックしません。
- **`loaded` は「モデルが載っていないスロット」と「単に待機中のスロット」を区別する手段です。** `/v1/models/switch` が旧モデルを解放した後に新モデルのロードに失敗すると、そのスロットは `"loaded": false` のまま残り、以後そのスロットに触る全エンドポイントが、次の切り替えが成功するまで `503` を返します。
- `grammar` は、スロットが[リクエスト単位の grammar](#構造化出力response_formatstructured_outputs)を受け付けるか(`per_request`)、受け付けない理由(`reason`。受け付けるなら `null`)、バンドル自身の grammar の種類(`bundle`: `"json-schema"`・`"regex"`・`"ebnf"`・`null`)を示します。スロットのモデルのロード時に決まります。
- `vlm_slots` は常に存在し、VLMスロットが無ければ空配列です。VLMスロットは `phase` と `context_occupancy` を持ちません(composable pipeline がどちらも公開していないため)。`spec` はVLMファミリー(`vlm_specs.FAMILIES`)で、`VLM_SLOTS[].spec` を指定しなければ自動判定されます。`layout` はそのノード設定・接続・静的テンソルをどこから読んだか(genie-appスクリプト、`metadata.json`、レガシーの固定ファイル名、または明示的な`VLM_SLOTS[]`の上書き)— [バンドルレイアウトの自動読み取り](./MANUAL.ja.md#バンドルレイアウトの自動読み取り)参照。

### GET /v1/server/idle

対象スロットのロックが解放されるまでブロックします(既定120秒でタイムアウト・`503`)。ベンチマークのフェーズ間同期に使用。`?slot=<名前>` で対象を選択(省略時はプライマリスロット)。

```bash
curl $base_url/v1/server/idle
curl "$base_url/v1/server/idle?slot=chat"
```

### GET /v1/server/performance_policy

現在の `Genie_PerformancePolicy_t` を取得(`?slot=` か `?model=` でスロット選択、`/v1/lora/current` 同様の非ブロッキング試行)。

```json
{"slot": "chat", "policy": "balanced", "raw_value": 40, "live": true}
```

この値は**SDKに最後に伝えた内容**であって、ハードウェアの状態ではありません(ゲッターはデバイスに問い合わせず、保存済みのコピーを返します)。往復が成功しても「値が受理された」以上の意味はありません。判断の前に [パフォーマンスポリシー](./MANUAL.ja.md#パフォーマンスポリシー) を読んでください。

### POST /v1/server/performance_policy

パフォーマンスポリシーを設定します。`slot` か `model` でスロットを選択。ベンチマーク実行前に `burst` に固定し、終了後に元へ戻す運用を想定しています。

**実際に性能が変わるかはターゲット依存で、少なくとも1つのターゲットでは全く変わりません** — [パフォーマンスポリシー](./MANUAL.ja.md#パフォーマンスポリシー) を参照してください。

```bash
curl -X POST $base_url/v1/server/performance_policy \
  -H "Content-Type: application/json" \
  -d '{"policy": "burst"}'
```

`policy` に指定できる値:

| 値 | `Genie_PerformancePolicy_t` |
|---|---|
| `burst` | `GENIE_PERFORMANCE_BURST` (10) |
| `sustained_high_performance` | 20 |
| `high_performance` | 30 |
| `balanced` | 40 |
| `low_balanced` | 50 |
| `high_power_saver` | 60 |
| `power_saver` | 70 |
| `low_power_saver` | 80 |
| `extreme_power_saver` | 90 |

### GET /v1/server/prompt_logprobs

`{"enabled": bool, "max_tokens": int}` を返します — プロンプトスコアリングが現在有効かどうか。

### POST /v1/server/prompt_logprobs

Body: `{"enabled": true|false}`。lm_evalのloglikelihood計測の前に有効化し、終わったら無効化してください([Logprobs](./MANUAL.ja.md#logprobs)参照)。

### GET /v1/server/profile

そのスロットの直近クエリについてSDK自身が計測したKPI(`time-to-first-token`、
`prompt-processing-rate`、`token-generation-rate` とその根拠となるトークン数)。
`?slot=<名前>` でテキストスロットを選択(省略時はプライマリスロット)。
順番待ちとロック取得で合計1秒を超えた場合やモデルが未ロードの場合は `503` を返す。
開始済みの SDK の読み出しには1秒以上かかることもある。SDK のプロファイルが
不正な JSON なら `500` を返す。モデルを再ロードすると新しいプロファイルで計測を始める。
prefix の warmup で query を実行すると計測値も更新されるため、生成の計測値はその前に取得する。

env_config.json の `GENIE_PROFILE: true` が必要。無効時は `409` を返す
(プロファイラは dialog 生成時にバインドされるため実行時に有効化できない)。
**意図的にOpenAI APIの外**に置いており、プロファイリングの有無で chat/completions の
レスポンス形状は変わらない。詳細と実測値は
[プロファイリング](./MANUAL.ja.md#プロファイリングsdk側のkpi)を参照。

```json
{"slot": "chat", "model": "...",
 "summary": {"ttft_ms": 184.6, "prefill_tokens_per_s": 135.4,
             "decode_tokens_per_s": 11.01, "prompt_tokens": 25,
             "generated_tokens": 32, "generation_ms": 2815.6},
 "host_measured": {},
 "profile": {"header": {}, "components": []}}
```

`host_measured` は選択したスロットの prefix cache の復元時間 `restore_state_ms` と
保存時間 `save_state_ms` を返す。サーバが各呼び出しを個別に計測するため、両者の
直近値が別のリクエストに由来することもある。実行済みの操作のキーだけが入り、
モデルの再ロードや LoRA の変更で両方のキーが消える。
詳細は[コストと損益分岐](./MANUAL.ja.md#コストと損益分岐)。

## Prefix KVキャッシュ

### GET /v1/prefix/cache

保存済みの prefix KV キャッシュを一覧表示します。`namespace` は保存時のスロット、バンドル、ランタイムの版、LoRA の状態を表す文字列です。内部形式に依存せず、文字列全体で比較してください。`reachable` はその namespace を持つスロットがあるかを示します。namespace の記録がないか読めないときは、どちらも `null` です。`reachable` と `sdk` はディスク走査前に読み取ったスロット設定を使います。モデルを切り替えた後は一覧を再取得してください。

```json
{"entries": [{"key": "...", "path": "...", "kind": "file", "size_bytes": 12345, "mtime": 1700000000,
              "namespace": "[\"chat\",\"qwen3-4b\",\"37ac98231174fa05ba27523da511ad751eb437440a0edec1bd151c3e73b41a8b\",\"\",{}]", "reachable": true}],
 "sdk": [{"slot": "chat", "prefix_boundary": "<|im_end|>\n", "max_entries": 8}]}
```

`entries` はホストがディスクに保存したエントリです。`sdk` は SDK キャッシュが有効なスロットと設定値を示します。SDK 内のエントリ一覧やヒット数は取得できません。同じスロットが両方に現れることがあります。[参照順](./MANUAL.ja.md#prefix-kvキャッシュ)を参照してください。

### DELETE /v1/prefix/cache?scope=unreachable|all

モデルや LoRA の変更後も GB 単位のスナップショットがディスクに残ることがあります。`scope=unreachable` は、記録された namespace が現在のどのスロットにも一致しないエントリを削除します。namespace の記録が無いエントリは残し、`kept_unknown` に並べます。`scope=all` は全部を削除します。`scope` が無いか、それ以外の値なら `400` なので、素の `DELETE` でキャッシュを誤って空にすることはありません。namespace は呼んだ時点のものを読むので、ちょうど切り替え中のモデルのエントリは届かないものとして扱われます。

表示名でモデルを識別していた版から更新したら、再度 warmup してください。旧 namespace が記録されたエントリは `scope=unreachable` で整理できます。記録のないものは個別に確認し、不要ならキー指定で削除してください。warmup が保存中、またはリクエストが復元中のエントリは残し、`kept_in_use` に並べます。書き込み途中で消すと、書きかけのエントリが残るためです。エントリが(手で消されるなどして)無くなった namespace の記録も、あわせて削除します。

```json
{"deleted": ["..."], "freed_bytes": 123456789, "kept_unknown": [], "kept_in_use": [],
 "sdk_flushed": ["chat"]}
```

`scope=all` は、SDK の prefix キャッシュを使う全スロットのキャッシュも掃き出し(`GenieDialog_flushPrefixCache`、QAIRT 2.52 以降)、そのスロットを `sdk_flushed` に並べます。`INFERENCE_TIMEOUT` より長く使用中のスロットは飛ばしてログに出します。`scope=unreachable` は SDK のキャッシュに触れません。

保存済みのホスト側エントリに容量上限や自動削除はありません。削除するには明示的に DELETE を呼びます。TTFT の計測時には SDK キャッシュの設定も確認してください。

### DELETE /v1/prefix/cache/{key}

指定キーのキャッシュを削除。存在しなければ `404`、`key` が 16 桁の小文字の hex(`warmup` が返す形)でなければ `400`。
指定キーの保存・復元中は削除せずに `409` を返します。処理が終わってから再試行してください。

### POST /v1/prefix/warmup

指定したシステムプロンプトの KV を**ホスト側のディスク**に保存します。`slot` または `model` でテキストスロットを選びます。SDK キャッシュが有効でもホスト側の保存に対応するスロットなら使えます。

```bash
curl -X POST $base_url/v1/prefix/warmup \
  -H "Content-Type: application/json" \
  -d '{"system_prompt": "あなたは親切なアシスタントです。"}'
```

- `system_prompt` は必須で、空でない文字列を指定します。不正な値はキャッシュの検索や推論を始める前に HTTP 400 で拒否します。
- 選択されたスロットのアクティブなモデル/テンプレートに対してウォームアップします。
- テンプレートがllama2/mistral(分割不可)の場合は `422`。
- 保存が成功すると `cached` を返します。`already_cached` はエントリが存在するという意味です。復元できるかどうかは検査しません。
- prefill の中断や切り詰め、保存失敗の場合は `500` を返し、新しいエントリは残しません。同じスロットで同じキーの warmup が重なると、最初に保存できたエントリを再利用します。
- ウォームアップに `WARMUP_JOIN_TIMEOUT`(既定600秒)以上かかる場合、`202` を返してバックグラウンド続行(`/v1/prefix/cache` でポーリング)。他スロットはブロックされません。

> [!NOTE]
> **実機で確認済み**(LoRAアダプタを持つバンドル)。適用すると生成が変わり
> SDKから読み戻せること、強度を変えるとさらに変わること、解放すると戻ること、
> 未知のアダプタ名は `GenieDialog_applyLora failed: -1` で失敗することを確認しました。
>
> LoRAを使う前に知っておく価値のある点が2つあります。ひとつは、バンドルが
> **実質恒等のアダプタ**を同梱していることがある点(選んでも何も起きないように
> 見えるのは、実際に何も起きていないため)。**別のアダプタとではなく、解放した状態と
> 比較してください**。もうひとつは、素の **2.49.x / 2.50.x** ライブラリでは
> **`dialog.type` が `ssd-q1` のバンドルで LoRA が一切使えない**点です —
> SDK がアダプタ切替後のリセットを要求し、そのリセットがこの種のダイアログを
> 壊すためです。パッチ版、あるいは 2.48.40.260702 ではどちらも起きません。
> 2.51.0.260929 ではソース上で直っています(実機では未確認):
> [D5](./QAIRT_VERSIONS.ja.md#d5--リセットが投機デコードのダイアログを壊す)。

> [!IMPORTANT]
> `enable_thinking: false` はQwen3の `/no_think` をシステムターンに追記するため、
> **別のキー**でキャッシュされます。**実際に送る形と同じもの**を温めてください —
> このエンドポイントにも同じ `"enable_thinking": false` を渡します。素のプロンプトを
> 温めてからフラグ付きで送ると、**永久に静かなMISS**になります(リクエスト自体は成功するので
> 気付きにくい)。4B・システムプロンプト234トークンでの実測: MISS 361ms に対し HIT 184ms。

## スロットの選び方

推論、prefix の warmup、LoRA 操作、性能ポリシーには次の規則が適用されます。
POST では JSON ボディ、GET ではクエリに指定します。`slot` と `model` は指定する場合どちらも文字列です。

1. **明示した `slot` を優先します。** テキスト用、または画像・動画の場合は VLM 用の
   スロット名を指定します。存在しない名前なら `404` を返します。
2. **省略時は `model` をロード済みのモデル ID と照合します。** ID が重複すると設定順で
   最後に一致したスロットが選ばれます。両者を使い分けるには `"slot": "chat"` や
   `"slot": "tool_call"` のように名前を指定してください。
3. **一致する ID がないときは**テキストなら先頭のテキストスロット、画像・動画なら先頭の
   VLM スロットを使います。`lm_eval` などが固定のモデル名を送るためです。未知の名前ごとに
   1 回警告します。`genie-local`、空文字列、画像要求に指定されたロード済みの
   テキストモデル名は警告の対象外です。

以下の API はスロット名だけで対象を選びます。

| エンドポイント | 指定方法 | 省略時 |
|---|---|---|
| GET `/v1/server/idle`、`/v1/server/profile` | `?slot=` | 先頭のテキストスロット |
| GET `/ready`、`/v1/ready` | `?slot=` | 全スロット |
| POST `/v1/models/switch` | ボディの `slot` | 先頭のテキストスロット |

表の GET では `?model=` を無視します。モデル切替のボディに `model` が含まれる場合は、
`slot` の有無にかかわらず `400` を返します。

## モデルとLoRA

### POST /v1/models/switch

**1つのハードウェアスロット**にロードされているモデルをホットスワップします。

```bash
curl -X POST $base_url/v1/models/switch \
  -H "Content-Type: application/json" \
  -d '{"slot": "chat", "model_dir": "llama3-8b-htp"}'
```

- `slot` には `TEXT_SLOTS[].name` で設定した空でないスロット名を指定します。先頭のテキストスロットで名前の設定を省略すると `slot0` になります。切替要求で `slot` を省略すると先頭のテキストスロットが対象です。
- `model_dir`: 相対パスなら `MODELS_BASE_DIR`(未設定時はサーバの作業ディレクトリ)基準で解決し、絶対パスならそのまま使います。これは起動時の `TEXT_SLOTS`/`VLM_SLOTS` の `model_root` と同一のルールなので、同じディレクトリ名は両方で同じモデルを指します。 **許可リストも認証もありません** — このエンドポイントは、サーバプロセスが読めるあらゆるパスを開きます(意図的な設計です。[モデルパスの解決ルール](./MANUAL.ja.md#モデルパスの解決ルール)参照)。
- `config_file`: `model_dir` 内のダイアログ設定ファイル名。既定はそのスロット自身の設定(`TEXT_SLOTS[].config_file`、さらにその既定は `genie_config.json`)。**切り替え先のバンドルが別の名前を使っている場合に指定します。** 指定した名前はそのままスロットに残ります。
- `unload_first`(bool、既定`true`): 下記参照。
- 既定(`"unload_first": true`)では、**新モデルをロードする前に**そのスロットの旧 `GenieDialog` ハンドルを解放します。新モデルはHTPデバイスを独占した状態でロードされるため、**この順序が確実に切り替わります**。代償として、その後のロードが失敗した場合、そのスロットは**モデルが一切ロードされていない状態**になります(`GenieDialog_query`等の呼び出しは`503`を返します — [制約事項](./MANUAL.ja.md#制約事項)参照)。次のswitchが成功するまでこの状態が続きます。
- `"unload_first": false` では**先に新モデルをロードし**、成功してから旧ハンドルを解放します。ロードに失敗してもそのスロットは旧モデルのまま稼働を続けるという利点がありますが、HTPデバイス上に**新旧両モデル分**(小さい方のワーキングセットの約2倍)の空きが同時に必要で、**SA8255Pボードではこの同時常駐が当てにならないことが実測で分かっています**: 36回のスワップを測った結果、**成否はどのモデルの組み合わせかでは決まりませんでした** — 同じ組み合わせが、あるときは6回中6回成功し、別のときは8回中8回失敗し、6回の連続実行の途中で失敗から成功に転じたこともあります。決めているのはホストからは観測できないデバイス側の状態です。またデバイス自体が健全でも、2つのモデルを同時に保持する余地がそもそも無い場合、SDKレベルのバッファ登録エラー(例: `memRegister ERROR(8003)`)で失敗することがあります。
- **`false` を使うのは、デバイスのメモリに十分な余裕があり、かつ実際に運用で行うスワップの組み合わせを、コールドスタートからの反復も含めて十分にテストした場合だけにしてください。** そこで安定しないなら、既定のまま「一時的にスロットが空になる」方を扱う設計にしてください。
- 新モデルは**同じスロットの`device_id`を引き継ぎます**(スロットのハードウェア割り当ては、モデルの入れ替えでは変わりません)。
- **対象スロット自身のロックのみ**を取得するため、進行中の推論完了を待ってから切り替わります(既定タイムアウト600秒)が、**他スロットの推論はブロックしません**。
- ロード時に[ホスト側キャッシュの namespace](./MANUAL.ja.md#prefix-kvキャッシュ) を再計算します。同じモデル名だけではエントリを特定できません。namespace と prefix が一致すれば切り替え後も再利用できます。
- 成功時、そのスロットの適用中LoRAは自動的にリセットされます(`active_lora_adapter = ""`)。

レスポンス:

```json
{"status": "switched", "slot": "chat", "model": "llama3-8b-htp", "template": "llama3"}
```

必須項目は `model_dir` です。`model` を含む場合や `slot`、`model_dir`、`config_file` に
空文字列や文字列以外を指定した場合は `400`、対象スロットや設定ファイルが存在しない場合は
`404` を返します。どちらも元のモデルを維持します。ロック待ちのタイムアウトは `503`、
ロード失敗は `500` です。`unload_first: true` でロードに失敗するとスロットが空になることがあります。

### POST /v1/lora/apply

LoRAアダプタを適用します。適用後、自動的に `GenieDialog_reset` されます。`slot` でスロットを、`model` ではロード中のモデル名で選択します([スロットの選び方](#スロットの選び方)を参照)。

```bash
curl -X POST $base_url/v1/lora/apply \
  -H "Content-Type: application/json" \
  -d '{"model": "genie-local", "engine": "primary", "lora_adapter_name": "my-lora"}'
```

- `engine` は対象のエンジンロール名(`genie_config.json` のエンジン設定名。単一エンジン構成では通常 `"primary"`)。既定 `"primary"`。
- 適用結果はSDKから読み戻して(`GenieDialog_getValue`)レスポンスに含めます。
- **適用のたびに [`/v1/lora/strength`](#post-v1lorastrength) を送ってください**。既定の強さ 1 でも必要です。SDK は、アダプタを強さ 0 か直前のアダプタの強さで
  適用し、成功を返します([D12](./QAIRT_VERSIONS.ja.md#d12--lora-アダプタを適用しても強さが反映されない))。

### POST /v1/lora/strength

LoRAのalpha強度を変更します(適用後 `GenieDialog_reset`)。`slot` でスロットを、`model` ではロード中のモデル名で選択します([スロットの選び方](#スロットの選び方)を参照)。

`tensor_name` は、モデルの `genie_config.json` がそのエンジンに宣言している alpha でなければなりません。アダプタの `alphas`、`alphas` を持たないアダプタについては lora ブロックの `alpha-tensor-name`、CB multi-LoRA の `adapter-order` の名前です。それ以外は、宣言されている名前を示して `400` を返します — SDK 自身は、持っていない名前にも成功を返し、何も変えません。`alpha` は有限の数値でなければなりません。アダプタを適用する前に alpha を設定するのは可能ですが、SDK はアダプタの適用時にその値を書き込みません。適用した後にもう一度設定してください([D12](./QAIRT_VERSIONS.ja.md#d12--lora-アダプタを適用しても強さが反映されない))。

```bash
curl -X POST $base_url/v1/lora/strength \
  -H "Content-Type: application/json" \
  -d '{"engine": "primary", "tensor_name": "lora_alpha_0", "alpha": 0.8}'
```

### POST /v1/lora/release

LoRAアダプタのメモリを解放します(適用後 `GenieDialog_reset`)。再適用時はディスクから再ロードされるため低速になります。`slot` でスロットを、`model` ではロード中のモデル名で選択します([スロットの選び方](#スロットの選び方)を参照)。

```bash
curl -X POST $base_url/v1/lora/release \
  -H "Content-Type: application/json" \
  -d '{"engine": "primary", "lora_adapter_name": "my-lora"}'
```

### GET /v1/lora/current

現在適用中のLoRAアダプタ名を、SDKから読み戻して返します(`""` はベースモデル)。スロットの選択は [スロットの選び方](#スロットの選び方) と同じく `?slot=` が優先で、`?model=` がフォールバックです。対象スロットのロックを1秒だけ試行し、取得できなければキャッシュ済みの値を `"live": false` で返します(推論をブロックしないため)。

```json
{"slot": "chat", "lora_adapter_name": "my-lora", "live": true}
```

## エラー形式

パラメータ検証・存在しないスロット・SDK失敗・不正なJSONボディ・内部の`HTTPException`・サーバが想定していない例外まで、**全ての**エラーがOpenAIのエラーエンベロープで返るため、OpenAI SDK / lm_eval / LiteLLMは常に失敗をパースできます:

```json
{"error": {"message": "...", "type": "invalid_request_error", "param": "model_dir", "code": null}}
```

主なステータスコード:

| コード | 意味 |
|---|---|
| `400` | リクエストパラメータ不正(必須フィールド欠落、`n>1` 等)、またはスロットが適用できない grammar・SDK がコンパイルできない grammar(前者は `error.code: "grammar_not_supported"`) |
| `404` | 存在しないリソース(prefixキャッシュキー、モデルディレクトリ、存在しないスロット名) |
| `409` | 要求の準備中や待機中にモデルや LoRA が変わった、またはキー指定の削除が保存・復元と競合した。処理終了後に再試行する。送信開始後のストリームでは `error` イベントで通知する。 |
| `413` | リクエストの本文が `MAX_REQUEST_BODY_MB` を超えた |
| `415` | リクエストの本文が `Content-Type: application/json` で送られていない |
| `422` | 意味的に処理不能(llama2テンプレートでのprefix warmup要求など) |
| `500` | SDK呼び出し失敗、モデルロード失敗、またはサーバが想定していない例外。最後のものはバグで、メッセージには例外の型名と `err-1a2b3c4d` のようなエラー ID だけが入り、traceback はその ID でサーバのログに残る |
| `503` | 対象スロットのロック取得タイムアウト(そのスロットがビジー) |
| `504` | 推論タイムアウト |

推論の失敗や SDK の予期しない中断が起きると、非ストリーミングでは生成済みのテキストがあっても
`500` を返します。ダイアログのリセットやホスト側の prefix 復元に失敗した場合は推論を開始しません。
入力の復号前に検出できた不正なトークン ID には `400` を返します。プロンプト採点中、先頭を含む
トークン ID が実際の logits の範囲外の場合や、記録した ID が指定と異なる場合は `500` を返します。

1 トークンだけの echo で `max_tokens: 0` の場合は logits を取得せず、対数確率に `null` を返します。
入力 ID の検査には設定上の語彙数と tokenizer の ID 検索を使います。どちらも利用できない場合、
この応答からはモデルがその ID を受け付けるかどうかを確認できません。

SSE 開始後に失敗すると、`data: {"error": {...}}`、`data: [DONE]` の順に送って終了します。
受信済みのテキストは破棄してください。保留中のツール呼び出し、終了理由、使用量は送信しません。

