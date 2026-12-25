# open-genie-server に対して lm_eval を実行する

*[English](./README.md) | 日本語*

`lm_eval` の `local-completions` バックエンドは `/v1/completions` を叩きます。
多肢選択タスク(hellaswag、arc、mmlu 等)は各選択肢を `echo` + `logprobs` の
リクエストでスコアリングし(=サーバのプロンプトスコアリングモード)、
生成タスク(gsm8k 等)は通常の completions を使います。

| ファイル | 内容 |
|---|---|
| `run_lm_eval.sh` | プロンプト採点を有効にして `local-completions` を実行し、終了時に設定を戻す |
| `compare_runs.py` | HellaSwag の `--log_samples` ファイル2つを問題ごとに比較する |

## 1. lm_eval を入れる

この例では **lm_eval 0.4.13** を使います。Python 3 と curl があり、サーバへ HTTP で接続できる
ホストで `examples/lm_eval` に移動して実行します。`api` は再試行に必要なライブラリ、
`hf` は CPU での参照モデルの評価に必要なライブラリを含みます。

```bash
python3 -m venv /tmp/lmeval
/tmp/lmeval/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
/tmp/lmeval/bin/pip install "lm_eval[api,hf]==0.4.13"
```

## 2. 評価したいモデルをロードする

`BASE_URL` にサーバのアドレスをポート番号まで指定します。別ホストから使う場合は
ループバックアドレスを置き換えてください。ラッパーは `model=genie-local` で先頭の
テキストスロットを使います。最上位の `active_model` を確認し、そのモデルに合わせて
トークナイザを選びます。

```bash
BASE_URL=http://127.0.0.1:8080
TOKENIZER=Qwen/Qwen3-4B-Instruct-2507
curl -fsS "$BASE_URL/v1/server/status"
```

切替が必要な場合は、**サーバ上**のバンドルを `model_dir` に指定します。
次のコマンドは先頭のテキストスロットのモデルを入れ替えます。
`MODELS_BASE_DIR` が設定されている場合、相対パスはそこを基準に解決します。

```bash
curl -fsS "$BASE_URL/v1/models/switch" \
  -H 'Content-Type: application/json' \
  -d '{"model_dir": "qwen3_4b_instruct_2507-genie-w4a16-qualcomm_sa8775p"}'
```

## 3. 実行する

```bash
LM_EVAL=/tmp/lmeval/bin/lm_eval \
  ./run_lm_eval.sh "$BASE_URL" "$TOKENIZER" hellaswag 100
```

**トークナイザ引数はボードにロードされているモデルと同一のもの**を指定すること。
lm_eval はローカルでトークナイズしてリクエストのうちどこまでがコンテキストかを求め、
返ってきた logprobs をその境界で切ります。違うトークナイザだと**全スコアが黙ってずれます**。
`model=genie-local` はHFのリポジトリIDではないので、lm_eval は自動では決められません。

結果は `./lm_eval_out`（`OUT=` で変更可）に、`--log_samples` の問題ごとの詳細も併せて出ます。

採点設定は全スロットで共有されます。ラッパーは1つずつ実行し、評価中はモデルの切替を
避けてください。ラッパーは HTTP 応答と JSON の値を確認してから評価を始めます。
採点が無効だった場合は、評価の失敗時も含めて終了時に無効化を要求します。
復元に失敗するとエラーで終了するので、次の評価前に `GET /v1/server/prompt_logprobs` を確認してください。

テキストの生成途中で推論に失敗した場合や、採点対象のトークンが指定と異なる場合は HTTP 500 が返ります。
ラッパーの `max_retries=2` では lm_eval 0.4.13 は**初回を含めて2回**試行し、
両方とも失敗すると評価全体を停止します。再実行の前にサーバのログとトークナイザを確認してください。

### 生成タスクを直接実行する

ラッパーは送信先のパスを自動で補います。`lm_eval` を直接呼ぶ場合は
`base_url` に **POST 先の完全な URL** を指定します。以下の生成例ではプロンプト採点は不要です。
チャットでは `--apply_chat_template` を指定してメッセージをサーバに送ります。

```bash
/tmp/lmeval/bin/lm_eval --model local-completions \
  --model_args "model=genie-local,base_url=$BASE_URL/v1/completions,tokenizer_backend=huggingface,tokenizer=$TOKENIZER,tokenized_requests=False,max_gen_toks=512,num_concurrent=1" \
  --tasks gsm8k --batch_size 1 --limit 1

/tmp/lmeval/bin/lm_eval --model local-chat-completions \
  --model_args "model=genie-local,base_url=$BASE_URL/v1/chat/completions,tokenizer_backend=huggingface,tokenizer=$TOKENIZER,tokenized_requests=False,max_gen_toks=512,num_concurrent=1" \
  --tasks mmlu_abstract_algebra_generative --apply_chat_template --batch_size 1 --limit 1
```

## 遅いことを前提にすること

プロンプトスコアリングは**プロンプト全体を decode 速度で流します**(だから loglikelihood が
厳密になる)。さらにリクエストはスロット単位で直列化されます。SA8255P +
`qwen3_4b_instruct_2507`(w4a16)での実測:

| | |
|---|---|
| 1リクエスト | 約3.4秒(hellaswag程度のプロンプト長) |
| hellaswag `--limit 100` | 400リクエスト、約23分 |

Gemma 4 E2B の QAT のエクスポート(w4a16)はこれより速く、1リクエスト約2.2秒、hellaswag `--limit 100` で約15分です。

実質 `--limit` は必須です。hellaswag 全問は 40,168 リクエスト(約38時間)になります。
`num_concurrent=1` のままにしてください — スロットはどのみち1リクエストずつしか処理しないので、
並列度を上げてもキューが伸びるだけです。

## 量子化前のモデルとの比較

```bash
# 同じタスク・同じ --limit で、fp32 モデルをCPU実行
/tmp/lmeval/bin/lm_eval --model hf --tasks hellaswag --limit 100 --batch_size 4 \
    --device cpu --output_path ./lm_eval_hf --log_samples \
    --model_args pretrained=Qwen/Qwen3-4B-Instruct-2507,dtype=float32

/tmp/lmeval/bin/python compare_runs.py \
    ./lm_eval_out/genie-local/samples_hellaswag_*.jsonl \
    ./lm_eval_hf/Qwen__Qwen3-4B-Instruct-2507/samples_hellaswag_*.jsonl
```

`compare_runs.py` には各実行からファイルを1つずつ渡します。ワイルドカードに複数のファイルが
一致する場合はファイル名を明示してください。行の順序が違っても `doc_id` で照合します。
ID の重複や欠落、問題・選択肢順・正解ラベル・記録されたリクエスト引数の不一致があれば、
集計結果を表示する前に停止します。一致率は `acc_norm` と独立に、生の対数尤度が最大の
選択肢が一致した割合を示します。

### BOS を揃える

dialog の context に `bos-token` を持つバンドル(Gemma 4 のものはそう)では、SDK がすべてのクエリの
先頭にそのトークンを付けます。プロンプトスコアリングも同じです。サーバのトークナイザは BOS を付けないので、
返る logprobs はプロンプトの最初のトークンから始まり、lm_eval の切り出し位置と合います。
**ボード側で設定するものはありません。**

参照側もその BOS を見る必要がありますが、`--model hf` が付けるとは限りません。Gemma 4 の HF トークナイザは
既定で BOS を付けず、lm_eval(0.4.13)も強制しません。`add_bos_token=True` を渡してください:

```bash
--model_args pretrained=google/gemma-4-E2B-it,dtype=float32,add_bos_token=True
```

付けないと参照は BOS の無いテキストを採点し、**ボードが自分の fp32 モデルに勝っているように見えます** —
Gemma 4 E2B では、hellaswag の最初の問題の選択肢 4 つが 9〜52 nats 低く出ました。Qwen3 のトークナイザには
BOS トークンが無いので、参照に何もいりません。他のモデルでの判断: トークナイザに `bos_token_id` があるのに
`tokenizer("hello").input_ids` がそれで始まらないなら、このフラグを渡します。

### QAT のバンドルには参照が 2 つ要る

量子化を意識した学習(QAT)のチェックポイントから量子化したバンドルは、fp32 モデルではなく
そのチェックポイントから作られており、両者は生の loglikelihood で大きく離れることがあります。
Gemma 4 E2B、hellaswag `--limit 100`、どちらも CPU での実測:
`google/gemma-4-E2B-it-qat-mobile-transformers` は `google/gemma-4-E2B-it` より選択肢ごとに 20 nats 高く、
同じ選択肢を選んだのは 100 問中 88 問。その QAT チェックポイントから作った w4a16 のバンドル 2 本は
SA8255P 上でチェックポイントから 0.4 nats 以内(相関 0.998)でした。**元の fp32 だけと比べると、
その 20 nats がボードのせいに見えます。**

QAT チェックポイントを 2 つ目の参照として回してください。transformers が専用の量子化器で読み込みます
(5.17.0 で確認):

```bash
--model_args pretrained=google/gemma-4-E2B-it-qat-mobile-transformers,dtype=float32,add_bos_token=True
```

CPU では fp32 モデルより遅く、上の実行で約 12 分(fp32 は約 4 分)かかります。量子化された層を Python で展開するためです。

## 結果の読み方

- **ボードのスコアを公開されている fp32 のリーダーボード値と直接比較しない。**
  比較対象は「同じモデル・同じタスク・同じ `--limit` の自分の fp32 実行」です。
- **`acc_norm` より `acc` を優先する。** 長さ正規化は短い continuation で
  per-token の差を増幅します。
- `--limit 100` なら標準誤差は概ね ±0.05 なので、**10ポイント未満の差は何の証拠にもなりません**。

スコアリングモードのゲート・コスト・数値の検証状況は
[docs/MANUAL.ja.md](../../docs/MANUAL.ja.md#logprobs) を参照してください。
