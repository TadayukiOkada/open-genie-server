# ホスト側統合テスト

*[English](./README.md) | 日本語*

**ホストPC**から、実機で稼働中のopen-genie-serverに対してREST API経由で全機能領域を検査し、Markdown + JSONのレポートを書き出します。実行途中でサーバが落ちた場合は、どのテスト中に停止したか・実行中だったリクエスト・最後に成功したテストをレポートに記録し、残りのテストはABORTED扱いになります。

## 準備

ホストPC側:

```bash
pip install requests
cp test_config.sample.json test_config.json   # パスやトグルを編集
```

実機側: [examples/config/](../../examples/config/) のサンプル(または自前の`env_config.json`)でopen-genie-serverを起動しておきます。

## 実行

```bash
python3 run_integration_tests.py --config test_config.json
# configを編集せずに接続先だけ上書き:
python3 run_integration_tests.py --config test_config.json --base-url http://192.168.1.2:8080

python3 run_integration_tests.py --list          # テストID一覧
python3 run_integration_tests.py --only C01,L03  # 一部だけ実行
```

レポートは `./reports/integration_report_<timestamp>.{md,json}` に出力されます。終了コード: 0=全PASS、1=FAILまたはサーバ停止あり、2=開始時点でサーバに到達不能。

## カバー範囲

| ID | 領域 |
|---|---|
| S01-S04 | health、モデル一覧(`/v1`なしエイリアス含む)、スロット別ステータス、idle待ち |
| C01-C07 | completions: 同期/echo/バッチ/ストリーミング/stopシーケンス/greedy再現性/`finish_reason` |
| CH01-CH05 | chat: 同期/ストリーミング+usage/`enable_thinking=false`/prefix KVキャッシュのwarmup+HIT/function calling往復 |
| CH06, CH07 | SDK の prefix キャッシュ(`PREFIX_CACHE_BACKEND: "sdk"`): ミスとヒットが返ること、スライディングウィンドウより長いリクエストで答えが正しくスロットが使えるままであること(D10) — **それを使うスロットが無ければSKIP**、下記参照 |
| D01 | ストリーミング中にクライアントが切断したら生成を中断する(放置して完走させない) |
| E01 | OpenAIエラーエンベロープ: 不正JSON、`n>1`、`stream`+`logprobs`、存在しないスロット |
| L01-L03 | logprobs(chat + completions)とプロンプトスコアリング(lm_eval loglikelihood形状。無効時→400のゲート確認込み) |
| P01, P02 | パフォーマンスポリシー: 1往復と、`Genie_PerformancePolicy_t` 全9値の往復 + 未知の名前が拒否されること。ポリシーが実際に効くかは `measure_perf_policy.py` が別途計測(SDK自身のKPIを読むため `GENIE_PROFILE=true` が必要) |
| M01, M02 | モデルホットスワップ(+復元)、LoRA適用/解放 — **config設定時のみ** |
| V01-V07 | VLM: 画像チャット、ストリーミングSSE、ストリーム↔同期の一致、usage集計、切断後のスロット復帰(abort APIが無いので生成自体は完走する)、動画入力(すべてのフレームが数えられること: spec が1ステップに何フレーム詰めるかに依らず、2フレーム増やすごとに同じだけ prompt トークンが増える)、視覚入力の予算ガードの400 — **config設定時のみ**。V07はさらにサーバを`VLM_VISION_BUDGET_GUARD`をONにして起動している必要がある |
| G01-G08 | Grammar制約デコーディング: JSON Schema(同期/ストリーミング/連続実行)、マスク下のlogprobs、正規表現、EBNF、非対応バックエンドの拒否、復元 — **config設定時のみ**、下記参照 |
| Z01 | 実行後のサーバ生存確認 |

configに設定がない領域(`switch`/`lora`/`vlm`)はFAILではなくSKIPとして報告されます。モデル依存の挙動(ツールを実際に呼ぶか、`<think>`の扱い)は、サーバの不具合ではないためnote付きPASSになります。

## ローカルドライラン(実機なし)

`fake_server.py` はユニットテストと同じfake SDKで同一のFastAPIアプリを起動します。ハーネス自体の開発・確認用です:

```bash
python3 fake_server.py --port 18080 &
python3 run_integration_tests.py --base-url http://127.0.0.1:18080
```

## Grammarテスト(G01-G08)

これらのテストはバンドル自身の grammar を見る。それはモデル単位で設定されるため、種別ごとに
別のモデルディレクトリが必要になる。実機上で生成する(重いアセットは全てベースバンドルへの絶対パス参照なので
各数KBしかない):

```bash
adb push setup_grammar_models.py /home/root/
adb shell "cd /home/root && .venv/bin/python3 setup_grammar_models.py \
    --base /home/root/models/qwen3_0_6b-genie-w4a16-qualcomm_sa8775p \
    --out  /home/root/grammar_test"
```

そのうえで `test_config.json` の `grammar.enabled` を `true` にする。各G0xは必要な
ディレクトリへ自分でスロットを切り替え、G08が `grammar.restore_model_dir` に戻す。

**これらのテストには grammar のバックエンドが入った `libGenie.so` が必要。**
Qualcomm の prebuilt ライブラリには入っている(`GrammarBackend::create` は
`qualla/grammar.hpp` で宣言されているが、配布ソースに定義が無い)。`examples/Genie/` から
再ビルドしたライブラリには、バックエンドを自分で用意しない限り grammar 機能が入らず
([D3](../../docs/QAIRT_VERSIONS.ja.md#d3--リビルドしたライブラリには-grammar-が入らない))、
G0xのモデルロードは全て `GenieDialog_create failed: -1` になり、サーバログに
`"Grammar backend configured but qualla was built without ENABLE_GRAMMAR"` が出る。

**素のライブラリでは G01・G03・G05・G06 が落ちる**: 出力は正しく制約されるが、末尾に
モデルの終端トークンがテキストで付く。SDK の欠陥で、テストは見逃さずに報告する
([D4](../../docs/QAIRT_VERSIONS.ja.md#d4--grammar-が終端トークンを本文に漏らす))。
**G02 はどのライブラリでも小さいモデルで落ちることがある**: `qwen3_0_6b` では 2 つの
プロンプトの片方で、`{` の後に空白が `max_tokens` まで続く(XGrammar の JSON の文法が許す)。
素の 2.49.40・2.50.0・2.51.0 と、バックエンドと D4 の修正を入れてリビルドした 2.51.0
(ほかの G01〜G08 は PASS)で実測。

これらのテストはバンドルの grammar だけを見る。リクエスト単位の grammar
(`response_format`、`structured_outputs`、QAIRT 2.51.0 以降)はまだこのスイートに無く、
サーバ側はオフラインのスイート(`tests/test_request_grammar.py`)が見ている。

## SDK の prefix キャッシュのテスト(CH06, CH07)

SDK の prefix キャッシュ(`PREFIX_CACHE_BACKEND: "sdk"`、QAIRT 2.52 以降)を使うスロットがあるときに走り、
無ければ SKIP。リクエストはすべてそのスロットへ送る(使うスロットが複数なら `sdk_prefix_cache.slot` を設定する)。どちらも system ターンの合言葉の表について greedy で質問し、毎回新しい表(新しいキャッシュの
キー)を使う。表への最初の質問はヒットしない。その答えがすでに誤っていれば、モデルが表を読めないので SKIP する。

- **CH06** はミス 1 回と続く 2 回のリクエストが返ることを確かめる。ヒットしたかはサーバのログ(`sys_prompt_cache: HIT`)
  にしか出ない。同じ答えを返すかは note に書くだけ:
  ヒットはプロンプトによっては greedy の出力を変える
  ([MANUAL § SDK の prefix キャッシュ](../../docs/MANUAL.ja.md#sdk-の-prefix-キャッシュqairt-252-以降))。
- **CH07** はスライディングウィンドウのバンドル用で、`sdk_prefix_cache.window_tokens` にその窓を設定する。
  [D10](../../docs/QAIRT_VERSIONS.ja.md#d10--sdk-の-prefix-キャッシュは窓が滑った後のスライディングウィンドウのバンドルを誤って保存する)
  を確かめる: 窓に収まる表を窓より長いリクエストで聞いてから短く聞く、窓より長い表、その後スロットが
  まだ答えること。そうしたリクエストから何も保存しないライブラリならキャッシュなしで計算する答えだけを
  見るので、ほかの理由で出力を変えるヒットでは失敗しない。複数のコンテキスト長でコンパイルしたバンドルでは、
  `past_tokens` を最小の長さより大きくし、長い表がそれを超えて復元されるようにする
  ([D9](../../docs/QAIRT_VERSIONS.ja.md#d9--2530-の-prefix-キャッシュは最小のコンテキスト長を超える-prefix-を復元できない))。
  すべての段を走らせて失敗をすべて報告する。窓の 2 つの場合が両方走ったときだけ PASS(どちらかの表をモデルが
  キャッシュなしで読み誤れば SKIP)。

SA8255P と QAIRT 2.53.0 で、CH07 は素のライブラリ(Gemma 4 E2B、窓 512: エラーなしの誤答)と、D10 の修正なしで
リビルドしたライブラリ(LFM3-1.7B、窓 256、コンテキスト長 2048〜8192 でも: 長い表の後はすべて HTTP 500)で
失敗し、修正入りでリビルドしたライブラリで通った。

`rows`(既定 25)が表の大きさで、窓に収める。`max_tokens`(既定 48)は答える前に考えるモデルの分を残す。
