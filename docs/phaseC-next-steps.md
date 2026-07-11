# Phase C の後にやること（DeepSeek V4 Pro 引き継ぎ）

## 前提: いまの状態（実測・誠実版）

| 測定対象 | 指標 | 実測 | 出し方 |
|---|---|---|---|
| 規則ブリッジのみ | content_match (369凍結) | **18.7%**（L0 69.0% / L0-none 95.5% / L1–L6 0%） | `python3 scripts/run_phaseA_baseline.py` |
| 既存 NN parser | content_match (凍結) | **≒0%**（実文で退化出力に崩壊） | `python3 scripts/run_eval_nn.py --sample N` |
| LLM 候補生成 | content_match / accepted | **未測定** | `python3 scripts/phaseC_llm_convert.py`（API必要） |

- 旧 Phase C の「42.9% / 26倍」は **無効**（`data/phaseC/VOID.md`）。自己採点だったため破棄済み。
- L1–L6 が規則で 0% の主因は **述語・役割の正規化**（`遅れる`↔`遅延`、`主体`↔`対象`）。これは NN/LLM の領分。
- 凍結 test セットは今後チューニング対象にしない（`docs/eval-set-phaseA-spec.md` §10.5）。

## Phase C を「正しく」回す手順（まず最初にやる）

`scripts/phaseC_llm_convert.py` は本物の API 呼び出し・受理ゲート・規則対LLM併記・
`accepted.jsonl` 出力・provenance を備えた状態にした。次を順に実行:

```bash
# 1) API キーを設定（DeepSeek でも OpenAI 互換でも可）
export DEEPSEEK_API_KEY=xxxx
# 2) まず各レベル均等の小サンプルで健全性確認（規則 vs LLM が並ぶ）
python3 scripts/phaseC_llm_convert.py --sample 35 --model deepseek-v4-pro
# 3) 問題なければ全369件
python3 scripts/phaseC_llm_convert.py --model deepseek-v4-pro
```

出力の見方:
- `content_match (LLM)` と `content_match (規則)` が**同一入力で併記**される。ここで初めて
  「LLM は規則より何倍か」を正当に言える（自己採点ではない）。
- `accepted`（= parse+valid+logic を通った gold 非依存の受理率）と `accepted.jsonl` が
  蒸留用訓練データ。**content_match ではなく accepted で選別**する（実データに gold は無い）。
- 部分実行時は「全体指標として引用するな」と警告が出る。守る。

## Phase C 完了後の道筋（優先度順）

### ステップ1: 修復ループ（self-repair）を足す
LLM 候補が parse/validate/logic で落ちたら、**エラー文を添えて LLM に再生成させる**1〜2回の
リトライを `phaseC_llm_convert.py` に追加する。旧PoCが外した箇所（L2の役割必須、
L5/L6のリテラル書式 `A|B`・`in ドメイン`）は few-shot とエラーフィードバックで潰せる。
目標: accepted ≥ 90%、content_match(LLM) をレベル別に底上げ。

### ステップ2: データ工場を回して accepted コーパスを蓄積
凍結 test 以外の**多様な自然文**（実文・言い換え・敬語・省略）を大量に LLM に通し、
`accepted.jsonl` を蓄積する。ここでの採否は validator+logic のみ（gold 不要）。
**規則パーサ往復一致フィルタは使わない**（NN を規則の能力に縛るため＝過去の原因B）。
人手レビューは accepted のサンプル監査に限定してよい。

### ステップ3: 規則で安く稼げる残差だけ規則を伸ばす（別 dev プールで）
`run_phaseA_baseline.py` の residual_type 内訳を見て、`scramble`/`ni_ambiguity` など
**規則で厳密に取れる**バケツだけ converter を改善する。`paraphrase`/`unknown_predicate`/
`zero_pronoun` は NN/LLM に渡す。test セットではなく dev で回すこと。

### ステップ4: 小型ローカルモデルへ蒸留（C1）— スクラッチはやめる
- スクラッチ極小 seq2seq は実測で崩壊（`run_eval_nn.py`）。**放棄**。
- 蓄積した accepted コーパスで、**事前学習済み日本語 encoder-decoder（mT5-small 等）を
  LoRA 微調整**。12GB に収まり、ベースが日本語を知っているので汎化する。
- 評価は必ず凍結 test の content_match（規則・LLM と同じスコアラ）。

### ステップ5: スケール解禁の判定
凍結 test で **規則+（LLM または蒸留NN）の content_match ≥ 85%** を超えるまで、
論理層の新機能追加・モデル大型化（M6）はしない。壊れた入力層をスケールさせない。

## やってはいけない（再発防止）
- LLM を実際に呼ばずに候補をハードコードして自己採点する（旧Phase Cの過ち）。
- 部分サンプルの数字を全体成績として引用する。
- 凍結 test セットにパーサ/プロンプトを合わせ込む。
- token loss を成功指標にする。
- 規則往復一致を唯一のデータフィルタにする。

## 変更点の要約（この引き継ぎで実施済み）
- 破棄: `scripts/save_phaseC_candidates.py`, `data/phaseC/{candidates,report}.json`（→ `VOID.md`）。
- 強化: `scripts/phaseC_llm_convert.py` に受理ゲート・`accepted.jsonl`・規則対LLM併記・provenance・部分実行警告。
- 追加: `scripts/run_eval_nn.py`（既存NNを同一スコアラで測定）。
- 是正: `docs/reports/phaseA-baseline.md` を「規則のみ・Phase B後13%／初回0.5%」と正しく明記。
- 追加: `docs/eval-set-phaseA-spec.md` §10.5 凍結ルール。
- テスト: 228 passed 維持。
