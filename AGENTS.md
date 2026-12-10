# AGENTS.md

> **Active research directive (2026-09-09):** New work follows
> [docs/v3/research-plan.md](docs/v3/research-plan.md) and §20 below.
> The owner-authorized reset supersedes old milestone sequencing and model
> routing. M0/M1 remain reference assets; M2/M3 are not retroactively accepted.
> R1/R2 are connected/sealed; R3's first learned pilot is measured, hypothesis HOLD.
> Historical source/results are preserved; protected evaluation custody and
> unrelated user work remain protected.

## Project Name

Project name: KOTOWAKE
読み: ことわけ
意味づけ: 言葉を分ける / 事を分ける / 命題へ分節する
タグライン: Japanese Logic IR Engine
日本語命題抽出・論理推論エンジン

---

## 0. Purpose

This project is not intended to build a general-purpose Japanese chatbot.

The goal is to build a compact Japanese-centered reasoning system that:

1. Reads natural Japanese text.
2. Converts it into JIR and canonical logic AST candidates.
3. Validates and normalizes those candidates before they enter the symbolic core.
4. Performs explicit logical inference, contradiction detection, condition evaluation, and missing-premise discovery.
5. Emits a proof trace that records how the result was obtained.
6. Returns a concise Japanese answer grounded in that trace.

In short:

```text
自然日本語
→ JIR / AST 候補
→ validator / normalizer
→ 論理エンジン
→ 証明列 / 矛盾 / 不足前提 / 結論
→ Trace-grounded Japanese answer
```

The intended system is a **Japanese-readable Prolog / Datalog / SMT-style reasoning assistant**, not a fluent emotional conversational model.
Direct question-answer generation that bypasses JIR, AST, or proof trace is out of scope.

The current v2 architecture is defined in [docs/architecture-v2.md](docs/architecture-v2.md).

---

## 1. Core Design Principle

The central hypothesis is:

> Japanese has linguistic properties that make it suitable for extracting predicate-argument structures and logical propositions, if we intentionally strip away nuance and normalize the sentence into logical form.

The model should exploit Japanese-specific features:

```text
語順の自由度
→ 助詞により役割が保持されるため、述語項構造へ正規化しやすい。

助詞の強さ
→ 主体・対象・相手・場所・条件などをラベル付き引数にしやすい。

文末で意味が確定する性質
→ 否定・推量・義務・禁止・保留を演算子として分離しやすい。

主語・目的語の省略
→ 対話状態メモリと相性がよい。
→ 不足変数を検出し、質問として返せる。

長い連体修飾
→ 複雑な条件・制約を階層構造へ落としやすい。

「は」「が」「しか」「だけ」「も」「こそ」
→ 焦点・限定・量化・排他条件として扱える。
```

This project should not optimize for politeness, emotional nuance, literary style, or natural small talk.  
It should optimize for explicit proposition extraction and logical consistency.

---

## 2. Target Machine / Development Environment

Main development machine:

```text
OS: Windows 11
GPU: NVIDIA RTX 3080 Ti 12GB
CUDA: 11.8 available through NVIDIA driver
Python environment: WSL2 Ubuntu preferred
Editor: VS Code Remote WSL recommended
```

Recommended development environment:

```text
Main:
  WSL2 Ubuntu
  Python
  PyTorch
  CUDA
  tokenizer tooling
  training scripts
  logic engine
  experiment logs

Windows side:
  VS Code
  file management
  Excel / PowerPoint / documentation
  optional lightweight UI
```

Do not install a Linux NVIDIA driver inside WSL2.  
Use the Windows NVIDIA driver exposed to WSL2.

---

## 3. Model Size Strategy

The local GPU has 12GB VRAM. Therefore:

```text
Zero-from-scratch full training:
  Safe range: 0.1B - 0.2B parameters
  Realistic upper limit: around 0.3B parameters
  Experimental upper limit: around 0.5B parameters
  Several-B models from scratch: not realistic

LoRA / QLoRA fine-tuning:
  7B class: realistic
  13B class: possible with constraints

Inference:
  FP16: around 3B class
  4-bit quantized: 7B class realistic
```

Initial model-development path:

```text
50M → 100M → 300M
```

Do not start directly at 0.3B before validating:

```text
tokenizer
data pipeline
JIR format
loss functions
training stability
logic-core interface
```

---

## 4. System Architecture

The intended architecture is:

```text
[User Input]
  ↓
Input layer: rule-based NLP + compact neural parser
  - natural Japanese → JIR / AST candidates
  - omitted subject/object recovery
  - particle-based role extraction
  - predicate normalization
  - negation / modality / condition / exception extraction
  - uncertainty and holes must be explicit
  ↓
Normalizer / Validator
  - JIR syntax validation
  - AST canonicalization
  - type and role checking
  - repair candidate ranking
  ↓
Dialogue State / Knowledge Base
  - facts
  - rules
  - exceptions
  - unresolved variables
  - previous utterances
  ↓
Logic Engine
  - Prolog / Datalog style inference
  - SMT solver if needed
  - three-valued or four-valued logic
  - priority rules
  - contradiction detection
  - missing-premise discovery
  ↓
Proof Trace / Result
  ↓
Output layer
  - deterministic renderer first
  - trace-grounded neural verbalizer later
  - trace → concise Japanese answer
```

Important separation:

```text
Input NN / parser:
  reads Japanese and converts it into typed logical candidates.

Logic core:
  performs inference.

Output layer:
  explains the result in Japanese, but only from the trace.
```

The LLM must not be treated as the primary reasoner.  
It is an input/output layer around the symbolic reasoning core.
The final answer must be grounded in JIR, AST, and proof trace.

---

## 5. JIR: Japanese Intermediate Representation

IR means Intermediate Representation.  
Here, use **JIR = Japanese-readable typed predicate logic IR**.

The IR must satisfy both:

```text
Human-readable:
  Japanese users can understand it.

Machine-convertible:
  It can be translated into Prolog, Datalog, SMT, or internal AST.
```

Do not make JIR pure JSON only.  
Do not make JIR free natural Japanese only.

The preferred style is **Japanese Prolog-like predicate notation**.

Example natural sentence:

```text
仕様変更がなければ、納期短縮は可能。
ただし、部品納入が遅れた場合は不可能。
```

JIR:

```text
規則 R1:
  もし 仕様変更(あり)=偽 ならば
  納期短縮(可能)=真

規則 R2:
  もし 部品納入(遅延)=真 ならば
  納期短縮(可能)=偽

優先:
  R2 は R1 より強い
```

Machine-oriented version:

```text
R1:
  IF NOT 仕様変更あり()
  THEN 可能(納期短縮)

R2:
  IF 遅延(部品納入)
  THEN NOT 可能(納期短縮)

PRIORITY:
  R2 > R1
```

---

## 6. JIR Entity Format

A proposition should have this structure:

```text
命題 Pxxx:
  種別: 事実 | 規則 | 例外 | 義務 | 禁止 | 推定 | 質問 | 目標 | 結果
  述語: 日本語基本形
  項:
    主体:
    対象:
    相手:
    場所:
    時点:
    原因:
    目的:
    手段:
  演算:
    否定: あり | なし
    可能: あり | なし
    義務: あり | なし
    禁止: あり | なし
    推定: なし | 弱 | 中 | 強
  条件:
    - 命題式
  例外:
    - 命題式
  量化:
    種別: 個別 | 全称 | 存在 | 限定
    範囲:
  真理値:
    真 | 偽 | 不明 | 推定真 | 推定偽 | 矛盾 | 保留
  優先度:
    規則IDまたは数値
  原文:
    該当文字列
```

The most important fields are:

```text
命題ID
種別
述語
役割付き引数
否定
条件
例外
量化
真理値
原文対応
```

---

## 7. Predicate Normalization

Normalize Japanese predicates into base form plus operators.

Examples:

```text
渡した
→ 述語: 渡す
→ 時制: 過去
→ 相: 完了

渡される
→ 述語: 渡す
→ 態: 受動

渡せる
→ 述語: 渡す
→ 可能: あり

渡さない
→ 述語: 渡す
→ 否定: あり

渡すべき
→ 述語: 渡す
→ 義務: あり

渡してはいけない
→ 述語: 渡す
→ 禁止: あり
```

Do not collapse these into vague natural language.  
Keep the operator structure explicit.

---

## 8. Important Logical Distinctions

The system must distinguish:

```text
Aではない
→ NOT A

Aとは限らない
→ A is unknown / not necessarily true

Aではないとは限らない
→ NOT A is not guaranteed
→ A remains possible

Aかもしれない
→ probable/possible A

Aに違いない
→ strongly inferred A

Aすべき
→ obligation A

Aしてはいけない
→ prohibition A
```

Never treat all weak expressions as simple negation.

At minimum, support:

```text
真
偽
不明
矛盾
推定真
推定偽
保留
条件付き真
例外あり
```

Boolean-only logic is insufficient for Japanese.

---

## 9. Logical Core Requirements

The symbolic core should support:

```text
NOT
AND
OR
IF_THEN
ONLY_IF
EXCEPT
FOR_ALL
EXISTS
UNKNOWN
CONTRADICTION
PRIORITY
```

Japanese correspondences:

```text
ない        → NOT
かつ        → AND
または      → OR
ならば      → IF_THEN
場合のみ    → ONLY_IF
ただし      → EXCEPT
すべて      → FOR_ALL
いずれか    → EXISTS
不明        → UNKNOWN
矛盾        → CONTRADICTION
優先        → PRIORITY
```

Especially important Japanese words:

```text
ただし
ただ
一方で
例外として
のみ
だけ
しか
全員
誰か
誰も
一部
必ず
場合
ならば
限り
```

These are logical markers, not mere style.

---

## 10. Dialogue Model Requirements

To make this a dialogue model, the system must hold logical state across turns.

Add these IR types:

```text
Fact
Rule
Exception
Query
Goal
Action
Result
Trace
MissingPremise
Contradiction
```

Example:

User:

```text
仕様変更がなければ納期短縮は可能。
ただし部品納入が遅れたら不可能。
今回は仕様変更はないが、部品納入は遅れている。
じゃあ今回は可能？
```

JIR state:

```text
R1:
  IF NOT 仕様変更あり()
  THEN 可能(納期短縮)

R2:
  IF 遅延(部品納入)
  THEN NOT 可能(納期短縮)

F1:
  NOT 仕様変更あり()

F2:
  遅延(部品納入)

Q1:
  GOAL 判定する(可能(納期短縮))
```

Logic result:

```text
Trace:
  1. F1 and R1 imply 可能(納期短縮)
  2. F2 and R2 imply NOT 可能(納期短縮)
  3. R2 is an exception rule and has higher priority
  4. Therefore NOT 可能(納期短縮)

Result:
  納期短縮(可能)=偽
```

Response:

```text
結論:
  今回、納期短縮は不可能。

根拠:
  仕様変更がないため通常規則では可能。
  しかし部品納入が遅れているため例外規則が成立する。
  例外規則が通常規則より優先される。
```

---

## 11. Missing-Premise Dialogue

If the logic engine cannot answer, it should return missing premises.

Example:

```text
Result:
  結論: 未確定
  不足前提:
    - 仕様変更があるか不明
    - 部品納入が遅れているか不明
```

The assistant should ask:

```text
結論はまだ出せない。
判定に必要な未確定情報は2つ。

1. 仕様変更があるか
2. 部品納入が遅れているか
```

Dialogue is driven by logical insufficiency, not by vague conversational guessing.

---

## 12. Training Data Strategy

The training data must be richer than plain question-answer pairs.
Use at least six-part examples:

```text
1. Natural Japanese input
2. Correct JIR
3. Canonical AST
4. Logic execution result
5. Proof trace
6. Final Japanese answer grounded in the trace
```

The compact neural layers primarily learn:

```text
自然文 → JIR/AST candidates
Trace → grounded Japanese answer
```

The model should not learn to replace the logic engine.
It may learn to propose, rank, and repair logical candidates, but the symbolic
core remains the authority.

Recommended training tasks:

```text
1. 文節シャッフル同義判定
2. 文節シャッフルから正規順序復元
3. 助詞マスク復元
4. 述語項構造抽出
5. 連体修飾の係り先判定
6. 文末表現による肯定/否定/保留/反語分類
7. 主語・目的語省略の復元
8. 二文間の含意・矛盾・同義判定
9. 自然文 → JIR
10. 自然文 → ASTスロット
11. Trace → 結論説明
12. 論理コアの型エラー修正
13. AST候補 ranking / repair
14. 回答文のTrace忠実性判定
```

LLM-generated data may be used as candidate data, but never as the final
authority.  Candidate data must pass parser, validator, logic execution, and
trace-answer consistency checks before entering the training set.

---

## 13. Recommended Implementation Order

Do not begin with full LLM training.

Build in this order:

```text
1. Define and test JIR schema.
2. Implement JIR parser / validator.
3. Implement minimal logic engine.
4. Implement canonical AST and JIR <-> AST conversion.
5. Implement proof trace output and persistence format.
6. Implement dialogue state memory.
7. Create hand-written v2 datasets with input/JIR/AST/result/trace/answer.
8. Implement rule-based natural Japanese → JIR/AST prototypes.
9. Build synthetic and LLM-assisted data generators with validation filters.
10. Train tiny input parser/ranker models on AST slots, not only JIR text.
11. Implement trace-grounded renderer and answer-faithfulness checks.
12. Scale model size only after AST/logic-result metrics are stable.
```

Initial symbolic engine can be simple Python.

Later candidates:

```text
pyDatalog
kanren
SWI-Prolog bridge
Z3
custom Datalog-like engine
custom three-valued logic evaluator
```

For the first prototype, a custom Python rule engine is acceptable and preferable for controllability.

---

## 14. Minimal Prototype Scope

The first working prototype should support:

```text
Facts
Rules
Negation
IF_THEN
EXCEPT
PRIORITY
Unknown
Contradiction
Missing premises
Proof trace
```

Do not initially support:

```text
full natural conversation
emotion
politeness optimization
large-scale world knowledge
complex metaphor
free-form creative writing
full first-order theorem proving
```

---

## 15. Non-Goals

Avoid these directions in early development:

```text
Do not build a general Japanese chatbot.
Do not prioritize fluent chat over logical correctness.
Do not make the 0.3B model responsible for all reasoning.
Do not let the model answer directly without JIR/AST/Trace.
Do not train several-billion-parameter models from scratch on this GPU.
Do not start with MoE.
Do not hide logic results inside opaque natural language.
Do not discard proof traces.
Do not collapse unknown, negation, and contradiction into one label.
Do not judge model progress by token loss alone.
```

---

## 16. Coding Style Expectations

Prefer simple, inspectable code.

Recommended repository structure:

```text
project/
  AGENTS.md
  README.md
  pyproject.toml
  src/
    jir/
      schema.py
      parser.py
      validator.py
      renderer.py
      ast.py
      normalize.py
    logic/
      atoms.py
      engine.py
      truth_values.py
      trace.py
    dialogue/
      state.py
      manager.py
    data/
      schema.py
      synthetic.py
      examples.py
    models/
      tokenizer.py
      train.py
      infer.py
      rank.py
      evaluate.py
  tests/
    test_jir_schema.py
    test_logic_engine.py
    test_dialogue_state.py
    test_examples.py
  examples/
    jir_samples.md
    prototype_cases.jsonl
```

Use tests from the beginning.

Every logic rule should be testable without an LLM.

---

## 17. First Test Cases

Use examples like these.

### Case 1: Simple fact

Input:

```text
太郎が花子に本を渡した。
```

Expected JIR:

```text
F1:
  述語: 渡す
  主体: 太郎
  相手: 花子
  対象: 本
  真理値: 真
```

### Case 2: Word order variation

Input:

```text
本を花子に渡したのは太郎だ。
```

Expected JIR:

```text
F1:
  述語: 渡す
  主体: 太郎
  相手: 花子
  対象: 本
  真理値: 真
```

### Case 3: Negation

Input:

```text
太郎が花子に本を渡したわけではない。
```

Expected JIR:

```text
F1:
  述語: 渡す
  主体: 太郎
  相手: 花子
  対象: 本
  真理値: 偽
```

### Case 4: Not necessarily

Input:

```text
太郎が花子に本を渡したとは限らない。
```

Expected JIR:

```text
P1:
  述語: 渡す
  主体: 太郎
  相手: 花子
  対象: 本
  真理値: 不明
```

### Case 5: Rule and exception

Input:

```text
仕様変更がなければ納期短縮は可能。ただし部品納入が遅れた場合は不可能。今回は仕様変更はないが、部品納入は遅れている。
```

Expected result:

```text
通常規則では 納期短縮(可能)=真
例外規則では 納期短縮(可能)=偽
例外規則が優先される
最終結論: 納期短縮(可能)=偽
```

---

## 18. Final Concept

This project should be understood as:

```text
Japanese natural language
→ JIR / canonical AST
→ symbolic reasoning
→ proof trace
→ trace-grounded Japanese answer
```

The intended personality of the system:

```text
低文脈
明示的
論理優先
不明は不明と言う
矛盾は矛盾として返す
不足前提を質問に変える
```

The strongest value of this project is not that it speaks Japanese naturally.  
The value is that it uses Japanese linguistic structure to extract propositions and reason over them explicitly.

---

## 19. Current Repository Snapshot and Next Implementation Directive (2026-07-19)

This section is the current handoff to Claude Code running with DeepSeek.
When it conflicts with an older roadmap or report, use this section and current
repository artifacts as the implementation priority.  Sections 0-18 remain the
architectural contract.

### 19.1 Development Environment and Working Rules

The same checkout is observed from Windows/Codex and edited from WSL2/Claude Code:

```text
Windows path: C:\dev\kotowake
WSL2 path:    /mnt/c/dev/kotowake
Python:       /mnt/c/dev/kotowake/.venv/bin/python
GPU:          NVIDIA RTX 3080 Ti 12GB, exposed by the Windows driver
```

Run implementation commands in WSL2:

```bash
cd /mnt/c/dev/kotowake
.venv/bin/python -m pytest -q
```

Operational rules:

```text
- Start every turn with git status --short --branch and preserve unrelated work.
- Do not stage or rewrite Windows/WSL file-mode-only or line-ending-only changes.
- Never write API keys, model credentials, prompts containing secrets, or raw secrets to the repo.
- Do not make live paid API calls unless the user explicitly asks for a run.
- Implement and test API behavior with injected callers/fakes so the normal test suite is offline.
- Treat examples/v2_eval_phaseA.jsonl as immutable frozen evaluation data.
- Do not mine its gold JIR, predicates, roles, or failure cases for prompts, rules, dictionaries, or training data.
- Do not overwrite historical generated corpora.  Produce a versioned new artifact or a quarantine report.
```

### 19.2 Verified State of the Repository

As of this snapshot:

```text
Branch: v2-logic-trace-architecture
Phase 0-3 task board: complete
Python source files: 61
Test files: 32
Tests: 228 passed, 2 third-party SWIG deprecation warnings
```

The symbolic route is the healthy part of the system:

```text
JIR parser / validator
canonical AST
facts / rules / exceptions / priorities
L0-L6 logic features
contradiction and missing-premise handling
serializable Trace
dialogue state
Trace-grounded renderer and E2E route
```

The bottleneck is the input boundary, not the symbolic core or renderer:

```text
natural Japanese -> canonical JIR/AST candidates
```

Current honest frozen-set reference:

```text
examples/v2_eval_phaseA.jsonl: 369 examples, frozen
rule bridge content_match:     69/369 = 18.7%
DeepSeek LLM content_match:   131/369 = 35.5%
DeepSeek parse_ok:            365/369
DeepSeek accepted gate:       361/369
```

Do not use the older statement in `docs/phaseC-next-steps.md` that the full LLM
run is unmeasured.  Reconcile older documentation against
`docs/reports/phaseC-llm-eval.md` and `data/phaseC/report.json` before citing it.

The latest paraphrase-factory output is not train-ready:

```text
data/paraphrase_factory/report.json:
  inputs: 254
  output records: 761
  accepted records: 347
  rejected records: 414
  generator model == judge model: deepseek-v4-pro

data/paraphrase_factory/accepted.jsonl:
  232/347 accepted JSONL records contain multiple candidate lines
  1,249 actual non-empty candidate lines are bundled into 347 records
  accepted row 46 includes a candidate that changes a true fact into
  "確認まではしていないのではないか", so bundle-level acceptance is unsound
```

The current split is ID-disjoint but not semantic-family-disjoint:

```text
v2_dev_tune <-> v2_dev_eval:
  exact input overlap: 0
  canonical AST content-family overlap: 23

v2_dev_pool_v2 <-> v2_dev_eval:
  exact input overlap: 5
  canonical AST content-family overlap: 10
```

Therefore, current `data/paraphrase_factory/*` is a diagnostic/probe artifact.
It must not be copied directly into dev-eval or model training.

Tokenizer inspection also blocks a blind mT5 route.  Raw mT5 SentencePiece
merged particles and logical endings (`子は`, `を確認`, `していない`), while the
Japanese BERT tokenizer with morphological pre-segmentation isolated them.
This establishes an input-layer constraint; it does not make the current corpus
safe to train on.

### 19.3 Architecture Decision

Keep the existing hybrid boundary:

```text
continuous representations / embeddings:
  candidate search, predicate normalization, paraphrase similarity, ranking

discrete JIR / canonical AST:
  explicit meaning commitment, roles, scope, modality, quantification

deterministic symbolic core:
  truth assignment, inference, contradiction, priority, missing premises, Trace
```

Do not replace logical negation, scope, roles, exceptions, or proof with vector
arithmetic.  A latent-space experiment may propose or rank candidates, but it
must not be the final authority over truth.

### 19.4 Immediate Task: P4-090 Data Integrity Gate

P4-090 is a prerequisite inserted before the older P4-100 parser-expansion
proposal.  Complete it before fine-tuning a model or generating another large
paraphrase run.

Implement this in small, inspectable modules.  Prefer a reusable module under
`src/kotowake/v2/` plus thin CLIs in `scripts/`; do not leave all behavior in one
large script.

#### P4-090A: One Candidate per Record

Change paraphrase generation so the model returns a structured JSON candidate
list.  Parse and validate each candidate separately.

Required behavior:

```text
- one JSONL row = exactly one paraphrase candidate
- a paraphrase field containing CR or LF is invalid in the new schema
- k means the target number of individual candidates, not response bundles
- deduplicate after Unicode/whitespace normalization
- reject empty candidates and exact copies of the original
- judge each candidate independently
- malformed structured output fails closed and is recorded; it is never accepted implicitly
- a legacy line-oriented fallback, if retained, must split and judge each non-empty line separately
```

Do not automatically promote lines split from legacy accepted bundles.  The old
judge evaluated the bundle, not each line.  A migration/audit command may split
them only into `quarantine` records that require re-judging or human review.

#### P4-090B: Versioned Provenance Contract

Every candidate row must carry enough provenance to reproduce its status:

```text
schema_version
candidate_id
source_example_id
root_example_id
ast_family_id
source_dataset
source_split
original
paraphrase
gold_jir
persona
generator_model
judge_model
generator_prompt_version
judge_prompt_version
candidate_index
judge_verdict
judge_confidence
judge_reason
mechanical_checks
review_status
review_method
review_notes
corpus_tier
generated_at
```

`candidate_id` must be deterministic from stable, non-secret content.
`ast_family_id` must be a deterministic hash of canonical AST content after
statement IDs, source spans, and incidental metadata are removed.  Its output
must be stable across process runs and JSON key ordering.

Use explicit corpus tiers:

```text
quarantine:
  legacy bundles, malformed provenance, known leakage, or failed/unknown gates

probe:
  structurally valid output useful for diagnostics but not approved for training

train:
  individually judged output with complete provenance and all required gates

dev_eval:
  held-out semantic families; never used for generation, prompt tuning, or training

frozen_eval:
  examples/v2_eval_phaseA.jsonl only; read only for final measurement
```

If `generator_model == judge_model`, the candidate may be `probe` but must not
be promoted to `train` without an independent review.

> Revised 2026-07-26.  The reviewer no longer has to be a human.  What the rule
> protects is **independence**, not human eyesight: when the generator also
> judges, errors correlate and the judge inherits the generator's blind spots.
> This project already produced a self-scored 42.9% that it later recorded as
> "Fabricated" (docs/reports/phaseC-llm-eval.md).  Preventing that recurrence
> is the point of this clause.
>
> An independent review is any of:
>   a. a different model, or the same model in a separate session
>   b. a mechanical check implemented independently of the drafting judgement
>      (sentence-final operator tables, particle-role maps, constraint
>      evaluators — these are grounded in code, not in the author's intent)
>   c. human review (still permitted)
>
> Not accepted: the drafting agent approving its own output in the same session.
> Record what did the reviewing in `review_method`.
A warning alone is not a sufficient gate.  Human-review metadata must record
the decision and method without storing personal data that is not needed for
the audit.

#### P4-090C: Split by Semantic Root Before Generation

Replace index/capability-only splitting with group-aware splitting:

```text
1. Compute and propagate root_example_id and ast_family_id.
2. Group all variants and descendants before assigning a split.
3. Assign a whole group to exactly one of train/dev_tune/dev_eval.
4. Generate paraphrases only after the split is fixed.
5. Verify zero overlap by candidate_id, normalized input, root_example_id,
   and ast_family_id across train/dev_eval/frozen_eval.
```

Capability stratification L0-L6 remains useful, but it is secondary to group
isolation.  If perfect stratification conflicts with semantic isolation, keep
semantic isolation and report the distribution difference.

#### P4-090D: Conservative Semantic Gate

Keep the LLM judge, but do not treat its answer as proof.  The acceptance route
must combine independently testable checks:

```text
structured-output validation
required provenance validation
number/date/entity preservation checks
negation/modality/operator change checks where deterministically detectable
per-candidate independent judge or recorded human review
duplicate and split-leak checks
```

Gold JIR validation proves only that the inherited target is well formed; it
does not prove that the new natural sentence preserves that target.  Do not use
`parse + validate + logic(gold_jir)` as a semantic-preservation claim.

Add a corpus audit report with at least:

```text
records by corpus_tier and split
multiline/bundle violations
missing provenance fields
same-model generator/judge count
duplicate count
root/AST family overlap matrix
rejection reason counts
manual-review sample IDs
```

#### P4-090E: Tests and Acceptance Criteria

Add offline tests for the schema, structured-response parser, legacy quarantine
migration, split grouping, provenance stability, and promotion rules.

P4-090 is complete only when all of these are true:

```text
1. New accepted/train JSONL has exactly one candidate per row and no embedded newline.
2. A six-line legacy bundle becomes six quarantine records, not six accepted records.
3. The known row-46 meaning-shift candidate cannot enter the train tier.
4. Same-model generator/judge output cannot enter the train tier without recorded human review.
5. train/dev_eval/frozen_eval overlap is zero for normalized input, root_example_id,
   and ast_family_id.
6. Split and candidate IDs are deterministic across repeated runs.
7. All API tests are network-free.
8. The existing 228 tests plus new tests pass in WSL2.
9. git diff --check passes and unrelated files remain untouched.
10. A generated audit report explains what remains quarantined and why.
```

### 19.5 Explicit Non-Goals for P4-090

Do not mix these into the data-integrity change:

```text
- no new symbolic logic operators
- no broad converter dictionary expansion
- no model fine-tuning
- no large API generation run
- no benchmark tuning against the frozen 369 examples
- no deletion or silent rewriting of the legacy corpus
- no claim that accepted-rate alone measures semantic correctness
```

### 19.6 Next Task After P4-090

Only after the data gate passes, begin a small P4-100 input-layer comparison:

```text
A. morphology-first tokenizer + compact encoder/candidate decoder or AST-slot heads
B. Japanese BERT encoder + constrained AST/JIR candidate decoder/ranker
```

Do not use raw mT5 SentencePiece input as the default.  Prefer candidate
generation/ranking and AST-slot metrics over unconstrained free JIR generation.
Evaluate on a semantic-family-held-out dev set using:

```text
top1_content_match
top1_logic_result_match
predicate_accuracy
role_f1
truth_value_accuracy
hole rate
parse/validate/Trace-grounding rate
```

The frozen 369-example set is run only as a deliberate final measurement, not
as the inner development loop.

P4-100 status as of 2026-08-02: **A/B capability is unmeasured, not equal.**
The conservative gate closed on all 1,187 calibration records, so neither
arm's scores were ever adopted.  Reporting them as equivalent was wrong.
Separating gated from ungated shows B scoring **9.6 points** below the rule
layer when allowed to choose (74.6% against 84.2%, mean over seeds 0/1/2
reading 73.4 / 79.5 / 70.9).  Any comparison must report `gate_open_count`
and the close reasons alongside the accuracy, or the same misreading recurs.

### 19.6a Evaluation Contract Requirements

Established by P4-102 after three defects were found in P4-101's reporting.

```text
dataset identity   -- authenticate the manifest first via
                      load_boundary_manifest / load_materialization_audit,
                      then check source_sha256 and outputs.<split>.sha256.
                      Checking manifest contents without authenticating the
                      manifest lets a fabricated data+manifest pair through.
                      Wire it into the paths that actually read the data --
                      build_lexicon as well as the CLI -- and reject before
                      data load, lexicon building, CUDA init and training.
logic results      -- compare (atom, value) multisets.  query_id, statement
                      IDs and order are not logical content.  Examples with
                      no question leave the denominator; always print
                      applicable_count.  The same function must serve the
                      harness, the ranker and report generation.
residual audit     -- extract facets from AstDocument's typed nodes, not from
                      a regex over JIR text.  parse/validate failure is its
                      own category.  Exclusive primary category AND
                      independent multi-label counts over every facet; one
                      early classification must not zero out the facets below
                      it.  IDs and order are never semantic differences.
reachability       -- size a candidate operation from the joint distribution,
                      and say which operations were enumerated.  "0 reachable"
                      means "0 for the operations defined here", never "0 for
                      any single operation".  Do not publish candidate-count
                      bounds before a generator exists to measure.
```

### 19.6c Current State (2026-08-02, after P4-104A)

```text
rule layer on calibration : 1033/1187 = 87.0%   (was 1000/1187 = 84.2%)
logic_result_match        : 667/787 = 84.8%     (was 633/787 = 80.4%, applicable 787)
capability (content)      : L0 1000/1000, L1 33/34, L2-L6 0
capability (logic)        : L0 600, L1 33, L6 34, L2-L5 0
shipping configuration    : rule_only
```

P4-103A preserved case roles in positive active sahen conditions: 67 predictions
changed, 33 fixed, 0 broken, no regression in L0, parse, validate or grounding.

P4-104A resolved demonstrative reference to a declared quantity (`この`/`その`/
`当該` + head noun), only when exactly one binding shares the head noun.  34
predictions changed, all L6; logic_result +34, content unchanged, break 0, and
the statement count and kind distribution are identical for all 1187 records.

**The support-fact suppression half of that task was not implemented.**  The
proposed contract (consume the declaration when one following ground-constraint
question uses all its bindings and nothing else refers to them) does not explain
how gold is written, because gold is not written consistently:

```text
value facts absent   evaluation_v2 calibration 34, internal_test 16
value facts present  v2_corpus_train 49, v2_corpus_dev 15
```

A train record with the same `この` + head-noun anaphora keeps its value facts,
so anaphora is not the discriminator, and both sides satisfy all four proposed
conditions.  Measured: suppressing gains 34 on calibration, loses all 6 dev
records that currently pass, and contradicts an existing test.  That is the
stop condition "suppression cannot be explained as a contract other than
gold-fitting".  A quantity declaration is an assertion in its own right; being
referenced by exactly one question does not stop it being one.

L6's 34 calibration records are a single surface template.  Its logic 34/34 is
not evidence that constraint questions in general are read correctly.

Report metrics separately, because conflating them overstates progress:

```text
condition_changed     the condition set's output differs
condition_gold_match  the condition set equals gold
```

P4-103A changed 67 condition sets (L1 33, L2 34) but only 33 came to match
gold, and all 33 are L1.  L2's condition_gold_match is 0/34.

Open separately: one L1 tokenizer case (`己が`), and L2's 34 records, where
only the exception-side condition became correct while the ordinary condition,
its supporting fact, the conclusion and the question all still carry the
copula-state and potential-sahen errors.  L2 is not "conclusions and place
roles only".

### 19.6b Next Task (revised 2026-08-05): the annotation contract, not accuracy

P4-101 concluded "typed structural repair" was the single next operation.
That conclusion came from an auditor that stopped counting after the first
mismatch and does not survive re-measurement: with the joint distribution,
**none of the four single-facet operations enumerated in
`p4_102_operation_scope.py` reaches any of the 187 errors**, because
predicate, role name and role value all differ in 100% of them.  Operations
outside that list -- rebuilding a whole atom, say -- have not been measured.

P4-104A then found something that outranks all of it: **gold does not agree
with itself.**  The same construction is annotated one way in the evaluation
splits and the opposite way in train and dev, with no structural difference to
tell them apart.  While that holds, the same correct output scores as right or
wrong depending on which split it lands in, and the 85% gate cannot be
measured at all.

So the next task is not to move calibration from 87% to 90%.  It is:

```text
1. version a canonical JIR annotation contract and migrate every corpus to it
2. build a balanced development evaluation (L0 <= 30%, one template <= 5%)
3. grow typed AST candidates until oracle@k > rule-only on several sentence types
4. only then measure whether a model can pick those safely, over 3 seeds
```

Do not retrain A or B until the candidate set reaches `oracle > rule-only`.
Shipping configuration stays `rule_only`.  The order and its gates are in
[docs/roadmap-v3.md](docs/roadmap-v3.md) §8, which is authoritative for
sequencing.

Read `1033/1187 = 87.0%` correctly: 1000 of those records are L0.  Excluding
L0, content is `33/187 = 17.6%` and logic is `67/187 = 35.8%`.  Neither 87.0%
nor the consumed frozen 26.8% is the current generalization figure; that
number does not exist yet.

### 19.7 Stop and Report Conditions

Stop the implementation turn and report exact evidence instead of improvising if:

```text
- a required change would overwrite frozen or historical data
- only a live paid API call can prove the next step
- an independent judge or human review is required to promote data to train
- current worktree changes overlap the target code in a way that cannot be preserved
- a proposed shortcut would bypass JIR/AST/Trace or weaken deterministic proof
```

### 19.8 Current Handoff (2026-08-11, after M2)

P4-105D/E and milestone M2 are complete at commit `f350e4c` plus the
candidate-dev artifacts introduced after it.  The new held-out role probe is
authenticated by policy `role-candidate-dev-v1`:

```text
examples/role_candidate_dev_v1.jsonl       72 rows, corpus_tier=probe
candidate-dev rule-only                    16/72
candidate-dev typed oracle                 72/72
controlled role rows                       70/70
controls                                   2/2
roles with oracle > rule-only               6
existing dev_v4 rule/oracle                109/409 -> 119/409
unreachable candidate-dev rows             0
shipping                                  rule_only
```

The source quarantine artifact is retained at
`examples/quarantine/role_candidate_dev_v1.jsonl`; it is not a train source.
The boundary manifest is pinned in `src/kotowake/v2/eval_policy.py`, and the
review and gate reports are `docs/reports/v2-p4-105-m2-review.md` and
`docs/reports/v2-p4-105-m2.md`.

M2 proves candidate reachability, not selector safety or product accuracy.
Do not train A/B, create fresh internal, open blind data, or add structural
operations as part of this handoff.  The next single task is P4-106: construct
a larger role corpus with split-fixed semantic roots, independent review, and
zero overlap.  Keep `rule_only` until P4-107's three-seed selector gate shows
break 0 and net gain.

### 19.9 Current Handoff (2026-08-11, after M3)

P4-106 and P4-107 have completed the bounded role-selection safety milestone.
The corpus is versioned and authenticated by four policies:

```text
role_corpus_v2_train       280 rows (20 roots x 7 roles x 2 forms)
candidate_dev_v2             70 rows
selector_tune_v1            70 rows
selector_holdout_v1         70 rows
```

There are 245 predicate roots, 48 template variants (maximum 18 rows, below
the 5% limit), zero normalized-input/root/AST-family/predicate overlap with
the existing corpora, and typed candidate reachability is 490/490.  Promotion
was performed by an independent mechanical contract/reachability reviewer;
the quarantine source remains immutable.

The one-shot selector measurement on `selector_holdout_v1` was:

```text
rule-only: 15/70 = 21.4%
A (morphology lexical arm), seeds 0/1/2: 70/70, fix 55, break 0
B (Japanese subword lexical arm), seeds 0/1/2: 70/70, fix 55, break 0
logic result: 70/70 for both arms; parse/validate/grounding break 0
gate: 55 open / 15 closed on every seed
```

This is a **role-coverage safety result only**.  B deliberately uses an
offline Japanese subword lexical encoder; no pretrained BERT checkpoint was
downloaded, and the result must not be described as Japanese-BERT capability.
The lexical cues are shared by the train and holdout role vocabulary.  The
shipping configuration therefore remains `rule_only`; no model is enabled for
general Japanese.  The frozen, consumed internal, and blind artifacts were
not opened.

Next work is a fresh, independently reviewed role tranche with new lexical
cues and a stricter held-out contract.  Only if that tranche preserves
`break=0` and positive gain should a real pretrained encoder comparison be
considered.  Do not use this synthetic M3 result to authorize frozen or
production measurement.

### 19.10 Historical Handoff (2026-08-11, superseded)

Sections 19.8 and 19.9 describe superseded probes and must be read as
historical records.  The v10 statement below was also withdrawn after
independent re-audit; it is retained only to explain the historical claim.

```text
M1 structural candidate gate                 PASS
M2 clean-room role candidate reachability   PASS (72/72 oracle)
M3 real A/B selector safety                 WITHDRAWN (v10 claim)
shipping configuration                        rule_only
```

The v10 artifacts are:

```text
examples/role_corpus_v6_train.jsonl
examples/role_selector_tune_v7.jsonl
examples/role_selector_holdout_v10.jsonl
docs/reports/v2-p4-107-role-selector-v10.md
docs/reports/v2-p4-107-role-selector-v10.json
docs/evaluation/receipts/role-selector-holdout-v10.receipt.json
```

The run used the real `MorphologyEncoder` arm and a locally cached Japanese
BERT arm, identical candidate sets, budgets, and seed set (0/1/2), with
typed candidates generated from the input-side rule output rather than gold
labels.  The boundary manifest and receipt were authenticated before
holdout rows were read.  Every arm and seed had a positive gated gain,
zero gated break, non-zero gate-open count, and parse/validate/grounding
success.  The report records per-seed content, logic, role-F1, gate reasons,
and checkpoint hashes.

This is a bounded synthetic role-safety result, not a general Japanese
accuracy result.  It does not authorize model shipping, frozen evaluation,
consumed internal reuse, or blind-v3 access.  The next task is P4-108: create
a fresh, independently reviewed internal evaluation with a new dataset hash.
Keep `rule_only` until that evaluation and a subsequent selector measurement
pass the same fail-closed gates.

### 19.11 Historical correction before approved v19 (2026-08-11)

The M3 v10 pass claim in 19.10 is withdrawn.  The underlying v10 corpus had
210 train rows and violated the template-frequency contract.  The subsequent
v16, v17, and v18 probes were separately sealed; each selector attempt failed
its safety gate and has a failed one-shot receipt.  None is an accepted M3
result, and none may be reopened or retried.

At that point M1 and M2 remained accepted and M3 was **unmet**.  A future redesign
requires explicit independent review before creating another holdout.  Until
then, `rule_only` remains the only shipping configuration, and no frozen,
internal, or blind artifact may be used to tune the selector.

The post-v18 train/tune-only diagnostic found no safe B threshold in any seed:
the best tune content was 92.86% with four breaks in seeds 0/1 and 91.43% with
four breaks in seed 2 (minimum breaks 4/3/3).  A had break-free thresholds but
only the unchanged 28.57% baseline.  This run did not open a holdout.  Treat
these numbers as redesign evidence, not as an M3 measurement; an ambiguity or
margin gate and candidate-reachability proof are required before a new
one-shot holdout is even considered.

A train/tune-only margin sweep (thresholds 0.30–0.9999, margins 0.00–0.30)
did not change B's minimum break counts.  It remains diagnostic evidence only;
do not wire the margin scorer into shipping or claim M3 from it.

The next candidate-generation correction is input-clause locality: a
normalized predicate and its proposed value must be visible in the same input
clause before a role relabel/injection candidate is emitted.  This prevents a
subject from an earlier clause being reused for a later conclusion.  After the
correction, the v18 train/tune-only diagnostic is break-free for all six
arm/seed runs (A: 100/100/97.14%; B: 100/100/98.57%).  An in-memory audit of
the v19 generator found 490/490 typed-candidate reachability, 70 rows per
role, 280/70/70/70 splits, maximum template count 9, zero root/AST/predicate
overlap, and zero protected-artifact reads.  These facts do not authorize a
new holdout; independent review and explicit approval remain required.

The v19 generator defaults to a no-write dry-run and refuses materialization
unless both `--materialize` and `--approve-new-holdout` are supplied.  The
approved v19 result and current M1/M2/M3 status are recorded in §19.12.

### 19.12 Current handoff after approved v19 M3 (2026-08-11)

The user explicitly approved creation of the v19 holdout and one measurement.
The authenticated one-shot run is complete and passed:

```text
v19                         490 rows (280 train / 70 candidate-dev / 70 tune / 70 holdout)
rule-only holdout           20/70 = 28.6%
A seeds 0/1/2               70/70, 69/70, 70/70; fix 50/49/50; break 0
B seeds 0/1/2               70/70 each; fix 50 each; break 0
parse/validate/grounding    100% for every gated arm/seed
receipt/report              complete / pass
```

M1, M2, and M3 are accepted for this bounded role-candidate safety slice.
This is not a general Japanese accuracy claim and does not authorize replacing
`rule_only`, opening frozen/internal/blind data, or reusing consumed holdouts.
Any production selector decision requires a separate approval and the same
three-seed zero-break gate on a semantically diverse held-out set.

### 19.13 Current handoff after M4 structural candidate closeout (2026-08-11)

P4-109 / M4 is complete for the bounded structural-candidate track. The
versioned v2 artifacts are authenticated:

```text
train 60 / candidate-dev 14 / tune 12 / sealed holdout 34
operations: exception_priority, quantification
candidate reachability: 86/86
split overlap: root 0, AST family 0, predicate 0
rule-only holdout: content 15/34, logic 22/34
A seeds 0/1/2: content 29/34, fix 14, break 0 (all)
B seeds 0/1/2: content 29/34, fix 14, break 0 (all)
parse/validate/grounding: 100% on every gated arm/seed
receipt/report: complete / pass
```

The authoritative artifacts are
`docs/reports/v2-p4-109-structural-selector-v2.json` and
`docs/evaluation/receipts/structural-selector-holdout-v2.receipt.json`.
The v1 corpus remains a failed preflight artifact and must not be promoted.
The role-authentication table now recognizes the v2 train split name
`structural_v2_corpus_v1_train`; this is a compatibility mapping for the
already sealed artifact, not permission to rewrite its metadata.

M4 is bounded evidence that two explicit structural operations can be proposed
and selected safely. It does not establish general Japanese accuracy and does
not authorize replacing `rule_only`, opening frozen/internal/blind data, or
retrying the holdout. Next work is a fresh, semantically diverse candidate
slice with the same independent review, input-grounding audit, one-shot
receipt, and three-seed zero-break gate.

### 19.14 Current handoff after M5 fresh internal safety (2026-08-11)

P4-108 / M5 passed exactly once on the new, versioned internal package:

```text
dataset                       fresh-internal-safety-20260811-v2
rows                          320
rule-correct                  300
conservative overrides        20
fixes                         20
breaks                         0
net gain                      +20
zero-break upper bound        0.9936% (< 1%)
four-axis boundary overlap    0 on train / existing-dev / frozen
receipt                       claimed before scoring; consumed, no retry
report                        aggregate-only, release decision approved
```

Authoritative artifacts:
`examples/evaluation_v2/fresh-internal-v2/internal_test.manifest.json`,
`examples/evaluation_v2/fresh-internal-v2/materialization-audit.json`,
`docs/evaluation/internal-test-v3/receipts/`, and
`docs/reports/v2-fresh-internal-v2-release.json`.

The earlier `fresh-internal-v1` draft failed alternative-row coverage during
preflight and is quarantined; it must not be measured. The historical 496-row
internal set remains consumed. M5 does not authorize production override,
blind-v3 access, or blind-v4 measurement; shipping remains `rule_only`.

### 19.15 Current handoff after M6 blind-v4 measurement (2026-08-11)

P4-110 / M6 has completed its single blind-v4 measurement. The package is a
new controlled-domain slice, not a reopening of blind-v3 or any consumed set:

```text
dataset                       kotowake-blind-v4-limited-domain-20260811-v1
rows                          350 (L0-L6: 50 each; L0 14.3%)
template maximum              5/350 = 1.43%
fixed configuration           rule_only
parse / valid                 345/350 / 345/350
exact content                 40/350 = 11.4%
receipt                       complete, one-shot, no retry
pilot / release               not approved
```

The public sidecar exposes only IDs, capability labels, and template counts.
Gold is sealed; the plaintext source and key were outside the repository during
sealing. The source was independently mechanically reviewed in a separate
session; this is not equivalent to broad human annotation. The result is
therefore evidence that the current `rule_only` release candidate is not ready
for general or pilot release, despite the custody contract passing. Keep
shipping as `rule_only` and do not mine this blind package's failures into
training or retry the receipt.

Authoritative artifacts:
`docs/reports/v2-p4-110-blind-v4.json`,
`examples/blind_v4/kotowake-blind-v4-20260811-v1.manifest.json`,
`examples/blind_v4/blind-v4.public.metadata.json`, and
`docs/evaluation/blind-v4/receipts/`.

## 20. Active Research Directive (2026-09-09)

The owner authorized a strategic reset: choose the shortest route toward a
learnable semantic reasoning system and document the plan first. This section
and `kotowake-research.1` replace old milestone sequencing and model routing
for new research. Sections 0-19 remain historical architecture and evidence,
with their safety and protected-data custody rules retained.

### 20.1 Direction and precedence

The research question is whether learned, typed, reusable meaning operations
and answer-level marginalization improve unseen-composition answers under a
matched data/compute budget. Do not expand a handwritten dictionary as the
main research path. Do not assume Japanese structure or a vector architecture
has already proved a small-model advantage.

Read in this order:

1. The owner's latest explicit instructions.
2. AGENTS.md safety/custody rules and this active section.
3. [Research plan](docs/v3/research-plan.md).
4. [Active task board](docs/v3/tasks.md) and the named R-task contract.
5. [Implementation playbook](docs/v3/low-effort-playbook.md).
6. [Existing mathematics](docs/v3/mathematical-core.md), only for reused APIs.
7. Old M-cards and v2 roadmaps as historical contracts/results.

The old M2 -> M3 -> M4 -> M5 acceptance chain is NOT a dependency of R1-R5.
This is not retroactive acceptance of M2 or M3. The old bans on direct-answer
models do not prohibit a matched research baseline; such a baseline is not
the trace-grounded product route.

### 20.2 Assets and boundaries

- M0 types/evidence and M1 exact finite-table inference are reusable reference
  assets. Preserve their existing semantics and tests when importing them.
- M1 is a bounded oracle, not a commitment to exhaustive large-world inference.
- M2 representation comparisons and M3 handwritten enumeration/ranking are
  off the critical path. Reuse only needed, independently checked components.
- New implementation uses an isolated experimental namespace with a task
  allowlist. No silent changes to M0/M1, v2, old fixtures, or historical results.
- No frozen/blind/internal/consumed evaluation access or gold mining.
- No secret capture, paid API runs, publication, or release-default changes
  without their existing explicit authority.
- Start with git status; preserve unrelated edits and untracked user files.
  Stage explicit intended paths only. Do not stage mode/line-ending-only churn.
- No physical deletion is needed for this reset. Supersede active instructions
  and preserve historical evidence; any later deletion needs exact targets and
  a recoverable source.

### 20.3 Semantic invariants for the new connection

Interpretations are alternatives, not independent evidence. Compute an answer
inside each interpretation with its own normalization, then combine answers in
a shared typed answer space. Never use raw partition functions as parser
confidence. Preserve missing-candidate or uncomputed mass explicitly.

Distinguish entity/name/concept, directional roles, scope, equality and
membership. N/T/F/B represent evidence states, not calibrated real-world truth.
Known absence of evidence is N, not an unconstrained uniform distribution.
Conflicting evidence may be B; it is not automatically an unsatisfiable graph.
Same-source repetitions must not invent independent evidence. Trace describes
the computation conditional on the interpretation, not proof that parsing is
correct. M1 dependence-group restrictions remain in force.

Only role-preserving enumeration order is freely exchangeable. A particular
TPR/VSA or noncommutative vector product is not required by the research plan.

### 20.4 Current work and responsibilities

The owner authorized implementation with Astra/medium. Independently reviewed
R1-A/B complete the bounded injected-meaning-to-answer connection; see the
[R1-B result](docs/v3/tasks/R1-B-semantic-compiler-result.md).
The [R2 controlled pilot](docs/v3/tasks/R2-contrastive-data-result.md) has 64
independent world families and a sealed comparison specification. The
[R3 first learned pilot](docs/v3/tasks/R3-learning-result.md) is complete as an
experiment, with hypothesis HOLD: top1/mixture abstained on every evaluation
row; direct answered 10/576 repeated-seed observations with 2 errors.
This is not a product or general Japanese success. R4/R5 remain uncompleted.
Use data/v3/r2/v2 with the trusted manifest SHA in the R2 result. Never provide
gold world/proposal inventory to model evaluation inputs or use oracle misses
to repair a model's runtime route. Preserve data/v3/r3/run-1 and its source
fingerprint; do not retune/retrain this measured run. Next, if authorized, design
one train/dev_tune-only input-learning diagnostic, not solver scaling or release.

Astra handles research design and mathematical decisions. The owner's latest
instruction replaces the former Opus-only implementation routing with
Astra/medium for the fixed implementation unit.
Review is independent of implementation and expected-value authorship; it
need not be a human checkpoint. A designer must not self-certify Japanese
gold merely because generated graphs execute.

The implementer chooses ordinary engineering details within the allowlist.
Unspecified probability semantics, changed meanings, tolerances, thresholds,
or expected values return to the designer with one precise question. Do not
silently redesign these after a failed run. Preserve old results when revising
an experiment. Do not keep revising contracts without a measurable experiment.

### 20.5 Verification and claims

Python runs in WSL2, not Windows Python:

```powershell
wsl.exe -d Ubuntu-22.04 --cd /mnt/c/dev/kotowake -- .venv/bin/python -m pytest -q tests/v3
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\test-all-wsl.ps1
git diff --check
git diff --name-only
```

Docs-only work requires link/content/diff checks, not a new training or test
run. Implementation requires targeted and full official WSL2 tests.

Report fixtures, learned performance, semantic review, calibration, and product
readiness separately. A scripted meaning-input demo is not Japanese parsing.
R3 must report coverage, selective error, clarification, unseen-family metrics,
and compute alongside accuracy. Passing local tests is not release authority.

---

## 21. Hybrid Directive (2026-11-17)

On 2026-11-17 the owner stated the goal as a system one can converse with
normally, and approved a hybrid: a pretrained local LLM carries the
conversation, and the KOTOWAKE logic core is the verified memory and reasoning
component. This section supersedes the conflicting parts of §15 and §20 for new
work. Earlier sections remain as history and keep their safety and custody
rules. The direction document is
[docs/v3/hybrid-direction.md](docs/v3/hybrid-direction.md).

### 21.1 What was approved

- Conversation quality equal to the base LLM. It is not claimed to exceed it.
- Logical accuracy aimed at the best of the class that runs on a 12 GB GPU:
  multi-step inference, consistency with taught facts, and asking for missing
  premises instead of guessing. This is a target to be measured, not a result.
- Not approved by this directive: claiming best-in-class general conversation,
  paid API runs, publication, model or dataset downloads, opening sealed
  evaluations. These stay owner decisions.

### 21.2 What this supersedes

- §15 "Do not build a general Japanese chatbot": general conversation is now
  in scope, delivered by the pretrained LLM.
- §15 "Do not let the model answer directly without JIR/AST/Trace": this now
  binds answers about taught facts and rules only. Small talk and general
  topics may be answered by the LLM directly, and such replies must be
  distinguishable from core-verified answers.
- The 0.1B-0.3B from-scratch limit: pretrained local LLMs that fit in 12 GB may
  be used for conversation and for rewriting text into typed meaning.
- The self-trained reader line (R3 through R3-K) leaves the critical path and
  is kept as a comparison. R3-K stays DRAFT and on hold; do not consume
  `dev_eval` for it without a new owner decision.

### 21.3 What stays in force

- The logic core is not learned, is deterministic, and returns a trace.
  Unknown, contradiction and estimates are not collapsed into one label.
- Answers about taught facts and rules go through the core and state nothing
  that is absent from the trace.
- Custody rules (§20.2), WSL2 verification (§20.5), review independent of the
  implementer, and no silent change of contracts, thresholds or expected values.

### 21.4 Current work

The first unit is [H1](docs/v3/tasks/H1-llm-alone-vs-hybrid.md): the same local
LLM answering alone versus rewriting into typed meaning for the core. It ran
on 2026-12-06 as an exploratory pilot (one model, gemma-4-E4B; 200 synthetic
small-world questions): the per-sentence hybrid behaved correctly on 191, the
best LLM-alone condition on 159, and the pre-fixed rule says continue. See the
[result](docs/v3/tasks/H1-llm-alone-vs-hybrid-result.md) for its limits; it has
no independent review.

On 2026-12-08 the owner allowed a second reader from another model family, the
JFLD download, the dialogue evaluation as proposed, and a commit of the work.
[H1-C](docs/v3/tasks/H1-C-cross-model-check-result.md) (Qwen3-8B as the second
reader) caught 2 of the 15 ownership reversals where 8 were needed: revisit.
[H3](docs/v3/tasks/H3-dialogue-result.md) (80 scripted dialogues with facts,
corrections and follow-up questions; 120 checkpoints) scored 120 for the hybrid
against 63 for the stronger LLM-alone arm, with 0 against 17 silent wrong
answers: continue. [H2](docs/v3/tasks/H2-jfld-external-result.md) measured
300 problems of the public JFLD test once: on D3 the hybrid scored 45.8%
against 64.2% for the same LLM reasoning alone, so the pre-fixed rule says
revisit; with the gold formulas the core answers 290 of 300, so the gap comes
from the rewriting. All three are exploratory, use one base model
(gemma-4-E4B) and have no independent review. What to measure next is the
owner's decision. Sending load to locally running LLM servers, and stopping or
starting them, still needs the owner's go-ahead each time.
