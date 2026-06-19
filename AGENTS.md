# AGENTS.md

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
