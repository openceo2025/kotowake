# KOTOWAKE v2 Task Board

Codex で扱いやすいよう、各タスクは「1コミットで完結できる単位」に分ける。
重い領域である大量データ作成と論理能力拡張は、足場が揃ってから capability ごとに進める。

## Status Legend

```text
TODO      未着手
DOING     作業中
DONE      完了
BLOCKED   外部判断または設計決定待ち
```

## Phase 0: v2 Scaffold

```text
DONE  V2-000  v2 architecture docs and branch
DONE  V2-010  canonical AST schema and JIR -> AST conversion
DONE  V2-020  serializable Trace schema
DONE  V2-030  v2 dataset schema and JSONL helpers
DONE  V2-040  AST/logic-result/Trace evaluator scaffold
DONE  V2-050  tokenizer adapter interface
DONE  V2-060  KOTOWAKE logical lexicon
DONE  V2-070  small golden smoke set
```

## Phase 1: Thin Vertical Slice

```text
DONE  V2-100  JIR input -> AST -> logic -> Trace -> rendered answer smoke CLI
DONE  V2-110  v2 evaluator CLI over JSONL examples
DONE  V2-120  AST slot metrics in CI tests
DONE  V2-130  Trace-grounded renderer contract tests
```

## Phase 2: Heavy Areas

```text
DONE  V2-200  golden set expansion to 50-100 high-quality examples
DONE  V2-201  v2 authoring gate CLI for parse/validate/logic/Trace-grounding
DONE  V2-202  experimental template candidate generator
DONE  V2-210  logic capability ladder L0-L6 definition
DONE  V2-211  L3 Datalog-style variables and unification
DONE  V2-220  LLM-assisted candidate generation with validation filters
DONE  V2-221  external candidate JSONL validation filters
DONE  V2-230  NN candidate parser/ranker
DONE  V2-231  v2 JSONL -> natural-to-JIR training pair export
DONE  V2-232  optional seq2seq model training/evaluation scaffold
DONE  V2-240  Trace-grounded neural verbalizer
DONE  V2-250  L4 quantifiers and focus operators
DONE  V2-260  L5 stratified negation and closed scopes
DONE  V2-270  L6 constraint and solver integration
```

## Phase 3: Quality Scaling Loop

Phase 3 は、v2 の骨格を実用的な開発ループへ育てる段階。
主眼は「大量に作る」より先に、評価・データ審査・論理拡張・自然文変換を
同じ回路で反復できるようにすること。

```text
DONE  V2-300  Phase 3 task board and acceptance gates

DONE  V2-310  capability-split evaluation report CLI
DONE  V2-311  regression snapshot command for golden/pipeline/model metrics
DONE  V2-312  failure bucket reporter for parse/validate/logic/grounding errors

DONE  V2-320  JIR coverage taxonomy for Japanese logical expressions
DONE  V2-321  curated L0-L6 golden expansion to 200 examples
DONE  V2-322  LLM candidate prompt packs by capability and operator
DONE  V2-323  candidate review queue with accept/reject/rewrite records
DONE  V2-324  natural-to-JIR pair export with split/version metadata

DONE  V2-330  rule-based Japanese-to-JIR bridge expansion for core particles
DONE  V2-331  sentence-final modality normalizer for negation/unknown/presumption/obligation
DONE  V2-332  omission and hole proposal format for missing subject/object recovery
DONE  V2-333  parser candidate merging between rule bridge and NN ranker

DONE  V2-340  backward missing-premise search for rule conclusions
DONE  V2-341  contradiction explanation with competing derivation traces
DONE  V2-342  L6 typed constraint registry and unit/date normalization
DONE  V2-343  constraint-backed rule diagnostics for unknown solver results

TODO  V2-350  multi-turn dialogue state add/query/update flow
TODO  V2-351  missing-premise question generation from logic holes
TODO  V2-352  contradiction-driven clarification flow

TODO  V2-360  tiny natural-to-JIR baseline training run and report
TODO  V2-361  NN candidate ranker evaluation on reviewed candidates
TODO  V2-362  Trace-grounded verbalizer baseline evaluation report

TODO  V2-370  end-to-end natural input CLI through candidates/validator/logic/renderer
TODO  V2-371  example notebook or script for full QA-to-trace workflow
TODO  V2-372  Phase 3 documentation refresh and next-phase proposal
```

## Phase 3 Acceptance Gates

Phase 3 tasks should improve at least one of these measurable gates:

```text
Data:
  accepted golden examples increase without lowering validation quality.

Parser:
  natural Japanese inputs produce valid JIR/AST candidates with explicit holes
  instead of silent wrong certainty.

Logic:
  every new inference behavior has deterministic tests and trace records.

Dialogue:
  unresolved facts, contradictions, and missing premises become explicit user-facing
  questions or explanations.

Model:
  NN experiments are evaluated by AST slots, logic result, and Trace faithfulness,
  not only token loss.

End-to-end:
  natural input must pass through JIR/AST and Trace before an answer is accepted.
```

## Commit Rule

Each implementation turn should state which task IDs it advances.
Commits should avoid mixing:

```text
schema changes
logic behavior changes
data changes
model experiments
```
