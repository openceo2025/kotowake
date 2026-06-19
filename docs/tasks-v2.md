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
TODO  V2-240  Trace-grounded neural verbalizer
DONE  V2-250  L4 quantifiers and focus operators
DONE  V2-260  L5 stratified negation and closed scopes
TODO  V2-270  L6 constraint and solver integration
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
