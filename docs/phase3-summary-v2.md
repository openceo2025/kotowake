# Phase 3 Summary

KOTOWAKE v2 Phase 3 は、品質を測りながら増やすための反復回路を作る段階として完了した。
主な成果は、データ作成、候補レビュー、自然文入力、論理実行、Trace-grounded 出力を
同じ検証ゲートに通せるようにしたことである。

## Completed Scope

Phase 3 の完了範囲:

```text
V2-300  Phase 3 task board and acceptance gates
V2-310  capability-split evaluation report CLI
V2-311  regression snapshot command
V2-312  failure bucket reporter
V2-320  JIR coverage taxonomy
V2-321  curated L0-L6 golden expansion to 200 examples
V2-322  LLM candidate prompt packs
V2-323  candidate review queue
V2-324  natural-to-JIR pair export
V2-330  rule-based Japanese-to-JIR bridge expansion
V2-331  sentence-final modality normalizer
V2-332  omission and hole proposal format
V2-333  parser candidate merging
V2-340  backward missing-premise search
V2-341  contradiction explanation
V2-342  L6 typed constraint registry
V2-343  constraint-backed rule diagnostics
V2-350  multi-turn dialogue add/query/update flow
V2-351  missing-premise question generation
V2-352  contradiction-driven clarification flow
V2-360  tiny natural-to-JIR baseline report
V2-361  reviewed candidate ranker evaluation
V2-362  Trace-grounded verbalizer baseline report
V2-370  natural input E2E CLI
V2-371  QA-to-Trace workflow example
V2-372  Phase 3 documentation refresh and next-phase proposal
```

## Current Gates

Canonical regression snapshot:

```bash
python3 -m kotowake.evaluation.snapshot \
  --data examples/v2_golden_phase3_200.jsonl
```

Current Phase 3 golden set:

```text
total: 200
parse_ok: 200
valid_ok: 200
content_match: 200
pipeline parse_ok: 200
pipeline valid_ok: 200
pipeline grounded: 200
query_count: 192
```

Full test suite:

```bash
python3 -m pytest
```

Last verified result:

```text
226 passed
```

## Main Workflows

Run a complete natural input E2E path:

```bash
python3 -m kotowake.v2.e2e \
  --input '太郎が資料を確認した。' \
  --format json
```

The output exposes:

```text
selected JIR candidate
AST
logic_result
Trace
rendered answer
accepted flag
holes
```

Render a full QA-to-Trace example:

```bash
python3 examples/v2_qa_to_trace_workflow.py \
  --example-id phase3-l1-001 \
  --output docs/reports/v2-371-qa-to-trace-workflow.md
```

Run the natural-to-JIR baseline:

```bash
python3 -m kotowake.models.baseline \
  --data examples/v2_golden_phase3_200.jsonl \
  --train-ratio 0.2 \
  --output-report docs/reports/v2-360-tiny-natural-to-jir-baseline.md \
  --output-predictions docs/reports/v2-360-tiny-natural-to-jir-predictions.jsonl
```

Evaluate parser candidates through the ranker:

```bash
python3 -m kotowake.v2.ranker_eval \
  --data examples/v2_golden_phase3_200.jsonl \
  --candidates docs/reports/v2-360-tiny-natural-to-jir-predictions.jsonl \
  --output-report docs/reports/v2-361-ranker-eval.md \
  --output-ranked docs/reports/v2-361-ranker-ranked.jsonl
```

Evaluate Trace-grounded answer generation:

```bash
python3 -m kotowake.v2.verbalizer_baseline \
  --data examples/v2_golden_phase3_200.jsonl \
  --queries-only \
  --output-candidates docs/reports/v2-362-verbalizer-baseline-candidates.jsonl \
  --output-ranked docs/reports/v2-362-verbalizer-baseline-ranked.jsonl \
  --output-report docs/reports/v2-362-verbalizer-baseline.md
```

## Observed Baselines

Natural-to-JIR tiny baseline:

```text
eval_total: 160
parse_ok: 160/160
valid_ok: 160/160
content_match: 0/160
predicate_accuracy: 0.065
role_f1: 0.015
truth_value_accuracy: 0.237
```

This is intentionally a floor, not a satisfactory parser.  It proves the
current deterministic rule bridge is too weak for Phase 3 L1-L6 natural inputs.

Reviewed candidate ranker evaluation over the baseline predictions:

```text
total: 160
top1_parse_ok: 160/160
top1_valid_ok: 160/160
top1_grounded: 160/160
top1_content_match: 0/160
top1_logic_result_match: 0/160
top1_role_f1: 0.015
```

Trace-grounded verbalizer baseline:

```text
total: 192
top1_grounded: 192/192
top1_exact_match: 182/192
```

The output layer is much healthier than the natural input layer.  The next
large gains should come from parser/candidate generation, not answer rendering.

## Remaining Technical Risk

The main weak point is natural Japanese -> JIR for compound QA:

```text
書類が承認済なら処理可能である。書類は承認済である。処理可能か？
```

The symbolic pipeline handles the corresponding JIR correctly, but the rule
bridge does not yet parse that natural form into the required fact/rule/query
structure.  Phase 3 therefore ends with a working E2E architecture, not with a
strong natural parser.

Other remaining risks:

```text
candidate generation quality is not high enough without curated or LLM help
reviewed candidate datasets are still small
natural parser holes are explicit but not yet resolved through rich dialogue
constraint support is useful but narrow
NN parser training scaffold exists but has not produced a reliable parser
```

## Phase 4 Proposal

Phase 4 should focus on parser quality and data scale while preserving the
JIR/AST/Trace contract.

Recommended task groups:

```text
P4-100  Natural parser expansion for conditional/rule/question Japanese
P4-110  LLM-assisted candidate generation run for L1-L6 hard inputs
P4-120  Human/LLM review pass to build a 500-1000 example accepted set
P4-130  Candidate ranker repair loop using failure buckets
P4-140  Small NN parser experiment with ranker-selected candidates
P4-150  Dialogue clarification loop for hole answers and corrected updates
P4-160  Constraint library expansion with date, number, set, and string types
P4-170  Phase 4 regression snapshot and release report
```

The key Phase 4 success metric should not be token loss.  It should be:

```text
natural input -> valid JIR/AST candidate -> correct logic result -> grounded answer
```

Measured by:

```text
top1_content_match
top1_logic_result_match
role_f1
truth_value_accuracy
hole rate
Trace grounding rate
```

## Decision

Phase 3 is complete.  The repo now has enough infrastructure to run a logical
performance improvement loop:

```text
generate candidates
review/filter
rank through deterministic gates
inspect failure buckets
repair parser/logic/data
rerun snapshots
```

The next phase should use that loop to improve the natural Japanese input layer
instead of broadening the symbolic core prematurely.
