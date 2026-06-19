# V2 Model Experiments

The model layer is optional. It must remain an input/output translator around
the symbolic core, not the primary reasoner.

Install optional dependencies only when running model work:

```bash
pip install -e '.[nlp,ml]'
```

Recommended flow:

```bash
python3 -m kotowake.models.baseline \
  --data examples/v2_golden_phase3_200.jsonl \
  --train-ratio 0.2 \
  --output-report docs/reports/v2-360-tiny-natural-to-jir-baseline.md \
  --output-predictions docs/reports/v2-360-tiny-natural-to-jir-predictions.jsonl
```

This CPU-only tiny baseline memorizes training inputs and falls back to the
rule-based bridge for unseen inputs.  It is the floor for later NN parser work:
improvements should beat this report on AST slots and logic-facing validity.

Then prepare train/validation pairs:

```bash
python3 -m kotowake.v2.authoring \
  --input candidates.jsonl \
  --output accepted.jsonl \
  --fail-on-reject

python3 -m kotowake.v2.export_pairs \
  --data accepted.jsonl \
  --output data/train.jsonl

python3 -m kotowake.models.train \
  --data_dir data \
  --output_dir checkpoints/exp01 \
  --epochs 30 \
  --batch_size 8 \
  --vocab_size 4000 \
  --size small \
  --decoder_input_dropout 0.3
```

Training loss is not enough. Evaluate free-running generation:

```bash
python3 -m kotowake.models.evaluate \
  --checkpoint checkpoints/exp01/final_model.pt \
  --data data/val.jsonl \
  --device cuda \
  --limit 50 \
  --show 10
```

The relevant metrics are parse validity, validator cleanliness, AST content
match, role F1, and downstream Trace-grounding. A model that lowers loss but
does not produce valid JIR is not improving KOTOWAKE.

For candidate-based parsing, do not trust the first neural output blindly.
Write multiple candidates per input and rank them through the deterministic
v2 gate:

```bash
python3 -m kotowake.v2.candidate_merge \
  --data accepted.jsonl \
  --model-candidates nn_candidates.jsonl \
  --output merged_candidates.jsonl
```

```bash
python3 -m kotowake.v2.ranker \
  --candidates merged_candidates.jsonl \
  --data accepted.jsonl \
  --output ranked.jsonl \
  --fail-under-top1-content 0.8
```

The merge step adds a `rule-bridge` candidate from the deterministic Japanese
parser and preserves omission `holes` in candidate metadata.

Reviewed candidate ranker evaluation can be written as a report:

```bash
python3 -m kotowake.v2.ranker_eval \
  --data accepted.jsonl \
  --candidates nn_candidates.jsonl \
  --output-report ranker_eval.md \
  --output-ranked ranked.jsonl
```

Nested candidate rows:

```json
{
  "id": "case-001",
  "input": "太郎が出発するか？",
  "expected_jir": "事実 F1: ...",
  "candidates": [
    {"id": "beam-1", "jir": "質問 Q1: ...", "model_score": -1.2},
    {"id": "beam-2", "jir": "事実 F1: ...", "model_score": -2.0}
  ]
}
```

Flat candidate rows are also accepted and grouped by `id`:

```json
{"id":"case-001","candidate_id":"beam-1","predicted_jir":"質問 Q1: ...","model_score":-1.2}
```

With `--data`, expected JIR is joined from the v2 example JSONL.  Without
expected JIR, the ranker still prefers candidates that parse, validate, run
through the logic pipeline, and remain Trace-grounded.

For Trace-grounded answer generation, train on `Trace/logical result -> answer`
pairs instead of `natural input -> free answer` pairs:

```bash
python3 -m kotowake.v2.verbalizer \
  --data accepted.jsonl \
  --output verbalizer_pairs.jsonl \
  --source-format json
```

The `source` field contains only the original input for context, the
`logic_result`, and serialized `trace` records.  It deliberately excludes
`target_jir` and hidden gold reasoning.

Evaluate neural answer candidates with the same Trace-grounding gate:

```bash
python3 -m kotowake.v2.verbalizer_baseline \
  --data accepted.jsonl \
  --queries-only \
  --output-candidates verbalizer_baseline_candidates.jsonl \
  --output-ranked verbalizer_baseline_ranked.jsonl \
  --output-report verbalizer_baseline.md
```

This deterministic baseline rebuilds answers from `logic_result` and Trace
messages only.  A neural verbalizer should be compared against this before
being trusted as an output layer.

```bash
python3 -m kotowake.v2.verbalizer \
  --data accepted.jsonl \
  --candidates answer_candidates.jsonl \
  --report-output verbalizer_report.jsonl \
  --fail-under-grounded 1.0
```

Candidate rows can be flat:

```json
{"id":"case-001","candidate_id":"beam-1","answer":"結論:\n  ...","model_score":-1.0}
```

or nested:

```json
{
  "id": "case-001",
  "candidates": [
    {"id": "beam-1", "answer": "結論:\n  ...", "model_score": -1.0}
  ]
}
```

The top answer is selected by grounding first, exact deterministic match second,
and model score only after those checks.

Current model scaffold:

```text
MorphTokenizer
  fugashi pre-segmentation
  SentencePiece BPE over morpheme-separated text
  JIR reserved symbols protected

KotowakeModel
  small encoder-decoder Transformer
  intended for natural Japanese -> JIR translation

Decoder constraints
  grammar mask
  lightweight syntax mask
```

Do not scale parameter count before the authoring/evaluation gates are stable.

End-to-end natural input must still expose the symbolic route:

```bash
python3 -m kotowake.v2.e2e \
  --input '太郎が資料を確認した。' \
  --format json
```

The result includes the selected JIR candidate, AST, logic result, Trace, and
rendered answer.  If omitted-argument holes are detected, `accepted` is false
and the output is a clarification question rather than a final answer.
