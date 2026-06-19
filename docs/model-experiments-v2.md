# V2 Model Experiments

The model layer is optional. It must remain an input/output translator around
the symbolic core, not the primary reasoner.

Install optional dependencies only when running model work:

```bash
pip install -e '.[nlp,ml]'
```

Recommended flow:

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
python3 -m kotowake.v2.ranker \
  --candidates nn_candidates.jsonl \
  --data accepted.jsonl \
  --output ranked.jsonl \
  --fail-under-top1-content 0.8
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
