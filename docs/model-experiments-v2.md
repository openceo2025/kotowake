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
