# V2 Data Authoring

KOTOWAKE v2 の学習・評価データは、自然文と JIR を人間または LLM が候補として作り、
必ず deterministic pipeline の品質ゲートを通してから JSONL に落とす。

Accepted examples contain:

```text
natural input
target JIR
canonical AST
logic result
proof trace
trace-grounded answer
metadata
```

Use the authoring CLI:

```bash
python3 -m kotowake.v2.authoring \
  --preset seed \
  --output /tmp/kotowake_seed.jsonl \
  --fail-on-reject
```

Candidate files from a human authoring pass or an LLM pass can be filtered with:

```bash
python3 -m kotowake.v2.authoring \
  --input candidates.jsonl \
  --output accepted.jsonl
```

Candidate JSONL rows may use either shape:

```json
{"id":"case-001","input":"自然文","target_jir":"事実 F1: ...","metadata":{}}
{"example_id":"case-002","natural":"自然文","jir":"事実 F1: ..."}
```

The CLI rejects examples that fail any of:

```text
JIR parse
JIR validation
AST conversion
logic execution
Trace-grounded rendering
```

LLM-assisted candidate generation is available through an OpenAI-compatible
chat API wrapper.  The LLM is only a candidate generator; accepted examples are
still produced by the deterministic authoring gate.

DeepSeek V4 Pro example:

```bash
export DEEPSEEK_API_KEY=...

python3 -m kotowake.v2.llm_candidates \
  --model deepseek-v4-pro \
  --base-url https://api.deepseek.com \
  --count 20 \
  --capability L5 \
  --focus "閉世界と未証明条件" \
  --output candidates_llm.jsonl \
  --accepted-output accepted_llm.jsonl \
  --report-output report_llm.json \
  --fail-on-reject
```

For offline testing or manually saved model output, use `--response-file`:

```bash
python3 -m kotowake.v2.llm_candidates \
  --response-file llm_response.json \
  --output candidates_llm.jsonl \
  --accepted-output accepted_llm.jsonl \
  --report-output report_llm.json
```

The LLM response must be JSON with this shape:

```json
{
  "candidates": [
    {
      "id": "llm-001",
      "input": "自然日本語入力",
      "target_jir": "事実 F1: ...",
      "metadata": {"capability": "L4"}
    }
  ]
}
```

This is the expected entrypoint for heavy data work:

```text
hand-written cases
LLM-generated candidates
template-generated candidates
        ↓
authoring gate
        ↓
v2 JSONL
        ↓
evaluation / training / regression tests
```

Current preset:

```text
seed
  L0 fact / negation / unknown
  L1 rule / missing premise
  L2 exception / priority
  L3 variable rule
```

The preset is not the final golden set. It is a smoke corpus for checking that
the authoring gate works before expanding to 50-100 curated examples.

The first expanded hand-written candidate set is:

```text
examples/v2_candidates_l0_l3.jsonl
```

The accepted, fully materialized v2 golden set is:

```text
examples/v2_golden_expanded.jsonl
```

It covers L0-L3 with facts, word-order variation, negation, unknown,
presumption, modality, rules, chaining, missing premises, exceptions,
priority, conflicts, and Datalog-style variable rules.

L4/L5 logic-regression candidates and accepted examples are separated here:

```text
examples/v2_candidates_l4_l5.jsonl
examples/v2_golden_l4_l5.jsonl
```

They cover finite-domain `存在` / `全称`, exclusive focus (`only`),
closed-world declarations, and safe negation-as-failure (`未証明`).

L6 constraint-regression candidates and accepted examples are:

```text
examples/v2_candidates_l6.jsonl
examples/v2_golden_l6.jsonl
```

They cover numeric comparison, date comparison, duration checks, set membership,
and cardinality constraints.  Accepted examples include `solver_evaluation`
Trace records.

Phase 3 curated 200-example candidates and accepted examples are:

```text
examples/v2_candidates_phase3_200.jsonl
examples/v2_golden_phase3_200.jsonl
```

They cover L0-L6 in one file and are generated deterministically by:

```bash
python3 -m kotowake.v2.phase3_cases \
  --limit 200 \
  --candidates-output examples/v2_candidates_phase3_200.jsonl \
  --golden-output examples/v2_golden_phase3_200.jsonl \
  --fail-on-reject
```

Experimental template generation can be used to produce candidate pairs before
the authoring gate:

```python
from kotowake.data.generator import generate_jir_natural_pairs

pairs = generate_jir_natural_pairs(1000, seed=42)
```

Generated pairs are candidates, not accepted training examples. Convert or wrap
them as authoring candidates and pass them through `kotowake.v2.authoring`
before using them as v2 data.

Review LLM or generated candidates with explicit accept/reject/rewrite records:

```bash
python3 -m kotowake.v2.review_queue \
  --candidates candidates.jsonl \
  --decisions review_decisions.jsonl \
  --accepted-output accepted.jsonl \
  --report-output review_report.json \
  --fail-on-pending
```

Decision rows:

```json
{"id":"case-001","action":"accept","reason":"clean"}
{"id":"case-002","action":"reject","reason":"wrong predicate"}
{"id":"case-003","action":"rewrite","target_jir":"事実 F1: ...","reason":"fixed role"}
```

Export accepted v2 examples to natural Japanese -> JIR training pairs:

```bash
python3 -m kotowake.v2.export_pairs \
  --data accepted.jsonl \
  --output train_pairs.jsonl \
  --dataset-version phase3-200 \
  --split-ratio 80,10,10
```

The exporter canonicalizes statement IDs by default so model training does not
learn arbitrary example-local IDs as semantic content.  Each row includes
`split`, `dataset_version`, `capability`, and `operator` metadata.
