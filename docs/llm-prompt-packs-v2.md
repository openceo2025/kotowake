# V2 LLM Prompt Packs

LLM は教師ではなく候補生成器として使う。Prompt pack は capability/operator ごとに
候補 JSONL を生成させ、その後 `kotowake.v2.authoring` で採用可否を決めるためのもの。

Render packs:

```bash
python3 -m kotowake.v2.prompt_packs --format markdown
```

Write one Markdown file per pack:

```bash
python3 -m kotowake.v2.prompt_packs --output-dir prompts/v2
```

Filter by capability:

```bash
python3 -m kotowake.v2.prompt_packs --capability L6 --format markdown
```

Rules for all packs:

```text
Return JSONL only.
Do not output final answers.
Do not output raw AST JSON.
Use Japanese-readable JIR.
Every generated row must include metadata.capability and metadata.operator.
Every candidate must pass the authoring gate before it becomes training data.
```
