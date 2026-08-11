# Role-coverage train supplement v1 (2026-08-11)

The four quarantine probes were reviewed by a Japanese-speaking human reviewer.
The reviewer confirmed these intended roles:

```text
適合  規格Z       対象
封印  監査員      主体
寄託  資料庫      相手
移行  新環境Z     方向
```

The reviewed rows were promoted to
`examples/v2_corpus_train_rolecov_v1.jsonl` with:

```text
corpus_tier   train
review_status approved
review_method human_user_japanese_speaker
source_split  train_rolecov_v1
```

This is a separate supplement.  It does not overwrite or silently merge into
`v2_corpus_train_v5.jsonl`.  The original quarantine artifact remains intact,
and the promotion script rechecks parse/validation, held-out overlap, and
predicate overlap with active train before writing the supplement.

## Next gate

Materialize a new, versioned combined train package only after auditing this
supplement together with train_v5.  Then measure the role arbiter on held-out
data.  Do not train A/B or touch internal/blind/frozen evaluation in this unit.
