# Corpus Audit (P4-090)

- total records: **3423**

## Records by corpus tier

| tier | count |
|---|---|
| dev_eval | 471 |
| quarantine | 2952 |

## Records by tier and source split

| tier | split | count |
|---|---|---|
| dev_eval | dev_eval | 471 |
| quarantine | dev_tune | 527 |
| quarantine | train | 2425 |

## Integrity violations

| check | count |
|---|---|
| multiline / bundle violations | 0 |
| duplicates (normalized) | 6 |
| generator == judge model | 3423 |
| unresolved ast_family_id | 0 |

## Why records remain quarantined

| reason | count |
|---|---|
| `human_review_pending` | 2952 |
| `duplicate` | 4 |

## Split family overlap

train / dev_eval / frozen_eval の重なりは検出されなかった。

## Manual review sample

以下は人手レビューの対象候補（quarantine から決定的に抽出）。

- `cand-003ec5766199a987`
- `cand-006e09f0ff9bb3c7`
- `cand-008589690644922e`
- `cand-008f6141e8c94ace`
- `cand-00996a19800b5b88`
- `cand-00b6e466d4e7deb7`
- `cand-00d42f0a225f2161`
- `cand-00d99e6f3629ecdf`
- `cand-00e1adbd67097f49`
- `cand-00fc4db68e6134cb`

---

受理率は意味的正しさを測らない。この報告は tier とその理由を示すものであり、
`train` に上がった件数を成果として読んではならない。
