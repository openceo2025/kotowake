# QA-to-Trace Workflow: phase3-l1-001

## Natural Input

書類が承認済なら処理可能である。書類は承認済である。処理可能か？

## JIR

```text
事実 F1: 承認済(対象=書類) = 真
規則 R1: もし 承認済(対象=書類) = 真 ならば 処理可能(対象=書類) = 真
質問 Q1: 処理可能(対象=書類) = ?
```

## AST

```json
{
  "facts": [
    {
      "stmt_id": "F1",
      "literal": {
        "atom": {
          "predicate": "承認済",
          "roles": {
            "対象": "書類"
          },
          "modality": null
        },
        "value": "真",
        "mode": "asserted"
      },
      "source_text": "事実 F1: 承認済(対象=書類) = 真"
    }
  ],
  "rules": [
    {
      "stmt_id": "R1",
      "kind": "規則",
      "conditions": [
        {
          "atom": {
            "predicate": "承認済",
            "roles": {
              "対象": "書類"
            },
            "modality": null
          },
          "value": "真",
          "mode": "asserted"
        }
      ],
      "conclusion": {
        "atom": {
          "predicate": "処理可能",
          "roles": {
            "対象": "書類"
          },
          "modality": null
        },
        "value": "真",
        "mode": "asserted"
      },
      "source_text": "規則 R1: もし 承認済(対象=書類) = 真 ならば 処理可能(対象=書類) = 真"
    }
  ],
  "priorities": [],
  "queries": [
    {
      "stmt_id": "Q1",
      "atom": {
        "predicate": "処理可能",
        "roles": {
          "対象": "書類"
        },
        "modality": null
      },
      "source_text": "質問 Q1: 処理可能(対象=書類) = ?"
    }
  ],
  "quantified_queries": [],
  "focuses": [],
  "closed_worlds": [],
  "holes": [],
  "confidence": null,
  "metadata": {}
}
```

## Logic Result

```json
{
  "queries": [
    {
      "query_id": "Q1",
      "atom": "処理可能(対象=書類)",
      "value": "真"
    }
  ]
}
```

## Trace

```json
[
  {
    "kind": "fact_assertion",
    "atom": "承認済(対象=書類)",
    "value": "真",
    "message": "事実 F1: 承認済(対象=書類) = 真",
    "source_id": "F1",
    "source_kind": "事実",
    "used": [],
    "winners": [],
    "losers": [],
    "reason": "",
    "solver": "",
    "competing": []
  },
  {
    "kind": "rule_firing",
    "atom": "処理可能(対象=書類)",
    "value": "真",
    "message": "規則 R1 発火: 承認済(対象=書類) = 真 により 処理可能(対象=書類) = 真",
    "source_id": "R1",
    "source_kind": "規則",
    "used": [
      [
        "承認済(対象=書類)",
        "真"
      ]
    ],
    "winners": [],
    "losers": [],
    "reason": "",
    "solver": "",
    "competing": []
  }
]
```

## Answer

```text
Q1 への回答:
結論:
  処理可能(対象=書類) = 真

根拠:
  1. 事実 F1: 承認済(対象=書類) = 真
  2. 規則 R1 発火: 承認済(対象=書類) = 真 により 処理可能(対象=書類) = 真
```

## Gate

- parse_ok: True
- valid_ok: True
- grounded: True
