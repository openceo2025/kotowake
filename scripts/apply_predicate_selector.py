"""述語選択器を規則層の出力に当てて、content_match が動くかを測る（N4）。

    python3 scripts/apply_predicate_selector.py

## 何を確かめるのか

述語選択の正解率が上がっても、**文書全体の一致が上がるとは限らない**。
content_match は全か無かなので、一つのアトムが直っても他が外れていれば
文書は落ちたままである。分類の精度と最終指標は別物であり、
分類だけ見て「効いた」と読んではならない。

規則層の出力の各述語を選択器の答えで置き換え、置き換え前後で
content_match を測る。dev は held-out（train と族の重なり 0）。

**凍結セットには当てない。** 最終測定専用であり、開発ループで消費しない。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.evaluation.v2 import evaluate_jir_prediction
from kotowake.models.predicate_selector import PredicateSelector, SelectorConfig

ATOM = re.compile(r"([^\s(,=?]+)\(")
PAD, UNK = 0, 1


def encode(text: str, vocab: dict[str, int], length: int) -> list[int]:
    ids = [vocab.get(ch, UNK) for ch in text[:length]]
    return ids + [PAD] * (length - len(ids))


def main() -> int:
    ap = argparse.ArgumentParser(description="Apply the selector to rule output")
    ap.add_argument("--data", default="examples/v2_corpus_dev_tierfix_v4.jsonl")
    ap.add_argument("--checkpoint", default="checkpoints/predicate_selector.pt")
    ap.add_argument("--report", default="")
    ap.add_argument(
        "--bert",
        action="store_true",
        help="BERT 符号化器の版を使う（checkpoints/selector_bert.pt）",
    )
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.bert:
        from transformers import AutoTokenizer

        from kotowake.models.predicate_selector import BertPredicateSelector

        blob = torch.load(
            "checkpoints/selector_bert.pt", map_location=device, weights_only=False
        )
        label_names = blob["labels"]
        model = (
            BertPredicateSelector(blob["model_name"], len(label_names)).to(device).eval()
        )
        model.load_state_dict(blob["state_dict"])
        tokenizer = AutoTokenizer.from_pretrained(blob["model_name"])

        def make_batch(text: str, preds: list[str]):
            sent = tokenizer(
                [text] * len(preds),
                padding="max_length",
                truncation=True,
                max_length=96,
                return_tensors="pt",
            )
            rule = tokenizer(
                preds,
                padding="max_length",
                truncation=True,
                max_length=12,
                return_tensors="pt",
            )
            return (
                sent["input_ids"].to(device),
                sent["attention_mask"].bool().to(device),
                rule["input_ids"].to(device),
                rule["attention_mask"].bool().to(device),
            )

    else:
        blob = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model = PredicateSelector(SelectorConfig(**blob["config"])).to(device).eval()
        model.load_state_dict(blob["state_dict"])
        vocab, label_names = blob["vocab"], blob["labels"]
        max_len, rule_len = blob["max_len"], blob["rule_len"]

        def make_batch(text: str, preds: list[str]):
            sent = torch.tensor([encode(text, vocab, max_len)] * len(preds)).to(device)
            rule = torch.tensor([encode(p, vocab, rule_len) for p in preds]).to(device)
            return sent, sent != PAD, rule, rule != PAD

    rows = [
        json.loads(x)
        for x in Path(args.data).read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]

    before = after = usable = 0
    changed = improved = broke = 0

    for record in rows:
        gold = str(record["target_jir"])
        rule_jir = str((record.get("metadata") or {}).get("rule_jir", ""))
        if not rule_jir:
            continue
        usable += 1
        was = bool(evaluate_jir_prediction(gold, rule_jir).content_match)
        before += was

        preds = [p for p in dict.fromkeys(ATOM.findall(rule_jir)) if not p.startswith("?")]
        if not preds:
            after += was
            continue

        text = str(record["input"])
        sent, smask, rule, rmask = make_batch(text, preds)
        with torch.no_grad():
            choice = model(sent, smask, rule, rmask).argmax(dim=-1)

        patched = rule_jir
        for original, index in zip(preds, choice.tolist()):
            replacement = label_names[index]
            if replacement != original:
                patched = re.sub(
                    rf"(?<![^\s(,=?]){re.escape(original)}\(", f"{replacement}(", patched
                )
        if patched != rule_jir:
            changed += 1
        now = bool(evaluate_jir_prediction(gold, patched).content_match)
        after += now
        improved += now and not was
        broke += was and not now

    lines = [
        f"対象            : {usable} 件（{args.data}）",
        f"規則層のみ      : {before}/{usable} = {before / usable:.1%}",
        f"選択器を当てた後: {after}/{usable} = {after / usable:.1%}",
        f"差              : {after - before:+d} 件"
        f" = {(after - before) / usable * 100:+.1f}pt",
        "",
        f"述語を書き換えた: {changed} 件",
        f"  直った        : {improved}",
        f"  壊した        : {broke}",
    ]
    text_out = "\n".join(lines)
    print(text_out)
    if args.report:
        Path(args.report).write_text(text_out + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
