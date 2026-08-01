"""判定済みの合成データを、版付きの統合コーパスへ併合する。

    python3 scripts/corpus_merge.py --version v1

## 上書きしない

AGENTS.md §19.1「Do not overwrite historical generated corpora.
Produce a versioned new artifact」。
旧成果物はそのまま残し、併合結果は新しい版として書き出す。

## 撤回された判定を反映する

`--withdraw` に候補 ID を渡すと、その判定を ACCEPT から REJECT へ落とす。
判定者が通したものでも、こちらが誤りと分かっているなら入れない。
2 巡目では `議決を経た → 議決成立()` が同じ巡の中で
片方 ACCEPT・片方 REJECT に割れており、判定の一貫性が担保されていない。

## 重複を測ってから併合する

candidate ID・正規化入力・root ID・AST 族の 4 つで、
train / dev / frozen の間に重なりが無いことを確かめる。
一つでも重なれば併合しない。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.v2.corpus.migrate import read_records
from kotowake.v2.corpus.provenance import (
    CorpusTier,
    ReviewStatus,
    ast_family_id,
    normalize_text,
)

WITHDRAWN_NOTE = (
    "判定者は通したが撤回した。"
    "「議決を経た」と「議決成立」は同じでない。"
    "同じ巡の中で同型の候補が片方 REJECT されており、判定が一貫していない。"
)


def normalise(text: str) -> str:
    """入力の正規化。表記の揺れで重複を見逃さないため。"""
    return normalize_text(text)


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(x)
        for x in path.read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]


def overlap_report(
    additions: list,
    corpora: dict[str, list[dict]],
    frozen_seal: dict,
) -> tuple[list[str], dict[str, int]]:
    """4 つの軸で重なりを測る。重なれば併合しない。

    dev を落とすと、追加したものを評価することになる。
    train と frozen だけでは足りない。
    """
    problems: list[str] = []

    add_ids = {r.candidate_id for r in additions}
    add_inputs = {normalise(r.paraphrase) for r in additions} | {
        normalise(r.original) for r in additions
    }
    add_roots = {r.root_example_id for r in additions}
    add_families = {r.ast_family_id for r in additions}

    for name, rows in corpora.items():
        ids = {str(r.get("id") or r.get("example_id", "")) for r in rows}
        inputs = {normalise(str(r.get("input", ""))) for r in rows}
        roots = {
            str((r.get("metadata") or {}).get("root_example_id", "")) for r in rows
        }
        families = set()
        for r in rows:
            family = (r.get("metadata") or {}).get("ast_family_id")
            families.add(family or ast_family_id(str(r.get("target_jir", ""))))

        for axis, left, right in (
            ("candidate ID", add_ids, ids),
            ("正規化入力", add_inputs, inputs),
            ("root ID", add_roots, roots),
            ("AST 族", add_families, families),
        ):
            shared = (left & right) - {""}
            if shared:
                problems.append(
                    f"{name} と {axis} が {len(shared)} 件重なる: {sorted(shared)[:3]}"
                )

    if frozen_seal.get("state") != "consumed":
        raise ValueError("frozen boundary is not sealed as consumed")
    boundary = frozen_seal.get("boundary") or {}
    frozen_axes = {
        "candidate ID": set(boundary.get("candidate_id", [])),
        "正規化入力": set(boundary.get("normalized_input_sha256", [])),
        "root ID": set(boundary.get("root_example_id", [])),
        "AST 族": set(boundary.get("ast_family_id", [])),
    }
    addition_axes = {
        "candidate ID": add_ids,
        "正規化入力": {
            hashlib.sha256(normalise(text).encode("utf-8")).hexdigest()
            for record in additions
            for text in (record.paraphrase, record.original)
        },
        "root ID": add_roots,
        "AST 族": add_families,
    }
    for axis in addition_axes:
        shared = (addition_axes[axis] & frozen_axes[axis]) - {""}
        if shared:
            problems.append(f"frozen と {axis} が {len(shared)} 件重なる")

    counts = {name: len(rows) for name, rows in corpora.items()}
    counts["frozen"] = int(frozen_seal.get("record_count", 0))
    counts["追加"] = len(additions)
    return problems, counts


def main() -> int:
    ap = argparse.ArgumentParser(description="Merge judged synthetic data")
    ap.add_argument("--judged", default="data/corpus/thickened_judged.jsonl")
    ap.add_argument("--train", default="examples/v2_corpus_train_tierfix_v4.jsonl")
    ap.add_argument("--dev", default="examples/v2_corpus_dev_tierfix_v4.jsonl")
    ap.add_argument(
        "--frozen-seal", default="docs/reports/v2-eval-phaseA-seal.json"
    )
    ap.add_argument("--version", required=True, help="出力の版（v1 など）")
    ap.add_argument(
        "--withdraw",
        nargs="*",
        default=[],
        help="ACCEPT を撤回する候補 ID",
    )
    ap.add_argument("--report", default="")
    args = ap.parse_args()

    judged = read_records(Path(args.judged))
    withdrawn = set(args.withdraw)

    corrected = []
    for record in judged:
        if record.candidate_id in withdrawn:
            record = replace(
                record,
                judge_verdict="REJECT",
                review_status=ReviewStatus.REJECTED,
                corpus_tier=CorpusTier.QUARANTINE,
                review_notes=WITHDRAWN_NOTE,
                judge_reason=WITHDRAWN_NOTE,
            )
        corrected.append(record)

    # 撤回を反映した判定成果物を、旧成果物を残したまま新しく書く
    revised = Path(f"data/corpus/thickened_judged_{args.version}.jsonl")
    out = Path(f"examples/v2_corpus_train_{args.version}.jsonl")
    report_path = Path(args.report) if args.report else None
    for path in (revised, out, report_path):
        if path is not None and path.exists():
            ap.error(f"refusing to overwrite existing artifact: {path}")
    with revised.open("w", encoding="utf-8") as handle:
        for record in corrected:
            handle.write(json.dumps(record.to_jsonable(), ensure_ascii=False) + "\n")

    additions = [r for r in corrected if r.corpus_tier is CorpusTier.TRAIN]
    existing = load_jsonl(Path(args.train))
    corpora = {
        "train": existing,
        "dev": load_jsonl(Path(args.dev)),
    }
    frozen_seal = json.loads(Path(args.frozen_seal).read_text(encoding="utf-8"))

    problems, counts = overlap_report(additions, corpora, frozen_seal)
    lines = [
        f"判定成果物（撤回反映）: {revised}",
        f"  撤回した候補: {sorted(withdrawn) or 'なし'}",
        "",
        f"追加できる件数: {len(additions)}",
        "既存: "
        + ", ".join(
            f"{name}={counts[name]}" for name in ("train", "dev", "frozen")
        ),
        "",
        "重複検査（candidate ID / 正規化入力 / root ID / AST 族 × train/dev/frozen）:",
    ]
    lines += [f"  ✗ {p}" for p in problems] or ["  すべてゼロ"]

    if problems:
        lines.append("\n重なりがあるので併合しません。")
        text = "\n".join(lines)
        print(text)
        if args.report:
            Path(args.report).write_text(text + "\n", encoding="utf-8")
        return 1

    # V2Example 形式へ変換して併合
    from kotowake.evaluation.v2 import evaluate_jir_prediction
    from kotowake.nlp.converter import natural_to_jir
    from kotowake.v2.dataset import V2Example

    merged = list(existing)
    for record in additions:
        try:
            rule_jir = natural_to_jir(record.paraphrase)
        except Exception:
            rule_jir = ""
        delta = True
        if rule_jir:
            try:
                delta = not evaluate_jir_prediction(
                    record.gold_jir, rule_jir
                ).content_match
            except Exception:
                delta = True
        example = V2Example.from_jir(
            example_id=record.candidate_id,
            input=record.paraphrase,
            target_jir=record.gold_jir,
            metadata={
                "corpus_tier": "train",
                "source_split": record.source_split,
                "persona": record.persona,
                "ast_family_id": record.ast_family_id,
                "root_example_id": record.root_example_id,
                "generator_model": record.generator_model,
                "judge_model": record.judge_model,
                "review_method": record.review_method,
                "rule_jir": rule_jir,
                "has_delta": delta,
            },
        )
        merged.append(example.to_jsonable())

    with out.open("w", encoding="utf-8") as handle:
        for row in merged:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    families = set()
    for row in merged:
        family = (row.get("metadata") or {}).get("ast_family_id")
        families.add(family or ast_family_id(str(row.get("target_jir", ""))))
    personas = Counter(
        (row.get("metadata") or {}).get("persona", "?") for row in merged
    )

    lines += [
        "",
        f"併合先: {out}",
        f"  レコード: {len(existing)} -> {len(merged)}",
        f"  AST 族  : {len(families)}",
        f"  persona : {dict(personas.most_common())}",
    ]
    text = "\n".join(lines)
    print(text)
    if args.report:
        Path(args.report).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
