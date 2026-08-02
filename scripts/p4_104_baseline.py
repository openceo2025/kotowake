"""P4-104A — 編集前の状態を封印し、編集後と突き合わせる。

    # コード変更前
    python3 scripts/p4_104_baseline.py --seal /tmp/p4104-seal.json
    # コード変更後
    python3 scripts/p4_104_baseline.py --verify /tmp/p4104-seal.json

## 封印するもの

```text
HEAD の commit          どの状態から測ったか
calibration の SHA と件数 どのデータで測ったか
ID 集合の hash          取りこぼし・重複が無いか
予測結果の hash          何が変わったかを後から言えるように
```

**取りこぼし・重複・別 commit や別データとの組み合わせは fail closed。**
違う土台で取った数字を並べれば、差がどこから来たか分からなくなる。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.evaluation.logic_result import compare_logic_results
from kotowake.evaluation.semantic_key import canonical_literal
from kotowake.evaluation.v2 import evaluate_jir_prediction
from kotowake.jir.ast import AstDocument
from kotowake.nlp.converter import natural_to_jir
from kotowake.v2.dataset_roles import require_policy, require_row_contract, sha256_of
from kotowake.v2.eval_policy import resolve
from kotowake.v2.p4_100.harness import PreflightError, preflight_logic_results
from kotowake.v2.pipeline import run_jir_pipeline

SEAL_VERSION = "p4-104a-seal.v1"


class SealError(Exception):
    """封印が現在の状態と合わない。"""


def head_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()


def digest_of(values) -> str:
    joined = "\n".join(values)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def load(policy_name: str):
    policy = resolve(policy_name)
    evidence = require_policy(policy)
    path = policy.resolved_dataset()
    require_row_contract(
        path,
        corpus_tier="evaluation_only",
        eval_split="calibration",
        review_status="approved",
    )
    rows = [
        json.loads(x)
        for x in path.read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]
    ids = [str(r.get("id", "")) for r in rows]
    if len(set(ids)) != len(ids):
        duplicates = [i for i, n in Counter(ids).items() if n > 1]
        raise SealError(f"ID が重複している: {duplicates[:3]}")
    if any(not i for i in ids):
        raise SealError("ID を持たない行がある")
    preflight_logic_results(rows)
    return policy, evidence, rows


def predict(rows) -> list[str]:
    out = []
    for record in rows:
        try:
            out.append(natural_to_jir(str(record["input"])))
        except Exception:
            out.append("")
    return out


def statement_shape(jir: str) -> tuple[int, tuple]:
    """命題数と種別の分布。support fact の抑制で動く。"""
    try:
        document = AstDocument.from_jir_text(jir)
    except Exception:
        return (0, ())
    kinds = Counter()
    kinds["事実"] += len(document.facts)
    for rule in document.rules:
        kinds[rule.kind] += 1
    kinds["質問"] += len(document.queries)
    kinds["量化"] += len(document.quantified_queries)
    kinds["限定"] += len(document.focuses)
    kinds["閉世界"] += len(document.closed_worlds)
    kinds["優先"] += len(document.priorities)
    total = sum(kinds.values())
    return (total, tuple(sorted(kinds.items())))


def measure(rows, predictions) -> dict:
    content: set[str] = set()
    logic_ok: set[str] = set()
    logic_applicable: set[str] = set()
    parse_ok: set[str] = set()
    valid_ok: set[str] = set()
    grounded: set[str] = set()
    shapes: dict[str, tuple] = {}

    for record, jir in zip(rows, predictions):
        example_id = str(record.get("id", ""))
        gold = str(record["target_jir"])
        try:
            if evaluate_jir_prediction(gold, jir).content_match:
                content.add(example_id)
        except Exception:
            pass

        comparison = compare_logic_results(
            record.get("logic_result"), _logic(jir)
        )
        if comparison.applicable:
            logic_applicable.add(example_id)
            if comparison.match:
                logic_ok.add(example_id)

        try:
            result = run_jir_pipeline(jir)
            if result.parse_ok:
                parse_ok.add(example_id)
            if result.valid_ok:
                valid_ok.add(example_id)
            if result.grounded:
                grounded.add(example_id)
        except Exception:
            pass
        shapes[example_id] = statement_shape(jir)

    return {
        "content": content,
        "logic_ok": logic_ok,
        "logic_applicable": logic_applicable,
        "parse_ok": parse_ok,
        "valid_ok": valid_ok,
        "grounded": grounded,
        "shapes": shapes,
    }


def _logic(jir: str):
    try:
        return run_jir_pipeline(jir).logic_result if jir else None
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description="P4-104A sealed baseline")
    ap.add_argument("--policy", default="calibration-20260801-v2")
    ap.add_argument("--seal", default="")
    ap.add_argument("--verify", default="")
    ap.add_argument("--report", default="")
    args = ap.parse_args()

    try:
        policy, evidence, rows = load(args.policy)
    except (PreflightError, SealError) as exc:
        print(f"baseline を作れない: {exc}", file=sys.stderr)
        return 2

    ids = [str(r.get("id", "")) for r in rows]
    predictions = predict(rows)

    if args.seal:
        seal = {
            "schema_version": SEAL_VERSION,
            "head_commit": head_commit(),
            "policy": policy.name,
            "dataset_sha256": evidence.sha256,
            "record_count": len(rows),
            "id_digest": digest_of(ids),
            "prediction_digest": digest_of(predictions),
            "predictions": {i: p for i, p in zip(ids, predictions)},
        }
        Path(args.seal).write_text(
            json.dumps(seal, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        after = measure(rows, predictions)
        print(f"封印: {args.seal}")
        print(f"  HEAD          : {seal['head_commit'][:12]}")
        print(f"  dataset sha256: {evidence.sha256[:16]}…  {len(rows)} 件")
        print(f"  ID digest     : {seal['id_digest'][:16]}…")
        print(f"  予測 digest   : {seal['prediction_digest'][:16]}…")
        print(f"  content_match : {len(after['content'])}/{len(rows)}")
        print(
            f"  logic         : {len(after['logic_ok'])}"
            f"/{len(after['logic_applicable'])}"
        )
        return 0

    if not args.verify:
        ap.error("--seal か --verify のどちらかが要る")

    seal = json.loads(Path(args.verify).read_text(encoding="utf-8"))
    if seal.get("schema_version") != SEAL_VERSION:
        print("封印の schema が違う", file=sys.stderr)
        return 2
    # **別データとの組み合わせは拒否する。** commit は変わってよい
    # （コードを変えたのだから）が、データが変わったなら比較にならない。
    for field, actual in (
        ("policy", policy.name),
        ("dataset_sha256", evidence.sha256),
        ("record_count", len(rows)),
        ("id_digest", digest_of(ids)),
    ):
        if seal.get(field) != actual:
            print(
                f"封印と現在の状態が違う（{field}）: "
                f"封印 {seal.get(field)} / 現在 {actual}",
                file=sys.stderr,
            )
            return 2

    before_predictions = [seal["predictions"][i] for i in ids]
    before = measure(rows, before_predictions)
    after = measure(rows, predictions)
    capability = {
        str(r.get("id", "")): str((r.get("metadata") or {}).get("capability", "?"))
        for r in rows
    }

    def split(subset: set[str]) -> dict:
        return dict(sorted(Counter(capability[i] for i in subset).items()))

    changed = {i for i, b, a in zip(ids, before_predictions, predictions) if b != a}
    shape_changed = {
        i for i in ids if before["shapes"][i] != after["shapes"][i]
    }

    lines = [
        "P4-104A — 封印 baseline との比較",
        "=" * 66,
        f"封印時の HEAD : {seal['head_commit'][:12]}",
        f"現在の HEAD   : {head_commit()[:12]}",
        f"dataset       : {evidence.sha256[:16]}…  {len(rows)} 件（一致）",
        "",
        f"changed       : {len(changed)}   {split(changed)}",
        f"命題数・種別の変化: {len(shape_changed)}   {split(shape_changed)}",
        "",
        f"content_match  前 {len(before['content'])}/{len(rows)}"
        f"   後 {len(after['content'])}/{len(rows)}",
        f"  fix   : {len(after['content'] - before['content'])}"
        f"   {split(after['content'] - before['content'])}",
        f"  break : {len(before['content'] - after['content'])}"
        f"   {split(before['content'] - after['content'])}",
        "",
        f"logic_result   前 {len(before['logic_ok'])}/{len(before['logic_applicable'])}"
        f"   後 {len(after['logic_ok'])}/{len(after['logic_applicable'])}",
        f"  fix   : {len(after['logic_ok'] - before['logic_ok'])}"
        f"   {split(after['logic_ok'] - before['logic_ok'])}",
        f"  break : {len(before['logic_ok'] - after['logic_ok'])}"
        f"   {split(before['logic_ok'] - after['logic_ok'])}",
        f"  applicable_count 前 {len(before['logic_applicable'])}"
        f" / 後 {len(after['logic_applicable'])}",
        "",
        "pipeline（自己整合性。gold 意味との一致ではない）:",
    ]
    for name in ("parse_ok", "valid_ok", "grounded"):
        broke = before[name] - after[name]
        lines.append(
            f"  {name:<10} 前 {len(before[name])} / 後 {len(after[name])}"
            f"   break {len(broke)}   {split(broke)}"
        )

    lines += ["", "capability 別:"]
    for level in sorted(set(capability.values())):
        ids_at = {i for i in ids if capability[i] == level}
        lines.append(
            f"  {level}: content 前 {len(before['content'] & ids_at)}/{len(ids_at)}"
            f"  後 {len(after['content'] & ids_at)}/{len(ids_at)}"
            f"   |  logic 前 {len(before['logic_ok'] & ids_at)}"
            f"  後 {len(after['logic_ok'] & ids_at)}"
        )

    text = "\n".join(lines)
    print(text)
    if args.report:
        Path(args.report).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
