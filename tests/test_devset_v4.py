"""dev set v4 の均衡ゲートを固定する（G3b）。

roadmap-v3 §8.3 の G3b ゲート:

```text
L0 の占有率        <= 30%
各能力層           >= 50 件
同一テンプレート    <= 5%
述語 / 行           >= 1.0
```

加えて、契約 v1 適合と、封印済み集合・dev_v3 との非重複を固定する。

## この集合の上で規則層を直さないこと

dev_v3 は 6 ゲートのうち 5 つを満たしていたが、**その上で規則層を直したため
代理として機能しなくなった**（roadmap-v3 §G3 の 07-28 追記(2)）。
自分が直した集合で自分を測れば、測っているのは直した記憶である。

したがってこのテストは分布だけを固定し、**スコアの下限は固定しない**。
スコアを固定すれば、それを上げるためにこの集合を見ることになる。
"""

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pytest

from kotowake.jir.annotation_contract import CONTRACT_VERSION, violations
from kotowake.jir.ast import AstDocument
from kotowake.v2.corpus.profile import extract_predicates

ROOT = Path(__file__).resolve().parents[1]
DEVSET = ROOT / "examples/v2_dev_v4.jsonl"

pytestmark = pytest.mark.skipif(not DEVSET.is_file(), reason="dev_v4 が無い")

_CONTENT_RUN = re.compile(r"[一-鿿゠-ヿA-Za-z0-9０-９]+")


def rows() -> list[dict]:
    return [
        json.loads(x)
        for x in DEVSET.read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]


def skeleton(text: str) -> str:
    return _CONTENT_RUN.sub("◯", unicodedata.normalize("NFKC", str(text)))


def normalized(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(text)))


class TestTheBalanceGates:
    def test_l0_does_not_dominate(self):
        data = rows()
        capability = Counter(
            str((r.get("metadata") or {}).get("capability", "?")) for r in data
        )
        assert capability["L0"] / len(data) <= 0.30

    def test_every_layer_is_measurable(self):
        capability = Counter(
            str((r.get("metadata") or {}).get("capability", "?")) for r in rows()
        )
        for level in ("L0", "L1", "L2", "L3", "L4", "L5", "L6"):
            assert capability[level] >= 50, f"{level} が {capability[level]} 件"

    def test_no_template_dominates(self):
        # 固有名と数値だけを変えた行が偏ると、1 箇所の修正が何十件も同時に動く。
        data = rows()
        shapes = Counter(skeleton(r.get("input", "")) for r in data)
        worst, count = shapes.most_common(1)[0]
        assert count / len(data) <= 0.05, f"{worst} が {count} 件"

    def test_the_vocabulary_is_not_recycled(self):
        data = rows()
        predicates: set[str] = set()
        for record in data:
            predicates.update(extract_predicates(str(record.get("target_jir") or "")))
        assert len(predicates) / len(data) >= 1.0


class TestTheContractHolds:
    def test_no_gold_violates_the_contract(self):
        bad = [
            r["id"]
            for r in rows()
            if violations(str(r.get("target_jir") or ""))
        ]
        assert not bad, bad[:5]

    def test_every_row_declares_the_contract(self):
        for record in rows():
            assert (record.get("metadata") or {}).get(
                "annotation_contract"
            ) == CONTRACT_VERSION

    def test_every_gold_parses(self):
        for record in rows():
            AstDocument.from_jir_text(str(record["target_jir"]))


class TestIsolation:
    """封印済み・評価用の集合と混ざっていないこと。"""

    OTHERS = (
        "examples/v2_eval_phaseA.jsonl",
        "examples/evaluation_v2/20260805-v3/calibration.v2.jsonl",
        "examples/evaluation_v2/20260805-v3/internal_test.v2.jsonl",
        "examples/blind_v2/kotowake-blind-v2-20260801-v3.public.jsonl",
        "examples/v2_dev_v3.jsonl",
    )

    @pytest.mark.parametrize("name", OTHERS)
    def test_no_input_is_shared(self, name):
        path = ROOT / name
        if not path.is_file():
            pytest.skip(f"{name} が無い")
        mine = {normalized(r.get("input", "")) for r in rows()}
        theirs = {
            normalized(json.loads(x).get("input", ""))
            for x in path.read_text(encoding="utf-8").splitlines()
            if x.strip()
        }
        shared = mine & theirs
        assert not shared, sorted(shared)[:3]
