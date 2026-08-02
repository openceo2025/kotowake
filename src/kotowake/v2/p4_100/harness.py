"""P4-100 の共通評価器。A と B を同じ手続きで測る。

## oracle@k を必ず出す

```text
gold が top-k に居ない        -> 候補生成の問題
gold が top-k に居るのに top1 で選べない -> ranker の問題
```

**この区別なしにモデルを触ってはならない。** どちらの問題か分からない
まま encoder を大きくしても、直っているのがどちらか分からない。

`oracle@len(candidates)` は候補集合の到達率そのものであり、
どの ranker を置いても超えられない上限になる。

## 必須指標（AGENTS.md §19.6）

```text
top1_content_match / top1_logic_result_match
predicate_accuracy / role_f1 / truth_value_accuracy
hole rate / parse rate / validate rate / Trace-grounding rate
```

加えて oracle@k、break/fix、推論時間、VRAM を出す。

## すべての候補を symbolic core へ通す

採用した候補が parse / validate / Trace-grounding を通っていなければ、
指標が良くても採らない。論理層が最終権威である（CLAUDE.md §2.1）。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Sequence

from ...evaluation.logic_result import compare_logic_results, query_multiset
from ...evaluation.v2 import evaluate_jir_prediction
from ..dataset import LogicResultRecord
from ..pipeline import run_jir_pipeline
from .candidates import CandidateSet
from .scorers import CandidateScorer


@dataclass(frozen=True)
class ArmMetrics:
    """一つの方式（arm）の成績。"""

    name: str
    examples: int

    top1_content_match: float
    top1_logic_result_match: float
    logic_applicable_count: int
    predicate_accuracy: float
    role_f1: float
    truth_value_accuracy: float

    hole_rate: float
    parse_rate: float
    validate_rate: float
    grounding_rate: float

    oracle_at: dict[int, float]

    fixed: int
    broke: int

    seconds: float
    peak_vram_mb: float

    baseline_content_match: float = 0.0

    @property
    def net_gain(self) -> float:
        return self.top1_content_match - self.baseline_content_match

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "examples": self.examples,
            "top1_content_match": self.top1_content_match,
            "top1_logic_result_match": self.top1_logic_result_match,
            "logic_applicable_count": self.logic_applicable_count,
            "predicate_accuracy": self.predicate_accuracy,
            "role_f1": self.role_f1,
            "truth_value_accuracy": self.truth_value_accuracy,
            "hole_rate": self.hole_rate,
            "parse_rate": self.parse_rate,
            "validate_rate": self.validate_rate,
            "grounding_rate": self.grounding_rate,
            "oracle_at": {str(k): v for k, v in sorted(self.oracle_at.items())},
            "fixed": self.fixed,
            "broke": self.broke,
            "net_gain": self.net_gain,
            "baseline_content_match": self.baseline_content_match,
            "seconds": self.seconds,
            "peak_vram_mb": self.peak_vram_mb,
        }

    def render(self) -> str:
        lines = [
            f"{self.name}  ({self.examples} 件)",
            f"  top1_content_match      : {self.top1_content_match:.1%}"
            f"   (規則層 {self.baseline_content_match:.1%},"
            f" 差 {self.net_gain:+.1%})",
            f"  top1_logic_result_match : {self.top1_logic_result_match:.1%}"
            f"   (applicable {self.logic_applicable_count}/{self.examples})",
            f"  predicate_accuracy      : {self.predicate_accuracy:.1%}",
            f"  role_f1                 : {self.role_f1:.3f}",
            f"  truth_value_accuracy    : {self.truth_value_accuracy:.1%}",
            f"  hole rate               : {self.hole_rate:.1%}",
            f"  parse / validate / Trace: {self.parse_rate:.1%}"
            f" / {self.validate_rate:.1%} / {self.grounding_rate:.1%}",
            "  oracle@k                : "
            + "  ".join(
                f"@{k} {v:.1%}" for k, v in sorted(self.oracle_at.items())
            ),
            f"  fix / break             : {self.fixed} / {self.broke}",
            f"  時間 / VRAM             : {self.seconds:.1f}s"
            f" / {self.peak_vram_mb:.0f}MB",
        ]
        return "\n".join(lines)


def _logic_result(jir: str) -> LogicResultRecord | None:
    try:
        return run_jir_pipeline(jir).logic_result
    except Exception:
        return None


class PreflightError(Exception):
    """保存済み logic_result が target_jir の再実行と食い違う。"""


def preflight_logic_results(rows: Sequence[dict]) -> int:
    """保存値と再実行値が一致することを、実験の前に確かめる。

    **不一致を印字して続行してはならない。** 続行すれば、以降の論理指標が
    保存値と再計算値のどちらを見ているか分からなくなる。欠落も同じで、
    「無いので飛ばした」ものが混ざれば分母が信用できない。

    一件でも欠落・不一致があれば例外を投げる。呼び出し側は非ゼロで終える。
    """
    missing: list[str] = []
    mismatched: list[str] = []
    for record in rows:
        example_id = str(record.get("id") or record.get("example_id", "?"))
        stored = record.get("logic_result")
        if stored is None:
            missing.append(example_id)
            continue
        recomputed = _logic_result(str(record.get("target_jir", "")))
        if recomputed is None:
            mismatched.append(example_id)
            continue
        if query_multiset(stored) != query_multiset(recomputed):
            mismatched.append(example_id)

    if missing or mismatched:
        raise PreflightError(
            f"保存済み logic_result が使えない: "
            f"欠落 {len(missing)} 件 / 再実行と不一致 {len(mismatched)} 件"
            + (f"（最初の欠落: {missing[0]}）" if missing else "")
            + (f"（最初の不一致: {mismatched[0]}）" if mismatched else "")
        )
    return len(rows)


def _hole_count(jir: str) -> int:
    """未束縛の変数（穴）の数。省略が残っているかの目安。"""
    try:
        from ...nlp.holes import propose_holes_from_jir

        return len(propose_holes_from_jir(jir))
    except Exception:
        return 0


def _peak_vram_mb() -> float:
    try:
        import torch

        if not torch.cuda.is_available():
            return 0.0
        return torch.cuda.max_memory_allocated() / (1024 * 1024)
    except Exception:
        return 0.0


def evaluate_arm(
    name: str,
    rows: Sequence[dict],
    candidate_sets: Sequence[CandidateSet],
    scorer: CandidateScorer,
    *,
    k_values: Sequence[int] = (1, 3, 5, 10),
    require_valid: bool = True,
) -> ArmMetrics:
    """一つの arm を測る。

    `require_valid` が真なら、parse / validate / Trace-grounding を
    通らない候補は選ばない。論理層が最終権威であるという方針の実装で、
    N5 で NN が壊した種類の失敗を構造で防ぐ。
    """
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass

    started = time.perf_counter()

    total = len(rows)
    content = logic = logic_applicable = 0
    predicate_sum = role_sum = truth_sum = 0.0
    holes = parse_ok = valid_ok = grounded_ok = 0
    fixed = broke = 0
    baseline_content = 0
    oracle_hits = {k: 0 for k in k_values}

    for record, candidate_set in zip(rows, candidate_sets):
        gold = str(record["target_jir"])
        candidates = list(candidate_set.jirs)
        if not candidates:
            continue

        # 候補ごとの妥当性は arm に依らないので先に測る
        pipeline_ok: list[tuple[bool, bool, bool]] = []
        for candidate in candidates:
            try:
                result = run_jir_pipeline(candidate)
                pipeline_ok.append(
                    (result.parse_ok, result.valid_ok, result.grounded)
                )
            except Exception:
                pipeline_ok.append((False, False, False))

        scores = list(scorer.score(candidate_set.sentence, candidates))
        if len(scores) != len(candidates):
            raise ValueError(
                f"{scorer.name}: スコアの数 {len(scores)} が候補数 "
                f"{len(candidates)} と合わない"
            )

        # 妥当でない候補は選ばない。順序は安定させ、同点なら先の候補が残る。
        order = sorted(
            range(len(candidates)),
            key=lambda i: (
                -(1 if (not require_valid or all(pipeline_ok[i])) else 0),
                -scores[i],
                i,
            ),
        )
        best = order[0]
        chosen = candidates[best]

        # oracle@k — 候補生成の問題か ranker の問題かを分ける
        for k in k_values:
            window = order[:k]
            if any(
                _content_match(gold, candidates[i]) for i in window
            ):
                oracle_hits[k] += 1

        scored = _safe_scores(gold, chosen)
        content += scored["content_match"]
        predicate_sum += scored["predicate_accuracy"]
        role_sum += scored["role_f1"]
        truth_sum += scored["truth_value_accuracy"]

        # 論理結果は**意味で**比べる。`query_id` を含めた等値比較は、
        # 同じ結論でも採番が違えば不一致にしてしまう（Q1 対 Q2）。
        # 質問を持たない例は分母から外す。一致として数えない。
        #
        # gold 側は**保存済みの `logic_result` を使う**。再実行値ではない。
        # データセットが持つ値が期待値であり、再実行はその検算である
        # （検算は `preflight_logic_results` が実験の前に済ませる）。
        expected_logic = record.get("logic_result")
        if expected_logic is None:
            expected_logic = _logic_result(gold)
        comparison = compare_logic_results(expected_logic, _logic_result(chosen))
        if comparison.applicable:
            logic_applicable += 1
            logic += comparison.match

        holes += 1 if _hole_count(chosen) else 0
        p, v, g = pipeline_ok[best]
        parse_ok += p
        valid_ok += v
        grounded_ok += g

        was = _content_match(gold, candidate_set.rule_jir)
        now = bool(scored["content_match"])
        baseline_content += was
        fixed += now and not was
        broke += was and not now

    elapsed = time.perf_counter() - started
    denominator = max(total, 1)
    return ArmMetrics(
        name=name,
        examples=total,
        top1_content_match=content / denominator,
        # 分母は「質問を持つ例」。全件で割ると、質問なしの例が
        # 一致として混ざって水増しされる。
        top1_logic_result_match=logic / max(logic_applicable, 1),
        logic_applicable_count=logic_applicable,
        predicate_accuracy=predicate_sum / denominator,
        role_f1=role_sum / denominator,
        truth_value_accuracy=truth_sum / denominator,
        hole_rate=holes / denominator,
        parse_rate=parse_ok / denominator,
        validate_rate=valid_ok / denominator,
        grounding_rate=grounded_ok / denominator,
        oracle_at={k: hits / denominator for k, hits in oracle_hits.items()},
        fixed=fixed,
        broke=broke,
        seconds=elapsed,
        peak_vram_mb=_peak_vram_mb(),
        baseline_content_match=baseline_content / denominator,
    )


def _content_match(gold: str, candidate: str) -> bool:
    try:
        return bool(evaluate_jir_prediction(gold, candidate).content_match)
    except Exception:
        return False


def _safe_scores(gold: str, candidate: str) -> dict:
    try:
        scores = evaluate_jir_prediction(gold, candidate)
        return {
            "content_match": bool(scores.content_match),
            "predicate_accuracy": scores.predicate_accuracy,
            "role_f1": scores.role_f1,
            "truth_value_accuracy": scores.truth_value_accuracy,
        }
    except Exception:
        return {
            "content_match": False,
            "predicate_accuracy": 0.0,
            "role_f1": 0.0,
            "truth_value_accuracy": 0.0,
        }
