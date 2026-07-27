"""コーパスの分布プロファイルと、退化の検出（roadmap-v3 G3 / B）。

2026-07-26 の G3 で判明した失敗:

```text
dev_tune と dev_eval は述語の 96.2% を共有していた。
一方 dev と凍結セットの共有は 7.1% しかなかった。
そのため dev_eval で +25.7 ポイント伸びた改善が
凍結セットでは +1.1 ポイントにしかならなかった。
```

意味族（root / AST family）だけを分離しても、**語彙と能力層の分布**が
偏っていれば held-out は汎化を測れない。このモジュールは
その偏りを数値化し、開発ループが壊れていることを検出できるようにする。

さらに `docs/eval-set-phaseA-spec.md` が警告している落とし穴も検査する:

> 既存の v2_golden_*.jsonl はテンプレート同族であり、真のボトルネックを
> 測れない。テンプレ生成器が作れる文しか入っていないため、規則パーサが
> 最初から解ける。

したがって「テンプレート生成器で dev を作り直す」は解決にならない。
プロファイルはその同族性（低い語彙多様性・偏った能力層）を露出させる。
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

# JIR の1文から述語名を取り出す。`種別 ID: 述語(引数) = 真理値` の形。
_STATEMENT = re.compile(r"^\s*(事実|規則|例外|質問|量化|限定|閉世界)\s+\S+?\s*:\s*(?P<body>.*)$")
_PREDICATE = re.compile(r"(?P<name>[^\s(（=|]+)\s*\(")

# 凍結セットの公開されている能力層構成（docs/eval-set-phaseA-spec.md /
# docs/reports/phaseA-baseline.md に記載済みの件数）。
# 内容（gold JIR・述語・失敗事例）は一切参照していない。
FROZEN_CAPABILITY_COUNTS: dict[str, int] = {
    "L0": 100,
    "L1": 68,
    "L2": 41,
    "L3": 37,
    "L4": 41,
    "L5": 32,
    "L6": 50,
}

# 退化と判定する閾値
MIN_PREDICATES_PER_ROW = 0.25  # 述語多様性がこれ未満なら同族の疑い
MAX_SINGLE_CAPABILITY = 0.50  # 1つの能力層が半分を超えたら偏り


def extract_predicates(jir_text: str) -> tuple[str, ...]:
    """JIR テキストから述語名を抽出する。条件・結論の両方を拾う。"""
    found: list[str] = []
    for line in jir_text.splitlines():
        matched = _STATEMENT.match(line)
        if not matched:
            continue
        body = matched.group("body")
        # 「もし A かつ B ならば C」を分解する
        body = body.replace("もし ", " ").replace(" ならば ", " | ").replace(" かつ ", " | ")
        for part in body.split("|"):
            for candidate in _PREDICATE.finditer(part):
                name = candidate.group("name").strip()
                if name and name not in found:
                    found.append(name)
    return tuple(found)


@dataclass(frozen=True)
class CorpusProfile:
    """1つのコーパスの分布プロファイル。"""

    name: str
    rows: int = 0
    capability: dict[str, int] = field(default_factory=dict)
    residual: dict[str, int] = field(default_factory=dict)
    predicates: frozenset[str] = frozenset()
    mean_input_length: float = 0.0

    @property
    def predicates_per_row(self) -> float:
        return len(self.predicates) / self.rows if self.rows else 0.0

    @property
    def capability_shares(self) -> dict[str, float]:
        if not self.rows:
            return {}
        return {k: v / self.rows for k, v in sorted(self.capability.items())}

    @property
    def dominant_capability_share(self) -> float:
        shares = self.capability_shares
        return max(shares.values()) if shares else 0.0

    def degeneracy_warnings(self) -> tuple[str, ...]:
        """同族性・偏りの警告。空ならプロファイル上は健全。"""
        warnings: list[str] = []
        if self.predicates_per_row < MIN_PREDICATES_PER_ROW:
            warnings.append(
                f"語彙多様性が低い: {len(self.predicates)}述語 / {self.rows}行 "
                f"= {self.predicates_per_row:.2f}（テンプレート同族の疑い）"
            )
        if self.dominant_capability_share > MAX_SINGLE_CAPABILITY:
            top = max(self.capability_shares.items(), key=lambda kv: kv[1])
            warnings.append(
                f"能力層が偏っている: {top[0]} が {top[1]:.1%} を占める"
            )
        return tuple(warnings)

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "rows": self.rows,
            "capability": dict(sorted(self.capability.items())),
            "capability_shares": self.capability_shares,
            "residual": dict(sorted(self.residual.items())),
            "distinct_predicates": len(self.predicates),
            "predicates_per_row": self.predicates_per_row,
            "mean_input_length": self.mean_input_length,
            "warnings": list(self.degeneracy_warnings()),
        }


def profile_rows(name: str, rows: Sequence[Mapping[str, Any]]) -> CorpusProfile:
    """v2 example の行列からプロファイルを作る。"""
    capability: Counter[str] = Counter()
    residual: Counter[str] = Counter()
    predicates: set[str] = set()
    lengths: list[int] = []

    for row in rows:
        metadata = row.get("metadata", {}) or {}
        capability[str(metadata.get("capability", "?"))] += 1
        residual[str(metadata.get("residual_type", "?"))] += 1
        predicates.update(extract_predicates(str(row.get("target_jir", ""))))
        lengths.append(len(str(row.get("input", ""))))

    return CorpusProfile(
        name=name,
        rows=len(rows),
        capability=dict(capability),
        residual=dict(residual),
        predicates=frozenset(predicates),
        mean_input_length=sum(lengths) / len(lengths) if lengths else 0.0,
    )


def target_capability_shares() -> dict[str, float]:
    """凍結セットの能力層構成（目標プロファイル）。"""
    total = sum(FROZEN_CAPABILITY_COUNTS.values())
    return {k: v / total for k, v in sorted(FROZEN_CAPABILITY_COUNTS.items())}


def capability_distance(profile: CorpusProfile) -> float:
    """目標構成との距離（総変動距離）。0 が完全一致、1 が完全乖離。"""
    target = target_capability_shares()
    actual = profile.capability_shares
    keys = set(target) | set(actual)
    return sum(abs(target.get(k, 0.0) - actual.get(k, 0.0)) for k in keys) / 2


@dataclass(frozen=True)
class ProfileComparison:
    """2つのプロファイルの関係。held-out が機能しているかを見る。"""

    left: CorpusProfile
    right: CorpusProfile

    @property
    def shared_predicates(self) -> int:
        return len(self.left.predicates & self.right.predicates)

    @property
    def right_covered_by_left(self) -> float:
        """right の語彙のうち left にも現れる割合。

        held-out 側がこの値で高いほど、汎化ではなく再現を測っている。
        """
        if not self.right.predicates:
            return 0.0
        return self.shared_predicates / len(self.right.predicates)

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "left": self.left.name,
            "right": self.right.name,
            "shared_predicates": self.shared_predicates,
            "right_covered_by_left": self.right_covered_by_left,
        }


def compare(left: CorpusProfile, right: CorpusProfile) -> ProfileComparison:
    return ProfileComparison(left, right)


def render_report(
    profiles: Iterable[CorpusProfile],
    comparisons: Iterable[ProfileComparison] = (),
) -> str:
    """人が読む Markdown。"""
    profiles = list(profiles)
    lines = ["# Corpus distribution profile", ""]
    lines.append("| corpus | rows | 述語数 | 述語/行 | 平均入力長 | L0比率 | 目標との距離 |")
    lines.append("|---|---|---|---|---|---|---|")
    for profile in profiles:
        l0 = profile.capability_shares.get("L0", 0.0)
        lines.append(
            f"| {profile.name} | {profile.rows} | {len(profile.predicates)} | "
            f"{profile.predicates_per_row:.2f} | {profile.mean_input_length:.1f} | "
            f"{l0:.1%} | {capability_distance(profile):.3f} |"
        )
    lines.append("")

    target = target_capability_shares()
    lines.append("目標の能力層構成（凍結セットの公開件数より）:")
    lines.append("")
    lines.append("```text")
    lines.append(
        "  " + "  ".join(f"{k} {v:.0%}" for k, v in sorted(target.items()))
    )
    lines.append("```")
    lines.append("")

    comparisons = list(comparisons)
    if comparisons:
        lines.append("## 語彙の重なり")
        lines.append("")
        lines.append("| 学習側 | held-out 側 | 共有述語 | held-out が学習側に含まれる割合 |")
        lines.append("|---|---|---|---|")
        for comparison in comparisons:
            lines.append(
                f"| {comparison.left.name} | {comparison.right.name} | "
                f"{comparison.shared_predicates} | "
                f"**{comparison.right_covered_by_left:.1%}** |"
            )
        lines.append("")
        lines.append(
            "held-out 側の割合が高いほど、そのセットは汎化ではなく再現を測っている。"
        )
        lines.append("")

    warned = [(p, p.degeneracy_warnings()) for p in profiles]
    warned = [(p, w) for p, w in warned if w]
    lines.append("## 退化の警告")
    lines.append("")
    if warned:
        for profile, warnings in warned:
            lines.append(f"### {profile.name}")
            for warning in warnings:
                lines.append(f"- {warning}")
            lines.append("")
    else:
        lines.append("なし。")
        lines.append("")
    return "\n".join(lines)
