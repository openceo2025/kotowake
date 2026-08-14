"""Group-aware dataset splitting (P4-090C).

index / capability だけで割る方式を、意味族単位の分割へ置き換える。

```text
1. root_example_id と ast_family_id を計算・伝播する
2. 変種と子孫をすべて同じグループに束ねる
3. グループ全体をちょうど1つの split に割り当てる
4. split を固定してからパラフレーズを生成する
5. candidate_id / 正規化入力 / root_example_id / ast_family_id の
   いずれでも train / dev_eval / frozen_eval が重ならないことを検証する
```

L0-L6 の能力層別化は有用だが、**グループ隔離より優先度が低い**。
両立しない場合は隔離を採り、分布の差を報告する（AGENTS.md §19.4C）。

分割は決定的である。乱数を使わず、グループIDの辞書順と累積比率で決める。
同じ入力からは何度実行しても同じ split が出る。
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from .provenance import normalize_text

TRAIN = "train"
DEV_TUNE = "dev_tune"
DEV_EVAL = "dev_eval"
FROZEN_EVAL = "frozen_eval"

DEFAULT_RATIOS: dict[str, float] = {TRAIN: 0.7, DEV_TUNE: 0.15, DEV_EVAL: 0.15}

# 重なりを検査する対象。train と dev_eval / frozen_eval の間はゼロでなければならない。
OVERLAP_KEYS = (
    "candidate_id",
    "normalized_input",
    "root_example_id",
    "ast_family_id",
    "proof_tree_family_id",
    "template_family_id",
    "predicate_signature",
)


@dataclass(frozen=True)
class GroupItem:
    """分割対象の1件。パラフレーズ生成の *前* の元例を想定する。"""

    example_id: str
    root_example_id: str = ""
    ast_family_id: str = ""
    input_text: str = ""
    capability: str = ""
    predicates: tuple[str, ...] = ()  # この例が使う述語語彙
    # P4-111 adds these independent family boundaries.  They are optional so
    # existing v2 corpora retain their old call sites and serialized shape.
    normalized_input: str = ""
    proof_tree_family_id: str = ""
    template_family_id: str = ""
    predicate_signature: str = ""

    @property
    def root(self) -> str:
        return self.root_example_id or self.example_id


class _UnionFind:
    """root_example_id と ast_family_id の両方で連結成分を作る。"""

    def __init__(self) -> None:
        self._parent: dict[str, str] = {}

    def find(self, key: str) -> str:
        self._parent.setdefault(key, key)
        root = key
        while self._parent[root] != root:
            root = self._parent[root]
        # 経路圧縮
        while self._parent[key] != root:
            self._parent[key], key = root, self._parent[key]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        # 辞書順で小さい方を代表にして決定性を保つ
        if rb < ra:
            ra, rb = rb, ra
        self._parent[rb] = ra


def build_groups(
    items: Sequence[GroupItem], *, by_vocabulary: bool = False
) -> dict[str, tuple[str, ...]]:
    """意味族グループを作る。

    同じ root を持つもの、同じ AST family を持つものは同一グループになる。
    両者が推移的に繋がる場合も1つのグループに畳まれる。

    `by_vocabulary=True` のときは述語語彙も結合条件に加える。
    G3 の失敗（2026-07-26）で判明したとおり、意味族だけを分けても
    dev_tune と dev_eval が述語の 96.2% を共有してしまい、
    dev_eval が汎化の指標として機能しなくなる。語彙まで分ければ
    「別の例」ではなく「別の分布」になる。

    ただし語彙結合は全体を1つの巨大グループへ畳む恐れがある。
    その場合は分割不能になるので、呼び出し側が
    `largest_group_ratio()` で退化を検査すること。
    """
    uf = _UnionFind()
    for item in items:
        node = f"ex:{item.example_id}"
        uf.union(node, f"root:{item.root}")
        if item.ast_family_id:
            uf.union(node, f"fam:{item.ast_family_id}")
        if item.normalized_input:
            uf.union(node, f"input:{normalize_text(item.normalized_input)}")
        if item.proof_tree_family_id:
            uf.union(node, f"proof:{item.proof_tree_family_id}")
        if item.template_family_id:
            uf.union(node, f"template:{item.template_family_id}")
        if item.predicate_signature:
            uf.union(node, f"signature:{item.predicate_signature}")
        if by_vocabulary:
            for predicate in item.predicates:
                uf.union(node, f"pred:{predicate}")

    members: dict[str, list[str]] = defaultdict(list)
    for item in items:
        members[uf.find(f"ex:{item.example_id}")].append(item.example_id)

    # グループIDは所属例IDの集合から決定的に作る（代表ノード名に依存させない）
    groups: dict[str, tuple[str, ...]] = {}
    for ids in members.values():
        ordered = tuple(sorted(set(ids)))
        digest = hashlib.sha256("|".join(ordered).encode("utf-8")).hexdigest()[:16]
        groups[f"grp-{digest}"] = ordered
    return groups


@dataclass(frozen=True)
class SplitAssignment:
    by_group: dict[str, str] = field(default_factory=dict)
    by_example: dict[str, str] = field(default_factory=dict)
    groups: dict[str, tuple[str, ...]] = field(default_factory=dict)
    capability_distribution: dict[str, dict[str, int]] = field(default_factory=dict)

    def split_of(self, example_id: str) -> str:
        return self.by_example[example_id]

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "by_group": dict(sorted(self.by_group.items())),
            "by_example": dict(sorted(self.by_example.items())),
            "groups": {k: list(v) for k, v in sorted(self.groups.items())},
            "capability_distribution": {
                k: dict(sorted(v.items()))
                for k, v in sorted(self.capability_distribution.items())
            },
        }


def _assign_ordered(group_ids: Sequence[str], ratios: Mapping[str, float]) -> dict[str, str]:
    """並んだグループ列を、比率どおりに決定的へ割り当てる。

    累積比率方式。乱数を使わないので再実行で同じ結果になる。
    """
    names = sorted(ratios)
    total = sum(ratios[n] for n in names)
    if total <= 0:
        raise ValueError("split ratios must sum to a positive number")

    assignment: dict[str, str] = {}
    counts = {n: 0 for n in names}
    placed = 0
    for group_id in group_ids:
        placed += 1
        # 今この1件を置いたとき、目標比からの乖離が最も大きい split に入れる
        best = None
        best_deficit = None
        for name in names:
            target = ratios[name] / total * placed
            deficit = target - counts[name]
            if best_deficit is None or deficit > best_deficit:
                best, best_deficit = name, deficit
        assert best is not None
        assignment[group_id] = best
        counts[best] += 1
    return assignment


def largest_group_ratio(groups: Mapping[str, Sequence[str]], total: int) -> float:
    """最大グループが全体に占める割合。退化の検査に使う。

    1.0 に近ければ全件が1グループに畳まれており、分割できない。
    """
    if not groups or total <= 0:
        return 0.0
    return max(len(members) for members in groups.values()) / total


def vocabulary_overlap(
    left: Iterable[GroupItem], right: Iterable[GroupItem]
) -> dict[str, Any]:
    """2つの集合の述語語彙の重なりを測る。

    G3 の診断で使った指標を再利用可能にしたもの。
    dev_tune -> dev_eval が 96.2%、dev -> 凍結が 7.1% だった。
    前者が高いほど dev_eval は汎化を測れていない。
    """
    left_vocab = {p for item in left for p in item.predicates}
    right_vocab = {p for item in right for p in item.predicates}
    shared = left_vocab & right_vocab
    return {
        "left_size": len(left_vocab),
        "right_size": len(right_vocab),
        "shared": len(shared),
        "right_covered_by_left": len(shared) / len(right_vocab) if right_vocab else 0.0,
    }


def assign_splits(
    items: Sequence[GroupItem],
    *,
    ratios: Mapping[str, float] | None = None,
    by_vocabulary: bool = False,
) -> SplitAssignment:
    """意味族グループ単位で split を割り当てる。

    同一グループは必ず同一 split に入る。能力層 (L0-L6) は層ごとに
    比率を合わせにいくが、グループ隔離とぶつかった場合は隔離を優先し、
    結果の分布を `capability_distribution` に残す。
    """
    ratios = dict(ratios or DEFAULT_RATIOS)
    groups = build_groups(items, by_vocabulary=by_vocabulary)
    capability_by_example = {item.example_id: item.capability for item in items}

    # グループの代表能力層は、所属例の能力層のうち辞書順最小に固定する
    # （多数決は同数時に不定になりうるため、決定性を優先する）。
    group_capability: dict[str, str] = {}
    for group_id, member_ids in groups.items():
        caps = sorted({capability_by_example.get(m, "") for m in member_ids})
        group_capability[group_id] = caps[0] if caps else ""

    by_stratum: dict[str, list[str]] = defaultdict(list)
    for group_id in sorted(groups):
        by_stratum[group_capability[group_id]].append(group_id)

    by_group: dict[str, str] = {}
    for stratum in sorted(by_stratum):
        # グループIDの辞書順（= 内容ハッシュ順）で並べる。決定的かつ偏らない。
        by_group.update(_assign_ordered(sorted(by_stratum[stratum]), ratios))

    by_example: dict[str, str] = {}
    for group_id, member_ids in groups.items():
        for example_id in member_ids:
            by_example[example_id] = by_group[group_id]

    distribution: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for example_id, split in by_example.items():
        distribution[split][capability_by_example.get(example_id, "")] += 1

    return SplitAssignment(
        by_group=by_group,
        by_example=by_example,
        groups=groups,
        capability_distribution={k: dict(v) for k, v in distribution.items()},
    )


def _keys_of(rows: Iterable[Mapping[str, Any]]) -> dict[str, set[str]]:
    keys: dict[str, set[str]] = {name: set() for name in OVERLAP_KEYS}
    for row in rows:
        for name in OVERLAP_KEYS:
            if name == "normalized_input":
                raw = row.get("normalized_input") or row.get("input") or row.get("paraphrase") or ""
                value = normalize_text(str(raw))
            else:
                value = str(row.get(name, "") or "")
            if value:
                keys[name].add(value)
    return keys


def check_overlap(
    splits: Mapping[str, Iterable[Mapping[str, Any]]],
    *,
    must_be_disjoint: Sequence[tuple[str, str]] = (
        (TRAIN, DEV_EVAL),
        (TRAIN, FROZEN_EVAL),
        (DEV_EVAL, FROZEN_EVAL),
    ),
) -> dict[str, dict[str, list[str]]]:
    """split 間の重なりを鍵ごとに列挙する。

    戻り値は `{"train|dev_eval": {"ast_family_id": [...], ...}, ...}`。
    すべて空でなければ P4-090 の完了条件5を満たさない。
    """
    keyed = {name: _keys_of(rows) for name, rows in splits.items()}
    report: dict[str, dict[str, list[str]]] = {}
    for left, right in must_be_disjoint:
        if left not in keyed or right not in keyed:
            continue
        pair: dict[str, list[str]] = {}
        for name in OVERLAP_KEYS:
            shared = sorted(keyed[left][name] & keyed[right][name])
            if shared:
                pair[name] = shared
        report[f"{left}|{right}"] = pair
    return report
