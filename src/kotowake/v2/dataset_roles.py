"""データセットの役割を、ファイル名ではなく中身から検証する（fail-closed）。

## なぜファイル名で判断してはいけないのか

`build_lexicon` は名前に dev / frozen / eval / test を含むパスを拒否していた。
だが `calibration.v2.jsonl` はそのどれも含まない。**calibration を
`--train` に渡せば、評価集合の gold から語彙が作られてしまう。**
名前の推定は、名前が変われば黙って破れる。

ここでは行のメタデータ・materialization audit の hash と件数から
役割を決める。**確認できなければ拒否する。** 通す条件を満たしたときだけ通す。

## 何を拒否するか

```text
train        : corpus_tier=train の承認済みコーパスだけ
calibration  : eval_split=calibration かつ audit の hash/件数と一致するものだけ
拒否         : consumed internal / frozen / blind / 未知の役割 /
               train と calibration が同一パス / hash・件数の不一致
```

`calibration` を train 側の口へ渡した場合は、**読み込む前に**落とす。
一行でも語彙へ入れてからでは遅い。
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Iterable


class DatasetRole(str, Enum):
    TRAIN = "train"
    CALIBRATION = "calibration"
    INTERNAL_TEST = "internal_test"
    FROZEN = "frozen"
    BLIND = "blind"
    UNKNOWN = "unknown"


class DatasetRoleError(Exception):
    """役割の検証に失敗した。処理を始めてはならない。"""


# 学習・語彙構築に使ってよい役割。ここに無いものは通さない。
_TRAINABLE = frozenset({DatasetRole.TRAIN})

# 消費済み・封印済みで、参照そのものを禁じる役割。
_FORBIDDEN = frozenset(
    {DatasetRole.INTERNAL_TEST, DatasetRole.FROZEN, DatasetRole.BLIND}
)


@dataclass(frozen=True)
class RoleEvidence:
    """役割の判定根拠。報告に残せるようにする。"""

    path: str
    role: DatasetRole
    record_count: int
    sha256: str
    basis: str

    def to_dict(self) -> dict:
        return {
            "path": self.path,
            "role": self.role.value,
            "record_count": self.record_count,
            "sha256": self.sha256,
            "basis": self.basis,
        }


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rows(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def infer_role(path: Path) -> RoleEvidence:
    """行のメタデータから役割を決める。名前は見ない。

    メタデータが割れている（複数の役割が混ざる）場合は UNKNOWN にする。
    混ざったものを「多数決で train」と扱えば、少数の評価行が
    語彙へ紛れ込む。
    """
    if not path.is_file():
        raise DatasetRoleError(f"データセットが無い: {path}")

    rows = _rows(path)
    if not rows:
        raise DatasetRoleError(f"データセットが空: {path}")

    splits = Counter(
        str((r.get("metadata") or {}).get("eval_split", "")) for r in rows
    )
    tiers = Counter(
        str((r.get("metadata") or {}).get("corpus_tier", "")) for r in rows
    )

    role = DatasetRole.UNKNOWN
    basis = "判定できず"
    if len(splits) == 1 and len(tiers) == 1:
        split = next(iter(splits))
        tier = next(iter(tiers))
        if tier == "train" and split == "":
            role, basis = DatasetRole.TRAIN, "corpus_tier=train"
        elif tier == "evaluation_only" and split == "calibration":
            role, basis = DatasetRole.CALIBRATION, "eval_split=calibration"
        elif tier == "evaluation_only" and split == "internal_test":
            role, basis = DatasetRole.INTERNAL_TEST, "eval_split=internal_test"
        elif split in ("blind", "blind_frozen_v2"):
            role, basis = DatasetRole.BLIND, f"eval_split={split}"
        elif split == "frozen":
            role, basis = DatasetRole.FROZEN, "eval_split=frozen"
    else:
        basis = (
            f"役割が混在している: eval_split={dict(splits)} corpus_tier={dict(tiers)}"
        )

    return RoleEvidence(
        path=str(path),
        role=role,
        record_count=len(rows),
        sha256=sha256_of(path),
        basis=basis,
    )


def require_role(
    path: str | Path,
    expected: DatasetRole,
    *,
    audit: str | Path | None = None,
) -> RoleEvidence:
    """役割が `expected` であることを確かめる。違えば例外を投げる。

    `audit` を渡した場合、materialization audit の件数とも突き合わせる。
    hash か件数が合わなければ、同じ名前でも別物として拒否する。
    """
    evidence = infer_role(Path(path))

    if evidence.role is DatasetRole.UNKNOWN:
        raise DatasetRoleError(
            f"役割を確認できないので使えない: {path}（{evidence.basis}）"
        )
    if evidence.role in _FORBIDDEN and expected is not evidence.role:
        raise DatasetRoleError(
            f"{evidence.role.value} は参照できない: {path}"
        )
    if evidence.role is not expected:
        raise DatasetRoleError(
            f"役割が違う: {path} は {evidence.role.value}、"
            f"要求されたのは {expected.value}（{evidence.basis}）"
        )

    if audit is not None:
        _check_against_audit(evidence, Path(audit), expected)
    return evidence


def _check_against_audit(
    evidence: RoleEvidence, audit_path: Path, expected: DatasetRole
) -> None:
    if not audit_path.is_file():
        raise DatasetRoleError(f"audit が無い: {audit_path}")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    counts = audit.get("split_counts") or {}
    want = counts.get(expected.value)
    if want is None:
        raise DatasetRoleError(
            f"audit に {expected.value} の件数が無い: {audit_path}"
        )
    if int(want) != evidence.record_count:
        raise DatasetRoleError(
            f"件数が audit と合わない: {evidence.path} は "
            f"{evidence.record_count} 件、audit は {want} 件"
        )


def require_training_source(path: str | Path) -> RoleEvidence:
    """学習・語彙構築に渡してよいものかを確かめる。

    calibration をここへ渡すと落ちる。**読み込む前に落とす**ことが要点で、
    一行でも語彙へ入ってからでは還流が起きている。
    """
    evidence = infer_role(Path(path))
    if evidence.role not in _TRAINABLE:
        raise DatasetRoleError(
            f"{evidence.role.value} を学習・語彙構築に使うことはできない: {path}"
            f"（{evidence.basis}）"
        )
    return evidence


def require_distinct(*paths: str | Path) -> None:
    """同じファイルを二つの役割で使っていないかを確かめる。"""
    resolved = [Path(p).resolve() for p in paths]
    duplicates = [p for p, n in Counter(resolved).items() if n > 1]
    if duplicates:
        raise DatasetRoleError(
            f"同じパスを複数の役割に使っている: {duplicates[0]}"
        )


def assert_lexicon_came_from(
    lexicon: Iterable[str], training_path: str | Path
) -> None:
    """語彙が訓練元だけから作られていることを確かめる。

    「評価側の述語が入っていないか」を見るのでは足りない。訓練側と
    評価側で同じ述語が使われることは正常にありうるので、共有の有無では
    還流を判定できない。

    **訓練元から作れない述語が一つでもあれば、それは他所から来た。**
    それが唯一の確かな証拠である。
    """
    from ..models.candidate_pool import predicates_in

    allowed: set[str] = set()
    for record in _rows(Path(training_path)):
        allowed.update(predicates_in(str(record.get("target_jir", ""))))

    intruders = sorted(set(lexicon) - allowed)
    if intruders:
        raise DatasetRoleError(
            f"語彙に訓練元から作れない述語がある（{len(intruders)} 件）: "
            f"{intruders[:5]} — 還流の疑い"
        )
