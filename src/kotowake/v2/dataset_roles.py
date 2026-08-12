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
    CANDIDATE_DEV = "candidate_dev"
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
        if tier == "train" and split in (
            "", "role_corpus_v2_train", "role_corpus_v3_train", "role_corpus_v4_train",
            "role_corpus_v5_train", "role_corpus_v6_train", "role_corpus_v16_train", "role_corpus_v17_train", "role_corpus_v18_train", "role_corpus_v19_train", "structural_corpus_v1_train", "structural_corpus_v2_train", "structural_v2_corpus_v1_train"
        ):
            role, basis = DatasetRole.TRAIN, f"corpus_tier=train,eval_split={split or '<empty>'}"
        elif tier == "evaluation_only" and split == "calibration":
            role, basis = DatasetRole.CALIBRATION, "eval_split=calibration"
        elif tier == "evaluation_only" and split == "internal_test":
            role, basis = DatasetRole.INTERNAL_TEST, "eval_split=internal_test"
        elif split in ("blind", "blind_frozen_v2"):
            role, basis = DatasetRole.BLIND, f"eval_split={split}"
        elif (tier == "frozen_eval" and split in ("selector_holdout_v3", "selector_holdout_v4", "selector_holdout_v5", "selector_holdout_v6", "selector_holdout_v7", "selector_holdout_v8", "selector_holdout_v9", "selector_holdout_v10", "role_selector_holdout_v16", "role_selector_holdout_v17", "role_selector_holdout_v18", "role_selector_holdout_v19", "structural_selector_holdout_v1", "structural_v2_selector_holdout_v1")) or split == "frozen":
            role, basis = DatasetRole.FROZEN, f"eval_split={split}"
        elif tier == "probe" and split in (
            "candidate_dev", "candidate_dev_v2", "selector_tune_v1",
            "selector_holdout_v1", "role_corpus_v3_candidate_dev", "selector_tune_v2",
            "selector_tune_v4", "selector_tune_v5", "selector_tune_v6", "selector_tune_v7", "role_candidate_dev_v16", "role_selector_tune_v16", "role_candidate_dev_v17", "role_selector_tune_v17", "role_candidate_dev_v18", "role_selector_tune_v18", "role_candidate_dev_v19", "role_selector_tune_v19", "structural_candidate_dev_v1", "structural_selector_tune_v1", "structural_v2_candidate_dev_v1", "structural_v2_selector_tune_v1"
        ):
            role, basis = DatasetRole.CANDIDATE_DEV, f"corpus_tier=probe,eval_split={split}"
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
    audit_key: str = "",
) -> RoleEvidence:
    """役割が `expected` であることを確かめる。違えば例外を投げる。

    `audit` を渡した場合、materialization audit に記録された
    **SHA-256 と件数の両方**と突き合わせる。件数だけでは、
    同じ件数のまま 1 バイト書き換えた集合を通してしまう。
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
        _check_against_audit(evidence, Path(audit), expected, audit_key)
    return evidence


def _check_against_audit(
    evidence: RoleEvidence,
    audit_path: Path,
    expected: DatasetRole,
    audit_key: str,
) -> None:
    """materialization audit の `outputs` にある file / count / sha256 と照合する。

    **audit 自身の真正性も確かめる。** 内容だけを信じると、偽 calibration と
    偽 audit を対で作れば通ってしまう。`load_materialization_audit` が
    `audit_sha256` を再計算して照合する。

    そのうえで hash を見る。件数だけを比べていた時期があり、
    同じ件数のまま 1 バイト改変した集合が通った。
    """
    from .eval_materialize import load_materialization_audit

    if not audit_path.is_file():
        raise DatasetRoleError(f"audit が無い: {audit_path}")
    try:
        audit = load_materialization_audit(audit_path)
    except Exception as exc:
        raise DatasetRoleError(
            f"materialization audit が自己検証に失敗した: {audit_path}"
            f"（{type(exc).__name__}: {exc}）"
        ) from exc

    key = audit_key or _DEFAULT_AUDIT_KEYS.get(expected, "")
    outputs = audit.get("outputs") or {}
    entry = outputs.get(key)
    if entry is None:
        raise DatasetRoleError(
            f"audit の outputs に {key!r} が無い: {audit_path}"
        )

    want_file = str(entry.get("file", ""))
    if want_file and Path(evidence.path).name != want_file:
        raise DatasetRoleError(
            f"ファイル名が audit と合わない: {Path(evidence.path).name} "
            f"は audit の {want_file} ではない"
        )

    want_count = entry.get("count")
    if want_count is not None and int(want_count) != evidence.record_count:
        raise DatasetRoleError(
            f"件数が audit と合わない: {evidence.path} は "
            f"{evidence.record_count} 件、audit は {want_count} 件"
        )

    want_sha = str(entry.get("sha256", "")).removeprefix("sha256:")
    if not want_sha:
        raise DatasetRoleError(
            f"audit に {key} の sha256 が無い。hash 無しでは封鎖できない"
        )
    if want_sha != evidence.sha256:
        raise DatasetRoleError(
            f"SHA-256 が audit と一致しない: {evidence.path}\n"
            f"  実物  : {evidence.sha256}\n"
            f"  audit : {want_sha}"
        )


_DEFAULT_AUDIT_KEYS = {
    DatasetRole.CALIBRATION: "calibration_v2",
    DatasetRole.INTERNAL_TEST: "internal_v2",
}


def require_policy(policy, *, policies=None) -> RoleEvidence:
    """policy 名で固定された成果物を検証する。

    **これが本番経路の入口である。** 呼び出し側は manifest のパスを
    自由に渡せない。渡せれば policy を迂回できる。

    検証は三段。

    ```text
    1. policy に固定した commitment と、manifest 自身の commitment が一致するか
       -> 偽データ + 正しく自己署名した偽 manifest は**ここで落ちる**
    2. manifest 自身の自己検証
    3. manifest の内容と実物（dataset_id / role / count / source_sha256）
    ```

    1 を抜くと、自己署名さえ正しければ何でも通る。
    自己署名は「書き換えられていない」としか言わず、
    「正しいものである」とは言わない。
    """
    from .eval_policy import DatasetPolicy, PolicyError, resolve

    if isinstance(policy, str):
        policy = resolve(policy, policies)
    if not isinstance(policy, DatasetPolicy):
        raise DatasetRoleError(f"policy ではない: {policy!r}")

    dataset = policy.resolved_dataset()

    if policy.boundary_path:
        boundary = policy.resolved_boundary()
        _require_pinned_commitment(
            boundary, policy.boundary_commitment, "manifest_sha256", policy.name
        )
        return require_boundary(
            dataset, boundary, expected_dataset_id=policy.dataset_id
        )

    if policy.audit_path:
        audit = policy.resolved_audit()
        _require_pinned_commitment(
            audit, policy.audit_commitment, "audit_sha256", policy.name
        )
        try:
            role = DatasetRole(policy.role)
        except ValueError as exc:
            raise DatasetRoleError(f"policy の role が未知: {policy.role!r}") from exc
        return require_role(dataset, role, audit=audit, audit_key=policy.audit_key)

    raise DatasetRoleError(
        f"policy {policy.name!r} に boundary も audit も無い。"
        "固定するものが無ければ検証にならない"
    )


def _require_pinned_commitment(
    path: Path | None, expected: str, field: str, policy_name: str
) -> None:
    """policy に固定した commitment と、文書が名乗る commitment を照合する。

    **成果物の SHA ではなく、それを保証する文書の SHA を見る。**
    偽データに合わせて偽 manifest を正しく自己署名しても、
    その commitment は policy の値と違う。
    """
    if path is None or not path.is_file():
        raise DatasetRoleError(f"policy {policy_name}: 文書が無い: {path}")
    if not expected:
        raise DatasetRoleError(
            f"policy {policy_name} に commitment が固定されていない。"
            "固定しなければ外部アンカーにならない"
        )
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetRoleError(
            f"policy {policy_name}: 文書を読めない: {path}（{type(exc).__name__}）"
        ) from exc

    claimed = str(document.get(field, ""))
    if claimed != expected:
        raise DatasetRoleError(
            f"policy {policy_name}: {field} が固定値と違う\n"
            f"  文書   : {claimed}\n"
            f"  policy : {expected}\n"
            "  成果物を更新するなら eval_policy.py の変更が要る"
        )


def require_boundary(
    path: str | Path,
    boundary: str | Path,
    *,
    expected_dataset_id: str = "",
) -> RoleEvidence:
    """boundary manifest と照合する。**manifest 自身の真正性も確かめる。**

    manifest の内容だけを信じると、偽データと偽 manifest を対で作れば
    通ってしまう。`BoundaryManifest.validate()` が
    `manifest_sha256` を再計算して照合するので、それを通す。

    そのうえで dataset_id / role / record_count / source_sha256 を見る。
    `source_sha256` を検証しなければ、全行に `corpus_tier=train` を
    付けただけの別ファイルが通る。
    """
    from .eval_boundaries import load_boundary_manifest

    boundary_path = Path(boundary)
    if not boundary_path.is_file():
        raise DatasetRoleError(f"boundary manifest が無い: {boundary_path}")

    try:
        manifest = load_boundary_manifest(boundary_path)
    except Exception as exc:
        # 読めないことと commitment 不一致は、どちらも
        # 「この manifest を信用できない」という同じ結論になる。
        raise DatasetRoleError(
            f"boundary manifest が自己検証に失敗した（読み込み時）: "
            f"{boundary_path}（{type(exc).__name__}: {exc}）"
        ) from exc

    # manifest 自身の commitment。偽 manifest はここで落ちる。
    problems = manifest.validate()
    if problems:
        raise DatasetRoleError(
            f"boundary manifest が自己検証に失敗した: {boundary_path}\n"
            f"  {', '.join(problems)}"
        )

    if expected_dataset_id and manifest.dataset_id != expected_dataset_id:
        raise DatasetRoleError(
            f"boundary の dataset_id が違う: {manifest.dataset_id!r} "
            f"（期待 {expected_dataset_id!r}）"
        )

    try:
        expected = DatasetRole(manifest.role)
    except ValueError as exc:
        raise DatasetRoleError(
            f"boundary の role が未知: {manifest.role!r}"
        ) from exc

    evidence = infer_role(Path(path))
    if evidence.role is not expected:
        raise DatasetRoleError(
            f"役割が boundary と違う: {path} は {evidence.role.value}、"
            f"boundary は {expected.value}"
        )
    if int(manifest.record_count) != evidence.record_count:
        raise DatasetRoleError(
            f"件数が boundary と合わない: {evidence.record_count} 件、"
            f"boundary は {manifest.record_count} 件"
        )

    want_sha = str(manifest.source_sha256).removeprefix("sha256:")
    if want_sha != evidence.sha256:
        raise DatasetRoleError(
            f"SHA-256 が boundary と一致しない: {evidence.path}\n"
            f"  実物     : {evidence.sha256}\n"
            f"  boundary : {want_sha}"
        )
    return evidence


def require_row_contract(
    path: str | Path,
    *,
    corpus_tier: str = "",
    eval_split: str = "",
    review_status: str = "",
) -> int:
    """全行が指定のメタデータを持つことを確かめる。

    一行でも欠ければ落とす。「ほとんどが approved」では契約にならない。
    """
    rows = _rows(Path(path))
    wanted = {
        "corpus_tier": corpus_tier,
        "eval_split": eval_split,
        "review_status": review_status,
    }
    for field, want in wanted.items():
        if not want:
            continue
        bad = [
            index
            for index, record in enumerate(rows, start=1)
            if str((record.get("metadata") or {}).get(field, "")) != want
        ]
        if bad:
            raise DatasetRoleError(
                f"{path}: {len(bad)} 行が {field}={want!r} を満たさない"
                f"（最初は {bad[0]} 行目）"
            )
    return len(rows)


def require_training_source(path: str | Path) -> RoleEvidence:
    """学習・語彙構築に渡してよいものかを確かめる。

    calibration をここへ渡すと落ちる。

    **正確に言えば「一行も読まない」わけではない。** 役割の判定自体が
    メタデータの読み取りを要するので、ファイルは読む。要点は
    **語彙構築・学習といった下流処理へ渡す前に落とす**ことであり、
    述語が語彙へ入る前に止まる。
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
