"""評価に使う成果物を、**外から**固定する。

## なぜ manifest の自己 hash では足りないのか

`load_boundary_manifest` は manifest 自身の `manifest_sha256` を再計算して
照合する。改竄は捕まる。だが**偽データを作り、それに合わせた manifest を
作り、正しく自己署名すれば通る。** 自己署名は「この manifest は
書き換えられていない」ことしか言わず、「この manifest が正しいものか」は
言わない。

信頼のアンカーは manifest の外に要る。ここがそれである。

```text
policy   : 追跡されたコードに、canonical path と dataset ID と
           期待する commitment を書き固める
実験 CLI : 任意の manifest を受け取らず、policy 名から解決する
更新     : 成果物を差し替えるには、**このファイルの変更が要る**
           = レビューと履歴に残る
```

## テストでは差し替えられる

`resolve` に policy を渡せば、実物に触らずに検査できる。
本番経路は既定の `EVALUATION_POLICIES` を使う。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]


class PolicyError(Exception):
    """policy に無い成果物を使おうとした、または commitment が違う。"""


@dataclass(frozen=True)
class DatasetPolicy:
    """一つの評価用成果物の固定。

    `boundary_commitment` / `audit_commitment` は manifest 側の
    `manifest_sha256` / `audit_sha256` に一致すべき値である。
    **成果物の SHA ではなく、成果物を保証する文書の SHA** を固定する。
    そこが動けば、内容が同じでも別物として扱う。
    """

    name: str
    dataset_path: str
    dataset_id: str
    role: str
    record_count: int
    boundary_path: str = ""
    boundary_commitment: str = ""
    audit_path: str = ""
    audit_commitment: str = ""
    audit_key: str = ""

    def resolved_dataset(self) -> Path:
        return _ROOT / self.dataset_path

    def resolved_boundary(self) -> Path | None:
        return (_ROOT / self.boundary_path) if self.boundary_path else None

    def resolved_audit(self) -> Path | None:
        return (_ROOT / self.audit_path) if self.audit_path else None


# ---- 現在固定しているもの ------------------------------------------------
#
# 値を変えるときは、**このファイルの差分がレビューに乗る**。
# 成果物を黙って差し替えることはできない。

TRAIN_ACTIVE_V3 = DatasetPolicy(
    name="train-active-v3",
    dataset_path="examples/v2_corpus_train_v3.jsonl",
    dataset_id="active-train-v3",
    role="train",
    record_count=2370,
    boundary_path="docs/evaluation/v2-boundaries/train-active-v3.boundary.json",
    boundary_commitment=(
        "sha256:ad19b48c9172f8229fc7e01f8d017f87f51fd2bcff3965f210739c961c58d590"
    ),
)

CALIBRATION_20260801_V2 = DatasetPolicy(
    name="calibration-20260801-v2",
    dataset_path="examples/evaluation_v2/20260801-v2/calibration.v2.jsonl",
    dataset_id="calibration",
    role="calibration",
    record_count=1187,
    audit_path="examples/evaluation_v2/20260801-v2/materialization-audit.json",
    audit_commitment=(
        "sha256:2ce8468ceea36a05e2d632e7f822bd825ae96dafaf77883ce3e0e4f1af68b7b8"
    ),
    audit_key="calibration_v2",
)

# ---- 注釈契約 v1（jir-annotation-contract.v1）------------------------------
#
# 旧版は残す。契約の版が違えば gold の書き方が違い、**数字を直接比べられない**。
# 消して置き換えると、比べられないもの同士を並べたことが後から見えなくなる。

TRAIN_ACTIVE_V4 = DatasetPolicy(
    name="train-active-v4",
    dataset_path="examples/v2_corpus_train_v4.jsonl",
    dataset_id="active-train-v4",
    role="train",
    record_count=2370,
    boundary_path="docs/evaluation/v2-boundaries/train-active-v4.boundary.json",
    boundary_commitment=(
        "sha256:4a7d2440fbeb85796145fdaf60879ff52bdade7c4e614d1d709d7b7ee954e156"
    ),
)

CALIBRATION_20260805_V3 = DatasetPolicy(
    name="calibration-20260805-v3",
    dataset_path="examples/evaluation_v2/20260805-v3/calibration.v2.jsonl",
    dataset_id="calibration",
    role="calibration",
    record_count=1187,
    audit_path="examples/evaluation_v2/20260805-v3/materialization-audit.json",
    audit_commitment=(
        "sha256:3eba2cfbf4e01a36a21de0f2db5f46aed739bbdc3ee478703e1522d73f62a168"
    ),
    audit_key="calibration_v2",
)

# ---- R6（主体は動作主）を反映した版 ---------------------------------------
#
# 深層格の定義を決めたので、gold の書き方が変わった。旧版はやはり残す。

TRAIN_ACTIVE_V5 = DatasetPolicy(
    name="train-active-v5",
    dataset_path="examples/v2_corpus_train_v5.jsonl",
    dataset_id="active-train-v5",
    role="train",
    record_count=2370,
    boundary_path="docs/evaluation/v2-boundaries/train-active-v5.boundary.json",
    boundary_commitment=(
        "sha256:cae4de2c2b3bb1147616eb15c82e1dbd46d9648d03e5c54af0a30d5c9e595d43"
    ),
)

# ---- role-coverage successor (P4-105B) ------------------------------------
#
# v6 is historical: its reviewed rows retain quarantine-era derived metadata
# and it is intentionally not registered as an active training policy.  v7 is
# a newly materialized package whose four reviewed rows were recomputed from
# target JIR through AST, logic, Trace, and the deterministic answer renderer.
TRAIN_ACTIVE_V7_ROLECOV = DatasetPolicy(
    name="train-active-v7-rolecov",
    dataset_path="examples/v2_corpus_train_v7_rolecov.jsonl",
    dataset_id="active-train-v7-rolecov",
    role="train",
    record_count=2374,
    boundary_path="docs/evaluation/v2-boundaries/train-active-v7-rolecov.boundary.json",
    boundary_commitment=(
        "sha256:ecd40db59e2ea8239272ece713dd7a2cd5fee6103b9dc76ff7904c9cbdc10328"
    ),
)

CALIBRATION_20260806_V4 = DatasetPolicy(
    name="calibration-20260806-v4",
    dataset_path="examples/evaluation_v2/20260806-v4/calibration.v2.jsonl",
    dataset_id="calibration",
    role="calibration",
    record_count=1187,
    audit_path="examples/evaluation_v2/20260806-v4/materialization-audit.json",
    audit_commitment=(
        "sha256:8feac06485fd214ab6910b74dee0252f79170c06785ed32d717ab6106ee9dfdc"
    ),
    audit_key="calibration_v2",
)

ROLE_CANDIDATE_DEV_V1 = DatasetPolicy(
    name="role-candidate-dev-v1",
    dataset_path="examples/role_candidate_dev_v1.jsonl",
    dataset_id="role-candidate-dev-v1",
    role="candidate_dev",
    record_count=72,
    boundary_path="docs/evaluation/v2-boundaries/role-candidate-dev-v1.boundary.json",
    boundary_commitment=(
        "sha256:d12fde4c3f90df23b8f116bee4723a3d000435b80d5f062c106e4e5958248875"
    ),
)

# P4-106 role-coverage package.  The three probe policies share the same
# DatasetRole for fail-closed compatibility, but their paths, split contracts,
# and boundary commitments are distinct and cannot be substituted.
ROLE_CORPUS_V2_TRAIN = DatasetPolicy(
    name="role-corpus-v2-train",
    dataset_path="examples/role_corpus_v2_train.jsonl",
    dataset_id="role_corpus_v2_train",
    role="train",
    record_count=280,
    boundary_path="docs/evaluation/v2-boundaries/role_corpus_v2_train.boundary.json",
    boundary_commitment="sha256:d2a146340d7bbafb037dcfac9714cf84ee5ea790848529cc1f234e186b0afa9c",
)

ROLE_CORPUS_V2_CANDIDATE_DEV = DatasetPolicy(
    name="role-corpus-v2-candidate-dev",
    dataset_path="examples/role_corpus_v2_candidate_dev.jsonl",
    dataset_id="candidate_dev_v2",
    role="candidate_dev",
    record_count=70,
    boundary_path="docs/evaluation/v2-boundaries/candidate_dev_v2.boundary.json",
    boundary_commitment="sha256:2ff565e6ab4494d908603ad5540f37d364f2977f0196c8b6e85796f45fb4eeb4",
)

ROLE_CORPUS_V2_SELECTOR_TUNE = DatasetPolicy(
    name="role-corpus-v2-selector-tune",
    dataset_path="examples/role_corpus_v2_selector_tune.jsonl",
    dataset_id="selector_tune_v1",
    role="candidate_dev",
    record_count=70,
    boundary_path="docs/evaluation/v2-boundaries/selector_tune_v1.boundary.json",
    boundary_commitment="sha256:6bc411878c5c2657b8cdff21fab1a317f52d5d915cd297697196fef5e0bb4587",
)

ROLE_CORPUS_V2_SELECTOR_HOLDOUT = DatasetPolicy(
    name="role-corpus-v2-selector-holdout",
    dataset_path="examples/role_corpus_v2_selector_holdout.jsonl",
    dataset_id="selector_holdout_v1",
    role="candidate_dev",
    record_count=70,
    boundary_path="docs/evaluation/v2-boundaries/selector_holdout_v1.boundary.json",
    boundary_commitment="sha256:2a3c0262bbe2afe82e61b599bd56acdccdc3bb4f39520f9d065a8a314a8b588b",
)

EVALUATION_POLICIES: dict[str, DatasetPolicy] = {
    policy.name: policy
    for policy in (
        TRAIN_ACTIVE_V3,
        CALIBRATION_20260801_V2,
        TRAIN_ACTIVE_V4,
        CALIBRATION_20260805_V3,
        TRAIN_ACTIVE_V5,
        CALIBRATION_20260806_V4,
        TRAIN_ACTIVE_V7_ROLECOV,
        ROLE_CANDIDATE_DEV_V1,
        ROLE_CORPUS_V2_TRAIN,
        ROLE_CORPUS_V2_CANDIDATE_DEV,
        ROLE_CORPUS_V2_SELECTOR_TUNE,
        ROLE_CORPUS_V2_SELECTOR_HOLDOUT,
    )
}

# 成果物ごとの注釈契約の版。版をまたいだ比較を禁じるための表であり、
# **数字を並べる前にここを見る**。
ANNOTATION_CONTRACT: dict[str, str] = {
    TRAIN_ACTIVE_V3.name: "jir-annotation-contract.v0",
    CALIBRATION_20260801_V2.name: "jir-annotation-contract.v0",
    TRAIN_ACTIVE_V4.name: "jir-annotation-contract.v1",
    CALIBRATION_20260805_V3.name: "jir-annotation-contract.v1",
    TRAIN_ACTIVE_V5.name: "jir-annotation-contract.v1+R6",
    CALIBRATION_20260806_V4.name: "jir-annotation-contract.v1+R6",
    TRAIN_ACTIVE_V7_ROLECOV.name: "jir-annotation-contract.v1+R6",
    ROLE_CANDIDATE_DEV_V1.name: "jir-annotation-contract.v1+R6",
    ROLE_CORPUS_V2_TRAIN.name: "jir-annotation-contract.v1+R6",
    ROLE_CORPUS_V2_CANDIDATE_DEV.name: "jir-annotation-contract.v1+R6",
    ROLE_CORPUS_V2_SELECTOR_TUNE.name: "jir-annotation-contract.v1+R6",
    ROLE_CORPUS_V2_SELECTOR_HOLDOUT.name: "jir-annotation-contract.v1+R6",
}


def contract_of(name: str) -> str:
    """成果物の注釈契約の版。登録が無ければ拒否する。"""
    try:
        return ANNOTATION_CONTRACT[name]
    except KeyError as exc:
        raise PolicyError(f"注釈契約の版が登録されていない成果物: {name!r}") from exc


def require_same_contract(*names: str) -> str:
    """比べようとしている成果物が同じ契約の版かを確かめる。

    版が違えば同じ意味の出力が別々に採点される。**混ぜた時点で数字は意味を失う。**
    """
    versions = {name: contract_of(name) for name in names}
    distinct = set(versions.values())
    if len(distinct) > 1:
        raise PolicyError(f"注釈契約の版が混在している: {versions}")
    return distinct.pop() if distinct else ""


def resolve(
    name: str, policies: dict[str, DatasetPolicy] | None = None
) -> DatasetPolicy:
    """policy 名から成果物を引く。知らない名前は拒否する。

    実験 CLI はパスを直接受け取らない。**受け取れば、policy を
    迂回できてしまう。**
    """
    table = EVALUATION_POLICIES if policies is None else policies
    try:
        return table[name]
    except KeyError as exc:
        raise PolicyError(
            f"policy に無い成果物: {name!r}（登録済み: {sorted(table)}）"
        ) from exc
