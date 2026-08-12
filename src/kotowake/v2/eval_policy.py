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

ROLE_CANDIDATE_DEV_V2 = DatasetPolicy(
    name="role-candidate-dev-v2",
    dataset_path="examples/role_candidate_dev_v2.jsonl",
    dataset_id="role-candidate-dev-v2",
    role="candidate_dev",
    record_count=72,
    boundary_path="docs/evaluation/v2-boundaries/role-candidate-dev-v2.boundary.json",
    boundary_commitment="sha256:cabc21705e4ddc2a15efc5e91e69f35c741cf9a3eda1f23a9ac72d42ec5125aa",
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

ROLE_CORPUS_V3_TRAIN = DatasetPolicy(
    name="role-corpus-v3-train",
    dataset_path="examples/role_corpus_v3_train.jsonl",
    dataset_id="role_corpus_v3_train",
    role="train",
    record_count=280,
    boundary_path="docs/evaluation/v2-boundaries/role_corpus_v3_train.boundary.json",
    boundary_commitment="sha256:91b152a7a4b88a0544a5d5533b7b5323c070586118fe6d5f61856a5670301725",
)

ROLE_CORPUS_V3_CANDIDATE_DEV = DatasetPolicy(
    name="role-corpus-v3-candidate-dev",
    dataset_path="examples/role_corpus_v3_candidate_dev.jsonl",
    dataset_id="role_corpus_v3_candidate_dev",
    role="candidate_dev",
    record_count=70,
    boundary_path="docs/evaluation/v2-boundaries/role_corpus_v3_candidate_dev.boundary.json",
    boundary_commitment="sha256:958af4f50015381bc149b3e650bae6dd238892e6297c18385fd6530944240fb9",
)

ROLE_CORPUS_V3_SELECTOR_TUNE = DatasetPolicy(
    name="role-corpus-v3-selector-tune",
    dataset_path="examples/role_corpus_v3_selector_tune.jsonl",
    dataset_id="selector_tune_v2",
    role="candidate_dev",
    record_count=70,
    boundary_path="docs/evaluation/v2-boundaries/selector_tune_v2.boundary.json",
    boundary_commitment="sha256:ba858bec6901a14827ff45f073420a2edf62a792b8a9437d1d7eccd671475a37",
)

ROLE_CORPUS_V3_SELECTOR_HOLDOUT = DatasetPolicy(
    name="role-corpus-v3-selector-holdout",
    dataset_path="examples/role_corpus_v3_selector_holdout.jsonl",
    dataset_id="selector_holdout_v2",
    role="candidate_dev",
    record_count=70,
    boundary_path="docs/evaluation/v2-boundaries/selector_holdout_v2.boundary.json",
    boundary_commitment="sha256:186ea2d5d45b81ee0aa92fbf6dcaa9e273b43e39f8eae518500cd5c65e565e92",
)

ROLE_SELECTOR_HOLDOUT_V3 = DatasetPolicy(
    name="role-selector-holdout-v3",
    dataset_path="examples/role_selector_holdout_v3.jsonl",
    dataset_id="selector_holdout_v3",
    role="frozen",
    record_count=70,
    boundary_path="docs/evaluation/v2-boundaries/selector_holdout_v3.boundary.json",
    boundary_commitment="sha256:b6b2c0b64c0093ee7d3bf4990f4d30517984f0560bbf71ce09bb7eba0961256c",
)

ROLE_SELECTOR_HOLDOUT_V4 = DatasetPolicy(
    name="role-selector-holdout-v4",
    dataset_path="examples/role_selector_holdout_v4.jsonl",
    dataset_id="selector_holdout_v4",
    role="frozen",
    record_count=70,
    boundary_path="docs/evaluation/v2-boundaries/selector_holdout_v4.boundary.json",
    boundary_commitment="sha256:bca20e8890300fed3549286ecf668fc239259ec4350e3c1c65a2735e348de4f0",
)

ROLE_CORPUS_V4_TRAIN = DatasetPolicy(
    name="role-corpus-v4-train",
    dataset_path="examples/role_corpus_v4_train.jsonl",
    dataset_id="role_corpus_v4_train",
    role="train",
    record_count=210,
    boundary_path="docs/evaluation/v2-boundaries/role_corpus_v4_train.boundary.json",
    boundary_commitment="sha256:d705864f1cc7555fde73db11356dc803cfdb215185bf35f6f4c1ff0df496e889",
)

ROLE_CORPUS_V4_SELECTOR_TUNE = DatasetPolicy(
    name="role-corpus-v4-selector-tune",
    dataset_path="examples/role_corpus_v4_selector_tune.jsonl",
    dataset_id="role_corpus_v4_selector_tune",
    role="candidate_dev",
    record_count=70,
    boundary_path="docs/evaluation/v2-boundaries/role_corpus_v4_selector_tune.boundary.json",
    boundary_commitment="sha256:6b744ddc874c4ae68807b8269547250c7dcad749b0aa99d06f732547887cbca9",
)

ROLE_SELECTOR_HOLDOUT_V5 = DatasetPolicy(
    name="role-selector-holdout-v5",
    dataset_path="examples/role_selector_holdout_v5.jsonl",
    dataset_id="role_selector_holdout_v5",
    role="frozen",
    record_count=70,
    boundary_path="docs/evaluation/v2-boundaries/role_selector_holdout_v5.boundary.json",
    boundary_commitment="sha256:2f2d9dd048d0807f19541f8d52658b5a2e85b06caed8a5fb8ff51bac154ffb2f",
)

ROLE_CORPUS_V5_TRAIN = DatasetPolicy(
    name="role-corpus-v5-train",
    dataset_path="examples/role_corpus_v5_train.jsonl",
    dataset_id="role_corpus_v5_train",
    role="train",
    record_count=210,
    boundary_path="docs/evaluation/v2-boundaries/role_corpus_v5_train.boundary.json",
    boundary_commitment="sha256:8791ad396eb33201f90cd058c2d18e731b259919c9dbabb4f252411cca408b95",
)

ROLE_CORPUS_V5_SELECTOR_TUNE = DatasetPolicy(
    name="role-corpus-v5-selector-tune",
    dataset_path="examples/role_corpus_v5_selector_tune.jsonl",
    dataset_id="role_corpus_v5_selector_tune",
    role="candidate_dev",
    record_count=70,
    boundary_path="docs/evaluation/v2-boundaries/role_corpus_v5_selector_tune.boundary.json",
    boundary_commitment="sha256:fa29352166f90847e883ecf78b1564a8d7ea2b6d17875b4bcca65e6d50dd65e6",
)

ROLE_SELECTOR_HOLDOUT_V6 = DatasetPolicy(
    name="role-selector-holdout-v6",
    dataset_path="examples/role_selector_holdout_v6.jsonl",
    dataset_id="role_selector_holdout_v6",
    role="frozen",
    record_count=70,
    boundary_path="docs/evaluation/v2-boundaries/role_selector_holdout_v6.boundary.json",
    boundary_commitment="sha256:398af4a13b9d099b1b4a941284295771448f1badab239d2ebfa56a03d32b6bf0",
)

ROLE_SELECTOR_HOLDOUT_V7 = DatasetPolicy(
    name="role-selector-holdout-v7",
    dataset_path="examples/role_selector_holdout_v7.jsonl",
    dataset_id="role_selector_holdout_v7",
    role="frozen",
    record_count=70,
    boundary_path="docs/evaluation/v2-boundaries/role_selector_holdout_v7.boundary.json",
    boundary_commitment="sha256:08729925d821975cc82932c6ba4d696f6030a8a38251b954398d36a0d2f2f066",
)

ROLE_CORPUS_V6_TRAIN = DatasetPolicy(
    name="role-corpus-v6-train",
    dataset_path="examples/role_corpus_v6_train.jsonl",
    dataset_id="role_corpus_v6_train",
    role="train",
    record_count=210,
    boundary_path="docs/evaluation/v2-boundaries/role_corpus_v6_train.boundary.json",
    boundary_commitment="sha256:007a80c2a91f6c080f19e9f6736bb4d22f5ca51c1a1094e9ad173d2758e17ed4",
)

ROLE_CORPUS_V6_SELECTOR_TUNE = DatasetPolicy(
    name="role-corpus-v6-selector-tune",
    dataset_path="examples/role_corpus_v6_selector_tune.jsonl",
    dataset_id="role_corpus_v6_selector_tune",
    role="candidate_dev",
    record_count=70,
    boundary_path="docs/evaluation/v2-boundaries/role_corpus_v6_selector_tune.boundary.json",
    boundary_commitment="sha256:a0a962340fabb162de01715e68eddbd9bd42b2b7f0d6868c6b55759e7c4fc46f",
)

ROLE_SELECTOR_HOLDOUT_V8 = DatasetPolicy(
    name="role-selector-holdout-v8",
    dataset_path="examples/role_selector_holdout_v8.jsonl",
    dataset_id="role_selector_holdout_v8",
    role="frozen",
    record_count=70,
    boundary_path="docs/evaluation/v2-boundaries/role_selector_holdout_v8.boundary.json",
    boundary_commitment="sha256:1996d59bee4f31994d0a827270783c5f9d6db7bacc5b931ef3430becaf16cfc7",
)

ROLE_SELECTOR_HOLDOUT_V9 = DatasetPolicy(
    name="role-selector-holdout-v9",
    dataset_path="examples/role_selector_holdout_v9.jsonl",
    dataset_id="role_selector_holdout_v9",
    role="frozen",
    record_count=70,
    boundary_path="docs/evaluation/v2-boundaries/role_selector_holdout_v9.boundary.json",
    boundary_commitment="sha256:bb13ac340e4f845478b7648eccc10fec28f53bf67018698ab655780e51528fd1",
)

ROLE_SELECTOR_TUNE_V7 = DatasetPolicy(
    name="role-selector-tune-v7",
    dataset_path="examples/role_selector_tune_v7.jsonl",
    dataset_id="role_selector_tune_v7",
    role="candidate_dev",
    record_count=70,
    boundary_path="docs/evaluation/v2-boundaries/role_selector_tune_v7.boundary.json",
    boundary_commitment="sha256:e4cd53232b918fedd1a0401e76d3595b30e7b6658d9ba1b82c03f28bccf3373a",
)

ROLE_SELECTOR_HOLDOUT_V10 = DatasetPolicy(
    name="role-selector-holdout-v10",
    dataset_path="examples/role_selector_holdout_v10.jsonl",
    dataset_id="role_selector_holdout_v10",
    role="frozen",
    record_count=70,
    boundary_path="docs/evaluation/v2-boundaries/role_selector_holdout_v10.boundary.json",
    boundary_commitment="sha256:acb49984743260cbbfea902c83986ace24f59105909dbe5dafe4ad5dd3f4e429",
)

ROLE_CORPUS_V16_TRAIN = DatasetPolicy(
    name="role-corpus-v16-train",
    dataset_path="examples/role_corpus_v16_train.jsonl",
    dataset_id="role_corpus_v16_train",
    role="train",
    record_count=280,
    boundary_path="docs/evaluation/v2-boundaries/role_corpus_v16_train.boundary.json",
    boundary_commitment="sha256:16e823f95f840630da6d1802ba7860d4ecc14225e1caf9975b4dc7c18c5fb6da",
)

ROLE_CANDIDATE_DEV_V16 = DatasetPolicy(
    name="role-candidate-dev-v16",
    dataset_path="examples/role_candidate_dev_v16.jsonl",
    dataset_id="role_candidate_dev_v16",
    role="candidate_dev",
    record_count=70,
    boundary_path="docs/evaluation/v2-boundaries/role_candidate_dev_v16.boundary.json",
    boundary_commitment="sha256:1af71e11c3750b13ef3098381599026e3daca032dfdd0a52612c776d14ac7bad",
)

ROLE_SELECTOR_TUNE_V16 = DatasetPolicy(
    name="role-selector-tune-v16",
    dataset_path="examples/role_selector_tune_v16.jsonl",
    dataset_id="role_selector_tune_v16",
    role="candidate_dev",
    record_count=70,
    boundary_path="docs/evaluation/v2-boundaries/role_selector_tune_v16.boundary.json",
    boundary_commitment="sha256:7b507575e6dec6c49235d82a5abeffbeff916290ba253ac644a580ab739f5f45",
)

ROLE_SELECTOR_HOLDOUT_V16 = DatasetPolicy(
    name="role-selector-holdout-v16",
    dataset_path="examples/role_selector_holdout_v16.jsonl",
    dataset_id="role_selector_holdout_v16",
    role="frozen",
    record_count=70,
    boundary_path="docs/evaluation/v2-boundaries/role_selector_holdout_v16.boundary.json",
    boundary_commitment="sha256:d4f70930f767f342e39572236c21e794220fda731421823fca35b74a5c7d2cdc",
)

ROLE_CORPUS_V17_TRAIN = DatasetPolicy(
    name="role-corpus-v17-train",
    dataset_path="examples/role_corpus_v17_train.jsonl",
    dataset_id="role_corpus_v17_train",
    role="train",
    record_count=280,
    boundary_path="docs/evaluation/v2-boundaries/role_corpus_v17_train.boundary.json",
    boundary_commitment="sha256:a970b1aa5b459024d9f1fa07719c25953e7a874b4dc5869cbe47be06b5b4ccea",
)

ROLE_CANDIDATE_DEV_V17 = DatasetPolicy(
    name="role-candidate-dev-v17",
    dataset_path="examples/role_candidate_dev_v17.jsonl",
    dataset_id="role_candidate_dev_v17",
    role="candidate_dev",
    record_count=70,
    boundary_path="docs/evaluation/v2-boundaries/role_candidate_dev_v17.boundary.json",
    boundary_commitment="sha256:d207ed535fd6f50cb9299b59c8a70b8edecdac6ede4343c6ba7d2a9bd6de715d",
)

ROLE_SELECTOR_TUNE_V17 = DatasetPolicy(
    name="role-selector-tune-v17",
    dataset_path="examples/role_selector_tune_v17.jsonl",
    dataset_id="role_selector_tune_v17",
    role="candidate_dev",
    record_count=70,
    boundary_path="docs/evaluation/v2-boundaries/role_selector_tune_v17.boundary.json",
    boundary_commitment="sha256:79f175939e05b62ef987dfe6eb53a63aa0df6b12b5654b0b6cf2d4006a5b2761",
)

ROLE_SELECTOR_HOLDOUT_V17 = DatasetPolicy(
    name="role-selector-holdout-v17",
    dataset_path="examples/role_selector_holdout_v17.jsonl",
    dataset_id="role_selector_holdout_v17",
    role="frozen",
    record_count=70,
    boundary_path="docs/evaluation/v2-boundaries/role_selector_holdout_v17.boundary.json",
    boundary_commitment="sha256:4e49a9c4431213f9df81848af9811d673f4b3189d7dc7864af027d9304338262",
)

ROLE_CORPUS_V18_TRAIN = DatasetPolicy(
    name="role-corpus-v18-train",
    dataset_path="examples/role_corpus_v18_train.jsonl",
    dataset_id="role_corpus_v18_train",
    role="train",
    record_count=280,
    boundary_path="docs/evaluation/v2-boundaries/role_corpus_v18_train.boundary.json",
    boundary_commitment="sha256:ce6e6929d9647149a91239d97adfdb604a88516ff4322e94f1e4490d2f9afb13",
)

ROLE_CANDIDATE_DEV_V18 = DatasetPolicy(
    name="role-candidate-dev-v18",
    dataset_path="examples/role_candidate_dev_v18.jsonl",
    dataset_id="role_candidate_dev_v18",
    role="candidate_dev",
    record_count=70,
    boundary_path="docs/evaluation/v2-boundaries/role_candidate_dev_v18.boundary.json",
    boundary_commitment="sha256:012d468eae9690af18ffcf4ef2d29a4a80b7345cd733e798c112e8b076356d7c",
)

ROLE_SELECTOR_TUNE_V18 = DatasetPolicy(
    name="role-selector-tune-v18",
    dataset_path="examples/role_selector_tune_v18.jsonl",
    dataset_id="role_selector_tune_v18",
    role="candidate_dev",
    record_count=70,
    boundary_path="docs/evaluation/v2-boundaries/role_selector_tune_v18.boundary.json",
    boundary_commitment="sha256:ce339bdb5dde797a73a6d85c8d6c779d99ce09d6a6dd67b7963250ee79bd2b11",
)

ROLE_SELECTOR_HOLDOUT_V18 = DatasetPolicy(
    name="role-selector-holdout-v18",
    dataset_path="examples/role_selector_holdout_v18.jsonl",
    dataset_id="role_selector_holdout_v18",
    role="frozen",
    record_count=70,
    boundary_path="docs/evaluation/v2-boundaries/role_selector_holdout_v18.boundary.json",
    boundary_commitment="sha256:79d71fb2877d7290ac157780eb8196c5b219124e022f24a82992decae60a824e",
)

ROLE_CORPUS_V19_TRAIN = DatasetPolicy(
    name="role-corpus-v19-train",
    dataset_path="examples/role_corpus_v19_train.jsonl",
    dataset_id="role_corpus_v19_train",
    role="train",
    record_count=280,
    boundary_path="docs/evaluation/v2-boundaries/role_corpus_v19_train.boundary.json",
    boundary_commitment="sha256:f0d9d602df3e8f4c4c51f6712ea227303d20b8a4121b7339db5d9a3dbecd2bb0",
)

ROLE_CANDIDATE_DEV_V19 = DatasetPolicy(
    name="role-candidate-dev-v19",
    dataset_path="examples/role_candidate_dev_v19.jsonl",
    dataset_id="role_candidate_dev_v19",
    role="candidate_dev",
    record_count=70,
    boundary_path="docs/evaluation/v2-boundaries/role_candidate_dev_v19.boundary.json",
    boundary_commitment="sha256:8ce4263f575d978b86ad9896b8777c9a1f253587553ea78f85ca4d1a967945e9",
)

ROLE_SELECTOR_TUNE_V19 = DatasetPolicy(
    name="role-selector-tune-v19",
    dataset_path="examples/role_selector_tune_v19.jsonl",
    dataset_id="role_selector_tune_v19",
    role="candidate_dev",
    record_count=70,
    boundary_path="docs/evaluation/v2-boundaries/role_selector_tune_v19.boundary.json",
    boundary_commitment="sha256:4588f3eff370815d2537de078283cce8eb0bdf0cd61d5b2c6b6ae8f2e5123fd3",
)

ROLE_SELECTOR_HOLDOUT_V19 = DatasetPolicy(
    name="role-selector-holdout-v19",
    dataset_path="examples/role_selector_holdout_v19.jsonl",
    dataset_id="role_selector_holdout_v19",
    role="frozen",
    record_count=70,
    boundary_path="docs/evaluation/v2-boundaries/role_selector_holdout_v19.boundary.json",
    boundary_commitment="sha256:5c12b037f8d84b756eaaf69ca0cfcafe9304e3b944c9582a5145e31740113998",
)

STRUCTURAL_CORPUS_V1_TRAIN = DatasetPolicy(
    name="structural-corpus-v1-train",
    dataset_path="examples/structural_corpus_v1_train.jsonl",
    dataset_id="structural_corpus_v1_train",
    role="train",
    record_count=60,
    boundary_path="docs/evaluation/v2-boundaries/structural_corpus_v1_train.boundary.json",
    boundary_commitment="sha256:2131b04a69508b50915bc6165bc4b77203886f69bd94a1f11e471ab6094ebeb7",
)

STRUCTURAL_CANDIDATE_DEV_V1 = DatasetPolicy(
    name="structural-candidate-dev-v1",
    dataset_path="examples/structural_candidate_dev_v1.jsonl",
    dataset_id="structural_candidate_dev_v1",
    role="candidate_dev",
    record_count=14,
    boundary_path="docs/evaluation/v2-boundaries/structural_candidate_dev_v1.boundary.json",
    boundary_commitment="sha256:83be82d92783a10b88d35e21b6e5ae27b10e7031f99ad116957a65a360f66b71",
)

STRUCTURAL_SELECTOR_TUNE_V1 = DatasetPolicy(
    name="structural-selector-tune-v1",
    dataset_path="examples/structural_selector_tune_v1.jsonl",
    dataset_id="structural_selector_tune_v1",
    role="candidate_dev",
    record_count=12,
    boundary_path="docs/evaluation/v2-boundaries/structural_selector_tune_v1.boundary.json",
    boundary_commitment="sha256:5a0afbb7fa121ffa7e9a27f58a7820638de05dd5ff8672232b233342b45366ea",
)

STRUCTURAL_SELECTOR_HOLDOUT_V1 = DatasetPolicy(
    name="structural-selector-holdout-v1",
    dataset_path="examples/structural_selector_holdout_v1.jsonl",
    dataset_id="structural_selector_holdout_v1",
    role="frozen",
    record_count=34,
    boundary_path="docs/evaluation/v2-boundaries/structural_selector_holdout_v1.boundary.json",
    boundary_commitment="sha256:bf862981078c00cf86af063e0e4094a5a6eb551d2f7da1eb8d27ca8df7a21f98",
)

STRUCTURAL_CORPUS_V2_TRAIN = DatasetPolicy(
    name="structural-corpus-v2-train",
    dataset_path="examples/structural_corpus_v2_train.jsonl",
    dataset_id="structural_corpus_v2_train",
    role="train",
    record_count=60,
    boundary_path="docs/evaluation/v2-boundaries/structural_corpus_v2_train.boundary.json",
    boundary_commitment="sha256:6e1485a89243fc821c02d118c77b0576ad6e7069d5c4cceb2b25147ba3a700c9",
)

STRUCTURAL_CANDIDATE_DEV_V2 = DatasetPolicy(
    name="structural-candidate-dev-v2",
    dataset_path="examples/structural_candidate_dev_v2.jsonl",
    dataset_id="structural_candidate_dev_v2",
    role="candidate_dev",
    record_count=14,
    boundary_path="docs/evaluation/v2-boundaries/structural_candidate_dev_v2.boundary.json",
    boundary_commitment="sha256:f0d268f48567fa9f2ece488c576001f9a7ab87757d1d35c2acea1cf7c67cc11a",
)

STRUCTURAL_SELECTOR_TUNE_V2 = DatasetPolicy(
    name="structural-selector-tune-v2",
    dataset_path="examples/structural_selector_tune_v2.jsonl",
    dataset_id="structural_selector_tune_v2",
    role="candidate_dev",
    record_count=12,
    boundary_path="docs/evaluation/v2-boundaries/structural_selector_tune_v2.boundary.json",
    boundary_commitment="sha256:5e2efa6459bc66b13d93b5cdebd7c83894e97195982b4462137cbde6dfd4fb5a",
)

STRUCTURAL_SELECTOR_HOLDOUT_V2 = DatasetPolicy(
    name="structural-selector-holdout-v2",
    dataset_path="examples/structural_selector_holdout_v2.jsonl",
    dataset_id="structural_selector_holdout_v2",
    role="frozen",
    record_count=34,
    boundary_path="docs/evaluation/v2-boundaries/structural_selector_holdout_v2.boundary.json",
    boundary_commitment="sha256:19225ff66e48347b773470ec18d1319a9fc1a9751945aee41b466029d1b2c4f8",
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
        ROLE_CANDIDATE_DEV_V2,
        ROLE_CORPUS_V2_TRAIN,
        ROLE_CORPUS_V2_CANDIDATE_DEV,
        ROLE_CORPUS_V2_SELECTOR_TUNE,
        ROLE_CORPUS_V2_SELECTOR_HOLDOUT,
        ROLE_CORPUS_V3_TRAIN,
        ROLE_CORPUS_V3_CANDIDATE_DEV,
        ROLE_CORPUS_V3_SELECTOR_TUNE,
        ROLE_CORPUS_V3_SELECTOR_HOLDOUT,
        ROLE_SELECTOR_HOLDOUT_V3,
        ROLE_SELECTOR_HOLDOUT_V4,
        ROLE_CORPUS_V4_TRAIN,
        ROLE_CORPUS_V4_SELECTOR_TUNE,
        ROLE_SELECTOR_HOLDOUT_V5,
        ROLE_CORPUS_V5_TRAIN,
        ROLE_CORPUS_V5_SELECTOR_TUNE,
        ROLE_SELECTOR_HOLDOUT_V6,
        ROLE_SELECTOR_HOLDOUT_V7,
        ROLE_CORPUS_V6_TRAIN,
        ROLE_CORPUS_V6_SELECTOR_TUNE,
        ROLE_SELECTOR_HOLDOUT_V8,
        ROLE_SELECTOR_HOLDOUT_V9,
        ROLE_SELECTOR_TUNE_V7,
        ROLE_SELECTOR_HOLDOUT_V10,
        ROLE_CORPUS_V16_TRAIN,
        ROLE_CANDIDATE_DEV_V16,
        ROLE_SELECTOR_TUNE_V16,
        ROLE_SELECTOR_HOLDOUT_V16,
        ROLE_CORPUS_V17_TRAIN,
        ROLE_CANDIDATE_DEV_V17,
        ROLE_SELECTOR_TUNE_V17,
        ROLE_SELECTOR_HOLDOUT_V17,
        ROLE_CORPUS_V18_TRAIN,
        ROLE_CANDIDATE_DEV_V18,
        ROLE_SELECTOR_TUNE_V18,
        ROLE_SELECTOR_HOLDOUT_V18,
        ROLE_CORPUS_V19_TRAIN,
        ROLE_CANDIDATE_DEV_V19,
        ROLE_SELECTOR_TUNE_V19,
        ROLE_SELECTOR_HOLDOUT_V19,
        STRUCTURAL_CORPUS_V1_TRAIN,
        STRUCTURAL_CANDIDATE_DEV_V1,
        STRUCTURAL_SELECTOR_TUNE_V1,
        STRUCTURAL_SELECTOR_HOLDOUT_V1,
        STRUCTURAL_CORPUS_V2_TRAIN,
        STRUCTURAL_CANDIDATE_DEV_V2,
        STRUCTURAL_SELECTOR_TUNE_V2,
        STRUCTURAL_SELECTOR_HOLDOUT_V2,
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
    ROLE_CANDIDATE_DEV_V2.name: "jir-annotation-contract.v1+R6",
    ROLE_CORPUS_V2_TRAIN.name: "jir-annotation-contract.v1+R6",
    ROLE_CORPUS_V2_CANDIDATE_DEV.name: "jir-annotation-contract.v1+R6",
    ROLE_CORPUS_V2_SELECTOR_TUNE.name: "jir-annotation-contract.v1+R6",
    ROLE_CORPUS_V2_SELECTOR_HOLDOUT.name: "jir-annotation-contract.v1+R6",
    ROLE_CORPUS_V3_TRAIN.name: "jir-annotation-contract.v1+R6",
    ROLE_CORPUS_V3_CANDIDATE_DEV.name: "jir-annotation-contract.v1+R6",
    ROLE_CORPUS_V3_SELECTOR_TUNE.name: "jir-annotation-contract.v1+R6",
    ROLE_CORPUS_V3_SELECTOR_HOLDOUT.name: "jir-annotation-contract.v1+R6",
    ROLE_SELECTOR_HOLDOUT_V3.name: "jir-annotation-contract.v1+R6",
    ROLE_SELECTOR_HOLDOUT_V4.name: "jir-annotation-contract.v1+R6",
    ROLE_CORPUS_V4_TRAIN.name: "jir-annotation-contract.v1+R6",
    ROLE_CORPUS_V4_SELECTOR_TUNE.name: "jir-annotation-contract.v1+R6",
    ROLE_SELECTOR_HOLDOUT_V5.name: "jir-annotation-contract.v1+R6",
    ROLE_CORPUS_V5_TRAIN.name: "jir-annotation-contract.v1+R6",
    ROLE_CORPUS_V5_SELECTOR_TUNE.name: "jir-annotation-contract.v1+R6",
    ROLE_SELECTOR_HOLDOUT_V6.name: "jir-annotation-contract.v1+R6",
    ROLE_SELECTOR_HOLDOUT_V7.name: "jir-annotation-contract.v1+R6",
    ROLE_CORPUS_V6_TRAIN.name: "jir-annotation-contract.v1+R6",
    ROLE_CORPUS_V6_SELECTOR_TUNE.name: "jir-annotation-contract.v1+R6",
    ROLE_SELECTOR_HOLDOUT_V8.name: "jir-annotation-contract.v1+R6",
    ROLE_SELECTOR_HOLDOUT_V9.name: "jir-annotation-contract.v1+R6",
    ROLE_SELECTOR_TUNE_V7.name: "jir-annotation-contract.v1+R6",
    ROLE_SELECTOR_HOLDOUT_V10.name: "jir-annotation-contract.v1+R6",
    ROLE_CORPUS_V16_TRAIN.name: "jir-annotation-contract.v1+R6",
    ROLE_CANDIDATE_DEV_V16.name: "jir-annotation-contract.v1+R6",
    ROLE_SELECTOR_TUNE_V16.name: "jir-annotation-contract.v1+R6",
    ROLE_SELECTOR_HOLDOUT_V16.name: "jir-annotation-contract.v1+R6",
    ROLE_CORPUS_V17_TRAIN.name: "jir-annotation-contract.v1+R6",
    ROLE_CANDIDATE_DEV_V17.name: "jir-annotation-contract.v1+R6",
    ROLE_SELECTOR_TUNE_V17.name: "jir-annotation-contract.v1+R6",
    ROLE_SELECTOR_HOLDOUT_V17.name: "jir-annotation-contract.v1+R6",
    ROLE_CORPUS_V18_TRAIN.name: "jir-annotation-contract.v1+R6",
    ROLE_CANDIDATE_DEV_V18.name: "jir-annotation-contract.v1+R6",
    ROLE_SELECTOR_TUNE_V18.name: "jir-annotation-contract.v1+R6",
    ROLE_SELECTOR_HOLDOUT_V18.name: "jir-annotation-contract.v1+R6",
    ROLE_CORPUS_V19_TRAIN.name: "jir-annotation-contract.v1+R6",
    ROLE_CANDIDATE_DEV_V19.name: "jir-annotation-contract.v1+R6",
    ROLE_SELECTOR_TUNE_V19.name: "jir-annotation-contract.v1+R6",
    ROLE_SELECTOR_HOLDOUT_V19.name: "jir-annotation-contract.v1+R6",
    STRUCTURAL_CORPUS_V1_TRAIN.name: "jir-annotation-contract.v1+R6",
    STRUCTURAL_CANDIDATE_DEV_V1.name: "jir-annotation-contract.v1+R6",
    STRUCTURAL_SELECTOR_TUNE_V1.name: "jir-annotation-contract.v1+R6",
    STRUCTURAL_SELECTOR_HOLDOUT_V1.name: "jir-annotation-contract.v1+R6",
    STRUCTURAL_CORPUS_V2_TRAIN.name: "jir-annotation-contract.v1+R6",
    STRUCTURAL_CANDIDATE_DEV_V2.name: "jir-annotation-contract.v1+R6",
    STRUCTURAL_SELECTOR_TUNE_V2.name: "jir-annotation-contract.v1+R6",
    STRUCTURAL_SELECTOR_HOLDOUT_V2.name: "jir-annotation-contract.v1+R6",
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
