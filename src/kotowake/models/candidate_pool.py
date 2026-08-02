"""照合器へ渡す候補述語の集合を、gold を見ずに組む。

## なぜ「gold を見ずに」が要るのか

照合器は出力層に語彙を持たないので、候補集合を推論時に差し替えられる。
それが分類器に対する利点である（未知述語を選べる）。

だが候補集合の作り方を間違えると、その利点は自己欺瞞になる。
**評価対象の gold から候補を作れば、答えを渡してから選ばせているだけ**で、
測っているのは照合器の力ではない。

前身の `repair.candidate_pool_from` は `gold_vocabulary` を引数で受け、
呼び出し側が何を渡すかを制約していなかった。ここではその穴を閉じる。

## 候補の出所（いずれも評価対象の gold を見ない）

```text
1. 規則層がその文書に対して出した述語
2. その文自身の形態素から作れる名詞（複合名詞・サ変名詞）
3. 訓練コーパスの gold から作った語彙（訓練時に凍結）
```

3 は「過去に見た述語の一覧」であって、いま解こうとしている問題の答えでは
ない。訓練で得た知識であり、辞書を持つのと同じである。
`build_lexicon` は train 以外のコーパスを受け取ると拒否する。

## 語彙は閉じない

CLAUDE.md §2.1 の判断基準は「有限の規則表で書き切れるか」である。
述語の語彙は書き切れない（業務語彙は増える）。だから候補集合は
規則ではなく **実行時のデータ**として組み、NN はそこに点を付けるだけにする。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable, Sequence

ATOM = re.compile(r"([^\s(,=?]+)\(")

# 名前による拒否。**これは第二の壁であって第一の壁ではない。**
#
# 最初は名前だけで守っていたが、`calibration.v2.jsonl` は dev / frozen /
# eval / test のどれも名前に含まない。名前で守ると、名前が変わった
# 瞬間に黙って破れる。役割の判定は `v2.dataset_roles` が
# 行のメタデータと audit の hash・件数から行う。
#
# それでもこの表を残すのは、メタデータを持たない古い成果物に対する
# 保険としてである。両方通ったものだけを語彙にする。
_FORBIDDEN_SOURCES = ("dev", "frozen", "eval", "test")


class GoldLeakError(Exception):
    """評価用コーパスから語彙を作ろうとした。"""


def predicates_in(jir: str) -> list[str]:
    """JIR に現れる述語を、重複を除いて出現順に返す。"""
    found = [p for p in ATOM.findall(jir) if not p.startswith("?")]
    return list(dict.fromkeys(found))


def build_lexicon(
    paths: Iterable[str | Path],
    *,
    verify_role: bool = True,
    boundary: str | Path | None = None,
    expected_dataset_id: str = "",
) -> tuple[str, ...]:
    """訓練コーパスの gold から述語語彙を作る。

    **役割を中身から確かめてから読む。** `calibration.v2.jsonl` は
    名前に禁止語を含まないので、名前だけで守ると通ってしまう。
    行のメタデータで `corpus_tier=train` を確認し、違えば
    語彙構築へ進む前に落とす。

    `boundary` を渡すと、そこに記録された `source_sha256` とも照合する。
    **役割だけでは足りない。** 全行に `corpus_tier=train` を付けた別の
    ファイルは役割検査を通ってしまう。hash まで見て初めて封鎖になる。

    `verify_role=False` は、メタデータを持たない古い成果物のためだけの
    逃げ道である。新しい経路では使わない。
    """
    resolved = [Path(p) for p in paths]

    for path in resolved:
        lowered = path.name.lower()
        if any(word in lowered for word in _FORBIDDEN_SOURCES):
            raise GoldLeakError(
                f"{path.name} からは語彙を作れない。"
                "評価用コーパスの gold を候補に混ぜることになる"
            )

    if verify_role:
        from ..v2.dataset_roles import (
            DatasetRoleError,
            require_boundary,
            require_training_source,
        )

        for path in resolved:
            try:
                require_training_source(path)
                if boundary is not None:
                    require_boundary(
                        path, boundary, expected_dataset_id=expected_dataset_id
                    )
            except DatasetRoleError as exc:
                raise GoldLeakError(str(exc)) from exc

    vocabulary: set[str] = set()
    for path in resolved:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            vocabulary.update(predicates_in(str(json.loads(line)["target_jir"])))
    return tuple(sorted(vocabulary))


def morphological_candidates(sentence: str) -> list[str]:
    """文自身から作れる述語候補を返す。

    gold の述語が文中の名詞そのものであることがある
    （「今は人員配置済だ」→ `人員配置済()`）。この場合、語彙に無くても
    文から取れる。

    連続する名詞をまとめて複合名詞にする。「人員」「配置」「済」が
    別々のトークンでも、述語としては一語である。
    """
    from ..nlp.tokenizer import tokenize

    try:
        tokens = tokenize(sentence)
    except Exception:
        return []

    out: list[str] = []
    run: list[str] = []
    for token in tokens:
        if token.pos in ("名詞", "接尾辞") and token.pos_sub_detail != "副詞可能":
            run.append(token.surface)
            continue
        if run:
            out.append("".join(run))
            # 後ろ寄りの部分列も候補にする。「安全管理表」に対する「管理表」。
            if len(run) > 1:
                out.append("".join(run[1:]))
            run = []
    if run:
        out.append("".join(run))
        if len(run) > 1:
            out.append("".join(run[1:]))
    return [x for x in dict.fromkeys(out) if len(x) > 1]


def candidate_pool(
    rule_jir: str,
    sentence: str,
    lexicon: Sequence[str] = (),
    *,
    include_morphology: bool = True,
) -> list[str]:
    """照合器へ渡す候補を組む。評価対象の gold は見ない。

    順序は「規則層が出したもの → 文から取れるもの → 語彙」。
    同点のとき先に来たものが残るので、規則層の答えが最初に来る。
    """
    pool: list[str] = list(predicates_in(rule_jir))
    if include_morphology:
        pool += morphological_candidates(sentence)
    pool += list(lexicon)
    return [p for p in dict.fromkeys(pool) if p]
