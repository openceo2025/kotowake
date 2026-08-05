"""gold が自分自身と一致していない箇所を、コーパス横断で洗い出す。

P4-104A で、同じ構文の gold が分割によって割れていることが分かった。
契約 v1 を書く前に、**割れている箇所を推測ではなく実測で列挙する**。

## この監査が規則層を参照しない理由

契約は意味から決める。規則層の現在の出力を見ながら書けば、
どちらを採っても点数が上がる方を選べてしまい、注釈規約ではなく点数合わせになる。
だからこのスクリプトは `natural_to_jir` を import しない。
規則層がどちらへ倒れているかは、契約を書き終えた後に別途報告する。

## 読まない集合

```text
凍結 PhaseA      : 消費済み
internal_test    : 未消費の 1 回を残す
blind            : 封緘中
```

    python3 scripts/annotation_split_audit.py --report docs/reports/annotation-splits.md
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.evaluation.semantic_key import semantic_key_of_jir
from kotowake.jir.ast import AstDocument

# 読んではいけない集合。名前ではなく、この明示リストで弾く。
FORBIDDEN = (
    "v2_eval_phaseA",
    "internal_test",
    "blind",
)

ATOM = re.compile(r"(?P<pred>[^\s(){}=,]+)\((?P<args>[^()]*)\)")
# 述語の語幹に付く形態素。ここを剥がした残りが同じなら、同じ概念の別表記である。
STEM_SUFFIX = re.compile(r"(である|でない|する|した|される|なる|だ|です)$")


def corpus_paths(root: Path) -> list[Path]:
    out = []
    for path in sorted(root.rglob("*.jsonl")):
        text = path.as_posix()
        if any(bad in text for bad in FORBIDDEN):
            continue
        out.append(path)
    return out


def load(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def normalize_input(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text))
    return re.sub(r"[\s、。，,．\.！!？?「」『』（）()]+", "", text)


def atoms_of(gold: str) -> list[tuple[str, tuple[str, ...], tuple[str, ...]]]:
    """gold から (述語, 役割名, 役割値) を取り出す。裸トークンは役割名 '' で持つ。"""
    out = []
    for match in ATOM.finditer(gold):
        roles: list[str] = []
        values: list[str] = []
        for part in match.group("args").split(","):
            part = part.strip()
            if not part:
                continue
            if "=" in part:
                role, value = part.split("=", 1)
                roles.append(role.strip())
                values.append(value.strip())
            else:
                roles.append("")
                values.append(part)
        out.append((match.group("pred"), tuple(roles), tuple(values)))
    return out


def stem_key(predicate: str) -> str:
    return STEM_SUFFIX.sub("", predicate)


def main() -> int:
    ap = argparse.ArgumentParser(description="gold の注釈揺れを列挙する")
    ap.add_argument("--root", default="examples")
    ap.add_argument("--report", default="")
    args = ap.parse_args()

    paths = corpus_paths(Path(args.root))
    by_input: dict[str, list[tuple[str, str]]] = defaultdict(list)
    stem_forms: dict[str, Counter] = defaultdict(Counter)
    stem_sources: dict[str, dict[str, Counter]] = defaultdict(
        lambda: defaultdict(Counter)
    )
    predicate_roles: dict[str, Counter] = defaultdict(Counter)
    value_roles: dict[tuple[str, str], Counter] = defaultdict(Counter)
    modal_form: Counter = Counter()
    modal_sources: dict[str, Counter] = defaultdict(Counter)
    parse_fail: Counter = Counter()
    scanned = 0

    for path in paths:
        label = path.as_posix()
        for record in load(path):
            gold = str(record.get("target_jir") or "")
            source = str(record.get("input") or "")
            if not gold:
                continue
            scanned += 1
            try:
                AstDocument.from_jir_text(gold)
            except Exception:
                parse_fail[label] += 1
            if source:
                by_input[normalize_input(source)].append((label, gold))
            for predicate, roles, values in atoms_of(gold):
                key = stem_key(predicate)
                if key:
                    stem_forms[key][predicate] += 1
                    stem_sources[key][predicate][label] += 1
                named = tuple(r for r in roles if r)
                if named:
                    predicate_roles[predicate][named] += 1
                for role, value in zip(roles, values):
                    # 変数（?X）は束縛名なので、役割名の割れの証拠にならない。
                    if role and value and not value.startswith("?"):
                        value_roles[(stem_key(predicate), value)][role] += 1
                for token in (v for r, v in zip(roles, values) if not r):
                    if token in ("可能", "義務", "禁止"):
                        form = "する形" if predicate.endswith("する") else "名詞形"
                        modal_form[(token, form)] += 1
                        modal_sources[(token, form)][label] += 1

    lines: list[str] = []
    add = lines.append
    add("# gold 注釈の揺れ — 実測")
    add("")
    add(f"走査: {len(paths)} ファイル / {scanned} 件（凍結・internal・blind は除外）")
    add("")

    add("## A. 同じ入力に別の gold が付いている")
    add("")
    conflicts = {
        key: values
        for key, values in by_input.items()
        if len({g for _l, g in values}) > 1
    }
    # 文字列が違っても、命題の並び順と役割の並び順しか違わないなら
    # 注釈の割れではない（評価の意味キーが既に正規化している）。
    semantic_conflicts = {}
    for key, values in conflicts.items():
        keys = set()
        for _label, gold in values:
            try:
                keys.add(semantic_key_of_jir(gold))
            except Exception:
                keys.add(("parse-failed", gold))
        if len(keys) > 1:
            semantic_conflicts[key] = values
    add(f"gold 文字列が衝突した入力: **{len(conflicts)}**")
    add(
        f"うち意味キーでも衝突するもの: **{len(semantic_conflicts)}**"
        f"（残り {len(conflicts) - len(semantic_conflicts)} 件は並び順のみの違い）"
    )
    add("")
    if semantic_conflicts:
        add("意味が割れているもの:")
        add("")
        for key, values in list(semantic_conflicts.items())[:10]:
            golds = sorted({g for _l, g in values})
            add(f"- 入力（正規化）: `{key[:56]}`")
            for gold in golds[:3]:
                where = sorted({l for l, g in values if g == gold})
                add(f"    - `{gold.replace(chr(10), ' / ')[:96]}`")
                add(f"      {', '.join(Path(w).name for w in where[:4])}")
        add("")
    add("並び順のみの違いも含めた全衝突（上位）:")
    add("")
    for key, values in list(conflicts.items())[:8]:
        golds = sorted({g for _l, g in values})
        add(f"- 入力（正規化）: `{key[:56]}`")
        for gold in golds[:3]:
            where = sorted({l for l, g in values if g == gold})
            add(f"    - `{gold.replace(chr(10), ' / ')[:96]}`")
            add(f"      {', '.join(Path(w).name for w in where[:4])}")
    add("")

    add("## B. 同じ概念が別の述語表記で書かれている")
    add("")
    split_stems = {k: v for k, v in stem_forms.items() if len(v) > 1}
    add(f"表記が割れている語幹: **{len(split_stems)}**")
    add("")
    add("| 語幹 | 表記と件数 | 出現するコーパス |")
    add("|---|---|---|")
    for key, forms in sorted(split_stems.items(), key=lambda x: -sum(x[1].values()))[:25]:
        rendered = " / ".join(f"`{f}` {n}" for f, n in forms.most_common())
        where = set()
        for form in forms:
            where |= set(stem_sources[key][form])
        add(f"| {key} | {rendered} | {len(where)} ファイル |")
    add("")

    add("## C. 同じ述語が別の役割名で書かれている")
    add("")
    add("役割集合の違いは、**文が違えば正当**である（場所を言った文と言わない文）。")
    add("割れの証拠になるのは、**同じ述語の同じ値**が別の役割名を与えられている場合だけ。")
    add("")
    genuine = {
        (predicate, value): roles
        for (predicate, value), roles in value_roles.items()
        if len(roles) > 1
    }
    add(f"同じ値が別の役割名を持つ組: **{len(genuine)}**")
    add("")
    add("| 述語 | 値 | 役割名と件数 |")
    add("|---|---|---|")
    for (predicate, value), roles in sorted(
        genuine.items(), key=lambda x: -sum(x[1].values())
    )[:25]:
        rendered = " / ".join(f"`{r}` {n}" for r, n in roles.most_common())
        add(f"| {predicate} | {value} | {rendered} |")
    add("")
    add("参考: 役割集合そのものの分布（文の違いを含むので、これ単体は証拠ではない）")
    add("")
    split_roles = {k: v for k, v in predicate_roles.items() if len(v) > 1}
    add(f"役割集合が複数ある述語: {len(split_roles)}")
    add("")

    add("## D. 様相の表記（名詞形 / する形）")
    add("")
    add("| 様相 | 形 | 件数 |")
    add("|---|---|---|")
    for (token, form), n in sorted(modal_form.items(), key=lambda x: -x[1]):
        add(f"| {token} | {form} | {n} |")
    add("")

    add("## E. gold 自身が parse できない")
    add("")
    if parse_fail:
        for label, n in parse_fail.most_common():
            add(f"- {label}: {n} 件")
    else:
        add("なし。")
    add("")

    text = "\n".join(lines)
    print(text)
    if args.report:
        Path(args.report).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
