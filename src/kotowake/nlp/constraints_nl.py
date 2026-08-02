"""自然文 → L6 制約アトム（roadmap-v3 G3）。

制約質問は日本語として極めて規則的である。

```text
実測値は48で、上限は50である。実測値は上限以下か？
  -> 量の束縛 {実測値: 48, 上限: 50}
  -> 質問 以下(左=48, 右=50)

配属先は営業部と技術部である。技術部は配属先に含まれるか？
  -> 集合の束縛 {配属先: 営業部|技術部}
  -> 質問 含む(集合=営業部|技術部, 要素=技術部)
```

この層は **名前から値への束縛** を先に作り、質問文ではその名前を値へ解決する。
名前が解決できなければ何も出さない（推測で数値を作らない）。

制約 evaluator が受け付ける述語は logic/constraints.py が正。
ここは自然文からその形へ写すだけで、評価はしない。
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# 比較の標識 -> 制約述語。長いものから照合する。
_COMPARISONS: tuple[tuple[str, str], ...] = (
    ("以下", "以下"),
    ("以上", "以上"),
    ("未満", "未満"),
    ("超過", "超過"),
    ("を超えている", "超過"),
    ("を超えて", "超過"),
    ("以前", "以前"),
    ("以後", "以後"),
)

# 言い換え -> 正準の比較述語
_COMPARISON_PARAPHRASES: tuple[tuple[str, str], ...] = (
    ("を超えていない", "以下"),
    ("を超えない", "以下"),
    ("オーバーしている", "超過"),
    ("を下回っていない", "以上"),
    ("を下回らない", "以上"),
    ("までに間に合って", "以前"),
)

_CARDINALITY: tuple[tuple[str, str], ...] = (
    ("少なくとも", "少なくとも"),
    ("高々", "高々"),
    ("ちょうど", "ちょうど"),
    ("以上いる", "少なくとも"),
)

_DATE = re.compile(
    r"(?P<y>\d{4})\s*[年/\-]\s*(?P<m>\d{1,2})\s*[月/\-]\s*(?P<d>\d{1,2})\s*日?"
)

# 「この◯◯」「その◯◯」「当該◯◯」— 前の文で束縛された量を、修飾部を落として
# 指し直す形。質問文はこの形を取ることが多い（宣言文で名乗った長い名前を、
# 質問では主要部だけで受ける）。指示対象は §_resolve_demonstrative で決める。
_DEMONSTRATIVE = re.compile(r"\A(?:この|その|あの|当該|該)(?P<head>.+)\Z")
_NUMBER = re.compile(r"(?P<num>[0-9][0-9,]*)")

# 「Nは V」「N が V」「N: V」で量を束縛する形
_BINDING = re.compile(
    r"(?P<name>[^\s、。，,]{2,10}?)\s*(?:は|が)\s*(?P<value>[0-9][0-9,]*|[０-９][０-９，]*)"
)
# 「価格80、予算100」のような助詞なしの並記
_BARE_BINDING = re.compile(r"(?P<name>[^\s、。，,0-9]{2,10})\s*(?P<value>[0-9][0-9,]*)")

# 助詞を挟まない「名前＋数値」は、量の宣言とも**名前に付いた ID** とも読める。
#
#   価格80、予算100        → 量の宣言
#   担当者7788が装置7788を  → 名前の一部（7788 は量ではない）
#
# 形が同じなので、**数値の直後**で分ける。量の宣言はそこで句が切れるが、
# 名前に付いた ID の後には格助詞か語の続きが来る。
#
# 許可リストにしてある。判断が付かないものは量として扱わない。
# 量を取り逃すのは数値制約が一つ立たないだけだが、名前を量と誤れば
# 偽の述語（`担当者(値=7788)`、`が装置(値=7788)`）が生まれ、
# 命題そのものが壊れる。助詞まで述語名に取り込まれる。
_BARE_VALUE_BOUNDARY = re.compile(
    r"""\A(?:
        \s*$                     # 文字列の終わり
      | \s*[、。，,．\.]          # 読点・句点
      | \s*(?:だ|です|である|でした|だった)\b   # コピュラ
      | \s*(?:円|個|件|人|名|台|本|冊|回|日|時間|分|秒|％|%)  # 助数詞
    )""",
    re.VERBOSE,
)

_KANJI_DIGITS = {"〇": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_KANJI_UNITS = {"十": 10, "百": 100, "千": 1000}
_KANJI_BIG = {"万": 10**4, "億": 10**8}


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text)


def _kanji_number(text: str) -> int | None:
    total = section = current = 0
    seen = False
    for char in text:
        if char in _KANJI_DIGITS:
            current = _KANJI_DIGITS[char]
            seen = True
        elif char in _KANJI_UNITS:
            section += (current or 1) * _KANJI_UNITS[char]
            current = 0
            seen = True
        elif char in _KANJI_BIG:
            total += (section + current or 1) * _KANJI_BIG[char]
            section = current = 0
            seen = True
        else:
            return None
    return total + section + current if seen else None


def _canonical_date(match: re.Match[str]) -> str:
    """日付を原文の表記のまま返す（gold は原文表記を保つ）。"""
    return match.group(0).strip()


@dataclass(frozen=True)
class ConstraintQuery:
    """自然文から読み取った制約質問。"""

    predicate: str
    args: dict[str, str]

    def to_literal(self) -> str:
        rendered = ", ".join(f"{k}={v}" for k, v in sorted(self.args.items()))
        return f"{self.predicate}({rendered})"


def _clean_name(raw: str) -> str:
    """束縛名から助詞と句読点を落とす。「実測値は」-> 実測値。"""
    return re.sub(r"[はがのをに、。，,\s　]+$", "", raw.strip())


def _date_spans(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in _DATE.finditer(text)]


def _inside_date(position: int, spans: list[tuple[int, int]]) -> bool:
    return any(start <= position < end for start, end in spans)


def _collect_numeric_bindings(context: str) -> dict[str, str]:
    """文脈から 名前 -> 数値 の束縛を集める。

    日付の一部（年・月・日）を独立した数値として拾わない。
    """
    bindings: dict[str, str] = {}
    text = _normalize(context)
    spans = _date_spans(text)
    for match in _BINDING.finditer(text):
        if _inside_date(match.start("value"), spans):
            continue
        name = _clean_name(match.group("name"))
        value = _normalize(match.group("value")).replace(",", "")
        if name and value.isdigit():
            bindings.setdefault(name, value)
    for match in _BARE_BINDING.finditer(text):
        if _inside_date(match.start("value"), spans):
            continue
        # 数値の直後で、量の宣言か名前の一部かを分ける。
        # 「担当者7788が」の 7788 は量ではない。
        if not _BARE_VALUE_BOUNDARY.match(text[match.end("value") :]):
            continue
        name = _clean_name(match.group("name"))
        value = match.group("value").replace(",", "")
        if name and value.isdigit():
            bindings.setdefault(name, value)
    # 漢数字（「契約額は一千万円」）
    for match in re.finditer(r"(?P<name>[^\s、。]{2,10}?)\s*(?:は|が)\s*(?P<kanji>[〇一二三四五六七八九十百千万億]+)", text):
        value = _kanji_number(match.group("kanji"))
        if value is not None:
            bindings.setdefault(_clean_name(match.group("name")), str(value))
    return bindings


def _collect_date_bindings(context: str) -> dict[str, str]:
    bindings: dict[str, str] = {}
    text = _normalize(context)
    for match in re.finditer(
        r"(?P<name>[^\s、。，,]{2,10}?)\s*(?:は|が)\s*(?P<date>\d{4}\s*[年/\-]\s*\d{1,2}\s*[月/\-]\s*\d{1,2}\s*日?)",
        text,
    ):
        bindings.setdefault(_clean_name(match.group("name")), match.group("date").strip())
    return bindings


def _collect_set_bindings(context: str) -> dict[str, str]:
    """「対象者は太郎と花子である」-> {対象者: 太郎|花子}。"""
    bindings: dict[str, str] = {}
    text = _normalize(context)
    for match in re.finditer(
        r"(?P<name>[^\s、。，,]{2,10}?)\s*は\s*(?P<items>[^\s。]+?(?:と|、|及び|および)[^\s。]+?)(?:である|です|だ|とする|。|$)",
        text,
    ):
        raw = match.group("items")
        parts = [p for p in re.split(r"と|、|及び|および", raw) if p]
        parts = [p.strip("のである者名2３3２ 　") or p.strip() for p in parts]
        parts = [p for p in parts if p]
        if len(parts) >= 2:
            bindings.setdefault(match.group("name").strip(), "|".join(parts))
    return bindings


def _resolve_demonstrative(head: str, bindings: dict[str, str]) -> str | None:
    """指示詞句が指す束縛を、主要部の名詞から決める。

    「この水位」は「北棟の水位」を指す。修飾部が落ちているだけで主要部は同じ
    であり、日本語では修飾部が「の」で付く。だから **主要部が一致する束縛が
    ちょうど一つ** のときは、それが指示対象である。

    二つ以上あるときは、どちらを指すかは談話の問題であって、
    宣言文の形からは決まらない。決まらないものは解かない
    （近い方・先の方を取る、といった当て推量をしない）。
    """
    head = _clean_name(head)
    if not head:
        return None
    hits = [
        value
        for name, value in bindings.items()
        if name == head or name.endswith(f"の{head}")
    ]
    return hits[0] if len(hits) == 1 else None


def _resolve(operand: str, bindings: dict[str, str]) -> str | None:
    """質問文中の名前または直値を、値へ解決する。"""
    operand = operand.strip("、。 　")
    if not operand:
        return None
    normalized = _normalize(operand)
    if normalized.replace(",", "").isdigit():
        return normalized.replace(",", "")
    date = _DATE.search(normalized)
    if date:
        return _canonical_date(date)
    demonstrative = _DEMONSTRATIVE.match(normalized)
    if demonstrative:
        # 指示詞句は素の名前と混ぜない。「この◯◯」が下の部分一致に落ちると、
        # 主要部の違う束縛を拾いうる。一意に決まらなければ解決しない。
        return _resolve_demonstrative(demonstrative.group("head"), bindings)
    for name, value in bindings.items():
        if name and (name in normalized or normalized in name):
            return value
    return None


def quantity_facts(sentence: str) -> list[str]:
    """量の宣言文を `名前(値=数値)` の事実リテラル列にする。

    「実測値は48で、上限は50である。」-> ["実測値(値=48)", "上限(値=50)"]
    「提出日は2026年6月19日、締切は2026年6月20日である。」
      -> ["提出日(値=2026年6月19日)", "締切(値=2026年6月20日)"]

    量の宣言は制約質問の被参照側であり、事実として登録される。
    数値も日付も見つからなければ空リストを返す（普通の平叙文として扱わせる）。
    """
    literals: list[str] = []
    seen: set[str] = set()
    for name, value in _collect_date_bindings(sentence).items():
        if name not in seen:
            seen.add(name)
            literals.append(f"{name}(値={value})")
    for name, value in _collect_numeric_bindings(sentence).items():
        if name in seen:
            continue
        # 日付の一部を数値として拾ってしまう場合を除く
        if re.search(rf"{re.escape(name)}\s*(?:は|が)\s*\d{{4}}\s*[年/\-]", _normalize(sentence)):
            continue
        seen.add(name)
        literals.append(f"{name}(値={value})")
    return literals


def parse_constraint_query(question: str, context: str) -> ConstraintQuery | None:
    """質問文と、その前の文脈から制約アトムを組み立てる。

    解決できない要素があれば None を返す（推測で値を作らない）。
    """
    text = _normalize(question)
    numeric = _collect_numeric_bindings(context)
    dates = _collect_date_bindings(context)
    sets = _collect_set_bindings(context)
    bindings = {**numeric, **dates}

    # --- 集合の包含 ---
    if "含ま" in text or "入って" in text or "含む" in text:
        for name, elements in sets.items():
            member = None
            for candidate in elements.split("|"):
                if candidate in text:
                    member = candidate
                    break
            # 質問の主題が集合に無い要素のこともある（「中国語は含まれるか」）
            if member is None:
                head = re.match(r"\s*(?P<x>[^\sはがも、。]+)", text)
                member = head.group("x") if head else None
            if member:
                return ConstraintQuery("含む", {"集合": elements, "要素": member})
        return None

    # --- 個数 ---
    for marker, predicate in _CARDINALITY:
        if marker in text:
            count = _NUMBER.search(text)
            if not count or not sets:
                continue
            elements = next(iter(sets.values()))
            return ConstraintQuery(
                predicate, {"集合": elements, "個数": count.group("num")}
            )

    # --- 期間 ---
    if "以内" in text and "日" in text:
        count = re.search(r"(?P<n>\d+)\s*日以内", text)
        starts = [v for k, v in dates.items() if "開始" in k or "着工" in k or "入院" in k
                  or "貸出" in k or "預入" in k]
        ends = [v for k, v in dates.items() if "終了" in k or "竣工" in k or "退院" in k
                or "返却" in k or "引取" in k]
        if count and starts and ends:
            return ConstraintQuery(
                "日数以内",
                {"開始": starts[0], "終了": ends[0], "日数": count.group("n")},
            )

    # --- 比較（言い換えを先に見る） ---
    for marker, predicate in _COMPARISON_PARAPHRASES + _COMPARISONS:
        index = text.find(marker)
        if index < 0:
            continue
        # 右辺は標識の直前の名詞句。「限度を超過」のように格助詞が挟まるので落とす。
        right_raw = re.sub(r"[はがをにより]+\s*$", "", text[:index])
        right_match = re.search(r"(?P<x>[^\sはがをに、。]+)\s*$", right_raw)
        if not right_match:
            continue
        right = _resolve(right_match.group("x"), bindings)
        # 左辺は文頭の主題
        left_match = re.match(r"\s*(?P<x>[^\sはがも、。]+)", text)
        left = _resolve(left_match.group("x"), bindings) if left_match else None
        if left is not None and right is not None and left != right:
            return ConstraintQuery(predicate, {"左": left, "右": right})
    return None
