"""Deterministic clean-up of the LLM's word list (H2 reader version 2).

Development run 1 showed three kinds of noise in the model's vocabulary, each of
which breaks the links between sentences before the solver sees them:

1. negated or inflected forms listed as predicates of their own (着せ掛けない next
   to 着せ掛ける, 巻き物でない, 長し next to 長い), so one predicate gets two symbols;
2. words of the sentence frame listed as predicates (成り立つ, 本当, それ);
3. pronouns and indefinites listed as constants (それ, 何か, あるもの).

Each predicate is mapped to a positive base form, spelling variants of one word
are merged, frame words are dropped, and only names written 「その／この／あの〜」
are kept as constants. Every change is logged so that a reading can be audited.

How a negation is undone, most certain first: the string rule for 「〜ということは
ない」「〜でない」「〜ではない」; a positive entry already in the list that the
negated form can only come from (赤くない → 赤い); the morphological analyser
(UniDic via fugashi), which gives the dictionary form of the word before 「ない」.
A word the analyser does not read as a negation (おっかない) is kept as it is.

Merging two different words could let the solver prove something false, so only
these spellings are merged: an adjective with 〜い and 〜し (長い, 長し), and a verb
with 〜する and 〜す (交渉する, 交渉す). The word lists are ordinary Japanese
function words, not JFLD vocabulary.

Version 3 adds words taken from the text itself (``text_mentions``,
``text_constants``, ``text_predicates``, ``fill_predicates``): development run 2
showed the model leaving out individuals and predicates, and a sentence whose
word is not listed cannot be read right.
"""

from __future__ import annotations

import re
import unicodedata


DEMONSTRATIVES = ("その", "この", "あの")
NOT_CONSTANTS = frozenset({"その上", "その後", "そのため", "その結果", "この上", "あの時"})
FRAME_WORDS = frozenset({
    "成り立つ", "成立", "成立つ", "本当", "真実", "正しい", "誤り", "誤る", "嘘", "偽", "間違い", "間違う", "間違える",
    "事実", "確か", "異なる", "仮", "仮に", "もし", "もしも", "ある", "有る", "いる", "もの", "物", "それ", "これ", "あれ",
    "両方", "両方とも", "どちら", "どちらも", "する", "だ", "である", "です", "ない", "無い", "こと", "全て", "すべて",
    "あらゆる", "どれもこれも", "何か", "なにか", "何らか", "なんらか", "とある", "なにがし", "何がし", "なにがしか",
    "何らかの", "なんらかの", "なにがしかの", "なにかの", "何かの", "その", "この", "あの", "誤っている", "間違っている",
    "事実と異なる",
})
_THING_TAIL = re.compile(r"(の物|のもの|物|もの)$")
_WORD = re.compile(r"\w")
_PARTICLE_TAIL = re.compile(r"(は|が|を|も)$")
_COPULA_TAIL = re.compile(r"(である|でした|です|だ)$")
_THAT_IS_NOT = "ということはない"
_CANDIDATES = (
    ("ではない", lambda x: [x]),
    ("でない", lambda x: [x]),
    ("くない", lambda x: [x + "い", x + "し"]),
    ("かない", lambda x: [x + "い", x + "し"]),
    ("しない", lambda x: [x + "する", x + "す", x + "し", x + "い", x + "しい"]),
)

_tagger = None


def _tag(word: str):
    global _tagger
    if _tagger is None:
        from fugashi import Tagger  # the morphological analyser stays outside the logic core
        _tagger = Tagger()
    return list(_tagger(word))


def _strip_copula(word: str) -> str:
    stripped = _COPULA_TAIL.sub("", word)
    if stripped.endswith("な") and len(stripped) > 1:
        tokens = _tag(stripped)
        if tokens and tokens[-1].surface == "な" and tokens[-1].feature.pos1 == "助動詞":
            stripped = stripped[:-1]
    return stripped or word


def negation_base(word: str) -> str | None:
    """The dictionary form of the word before 「ない」, when the analyser reads 「ない」 as a negation."""
    tokens = _tag(word)
    if len(tokens) < 2 or tokens[-1].surface != "ない":
        return None
    last = tokens[-1].feature
    if not (last.pos1 == "助動詞" or (last.pos1 == "形容詞" and last.pos2 == "非自立可能")):
        return None
    before = tokens[:-1]
    if any(t.feature.pos1 in ("記号", "補助記号") for t in before):
        return None  # the analyser did not recognise the word
    if len(before) >= 2 and before[-1].surface == "は" and before[-2].surface == "で":
        return "".join(t.surface for t in before[:-2]) or None
    if before[-1].surface == "で" and before[-1].feature.pos1 in ("助動詞", "助詞"):
        return "".join(t.surface for t in before[:-1]) or None
    head = before[-1].feature
    form = head.cForm or ""
    verb = head.pos1 == "動詞" and form.startswith("未然形")
    adjective = (head.pos1 == "形容詞" or (head.pos1 == "接尾辞" and head.pos2 == "形容詞的")) and form.startswith("連用形")
    if not (verb or adjective) or not head.orthBase or head.orthBase == "*":
        return None
    return "".join(t.surface for t in before[:-1]) + head.orthBase


def _undo(word: str, positive: set[str]) -> str | None:
    """One negation undone, or None."""
    if word.endswith(_THAT_IS_NOT) and len(word) > len(_THAT_IS_NOT):
        return _strip_copula(word[: -len(_THAT_IS_NOT)])
    for suffix, make in _CANDIDATES:
        if word.endswith(suffix) and len(word) > len(suffix):
            candidates = make(word[: -len(suffix)])
            found = next((c for c in candidates if c in positive), None)
            if found is not None:
                return found
            if suffix in ("ではない", "でない"):
                return candidates[0]
            break
    base = negation_base(word)
    if base is not None and base.endswith("する") and word.endswith("しない"):
        # 暗しない is read as 暗 + する; prefer the adjective when it is listed (暗い, 暗し), and read a
        # single kanji before 「しない」 as the classical adjective 〜し (幼しない, 若しない)
        stem = base[:-2]
        listed = next((c for c in (stem + "い", stem + "し") if c in positive), None)
        kanji = len(stem) == 1 and unicodedata.name(stem, "").startswith("CJK UNIFIED IDEOGRAPH")
        base = listed or (stem + "し" if kanji else base)
    return base


def _thing_tail(word: str) -> str:
    """「睦まじくない物」→「睦まじくない」, 「なにかの物」→「なにか」; 「建造物」 stays (物 is part of the noun)."""
    match = _THING_TAIL.search(word)
    if match is None:
        return word
    rest = word[: match.start()]
    if not rest:
        return word
    if match.group(1).startswith("の"):
        return rest
    if rest.endswith(("い", "る", "う", "く", "す", "つ", "ぬ", "ぶ", "む", "し", "な", "の")):
        return rest[:-1] if rest.endswith(("な", "の")) else rest
    return word


# Version 3 (written after development run 2, from the validation split only): the
# names, and the words the model's list missed, are taken from the text itself.

_JOINERS = frozenset("・／‐－―＝＆＋△▽○●〜～．")
_NOT_NAMES = frozenset({"上", "後", "ため", "為", "結果", "時", "他", "外", "まま", "際", "場合"})
_NAME_ENDS = ("名詞", "接尾辞", "代名詞", "記号")
_MAX_NAME_TOKENS = 12
FALSE_WORDS = frozenset({"誤り", "誤る", "嘘", "偽", "偽り", "間違い", "間違う", "異なる"})
_LEXICAL_BEFORE = ("名詞", "代名詞", "接頭辞")
_VERB_TAILS = tuple("いしるうくつぬぶむぐす")
_ALWAYS_APART = ("接続詞", "副詞", "連体詞", "代名詞", "感動詞")
_CONNECTIVE_NOUNS = frozenset({"一方", "おまけ", "御負け"})
_FRAME_LEMMAS = frozenset({
    "成り立つ", "本当", "真実", "正しい", "確か", "事実", "仮", "有る", "在る", "居る", "物", "事", "言う", "為る",
    "全て", "何", "何か", "何等", "何等か", "両方", "双方", "某", "加える", "異なる", "誤り", "誤る", "嘘", "偽", "偽り",
    "間違い", "間違う",
})


def _hiragana(text: str) -> bool:
    return all("ぁ" <= ch <= "ゟ" for ch in text)


def stem(word: str) -> str:
    """The part of a predicate that every inflected form keeps (長たらしい → 長たらし, 交渉する → 交渉)."""
    if word.endswith("する") and len(word) > 2:
        return word[:-2]
    if word.endswith(_VERB_TAILS) and len(word) > 1:
        return word[:-1]
    return word


def negating(tokens, i: int) -> bool:
    """Is token ``i`` a negation of what is said: 「ない」 or a word that calls a statement false?"""
    token = tokens[i]
    feature = token.feature
    if token.surface.startswith("無"):  # 「余儀無い」「済ま無い」: JFLD writes its negations in hiragana
        return False
    if feature.pos1 == "助動詞":
        return feature.lemma in ("ない", "ず")
    if feature.pos1 == "形容詞" and feature.pos2 == "非自立可能" and feature.lemma == "無い":
        # 「でない」「くない」「ということはない」 (and なく, なけれ, なかっ); right after a noun it is
        # part of a word (「申し訳ない」)
        before = tokens[i - 1].feature if i else None
        return before is None or not (before.pos1 in _LEXICAL_BEFORE or
                                      (before.pos1 == "接尾辞" and before.pos2 == "名詞的"))
    if feature.lemma in FALSE_WORDS:
        # Only as what is said of a statement, right after a particle: 「〜ということは誤りだ」
        # 「〜は誤っている」「事実と異なれば」. 「見間違う」「間違い易い」「誤り無い」 are words of their own.
        before = tokens[i - 1].feature if i else None
        after = tokens[i + 1].feature if i + 1 < len(tokens) else None
        return (before is not None and before.pos1 == "助詞" and
                (after is None or after.pos1 in ("助動詞", "補助記号", "助詞")))
    return False


def _mentions(tokens) -> list[tuple[str, str]]:
    """(as written, name) for each 「その／この／あの」 description in one analysed sentence."""
    found = []
    i = 0
    while i < len(tokens):
        demonstrative = tokens[i].surface
        if demonstrative not in DEMONSTRATIVES:  # UniDic tags 「あの」「その」 as 連体詞 or as 感動詞
            i += 1
            continue
        j, parts = i + 1, []
        while j < len(tokens) and len(parts) < _MAX_NAME_TOKENS:
            feature, surface = tokens[j].feature, tokens[j].surface
            if feature.pos1 in ("助詞", "助動詞") and _hiragana(surface):
                break
            if feature.pos1 == "補助記号" and surface not in _JOINERS:
                break
            parts.append(tokens[j])
            j += 1
        ended = j < len(tokens) and tokens[j].feature.pos1 == "助詞"
        name = "".join(t.surface for t in parts)
        connective = name in _NOT_NAMES or (demonstrative == "その" and parts and parts[0].surface == "上")
        last = parts[-1] if parts else None
        noun_end = last is not None and (last.feature.pos1 in _NAME_ENDS or last.surface in _JOINERS or (
            last.feature.pos1 == "動詞" and (last.feature.cForm or "").startswith("連用形")))  # 「仕分け」
        if noun_end and ended and not connective:
            found.append((demonstrative + name, name))
        i = max(j, i + 1)
    return found


def text_mentions(sentences) -> list[str]:
    """Each 「その／この／あの」 description as written (あの変換規則, この変換規則), first appearance first."""
    return list(dict.fromkeys(written for sentence in sentences for written, _ in _mentions(_tag(sentence))))


def text_constants(sentences) -> list[str]:
    """The names that 「その／この／あの」 pick out, in order of first appearance.

    A definite description is a demonstrative, then the words up to the next
    particle or auxiliary written in hiragana (は, が, で, ...) or punctuation mark,
    and it must end with a noun (or a verb stem used as one, 「仕分け」) and be
    followed by a particle. Joining marks such as 「・」「／」「〜」 stay inside the
    name, and the words may include an adjectival noun or a verb stem
    (「その重要課題」, 「この収め札」). The demonstrative itself is not part of the
    name: JFLD's validation split writes one individual as 「あの変換規則」 in one
    sentence and 「この変換規則」 in another. 「その上」「その後」 are connectives.
    """
    return list(dict.fromkeys(name for sentence in sentences for _, name in _mentions(_tag(sentence))))


def _predicate_of(run, before) -> str | None:
    """The dictionary form of one run of content words, or None for a name or a frame word."""
    if before is not None and before.surface in DEMONSTRATIVES:
        if before.surface == "その" and run[0].surface == "上":  # 「〜しその上万福寺である」
            run = run[1:]
        else:
            return None  # a name; see text_constants
    while len(run) > 1 and run[-1].surface in ("物", "もの") and run[-1].feature.pos1 == "名詞":
        run = run[:-1]  # 「出易い物」
    if not run or all(t.feature.lemma in _FRAME_LEMMAS for t in run):
        return None
    if len(run) == 1 and run[0].feature.pos1 == "接尾辞":
        return None  # 「らしい」 on its own
    last = run[-1]
    tail = last.surface
    if last.feature.pos1 in ("動詞", "形容詞", "接尾辞") and last.feature.orthBase:
        tail = last.feature.orthBase
    word = "".join(t.surface for t in run[:-1]) + tail
    if word in FRAME_WORDS or not _WORD.search(word) or (len(word) <= 2 and _hiragana(word)):
        return None
    return word


def text_predicates(sentences) -> list[str]:
    """Every run of content words between particles, auxiliaries, negations and
    connectives, in its dictionary form (赤くない → 赤い, 比喩しない → 比喩する).

    The runs are cut by the same function words a reader of the template would skip;
    names, frame words (成り立つ, 事実, もの) and connectives (一方, おまけ) are left out.
    """
    found = []
    for sentence in sentences:
        tokens = _tag(sentence)
        run, before = [], None
        for i, token in enumerate(tokens):
            feature, surface = token.feature, token.surface
            apart = (negating(tokens, i) or feature.lemma in _CONNECTIVE_NOUNS or feature.pos1 in _ALWAYS_APART
                     or (feature.pos1 in ("助詞", "助動詞") and _hiragana(surface))
                     or (feature.pos1 == "補助記号" and surface not in _JOINERS))
            if apart:
                word = _predicate_of(run, before) if run else None
                if word:
                    found.append(word)
                run, before = [], token
            else:
                if not run:
                    before = tokens[i - 1] if i else None
                run.append(token)
        word = _predicate_of(run, before) if run else None
        if word:
            found.append(word)
    return list(dict.fromkeys(found))


def _only_as_name(word: str, sentences) -> bool:
    text = "".join(sentences)
    return text.count(word) == sum(text.count(d + word) for d in DEMONSTRATIVES)


def fill_predicates(sentences, predicates) -> tuple[list[str], list[dict]]:
    """Version 3: the cleaned predicate list, checked against the text.

    A listed predicate that the text only ever uses as a name (「この暑さ」) is taken
    out, and every word of the text that no listed predicate covers (by its stem) is
    added, so that no sentence is left without the word it needs. Returns
    (predicates, log).
    """
    names = text_constants(sentences)
    log, kept = [], []
    for word in predicates:
        if word in names and _only_as_name(word, sentences):
            log.append({"change": "name taken out of the predicates", "from": word})
            continue
        kept.append(word)
    for word in text_predicates(sentences):
        if word in names or any(stem(p) in word or stem(word) in p for p in kept):
            continue
        log.append({"change": "added from the text", "to": word})
        kept.append(word)
    return kept, log


def _family(word: str) -> tuple:
    for family, tails in (("adjective", ("い", "し")), ("suru", ("する", "す"))):
        for tail in tails:
            if word.endswith(tail) and len(word) > len(tail):
                return family, word[: -len(tail)]
    return "word", word


def normalize_vocab(predicates, constants) -> tuple[list[str], list[str], list[dict]]:
    """Clean predicates and constants; returns (predicates, constants, log).

    A listed "constant" without 「その／この／あの」 is not an individual: a bare noun
    subject (「野菜は〜」) speaks of everything it applies to, so such words become
    predicates, and pronouns and indefinites (それ, 何か, あるもの) are dropped.
    """
    log: list[dict] = []
    kept, moved = [], []
    for raw in constants:
        name = _PARTICLE_TAIL.sub("", raw.strip())
        if name.startswith(DEMONSTRATIVES) and len(name) > 2 and name not in NOT_CONSTANTS:
            if name != raw:
                log.append({"change": "particle", "from": raw, "to": name})
            kept.append(name)
            continue
        word = _thing_tail(name)
        if name.startswith(DEMONSTRATIVES):
            log.append({"change": "constant dropped", "from": raw})  # 「その上」 and the like
        elif word and word not in FRAME_WORDS and not word.startswith(("それ", "これ", "あれ")) and _WORD.search(word):
            log.append({"change": "constant moved to predicates", "from": raw, "to": word})
            moved.append(word)
        else:
            log.append({"change": "constant dropped", "from": raw})
    words = []
    for raw in list(predicates) + moved:
        word = raw.strip()
        if word.endswith(("である", "でした", "です", "だ")):
            stripped = _strip_copula(word)
            if stripped != word:
                log.append({"change": "copula", "from": word, "to": stripped})
                word = stripped
        if word:
            words.append(word)
    words = list(dict.fromkeys(words))
    positive = {w for w in words if not w.endswith("ない")}
    bases = []
    for word in words:
        current = word
        for _ in range(3):  # 〜しないということはない undoes twice
            if not current.endswith("ない"):
                break
            undone = _undo(current, positive)
            if undone is None or undone == current:
                break
            current = undone
        if current != word:
            log.append({"change": "negation", "from": word, "to": current})
        if current in FRAME_WORDS or not _WORD.search(current):
            log.append({"change": "frame word dropped", "from": current})
            continue
        bases.append(current)
    groups: dict[tuple, list[str]] = {}
    for word in dict.fromkeys(bases):
        groups.setdefault(_family(word), []).append(word)
    cleaned = []
    for words_in_group in groups.values():
        keep = next((w for w in words_in_group if w.endswith(("い", "する"))), words_in_group[0])
        for word in words_in_group:
            if word != keep:
                log.append({"change": "variant merged", "from": word, "to": keep})
        cleaned.append(keep)
    return cleaned, list(dict.fromkeys(kept)), log


__all__ = ["DEMONSTRATIVES", "FALSE_WORDS", "FRAME_WORDS", "fill_predicates", "negating", "negation_base",
           "normalize_vocab", "stem", "text_constants", "text_mentions", "text_predicates"]
