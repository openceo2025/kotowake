"""What one sentence says of whom, read from the text alone (H2 reader version 4).

Version 3 let the LLM choose every symbol of a formula. On the validation split it
mostly lost negations inside conditions (「登山家でないとすると」), borrowed an
individual from another sentence, or left a word out. Morphological analysis settles
all three, so version 4 takes them away from the LLM. For each predicate of a
sentence, in the order they are written, this module finds

- the word, in its dictionary form;
- whether it is negated on the spot (「〜ない」「〜でない」「〜ということはない」);
- who it is said of: the last individual named before it with 「その／この／あの」
  (「それ」 and an omitted subject go back to it), or ``x`` for something unnamed
  (「なんらかの物」, 「「赤い」もの」, 「野菜は〜」, or no one named at all).

What is left for the LLM is how the pieces are put together: the condition and its
consequent, 「かつ」 and 「または」, what 「...ということは誤りだ」 covers, and whether an
unnamed thing is everything or something.

A negation after a closing 「」」 speaks of the quoted statement, and 「〜物はない」 denies
that such a thing exists, so neither belongs to the last predicate.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import re
import unicodedata

from .vocab import (_ALWAYS_APART, _CONNECTIVE_NOUNS, _JOINERS, _MAX_NAME_TOKENS, _NAME_ENDS, _NOT_NAMES,
                    DEMONSTRATIVES, _family, _hiragana, _predicate_of, _tag, negating, stem)


@dataclass(frozen=True)
class Mark:
    start: int      # character span in the sentence: the word and, when it has one, its negation
    end: int
    predicate: str  # dictionary form, as written in the sentence
    negative: bool
    subject: str    # an individual's bare name, or "x"


_THINGS = ("物", "もの")
@dataclass(frozen=True)
class Analysis:
    text: str                           # ``plain(sentence)``, which the spans refer to
    marks: tuple[Mark, ...]
    names: tuple[tuple[int, int], ...]  # character span of each 「その／この／あの」 description


_MOREOVER = re.compile(r"(?<=[してで])その上")
_VOICE = frozenset({"れる", "られる", "せる", "させる", "たい", "らしい"})  # part of the predicate: 「反映され易い」
_INDEFINITE = frozenset({"何か", "何等か", "何", "何等", "某", "或る", "何がし", "とある", "有る"})
_SUBJECT_PARTICLES = ("は", "が", "も")


@lru_cache(maxsize=None)
def _is_adjective(word: str) -> bool:
    tokens = _tag(word)
    return bool(tokens) and tokens[-1].feature.pos1 == "形容詞" and tokens[-1].feature.orthBase == tokens[-1].surface \
        and len(tokens[-1].surface) > 1


def plain(sentence: str) -> str:
    """The sentence with spellings the analyser cuts wrongly written the usual way.

    「怠くらない」 and 「疎ましかない」 become 「怠くない」 and 「疎ましくない」 when the adjective
    exists (「水しかない」 is left alone: there is no 「水しい」), and 「その上」 after a clause is
    set off with commas (「しその上陸軍側」 was cut as 紫蘇 and 上陸).
    """
    text = _MOREOVER.sub("、その上、", sentence)
    for form, ending in (("くらない", "い"), ("しかない", "しい")):
        position = text.find(form)
        while position > 0:
            head = text[:position]
            if any(_is_adjective(head[-k:] + ending) for k in range(min(4, len(head)), 0, -1)):
                text = head + ("くない" if form == "くらない" else "しくない") + text[position + len(form):]
            position = text.find(form, position + 2)
    return text


def _negating(tokens, i: int) -> bool:
    """``vocab.negating``, but 「異なる」 calls a statement false only as 「事実と異なる」."""
    return negating(tokens, i) and not (tokens[i].feature.lemma == "異なる" and tokens[i - 1].surface != "と")


def _like(tokens, i: int) -> bool:
    """「彼らしい」「其れっぽい」「最もらしい」: a pronoun or adverb made into an adjective."""
    after = tokens[i + 1] if i + 1 < len(tokens) else None
    return tokens[i].feature.pos1 in ("代名詞", "副詞") and after is not None and (
        after.feature.lemma in ("らしい", "ぽい", "っぽい") or after.surface.startswith(("らし", "っぽ")))


def _is_indefinite(tokens, i: int) -> bool:
    """なんらかの物, 何か, とあるもの, ある物, なにがしかの物 (and 「ある」 only before もの)."""
    surface = tokens[i].surface
    if surface.startswith(("なんらか", "何らか", "なにがし", "何がし", "とある", "なにか", "何か")):
        return True
    if surface in ("なん", "何", "なに") and i + 1 < len(tokens) and tokens[i + 1].surface in ("ら", "か", "がし", "らか"):
        return True
    return (surface in ("ある", "或る") and i + 1 < len(tokens) and tokens[i + 1].surface in _THINGS
            and (i == 0 or tokens[i - 1].surface not in ("が", "は", "で", "も")))


def _names(tokens) -> dict[int, tuple[int, str]]:
    """First token of each 「その／この／あの」 description -> (token after it, bare name).

    As ``vocab._mentions``, and a name may go on over 「の」 (「その鱒の介は」).
    """
    found, i = {}, 0
    while i < len(tokens):
        demonstrative = tokens[i].surface
        if demonstrative not in DEMONSTRATIVES:
            i += 1
            continue
        j, parts = i + 1, []
        while j < len(tokens) and len(parts) < _MAX_NAME_TOKENS:
            feature, surface = tokens[j].feature, tokens[j].surface
            if surface == "の" and parts and j + 1 < len(tokens) and tokens[j + 1].feature.pos1 in _NAME_ENDS + ("接頭辞",):
                parts.append(tokens[j])
                j += 1
                continue
            if feature.pos1 in ("助詞", "助動詞") and _hiragana(surface):
                break
            if feature.pos1 == "補助記号" and surface not in _JOINERS:
                break
            parts.append(tokens[j])
            j += 1
        name = "".join(t.surface for t in parts)
        last = parts[-1] if parts else None
        noun = last is not None and (last.feature.pos1 in _NAME_ENDS or last.surface in _JOINERS or (
            last.feature.pos1 == "動詞" and (last.feature.cForm or "").startswith("連用形")))
        connective = name in _NOT_NAMES or (demonstrative == "その" and bool(parts) and parts[0].surface == "上")
        if noun and not connective and j < len(tokens) and tokens[j].feature.pos1 == "助詞":
            found[i] = (j, unicodedata.normalize("NFKC", name))
            i = j
        else:
            i += 1
    return found


def _adverb_verb(tokens, i: int) -> bool:
    """「わくわくする」「むっとする」: an adverb that する makes into a verb."""
    if tokens[i].feature.pos1 != "副詞":
        return False
    j = i + 1
    if j < len(tokens) and tokens[j].surface == "と":
        j += 1
    if j >= len(tokens) or tokens[j].feature.pos1 != "動詞" or tokens[j].feature.lemma != "為る":
        return False
    return [t.surface for t in tokens[j + 1:j + 3]] != ["て", "も"]  # 「どうしても」


def _honorific(tokens, run, i: int) -> bool:
    """「御与えに成る」「御気に為さる」: 「に」 inside お〜になる."""
    return (bool(run) and tokens[i].surface == "に" and tokens[run[0]].feature.pos1 == "接頭辞"
            and tokens[run[0]].surface in ("御", "お", "ご") and i + 1 < len(tokens)
            and tokens[i + 1].feature.pos1 == "動詞" and tokens[i + 1].feature.lemma in ("成る", "為さる"))


def analyse(sentence: str) -> Analysis:
    """The predicates and the individuals of one sentence, in the order they are written."""
    sentence = plain(sentence)
    tokens = _tag(sentence)
    starts, position = [], 0
    for token in tokens:
        position = sentence.index(token.surface, position)
        starts.append(position)
        position += len(token.surface)
    ends = [s + len(t.surface) for s, t in zip(starts, tokens)]
    names = _names(tokens)
    found: list[dict] = []
    run: list[int] = []
    before = None
    subject = "x"
    open_word = False             # may a negation still belong to the last word found?
    quotes: list[int] = []        # for each open 「, how many words came before it
    closed_from: int | None = None  # words of the quotation that has just closed

    def close() -> None:
        nonlocal run, open_word
        if not run:
            return
        word = _predicate_of([tokens[k] for k in run], before)
        if word:
            first = run[1] if before is not None and before.surface == "その" and tokens[run[0]].surface == "上" else run[0]
            found.append({"start": starts[first], "end": ends[run[-1]], "predicate": word, "negative": False,
                          "subject": subject})
            open_word = True
        run = []

    i = 0
    while i < len(tokens):
        if i in names:
            close()
            i, subject = names[i]
            open_word, closed_from = False, None
            continue
        token = tokens[i]
        feature, surface = token.feature, token.surface
        negation = _negating(tokens, i)
        inside = ((bool(run) and feature.pos1 == "助動詞" and feature.lemma in _VOICE) or _adverb_verb(tokens, i)
                  or _like(tokens, i)
                  or _honorific(tokens, run, i)
                  or (surface == "と" and bool(run) and _adverb_verb(tokens, i - 1)))
        apart = not inside and (
            negation or feature.lemma in _CONNECTIVE_NOUNS or feature.pos1 in _ALWAYS_APART
            or (feature.pos1 in ("助詞", "助動詞") and _hiragana(surface))
            or (feature.pos1 == "補助記号" and surface not in _JOINERS))
        if surface in _THINGS and found and not run:
            # 「赤い物」「「赤いし丸い」もの」: what is described is unnamed
            since = closed_from if closed_from is not None else len(found) - 1
            for item in found[since:]:
                item["subject"] = "x"
            subject = "x"
        elif _is_indefinite(tokens, i):
            subject = "x"
        if not apart:
            if surface in _THINGS and run and tokens[run[-1]].feature.pos1 in ("動詞", "形容詞", "助動詞", "接尾辞", "形状詞"):
                subject = "x"  # 「出易い物」 analysed as one run
                close()
                found[-1:] = [{**item, "subject": "x"} for item in found[-1:]]
            else:
                if not run:
                    before = tokens[i - 1] if i else None
                run.append(i)
            i += 1
            continue
        close()
        if surface in ("「", "『"):
            quotes.append(len(found))
            open_word = False
        elif surface in ("」", "』"):
            closed_from = quotes.pop() if quotes else None
            open_word = False
            i += 1
            continue
        elif negation and open_word and found and not (
                i >= 2 and tokens[i - 1].surface in _SUBJECT_PARTICLES and tokens[i - 2].surface in _THINGS):
            found[-1]["negative"] = not found[-1]["negative"]
            found[-1]["end"] = ends[i]
        if surface in _SUBJECT_PARTICLES and found and found[-1]["end"] == starts[i] and not quotes and \
                feature.pos2 in ("係助詞", "格助詞") and not found[-1]["negative"] and \
                (tokens[i - 1].feature.pos1 == "名詞" or tokens[i - 1].feature.pos2 == "名詞的") and (i + 1 >= len(tokens) or not _negating(tokens, i + 1)):
            found[-1]["subject"] = subject = "x"  # 「野菜は甘い」: whatever it applies to
        if surface not in ("な", "の", "だ", "である"):
            closed_from = None
        i += 1
    close()
    return Analysis(sentence, tuple(Mark(**item) for item in found),
                    tuple((starts[first], ends[after - 1]) for first, (after, _) in sorted(names.items())))


def marks(sentence: str) -> list[Mark]:
    return list(analyse(sentence).marks)


def symbols(words) -> dict[str, str]:
    """Each word of a problem -> one spelling per predicate.

    長い / 長し and 交渉する / 交渉す are one word (``vocab``), and so are two forms that
    share the part every inflection keeps (賢しない is analysed as 賢する next to 賢し).
    """
    words = list(dict.fromkeys(words))
    first: dict = {}
    chosen = {}
    for word in words:
        plain = unicodedata.normalize("NFKC", word)
        keys = [_family(plain), ("stem", stem(plain)), ("stem", plain)]
        known = next((first[k] for k in keys if k in first), word)
        for k in keys[:2]:
            first.setdefault(k, known)
        chosen[word] = known
    return chosen


__all__ = ["Analysis", "Mark", "analyse", "marks", "plain", "symbols"]
