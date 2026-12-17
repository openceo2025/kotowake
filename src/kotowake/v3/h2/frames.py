"""How the pieces of one sentence are put together (H2 reader version 4).

``marks.analyse`` settles the words, their own negations and their subjects. Here the
sentence is rewritten with a letter for each predicate (its negation included) and
「それ」 for each individual:

    もしもその畑は乾いていないとすると「この井戸は深いかそれは枯れないかまたは両方だ」ということは嘘だ
    もしもそれはAとすると「それはBかそれはCかまたは両方だ」ということは嘘だ

and the LLM writes only the frame, ``(A -> ¬(B v C))``. The grammar for the reply uses
every letter once and in order, keeps the words of one quotation together, allows
``->`` only where a condition or an unnamed subject is written, and asks for
``(x):`` / ``(Ex):`` exactly when someone unnamed is spoken of. The letters are then
replaced by the marks.

Two necessary checks use what the sentence says outside the letters: the ¬ of the
frame and the negating words left in it have the same parity, and a written
condition needs a ``->``. A frame that fails is asked for again (``retry_body``).
"""

from __future__ import annotations

from dataclasses import dataclass
import re

from ...v2.fld.formula import Formula, parse_formula
from .checks import conditional
from .marks import Mark, _negating, analyse
from .vocab import _tag


LETTERS = "ABCDEFGH"
MAX_TOKENS = 64
RETRIES = 5
RETRY_TEMPERATURE = 0.8

EXAMPLES = (
    ("なんらかのものはA", "(Ex): A"),
    ("あらゆるものはA", "(x): A"),
    ("「A」物はある", "(Ex): A"),
    ("それはAしB", "(A & B)"),
    ("それはAけれどそれはB", "(A & B)"),
    ("それはAかまたはBか両方ともだ", "(A v B)"),
    ("「それはA」ということは誤りだ", "¬A"),
    ("「「それはA」ということは嘘だ」ということは間違いでない", "¬A"),
    ("「それはAがB」ということは成り立つということはない", "¬(A & B)"),
    ("「それはAかそれはB」ということは本当だ", "(A v B)"),
    ("もしそれがAならばそれはB", "(A -> B)"),
    ("仮にそれがAしそれはBとするとそれはC", "((A & B) -> C)"),
    ("もしもそれはAとすればBかもしくはC", "(A -> (B v C))"),
    ("もし仮に「それはA一方でB」ということは事実と異なるならC", "(¬(A & B) -> C)"),
    ("もしそれがAとしたら「それはBしかつC」ということは成り立たない", "(A -> ¬(B & C))"),
    ("「もしそれがAならB」ということは確かだ", "(A -> B)"),
    ("もし何かがAとするとそれはB", "(x): (A -> B)"),
    ("仮に「AしB」ものがあるとすればそれはC", "(x): ((A & B) -> C)"),
    ("もし「とあるものはAかB」ということは偽であるならC", "(x): (¬(A v B) -> C)"),
    ("A物はBしC", "(x): (A -> (B & C))"),
    ("もしAがBならそれはC", "(x): ((A & B) -> C)"),
    ("「もしAとすればB」ものはある", "(Ex): (A -> B)"),
    ("「「AけどB」物はある」ということは嘘である", "¬((Ex): (A & B))"),
    ("それはAしBという物はない", "(x): ¬(A & B)"),
)
SYSTEM = (
    "日本語の一文の組み立てを式に書き直します。文の中の A, B, C は、それぞれ一つの述べごと（「赤い」「走らない」など）を記号に置き換えたものです。"
    "記号の中の否定はもう記号に含まれているので、記号に残った「ない」を考える必要はありません。\n"
    "書き方: & は「かつ」、v は「または」、-> は「ならば」、¬ は否定、(x): は「すべてのものについて」、(Ex): は「あるものについて」です。"
    "二つをつなぐときは必ず ( ) で囲みます。記号は文に出てきた順に一度ずつ使います。\n"
    "決まり:\n"
    "・「もし／仮に〜なら／ならば／とすれば／としたら／とすると／ば」は ->。条件の部分をまとめて左に、残りをまとめて右に書きます。\n"
    "・「し」「て」「で」「かつ」「が」「しかし」「けれど」「けど」「一方で」「加えて」「おまけに」「さらに」「その上」「また」は &、"
    "「か」「または」「あるいは」「もしくは」は v です。「両方ともだ」「どちらもだ」は v のままです。\n"
    "・「「〜」ということは」の後が「誤りだ／嘘だ／偽だ／間違いだ／事実と異なる／成り立たない／本当でない／正しくない／確かでない／"
    "成り立つということはない」なら、その「」の中の全体に ¬ を付けます。"
    "「本当だ／事実だ／真実だ／正しい／確かだ／成り立つ／誤りでない／嘘でない／間違いでない」なら付けません。\n"
    "・「何か」「なんらかのもの」「あるもの」「「〜」もの」が条件の中に出てきたら全体を (x): に、条件のない文の主語なら (Ex): にします。"
    "「すべて」「あらゆるもの」は (x): です。「A物はB」「AはB」のように名前のない物の種類を述べる文は (x): (A -> B) です。\n"
    "例:\n" + "\n".join(f"{text} → {frame}" for text, frame in EXAMPLES))


@dataclass(frozen=True)
class Frame:
    text: str                             # the sentence in letters
    marks: tuple[Mark, ...]
    quotes: tuple[tuple[int, int], ...]   # first and last letter of each quotation
    condition: bool                       # a condition is written
    negations: int                        # negating words outside the letters

    @property
    def unnamed(self) -> bool:
        return any(m.subject == "x" for m in self.marks)

    @property
    def trivial(self) -> bool:
        """One statement about one individual with nothing around it: no LLM needed."""
        return len(self.marks) == 1 and not self.unnamed and not self.negations and not self.condition


def build(sentence: str) -> Frame | None:
    """The frame of one sentence, or None when no predicate (or too many) was found."""
    found = analyse(sentence)
    if not found.marks or len(found.marks) > len(LETTERS):
        return None
    edits = [(m.start, m.end, LETTERS[i]) for i, m in enumerate(found.marks)] + [(a, b, "それ") for a, b in found.names]
    text = found.text
    for start, end, new in sorted(edits, reverse=True):
        text = text[:start] + new + text[end:]
    quotes, stack = [], []
    for position, ch in enumerate(text):
        if ch in "「『":
            stack.append(position)
        elif ch in "」』" and stack:
            inside = [LETTERS.index(c) for c in text[stack.pop():position] if c in LETTERS]
            if len(inside) > 1 and len(inside) < len(found.marks):
                quotes.append((inside[0], inside[-1]))
    # The analyser reuses its memory: finish with one analysis before starting the next.
    tokens = _tag(text)
    negations = sum(_negating(tokens, i) for i in range(len(tokens)))
    # Looked for outside the letters: 「さもしい」 and 「長たらしい」 contain もし and たら.
    condition = conditional(text.replace("もしくは", "または")) or re.search(f"[{LETTERS}]ば", text) is not None
    return Frame(text, found.marks, tuple(dict.fromkeys(quotes)), condition, negations)


def grammar(frame: Frame) -> str:
    """GBNF for the frames this sentence allows."""
    count = len(frame.marks)
    operators = ["&", "v"] + (["->"] if frame.condition or frame.unnamed else [])

    def crossing(i: int, j: int) -> bool:
        return any(a < i <= b < j or i < a <= j < b for a, b in frame.quotes)

    rules, rule = [], lambda i, j: f"s{i}-{j}"
    for size in range(count):
        for i in range(count - size):
            j = i + size
            if size == 0:
                rules.append(f'{rule(i, j)} ::= "¬"? "{LETTERS[i]}"')
                continue
            if crossing(i, j):
                continue
            splits = [k for k in range(i, j) if not crossing(i, k) and not crossing(k + 1, j)]
            operator = "( " + " | ".join(f'" {o} "' for o in operators) + " )"
            rules.append(f'{rule(i, j)} ::= "¬"? "(" ( ' +
                         " | ".join(f"{rule(i, k)} {operator} {rule(k + 1, j)}" for k in splits) + ' ) ")"')
    whole = rule(0, count - 1)
    root = f'root ::= ( "(x): " | "(Ex): " ) {whole} | "¬(" ( "(x): " | "(Ex): " ) {whole} ")"' if frame.unnamed \
        else f"root ::= {whole}"
    return "\n".join([root] + rules)


def body(frame: Frame, seed: int = 0, temperature: float = 0) -> dict:
    return {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": frame.text}],
            "temperature": temperature, "seed": seed, "max_tokens": MAX_TOKENS,
            "chat_template_kwargs": {"enable_thinking": False}, "grammar": grammar(frame)}


def retry_bodies(frame: Frame) -> list[dict]:
    """The same request, sampled: used only after the first reply failed a check."""
    return [body(frame, seed, RETRY_TEMPERATURE) for seed in range(1, RETRIES + 1)]


def check(frame: Frame, reply: str) -> list[str]:
    """The checks a frame fails (empty when it passes)."""
    failed = []
    if reply.count("¬") % 2 != frame.negations % 2:
        failed.append("negation parity")
    if frame.condition and "->" not in reply:
        failed.append("conditional")
    return failed


_LETTER = re.compile(f"[{LETTERS}]")


def assemble(frame: Frame, reply: str, spelling: dict[str, str]) -> Formula:
    """The formula: the reply with each letter replaced by what the sentence says there."""
    def atom(match) -> str:
        mark = frame.marks[LETTERS.index(match.group())]
        term = "x" if mark.subject == "x" else "{" + mark.subject + "}"
        text = "{" + spelling[mark.predicate] + "}" + term
        return f"(¬{text})" if mark.negative else text

    head = re.match(r"^(¬\()?(\(x\): |\(Ex\): )?", reply).group()
    return parse_formula(head + _LETTER.sub(atom, reply[len(head):]))


__all__ = ["EXAMPLES", "Frame", "RETRIES", "SYSTEM", "assemble", "body", "build", "check", "grammar", "retry_bodies"]
