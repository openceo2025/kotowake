"""Evaluate natural Japanese -> JIR checkpoints.

The training loss alone is not a sufficient signal for KOTOWAKE.  A model can
look good under teacher forcing while free-running generation produces invalid
or semantically wrong JIR.  This module measures the pieces separately:

- parser-valid output
- validator-clean output
- exact canonical text match
- content match ignoring statement IDs
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

from ..jir.parser import JirParseError, parse_document
from ..jir.schema import JirDocument
from ..jir.validator import ERROR, validate
from .infer import GenerationConfig, generate, load_model
from .train import load_pairs


@dataclass(frozen=True)
class EvalItem:
    natural: str
    expected: str
    generated: str
    parse_ok: bool
    valid_ok: bool
    exact_match: bool
    content_match: bool
    error: str = ""


@dataclass(frozen=True)
class EvalSummary:
    total: int
    parse_ok: int
    valid_ok: int
    exact_match: int
    content_match: int

    def render(self) -> str:
        total = max(self.total, 1)
        return "\n".join(
            [
                f"total: {self.total}",
                f"parse_ok: {self.parse_ok}/{self.total} ({self.parse_ok / total:.1%})",
                f"valid_ok: {self.valid_ok}/{self.total} ({self.valid_ok / total:.1%})",
                f"exact_match: {self.exact_match}/{self.total} ({self.exact_match / total:.1%})",
                f"content_match: {self.content_match}/{self.total} ({self.content_match / total:.1%})",
            ]
        )


def evaluate(
    checkpoint: str,
    data_path: str,
    *,
    device: str = "cpu",
    limit: int | None = None,
    beam_size: int = 4,
    max_len: int = 128,
    min_new_tokens: int = 8,
    syntax_mask: bool = True,
    grammar_mask: bool = True,
) -> tuple[EvalSummary, list[EvalItem]]:
    model, tokenizer = load_model(checkpoint, device=device)
    pairs = load_pairs(data_path)
    if limit is not None:
        pairs = pairs[:limit]

    gen_config = GenerationConfig(
        max_len=max_len,
        min_new_tokens=min_new_tokens,
        beam_size=beam_size,
        syntax_mask=syntax_mask,
        grammar_mask=grammar_mask,
    )

    items: list[EvalItem] = []
    for natural, expected in pairs:
        generated = generate(model, tokenizer, natural, gen_config)
        items.append(_score_item(natural, expected, generated))

    summary = EvalSummary(
        total=len(items),
        parse_ok=sum(item.parse_ok for item in items),
        valid_ok=sum(item.valid_ok for item in items),
        exact_match=sum(item.exact_match for item in items),
        content_match=sum(item.content_match for item in items),
    )
    return summary, items


def _score_item(natural: str, expected: str, generated: str) -> EvalItem:
    try:
        expected_doc = parse_document(expected)
    except JirParseError as e:
        return EvalItem(
            natural=natural,
            expected=expected,
            generated=generated,
            parse_ok=False,
            valid_ok=False,
            exact_match=False,
            content_match=False,
            error=f"expected parse error: {e}",
        )

    expected_render = expected_doc.render()
    expected_content = _content_key(expected_doc)

    try:
        generated_doc = parse_document(generated)
    except JirParseError as e:
        return EvalItem(
            natural=natural,
            expected=expected_render,
            generated=generated,
            parse_ok=False,
            valid_ok=False,
            exact_match=False,
            content_match=False,
            error=str(e),
        )

    issues = validate(generated_doc)
    errors = [issue for issue in issues if issue.level == ERROR]
    generated_render = generated_doc.render()

    return EvalItem(
        natural=natural,
        expected=expected_render,
        generated=generated_render,
        parse_ok=True,
        valid_ok=not errors,
        exact_match=generated_render == expected_render,
        content_match=_content_key(generated_doc) == expected_content,
        error="; ".join(str(e) for e in errors),
    )


def _content_key(doc: JirDocument) -> tuple:
    """Return a comparable document key that ignores statement IDs.

    Statement IDs are mostly bookkeeping for single-line translation examples.
    Priority declarations are kept as raw higher/lower IDs because changing rule
    references is semantically relevant.
    """

    return (
        tuple((f.atom, f.value) for f in doc.facts),
        tuple(
            (r.kind, r.conditions, r.conclusion, r.value)
            for r in doc.rules
        ),
        tuple((p.higher, p.lower) for p in doc.priorities),
        tuple(q.atom for q in doc.queries),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate KOTOWAKE JIR generation")
    parser.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint")
    parser.add_argument("--data", required=True, help="JSONL data path")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--beam_size", type=int, default=4)
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--min_new_tokens", type=int, default=8)
    parser.add_argument("--show", type=int, default=5, help="Number of examples to print")
    parser.add_argument("--show_all", action="store_true", help="Show successful examples too")
    parser.add_argument("--no_syntax_mask", action="store_true")
    parser.add_argument("--no_grammar_mask", action="store_true")
    args = parser.parse_args()

    summary, items = evaluate(
        args.checkpoint,
        args.data,
        device=args.device,
        limit=args.limit,
        beam_size=args.beam_size,
        max_len=args.max_len,
        min_new_tokens=args.min_new_tokens,
        syntax_mask=not args.no_syntax_mask,
        grammar_mask=not args.no_grammar_mask,
    )
    print(summary.render())

    shown = 0
    for i, item in enumerate(items, start=1):
        if not args.show_all and item.content_match:
            continue
        if shown >= args.show:
            break
        shown += 1
        print()
        print(f"--- example {i} ---")
        print(f"INPUT: {item.natural}")
        print(f"EXPECTED: {item.expected}")
        print(f"GENERATED: {item.generated}")
        print(
            "RESULT: "
            f"parse_ok={item.parse_ok} "
            f"valid_ok={item.valid_ok} "
            f"exact={item.exact_match} "
            f"content={item.content_match}"
        )
        if item.error:
            print(f"ERROR: {item.error}")


if __name__ == "__main__":
    main()
