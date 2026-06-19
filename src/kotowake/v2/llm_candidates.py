"""LLM-assisted candidate generation for v2 authoring.

The LLM is only a candidate generator.  Accepted examples still have to pass
the deterministic authoring gate: parser, validator, logic execution, and
Trace-grounded rendering.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from .authoring import AuthoringCase, AuthoringResult, build_examples
from .dataset import dump_jsonl

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-v4-pro"


class CandidateGenerationError(Exception):
    pass


@dataclass(frozen=True)
class OpenAICompatibleConfig:
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    api_key: str = ""
    temperature: float = 0.2
    max_tokens: int = 12000
    timeout: float = 120.0
    json_output: bool = True


def build_candidate_prompt(
    *,
    count: int,
    capability: str = "mixed",
    focus: str = "",
) -> tuple[dict[str, str], dict[str, str]]:
    """Build a strict JSON prompt for LLM candidate generation."""
    focus_line = f"\nFocus: {focus}" if focus else ""
    system = {
        "role": "system",
        "content": (
            "You are a candidate generator for KOTOWAKE v2 authoring. "
            "You are not the judge. The deterministic parser, validator, "
            "logic engine, and Trace-grounding gate will reject invalid rows. "
            "Return JSON only."
        ),
    }
    user = {
        "role": "user",
        "content": f"""Generate {count} Japanese natural-language to JIR candidates.
Capability target: {capability}.{focus_line}

Return exactly one JSON object:
{{
  "candidates": [
    {{
      "id": "llm-001",
      "input": "自然日本語入力",
      "target_jir": "事実 F1: ...",
      "metadata": {{
        "capability": "{capability}",
        "source": "llm"
      }}
    }}
  ]
}}

Hard rules:
- Use only KOTOWAKE JIR syntax.
- Do not output explanatory prose.
- Prefer compact, logically checkable examples.
- Include questions when the example expects a logic result.
- Keep unknown, false, presumed, contradiction, NAF, and closed-world semantics distinct.
- If using variables, bind every conclusion and NAF variable in a positive condition.
- Use finite domain facts before quantifier or closed-world queries.
- The LLM must not infer results in natural language; only provide candidate input and JIR.
""",
    }
    return system, user


def call_openai_compatible(
    config: OpenAICompatibleConfig,
    messages: Sequence[dict[str, str]],
) -> str:
    """Call an OpenAI-compatible chat completions endpoint using stdlib only."""
    if not config.api_key:
        raise CandidateGenerationError("API key is empty")

    endpoint = config.base_url.rstrip("/") + "/chat/completions"
    body: dict[str, Any] = {
        "model": config.model,
        "messages": list(messages),
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
        "stream": False,
    }
    if config.json_output:
        body["response_format"] = {"type": "json_object"}

    request = urllib.request.Request(
        endpoint,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {config.api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=config.timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")
        raise CandidateGenerationError(f"LLM HTTP error {e.code}: {detail}") from e
    except urllib.error.URLError as e:
        raise CandidateGenerationError(f"LLM request failed: {e}") from e

    try:
        return str(payload["choices"][0]["message"]["content"])
    except (KeyError, IndexError, TypeError) as e:
        raise CandidateGenerationError("LLM response has no message content") from e


def cases_from_response(text: str) -> tuple[AuthoringCase, ...]:
    """Parse JSON returned by an LLM into authoring cases."""
    obj = _load_response_json(text)
    if isinstance(obj, dict):
        items = obj.get("candidates", obj.get("items", obj.get("examples")))
        if items is None:
            items = [obj]
    elif isinstance(obj, list):
        items = obj
    else:
        raise CandidateGenerationError("LLM response must be a JSON object or array")

    cases: list[AuthoringCase] = []
    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            raise CandidateGenerationError(f"candidate {index} is not an object")
        cases.append(_case_from_obj(item, index))
    return tuple(cases)


def filter_candidates(cases: Iterable[AuthoringCase]) -> AuthoringResult:
    return build_examples(tuple(cases))


def write_cases_jsonl(cases: Iterable[AuthoringCase], path: str | Path) -> None:
    with Path(path).open("w", encoding="utf-8") as f:
        for case in cases:
            f.write(
                json.dumps(
                    {
                        "id": case.example_id,
                        "input": case.input,
                        "target_jir": case.target_jir,
                        "metadata": dict(case.metadata),
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )


def write_report(result: AuthoringResult, path: str | Path) -> None:
    Path(path).write_text(
        json.dumps(result.to_jsonable(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _case_from_obj(obj: dict[str, Any], index: int) -> AuthoringCase:
    example_id = str(obj.get("id") or obj.get("example_id") or f"llm-{index:03d}")
    natural = str(obj.get("input") or obj.get("natural") or "")
    target_jir = str(obj.get("target_jir") or obj.get("jir") or "")
    if not natural:
        raise CandidateGenerationError(f"{example_id}: missing input/natural")
    if not target_jir:
        raise CandidateGenerationError(f"{example_id}: missing target_jir/jir")

    metadata = dict(obj.get("metadata", {}))
    metadata.setdefault("source", "llm")
    return AuthoringCase(example_id, natural, target_jir, metadata)


def _load_response_json(text: str) -> Any:
    cleaned = _strip_code_fence(text.strip())
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    match = re.search(r"(\{.*\}|\[.*\])", cleaned, flags=re.DOTALL)
    if match is None:
        raise CandidateGenerationError("LLM response does not contain JSON")
    try:
        return json.loads(match.group(1))
    except json.JSONDecodeError as e:
        raise CandidateGenerationError(f"invalid JSON in LLM response: {e}") from e


def _strip_code_fence(text: str) -> str:
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL)
    return match.group(1).strip() if match else text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate and filter KOTOWAKE v2 LLM authoring candidates"
    )
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--capability", default="mixed")
    parser.add_argument("--focus", default="")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=12000)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--no-json-output", action="store_true")
    parser.add_argument(
        "--response-file",
        help="Parse an existing LLM response instead of calling an API",
    )
    parser.add_argument("--print-prompt", action="store_true")
    parser.add_argument("--output", help="Write raw candidate JSONL")
    parser.add_argument("--accepted-output", help="Write accepted v2 examples JSONL")
    parser.add_argument("--report-output", help="Write authoring report JSON")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument("--fail-on-reject", action="store_true")
    args = parser.parse_args(argv)

    messages = build_candidate_prompt(
        count=args.count,
        capability=args.capability,
        focus=args.focus,
    )
    if args.print_prompt:
        print(json.dumps({"messages": list(messages)}, ensure_ascii=False, indent=2))
        return 0

    if args.response_file:
        response_text = Path(args.response_file).read_text(encoding="utf-8")
    else:
        config = OpenAICompatibleConfig(
            base_url=args.base_url,
            model=args.model,
            api_key=os.environ.get(args.api_key_env, ""),
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
            json_output=not args.no_json_output,
        )
        try:
            response_text = call_openai_compatible(config, messages)
        except CandidateGenerationError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2

    try:
        cases = cases_from_response(response_text)
    except CandidateGenerationError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    result = filter_candidates(cases)

    if args.output:
        write_cases_jsonl(cases, args.output)
    if args.accepted_output:
        dump_jsonl(result.examples, args.accepted_output)
    if args.report_output:
        write_report(result, args.report_output)

    summary = {
        **result.to_jsonable(),
        "model": args.model,
        "capability": args.capability,
    }
    if args.format == "json":
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(f"total: {summary['total']}")
        print(f"accepted: {summary['accepted']}")
        print(f"rejected: {summary['rejected']}")
        for report in result.reports:
            if report.ok:
                continue
            print()
            print(f"--- {report.example_id} ---")
            for error in report.errors:
                print(error)

    if args.fail_on_reject and not result.ok:
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
