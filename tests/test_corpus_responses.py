"""P4-090A: 構造化応答パースと legacy 行分割のテスト。"""

import json

from kotowake.v2.corpus.responses import (
    parse_legacy_bundle,
    parse_structured_response,
)

ORIGINAL = "佐藤が報告書を提出した。"


def _texts(parsed) -> list[str]:
    return [c.text for c in parsed.candidates]


class TestStructuredResponse:
    def test_object_with_paraphrases_key(self):
        raw = json.dumps({"paraphrases": ["言い換えA。", "言い換えB。"]}, ensure_ascii=False)
        parsed = parse_structured_response(raw, original=ORIGINAL)
        assert parsed.ok
        assert _texts(parsed) == ["言い換えA。", "言い換えB。"]

    def test_bare_list(self):
        raw = json.dumps(["言い換えA。", "言い換えB。"], ensure_ascii=False)
        assert _texts(parse_structured_response(raw, original=ORIGINAL)) == [
            "言い換えA。",
            "言い換えB。",
        ]

    def test_markdown_fenced(self):
        raw = '```json\n{"paraphrases": ["言い換えA。"]}\n```'
        assert _texts(parse_structured_response(raw, original=ORIGINAL)) == ["言い換えA。"]

    def test_object_items(self):
        raw = json.dumps({"paraphrases": [{"paraphrase": "言い換えA。"}]}, ensure_ascii=False)
        assert _texts(parse_structured_response(raw, original=ORIGINAL)) == ["言い換えA。"]

    def test_candidate_index_is_sequential(self):
        raw = json.dumps(["A。", "B。", "C。"], ensure_ascii=False)
        parsed = parse_structured_response(raw, original=ORIGINAL)
        assert [c.index for c in parsed.candidates] == [0, 1, 2]

    def test_k_counts_candidates_not_bundles(self):
        # 1応答から6候補。k は候補の個数として数えられなければならない。
        raw = json.dumps([f"言い換え{i}。" for i in range(6)], ensure_ascii=False)
        assert len(parse_structured_response(raw, original=ORIGINAL).candidates) == 6


class TestStructuredResponseFailsClosed:
    def test_malformed_json_produces_no_candidates(self):
        parsed = parse_structured_response("これはJSONではない", original=ORIGINAL)
        assert parsed.malformed
        assert parsed.candidates == ()
        assert parsed.error

    def test_missing_candidate_list(self):
        parsed = parse_structured_response('{"verdict": "ACCEPT"}', original=ORIGINAL)
        assert parsed.malformed
        assert parsed.candidates == ()

    def test_scalar_payload(self):
        parsed = parse_structured_response("42", original=ORIGINAL)
        assert parsed.malformed

    def test_non_string_item_is_dropped_not_accepted(self):
        raw = json.dumps({"paraphrases": ["良い候補。", 42]}, ensure_ascii=False)
        parsed = parse_structured_response(raw, original=ORIGINAL)
        assert _texts(parsed) == ["良い候補。"]
        assert parsed.dropped


class TestCandidateFiltering:
    def test_drops_empty(self):
        raw = json.dumps(["", "   ", "有効。"], ensure_ascii=False)
        assert _texts(parse_structured_response(raw, original=ORIGINAL)) == ["有効。"]

    def test_drops_exact_copy_of_original(self):
        raw = json.dumps([ORIGINAL, "言い換え。"], ensure_ascii=False)
        parsed = parse_structured_response(raw, original=ORIGINAL)
        assert _texts(parsed) == ["言い換え。"]
        assert ("equals_original" in reason for _, reason in parsed.dropped)

    def test_drops_copy_after_normalization(self):
        raw = json.dumps(["佐藤が報告書を提出した。 ", "言い換え。"], ensure_ascii=False)
        assert _texts(parse_structured_response(raw, original=ORIGINAL)) == ["言い換え。"]

    def test_deduplicates_after_normalization(self):
        raw = json.dumps(["言い換え。", "言い換え。 ", "　言い換え。"], ensure_ascii=False)
        assert _texts(parse_structured_response(raw, original=ORIGINAL)) == ["言い換え。"]

    def test_multiline_candidate_is_dropped_not_split(self):
        # 新スキーマでは CR/LF を含む候補は不正。分割して救済しない。
        raw = json.dumps(["一行目。\n二行目。", "単一行。"], ensure_ascii=False)
        parsed = parse_structured_response(raw, original=ORIGINAL)
        assert _texts(parsed) == ["単一行。"]
        assert any(reason == "contains_newline" for _, reason in parsed.dropped)


class TestLegacyBundle:
    def test_six_line_bundle_becomes_six_candidates(self):
        bundle = "\n".join(f"言い換え{i}。" for i in range(6))
        parsed = parse_legacy_bundle(bundle, original=ORIGINAL)
        assert len(parsed.candidates) == 6

    def test_blank_lines_ignored(self):
        parsed = parse_legacy_bundle("A。\n\n\nB。\n", original=ORIGINAL)
        assert _texts(parsed) == ["A。", "B。"]

    def test_crlf_handled(self):
        parsed = parse_legacy_bundle("A。\r\nB。", original=ORIGINAL)
        assert _texts(parsed) == ["A。", "B。"]

    def test_drops_original_and_duplicates(self):
        parsed = parse_legacy_bundle(f"{ORIGINAL}\nA。\nA。", original=ORIGINAL)
        assert _texts(parsed) == ["A。"]

    def test_does_not_rewrite_line_content(self):
        parsed = parse_legacy_bundle("1. 言い換え。", original=ORIGINAL)
        assert _texts(parsed) == ["1. 言い換え。"]
