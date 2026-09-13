"""Handwritten surface fixtures; no renderer, generator or world oracle."""

from copy import deepcopy
import ast
from pathlib import Path

import pytest

from kotowake.v3.research_data.surface_review import review_surface


def sample():
    return {
        "world": {
            "entities": [
                {"id": "p", "label": "甲", "name": "ハル"},
                {"id": "a", "label": "乙", "name": "アキ"},
                {"id": "b", "label": "丙", "name": "アキ"},
                {"id": "c", "label": "丁", "name": "ハル"},
                {"id": "d", "label": "戊", "name": "アキ"},
                {"id": "e", "label": "己", "name": "ハル"},
            ],
            "edges": [["p", "a"], ["p", "b"], ["a", "c"], ["b", "c"], ["c", "d"]],
            "name_domain": ["ハル", "アキ"],
        },
        "query": {"anchor": "p", "hops": 1, "focus": None},
        "text": "\n".join((
            "これは架空の個体についての完全な記録です。名前の値は『ハル』、『アキ』の二つです。所有関係は以下に挙げるものだけです。",
            "[出典:s1] 識別呼称『甲』の個体の名前は『ハル』です。",
            "[出典:s2] 識別呼称『乙』の個体の名前は『アキ』です。",
            "[出典:s3] 識別呼称『丙』の個体の名前は『アキ』です。",
            "[出典:s4] 識別呼称『丁』の個体の名前は『ハル』です。",
            "[出典:s5] 識別呼称『戊』の個体の名前は『アキ』です。",
            "[出典:s6] 識別呼称『己』の個体の名前は『ハル』です。",
            "[出典:r1] 識別呼称『甲』の個体が、識別呼称『乙』の個体を所有しています。",
            "[出典:r2] 識別呼称『甲』の個体が、識別呼称『丙』の個体を所有しています。",
            "[出典:r3] 識別呼称『乙』の個体が、識別呼称『丁』の個体を所有しています。",
            "[出典:r4] 識別呼称『丙』の個体が、識別呼称『丁』の個体を所有しています。",
            "[出典:r5] 識別呼称『丁』の個体が、識別呼称『戊』の個体を所有しています。",
            "起点は識別呼称『甲』の個体です。",
            "起点から所有関係を所有者から所有対象の向きにちょうど1回たどって到達する個体のうち、一つを指しています。0回の場合は起点そのものです。",
            "指している個体の名前は何ですか。記録だけでは名前が一つに定まらない場合は確認が必要です。",
        )),
    }


def test_same_answer_with_multiple_referents_and_no_gold_dependency():
    row = sample()
    row["gold"] = {"deliberately_wrong": True}
    row["proposal_refs"] = []
    before = deepcopy(row)
    assert review_surface(row) == ()
    assert row == before


@pytest.mark.parametrize("hops", (0, 1, 2, 3))
def test_exact_hops_including_zero_and_converging_paths(hops):
    row = sample()
    row["query"]["hops"] = hops
    row["text"] = row["text"].replace("ちょうど1回", f"ちょうど{hops}回")
    assert review_surface(row) == ()


def test_explicit_reachable_focus():
    row = sample()
    row["query"]["focus"] = "a"
    row["text"] = row["text"].replace("指している個体の名前は何ですか。", "ここで指す個体は識別呼称『乙』の個体に限定します。\n指している個体の名前は何ですか。")
    assert review_surface(row) == ()


def test_different_names_remain_a_valid_ambiguous_question():
    row = sample()
    row["world"]["entities"][2]["name"] = "ハル"
    row["text"] = row["text"].replace("識別呼称『丙』の個体の名前は『アキ』", "識別呼称『丙』の個体の名前は『ハル』")
    assert review_surface(row) == ()


def test_label_can_equal_a_name_without_equating_the_two():
    row = sample()
    row["world"]["entities"][1]["label"] = "ハル"
    row["text"] = row["text"].replace("識別呼称『乙』", "識別呼称『ハル』")
    assert review_surface(row) == ()


def test_fact_order_and_identical_source_replay_are_invariant():
    row = sample()
    lines = row["text"].splitlines()
    row["text"] = "\n".join([lines[0], *reversed(lines[1:12]), lines[1], *lines[12:]])
    assert review_surface(row) == ()


@pytest.mark.parametrize("old,new", (
    ("名前の値は『ハル』、『アキ』", "名前の値は『ハル』、『ミオ』"),
    ("完全な記録", "不完全な記録"),
    ("以下に挙げるものだけ", "以下にも例を挙げるもの"),
    ("識別呼称『乙』の個体の名前は『アキ』", "識別呼称『乙』の個体の名前は『ハル』"),
    ("識別呼称『甲』の個体が、識別呼称『乙』の個体を", "識別呼称『乙』の個体が、識別呼称『甲』の個体を"),
    ("所有しています。", "所有していません。"),
    ("起点は識別呼称『甲』", "起点は識別呼称『乙』"),
    ("ちょうど1回", "ちょうど2回"),
    ("所有者から所有対象", "所有対象から所有者"),
    ("0回の場合は起点そのもの", "0回の場合は所有対象"),
    ("名前が一つに定まらない", "個体が一つに定まらない"),
))
def test_meaning_changes_and_unrecognized_templates_fail_closed(old, new):
    row = sample()
    row["text"] = row["text"].replace(old, new, 1)
    assert review_surface(row)


@pytest.mark.parametrize("change", ("missing", "extra", "new_source", "source_conflict", "blank", "extra_focus"))
def test_missing_extra_and_invalid_replays_fail_closed(change):
    row = sample()
    lines = row["text"].splitlines()
    if change == "missing":
        del lines[1]
    elif change == "extra":
        lines.append("ただし、甲は乙を所有していません。")
    elif change == "new_source":
        lines.insert(2, lines[1].replace("出典:s1", "出典:new"))
    elif change == "source_conflict":
        lines.insert(2, lines[1].replace("名前は『ハル』", "名前は『アキ』"))
    elif change == "blank":
        lines.insert(2, "")
    else:
        lines.insert(-1, "ここで指す個体は識別呼称『乙』の個体に限定します。")
    row["text"] = "\n".join(lines)
    assert review_surface(row)


@pytest.mark.parametrize("change", ("label", "edge", "focus", "hops", "duplicate", "missing_focus"))
def test_malformed_or_mismatched_world_query_is_rejected(change):
    row = sample()
    if change == "label":
        row["world"]["entities"][0]["label"] = "不存在"
    elif change == "edge":
        row["world"]["edges"][0].reverse()
    elif change == "focus":
        row["query"]["focus"] = "e"
    elif change == "hops":
        row["query"]["hops"] = True
    elif change == "duplicate":
        row["world"]["entities"][1]["label"] = "甲"
    else:
        row["query"]["focus"] = "a"
    assert review_surface(row)


@pytest.mark.parametrize("row", (None, [], {}, {"text": 7}, {"text": "", "world": None}))
def test_bad_input_returns_issues_without_crashing(row):
    assert review_surface(row)


def test_imports_do_not_reuse_generation_or_oracle_logic():
    import kotowake.v3.research_data.surface_review as module
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    imports = [node for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))]
    assert all(isinstance(node, ast.Import) and all(alias.name == "re" for alias in node.names)
               or isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == "collections"
               for node in imports)
