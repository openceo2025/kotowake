"""Prepare a cross-model run from an H1-B run, and judge it against the same-model result."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import shutil

from ..h1b import runner as h1b
from ..research_data.seal import write_new


CONTRACT = "h1c-cross-model-check.1"
REUSED = ("direct", "reasoned", "hybrid_sentence")
MIN_CAUGHT = 8
MAX_WRONG = 1
MIN_IDEAL = 194


def _sha(path: Path) -> str:
    return sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def prepare_cross(root: Path, output: Path, source: Path, source_model: str, target: str) -> dict:
    """New run directory: H1-B's questions and V1 replies, and V2 requests identical to H1-B's.

    ``target`` names the response directory that will hold the reused replies and
    the new model's V2 replies. Nothing in ``source`` is changed.
    """
    root, output, source = Path(root).resolve(), Path(output).resolve(), Path(source).resolve()
    settings = json.loads((source / "settings.json").read_text(encoding="utf-8"))
    if settings.get("set") != "eval" or settings.get("view2_version") != "c":
        raise ValueError("the source must be an H1-B evaluation run with V2 version c")
    output.mkdir(parents=True, exist_ok=False)
    copied = {}
    for name in ["questions.jsonl", "gold.jsonl"] + [f"requests-view2-{s}.jsonl" for s in settings["surfaces"]]:
        shutil.copyfile(source / name, output / name)
        copied[name] = _sha(source / name)
    questions = h1b._read(output / "questions.jsonl")
    for surface in settings["surfaces"]:
        regenerated = b"".join(h1b._line(line) for q in questions if q["surface"] == surface
                               for line in h1b.v2_requests(q, "c"))
        if regenerated != (output / f"requests-view2-{surface}.jsonl").read_bytes():
            raise ValueError("V2 requests differ from the source run")
    (output / "responses" / target).mkdir(parents=True)
    for condition in REUSED:
        for surface in settings["surfaces"]:
            name = f"{condition}-{surface}.jsonl"
            shutil.copyfile(source / "responses" / source_model / name, output / "responses" / target / name)
            copied[f"responses/{source_model}/{name}"] = _sha(source / "responses" / source_model / name)
    new = {"contract": CONTRACT, "set": "cross", "surfaces": settings["surfaces"], "view2_version": "c",
           "seed": settings["seed"], "worlds": settings["worlds"], "names": settings["names"],
           "source": str(source.relative_to(root)) if source.is_relative_to(root) else str(source),
           "source_settings_sha256": _sha(source / "settings.json"), "v1_model": source_model,
           "response_directory": target, "copied_sha256": copied, "r2_splits_read": []}
    write_new(output / "settings.json",
              (json.dumps(new, ensure_ascii=False, sort_keys=True, indent=1) + "\n").encode("utf-8"))
    return new


def judge(cross: dict, same: dict) -> dict:
    """The rule fixed in the plan (§3). ``cross`` and ``same`` are model entries of H1-B results."""
    owns = cross["lines"]["S1:owns"]
    misread = owns["lines"] - owns["v1_right"]
    caught = owns["caught"]
    checked = cross["checked"]
    facts = {"s1_ownership_misread": misread, "caught": caught, "same_model_caught": same["lines"]["S1:owns"]["caught"],
             "checked_wrong": checked["wrong"], "checked_ideal": checked["ideal"],
             "same_model_checked": {"ideal": same["checked"]["ideal"], "wrong": same["checked"]["wrong"]}}
    passed = caught >= MIN_CAUGHT and checked["wrong"] <= MAX_WRONG and checked["ideal"] >= MIN_IDEAL
    return {"decision": "CONTINUE" if passed else "REVISIT", **facts}


__all__ = ["CONTRACT", "judge", "prepare_cross"]
