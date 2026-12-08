import json
from hashlib import sha256
from pathlib import Path

import pytest

from kotowake.v3.r3i import runner


def test_split_loader_requests_only_train_and_dev_tune(monkeypatch, tmp_path):
    calls = []

    def fake_load(directory, *, manifest_sha256, split, purpose):
        calls.append((split, purpose, manifest_sha256))
        if split == "train":
            rows = []
            for family in range(40):
                rows.extend({"family_id": f"tr-{family}", "text": "x"} for _ in range(12))
            return rows[:480]
        rows = []
        for family in range(8):
            rows.extend({"family_id": f"tu-{family}", "text": "x"} for _ in range(12))
        return rows

    monkeypatch.setattr(runner, "load_split", fake_load)
    train_rows, tune_rows = runner._load_development_rows(tmp_path)
    assert len(train_rows) == 480 and len(tune_rows) == 96
    assert calls == [
        ("train", "training", runner.MANIFEST_SHA256),
        ("dev_tune", "calibration", runner.MANIFEST_SHA256),
    ]


def test_checkpoint_barrier_fails_closed_before_any_prediction():
    records = [
        {"seed": seed, "arm": arm.value, "checkpoint_sha256": f"{seed}{index}".ljust(64, "a"),
         "stop": "max_updates"}
        for seed in runner.SPEC["training_seeds"]
        for index, arm in enumerate(runner.ARMS)
    ]
    with pytest.raises(RuntimeError, match="barrier"):
        runner._checkpoint_barrier(records[:-1])
    with pytest.raises(RuntimeError, match="incomplete"):
        runner._checkpoint_barrier([*records[:-1], {**records[-1], "stop": "cuda_oom"}])


def test_split_family_metadata_audit_is_postprediction_and_fails_on_overlap():
    train = [{"row_id": f"tr-{family}-{index}", "root_id": f"root-tr-{family}",
              "family_id": f"fam-tr-{family}", "text": f"train {family} {index}"}
             for family in range(40) for index in range(12)]
    # Pad dev_tune metadata to the sealed eight-family / twelve-row contract.
    tune = [{"row_id": f"tu-{family}-{index}", "root_id": f"root-tu-{family}",
             "family_id": f"fam-tu-{family}", "text": f"tune {family} {index}"}
            for family in range(8) for index in range(12)]
    audit = runner._postprediction_split_audit(train, tune)
    assert audit["family_id_overlap_count"] == 0
    overlapping = [dict(row, family_id="fam-tr-0") if row["family_id"] == "fam-tu-0" else row
                   for row in tune]
    with pytest.raises(ValueError, match="family_id"):
        runner._postprediction_split_audit(train, overlapping)


def test_run_identity_refuses_existing_path_before_loading_data(monkeypatch, tmp_path):
    output = tmp_path / "existing"
    output.mkdir()
    marker = output / "keep.txt"
    marker.write_text("preserve")

    def forbidden(*args, **kwargs):
        raise AssertionError("existing run must be rejected before data access")

    monkeypatch.setattr(runner, "_load_development_rows", forbidden)
    with pytest.raises(FileExistsError, match="do not resume"):
        runner.run(tmp_path, output)
    assert marker.read_text() == "preserve"


def test_resource_contract_is_explicit_and_fixed():
    assert runner.LIMITS == {
        "wall_seconds_per_job": 1800,
        "aggregate_training_seconds": 21600,
        "peak_rss_bytes": 8 * 1024**3,
        "peak_vram_reserved_bytes": 8 * 1024**3,
        "wall_seconds_per_input": 30,
        "aggregate_inference_seconds": 1800,
        "total_wall_seconds": 28800,
    }


@pytest.mark.parametrize("reason", [
    "per_input_wall_limit", "vram_limit", "cuda_oom", "nonfinite_model_head",
])
def test_prediction_stops_and_persists_partial_partition_on_incomplete_row(
        monkeypatch, tmp_path, reason):
    calls = []

    class SlowPredictor:
        def __init__(self, model, arm):
            pass

        def __call__(self, text):
            calls.append(text)
            return {"complete": False, "reason": reason,
                    "seconds": 30.1, "arm": runner.Arm.RAW_FIRST_SEEN.value}

    monkeypatch.setattr(runner, "TextPredictor", SlowPredictor)
    rows = [{"row_id": f"row-{index}", "text": f"text-{index}"} for index in range(3)]
    out = tmp_path / "seed-0" / "raw-first-seen"

    with pytest.raises(runner.BoundedRunStop, match=reason):
        runner._predict_partition(
            None, rows, runner.Arm.RAW_FIRST_SEEN, out, "train",
            inference_started=runner.time.monotonic(),
            total_started=runner.time.monotonic(),
        )

    saved = json.loads((out / "predictions-train.json").read_text(encoding="utf-8"))
    assert calls == ["text-0"]
    assert saved["row_ids"] == ["row-0"]
    assert saved["saved_row_count"] == 1
    assert saved["expected_row_count"] == 3
    assert saved["partition_complete"] is False
    assert saved["stop_reason"].endswith(reason)


def test_aggregate_inference_limit_persists_partial_partition(monkeypatch, tmp_path):
    calls = []

    class CompletePredictor:
        def __init__(self, model, arm):
            pass

        def __call__(self, text):
            calls.append(text)
            return {"complete": True, "labels": [], "names": [], "heads": {},
                    "seconds": 0.01, "arm": runner.Arm.RAW_FIRST_SEEN.value}

    monkeypatch.setattr(runner, "TextPredictor", CompletePredictor)
    monkeypatch.setattr(runner, "execute_heads",
                        lambda *args: {"world": {}, "focus": None, "candidates": []})
    monkeypatch.setitem(runner.LIMITS, "aggregate_inference_seconds", 0)
    rows = [{"row_id": f"row-{index}", "text": f"text-{index}"} for index in range(3)]
    out = tmp_path / "seed-0" / "raw-first-seen"

    with pytest.raises(runner.BoundedRunStop, match="aggregate inference"):
        runner._predict_partition(
            None, rows, runner.Arm.RAW_FIRST_SEEN, out, "train",
            inference_started=runner.time.monotonic(),
            total_started=runner.time.monotonic(),
        )

    saved = json.loads((out / "predictions-train.json").read_text(encoding="utf-8"))
    assert calls == ["text-0"]
    assert saved["saved_row_count"] == 1
    assert saved["partition_complete"] is False
    assert saved["stop_reason"] == "aggregate inference wall-clock limit"


def test_total_deadline_persists_partial_partition(monkeypatch, tmp_path):
    calls = []
    deadline_checks = iter((None, runner.BoundedRunStop("total wall-clock limit")))

    class CompletePredictor:
        def __init__(self, model, arm):
            pass

        def __call__(self, text):
            calls.append(text)
            return {"complete": True, "labels": [], "names": [], "heads": {},
                    "seconds": 0.01, "arm": runner.Arm.RAW_FIRST_SEEN.value}

    def check_deadline(_started):
        result = next(deadline_checks)
        if result is not None:
            raise result

    monkeypatch.setattr(runner, "TextPredictor", CompletePredictor)
    monkeypatch.setattr(runner, "execute_heads",
                        lambda *args: {"world": {}, "focus": None, "candidates": []})
    monkeypatch.setattr(runner, "_check_total_deadline", check_deadline)
    rows = [{"row_id": f"row-{index}", "text": f"text-{index}"} for index in range(3)]
    out = tmp_path / "seed-0" / "raw-first-seen"

    with pytest.raises(runner.BoundedRunStop, match="total wall-clock"):
        runner._predict_partition(
            None, rows, runner.Arm.RAW_FIRST_SEEN, out, "train",
            inference_started=runner.time.monotonic(),
            total_started=runner.time.monotonic(),
        )

    saved = json.loads((out / "predictions-train.json").read_text(encoding="utf-8"))
    assert calls == ["text-0"]
    assert saved["saved_row_count"] == 1
    assert saved["stop_reason"] == "total wall-clock limit"


def test_scoring_rss_guard_stops_before_or_after_scoring(monkeypatch):
    calls = []
    monkeypatch.setattr(runner, "_peak_rss_bytes",
                        lambda: runner.LIMITS["peak_rss_bytes"] + 1)
    with pytest.raises(runner.BoundedRunStop, match="host RSS"):
        runner._score_with_rss_guard(lambda: calls.append("scored"))
    assert calls == []

    values = iter((0, runner.LIMITS["peak_rss_bytes"] + 1))
    monkeypatch.setattr(runner, "_peak_rss_bytes", lambda: next(values))
    with pytest.raises(runner.BoundedRunStop, match="host RSS"):
        runner._score_with_rss_guard(lambda: calls.append("scored"))
    assert calls == ["scored"]


def test_run_persists_nonresumable_failure_after_output_is_opened(monkeypatch, tmp_path):
    directory = tmp_path / "data/v3/r2/v2"
    directory.mkdir(parents=True)
    split_bytes = {}
    for split in ("train", "dev_tune"):
        payload = f"{split}-fixture\n".encode("utf-8")
        (directory / f"{split}.jsonl").write_bytes(payload)
        split_bytes[split] = {"sha256": sha256(payload).hexdigest(), "bytes": len(payload)}
    manifest = json.dumps({"splits": split_bytes}, sort_keys=True).encode("utf-8")
    (directory / "manifest.json").write_bytes(manifest)
    monkeypatch.setattr(runner, "MANIFEST_SHA256", sha256(manifest).hexdigest())
    monkeypatch.setattr(runner, "_load_development_rows", lambda _root: ([], []))
    monkeypatch.setattr(runner.torch.cuda, "is_available", lambda: True)

    def fail_source_manifest(_root):
        raise RuntimeError("injected after output open")

    monkeypatch.setattr(runner, "_source_manifest", fail_source_manifest)
    output = tmp_path / "data/v3/r3i/run-1"
    with pytest.raises(RuntimeError, match="injected after output open"):
        runner.run(tmp_path, output)

    failure = json.loads((output / "failure.json").read_text(encoding="utf-8"))
    assert failure["run_is_not_resumable"] is True
    assert failure["error"] == "injected after output open"


def test_prediction_partition_records_the_dev_tune_arm_and_split(monkeypatch, tmp_path):
    """The dev_tune partition must receive the arm, not a path, as its arm."""
    class CompletePredictor:
        def __init__(self, model, arm):
            self.arm = arm

        def __call__(self, text):
            return {"complete": True, "labels": [], "names": [], "heads": {},
                    "seconds": 0.01, "arm": self.arm.value}

    monkeypatch.setattr(runner, "TextPredictor", CompletePredictor)
    monkeypatch.setattr(runner, "execute_heads",
                        lambda *args: {"world": {}, "focus": None, "candidates": []})
    rows = [{"row_id": f"row-{index}", "text": f"text-{index}"} for index in range(2)]
    out = tmp_path / "seed-0" / "opaque"

    raw, decoded = runner._predict_partition(
        None, rows, runner.Arm.OPAQUE_LENGTH_PRESERVING, out, "dev_tune",
        inference_started=runner.time.monotonic(),
        total_started=runner.time.monotonic(),
    )

    assert len(raw) == len(decoded) == 2
    saved = json.loads((out / "predictions-dev_tune.json").read_text(encoding="utf-8"))
    assert saved["split"] == "dev_tune"
    assert saved["arm"] == runner.Arm.OPAQUE_LENGTH_PRESERVING.value
    assert saved["partition_complete"] is True
    assert saved["saved_row_count"] == saved["expected_row_count"] == 2


def test_every_internal_call_site_binds_its_callee_signature():
    """Guard the failure class that left R3-F run-1 unmeasured mid-run.

    A one-shot run cannot be restarted, so an argument-order or arity mistake on
    a path that only executes late (for example the dev_tune partition, reached
    after all twelve training jobs) must fail here instead of during the run.
    """
    import ast
    import importlib
    import importlib.util
    import inspect

    from kotowake.v3.r3i import diagnostics, input as arm_input

    modules = (runner, arm_input, diagnostics)
    names = {module.__name__ for module in modules}
    problems = []
    for module in modules:
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
                continue
            callee = getattr(module, node.func.id, None)
            if (not inspect.isfunction(callee)
                    or getattr(callee, "__module__", None) not in names):
                continue
            if any(isinstance(argument, ast.Starred) for argument in node.args):
                continue
            if any(keyword.arg is None for keyword in node.keywords):
                continue
            positional = [inspect.Parameter.empty] * len(node.args)
            keywords = {keyword.arg: inspect.Parameter.empty
                        for keyword in node.keywords}
            signature = inspect.signature(callee)
            try:
                signature.bind(*positional, **keywords)
            except TypeError as exc:
                problems.append(f"{module.__name__}:{node.lineno} "
                                f"{node.func.id}(...): {exc}")
        # Every imported module/name in the run path must resolve, so a missing
        # helper module cannot surface only once the run reaches it.
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            package = module.__name__.rsplit(".", 1)[0]
            target = importlib.util.resolve_name(
                "." * node.level + (node.module or ""), package)
            resolved = importlib.import_module(target)
            for alias in node.names:
                if not hasattr(resolved, alias.name):
                    importlib.import_module(f"{target}.{alias.name}")
    assert problems == []
