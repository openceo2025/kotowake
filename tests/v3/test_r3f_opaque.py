import json
from hashlib import sha256

import pytest

from kotowake.v3.r3f.auth import payload, verify_run_review
from kotowake.v3.r3f.data import _interventions, _row
from kotowake.v3.r3f.input import CANDIDATE_KEYS, encode, gold_key, rename_quotes, restore
from kotowake.v3.r3e.data import corpus


def test_occurrence_order_does_not_follow_unicode_sort_and_gold_roundtrips():
    text = "『zeta』が『ア』を所有しています。"
    raw = encode(text)
    opaque = encode(text, opaque=True)

    assert [quote.value for quote in raw.quotes] == ["zeta", "ア"]
    assert [quote.value for quote in opaque.quotes] == ["zeta", "ア"]
    assert CANDIDATE_KEYS == (("Name", 0, 1), ("Name", 1, 0),
                              ("Owns", 0, 1), ("Owns", 1, 0))
    key = gold_key(["Owns", "zeta", "ア"], raw)
    assert key == ("Owns", 0, 1)
    assert key == gold_key(["Owns", "zeta", "ア"], opaque)
    assert restore(key, opaque) == ("Owns", "zeta", "ア")
    assert opaque.model_text == "『_』が『_』を所有しています。"
    assert raw.quote_masks[0] != raw.quote_masks[1]
    assert opaque.quote_masks[0] != opaque.quote_masks[1]


def test_unicode_quotes_spans_are_byte_exact_and_exclude_delimiters():
    text = "外の_文字『犬』と『猫』"
    encoded = encode(text, opaque=True)
    assert encoded.model_text == "外の_文字『_』と『_』"
    assert len(encoded.tokens) == len(encoded.whole_mask)
    assert len(encoded.quote_masks) == 2
    for quote, mask in zip(encoded.quotes, encoded.quote_masks):
        assert sum(mask) == 1
        assert mask[0] is False and mask[-1] is False
        assert quote.byte_end - quote.byte_start == len(quote.value.encode("utf-8"))
        assert quote.token_end - quote.token_start == 1
    assert encoded.tokens[0] == 257 and encoded.tokens[-1] == 258
    assert not any(encoded.quote_masks[0][i] for i, token in enumerate(encoded.tokens) if token in (257, 258))


@pytest.mark.parametrize("length", [1, 2, 4, 8])
@pytest.mark.parametrize("reverse", [False, True])
def test_renaming_changes_only_quote_interiors_and_preserves_occurrence_gold(length, reverse):
    text = "識別呼称『z』の個体が、識別呼称『a』の個体を所有しています。外のaとzは残す。"
    before = encode(text)
    key = gold_key(["Owns", "z", "a"], before)
    replacements = (("オ" * length, "ア" * length) if reverse
                    else ("ア" * length, "オ" * length))
    renamed = rename_quotes(text, replacements)
    after = encode(renamed, opaque=True)
    assert [quote.value for quote in after.quotes] == list(replacements)
    assert gold_key(["Owns", replacements[0], replacements[1]], after) == key
    assert restore(key, after) == ("Owns", replacements[0], replacements[1])
    assert encode(renamed, opaque=True).model_text == encode(text, opaque=True).model_text
    assert renamed.endswith("外のaとzは残す。")


def test_original_underscore_is_a_value_not_a_merged_occurrence():
    encoded = encode("『_』は『x』の名前です。", opaque=True)
    assert len(encoded.quotes) == 2
    assert [quote.value for quote in encoded.quotes] == ["_", "x"]
    assert encoded.model_text == "『_』は『_』の名前です。"
    assert gold_key(["Name", "x", "_"], encoded) == ("Name", 1, 0)


@pytest.mark.parametrize("text", [
    "『a』と『a』", "『a』と『b』\n", "『a『b』と『c』", "aとbだけ",
    "『』と『b』", "『a』と『b』と『c』",
])
def test_malformed_quote_inputs_fail_closed(text):
    with pytest.raises(ValueError):
        encode(text)


def test_original_byte_limit_is_checked_before_masking():
    text = "x" * 2040 + "『a』と『b』"
    with pytest.raises(ValueError, match="2048"):
        encode(text, opaque=True)


def test_input_roles_match_the_r3e_gold_and_are_not_candidate_index_order():
    rows = corpus("train")
    index_differences = 0
    for row in rows:
        encoded = encode(row["text"])
        key = gold_key(row["gold"], encoded)
        assert key in CANDIDATE_KEYS
        index_differences += CANDIDATE_KEYS.index(key) != row["gold_index"]
        assert gold_key(row["gold"], encode(row["text"], opaque=True)) == key
    assert index_differences > 0


def test_intervention_generator_has_fixed_count_skeletons_and_gold_transport():
    rows = [_row(row) for row in corpus("dev_tune")]
    variants = _interventions(rows)
    assert len(variants) == 1792
    assert len({row["text"] for row in variants}) == 32
    assert len({encode(row["text"], opaque=True).model_text for row in variants}) == 4
    assert {row["split"] for row in variants} == {"dev_tune"}
    assert all(row["gold_index"] == CANDIDATE_KEYS.index(tuple(row["gold_key"])) for row in variants)
    assert all(row["source_row_id"] in {source["row_id"] for source in rows} for row in variants)


def test_review_attestation_requires_exact_source_and_manifest(tmp_path, monkeypatch):
    import kotowake.v3.r3f.auth as auth

    monkeypatch.setattr(auth, "source_fingerprints", lambda root: {"source.py": "abc"})
    base = tmp_path / "data/v3/r3f"
    base.mkdir(parents=True)
    review = {
        "status": "APPROVED_TO_RUN",
        "reviewer": "independent-review",
        "review_method": "separate-session-source-review",
        "source": {"source.py": "abc"},
        "corpus_manifest_sha256": "1" * 64,
        "r2_manifest_sha256": auth.R2_MANIFEST_SHA256,
    }
    (base / "review.json").write_bytes(payload(review))
    assert verify_run_review(tmp_path, "1" * 64) == review
    with pytest.raises(ValueError, match="review"):
        verify_run_review(tmp_path, "2" * 64)


def test_artifact_hash_helper_detects_tampering(tmp_path):
    path = tmp_path / "pinned.bin"
    path.write_bytes(b"original")
    expected = sha256(path.read_bytes()).hexdigest()
    from kotowake.v3.r3f.auth import file_sha
    assert file_sha(path) == expected
    path.write_bytes(b"changed")
    assert file_sha(path) != expected


def test_paired_scoring_ignores_tied_rows_and_reports_them(tmp_path):
    from kotowake.v3.r3f.run import _paired

    rows = [{"row_id": "a", "gold_key": ["Name", 0, 1]},
            {"row_id": "b", "gold_key": ["Owns", 1, 0]},
            {"row_id": "c", "gold_key": ["Name", 1, 0]}]
    raw = [
        {"row_id": "a", "unique_top1": True, "prediction_key": ["Name", 1, 0]},
        {"row_id": "b", "unique_top1": False, "prediction_key": ["Name", 0, 1]},
        {"row_id": "c", "unique_top1": False, "prediction_key": ["Name", 0, 1]},
    ]
    opaque = [
        {"row_id": "a", "unique_top1": True, "prediction_key": ["Name", 0, 1]},
        {"row_id": "b", "unique_top1": True, "prediction_key": ["Owns", 1, 0]},
        {"row_id": "c", "unique_top1": False, "prediction_key": ["Name", 1, 0]},
    ]
    left, right = tmp_path / "raw.json", tmp_path / "opaque.json"
    left.write_bytes(payload(raw))
    right.write_bytes(payload(opaque))
    result = _paired(left, right, rows)
    assert result == {"paired_unique_count": 1, "fix": 1, "break": 0,
                      "both_correct": 0, "both_wrong": 0,
                      "raw_tie_only": 1, "opaque_tie_only": 0, "both_tie": 1}


def test_missing_checkpoints_block_the_complete_evaluation_checkpoint_set(tmp_path):
    from kotowake.v3.r3f.run import SEEDS, _require_checkpoint_set

    output = tmp_path / "run-1"
    for arm in ("raw", "opaque"):
        for seed in SEEDS:
            folder = output / arm / f"seed-{seed}"
            folder.mkdir(parents=True)
            if (arm, seed) != ("opaque", SEEDS[-1]):
                (folder / "checkpoint.pt").write_bytes(f"{arm}-{seed}".encode())
    with pytest.raises(ValueError, match="missing checkpoint"):
        _require_checkpoint_set(output)

    final = output / "opaque" / f"seed-{SEEDS[-1]}" / "checkpoint.pt"
    final.write_bytes(b"last-checkpoint")
    digests = _require_checkpoint_set(output)
    assert set(digests) == {"raw", "opaque"}
    assert all(len(digests[arm]) == len(SEEDS) for arm in digests)


def test_run_authentication_failure_precedes_any_torch_import(tmp_path, monkeypatch):
    import builtins

    import kotowake.v3.r3f.run as experiment

    imported = []
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "torch" or name.startswith("torch."):
            imported.append(name)
            raise AssertionError("torch import occurred before authentication")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)

    def reject_auth(_root):
        raise ValueError("deliberate authentication failure")

    monkeypatch.setattr(experiment, "authenticate_inputs", reject_auth)
    with pytest.raises(ValueError, match="authentication failure"):
        experiment.run(tmp_path)
    assert imported == []
    assert not (tmp_path / "data/v3/r3f/run-1").exists()


def test_self_consistent_fake_corpus_without_pinned_review_is_rejected_before_torch(tmp_path, monkeypatch):
    import builtins

    import kotowake.v3.r3f.auth as auth
    import kotowake.v3.r3f.run as experiment

    corpus_dir = tmp_path / "data/v3/r3f/corpus-1"
    corpus_dir.mkdir(parents=True)
    artifact = payload([{"text": "synthetic"}])
    (corpus_dir / "train.json").write_bytes(artifact)
    manifest = {
        "contract": "r3f-opaque-identifiers.2",
        "files": {"train.json": {"sha256": sha256(artifact).hexdigest(), "bytes": len(artifact)}},
    }
    (corpus_dir / "manifest.json").write_bytes(payload(manifest))
    monkeypatch.setattr(experiment, "authenticate_inputs", lambda _root: {"fixture": True})
    monkeypatch.setattr(experiment, "source_fingerprints", lambda _root, **_kwargs: {"code.py": "pinned"})

    imported = []
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "torch" or name.startswith("torch."):
            imported.append(name)
            raise AssertionError("torch import occurred before corpus review")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    with pytest.raises(FileNotFoundError):
        experiment.run(tmp_path)
    assert imported == []
    assert not (tmp_path / "data/v3/r3f/run-1").exists()


def test_old_pinned_checkpoint_is_rejected_before_any_torch_import(tmp_path, monkeypatch):
    import builtins

    import kotowake.v3.r3f.auth as auth
    import kotowake.v3.r3f.run as experiment

    checkpoint = tmp_path / "data/v3/r3e/run-1/seed-0/checkpoint.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"old-checkpoint")
    monkeypatch.setattr(auth, "E_HASHES", {
        "run-1/seed-0/checkpoint.pt": sha256(b"new-pinned-checkpoint").hexdigest(),
    })

    imported = []
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "torch" or name.startswith("torch."):
            imported.append(name)
            raise AssertionError("torch import occurred before checkpoint authentication")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        experiment.run(tmp_path)
    assert imported == []
    assert not (tmp_path / "data/v3/r3f/run-1").exists()


def test_mutated_pinned_source_is_rejected_before_any_torch_import(tmp_path, monkeypatch):
    import builtins

    import kotowake.v3.r3f.auth as auth
    import kotowake.v3.r3f.run as experiment

    source = tmp_path / "src/mutated.py"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"after-mutation")
    settings = {
        "contract": "r3e-local-facts.1",
        "torch": "2.7.1+cu118",
        "source": {"src/mutated.py": sha256(b"before-mutation").hexdigest()},
    }
    settings_bytes = payload(settings)
    settings_path = tmp_path / "data/v3/r3e/run-1/settings.json"
    settings_path.parent.mkdir(parents=True)
    settings_path.write_bytes(settings_bytes)
    monkeypatch.setattr(auth, "E_HASHES", {
        "run-1/settings.json": sha256(settings_bytes).hexdigest(),
    })

    imported = []
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "torch" or name.startswith("torch."):
            imported.append(name)
            raise AssertionError("torch import occurred before source authentication")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    with pytest.raises(ValueError, match="source fingerprint mismatch"):
        experiment.run(tmp_path)
    assert imported == []
    assert not (tmp_path / "data/v3/r3f/run-1").exists()


def test_existing_run_is_refused_before_authentication(tmp_path, monkeypatch):
    import kotowake.v3.r3f.run as experiment

    output = tmp_path / "data/v3/r3f/run-1"
    output.mkdir(parents=True)
    (output / "user-file.txt").write_text("preserve", encoding="utf-8")
    monkeypatch.setattr(experiment, "authenticate_inputs",
                        lambda _root: pytest.fail("authentication should not run"))
    with pytest.raises(ValueError, match="already exists"):
        experiment.run(tmp_path)
    assert (output / "user-file.txt").read_text(encoding="utf-8") == "preserve"


def test_document_helpers_import_the_authenticated_r3e_world_implementation(tmp_path, monkeypatch):
    import kotowake.v3.r3f.run as experiment

    def fake_records(_model, rows, *, arm, torch, start):
        assert arm == "raw"
        assert torch is None
        assert start == 0.0
        return [{"row_id": row["row_id"], "fact": ["Name", "A", "B"],
                 "unique_top1": True} for row in rows]

    monkeypatch.setattr(experiment, "_records", fake_records)
    fact_text = "識別呼称『A』の個体の名前は『B』です。"
    source = "s" + sha256(fact_text.encode()).hexdigest()[:12]
    doc = {
        "row_id": "document-1",
        "text": f"[出典:{source}] {fact_text}",
    }
    prediction = experiment._reconstruct(None, doc, arm="raw", torch=None, start=0.0)
    assert prediction["world"]["names"] == [["A", "B"]]
    assert prediction["world"]["sources"][source] == ["Name", "A", "B"]

    gold_world = {
        "entities": [{"id": "e1", "label": "A", "name": "B"}],
        "edges": [],
    }
    path = tmp_path / "world-predictions.json"
    path.write_bytes(payload([prediction]))
    result = experiment._score_worlds(path, [{"row_id": "document-1", "gold_world": gold_world}])
    assert result["document_exact"] == 1
    assert result["fact_ties"] == 0


def test_v3_review_binds_source_manifest_contract_and_distinct_paths(tmp_path, monkeypatch):
    import kotowake.v3.r3f.auth as auth

    source = {"code.py": "v3-pinned"}
    monkeypatch.setattr(auth, "source_fingerprints_v3", lambda root: source)
    base = tmp_path / "data/v3/r3f"
    base.mkdir(parents=True)
    review = {
        "status": "APPROVED_TO_RUN",
        "reviewer": "independent-review",
        "review_method": "separate-session-source-review",
        "source": source,
        "corpus_manifest_sha256": "3" * 64,
        "r2_manifest_sha256": auth.R2_MANIFEST_SHA256,
        "contract": "r3f-opaque-identifiers.3",
        "corpus_name": "corpus-2",
        "run_name": "run-2",
    }
    (base / "review-v3.json").write_bytes(payload(review))
    assert auth.verify_run_review(
        tmp_path, "3" * 64, review_name="review-v3.json", source=source,
        contract="r3f-opaque-identifiers.3", corpus_name="corpus-2", run_name="run-2",
    ) == review
    for invalid_method in (None, "", "   "):
        invalid_review = {**review}
        if invalid_method is None:
            invalid_review.pop("review_method")
        else:
            invalid_review["review_method"] = invalid_method
        (base / "review-v3.json").write_bytes(payload(invalid_review))
        with pytest.raises(ValueError, match="review"):
            auth.verify_run_review(
                tmp_path, "3" * 64, review_name="review-v3.json", source=source,
                contract="r3f-opaque-identifiers.3", corpus_name="corpus-2", run_name="run-2",
            )
    with pytest.raises(ValueError, match="identity"):
        (base / "review-v3.json").write_bytes(payload(review))
        auth.verify_run_review(
            tmp_path, "3" * 64, review_name="review-v3.json", source=source,
            contract="r3f-opaque-identifiers.3", corpus_name="corpus-1", run_name="run-2",
        )


def test_v3_prepare_uses_new_manifest_and_never_reuses_old_run_identity(tmp_path, monkeypatch):
    import kotowake.v3.r3f.data as data

    e_rows = {split: corpus(split) for split in ("train", "dev_tune")}
    world = {"entities": [{"id": "e1", "label": "A", "name": "B"}], "edges": []}
    documents = {
        "train": [{"row_id": f"train-{i}", "text": "safe train fixture", "world": world}
                  for i in range(40)],
        "dev_tune": [{"row_id": f"dev-{i}", "text": "safe dev fixture", "world": world}
                     for i in range(8)],
    }
    monkeypatch.setattr(data, "authenticate_inputs", lambda _root: {
        "e": {"rows": e_rows}, "r2_documents": documents,
    })

    result = data.prepare_v3(tmp_path)
    manifest = result["manifest"]
    assert manifest["contract"] == "r3f-opaque-identifiers.3"
    assert manifest["run_identity"] == "r3f-technical-remeasurement-1"
    assert manifest["counts"] == {
        "train": 224, "dev_tune": 224, "interventions": 1792,
        "documents_train": 40, "documents_dev_tune": 8,
    }
    assert result["corpus_dir"].name == "corpus-2"
    assert not (tmp_path / "data/v3/r3f/run-1").exists()
    assert not (tmp_path / "data/v3/r3f/run-2").exists()
    with pytest.raises(ValueError, match="already exists"):
        data.prepare_v3(tmp_path)


def test_run_v3_rejects_wrong_identity_before_authentication(tmp_path, monkeypatch):
    import kotowake.v3.r3f.run as experiment

    monkeypatch.setattr(experiment, "authenticate_inputs",
                        lambda _root: pytest.fail("invalid identity must reject first"))
    with pytest.raises(ValueError, match="unsupported R3-F execution identity"):
        experiment.run(
            tmp_path, corpus_name="corpus-1", run_name="run-2",
            contract="r3f-opaque-identifiers.3", review_name="review-v3.json",
            preregistration_doc="docs/v3/tasks/R3-F-v3-preregistered-remeasurement.md",
        )


def test_run_checks_all_checkpoints_before_any_prediction_or_scoring():
    import ast
    import inspect

    from kotowake.v3.r3f.run import run

    tree = ast.parse(inspect.getsource(run))
    calls = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            calls.setdefault(node.func.id, []).append(node.lineno)
    gate_line = min(calls["_require_checkpoint_set"])
    for protected in ("_records", "_score_saved", "_reconstruct", "_score_worlds"):
        assert gate_line < min(calls[protected]), protected


def test_saved_prediction_file_must_exist_before_gold_rows_are_read(tmp_path):
    from kotowake.v3.r3f.run import _score_saved

    class GoldMustNotBeRead(list):
        def __iter__(self):
            raise AssertionError("gold accessed before saved predictions exist")

    with pytest.raises(FileNotFoundError):
        _score_saved(tmp_path / "not-saved.json", GoldMustNotBeRead())


def test_saved_prediction_summary_must_match_saved_logits(tmp_path):
    from kotowake.v3.r3f.run import _score_saved

    row = {"row_id": "r1", "gold_index": 0}
    record = {
        "row_id": "r1",
        "candidate_keys": [list(key) for key in CANDIDATE_KEYS],
        "logits": [4.0, 1.0, 0.0, -1.0],
        "prediction_index": 0,
        "prediction_key": list(CANDIDATE_KEYS[0]),
        "unique_top1": True,
    }
    path = tmp_path / "predictions.json"
    path.write_bytes(payload([record]))
    assert _score_saved(path, [row])["unique_correct"] == 1

    record["prediction_key"] = list(CANDIDATE_KEYS[1])
    path.write_bytes(payload([record]))
    with pytest.raises(ValueError, match="does not match"):
        _score_saved(path, [row])


def test_exact_saved_logit_tie_fails_the_opaque_acceptance_gate(tmp_path):
    from kotowake.v3.r3f.run import _opaque_gates, _score_saved

    record = {
        "row_id": "r1",
        "candidate_keys": [list(key) for key in CANDIDATE_KEYS],
        "logits": [1.0, 1.0, 0.0, -1.0],
        "prediction_index": 0,
        "prediction_key": list(CANDIDATE_KEYS[0]),
        "unique_top1": False,
    }
    path = tmp_path / "tied-prediction.json"
    path.write_bytes(payload([record]))
    tied = _score_saved(path, [{"row_id": "r1", "gold_index": 0}])
    assert tied["ties"] == 1
    assert tied["unique_correct"] == 0

    perfect = {"unique_correct": 224, "ties": 0}
    evaluation = {str(seed): {
        "train": tied if seed == 0 else perfect,
        "dev_tune": perfect,
        "interventions": {"unique_correct": 1792, "ties": 0},
        "worlds": {
            "train": {"document_exact": 40, "fact_ties": 0},
            "dev_tune": {"document_exact": 8, "fact_ties": 0},
        },
    } for seed in (0, 1, 2)}
    invariance = {str(seed): {"max_absolute_probability_difference": 0.0}
                  for seed in (0, 1, 2)}
    gates = _opaque_gates(evaluation, invariance)
    assert gates["0"]["train"] is False
    assert gates["0"]["unique_top1"] is False
    assert all(all(result.values()) for seed, result in gates.items() if seed != "0")


@pytest.mark.parametrize(
    ("memory", "elapsed", "message"),
    [
        ((8 * 1024**3 + 1, 0, 0), None, "8GiB"),
        ((0, 0, 8 * 1024**3 + 1), None, "8GiB"),
        ((0, 0, 0), 301.0, "300-second"),
    ],
)
def test_guard_enforces_memory_and_time_limits(monkeypatch, memory, elapsed, message):
    import kotowake.v3.r3f.run as experiment

    class FakeTorch:
        class cuda:
            @staticmethod
            def max_memory_allocated():
                return 0

            @staticmethod
            def max_memory_reserved():
                return 0

    monkeypatch.setattr(experiment, "_memory", lambda _torch: memory)
    if elapsed is not None:
        monkeypatch.setattr(experiment.time, "perf_counter", lambda: elapsed)
    start = 0.0 if elapsed is not None else None
    with pytest.raises(RuntimeError, match=message):
        experiment._guard(FakeTorch, start)
