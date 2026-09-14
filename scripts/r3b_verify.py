"""Recompute saved distributions algebraically, without M1 or model inference.

This check is not a substitute for the pending independent code/result review.
"""
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path

from kotowake.v3.r3b.auth import authenticate
from kotowake.v3.research_data.seal import write_new


def verify(root):
    rows, tune = authenticate(root)
    directory = root / "data/v3/r3b/run-1"
    settings = json.loads((directory / "settings.json").read_bytes())
    for path, digest in settings["source"].items():
        assert sha256((root / path).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == digest, path
    checked = 0
    for seed in range(3):
        folder = directory / f"seed-{seed}"
        read = lambda name: json.loads(gzip.decompress((folder / name).read_bytes()))
        raw = {"train": read("train-heads.json.gz"), "dev_tune": tune[seed]}
        ab, c = read("ab.json.gz"), read("c.json.gz")
        for split in ("train", "dev_tune"):
            assert settings["row_ids"][split] == [r["row_id"] for r in rows[split]]
            assert len(raw[split]) == len(rows[split])
            for temperature, values in ab[split].items():
                assert len(values) == len(rows[split]) == len(c[split][temperature])
                for index, proposal in enumerate(values):
                    source, row = raw[split][index], rows[split][index]
                    assert source["complete"] and proposal["common"]["complete"]
                    name_logits = source["heads"]["name"]
                    probabilities = []
                    for pair in name_logits:
                        exps = [math.exp(v-max(pair)) for v in pair]
                        probabilities.append([v/sum(exps) for v in exps])
                    labels = source["labels"]
                    gold_by_label = {e["label"]: source["names"].index(e["name"]) for e in row["world"]["entities"]}
                    hard = [max(range(2), key=pair.__getitem__) for pair in name_logits]
                    assert proposal["common"]["world"]["name_indices"] == hard
                    expected = {arm: [0., 0.] for arm in ("A", "B", "C")}
                    candidates = proposal["common"]["candidates"]
                    logits = [(source["heads"]["anchor"][q["anchor"]] + source["heads"]["hops"][q["hops"]])/float(temperature) for q in candidates]
                    weights = [math.exp(v-max(logits)) for v in logits]
                    total = sum(weights)
                    for q, numerator in zip(candidates, weights):
                        w = numerator / total
                        assert math.isclose(w, q["weight"], rel_tol=0, abs_tol=1e-12)
                        for ref in q["refs"]:
                            vote = w/len(q["refs"])
                            expected["A"][hard[ref]] += vote
                            expected["C"][gold_by_label[labels[ref]]] += vote
                            for a in range(2):
                                expected["B"][a] += vote*probabilities[ref][a]
                    for arm, prediction in (("A", proposal["A"]), ("B", proposal["B"]), ("C", c[split][temperature][index])):
                        assert prediction["complete"]
                        assert all(math.isclose(x,y,rel_tol=0,abs_tol=1e-12) for x,y in zip(expected[arm], prediction["probabilities"])), (seed,split,index,temperature,arm)
                        checked += 1
    paths = sorted(p for p in directory.rglob("*") if p.is_file() and p.name != "verification.json")
    receipt = {"algebraic_distribution_checks": checked, "failures": 0,
               "independent_review": "PENDING", "tolerance": "absolute 1e-12, numerical cross-check only",
               "verifier_sha256": sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
               "files": {str(p.relative_to(directory)): {"sha256": sha256(p.read_bytes()).hexdigest(), "bytes": p.stat().st_size} for p in paths}}
    write_new(directory / "verification.json", (json.dumps(receipt,sort_keys=True,indent=2)+"\n").encode())
    print(f"Algebraic distributions verified: {checked}; independent review still pending")


if __name__ == "__main__":
    verify(Path(__file__).resolve().parents[1])
