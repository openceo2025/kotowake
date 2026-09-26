"""Create the separately identified R3-F v3 technical remeasurement corpus."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kotowake.v3.r3f.data import prepare_v3


if __name__ == "__main__":
    result = prepare_v3(ROOT)
    print(json.dumps({
        "contract": result["manifest"]["contract"],
        "run_identity": result["manifest"]["run_identity"],
        "manifest_sha256": result["manifest_sha256"],
        "corpus_dir": result["corpus_dir"].as_posix(),
        "counts": result["manifest"]["counts"],
    }, ensure_ascii=False, indent=2))
