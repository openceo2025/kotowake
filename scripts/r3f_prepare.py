"""Generate the pinned R3-F corpus and rename interventions."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kotowake.v3.r3f.data import prepare


if __name__ == "__main__":
    result = prepare(ROOT)
    print(json.dumps({"manifest_sha256": result["manifest_sha256"],
                      "corpus_dir": result["corpus_dir"].as_posix(),
                      "counts": result["manifest"]["counts"]}, ensure_ascii=False, indent=2))
