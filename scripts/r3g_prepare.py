"""Generate the R3-G caller-sealed input/gold bundle; performs no inference."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kotowake.v3.r3g.auth import prepare_bundle


if __name__ == "__main__":
    result = prepare_bundle(ROOT)
    print(json.dumps({"manifest_sha256": result["manifest_sha256"],
                      "bundle": "data/v3/r3g/corpus-1",
                      "splits": result["manifest"]["splits"],
                      "files": result["manifest"]["files"]}, ensure_ascii=False, indent=2))
