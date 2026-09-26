"""Run the one-shot R3-G structured oracle diagnostic."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kotowake.v3.r3g.run import run_once


if __name__ == "__main__":
    result = run_once(ROOT)
    print(json.dumps({"status": result["status"],
                      "manifest_sha256": result["manifest_sha256"],
                      "split_summary": result["split_summary"]}, ensure_ascii=False, indent=2))
