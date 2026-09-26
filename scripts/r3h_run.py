"""Run the one-shot R3-H structured route comparison."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kotowake.v3.r3h.run import HNotNeededError, run_once


if __name__ == "__main__":
    try:
        result = run_once(ROOT)
    except HNotNeededError as error:
        print(json.dumps({"status": "NOT_NEEDED", "reason": str(error)}, ensure_ascii=False))
        raise SystemExit(0)
    print(json.dumps({"status": result["status"],
                      "manifest_sha256": result["manifest_sha256"],
                      "split_summary": result["split_summary"]}, ensure_ascii=False, indent=2))
