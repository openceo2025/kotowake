"""Run the independently reviewed R3-F v3 technical remeasurement once."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kotowake.v3.r3f.run import run_v3


if __name__ == "__main__":
    result = run_v3(ROOT)
    print(json.dumps({
        "contract": result["contract"],
        "opaque_local_reader_accepted": result["opaque_local_reader_accepted"],
        "summary": (ROOT / "data/v3/r3f/run-2/summary.json").as_posix(),
    }, ensure_ascii=False, indent=2))
