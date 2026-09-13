"""Execute the fixed R3 pilot; existing artifacts may never be overwritten."""
from pathlib import Path
from kotowake.v3.learning.runner import run

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    run(root, root / "data/v3/r3/run-1")
