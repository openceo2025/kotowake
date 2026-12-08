"""Execute the preregistered, train/dev_tune-only R3-I diagnostic once."""

from pathlib import Path

from kotowake.v3.r3i.runner import run


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    report = run(root, root / "data/v3/r3i/run-1")
    print(report["primary_screen"]["decision"])
