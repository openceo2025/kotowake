"""Prepare only the authorized R3-E contrast corpus; no training."""
from pathlib import Path
from kotowake.v3.r3e.data import prepare

if __name__ == "__main__":
    rows = prepare(Path(__file__).resolve().parents[1])
    print({split: len(values) for split, values in rows.items()})
