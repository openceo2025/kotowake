"""Prepare only authenticated development quartets. Does not train."""
from pathlib import Path
from kotowake.v3.r3d.data import prepare

if __name__ == "__main__":
    rows = prepare(Path(__file__).resolve().parents[1])
    print({s: len(v) for s, v in rows.items()})
