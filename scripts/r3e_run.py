"""Authenticate original data before importing the GPU learning runtime."""
from pathlib import Path
from kotowake.v3.r3e.data import prepare

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    prepare(root)
    from kotowake.v3.r3e.run import run
    run(root)
