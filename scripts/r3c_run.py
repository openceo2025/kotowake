"""Authenticate before importing GPU orchestration."""
from pathlib import Path
from kotowake.v3.r3b.auth import authenticate

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    authenticate(root)
    from kotowake.v3.r3c.run import run
    run(root)
