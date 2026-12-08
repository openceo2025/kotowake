"""H1: the same local LLM answering alone versus rewriting for the logic core.

Exploratory pilot for the hybrid direction (docs/v3/hybrid-direction.md). No
model is trained. Questions are generated here; the sealed R2 files are not
read. The LLM servers listen on the Windows loopback, which WSL2 cannot reach,
so the work is split by a file boundary:

1. ``prepare`` (WSL2) writes questions, gold and ready-to-send request bodies.
2. ``scripts/h1_transport.ps1`` (Windows) posts each body and stores the raw
   reply. It sees no gold and contains no project logic.
3. ``score`` (WSL2) reads only the stored replies.
"""
