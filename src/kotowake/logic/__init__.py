"""記号推論コア。標準ライブラリのみに依存する（CLAUDE.md §3.2）。"""

from .atoms import Atom
from .truth_values import TruthValue
from .engine import Condition, Fact, Rule, infer

__all__ = ["Atom", "TruthValue", "Condition", "Fact", "Rule", "infer"]
