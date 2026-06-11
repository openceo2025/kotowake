"""ターン横断の論理状態と対話ループ。"""

from .state import DialogueState, StateError
from .manager import DialogueManager

__all__ = ["DialogueState", "DialogueManager", "StateError"]
