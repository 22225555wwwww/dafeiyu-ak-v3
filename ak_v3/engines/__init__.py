"""Layer 2 Execution Engines for Dafeiyu Arknights v3.

Clean exports for:
- ``UIToolkit`` (Universal Vision-Action Hands)
- ``PersistentMaaCoreBackend`` & ``MaaCliBackend`` (MAA Runners)
- ``MaaToolkit`` (Deterministic MAA Automation & PRTS Search)
- ``TacticalBattleEngine`` (Unified Tactical Battle Engine)
"""

from __future__ import annotations

from ak_v3.engines.battle_engine import TacticalBattleEngine
from ak_v3.engines.maa_toolkit import MaaToolkit
from ak_v3.engines.maacore_backend import MaaCliBackend, PersistentMaaCoreBackend
from ak_v3.engines.ui_toolkit import UIToolkit

__all__ = [
    "MaaCliBackend",
    "MaaToolkit",
    "PersistentMaaCoreBackend",
    "TacticalBattleEngine",
    "UIToolkit",
]
