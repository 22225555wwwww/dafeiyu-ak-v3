"""Layer 1 Fast Tiered Perception package for Dafeiyu Arknights v3."""

from __future__ import annotations

from ak_v3.perception.engine import (
    PerceptionEngine,
    compute_masked_dhash,
    extract_stable_tokens,
    mark_key,
    signature_similarity,
)
from ak_v3.perception.hud import BattleHUDParser
from ak_v3.perception.ocr import PPOCREngine
from ak_v3.perception.omniparser import OmniParserDetector
from ak_v3.perception.openvino_ui import OpenVINOUIEngine
from ak_v3.perception.spotlight import (
    FrameLightingStats,
    analyze_frame_lighting,
    detect_spotlights_and_modals,
)

__all__ = [
    "BattleHUDParser",
    "FrameLightingStats",
    "OmniParserDetector",
    "OpenVINOUIEngine",
    "PPOCREngine",
    "PerceptionEngine",
    "analyze_frame_lighting",
    "compute_masked_dhash",
    "detect_spotlights_and_modals",
    "extract_stable_tokens",
    "mark_key",
    "signature_similarity",
]
