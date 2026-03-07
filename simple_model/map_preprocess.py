from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class ESDFObsTransformConfig:
    preserve_below_m: float = 0.5
    soft_gain_m: float = 1.0
    soft_scale_m: float = 0.7
    hard_clip_m: Optional[float] = None


def piecewise_soft_compress_esdf(
    esdf: np.ndarray,
    cfg: ESDFObsTransformConfig,
) -> np.ndarray:
    out = esdf.astype(np.float32, copy=True)
    if cfg.hard_clip_m is not None and cfg.hard_clip_m > 0.0:
        out = np.minimum(out, float(cfg.hard_clip_m))

    preserve = max(float(cfg.preserve_below_m), 0.0)
    gain = max(float(cfg.soft_gain_m), 1e-6)
    scale = max(float(cfg.soft_scale_m), 1e-6)
    mask = out > preserve
    if np.any(mask):
        delta = out[mask] - preserve
        out[mask] = preserve + gain * (1.0 - np.exp(-delta / scale))
    return out


def transformed_max_esdf(raw_max_esdf: float, cfg: ESDFObsTransformConfig) -> float:
    val = np.array([max(float(raw_max_esdf), 0.0)], dtype=np.float32)
    out = piecewise_soft_compress_esdf(val, cfg)[0]
    return float(max(out, 1e-6))
