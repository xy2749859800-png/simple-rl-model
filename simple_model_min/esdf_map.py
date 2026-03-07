from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Iterable, List, Optional, Tuple

import numpy as np


GridIndex = Tuple[int, int]  # (ix, iy)
WorldPoint = Tuple[float, float]


@dataclass
class ESDFConfig:
    esdf_path: str = os.path.join(os.path.dirname(__file__), "esdf260121.npy")
    origin_x: float = -25.0
    origin_y: float = -25.0
    resolution: float = 0.2
    robot_radius: float = 0.3
    safety_margin: float = 0.15
    cost_weight: float = 1.0
    max_esdf_clip: Optional[float] = None

    @property
    def clearance(self) -> float:
        return float(self.robot_radius + self.safety_margin)


class ESDFMap:
    def __init__(self, esdf: np.ndarray, cfg: ESDFConfig) -> None:
        if esdf.ndim != 2:
            raise ValueError(f"ESDF must be 2D (H, W). Got shape={esdf.shape}")
        self.cfg = cfg
        self.esdf = esdf.astype(np.float32)
        self.h, self.w = self.esdf.shape

        if cfg.origin_x is None or cfg.origin_y is None:
            origin_x = -(self.w * cfg.resolution) / 2.0
            origin_y = -(self.h * cfg.resolution) / 2.0
            self.cfg.origin_x = float(origin_x)
            self.cfg.origin_y = float(origin_y)

        self._max_esdf = float(np.max(self.esdf)) if cfg.max_esdf_clip is None else float(cfg.max_esdf_clip)
        self._max_esdf = max(self._max_esdf, 1e-6)

        self._obstacle = self.esdf < self.cfg.clearance
        self._esdf_norm = np.clip(self.esdf / self._max_esdf, 0.0, 1.0).astype(np.float32)

    @classmethod
    def from_npy(cls, cfg: ESDFConfig) -> "ESDFMap":
        if not os.path.exists(cfg.esdf_path):
            raise FileNotFoundError(f"ESDF file not found: {cfg.esdf_path}")
        esdf = np.load(cfg.esdf_path)
        return cls(esdf, cfg)

    @property
    def esdf_norm(self) -> np.ndarray:
        return self._esdf_norm

    @property
    def obstacle_mask(self) -> np.ndarray:
        return self._obstacle.astype(np.float32)

    def in_bounds(self, ix: int, iy: int) -> bool:
        return 0 <= ix < self.w and 0 <= iy < self.h

    def world_to_grid(self, x: float, y: float) -> GridIndex:
        ix = int(np.floor((x - self.cfg.origin_x) / self.cfg.resolution))
        iy = int(np.floor((y - self.cfg.origin_y) / self.cfg.resolution))
        return ix, iy

    def grid_to_world(self, ix: int, iy: int) -> WorldPoint:
        x = self.cfg.origin_x + (ix + 0.5) * self.cfg.resolution
        y = self.cfg.origin_y + (iy + 0.5) * self.cfg.resolution
        return float(x), float(y)

    def esdf_at(self, ix: int, iy: int) -> float:
        return float(self.esdf[iy, ix])

    def is_free(self, ix: int, iy: int) -> bool:
        if not self.in_bounds(ix, iy):
            return False
        return not self._obstacle[iy, ix]

    def neighbors8(self, ix: int, iy: int) -> Iterable[GridIndex]:
        for dx, dy in (
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1),
            (-1, -1),
            (-1, 1),
            (1, -1),
            (1, 1),
        ):
            nx, ny = ix + dx, iy + dy
            if self.in_bounds(nx, ny):
                yield nx, ny

    def cost(self, ix: int, iy: int, step_cost: float) -> float:
        esdf_val = max(self.esdf_at(ix, iy), 1e-6)
        penalty = self.cfg.cost_weight / esdf_val
        return float(step_cost * (1.0 + penalty))

    def random_free_cell(self, rng: np.random.RandomState, max_tries: int = 2000) -> GridIndex:
        for _ in range(max_tries):
            ix = int(rng.randint(0, self.w))
            iy = int(rng.randint(0, self.h))
            if self.is_free(ix, iy):
                return ix, iy
        raise RuntimeError("Failed to sample a free cell from ESDF map.")

    def path_to_world(self, path: List[GridIndex], stride: int = 1) -> List[WorldPoint]:
        if stride < 1:
            stride = 1
        world: List[WorldPoint] = []
        for idx in range(0, len(path), stride):
            ix, iy = path[idx]
            world.append(self.grid_to_world(ix, iy))
        if path:
            last = path[-1]
            end = self.grid_to_world(last[0], last[1])
            if not world or world[-1] != end:
                world.append(end)
        return world
