from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Iterable, List, Optional, Tuple, Set
from collections import deque

import numpy as np


GridIndex = Tuple[int, int]  # (ix, iy)
WorldPoint = Tuple[float, float]


@dataclass
class ESDFConfig:
    esdf_path: str = os.path.join(os.path.dirname(__file__), "213.npy")
    origin_x: Optional[float] = None
    origin_y: Optional[float] = None
    resolution: float = 0.2
    
    # [修改] 定义为物理半径。
    # 假设通道宽0.6m(ESDF中心值0.3)，设为0.2可以保证通过(0.3 > 0.2)，同时留有栅格化余量
    robot_radius: float = 0.2  
    
    # [修改] 移除了 safety_margin
    cost_weight: float = 1.0
    max_esdf_clip: Optional[float] = None

    @property
    def clearance(self) -> float:
        # [修改] 只要 ESDF < 半径 即视为障碍
        return float(self.robot_radius)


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

        # [修改] 障碍物判断阈值现在直接使用 radius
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
            (-1, 0), (1, 0), (0, -1), (0, 1),
            (-1, -1), (-1, 1), (1, -1), (1, 1),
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

    # [新增] BFS 获取连通区域
    def get_reachable_indices(self, start: GridIndex) -> List[GridIndex]:
        if not self.is_free(start[0], start[1]):
            return []
        
        q = deque([start])
        visited = {start}
        reachable = []
        
        while q:
            curr = q.popleft()
            reachable.append(curr)
            for n in self.neighbors8(curr[0], curr[1]):
                if self.is_free(n[0], n[1]) and n not in visited:
                    visited.add(n)
                    q.append(n)
        return reachable

    # Sample a reachable goal (optionally bounded by max distance)
    def sample_reachable_goal(
        self,
        rng: np.random.RandomState,
        start: GridIndex,
        min_dist_m: float = 2.0,
        max_dist_m: Optional[float] = None,
    ) -> GridIndex:
        candidates = self.get_reachable_indices(start)
        if not candidates:
            return start

        min_dist_sq = (min_dist_m / self.cfg.resolution) ** 2
        max_dist_sq = None if max_dist_m is None else (max_dist_m / self.cfg.resolution) ** 2
        valid_goals = []

        for p in candidates:
            dx = p[0] - start[0]
            dy = p[1] - start[1]
            d2 = dx * dx + dy * dy
            if d2 < min_dist_sq:
                continue
            if max_dist_sq is not None and d2 > max_dist_sq:
                continue
            valid_goals.append(p)

        if not valid_goals and max_dist_sq is not None:
            for p in candidates:
                dx = p[0] - start[0]
                dy = p[1] - start[1]
                d2 = dx * dx + dy * dy
                if d2 >= min_dist_sq:
                    valid_goals.append(p)

        if not valid_goals:
            return candidates[rng.randint(len(candidates))]

        return valid_goals[rng.randint(len(valid_goals))]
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
