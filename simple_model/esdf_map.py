from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Iterable, List, Optional, Tuple, Set
from collections import deque

import numpy as np
from map_preprocess import ESDFObsTransformConfig, piecewise_soft_compress_esdf


GridIndex = Tuple[int, int]  # (ix, iy)
WorldPoint = Tuple[float, float]


@dataclass
class ESDFConfig:
    esdf_path: str = os.path.join(os.path.dirname(__file__), "260123.npy")
    origin_x: Optional[float] = None
    origin_y: Optional[float] = None
    resolution: float = 0.2
    
    # Physical robot radius used for collision checking.
    robot_radius: float = 0.2  
    
    # Optional path planning cost shaping.
    cost_weight: float = 1.0
    max_esdf_clip: Optional[float] = None
    # Observation transform for state channel only (collision check still uses raw ESDF).
    # Preserve the near-obstacle band exactly and softly saturate far values.
    obs_preserve_below_m: float = 0.5
    obs_soft_gain_m: float = 1.0
    obs_soft_scale_m: float = 0.7
    obs_hard_clip_m: Optional[float] = None
    # Legacy transform knobs (kept for compatibility; usually keep default 0).
    tsdf_clip_m: Optional[float] = None
    tsdf_log_scale: float = 0.0
    # Optional smoothing for guidance field only.
    # Collision checking still uses raw ESDF + robot radius.
    guidance_smooth_iters: int = 0
    guidance_smooth_alpha: float = 0.25

    @property
    def clearance(self) -> float:
        # Cells with ESDF < robot_radius are treated as obstacles.
        return float(self.robot_radius)


class ESDFMap:
    def __init__(
        self,
        esdf: np.ndarray,
        cfg: ESDFConfig,
        guidance_esdf_override: Optional[np.ndarray] = None,
        obs_esdf_override: Optional[np.ndarray] = None,
        obs_max_override: Optional[float] = None,
    ) -> None:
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

        guidance = None
        if guidance_esdf_override is not None:
            if guidance_esdf_override.shape != self.esdf.shape:
                raise ValueError("guidance_esdf_override shape must match ESDF.")
            guidance = guidance_esdf_override.astype(np.float32, copy=False)

        obs = None
        if obs_esdf_override is not None:
            if obs_esdf_override.shape != self.esdf.shape:
                raise ValueError("obs_esdf_override shape must match ESDF.")
            obs = obs_esdf_override.astype(np.float32, copy=False)

        self._obstacle = self.esdf < self.cfg.clearance
        self._guidance_esdf = guidance if guidance is not None else self._build_guidance_esdf(self.esdf, self._obstacle)
        self._obs_esdf = obs if obs is not None else self._build_obs_esdf(self._guidance_esdf)
        if obs_max_override is not None and obs_max_override > 0.0:
            self._max_esdf = float(obs_max_override)
        elif cfg.max_esdf_clip is None:
            self._max_esdf = float(np.max(self._obs_esdf))
        else:
            self._max_esdf = self._transform_obs_esdf(np.array([float(cfg.max_esdf_clip)], dtype=np.float32))[0]
        self._max_esdf = max(self._max_esdf, 1e-6)
        self._esdf_norm = np.clip(self._obs_esdf / self._max_esdf, 0.0, 1.0).astype(np.float32)

    def _obs_transform_cfg(self) -> ESDFObsTransformConfig:
        return ESDFObsTransformConfig(
            preserve_below_m=float(self.cfg.obs_preserve_below_m),
            soft_gain_m=float(self.cfg.obs_soft_gain_m),
            soft_scale_m=float(self.cfg.obs_soft_scale_m),
            hard_clip_m=self.cfg.obs_hard_clip_m,
        )

    def _transform_obs_esdf(self, arr: np.ndarray) -> np.ndarray:
        out = piecewise_soft_compress_esdf(arr, self._obs_transform_cfg())
        clip_m = self.cfg.tsdf_clip_m
        if clip_m is not None and clip_m > 0.0:
            out = np.minimum(out, float(clip_m))
        log_scale = float(self.cfg.tsdf_log_scale)
        if log_scale > 0.0:
            out = np.log1p(out / log_scale)
        return out

    def _build_obs_esdf(self, guidance_esdf: np.ndarray) -> np.ndarray:
        return self._transform_obs_esdf(guidance_esdf)

    def _build_guidance_esdf(self, esdf: np.ndarray, obstacle_mask: np.ndarray) -> np.ndarray:
        arr = esdf.astype(np.float32, copy=True)
        iters = max(int(self.cfg.guidance_smooth_iters), 0)
        alpha = float(self.cfg.guidance_smooth_alpha)
        alpha = float(np.clip(alpha, 0.0, 1.0))
        if iters <= 0 or alpha <= 0.0:
            return arr

        free = ~obstacle_mask
        h, w = arr.shape
        for _ in range(iters):
            pad = np.pad(arr, ((1, 1), (1, 1)), mode="edge")
            nbr_avg = (
                pad[0:h, 0:w]
                + pad[0:h, 1:w + 1]
                + pad[0:h, 2:w + 2]
                + pad[1:h + 1, 0:w]
                + pad[1:h + 1, 1:w + 1]
                + pad[1:h + 1, 2:w + 2]
                + pad[2:h + 2, 0:w]
                + pad[2:h + 2, 1:w + 1]
                + pad[2:h + 2, 2:w + 2]
            ) / 9.0
            arr[free] = (1.0 - alpha) * arr[free] + alpha * nbr_avg[free]
        return arr

    @classmethod
    def from_npy(cls, cfg: ESDFConfig) -> "ESDFMap":
        if not os.path.exists(cfg.esdf_path):
            raise FileNotFoundError(f"ESDF file not found: {cfg.esdf_path}")
        loaded = np.load(cfg.esdf_path, allow_pickle=False)
        if isinstance(loaded, np.lib.npyio.NpzFile):
            keys = set(loaded.files)
            if "esdf_raw" not in keys:
                raise ValueError("Preprocessed map .npz must contain 'esdf_raw'.")
            esdf_raw = loaded["esdf_raw"].astype(np.float32)
            guidance = loaded["guidance_esdf"].astype(np.float32) if "guidance_esdf" in keys else None
            obs = loaded["obs_esdf"].astype(np.float32) if "obs_esdf" in keys else None
            obs_max = float(loaded["obs_max"][0]) if "obs_max" in keys else None

            if "resolution" in keys:
                cfg.resolution = float(loaded["resolution"][0])
            if "origin_x" in keys:
                cfg.origin_x = float(loaded["origin_x"][0])
            if "origin_y" in keys:
                cfg.origin_y = float(loaded["origin_y"][0])
            if "robot_radius" in keys:
                cfg.robot_radius = float(loaded["robot_radius"][0])

            return cls(
                esdf_raw,
                cfg,
                guidance_esdf_override=guidance,
                obs_esdf_override=obs,
                obs_max_override=obs_max,
            )

        return cls(np.asarray(loaded, dtype=np.float32), cfg)

    @property
    def esdf_norm(self) -> np.ndarray:
        return self._esdf_norm

    @property
    def obstacle_mask(self) -> np.ndarray:
        return self._obstacle.astype(np.float32)

    @property
    def free_mask(self) -> np.ndarray:
        return ~self._obstacle

    @property
    def guidance_esdf(self) -> np.ndarray:
        return self._guidance_esdf

    @property
    def obs_esdf(self) -> np.ndarray:
        return self._obs_esdf

    @property
    def obs_max(self) -> float:
        return float(self._max_esdf)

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

    def guidance_esdf_at(self, ix: int, iy: int) -> float:
        return float(self._guidance_esdf[iy, ix])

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

    # BFS to collect all reachable free cells.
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
