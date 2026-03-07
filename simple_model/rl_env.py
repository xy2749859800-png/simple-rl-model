from __future__ import annotations

from dataclasses import dataclass
from heapq import heappop, heappush
from typing import Dict, List, Optional, Tuple

import numpy as np

from esdf_map import ESDFConfig, ESDFMap, GridIndex


DIRS = [
    (-1, 0), (1, 0), (0, -1), (0, 1),
    (-1, -1), (-1, 1), (1, -1), (1, 1),
]


@dataclass
class RLEnvConfig:
    esdf_path: Optional[str] = None
    esdf_paths: Optional[List[str]] = None
    start_world: Optional[Tuple[float, float]] = None
    max_steps: int = 400
    goal_tolerance: int = 3
    goal_min_dist_m: float = 2.0
    goal_max_dist_m: Optional[float] = None
    progress_weight: float = 1.0
    use_geodesic_progress: bool = True
    geodesic_safety_weight: float = 0.35
    geodesic_safety_sigma_m: float = 0.5
    # Optional global potential / repulsive terms.
    potential_weight: float = 0.0
    repulsive_weight: float = 0.0
    repulsive_eps: float = 1e-3
    # Obstacle penalty weight.
    clearance_weight: float = 0.0
    # "softplus": smooth near-obstacle barrier
    # "band": linear band near clearance
    # "exp": exp(-esdf)
    clearance_mode: str = "softplus"
    clearance_pref_m: float = 0.55
    clearance_tau_m: float = 0.12
    clearance_band_m: float = 0.6
    clearance_grad_weight: float = 0.1
    safety_bonus_weight: float = 0.02
    safety_bonus_sigma_m: float = 0.6
    # Smoothness costs for curve continuity.
    turn_penalty: float = 0.05
    action_smooth_weight: float = 0.03
    step_penalty: float = 0.02
    collision_penalty: float = 1.0
    goal_reward: float = 2.0
    # Reward design:
    # - legacy: existing ESDF-shaped reward
    # - paper: R = R1(progress) + R2(collision gate) + R3(goal) + R4(heading penalty)
    # - paper_esdf: paper + ESDF safety shaping term
    reward_mode: str = "paper"
    paper_collision_dist_m: float = 0.5
    paper_goal_dist_m: float = 1.0
    paper_heading_penalty: float = 0.2
    clearance_clip: Optional[float] = None
    seed: int = 7
    # Optional safety filter that replaces unsafe actions.
    safe_action_filter: bool = False
    unsafe_action_penalty: float = 0.0


class ESDFRLEnv:
    def __init__(self, cfg: RLEnvConfig, esdf_cfg: Optional[ESDFConfig] = None) -> None:
        self.cfg = cfg
        if cfg.esdf_paths:
            self._maps = self._load_maps(cfg.esdf_paths, esdf_cfg)
        else:
            if esdf_cfg is None:
                esdf_cfg = ESDFConfig(esdf_path=cfg.esdf_path or ESDFConfig().esdf_path)
            self._maps = [ESDFMap.from_npy(esdf_cfg)]
        self.rng = np.random.RandomState(cfg.seed)
        self.max_steps = int(cfg.max_steps)
        self._map_index = 0
        self.map = self._maps[0]
        self._base = np.stack([self.map.esdf_norm, self.map.obstacle_mask], axis=0).astype(np.float32)
        self.start: GridIndex = (0, 0)
        self.goal: GridIndex = (0, 0)
        self.pos: GridIndex = (0, 0)
        self.steps = 0
        self.prev_dist = 0.0
        self.prev_esdf = 0.0
        self.prev_action: Optional[int] = None
        self._grid_x: Optional[np.ndarray] = None
        self._grid_y: Optional[np.ndarray] = None
        self._goal_dist_field: Optional[np.ndarray] = None
        self._goal_cost_field: Optional[np.ndarray] = None
        self._obs_static: Optional[np.ndarray] = None
        self._reachable_cache: Dict[Tuple[int, int, int], List[GridIndex]] = {}
        self._fixed_start = cfg.start_world is not None

        self._clearance_clip = cfg.clearance_clip
        if self._clearance_clip is None:
            self._clearance_clip = float(self.map.cfg.clearance * 3.0)
        self._clearance_clip = max(float(self._clearance_clip), 1e-6)
        self._build_grid_cache()

    @property
    def obs_shape(self) -> Tuple[int, int, int]:
        return (5, self.map.h, self.map.w)

    def _load_maps(self, paths: List[str], esdf_cfg: Optional[ESDFConfig]) -> List[ESDFMap]:
        if not paths:
            raise ValueError("esdf_paths is empty.")
        maps: List[ESDFMap] = []
        ref_shape = None
        ref_res = None
        ref_origin = None
        for path in paths:
            base_cfg = esdf_cfg or ESDFConfig()
            cfg = ESDFConfig(
                esdf_path=path,
                origin_x=base_cfg.origin_x,
                origin_y=base_cfg.origin_y,
                resolution=base_cfg.resolution,
                robot_radius=base_cfg.robot_radius,
                cost_weight=base_cfg.cost_weight,
                max_esdf_clip=base_cfg.max_esdf_clip,
                obs_preserve_below_m=base_cfg.obs_preserve_below_m,
                obs_soft_gain_m=base_cfg.obs_soft_gain_m,
                obs_soft_scale_m=base_cfg.obs_soft_scale_m,
                obs_hard_clip_m=base_cfg.obs_hard_clip_m,
                tsdf_clip_m=base_cfg.tsdf_clip_m,
                tsdf_log_scale=base_cfg.tsdf_log_scale,
                guidance_smooth_iters=base_cfg.guidance_smooth_iters,
                guidance_smooth_alpha=base_cfg.guidance_smooth_alpha,
            )
            m = ESDFMap.from_npy(cfg)
            if ref_shape is None:
                ref_shape = (m.h, m.w)
                ref_res = m.cfg.resolution
                ref_origin = (m.cfg.origin_x, m.cfg.origin_y)
            else:
                if (m.h, m.w) != ref_shape:
                    raise ValueError(f"ESDF shapes must match. Got {(m.h, m.w)} vs {ref_shape}")
                if m.cfg.resolution != ref_res or (m.cfg.origin_x, m.cfg.origin_y) != ref_origin:
                    raise ValueError("ESDF resolution/origin must match across maps.")
            maps.append(m)
        return maps

    def _apply_map(self, idx: int) -> None:
        self._map_index = idx
        self.map = self._maps[idx]
        self._base = np.stack([self.map.esdf_norm, self.map.obstacle_mask], axis=0).astype(np.float32)
        self._clearance_clip = self.cfg.clearance_clip
        if self._clearance_clip is None:
            self._clearance_clip = float(self.map.cfg.clearance * 3.0)
        self._clearance_clip = max(float(self._clearance_clip), 1e-6)
        self._build_grid_cache()

    def _build_grid_cache(self) -> None:
        h, w = self.map.h, self.map.w
        self._grid_x = np.arange(w, dtype=np.float32)[None, :].repeat(h, axis=0)
        self._grid_y = np.arange(h, dtype=np.float32)[:, None].repeat(w, axis=1)
        self._goal_dist_field = None
        self._goal_cost_field = None
        self._obs_static = None

    @staticmethod
    def _softplus(x: float) -> float:
        if x > 20.0:
            return float(x)
        if x < -20.0:
            return float(np.exp(x))
        return float(np.log1p(np.exp(x)))

    def _build_goal_cost_field(self) -> np.ndarray:
        h, w = self.map.h, self.map.w
        dist = np.full((h, w), np.inf, dtype=np.float32)
        gx, gy = self.goal
        if not self.map.is_free(gx, gy):
            return dist

        guidance = self.map.guidance_esdf
        free_mask = self.map.free_mask
        sigma = max(float(self.cfg.geodesic_safety_sigma_m), 1e-6)
        weight = max(float(self.cfg.geodesic_safety_weight), 0.0)
        res = float(self.map.cfg.resolution)
        step_lengths = [np.hypot(dx, dy) * res for (dx, dy) in DIRS]

        dist[gy, gx] = 0.0
        queue: List[Tuple[float, int, int]] = [(0.0, gx, gy)]
        while queue:
            curr, x, y = heappop(queue)
            if curr > float(dist[y, x]):
                continue
            for idx, (dx, dy) in enumerate(DIRS):
                nx = x + dx
                ny = y + dy
                if nx < 0 or nx >= w or ny < 0 or ny >= h or not free_mask[ny, nx]:
                    continue
                esdf_n = max(float(guidance[ny, nx]), 0.0)
                safety = weight * float(np.exp(-esdf_n / sigma))
                edge_cost = float(step_lengths[idx]) * (1.0 + safety)
                nxt = curr + edge_cost
                if nxt < float(dist[ny, nx]):
                    dist[ny, nx] = nxt
                    heappush(queue, (nxt, nx, ny))
        return dist

    def _compute_goal_obs_field(self) -> np.ndarray:
        if self.cfg.use_geodesic_progress and self._goal_cost_field is not None:
            cost = self._goal_cost_field
            out = np.zeros_like(cost, dtype=np.float32)
            finite = np.isfinite(cost)
            if np.any(finite):
                out[finite] = (1.0 / (cost[finite] + 1.0)).astype(np.float32)
                return out
        if self._grid_x is None or self._grid_y is None:
            y_grid, x_grid = np.ogrid[:self.map.h, :self.map.w]
            dx = x_grid - self.goal[0]
            dy = y_grid - self.goal[1]
            dist_map = np.sqrt(dx * dx + dy * dy)
        else:
            dx = self._grid_x - float(self.goal[0])
            dy = self._grid_y - float(self.goal[1])
            dist_map = np.sqrt(dx * dx + dy * dy)
        return (1.0 / (dist_map * self.map.cfg.resolution + 1.0)).astype(np.float32)

    def _build_obs_static(self) -> None:
        h, w = self.map.h, self.map.w
        obs = np.zeros((5, h, w), dtype=np.float32)
        obs[0:2] = self._base
        obs[2, self.start[1], self.start[0]] = 1.0
        if self._goal_dist_field is None:
            self._goal_dist_field = self._compute_goal_obs_field()
        obs[3] = self._goal_dist_field
        self._obs_static = obs

    def _pick_safe_action(self, action: int) -> Tuple[int, int, int, bool]:
        dx, dy = DIRS[int(action)]
        nx = self.pos[0] + dx
        ny = self.pos[1] + dy
        if self.map.in_bounds(nx, ny) and self.map.is_free(nx, ny):
            return int(action), nx, ny, False
        candidates: List[Tuple[float, float, int, int, int]] = []
        for idx, (adx, ady) in enumerate(DIRS):
            tx = self.pos[0] + adx
            ty = self.pos[1] + ady
            if not self.map.in_bounds(tx, ty) or not self.map.is_free(tx, ty):
                continue
            dist = self._goal_distance((tx, ty))
            esdf_val = self.map.esdf_at(tx, ty)
            candidates.append((dist, -esdf_val, idx, tx, ty))
        if not candidates:
            return int(action), nx, ny, False
        candidates.sort()
        _, _, idx, tx, ty = candidates[0]
        return int(idx), int(tx), int(ty), True

    def _sample_goal_from_candidates(
        self,
        candidates: List[GridIndex],
        start: GridIndex,
        min_dist_m: float,
        max_dist_m: Optional[float],
    ) -> GridIndex:
        if not candidates:
            return start
        min_dist_sq = (min_dist_m / self.map.cfg.resolution) ** 2
        max_dist_sq = None if max_dist_m is None else (max_dist_m / self.map.cfg.resolution) ** 2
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
            return candidates[self.rng.randint(len(candidates))]
        return valid_goals[self.rng.randint(len(valid_goals))]

    def reset(self, start: Optional[GridIndex] = None, goal: Optional[GridIndex] = None) -> np.ndarray:
        self.steps = 0
        if len(self._maps) > 1:
            idx = int(self.rng.randint(0, len(self._maps)))
            self._apply_map(idx)

        if start is None:
            if self.cfg.start_world is not None:
                sx, sy = self.cfg.start_world
                start = self.map.world_to_grid(float(sx), float(sy))
                if not self.map.is_free(start[0], start[1]):
                    raise ValueError("Fixed start is in obstacle per ESDF clearance.")
            else:
                for _ in range(10):
                    start = self.map.random_free_cell(self.rng)
                    break
        self.start = start

        if goal is None:
            if self._fixed_start:
                cache_key = (self._map_index, self.start[0], self.start[1])
                candidates = self._reachable_cache.get(cache_key)
                if candidates is None:
                    candidates = self.map.get_reachable_indices(self.start)
                    self._reachable_cache[cache_key] = candidates
                self.goal = self._sample_goal_from_candidates(
                    candidates,
                    self.start,
                    self.cfg.goal_min_dist_m,
                    self.cfg.goal_max_dist_m,
                )
            else:
                self.goal = self.map.sample_reachable_goal(
                    self.rng,
                    self.start,
                    min_dist_m=self.cfg.goal_min_dist_m,
                    max_dist_m=self.cfg.goal_max_dist_m,
                )
        else:
            self.goal = goal

        if self.cfg.use_geodesic_progress:
            self._goal_cost_field = self._build_goal_cost_field()
        else:
            self._goal_cost_field = None
        self._goal_dist_field = self._compute_goal_obs_field()

        self.pos = start
        if self.cfg.reward_mode in ("paper", "paper_esdf"):
            self.prev_dist = self._euclidean_goal_distance(self.pos)
        else:
            self.prev_dist = self._goal_distance(self.pos)
        self.prev_esdf = self.map.guidance_esdf_at(self.pos[0], self.pos[1])
        self.prev_action = None
        self._build_obs_static()
        return self._make_obs()

    def _make_obs(self) -> np.ndarray:
        if self._obs_static is None:
            self._build_obs_static()
        obs = self._obs_static.copy()
        obs[4, self.pos[1], self.pos[0]] = 1.0
        return obs

    def _goal_distance(self, pos: GridIndex) -> float:
        if self.cfg.use_geodesic_progress and self._goal_cost_field is not None:
            val = float(self._goal_cost_field[pos[1], pos[0]])
            if np.isfinite(val):
                return val
        return self._euclidean_goal_distance(pos)

    def _euclidean_goal_distance(self, pos: GridIndex) -> float:
        dx = pos[0] - self.goal[0]
        dy = pos[1] - self.goal[1]
        return float(np.hypot(dx, dy) * self.map.cfg.resolution)

    def _is_goal(self, pos: GridIndex) -> bool:
        dx = abs(pos[0] - self.goal[0])
        dy = abs(pos[1] - self.goal[1])
        return max(dx, dy) <= self.cfg.goal_tolerance

    def _turn_penalty(self, action_i: int) -> float:
        if self.prev_action is None:
            return 0.0
        pdx, pdy = DIRS[int(self.prev_action)]
        dx, dy = DIRS[int(action_i)]
        prev_norm = max(float(np.hypot(pdx, pdy)), 1e-6)
        curr_norm = max(float(np.hypot(dx, dy)), 1e-6)
        cos_theta = float(np.clip((pdx * dx + pdy * dy) / (prev_norm * curr_norm), -1.0, 1.0))
        angle_ratio = float(np.arccos(cos_theta) / np.pi)
        return float(self.cfg.turn_penalty) * angle_ratio

    def _action_smooth_penalty(self, action_i: int) -> float:
        if self.prev_action is None:
            return 0.0
        pdx, pdy = DIRS[int(self.prev_action)]
        dx, dy = DIRS[int(action_i)]
        diff_sq = float((dx - pdx) * (dx - pdx) + (dy - pdy) * (dy - pdy))
        return float(self.cfg.action_smooth_weight) * (diff_sq / 4.0)

    def _paper_heading_term(self, prev_pos: GridIndex, curr_pos: GridIndex) -> float:
        mv_x = float(curr_pos[0] - prev_pos[0])
        mv_y = float(curr_pos[1] - prev_pos[1])
        gv_x = float(self.goal[0] - curr_pos[0])
        gv_y = float(self.goal[1] - curr_pos[1])
        mv_norm = float(np.hypot(mv_x, mv_y))
        gv_norm = float(np.hypot(gv_x, gv_y))
        if mv_norm <= 1e-6 or gv_norm <= 1e-6:
            return 0.0
        cos_theta = float(np.clip((mv_x * gv_x + mv_y * gv_y) / (mv_norm * gv_norm), -1.0, 1.0))
        dev_angle = float(np.arccos(cos_theta))
        return -abs(float(self.cfg.paper_heading_penalty)) * float(np.sin(dev_angle))

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, float]]:
        info: Dict[str, float] = {}
        self.steps += 1
        action_i = int(action)
        if self.cfg.safe_action_filter:
            action_i, nx, ny, filtered = self._pick_safe_action(action_i)
            if filtered:
                info["action_filtered"] = 1.0
        else:
            dx, dy = DIRS[action_i]
            nx = self.pos[0] + dx
            ny = self.pos[1] + dy

        if not self.map.in_bounds(nx, ny) or not self.map.is_free(nx, ny):
            reward = -float(self.cfg.collision_penalty)
            info["collision"] = 1.0
            self.prev_action = int(action_i)
            return self._make_obs(), reward, True, info

        prev_pos = self.pos
        self.pos = (nx, ny)
        if self.cfg.reward_mode in ("paper", "paper_esdf"):
            dist = self._euclidean_goal_distance(self.pos)
        else:
            dist = self._goal_distance(self.pos)
        progress = self.prev_dist - dist
        self.prev_dist = dist

        esdf_val = self.map.guidance_esdf_at(nx, ny)
        obstacle_danger = 0.0
        pref = max(float(self.cfg.clearance_pref_m), float(self.map.cfg.clearance))
        if self.cfg.clearance_weight != 0.0:
            if self.cfg.clearance_mode == "band":
                band = max(float(self.cfg.clearance_band_m), 1e-6)
                safe_dist = pref + band
                if esdf_val < safe_dist:
                    obstacle_danger = float(np.clip((safe_dist - esdf_val) / band, 0.0, 1.0))
            elif self.cfg.clearance_mode == "exp":
                esdf_eff = min(float(esdf_val), float(self._clearance_clip))
                obstacle_danger = float(np.exp(-esdf_eff))
            else:
                tau = max(float(self.cfg.clearance_tau_m), 1e-6)
                obstacle_danger = self._softplus((pref - float(esdf_val)) / tau)

        repulsive = 0.0
        if self.cfg.repulsive_weight != 0.0:
            repulsive = 1.0 / max(float(esdf_val), float(self.cfg.repulsive_eps))

        safety_bonus = 0.0
        if self.cfg.safety_bonus_weight != 0.0:
            sigma = max(float(self.cfg.safety_bonus_sigma_m), 1e-6)
            clearance_margin = max(float(esdf_val) - pref, 0.0)
            safety_bonus = 1.0 - float(np.exp(-clearance_margin / sigma))

        if self.cfg.reward_mode in ("paper", "paper_esdf"):
            if float(esdf_val) <= float(self.cfg.paper_collision_dist_m):
                reward = -float(self.cfg.collision_penalty)
                info["collision"] = 1.0
                self.prev_esdf = esdf_val
                self.prev_action = int(action_i)
                return self._make_obs(), reward, True, info

            reward = float(self.cfg.progress_weight) * progress + self._paper_heading_term(prev_pos, self.pos)

            if self.cfg.reward_mode == "paper_esdf":
                reward -= float(self.cfg.clearance_weight) * obstacle_danger

            if info.get("action_filtered", 0.0) > 0.0 and self.cfg.unsafe_action_penalty > 0.0:
                reward -= float(self.cfg.unsafe_action_penalty)

            done = False
            if dist <= float(self.cfg.paper_goal_dist_m):
                reward += float(self.cfg.goal_reward)
                done = True
                info["reached_goal"] = 1.0
            elif self.steps >= self.max_steps:
                done = True
                info["timeout"] = 1.0

            self.prev_esdf = esdf_val
            self.prev_action = int(action_i)
            return self._make_obs(), reward, done, info

        turn_pen = self._turn_penalty(action_i)
        smooth_pen = self._action_smooth_penalty(action_i)

        reward = (
            float(self.cfg.progress_weight) * progress
            - float(self.cfg.potential_weight) * dist
            - float(self.cfg.repulsive_weight) * repulsive
            - float(self.cfg.clearance_weight) * obstacle_danger
            + float(self.cfg.safety_bonus_weight) * safety_bonus
            - float(self.cfg.step_penalty)
            - turn_pen
            - smooth_pen
        )
        if info.get("action_filtered", 0.0) > 0.0 and self.cfg.unsafe_action_penalty > 0.0:
            reward -= float(self.cfg.unsafe_action_penalty)

        done = False
        if self._is_goal(self.pos):
            reward += float(self.cfg.goal_reward)
            done = True
            info["reached_goal"] = 1.0
        elif self.steps >= self.max_steps:
            done = True
            info["timeout"] = 1.0

        self.prev_esdf = esdf_val
        self.prev_action = int(action_i)
        return self._make_obs(), reward, done, info
