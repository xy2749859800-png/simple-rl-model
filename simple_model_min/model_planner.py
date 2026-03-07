from __future__ import annotations

import os
from typing import List, Optional, Tuple

import numpy as np
from esdf_map import ESDFConfig, ESDFMap, GridIndex, WorldPoint


DIRS: List[GridIndex] = [
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
    (-1, -1),
    (-1, 1),
    (1, -1),
    (1, 1),
]


class ModelPlanner:
    def __init__(
        self,
        cfg: Optional[ESDFConfig] = None,
        model_path: Optional[str] = None,
        device: str = "cpu",
        max_steps: int = 1200,
        waypoint_stride: int = 2,
        point_spacing: float = 0.1,
        smooth: bool = True,
        smooth_iters: int = 1,
        smooth_alpha: float = 0.25,
    ) -> None:
        self.cfg = cfg or ESDFConfig()
        self.esdf_map = ESDFMap.from_npy(self.cfg)
        self.device = device
        self.max_steps = int(max_steps)
        self.waypoint_stride = int(max(1, waypoint_stride))
        self.point_spacing = float(point_spacing)
        self.smooth = bool(smooth)
        self.smooth_iters = int(max(0, smooth_iters))
        self.smooth_alpha = float(smooth_alpha)

        self.model_path = model_path or os.path.join(os.path.dirname(__file__), "path_model.pt")
        self.model = None
        self._backend = None
        self._session = None
        self._input_name = None
        self._output_name = None
        self._load_model()

        self._base = np.stack([self.esdf_map.esdf_norm, self.esdf_map.obstacle_mask], axis=0).astype(np.float32)

    def _load_model(self) -> None:
        onnx_path = self.model_path
        if not onnx_path.endswith(".onnx"):
            alt = os.path.join(os.path.dirname(self.model_path), "path_model.onnx")
            if os.path.exists(alt):
                onnx_path = alt

        if onnx_path.endswith(".onnx") and os.path.exists(onnx_path):
            try:
                import onnxruntime as ort
            except Exception as exc:
                print(f"[planner] onnxruntime not available: {exc}")
            else:
                self._session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
                self._input_name = self._session.get_inputs()[0].name
                self._output_name = self._session.get_outputs()[0].name
                self._backend = "onnx"
                print(f"[planner] using ONNX model: {onnx_path}")
                return

        if not os.path.exists(self.model_path):
            print(f"[planner] model not found: {self.model_path}.")
            return

        try:
            import torch
        except Exception as exc:
            print(f"[planner] torch not available: {exc}.")
            return

        from path_model import PathPolicyNet

        self.model = PathPolicyNet()
        payload = torch.load(self.model_path, map_location=self.device)
        state = payload.get("state_dict", payload)
        self.model.load_state_dict(state)
        self.model.to(self.device)
        self.model.eval()
        self._backend = "torch"

    def _build_input_numpy(self, start: GridIndex, goal: GridIndex, cur: GridIndex) -> np.ndarray:
        h, w = self.esdf_map.h, self.esdf_map.w
        inp = np.zeros((1, 5, h, w), dtype=np.float32)
        inp[0, 0:2] = self._base
        inp[0, 2, start[1], start[0]] = 1.0
        inp[0, 3, goal[1], goal[0]] = 1.0
        inp[0, 4, cur[1], cur[0]] = 1.0
        return inp

    def _predict_logits(self, start: GridIndex, goal: GridIndex, cur: GridIndex) -> Optional[np.ndarray]:
        if self._backend == "onnx" and self._session is not None:
            inp = self._build_input_numpy(start, goal, cur)
            outputs = self._session.run([self._output_name], {self._input_name: inp})
            return outputs[0][0]
        if self._backend == "torch" and self.model is not None:
            import torch

            inp = torch.from_numpy(self._build_input_numpy(start, goal, cur)).to(self.device)
            with torch.no_grad():
                logits = self.model(inp).cpu().numpy()[0]
            return logits
        return None

    def _plan_with_model(self, start: GridIndex, goal: GridIndex) -> Optional[List[GridIndex]]:
        if self._backend is None:
            return None
        path: List[GridIndex] = [start]
        visited = {start}
        cur = start

        for _ in range(self.max_steps):
            if cur == goal:
                return path
            logits = self._predict_logits(start, goal, cur)
            if logits is None:
                return None
            probs = np.exp(logits - np.max(logits))
            probs = probs / np.sum(probs)
            order = np.argsort(-probs)
            next_cell = None
            for idx in order:
                dx, dy = DIRS[int(idx)]
                nx, ny = cur[0] + dx, cur[1] + dy
                if not self.esdf_map.is_free(nx, ny):
                    continue
                cand = (nx, ny)
                next_cell = cand
                break
            if next_cell is None or next_cell in visited:
                return None
            path.append(next_cell)
            visited.add(next_cell)
            cur = next_cell
        return None

    def _densify_path(self, path: List[WorldPoint]) -> List[WorldPoint]:
        if not path or self.point_spacing <= 0:
            return path
        dense: List[WorldPoint] = [path[0]]
        for i in range(1, len(path)):
            x0, y0 = path[i - 1]
            x1, y1 = path[i]
            dx = x1 - x0
            dy = y1 - y0
            dist = float(np.hypot(dx, dy))
            if dist <= 1e-6:
                continue
            steps = max(1, int(np.ceil(dist / self.point_spacing)))
            for j in range(1, steps + 1):
                t = float(j) / float(steps)
                dense.append((x0 + dx * t, y0 + dy * t))
        return dense

    def _chaikin(self, path: List[WorldPoint]) -> List[WorldPoint]:
        if len(path) < 3:
            return path
        alpha = self.smooth_alpha
        new_path: List[WorldPoint] = [path[0]]
        for i in range(len(path) - 1):
            p0 = np.array(path[i], dtype=np.float32)
            p1 = np.array(path[i + 1], dtype=np.float32)
            q = (1.0 - alpha) * p0 + alpha * p1
            r = alpha * p0 + (1.0 - alpha) * p1
            new_path.append((float(q[0]), float(q[1])))
            new_path.append((float(r[0]), float(r[1])))
        new_path.append(path[-1])
        return new_path

    def _path_is_safe(self, path: List[WorldPoint]) -> bool:
        if not path:
            return False
        step = max(self.esdf_map.cfg.resolution * 0.5, 1e-3)
        for i in range(1, len(path)):
            x0, y0 = path[i - 1]
            x1, y1 = path[i]
            dx = x1 - x0
            dy = y1 - y0
            dist = float(np.hypot(dx, dy))
            samples = max(1, int(np.ceil(dist / step)))
            for j in range(samples + 1):
                t = float(j) / float(samples)
                x = x0 + dx * t
                y = y0 + dy * t
                ix, iy = self.esdf_map.world_to_grid(x, y)
                if not self.esdf_map.is_free(ix, iy):
                    return False
        return True

    def plan_world(self, start_xy: WorldPoint, goal_xy: WorldPoint) -> List[WorldPoint]:
        start = self.esdf_map.world_to_grid(start_xy[0], start_xy[1])
        goal = self.esdf_map.world_to_grid(goal_xy[0], goal_xy[1])

        if not self.esdf_map.in_bounds(start[0], start[1]) or not self.esdf_map.in_bounds(goal[0], goal[1]):
            raise ValueError("Start/goal out of map bounds.")
        if not self.esdf_map.is_free(start[0], start[1]) or not self.esdf_map.is_free(goal[0], goal[1]):
            raise ValueError("Start/goal in obstacle per ESDF clearance.")

        path = self._plan_with_model(start, goal)
        if not path:
            raise RuntimeError("Path planning failed.")
        world_path = self.esdf_map.path_to_world(path, stride=self.waypoint_stride)
        dense_path = self._densify_path(world_path)
        if not self.smooth or self.smooth_iters == 0:
            return dense_path
        smooth_path = dense_path
        for _ in range(self.smooth_iters):
            smooth_path = self._chaikin(smooth_path)
        if self._path_is_safe(smooth_path):
            return smooth_path
        return dense_path
