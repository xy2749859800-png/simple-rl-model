from __future__ import annotations

import argparse
import math
import time
import os
import re
from collections import deque
from typing import Deque, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from esdf_map import ESDFConfig, ESDFMap
from path_model import PathPolicyNet
from rl_env import ESDFRLEnv, RLEnvConfig

GymESDFEnv = None
try:
    import gymnasium as gym
    _GYMNASIUM = True
except Exception:
    try:
        import gym  # type: ignore
    except Exception:
        gym = None
    _GYMNASIUM = False

if gym is not None:
    class GymESDFEnv(gym.Env):
        def __init__(self, cfg: RLEnvConfig, esdf_cfg: ESDFConfig) -> None:
            super().__init__()
            self._env = ESDFRLEnv(cfg, esdf_cfg=esdf_cfg)
            c, h, w = self._env.obs_shape
            self.observation_space = gym.spaces.Box(
                low=0.0,
                high=1.0,
                shape=(c, h, w),
                dtype=np.float32,
            )
            self.action_space = gym.spaces.Discrete(8)

        def reset(self, *, seed: int | None = None, options: dict | None = None):
            if seed is not None:
                self._env.rng.seed(seed)
            obs = self._env.reset()
            if _GYMNASIUM:
                return obs, {}
            return obs

        def step(self, action):
            action_i = int(np.asarray(action).item())
            obs, reward, done, info = self._env.step(action_i)
            if _GYMNASIUM:
                terminated = bool(info.get("reached_goal", 0.0) or info.get("collision", 0.0))
                truncated = bool(info.get("timeout", 0.0))
                return obs, float(reward), terminated, truncated, info
            return obs, float(reward), bool(done), info

        @property
        def last_distance(self) -> float:
            return float(self._env.prev_dist)


class ActorCriticNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        base = PathPolicyNet()
        self.features = base.features
        self.policy_head = base.head
        # Value head shares the same conv features as the policy.
        self.value_head = nn.Linear(base.head.in_features, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feats = self.features(x).flatten(1)
        logits = self.policy_head(feats)
        value = self.value_head(feats).squeeze(-1)
        return logits, value


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--esdf", type=str, default=None, help="Path to ESDF map (.npy or preprocessed .npz).")
    ap.add_argument("--esdf-list", type=str, default=None)
    ap.add_argument("--start-x", type=float, default=2.0)
    ap.add_argument("--start-y", type=float, default=2.0)
    ap.add_argument("--out", type=str, default=os.path.join(os.path.dirname(__file__), "path_model.pt"))
    ap.add_argument("--onnx-out", type=str, default=os.path.join(os.path.dirname(__file__), "path_model.onnx"))
    ap.add_argument("--no-onnx", action="store_true")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--obs-preserve-below", type=float, default=0.5)
    ap.add_argument("--obs-soft-gain", type=float, default=1.0)
    ap.add_argument("--obs-soft-scale", type=float, default=0.7)
    ap.add_argument("--obs-hard-clip", type=float, default=0.0)
    ap.add_argument("--tsdf-clip", type=float, default=0.0)
    ap.add_argument("--tsdf-log-scale", type=float, default=0.0)
    ap.add_argument("--guidance-smooth-iters", type=int, default=0)
    ap.add_argument("--guidance-smooth-alpha", type=float, default=0.25)
    ap.add_argument("--backend", choices=["native", "sb3"], default="native")
    ap.add_argument("--sb3-n-envs", type=int, default=4)
    ap.add_argument("--sb3-vec", choices=["auto", "dummy", "subproc"], default="auto")
    ap.add_argument("--sb3-eval-freq", type=int, default=10000)
    ap.add_argument("--sb3-eval-episodes", type=int, default=5)
    ap.add_argument("--sb3-save-best-every", type=int, default=100000)
    ap.add_argument("--sb3-log-every", type=int, default=5000)
    ap.add_argument("--sb3-checkpoint-every", type=int, default=100000)
    ap.add_argument("--sb3-checkpoint-dir", type=str, default=None)
    ap.add_argument("--sb3-warm-start-from", type=str, default=None)
    ap.add_argument("--sb3-warm-start-step", type=int, default=300000)
    ap.add_argument("--total-steps", type=int, default=2000000)
    ap.add_argument("--rollout", type=int, default=32)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--value-coef", type=float, default=0.5)
    ap.add_argument("--entropy-coef", type=float, default=0.05)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--ppo-epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=256)
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ap.add_argument("--log-every", type=int, default=5000)
    ap.add_argument("--reward-window", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--goal-tolerance", type=int, default=2)
    ap.add_argument("--goal-min-dist", type=float, default=2.0)
    ap.add_argument("--goal-near-max", type=float, default=4.0)
    ap.add_argument("--curriculum-steps", type=int, default=100000)
    ap.add_argument(
        "--distance-plot",
        type=str,
        default=os.path.join(os.path.dirname(__file__), "distance_plot.png"),
    )
    ap.add_argument("--progress-weight", type=float, default=1.6)
    ap.add_argument("--no-geodesic-progress", action="store_true")
    ap.add_argument("--geodesic-safety-weight", type=float, default=0.35)
    ap.add_argument("--geodesic-safety-sigma", type=float, default=0.5)
    ap.add_argument("--clearance-weight", type=float, default=0.12)
    ap.add_argument("--clearance-mode", choices=["softplus", "band", "exp"], default="softplus")
    ap.add_argument("--clearance-pref", type=float, default=0.55)
    ap.add_argument("--clearance-tau", type=float, default=0.12)
    ap.add_argument("--clearance-band", type=float, default=0.6)
    ap.add_argument("--clearance-grad-weight", type=float, default=0.1)
    ap.add_argument("--safety-bonus-weight", type=float, default=0.02)
    ap.add_argument("--safety-bonus-sigma", type=float, default=0.6)
    ap.add_argument("--turn-penalty", type=float, default=0.08)
    ap.add_argument("--action-smooth-weight", type=float, default=0.03)
    ap.add_argument("--step-penalty", type=float, default=0.08)
    ap.add_argument("--collision-penalty", type=float, default=5.0)
    ap.add_argument("--goal-reward", type=float, default=20.0)
    ap.add_argument("--reward-mode", choices=["paper", "paper_esdf", "legacy"], default="paper_esdf")
    ap.add_argument("--paper-collision-dist", type=float, default=0.5)
    ap.add_argument("--paper-goal-dist", type=float, default=1.0)
    ap.add_argument("--paper-heading-penalty", type=float, default=0.2)
    ap.add_argument("--clearance-clip", type=float, default=None)
    ap.add_argument("--seed", type=int, default=7)
    return ap.parse_args()

def _rotate_if_exists(path: str, prefix: str = "old_") -> None:
    if not path or not os.path.exists(path):
        return
    folder, name = os.path.split(path)
    old_path = os.path.join(folder, f"{prefix}{name}") if folder else f"{prefix}{name}"
    if os.path.exists(old_path):
        os.remove(old_path)
    os.replace(path, old_path)


def _save_best_policy(path: str, policy: PathPolicyNet, score: float) -> None:
    if not path:
        return
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    _rotate_if_exists(path)
    torch.save({"state_dict": policy.state_dict(), "score": float(score)}, path)
    print(f"[rl] saved best policy to {path} (score={score:.3f})")


def _export_onnx(policy: PathPolicyNet, onnx_path: str, input_hw: Tuple[int, int]) -> None:
    folder = os.path.dirname(onnx_path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    _rotate_if_exists(onnx_path)
    policy = policy.cpu().eval()
    h, w = input_hw
    dummy = torch.zeros((1, 5, h, w), dtype=torch.float32, device="cpu")
    torch.onnx.export(
        policy,
        dummy,
        onnx_path,
        input_names=["input"],
        output_names=["logits"],
        opset_version=11,
        dynamic_axes={"input": {0: "B"}, "logits": {0: "B"}},
    )
    print(f"[rl] exported onnx to {onnx_path}")


def _save_distance_plot(path: str, distances: Deque[float] | list[float]) -> None:
    if not path or not distances:
        return
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[rl] distance plot skipped: {exc}")
        return

    values = np.asarray(distances, dtype=np.float32)
    theta = np.linspace(0.0, 2.0 * np.pi, num=len(values), endpoint=False)

    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, projection="polar")
    ax.scatter(theta, values, s=8, alpha=0.6)
    ax.set_title("Distance to goal (last episode)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[rl] saved distance plot to {path}")


def _export_sb3_policy(
    policy: object,
    out_path: str,
    onnx_path: str,
    input_hw: Tuple[int, int],
    score: float | None = None,
    export_onnx: bool = True,
) -> None:
    if policy is None:
        return
    if not hasattr(policy, "features_extractor") or not hasattr(policy, "action_net"):
        raise ValueError("SB3 policy does not expose features_extractor/action_net.")
    export_model = PathPolicyNet()
    export_model.features.load_state_dict(policy.features_extractor.features.state_dict())
    export_model.head.load_state_dict(policy.action_net.state_dict())
    _save_best_policy(out_path, export_model, score if score is not None else 0.0)
    if export_onnx:
        _export_onnx(export_model, onnx_path, input_hw)


def _collect_sb3_distances(policy: object, cfg: RLEnvConfig, esdf_cfg: ESDFConfig) -> list[float]:
    if GymESDFEnv is None:
        return []
    env = GymESDFEnv(cfg, esdf_cfg)
    obs = env.reset()
    if _GYMNASIUM:
        obs = obs[0]
    distances: list[float] = []
    done = False
    while not done:
        action, _ = policy.predict(obs, deterministic=True)
        if _GYMNASIUM:
            obs, _, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)
        else:
            obs, _, done, _ = env.step(action)
        distances.append(env.last_distance)
        if len(distances) >= cfg.max_steps:
            break
    return distances


def _resolve_sb3_warm_start_path(
    explicit_path: Optional[str],
    checkpoint_dir: Optional[str],
    target_step: int,
) -> Optional[str]:
    if explicit_path:
        if not os.path.exists(explicit_path):
            raise FileNotFoundError(f"--sb3-warm-start-from not found: {explicit_path}")
        return explicit_path
    if not checkpoint_dir or not os.path.isdir(checkpoint_dir):
        return None

    pat = re.compile(r".*_(\d+)_steps\.zip$")
    candidates: list[tuple[int, str]] = []
    for name in os.listdir(checkpoint_dir):
        m = pat.match(name)
        if m is None:
            continue
        step = int(m.group(1))
        candidates.append((step, os.path.join(checkpoint_dir, name)))
    if not candidates:
        return None

    target = max(0, int(target_step))
    not_after = [item for item in candidates if item[0] <= target]
    if not_after:
        best = max(not_after, key=lambda x: x[0])
    else:
        best = min(candidates, key=lambda x: abs(x[0] - target))
    return best[1]


def _train_with_sb3(args: argparse.Namespace, cfg: RLEnvConfig, esdf_cfg: ESDFConfig) -> None:
    if GymESDFEnv is None:
        raise ImportError("gym or gymnasium is required for SB3 training.")
    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
        from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
        from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
    except Exception as exc:
        raise ImportError(f"stable_baselines3 is required for SB3 training: {exc}") from exc

    class TrainLogCallback(BaseCallback):
        def __init__(self, log_every: int) -> None:
            super().__init__()
            self.log_every = int(log_every)
            self._last_t = 0.0
            self._last_step = 0

        def _on_training_start(self) -> None:
            self._last_t = time.perf_counter()
            self._last_step = int(self.num_timesteps)

        def _on_step(self) -> bool:
            if self.log_every <= 0:
                return True
            if (self.num_timesteps - self._last_step) < self.log_every:
                return True
            now_t = time.perf_counter()
            elapsed = max(now_t - self._last_t, 1e-6)
            fps = (self.num_timesteps - self._last_step) / elapsed
            print(f"[sb3] step={self.num_timesteps} fps={fps:.1f}")
            self._last_t = now_t
            self._last_step = int(self.num_timesteps)
            return True

    class PathFeaturesExtractor(BaseFeaturesExtractor):
        def __init__(self, observation_space, base: int = 32) -> None:
            super().__init__(observation_space, features_dim=base * 4)
            self.features = PathPolicyNet(in_channels=observation_space.shape[0], base=base).features

        def forward(self, obs: torch.Tensor) -> torch.Tensor:
            return self.features(obs).flatten(1)

    class SuccessRateEvalCallback(BaseCallback):
        def __init__(
            self,
            eval_env: GymESDFEnv,
            eval_freq: int,
            n_eval_episodes: int,
            best_model_save_path: str,
            deterministic: bool = True,
            verbose: int = 1,
        ) -> None:
            super().__init__(verbose=verbose)
            self.eval_env = eval_env
            self.eval_freq = int(eval_freq)
            self.n_eval_episodes = max(1, int(n_eval_episodes))
            self.best_model_save_path = best_model_save_path
            self.best_model_path = os.path.join(best_model_save_path, "best_model.zip")
            self.deterministic = bool(deterministic)
            self.best_success_rate = -float("inf")
            self.best_mean_reward = -float("inf")
            self.last_success_rate = 0.0
            self.last_mean_reward = 0.0
            os.makedirs(self.best_model_save_path, exist_ok=True)

        def _evaluate(self) -> Tuple[float, float]:
            rewards: list[float] = []
            successes = 0
            for _ in range(self.n_eval_episodes):
                obs = self.eval_env.reset()
                if _GYMNASIUM:
                    obs = obs[0]
                done = False
                ep_reward = 0.0
                info: dict = {}
                while not done:
                    action, _ = self.model.predict(obs, deterministic=self.deterministic)
                    if _GYMNASIUM:
                        obs, reward, terminated, truncated, info = self.eval_env.step(action)
                        done = bool(terminated or truncated)
                    else:
                        obs, reward, done, info = self.eval_env.step(action)
                    ep_reward += float(reward)
                rewards.append(ep_reward)
                if float(info.get("reached_goal", 0.0)) > 0.0:
                    successes += 1
            mean_reward = float(np.mean(rewards)) if rewards else 0.0
            success_rate = float(successes) / float(max(len(rewards), 1))
            return mean_reward, success_rate

        def _on_step(self) -> bool:
            if self.eval_freq <= 0 or self.num_timesteps % self.eval_freq != 0:
                return True
            mean_reward, success_rate = self._evaluate()
            self.last_mean_reward = mean_reward
            self.last_success_rate = success_rate
            print(
                f"[sb3-eval] step={self.num_timesteps} "
                f"success={success_rate:.3f} mean_reward={mean_reward:.3f}"
            )
            improved = (
                success_rate > (self.best_success_rate + 1e-8)
                or (
                    abs(success_rate - self.best_success_rate) <= 1e-8
                    and mean_reward > (self.best_mean_reward + 1e-8)
                )
            )
            if improved:
                self.best_success_rate = success_rate
                self.best_mean_reward = mean_reward
                self.model.save(self.best_model_path)
                print(
                    f"[sb3-eval] new best: success={success_rate:.3f} "
                    f"mean_reward={mean_reward:.3f} -> {self.best_model_path}"
                )
            return True

    def make_env(rank: int):
        env_cfg = RLEnvConfig(**{**cfg.__dict__, "seed": cfg.seed + rank})
        return GymESDFEnv(env_cfg, esdf_cfg)

    n_envs = max(1, int(args.sb3_n_envs))
    env_fns = [lambda r=rank: make_env(r) for rank in range(n_envs)]
    if args.sb3_vec == "subproc" or (args.sb3_vec == "auto" and n_envs > 1):
        vec_env = SubprocVecEnv(env_fns, start_method="spawn")
    else:
        vec_env = DummyVecEnv(env_fns)

    policy_kwargs = dict(
        features_extractor_class=PathFeaturesExtractor,
        features_extractor_kwargs=dict(base=32),
        net_arch=[dict(pi=[], vf=[])],
        normalize_images=False,
    )

    model = PPO(
        "CnnPolicy",
        vec_env,
        n_steps=int(args.rollout),
        batch_size=int(args.minibatch),
        n_epochs=int(args.ppo_epochs),
        gamma=float(args.gamma),
        gae_lambda=float(args.gae_lambda),
        learning_rate=float(args.lr),
        clip_range=float(args.clip_eps),
        ent_coef=float(args.entropy_coef),
        vf_coef=float(args.value_coef),
        max_grad_norm=float(args.max_grad_norm),
        device=args.device,
        policy_kwargs=policy_kwargs,
        verbose=1,
    )

    checkpoint_dir = args.sb3_checkpoint_dir
    if not checkpoint_dir:
        checkpoint_dir = os.path.join(os.path.dirname(args.out), "sb3_checkpoints")

    warm_start_path = _resolve_sb3_warm_start_path(
        args.sb3_warm_start_from,
        checkpoint_dir,
        int(args.sb3_warm_start_step),
    )
    if warm_start_path:
        print(f"[sb3] warm-start policy weights from: {warm_start_path}")
        warm_model = PPO.load(warm_start_path, device=args.device)
        model.policy.load_state_dict(warm_model.policy.state_dict(), strict=True)
        del warm_model

    map_for_export = ESDFMap.from_npy(esdf_cfg)
    input_hw = (map_for_export.h, map_for_export.w)

    class BestExportCallback(BaseCallback):
        def __init__(
            self,
            save_every: int,
            eval_callback: SuccessRateEvalCallback | None,
            out_path: str,
            onnx_path: str,
            input_hw: Tuple[int, int],
            export_onnx: bool,
        ) -> None:
            super().__init__()
            self.save_every = int(save_every)
            self.eval_callback = eval_callback
            self.out_path = out_path
            self.onnx_path = onnx_path
            self.input_hw = input_hw
            self.export_onnx = export_onnx
            self._warned = False

        def _on_step(self) -> bool:
            if self.save_every <= 0 or self.num_timesteps % self.save_every != 0:
                return True
            if self.eval_callback is None or not getattr(self.eval_callback, "best_model_save_path", None):
                if not self._warned:
                    print("[sb3] best model not available; enable --sb3-eval-freq to save best.")
                    self._warned = True
                return True
            best_path = os.path.join(self.eval_callback.best_model_save_path, "best_model.zip")
            if not os.path.exists(best_path):
                return True
            best_model = PPO.load(best_path, device=self.model.device)
            score = float(getattr(self.eval_callback, "best_success_rate", 0.0))
            _export_sb3_policy(
                best_model.policy,
                self.out_path,
                self.onnx_path,
                self.input_hw,
                score,
                export_onnx=self.export_onnx,
            )
            return True

    best_score = None
    eval_callback = None
    if args.sb3_eval_freq > 0:
        eval_dir = os.path.join(os.path.dirname(args.out), "sb3_eval")
        os.makedirs(eval_dir, exist_ok=True)
        eval_env = GymESDFEnv(cfg, esdf_cfg)
        eval_callback = SuccessRateEvalCallback(
            eval_env,
            best_model_save_path=eval_dir,
            eval_freq=int(args.sb3_eval_freq),
            n_eval_episodes=int(args.sb3_eval_episodes),
            deterministic=True,
            verbose=1,
        )
        callbacks = [eval_callback]
    else:
        callbacks = []

    if int(args.sb3_log_every) > 0:
        callbacks.append(TrainLogCallback(int(args.sb3_log_every)))

    if int(args.sb3_checkpoint_every) > 0:
        os.makedirs(checkpoint_dir, exist_ok=True)
        save_freq_calls = max(1, int(args.sb3_checkpoint_every) // max(n_envs, 1))
        callbacks.append(
            CheckpointCallback(
                save_freq=save_freq_calls,
                save_path=checkpoint_dir,
                name_prefix="ppo_ckpt",
                save_replay_buffer=False,
                save_vecnormalize=False,
            )
        )
        print(
            f"[sb3] checkpoint enabled: every ~{int(args.sb3_checkpoint_every)} steps "
            f"-> {checkpoint_dir}"
        )

    if int(args.sb3_save_best_every) > 0:
        callbacks.append(
            BestExportCallback(
                args.sb3_save_best_every,
                eval_callback,
                args.out,
                args.onnx_out,
                input_hw,
                export_onnx=not args.no_onnx,
            )
        )

    log_interval = None
    if int(args.sb3_log_every) > 0 and int(args.rollout) > 0:
        log_interval = max(1, int(math.ceil(float(args.sb3_log_every) / float(args.rollout))))

    callback = CallbackList(callbacks) if callbacks else None
    learn_kwargs = {}
    if callback is not None:
        learn_kwargs["callback"] = callback
    if log_interval is not None:
        learn_kwargs["log_interval"] = log_interval
    model.learn(total_timesteps=int(args.total_steps), **learn_kwargs)

    if eval_callback is not None:
        if np.isfinite(float(eval_callback.best_success_rate)):
            best_score = float(eval_callback.best_success_rate)
        best_path = os.path.join(eval_dir, "best_model.zip")
        if os.path.exists(best_path):
            model = PPO.load(best_path, env=vec_env, device=args.device)

    _export_sb3_policy(
        model.policy,
        args.out,
        args.onnx_out,
        (map_for_export.h, map_for_export.w),
        best_score,
        export_onnx=not args.no_onnx,
    )
    distances = _collect_sb3_distances(model.policy, cfg, esdf_cfg)
    _save_distance_plot(args.distance_plot, distances)


def main() -> None:
    args = parse_args()
    esdf_paths = None
    if args.esdf_list:
        with open(args.esdf_list, "r", encoding="utf-8") as f:
            esdf_paths = [line.strip() for line in f if line.strip()]
    if (args.start_x is None) ^ (args.start_y is None):
        raise ValueError("Both --start-x and --start-y must be set together.")
    start_world = None
    if args.start_x is not None and args.start_y is not None:
        start_world = (float(args.start_x), float(args.start_y))
    goal_max_dist = args.goal_near_max if args.curriculum_steps > 0 else None
    cfg = RLEnvConfig(
        esdf_path=args.esdf,
        esdf_paths=esdf_paths,
        start_world=start_world,
        max_steps=args.max_steps,
        goal_tolerance=args.goal_tolerance,
        goal_min_dist_m=args.goal_min_dist,
        goal_max_dist_m=goal_max_dist,
        progress_weight=args.progress_weight,
        use_geodesic_progress=not args.no_geodesic_progress,
        geodesic_safety_weight=args.geodesic_safety_weight,
        geodesic_safety_sigma_m=args.geodesic_safety_sigma,
        clearance_weight=args.clearance_weight,
        clearance_mode=args.clearance_mode,
        clearance_pref_m=args.clearance_pref,
        clearance_tau_m=args.clearance_tau,
        clearance_band_m=args.clearance_band,
        clearance_grad_weight=args.clearance_grad_weight,
        safety_bonus_weight=args.safety_bonus_weight,
        safety_bonus_sigma_m=args.safety_bonus_sigma,
        turn_penalty=args.turn_penalty,
        action_smooth_weight=args.action_smooth_weight,
        step_penalty=args.step_penalty,
        collision_penalty=args.collision_penalty,
        goal_reward=args.goal_reward,
        reward_mode=args.reward_mode,
        paper_collision_dist_m=args.paper_collision_dist,
        paper_goal_dist_m=args.paper_goal_dist,
        paper_heading_penalty=args.paper_heading_penalty,
        clearance_clip=args.clearance_clip,
        seed=args.seed,
    )
    esdf_cfg = ESDFConfig(
        esdf_path=args.esdf or ESDFConfig().esdf_path,
        obs_preserve_below_m=float(args.obs_preserve_below),
        obs_soft_gain_m=float(args.obs_soft_gain),
        obs_soft_scale_m=float(args.obs_soft_scale),
        obs_hard_clip_m=None if float(args.obs_hard_clip) <= 0.0 else float(args.obs_hard_clip),
        tsdf_clip_m=None if float(args.tsdf_clip) <= 0.0 else float(args.tsdf_clip),
        tsdf_log_scale=float(args.tsdf_log_scale),
        guidance_smooth_iters=max(int(args.guidance_smooth_iters), 0),
        guidance_smooth_alpha=float(args.guidance_smooth_alpha),
    )
    if args.backend == "sb3":
        _train_with_sb3(args, cfg, esdf_cfg)
        return

    env = ESDFRLEnv(cfg, esdf_cfg=esdf_cfg)

    device = torch.device(args.device)
    # Actor-Critic policy for discrete 8-direction moves.
    net = ActorCriticNet().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)

    obs = env.reset()
    episode_reward = 0.0
    ep_rewards: Deque[float] = deque(maxlen=args.reward_window)
    best_success_rate = -float("inf")
    best_avg_reward = -float("inf")
    episode_distances: Deque[float] = deque()
    last_episode_distances: Deque[float] = deque()

    rollout = max(1, int(args.rollout))
    total_steps = int(args.total_steps)
    gamma = float(args.gamma)
    gae_lambda = float(args.gae_lambda)
    value_coef = float(args.value_coef)
    entropy_coef = float(args.entropy_coef)
    clip_eps = float(args.clip_eps)
    ppo_epochs = max(1, int(args.ppo_epochs))
    minibatch = max(1, int(args.minibatch))
    max_grad_norm = float(args.max_grad_norm)

    obs_buf = []
    actions = []
    log_probs = []
    values = []
    rewards = []
    dones = []
    reached_in_log = 0
    episodes_in_log = 0
    last_log_t = time.perf_counter()
    last_log_step = 0

    for step in range(1, total_steps + 1):
        # Sample an action from the current policy (PPO rollout data).
        with torch.no_grad():
            obs_t = torch.from_numpy(obs).unsqueeze(0).to(device)
            logits, value = net(obs_t)
            dist = Categorical(logits=logits)
            action = dist.sample()
            log_prob = dist.log_prob(action)

        next_obs, reward, done, info = env.step(int(action.item()))
        episode_distances.append(float(env.prev_dist))

        obs_buf.append(obs)
        log_probs.append(log_prob.squeeze(0).detach().cpu())
        values.append(value.squeeze(0).detach().cpu())
        rewards.append(float(reward))
        dones.append(float(done))
        actions.append(int(action.item()))

        episode_reward += reward
        if done:
            episodes_in_log += 1
            if info.get("reached_goal", 0.0) > 0:
                reached_in_log += 1
            ep_rewards.append(episode_reward)
            last_episode_distances = deque(episode_distances)
            episode_distances.clear()
            episode_reward = 0.0
            if step >= args.curriculum_steps:
                env.cfg.goal_max_dist_m = None
            else:
                env.cfg.goal_max_dist_m = args.goal_near_max
            next_obs = env.reset()

        obs = next_obs

        if step % rollout == 0:
            with torch.no_grad():
                obs_t = torch.from_numpy(obs).unsqueeze(0).to(device)
                _, next_value = net(obs_t)
                next_value = next_value.squeeze(0).detach().cpu()

            # Compute GAE advantages and returns for PPO updates.
            values_t = torch.stack(values)
            rewards_t = torch.tensor(rewards, dtype=torch.float32)
            dones_t = torch.tensor(dones, dtype=torch.float32)
            old_log_probs_t = torch.stack(log_probs)
            advantages = []
            returns = []
            gae = torch.tensor(0.0)
            for i in reversed(range(len(rewards_t))):
                mask = 1.0 - dones_t[i]
                delta = rewards_t[i] + gamma * next_value * mask - values_t[i]
                gae = delta + gamma * gae_lambda * mask * gae
                advantages.append(gae)
                returns.append(gae + values_t[i])
                next_value = values_t[i]
            advantages.reverse()
            returns.reverse()

            obs_batch = torch.from_numpy(np.stack(obs_buf))
            actions_t = torch.tensor(actions, dtype=torch.long)
            returns_t = torch.stack(returns)
            advantages_t = torch.stack(advantages)
            advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std() + 1e-8)

            batch_size = obs_batch.shape[0]
            mb = min(minibatch, batch_size)
            idxs = np.arange(batch_size)

            for _ in range(ppo_epochs):
                np.random.shuffle(idxs)
                for start_idx in range(0, batch_size, mb):
                    mb_idx = idxs[start_idx:start_idx + mb]
                    obs_mb = obs_batch[mb_idx].to(device)
                    actions_mb = actions_t[mb_idx].to(device)
                    old_log_probs_mb = old_log_probs_t[mb_idx].to(device)
                    returns_mb = returns_t[mb_idx].to(device)
                    advantages_mb = advantages_t[mb_idx].to(device)
                    logits, value = net(obs_mb)
                    dist = Categorical(logits=logits)
                    new_log_probs = dist.log_prob(actions_mb)
                    entropy = dist.entropy().mean()

                    ratio = torch.exp(new_log_probs - old_log_probs_mb)
                    surr1 = ratio * advantages_mb
                    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages_mb
                    policy_loss = -torch.min(surr1, surr2).mean()
                    value_loss = (returns_mb - value.squeeze(-1)).pow(2).mean()
                    loss = policy_loss + value_coef * value_loss - entropy_coef * entropy

                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    if max_grad_norm > 0:
                        torch.nn.utils.clip_grad_norm_(net.parameters(), max_grad_norm)
                    opt.step()

            obs_buf.clear()
            actions.clear()
            log_probs.clear()
            values.clear()
            rewards.clear()
            dones.clear()

        if step % args.log_every == 0:
            now_t = time.perf_counter()
            elapsed = max(now_t - last_log_t, 1e-6)
            fps = (step - last_log_step) / elapsed
            avg_reward = float(np.mean(ep_rewards)) if ep_rewards else 0.0
            reached_count = reached_in_log
            success_rate = (reached_in_log / episodes_in_log) if episodes_in_log > 0 else 0.0
            print(
                f"[rl] step={step} fps={fps:.1f} avg_reward={avg_reward:.3f} "
                f"episodes={len(ep_rewards)} reached={reached_count} success={success_rate:.2f}"
            )
            last_log_t = now_t
            last_log_step = step
            improved = False
            if episodes_in_log > 0:
                improved = (
                    success_rate > (best_success_rate + 1e-8)
                    or (
                        abs(success_rate - best_success_rate) <= 1e-8
                        and avg_reward > (best_avg_reward + 1e-8)
                    )
                )
            if improved:
                best_success_rate = success_rate
                best_avg_reward = avg_reward
                policy = PathPolicyNet().to(device)
                policy.features.load_state_dict(net.features.state_dict())
                policy.head.load_state_dict(net.policy_head.state_dict())
                _save_best_policy(args.out, policy, best_success_rate)
                if not args.no_onnx:
                    _export_onnx(policy, args.onnx_out, (env.map.h, env.map.w))
            reached_in_log = 0
            episodes_in_log = 0

    if not args.no_onnx and os.path.exists(args.out):
        policy = PathPolicyNet()
        ckpt = torch.load(args.out, map_location="cpu")
        state = ckpt.get("state_dict", ckpt)
        policy.load_state_dict(state)
        _export_onnx(policy, args.onnx_out, (env.map.h, env.map.w))

    final_distances = last_episode_distances or episode_distances
    _save_distance_plot(args.distance_plot, final_distances)


if __name__ == "__main__":
    main()

