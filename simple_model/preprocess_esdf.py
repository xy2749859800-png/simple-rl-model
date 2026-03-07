from __future__ import annotations

import argparse
import os

import numpy as np

from esdf_map import ESDFConfig, ESDFMap


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Raw ESDF .npy file.")
    ap.add_argument("--output", required=True, help="Output preprocessed map .npz file.")
    ap.add_argument("--resolution", type=float, default=0.2)
    ap.add_argument("--origin-x", type=float, default=None)
    ap.add_argument("--origin-y", type=float, default=None)
    ap.add_argument("--robot-radius", type=float, default=0.2)
    ap.add_argument("--obs-preserve-below", type=float, default=0.5)
    ap.add_argument("--obs-soft-gain", type=float, default=1.0)
    ap.add_argument("--obs-soft-scale", type=float, default=0.7)
    ap.add_argument("--obs-hard-clip", type=float, default=0.0)
    ap.add_argument("--tsdf-clip", type=float, default=0.0)
    ap.add_argument("--tsdf-log-scale", type=float, default=0.0)
    ap.add_argument("--guidance-smooth-iters", type=int, default=0)
    ap.add_argument("--guidance-smooth-alpha", type=float, default=0.25)
    return ap.parse_args()


def _as_scalar(value: float) -> np.ndarray:
    return np.asarray([float(value)], dtype=np.float32)


def main() -> None:
    args = parse_args()
    if not os.path.exists(args.input):
        raise FileNotFoundError(f"Input ESDF not found: {args.input}")

    raw = np.load(args.input, allow_pickle=False)
    if not isinstance(raw, np.ndarray) or raw.ndim != 2:
        raise ValueError("Input must be a 2D ESDF .npy array.")

    cfg = ESDFConfig(
        esdf_path=args.input,
        origin_x=None if args.origin_x is None else float(args.origin_x),
        origin_y=None if args.origin_y is None else float(args.origin_y),
        resolution=float(args.resolution),
        robot_radius=float(args.robot_radius),
        obs_preserve_below_m=float(args.obs_preserve_below),
        obs_soft_gain_m=float(args.obs_soft_gain),
        obs_soft_scale_m=float(args.obs_soft_scale),
        obs_hard_clip_m=None if float(args.obs_hard_clip) <= 0.0 else float(args.obs_hard_clip),
        tsdf_clip_m=None if float(args.tsdf_clip) <= 0.0 else float(args.tsdf_clip),
        tsdf_log_scale=float(args.tsdf_log_scale),
        guidance_smooth_iters=max(int(args.guidance_smooth_iters), 0),
        guidance_smooth_alpha=float(args.guidance_smooth_alpha),
    )
    esdf_map = ESDFMap(np.asarray(raw, dtype=np.float32), cfg)

    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    np.savez_compressed(
        args.output,
        esdf_raw=esdf_map.esdf.astype(np.float32),
        guidance_esdf=esdf_map.guidance_esdf.astype(np.float32),
        obs_esdf=esdf_map.obs_esdf.astype(np.float32),
        obs_max=_as_scalar(esdf_map.obs_max),
        resolution=_as_scalar(esdf_map.cfg.resolution),
        origin_x=_as_scalar(esdf_map.cfg.origin_x),
        origin_y=_as_scalar(esdf_map.cfg.origin_y),
        robot_radius=_as_scalar(esdf_map.cfg.robot_radius),
        obs_preserve_below=_as_scalar(esdf_map.cfg.obs_preserve_below_m),
        obs_soft_gain=_as_scalar(esdf_map.cfg.obs_soft_gain_m),
        obs_soft_scale=_as_scalar(esdf_map.cfg.obs_soft_scale_m),
    )
    print(f"[preprocess_esdf] saved: {args.output}")
    print(
        "[preprocess_esdf] shape=%dx%d res=%.4f origin=(%.4f, %.4f) radius=%.3f"
        % (
            esdf_map.h,
            esdf_map.w,
            esdf_map.cfg.resolution,
            esdf_map.cfg.origin_x,
            esdf_map.cfg.origin_y,
            esdf_map.cfg.robot_radius,
        )
    )


if __name__ == "__main__":
    main()
