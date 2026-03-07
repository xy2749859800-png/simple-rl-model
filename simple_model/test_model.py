from __future__ import annotations

import argparse
import os
import sys

import numpy as np

from esdf_map import ESDFConfig, ESDFMap
from model_planner import ModelPlanner


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    default_esdf = os.path.join(os.path.dirname(__file__), "260123.npy")
    ap.add_argument(
        "--esdf",
        default=default_esdf,
        help="Path to ESDF map (.npy or preprocessed .npz).",
    )
    ap.add_argument("--model", default=None, help="Path to model (.onnx or .pt).")
    ap.add_argument("--sx", type=float, default=0.0)
    ap.add_argument("--sy", type=float, default=0.0)
    ap.add_argument("--gx", type=float, default=3.0)
    ap.add_argument("--gy", type=float, default=3.0)
    ap.add_argument("--obs-preserve-below", type=float, default=0.5)
    ap.add_argument("--obs-soft-gain", type=float, default=1.0)
    ap.add_argument("--obs-soft-scale", type=float, default=0.7)
    ap.add_argument("--obs-hard-clip", type=float, default=0.0)
    ap.add_argument("--tsdf-clip", type=float, default=0.0)
    ap.add_argument("--tsdf-log-scale", type=float, default=0.0)
    ap.add_argument("--guidance-smooth-iters", type=int, default=0)
    ap.add_argument("--guidance-smooth-alpha", type=float, default=0.25)
    ap.add_argument("--show-map", choices=["auto", "raw", "processed", "norm"], default="auto")
    ap.add_argument("--mode", choices=["greedy", "search"], default="greedy")
    ap.add_argument("--goal-tolerance-cells", type=int, default=2)
    ap.add_argument("--pick-goal", action="store_true", help="Pick goal with mouse click.")
    ap.add_argument("--save", default=None, help="Save plot to a file (png).")
    ap.add_argument("--no-show", action="store_true", help="Do not show window.")
    return ap.parse_args()


def main() -> int:
    args = parse_args()

    # 加载 ESDF 地图：读取 .npy 并生成坐标系/障碍掩码
    cfg = ESDFConfig()
    cfg.esdf_path = args.esdf
    cfg.obs_preserve_below_m = float(args.obs_preserve_below)
    cfg.obs_soft_gain_m = float(args.obs_soft_gain)
    cfg.obs_soft_scale_m = float(args.obs_soft_scale)
    cfg.obs_hard_clip_m = None if float(args.obs_hard_clip) <= 0.0 else float(args.obs_hard_clip)
    cfg.tsdf_clip_m = None if float(args.tsdf_clip) <= 0.0 else float(args.tsdf_clip)
    cfg.tsdf_log_scale = float(args.tsdf_log_scale)
    cfg.guidance_smooth_iters = max(int(args.guidance_smooth_iters), 0)
    cfg.guidance_smooth_alpha = float(args.guidance_smooth_alpha)
    esdf_map = ESDFMap.from_npy(cfg)

    model_path = args.model
    if model_path is None:
        onnx_path = os.path.join(os.path.dirname(__file__), "path_model.onnx")
        pt_path = os.path.join(os.path.dirname(__file__), "path_model.pt")
        if os.path.exists(onnx_path):
            model_path = onnx_path
        elif os.path.exists(pt_path):
            model_path = pt_path
    planner = ModelPlanner(
        cfg=cfg,
        model_path=model_path,
        goal_tolerance_cells=int(args.goal_tolerance_cells),
    )
    start = (float(args.sx), float(args.sy))
    goal = (float(args.gx), float(args.gy))
    plan_fn = planner.plan_world_greedy if args.mode == "greedy" else planner.plan_world_partial

    if args.pick_goal and args.no_show:
        raise ValueError("--pick-goal requires a GUI window (remove --no-show).")

    if args.no_show and not args.pick_goal:
        import matplotlib

        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    extent = [
        esdf_map.cfg.origin_x,
        esdf_map.cfg.origin_x + esdf_map.w * esdf_map.cfg.resolution,
        esdf_map.cfg.origin_y,
        esdf_map.cfg.origin_y + esdf_map.h * esdf_map.cfg.resolution,
    ]

    show_mode = args.show_map
    if show_mode == "auto":
        show_mode = "processed" if str(args.esdf).lower().endswith(".npz") else "raw"
    if show_mode == "raw":
        map_img = esdf_map.esdf
        map_label = "Raw ESDF (m)"
    elif show_mode == "processed":
        map_img = esdf_map.obs_esdf
        map_label = "Processed ESDF (m)"
    else:
        map_img = esdf_map.esdf_norm
        map_label = "Processed ESDF norm"

    print(f"[test_model] show_map={show_mode}")
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(map_img, origin="lower", extent=extent, cmap="magma")
    fig.colorbar(ax.images[0], ax=ax, label=map_label)

    obstacle = esdf_map.obstacle_mask > 0.5
    if np.any(obstacle):
        ax.contour(
            obstacle.astype(np.float32),
            levels=[0.5],
            colors="black",
            linewidths=0.6,
            origin="lower",
            extent=extent,
        )

    ax.scatter([start[0]], [start[1]], c="lime", s=60, marker="o", label="start")

    if args.pick_goal:
        goal_scatter = ax.scatter([], [], c="red", s=60, marker="x", label="goal")
        path_line, = ax.plot([], [], color="cyan", linewidth=2, label="planned path")

        ax.set_title("Left click: set goal. Right click: clear.")
        ax.legend(loc="best")
        fig.tight_layout()

        def on_click(event) -> None:
            if event.inaxes != ax or event.xdata is None or event.ydata is None:
                return
            if event.button == 3:
                goal_scatter.set_offsets(np.empty((0, 2)))
                path_line.set_data([], [])
                ax.set_title("Cleared")
                fig.canvas.draw_idle()
                return
            if event.button != 1:
                return
            goal_xy = (float(event.xdata), float(event.ydata))
            start_idx = esdf_map.world_to_grid(start[0], start[1])
            goal_idx = esdf_map.world_to_grid(goal_xy[0], goal_xy[1])
            print(
                "[test_model] start_idx=%s esdf=%.3f goal_idx=%s esdf=%.3f"
                % (
                    start_idx,
                    esdf_map.esdf_at(*start_idx),
                    goal_idx,
                    esdf_map.esdf_at(*goal_idx),
                )
            )

            goal_scatter.set_offsets([goal_xy])
            try:
                new_path, reached = plan_fn(start, goal_xy)
            except Exception as exc:
                print(f"[test_model] planning failed: {exc}")
                path_line.set_data([], [])
                ax.set_title("Planning failed")
            else:
                xs, ys = zip(*new_path)
                path_line.set_data(xs, ys)
                if args.mode == "greedy":
                    ax.set_title("ESDF + Greedy Path" if reached else "Greedy Path (goal not reached)")
                else:
                    ax.set_title("ESDF + Planned Path" if reached else "Partial Path (goal not reached)")
            fig.canvas.draw_idle()
            if args.save:
                fig.savefig(args.save, dpi=150)
                print(f"[test_model] saved plot to {args.save}")

        fig.canvas.mpl_connect("button_press_event", on_click)
        if not args.no_show:
            plt.show()
    else:
        start_idx = esdf_map.world_to_grid(start[0], start[1])
        goal_idx = esdf_map.world_to_grid(goal[0], goal[1])
        print(
            "[test_model] start_idx=%s esdf=%.3f goal_idx=%s esdf=%.3f"
            % (start_idx, esdf_map.esdf_at(*start_idx), goal_idx, esdf_map.esdf_at(*goal_idx))
        )
        path = []
        error = None
        reached = False
        try:
            path, reached = plan_fn(start, goal)
        except Exception as exc:
            error = str(exc)

        ax.scatter([goal[0]], [goal[1]], c="red", s=60, marker="x", label="goal")

        if path:
            xs, ys = zip(*path)
            ax.plot(xs, ys, color="cyan", linewidth=2, label="planned path")
            if not reached:
                if args.mode == "greedy":
                    ax.set_title("Greedy Path (goal not reached)")
                else:
                    ax.set_title("Partial Path (goal not reached)")
        elif error:
            print(f"[test_model] planning failed: {error}")

        if args.mode == "greedy":
            ax.set_title("ESDF + Greedy Path")
        else:
            ax.set_title("ESDF + Planned Path")
        ax.legend(loc="best")
        fig.tight_layout()

        if args.save:
            fig.savefig(args.save, dpi=150)
            print(f"[test_model] saved plot to {args.save}")
        if not args.no_show:
            plt.show()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
