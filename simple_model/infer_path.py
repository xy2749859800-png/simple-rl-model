from __future__ import annotations

import argparse

from model_planner import ModelPlanner


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sx", type=float, required=True)
    ap.add_argument("--sy", type=float, required=True)
    ap.add_argument("--gx", type=float, required=True)
    ap.add_argument("--gy", type=float, required=True)
    ap.add_argument("--stride", type=int, default=2)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    planner = ModelPlanner(waypoint_stride=args.stride)
    path = planner.plan_world((args.sx, args.sy), (args.gx, args.gy))
    for pt in path:
        print(f"{pt[0]:.3f},{pt[1]:.3f}")


if __name__ == "__main__":
    main()
