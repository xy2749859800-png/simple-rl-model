# ESDF Path Planner (simple_model)

This folder contains a lightweight ESDF-based global planner and a small
reinforcement learning model that learns to plan on a single ESDF map.

## Files
- `esdf_map.py`: ESDF loader + world/grid conversion + collision checking.
- `path_model.py`: PyTorch CNN policy model.
- `rl_env.py`: ESDF RL environment + reward shaping (ESDF-aware).
- `rl_train.py`: Train model with pure RL (no A*).
- `model_planner.py`: Model-based planner (no A* fallback).
- `ugv_simplanner.py`: ROS2 planner node (publishes `/ugv/path`).
- `gv_controller.py`: Pure pursuit controller (subscribes `/ugv/path`).

## Train (Windows, pure RL)
```bash
python simple_model/rl_train.py \
  --esdf simple_model/260123.npy \
  --total-steps 200000 \
  --device cuda
```
This also exports `simple_model/path_model.onnx` by default (use `--no-onnx` to skip).

## Optional: preprocess map to portable package
```bash
python simple_model/preprocess_esdf.py \
  --input simple_model/260123.npy \
  --output simple_model/260123_preprocessed.npz \
  --obs-preserve-below 0.5 \
  --obs-soft-gain 1.0 \
  --obs-soft-scale 0.7
```
Then use `--esdf simple_model/260123_preprocessed.npz` for both training and testing.

## Test (CLI)
```bash
python simple_model/infer_path.py --sx 0 --sy 0 --gx 10 --gy 5
```

## ROS2 usage
- Start `ugv_simplanner.py` and `gv_controller.py`.
- Use RViz "2D Goal Pose" to publish `/goal_pose`.
- `ugv_simplanner.py` now uses the model to generate waypoints and publishes `/ugv/path`.

## Ubuntu without torch
- Copy `path_model.onnx`, your map (`.npy` or preprocessed `.npz`), and the `simple_model/*.py` helpers.
- Install only `onnxruntime` + `numpy` (no torch needed).

## Map settings (default)
- origin: auto (centered from map size)
- resolution: 0.2 m per grid cell
- robot_radius: 0.2 m
