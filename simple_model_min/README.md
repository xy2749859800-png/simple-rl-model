# Minimal ESDF Model Bundle

Contents:
- model_planner.py
- esdf_map.py
- infer_path.py
- path_model.onnx
- esdf260121.npy

Requirements (Ubuntu):
- Python 3.8+
- numpy
- onnxruntime

Install:
python3 -m pip install numpy onnxruntime

Quick test:
python3 infer_path.py --sx 0 --sy 0 --gx 10 --gy 5

Notes:
- The planner reads esdf260121.npy by default.
- Keep path_model.onnx and esdf260121.npy in the same folder.
