创建与使用虚拟环境（Windows）

1) 在仓库根创建虚拟环境：

PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

CMD:

```cmd
python -m venv .venv
.\.venv\Scripts\activate.bat
```

2) 升级 pip（可选）：

```powershell
.\.venv\Scripts\python -m pip install --upgrade pip setuptools wheel
```

3) 安装依赖：

```powershell
pip install -r requirements.txt
```

说明：
- 若希望使用 ONNX Runtime 的 GPU/ TRT 支持，请改用 `pip install onnxruntime-gpu`（并确保系统有匹配的 CUDA/TensorRT 环境）。
- `torch` 在不同平台/CUDA 版本上的安装命令差别较大，请参考 https://pytorch.org/ 获取针对你系统的安装命令。
