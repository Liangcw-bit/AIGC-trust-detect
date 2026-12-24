"""只验证 CUDA 设备和矩阵运算，不加载训练数据。"""
import sys
import torch

print("Python:", sys.executable)
print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda)
if not torch.cuda.is_available():
    raise RuntimeError("CUDA 不可用，请检查环境与 WSL 驱动")
gpu = torch.cuda.get_device_properties(0)
print(gpu.name, gpu.total_memory // 2**20, "MiB")
matrix = torch.ones((32, 32), device="cuda")
if not torch.all(matrix @ matrix == 32).item():
    raise RuntimeError("GPU 矩阵计算结果异常")
print("PASS: CUDA matrix multiplication")
