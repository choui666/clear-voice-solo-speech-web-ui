import sys
import requests
import torch
import os
print("当前运行的 Python 版本：", sys.version)
print("Python 解释器路径：", sys.executable)
# 查看环境变量中的代理
print('环境变量中的代理：')
print('HTTP_PROXY:', os.getenv('HTTP_PROXY'))
print('HTTPS_PROXY:', os.getenv('HTTPS_PROXY'))
print('http_proxy:', os.getenv('http_proxy'))
print('https_proxy:', os.getenv('https_proxy'))
# 查看requests的默认代理
print('\nrequests默认代理：')
print(requests.utils.get_environ_proxies('https://huggingface.co'))


device = "cuda:0" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

print("CUDA 可用：", torch.cuda.is_available())  # 应输出 True
if torch.cuda.is_available():
    print("GPU 型号：", torch.cuda.get_device_name(0))  # 应显示 RTX 4080
    print("PyTorch CUDA 版本：", torch.version.cuda)  # 应显示 12.1 或更高



 
import torch
import torchvision
import torchaudio  # 如果你用到了torchaudio

# 打印完整版本号（包含CUDA信息）
print("PyTorch版本：", torch.__version__)
print("TorchVision版本：", torchvision.__version__)
print("Torchaudio版本：", torchaudio.__version__)  # 若未安装可忽略

# 额外确认CUDA适配版本（GPU版关键信息）
print("CUDA版本（PyTorch编译时）：", torch.version.cuda) # type: ignore