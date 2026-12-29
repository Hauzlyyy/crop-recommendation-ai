"""Uji tambahan untuk instalasi PyTorch CPU."""
import torch

torch.manual_seed(42)
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
x = torch.rand((1000,1000), device="cpu")
y = x @ x
print("Tensor device:", y.device)
print("Tensor shape:", tuple(y.shape))
assert not torch.cuda.is_available() and y.device.type == 'cpu' and y.shape == (1000,1000)
print("CPU test: PASS")
