"""Số tham số, FLOPs/MACs và độ trễ suy luận (ms/ảnh)."""
import time

import torch
from torch.utils.flop_counter import FlopCounterMode


def count_params(model):
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def count_flops(model, input_size=224):
    """FLOPs của một lần forward với 1 ảnh 3 x 224 x 224 (MACs = FLOPs / 2)."""
    model = model.eval().cpu()
    x = torch.zeros(1, 3, input_size, input_size)
    with FlopCounterMode(display=False) as fc:
        model(x)
    return fc.get_total_flops()


@torch.no_grad()
def measure_latency(model, device, input_size=224, runs=100, warmup=20):
    """Độ trễ trung bình với batch = 1, FP32, trên device đang dùng."""
    model = model.eval().to(device)
    x = torch.randn(1, 3, input_size, input_size, device=device)
    for _ in range(warmup):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(runs):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / runs * 1000
