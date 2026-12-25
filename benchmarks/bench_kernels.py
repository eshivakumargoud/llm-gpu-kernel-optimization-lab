import argparse
import csv
import torch
import torch.nn.functional as F
import llm_kernel_lab as lab

def benchmark_cuda(fn, warmup=25, iters=100):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", choices=["fp32", "fp16"], default="fp16")
    parser.add_argument("--csv", type=str, default="kernel_benchmarks.csv")
    args = parser.parse_args()

    dtype = torch.float16 if args.dtype == "fp16" else torch.float32
    device = "cuda"
    elem_bytes = 2 if dtype == torch.float16 else 4

    rows = []
    # 1. Softmax (4096 x 4096)
    x = torch.randn(4096, 4096, device=device, dtype=dtype)
    bytes_rw = 2 * x.numel() * elem_bytes
    t_custom = benchmark_cuda(lambda: lab.softmax(x))
    t_torch = benchmark_cuda(lambda: F.softmax(x, dim=-1))
    rows.append(["Softmax (4096x4096)", t_custom, t_torch, (bytes_rw / 1e9) / (t_custom / 1e3)])

    # 2. RMSNorm (4096 x 4096)
    w = torch.ones(4096, device=device, dtype=dtype)
    t_custom = benchmark_cuda(lambda: lab.rmsnorm(x, w))
    t_torch = benchmark_cuda(lambda: x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w)
    rows.append(["RMSNorm (4096x4096)", t_custom, t_torch, (bytes_rw / 1e9) / (t_custom / 1e3)])

    # 3. Fused Residual + RMSNorm vs Unfused PyTorch
    res = torch.randn_like(x)
    bytes_fused = 3 * x.numel() * elem_bytes
    t_custom = benchmark_cuda(lambda: lab.fused_residual_rmsnorm(x, res, w))
    def unfused():
        r = x + res
        return r * torch.rsqrt(r.pow(2).mean(-1, keepdim=True) + 1e-6) * w, r
    t_torch = benchmark_cuda(unfused)
    rows.append(["Fused Residual+RMSNorm", t_custom, t_torch, (bytes_fused / 1e9) / (t_custom / 1e3)])

    # 4. GEMM (2048 x 2048 x 2048)
    a = torch.randn(2048, 2048, device=device, dtype=dtype)
    b = torch.randn(2048, 2048, device=device, dtype=dtype)
    flops = 2.0 * 2048**3
    t_custom = benchmark_cuda(lambda: lab.matmul(a, b))
    t_torch = benchmark_cuda(lambda: torch.matmul(a, b))
    rows.append(["GEMM (2048^3)", t_custom, t_torch, (flops / 1e12) / (t_custom / 1e3)])

    print(f"{'Kernel':<26} | {'Custom (ms)':>11} | {'PyTorch (ms)':>12} | {'BW(GB/s) or TFLOPS':>18}")
    print("-" * 76)
    for name, tc, tt, metric in rows:
        print(f"{name:<26} | {tc:11.4f} | {tt:12.4f} | {metric:18.2f}")

    with open(args.csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Kernel", "Custom_ms", "PyTorch_ms", "Throughput_Metric"])
        writer.writerows(rows)

if __name__ == "__main__":
    main()
