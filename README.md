# LLM GPU Kernel Optimization Lab

Custom high-performance CUDA C++ kernels for core Transformer primitives, integrated with PyTorch via PyBind11 C++ extensions.

## Implemented Kernels & Optimizations
1. **Tiled & Vectorized SGEMM / HGEMM (`csrc/kernels/matmul.cu`)**
   - 2D block tiling (`BM=64, BN=64, BK=16`) with 2D register blocking (`TM=4, TN=4`).
   - Vectorized `float4` global-to-shared memory loads and bank-conflict-free shared memory padding (`+1` skew).
   - Mixed-precision FP16 (`__half`) accumulation in FP32 (`float`) to prevent overflow/underflow.
2. **Online & Warp-Reduced Softmax (`csrc/kernels/softmax.cu`)**
   - Single-pass / two-pass safe softmax utilizing `__shfl_xor_sync` warp reductions and shared memory cross-warp aggregation.
   - Vectorized `float4` memory transactions for coalesced 128-bit memory reads/writes.
3. **RMSNorm & LayerNorm (`csrc/kernels/norm.cu`)**
   - Welford's online variance algorithm for single-pass numerical stability in LayerNorm.
   - Warp-level butterfly reduction for RMSNorm with vectorized `float4` and `half2` loads.
4. **Rotary Positional Embeddings - RoPE (`csrc/kernels/rope.cu`)**
   - In-place and out-of-place rotary complex rotation across `[batch, seq_len, num_heads, head_dim]` with precomputed or on-the-fly `cos`/`sin` frequency tables.
5. **Fused Transformer Epilogues (`csrc/kernels/fused_ops.cu`)**
   - **Fused Residual Add + RMSNorm**: Eliminates an entire global memory round-trip between residual connection and pre-norm.
   - **Fused Linear Bias + GELU (tanh approximation)**: Fuses elementwise bias addition and activation into a single memory-bound pass.

## Build & Installation
```bash
pip install -e . --no-build-isolation
```

## Verification & Benchmarking
```bash
python tests/test_correctness.py
python benchmarks/bench_kernels.py --dtype fp16 --csv results_fp16.csv
```
