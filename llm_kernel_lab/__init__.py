import torch
from . import _C

def matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    assert a.is_cuda and b.is_cuda, "Inputs must be CUDA tensors"
    if a.dtype == torch.float16:
        return _C.matmul_fp16(a.contiguous(), b.contiguous())
    return _C.matmul_fp32(a.contiguous(), b.contiguous())

def softmax(x: torch.Tensor) -> torch.Tensor:
    return _C.softmax(x.contiguous())

def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return _C.rmsnorm(x.contiguous(), weight.contiguous(), eps)

def layernorm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    return _C.layernorm(x.contiguous(), weight.contiguous(), bias.contiguous(), eps)

def rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return _C.rope(x.contiguous(), cos.contiguous(), sin.contiguous())

def fused_residual_rmsnorm(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6):
    return _C.fused_residual_rmsnorm(x.contiguous(), residual.contiguous(), weight.contiguous(), eps)

def fused_bias_gelu(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    return _C.fused_bias_gelu(x.contiguous(), bias.contiguous())
