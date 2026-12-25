import torch
import torch.nn.functional as F
import llm_kernel_lab as lab

def check_close(name, out, ref, atol=1e-3, rtol=1e-3):
    max_diff = (out - ref).abs().max().item()
    passed = torch.allclose(out, ref, atol=atol, rtol=rtol)
    status = "PASS" if passed else "FAIL"
    print(f"[{status}] {name:30s} | max_abs_diff = {max_diff:.6e}")
    assert passed, f"{name} failed numerical check!"

def run_all_tests():
    torch.manual_seed(42)
    device = "cuda"

    for dtype, tol in [(torch.float32, 1e-4), (torch.float16, 1e-2)]:
        print(f"\n--- Testing dtype: {dtype} ---")
        # 1. Matmul
        A = torch.randn(512, 1024, device=device, dtype=dtype)
        B = torch.randn(1024, 512, device=device, dtype=dtype)
        check_close("MatMul", lab.matmul(A, B), torch.matmul(A, B), atol=tol * 10, rtol=tol * 10)

        # 2. Softmax
        X = torch.randn(128, 2048, device=device, dtype=dtype)
        check_close("Online Softmax", lab.softmax(X), F.softmax(X, dim=-1), atol=tol, rtol=tol)

        # 3. RMSNorm
        W = torch.ones(2048, device=device, dtype=dtype)
        ref_rms = X * torch.rsqrt(X.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(dtype) * W
        check_close("RMSNorm", lab.rmsnorm(X, W, 1e-6), ref_rms, atol=tol, rtol=tol)

        # 4. LayerNorm
        B_ln = torch.zeros(2048, device=device, dtype=dtype)
        check_close("LayerNorm", lab.layernorm(X, W, B_ln, 1e-5), F.layer_norm(X, (2048,), W, B_ln, 1e-5), atol=tol, rtol=tol)

        # 5. RoPE
        q = torch.randn(4, 128, 8, 64, device=device, dtype=dtype)
        cos = torch.randn(128, 32, device=device, dtype=dtype)
        sin = torch.randn(128, 32, device=device, dtype=dtype)
        q1, q2 = q[..., :32], q[..., 32:]
        c_b, s_b = cos[None, :, None, :], sin[None, :, None, :]
        ref_rope = torch.cat([q1 * c_b - q2 * s_b, q1 * s_b + q2 * c_b], dim=-1)
        check_close("RoPE", lab.rope(q, cos, sin), ref_rope, atol=tol, rtol=tol)

        # 6. Fused Residual + RMSNorm
        res = torch.randn_like(X)
        out_n, out_r = lab.fused_residual_rmsnorm(X, res, W, 1e-6)
        ref_r = X + res
        ref_n = ref_r * torch.rsqrt(ref_r.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(dtype) * W
        check_close("Fused Residual+RMSNorm (res)", out_r, ref_r, atol=tol, rtol=tol)
        check_close("Fused Residual+RMSNorm (norm)", out_n, ref_n, atol=tol, rtol=tol)

        # 7. Fused Bias + GELU
        bias = torch.randn(2048, device=device, dtype=dtype)
        ref_gelu = F.gelu(X + bias, approximate="tanh")
        check_close("Fused Bias+GELU", lab.fused_bias_gelu(X, bias), ref_gelu, atol=tol, rtol=tol)

if __name__ == "__main__":
    run_all_tests()
