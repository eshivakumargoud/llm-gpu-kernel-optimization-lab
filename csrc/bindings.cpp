#include <torch/extension.h>
#include "kernels.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("matmul_fp32", &launch_matmul_fp32, "Tiled SGEMM (FP32)");
    m.def("matmul_fp16", &launch_matmul_fp16, "Tiled HGEMM with FP32 Accumulation (FP16)");
    m.def("softmax", &launch_softmax, "Online Warp-Reduced Softmax");
    m.def("rmsnorm", &launch_rmsnorm, "Warp-Reduced RMSNorm");
    m.def("layernorm", &launch_layernorm, "Single-Pass LayerNorm");
    m.def("rope", &launch_rope, "Rotary Positional Embeddings (RoPE)");
    m.def("fused_residual_rmsnorm", &launch_fused_residual_rmsnorm, "Fused Residual Add + RMSNorm");
    m.def("fused_bias_gelu", &launch_fused_bias_gelu, "Fused Bias + GELU");
}
