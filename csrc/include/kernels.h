#pragma once
#include <torch/extension.h>

torch::Tensor launch_matmul_fp32(torch::Tensor A, torch::Tensor B);
torch::Tensor launch_matmul_fp16(torch::Tensor A, torch::Tensor B);
torch::Tensor launch_softmax(torch::Tensor input);
torch::Tensor launch_rmsnorm(torch::Tensor x, torch::Tensor weight, float eps);
torch::Tensor launch_layernorm(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, float eps);
torch::Tensor launch_rope(torch::Tensor x, torch::Tensor cos, torch::Tensor sin);
std::tuple<torch::Tensor, torch::Tensor> launch_fused_residual_rmsnorm(
    torch::Tensor x, torch::Tensor residual, torch::Tensor weight, float eps);
torch::Tensor launch_fused_bias_gelu(torch::Tensor x, torch::Tensor bias);
