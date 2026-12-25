#include "cuda_utils.cuh"
#include "kernels.h"

// Fused Residual Add + RMSNorm:
// residual_out = x + residual
// norm_out     = rmsnorm(residual_out, weight, eps)
template <typename scalar_t>
__global__ void fused_residual_rmsnorm_kernel(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ residual,
    const scalar_t* __restrict__ weight,
    scalar_t* __restrict__ norm_out,
    scalar_t* __restrict__ residual_out,
    int rows,
    int cols,
    float eps) {

    __shared__ float smem[32];
    __shared__ float s_inv_rms;

    int row = blockIdx.x;
    if (row >= rows) return;

    const scalar_t* rx = x + row * cols;
    const scalar_t* rr = residual + row * cols;
    scalar_t* r_norm = norm_out + row * cols;
    scalar_t* r_res  = residual_out + row * cols;

    float sum_sq = 0.0f;
    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
        float added = static_cast<float>(rx[col]) + static_cast<float>(rr[col]);
        r_res[col] = static_cast<scalar_t>(added);
        sum_sq = fmaf(added, added, sum_sq);
    }

    sum_sq = block_reduce_sum(sum_sq, smem);
    if (threadIdx.x == 0) {
        s_inv_rms = rsqrtf(sum_sq / static_cast<float>(cols) + eps);
    }
    __syncthreads();

    float inv_rms = s_inv_rms;
    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
        float added = static_cast<float>(r_res[col]);
        float w = static_cast<float>(weight[col]);
        r_norm[col] = static_cast<scalar_t>(added * inv_rms * w);
    }
}

// Fused Bias + GELU (tanh approximation)
template <typename scalar_t>
__global__ void fused_bias_gelu_kernel(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ bias,
    scalar_t* __restrict__ out,
    int rows,
    int cols) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx >= total) return;

    int col = idx % cols;
    float v = static_cast<float>(x[idx]) + static_cast<float>(bias[col]);
    const float kAlpha = 0.7978845608028654f; // sqrt(2 / pi)
    const float kBeta  = 0.044715f;
    float inner = kAlpha * (v + kBeta * v * v * v);
    float gelu  = 0.5f * v * (1.0f + tanhf(inner));
    out[idx] = static_cast<scalar_t>(gelu);
}

std::tuple<torch::Tensor, torch::Tensor> launch_fused_residual_rmsnorm(
    torch::Tensor x, torch::Tensor residual, torch::Tensor weight, float eps) {

    auto x_2d = x.reshape({-1, x.size(-1)}).contiguous();
    auto r_2d = residual.reshape({-1, residual.size(-1)}).contiguous();
    int rows = x_2d.size(0);
    int cols = x_2d.size(1);

    auto norm_out = torch::empty_like(x_2d);
    auto res_out  = torch::empty_like(x_2d);
    int threads = std::min(1024, std::max(32, ((cols + 31) / 32) * 32));

    if (x.scalar_type() == torch::kFloat32) {
        fused_residual_rmsnorm_kernel<float><<<rows, threads>>>(
            x_2d.data_ptr<float>(), r_2d.data_ptr<float>(), weight.data_ptr<float>(),
            norm_out.data_ptr<float>(), res_out.data_ptr<float>(), rows, cols, eps);
    } else {
        fused_residual_rmsnorm_kernel<__half><<<rows, threads>>>(
            reinterpret_cast<const __half*>(x_2d.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(r_2d.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(weight.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(norm_out.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(res_out.data_ptr<at::Half>()),
            rows, cols, eps);
    }
    return std::make_tuple(norm_out.reshape(x.sizes()), res_out.reshape(x.sizes()));
}

torch::Tensor launch_fused_bias_gelu(torch::Tensor x, torch::Tensor bias) {
    auto x_2d = x.reshape({-1, x.size(-1)}).contiguous();
    int rows = x_2d.size(0);
    int cols = x_2d.size(1);
    auto out = torch::empty_like(x_2d);

    int total = rows * cols;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;

    if (x.scalar_type() == torch::kFloat32) {
        fused_bias_gelu_kernel<float><<<blocks, threads>>>(
            x_2d.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(), rows, cols);
    } else {
        fused_bias_gelu_kernel<__half><<<blocks, threads>>>(
            reinterpret_cast<const __half*>(x_2d.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(bias.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
            rows, cols);
    }
    return out.reshape(x.sizes());
}
