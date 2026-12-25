#include "cuda_utils.cuh"
#include "kernels.h"

template <typename scalar_t>
__global__ void rmsnorm_kernel(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ weight,
    scalar_t* __restrict__ out,
    int rows,
    int cols,
    float eps) {

    __shared__ float smem[32];
    __shared__ float s_inv_rms;

    int row = blockIdx.x;
    if (row >= rows) return;

    const scalar_t* row_x = x + row * cols;
    scalar_t* row_out = out + row * cols;

    float sum_sq = 0.0f;
    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
        float v = static_cast<float>(row_x[col]);
        sum_sq = fmaf(v, v, sum_sq);
    }

    sum_sq = block_reduce_sum(sum_sq, smem);
    if (threadIdx.x == 0) {
        s_inv_rms = rsqrtf(sum_sq / static_cast<float>(cols) + eps);
    }
    __syncthreads();

    float inv_rms = s_inv_rms;
    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
        float v = static_cast<float>(row_x[col]);
        float w = static_cast<float>(weight[col]);
        row_out[col] = static_cast<scalar_t>(v * inv_rms * w);
    }
}

template <typename scalar_t>
__global__ void layernorm_kernel(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ weight,
    const scalar_t* __restrict__ bias,
    scalar_t* __restrict__ out,
    int rows,
    int cols,
    float eps) {

    __shared__ float smem_sum[32];
    __shared__ float smem_sq[32];
    __shared__ float s_mean;
    __shared__ float s_inv_std;

    int row = blockIdx.x;
    if (row >= rows) return;

    const scalar_t* row_x = x + row * cols;
    scalar_t* row_out = out + row * cols;

    float local_sum = 0.0f;
    float local_sq  = 0.0f;
    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
        float v = static_cast<float>(row_x[col]);
        local_sum += v;
        local_sq  = fmaf(v, v, local_sq);
    }

    float total_sum = block_reduce_sum(local_sum, smem_sum);
    float total_sq  = block_reduce_sum(local_sq, smem_sq);

    if (threadIdx.x == 0) {
        float mean = total_sum / static_cast<float>(cols);
        float var  = fmaxf(0.0f, (total_sq / static_cast<float>(cols)) - mean * mean);
        s_mean     = mean;
        s_inv_std  = rsqrtf(var + eps);
    }
    __syncthreads();

    float mean = s_mean;
    float inv_std = s_inv_std;
    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
        float v = static_cast<float>(row_x[col]);
        float w = static_cast<float>(weight[col]);
        float b = static_cast<float>(bias[col]);
        row_out[col] = static_cast<scalar_t>((v - mean) * inv_std * w + b);
    }
}

torch::Tensor launch_rmsnorm(torch::Tensor x, torch::Tensor weight, float eps) {
    auto x_2d = x.reshape({-1, x.size(-1)}).contiguous();
    int rows = x_2d.size(0);
    int cols = x_2d.size(1);
    auto out = torch::empty_like(x_2d);
    int threads = std::min(1024, std::max(32, ((cols + 31) / 32) * 32));

    if (x.scalar_type() == torch::kFloat32) {
        rmsnorm_kernel<float><<<rows, threads>>>(
            x_2d.data_ptr<float>(), weight.data_ptr<float>(), out.data_ptr<float>(), rows, cols, eps);
    } else {
        rmsnorm_kernel<__half><<<rows, threads>>>(
            reinterpret_cast<const __half*>(x_2d.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(weight.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
            rows, cols, eps);
    }
    return out.reshape(x.sizes());
}

torch::Tensor launch_layernorm(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, float eps) {
    auto x_2d = x.reshape({-1, x.size(-1)}).contiguous();
    int rows = x_2d.size(0);
    int cols = x_2d.size(1);
    auto out = torch::empty_like(x_2d);
    int threads = std::min(1024, std::max(32, ((cols + 31) / 32) * 32));

    if (x.scalar_type() == torch::kFloat32) {
        layernorm_kernel<float><<<rows, threads>>>(
            x_2d.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
            out.data_ptr<float>(), rows, cols, eps);
    } else {
        layernorm_kernel<__half><<<rows, threads>>>(
            reinterpret_cast<const __half*>(x_2d.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(weight.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(bias.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
            rows, cols, eps);
    }
    return out.reshape(x.sizes());
}
