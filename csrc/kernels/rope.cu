#include "cuda_utils.cuh"
#include "kernels.h"

// Rotary Positional Embeddings (NeoX / Llama half-split style)
// x: [batch, seq_len, num_heads, head_dim]
// cos, sin: [seq_len, head_dim / 2]
template <typename scalar_t>
__global__ void rope_kernel(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ cos_table,
    const scalar_t* __restrict__ sin_table,
    scalar_t* __restrict__ out,
    int batch_size,
    int seq_len,
    int num_heads,
    int head_dim) {

    int half_dim = head_dim / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_pairs = batch_size * seq_len * num_heads * half_dim;
    if (idx >= total_pairs) return;

    int d = idx % half_dim;
    int tmp = idx / half_dim;
    int h = tmp % num_heads;
    tmp /= num_heads;
    int s = tmp % seq_len;
    int b = tmp / seq_len;

    int base_offset = ((b * seq_len + s) * num_heads + h) * head_dim;
    int freq_offset = s * half_dim + d;

    float x1 = static_cast<float>(x[base_offset + d]);
    float x2 = static_cast<float>(x[base_offset + d + half_dim]);
    float c  = static_cast<float>(cos_table[freq_offset]);
    float sn = static_cast<float>(sin_table[freq_offset]);

    out[base_offset + d]            = static_cast<scalar_t>(x1 * c - x2 * sn);
    out[base_offset + d + half_dim] = static_cast<scalar_t>(x1 * sn + x2 * c);
}

torch::Tensor launch_rope(torch::Tensor x, torch::Tensor cos, torch::Tensor sin) {
    int B = x.size(0);
    int S = x.size(1);
    int H = x.size(2);
    int D = x.size(3);
    TORCH_CHECK(D % 2 == 0, "head_dim must be even for RoPE");

    auto out = torch::empty_like(x);
    int total_pairs = B * S * H * (D / 2);
    int threads = 256;
    int blocks = (total_pairs + threads - 1) / threads;

    if (x.scalar_type() == torch::kFloat32) {
        rope_kernel<float><<<blocks, threads>>>(
            x.data_ptr<float>(), cos.data_ptr<float>(), sin.data_ptr<float>(),
            out.data_ptr<float>(), B, S, H, D);
    } else {
        rope_kernel<__half><<<blocks, threads>>>(
            reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(cos.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(sin.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
            B, S, H, D);
    }
    return out;
}
