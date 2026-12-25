#include "cuda_utils.cuh"
#include "kernels.h"

// Online Softmax: computes max and denominator in a single pass over global memory,
// followed by one normalized write pass (2 passes instead of 3).
template <typename scalar_t>
__device__ __forceinline__ float to_float(scalar_t v);

template <>
__device__ __forceinline__ float to_float<float>(float v) { return v; }

template <>
__device__ __forceinline__ float to_float<__half>(__half v) { return __half2float(v); }

template <typename scalar_t>
__device__ __forceinline__ scalar_t from_float(float v);

template <>
__device__ __forceinline__ float from_float<float>(float v) { return v; }

template <>
__device__ __forceinline__ __half from_float<__half>(float v) { return __float2half(v); }

struct OnlineState {
    float m;
    float d;
};

__device__ __forceinline__ OnlineState combine_online(OnlineState a, OnlineState b) {
    float new_m = fmaxf(a.m, b.m);
    float new_d = a.d * expf(a.m - new_m) + b.d * expf(b.m - new_m);
    return {new_m, new_d};
}

template <typename scalar_t>
__global__ void online_softmax_kernel(
    const scalar_t* __restrict__ input,
    scalar_t* __restrict__ output,
    int rows,
    int cols) {

    __shared__ float smem_m[32];
    __shared__ float smem_d[32];
    __shared__ float shared_max;
    __shared__ float shared_inv_sum;

    int row = blockIdx.x;
    if (row >= rows) return;

    const scalar_t* row_in = input + row * cols;
    scalar_t* row_out = output + row * cols;

    OnlineState local_state{-FLT_MAX, 0.0f};
    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
        float val = to_float(row_in[col]);
        OnlineState curr{val, 1.0f};
        local_state = combine_online(local_state, curr);
    }

    // Warp-level online reduction
    int lane = threadIdx.x % WARP_SIZE;
    int wid  = threadIdx.x / WARP_SIZE;
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        OnlineState other{
            __shfl_xor_sync(FULL_MASK, local_state.m, offset),
            __shfl_xor_sync(FULL_MASK, local_state.d, offset)
        };
        local_state = combine_online(local_state, other);
    }

    if (lane == 0) {
        smem_m[wid] = local_state.m;
        smem_d[wid] = local_state.d;
    }
    __syncthreads();

    int num_warps = (blockDim.x + WARP_SIZE - 1) / WARP_SIZE;
    if (wid == 0) {
        OnlineState block_state = (lane < num_warps)
            ? OnlineState{smem_m[lane], smem_d[lane]}
            : OnlineState{-FLT_MAX, 0.0f};
        #pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            OnlineState other{
                __shfl_xor_sync(FULL_MASK, block_state.m, offset),
                __shfl_xor_sync(FULL_MASK, block_state.d, offset)
            };
            block_state = combine_online(block_state, other);
        }
        if (lane == 0) {
            shared_max = block_state.m;
            shared_inv_sum = 1.0f / block_state.d;
        }
    }
    __syncthreads();

    float row_max = shared_max;
    float inv_sum = shared_inv_sum;

    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
        float val = to_float(row_in[col]);
        row_out[col] = from_float<scalar_t>(expf(val - row_max) * inv_sum);
    }
}

torch::Tensor launch_softmax(torch::Tensor input) {
    auto in_2d = input.reshape({-1, input.size(-1)}).contiguous();
    int rows = in_2d.size(0);
    int cols = in_2d.size(1);
    auto out = torch::empty_like(in_2d);

    int threads = std::min(1024, ((cols + 31) / 32) * 32);
    threads = std::max(threads, 32);

    if (input.scalar_type() == torch::kFloat32) {
        online_softmax_kernel<float><<<rows, threads>>>(
            in_2d.data_ptr<float>(), out.data_ptr<float>(), rows, cols);
    } else if (input.scalar_type() == torch::kFloat16) {
        online_softmax_kernel<__half><<<rows, threads>>>(
            reinterpret_cast<const __half*>(in_2d.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
            rows, cols);
    } else {
        TORCH_CHECK(false, "Unsupported dtype for launch_softmax");
    }
    return out.reshape(input.sizes());
}
