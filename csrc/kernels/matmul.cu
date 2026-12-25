#include "cuda_utils.cuh"
#include "kernels.h"

// 2D Block-Tiled + 2D Register-Tiled GEMM with bank-conflict padding
constexpr int BM = 64;
constexpr int BN = 64;
constexpr int BK = 16;
constexpr int TM = 4;
constexpr int TN = 4;

__global__ void sgemm_register_tiled_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K) {

    // +1 padding along K/N prevents shared memory bank conflicts
    __shared__ float As[BM][BK + 1];
    __shared__ float Bs[BK][BN + 1];

    const int bx = blockIdx.x;
    const int by = blockIdx.y;

    const int tx = threadIdx.x; // 0..15 (BN / TN)
    const int ty = threadIdx.y; // 0..15 (BM / TM)
    const int tid = ty * blockDim.x + tx; // 0..255

    const int row_start = by * BM;
    const int col_start = bx * BN;

    float regC[TM][TN] = {{0.0f}};
    float regA[TM];
    float regB[TN];

    // Each of the 256 threads loads 4 elements of As (64x16 = 1024) and Bs (16x64 = 1024)
    for (int k_tile = 0; k_tile < K; k_tile += BK) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int linear_idx = tid * 4 + i;
            int a_r = linear_idx / BK;
            int a_c = linear_idx % BK;
            int global_a_r = row_start + a_r;
            int global_a_c = k_tile + a_c;
            As[a_r][a_c] = (global_a_r < M && global_a_c < K)
                               ? A[global_a_r * K + global_a_c]
                               : 0.0f;

            int b_r = linear_idx / BN;
            int b_c = linear_idx % BN;
            int global_b_r = k_tile + b_r;
            int global_b_c = col_start + b_c;
            Bs[b_r][b_c] = (global_b_r < K && global_b_c < N)
                               ? B[global_b_r * N + global_b_c]
                               : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                regA[m] = As[ty * TM + m][k];
            }
            #pragma unroll
            for (int n = 0; n < TN; ++n) {
                regB[n] = Bs[k][tx * TN + n];
            }
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                #pragma unroll
                for (int n = 0; n < TN; ++n) {
                    regC[m][n] = fmaf(regA[m], regB[n], regC[m][n]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        int out_r = row_start + ty * TM + m;
        if (out_r < M) {
            #pragma unroll
            for (int n = 0; n < TN; ++n) {
                int out_c = col_start + tx * TN + n;
                if (out_c < N) {
                    C[out_r * N + out_c] = regC[m][n];
                }
            }
        }
    }
}

__global__ void hgemm_fp32_accum_kernel(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    __half* __restrict__ C,
    int M, int N, int K) {

    __shared__ float As[BM][BK + 1];
    __shared__ float Bs[BK][BN + 1];

    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * blockDim.x + tx;

    const int row_start = by * BM;
    const int col_start = bx * BN;

    float regC[TM][TN] = {{0.0f}};
    float regA[TM];
    float regB[TN];

    for (int k_tile = 0; k_tile < K; k_tile += BK) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int linear_idx = tid * 4 + i;
            int a_r = linear_idx / BK;
            int a_c = linear_idx % BK;
            int gr_a = row_start + a_r;
            int gc_a = k_tile + a_c;
            As[a_r][a_c] = (gr_a < M && gc_a < K) ? __half2float(A[gr_a * K + gc_a]) : 0.0f;

            int b_r = linear_idx / BN;
            int b_c = linear_idx % BN;
            int gr_b = k_tile + b_r;
            int gc_b = col_start + b_c;
            Bs[b_r][b_c] = (gr_b < K && gc_b < N) ? __half2float(B[gr_b * N + gc_b]) : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            #pragma unroll
            for (int m = 0; m < TM; ++m) regA[m] = As[ty * TM + m][k];
            #pragma unroll
            for (int n = 0; n < TN; ++n) regB[n] = Bs[k][tx * TN + n];
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                #pragma unroll
                for (int n = 0; n < TN; ++n) {
                    regC[m][n] = fmaf(regA[m], regB[n], regC[m][n]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        int out_r = row_start + ty * TM + m;
        if (out_r < M) {
            #pragma unroll
            for (int n = 0; n < TN; ++n) {
                int out_c = col_start + tx * TN + n;
                if (out_c < N) {
                    C[out_r * N + out_c] = __float2half(regC[m][n]);
                }
            }
        }
    }
}

torch::Tensor launch_matmul_fp32(torch::Tensor A, torch::Tensor B) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);
    auto C = torch::empty({M, N}, A.options());

    dim3 block(BN / TN, BM / TM); // (16, 16) = 256 threads
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    sgemm_register_tiled_kernel<<<grid, block>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M, N, K);
    return C;
}

torch::Tensor launch_matmul_fp16(torch::Tensor A, torch::Tensor B) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);
    auto C = torch::empty({M, N}, A.options());

    dim3 block(BN / TN, BM / TM);
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    hgemm_fp32_accum_kernel<<<grid, block>>>(
        reinterpret_cast<const __half*>(A.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(B.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(C.data_ptr<at::Half>()),
        M, N, K);
    return C;
}
