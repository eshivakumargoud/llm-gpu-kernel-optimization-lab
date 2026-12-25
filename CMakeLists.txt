cmake_minimum_required(VERSION 3.18)
project(llm_kernel_lab LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90")

find_package(CUDAToolkit REQUIRED)

add_library(llm_kernels_static STATIC
    csrc/kernels/matmul.cu
    csrc/kernels/softmax.cu
    csrc/kernels/norm.cu
    csrc/kernels/rope.cu
    csrc/kernels/fused_ops.cu
)

target_include_directories(llm_kernels_static PUBLIC csrc/include)
target_compile_options(llm_kernels_static PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -O3 --ptxas-options=-v>
)
