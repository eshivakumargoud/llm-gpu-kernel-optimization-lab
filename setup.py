import os
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

cxx_flags = ["-O3", "-std=c++17"]
nvcc_flags = [
    "-O3",
    "-std=c++17",
    "--use_fast_math",
    "-U__CUDA_NO_HALF_OPERATORS__",
    "-U__CUDA_NO_HALF_CONVERSIONS__",
    "-U__CUDA_NO_HALF2_OPERATORS__",
]

setup(
    name="llm_kernel_lab",
    version="0.1.0",
    description="Custom CUDA Kernels for Transformer LLM Operations",
    packages=["llm_kernel_lab"],
    ext_modules=[
        CUDAExtension(
            name="llm_kernel_lab._C",
            sources=[
                "csrc/bindings.cpp",
                "csrc/kernels/matmul.cu",
                "csrc/kernels/softmax.cu",
                "csrc/kernels/norm.cu",
                "csrc/kernels/rope.cu",
                "csrc/kernels/fused_ops.cu",
            ],
            include_dirs=[os.path.abspath("csrc/include")],
            extra_compile_args={"cxx": cxx_flags, "nvcc": nvcc_flags},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
    python_requires=">=3.9",
)
