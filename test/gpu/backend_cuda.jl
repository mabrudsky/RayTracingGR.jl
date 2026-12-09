# ==================================================================================== #
# NVIDIA GPU (CUDA.jl). Included by gpu_tests.jl when CUDA.functional(). The other     #
# GPUs have the same three functions in backend_amdgpu.jl, backend_oneapi.jl and      #
# backend_metal.jl.                                                                    #
# ==================================================================================== #
gpu_backend() = CUDA.CUDABackend()
gpu_name()    = "NVIDIA $(CUDA.name(CUDA.device())) (CUDA.jl $(pkgversion(CUDA)))"

# LLVM code of the GPU kernels compiled while f() runs
device_llvm(f) = sprint(io -> CUDA.@device_code_llvm io = io dump_module = true f())
