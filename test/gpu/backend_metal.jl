# ==================================================================================== #
# Apple GPU (Metal.jl, Apple silicon). Included by gpu_tests.jl when                   #
# Metal.functional(). Same functions as backend_cuda.jl. Metal has no Float64: the GPU #
# tests use Float32 only. Not tested yet on a Mac.                                     #
# ==================================================================================== #
gpu_backend() = Metal.MetalBackend()
gpu_name()    = "Apple $(String(Metal.device().name)) (Metal.jl $(pkgversion(Metal)))"

# LLVM code of the GPU kernels compiled while f() runs
device_llvm(f) = sprint(io -> Metal.@device_code_llvm io = io dump_module = true f())
