# ==================================================================================== #
# Intel GPU (oneAPI.jl). Included by gpu_tests.jl when oneAPI.functional(). Same       #
# functions as backend_cuda.jl. Some Intel GPUs have no Float64: the GPU tests use     #
# Float32 only.                                                                        #
# ==================================================================================== #
gpu_backend() = oneAPI.oneAPIBackend()
gpu_name()    = "Intel $(oneAPI.properties(oneAPI.device()).name) (oneAPI.jl $(pkgversion(oneAPI)))"

# LLVM code of the GPU kernels compiled while f() runs
device_llvm(f) = sprint(io -> oneAPI.@device_code_llvm io = io dump_module = true f())
