# ==================================================================================== #
# AMD GPU (AMDGPU.jl). Included by gpu_tests.jl when AMDGPU.functional(). Same         #
# functions as backend_cuda.jl. Not tested yet on an AMD GPU.                          #
# ==================================================================================== #
gpu_backend() = AMDGPU.ROCBackend()
gpu_name()    = "AMD $(AMDGPU.device()) (AMDGPU.jl $(pkgversion(AMDGPU)))"

# LLVM code of the GPU kernels compiled while f() runs
device_llvm(f) = sprint(io -> AMDGPU.@device_code_llvm io = io dump_module = true f())
