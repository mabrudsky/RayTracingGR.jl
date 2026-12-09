# ==================================================================================== #
# Tests on a real GPU, run by Pkg.test() together with the other tests. The GPU of the #
# computer is found by itself: NVIDIA (CUDA.jl), AMD (AMDGPU.jl), Intel (oneAPI.jl) or #
# Apple (Metal.jl). Only the first one that works is tested. Without a GPU the tests   #
# are skipped (the GPU kernel is still tested on the CPU in test/propagate/).          #
# ==================================================================================== #
if Sys.isapple()
    using Metal
else
    using CUDA, AMDGPU, oneAPI
end

const GPU_KIND = Sys.isapple()        ? (Metal.functional() ? "metal" : nothing) :
                 CUDA.functional()    ? "cuda"   :
                 AMDGPU.functional()  ? "amdgpu" :
                 oneAPI.functional()  ? "oneapi" : nothing

# gpu_backend(), gpu_name() and device_llvm(f) of that GPU
GPU_KIND === nothing || include("backend_$(GPU_KIND).jl")

# Does the GPU code compiled while f() runs request memory (integrator escaping to the GPU heap)?
# Must run before any other call with the same types: the code is read when it is compiled.
function kernel_requests_memory(f)
    ir = device_llvm(f)
    isempty(ir) && error("no GPU code was compiled: the kernel was already compiled before this check")
    return occursin("gpu_malloc", ir) || occursin("gpu_gc_pool_alloc", ir)
end

if GPU_KIND === nothing
    @info "No GPU found: the tests on a real GPU are skipped."
else
    @info "Tests on a real GPU: $(gpu_name())"
    include("propagate_gpu_tests.jl")
    include("callback_gpu_tests.jl")
end
