using RayTracingGR
import Test: @testset, @test
import StaticArrays: SVector
import KernelAbstractions
import SciMLBase
import OrdinaryDiffEqTsit5: Tsit5
import DiffEqGPU: GPUTsit5, EnsembleGPUKernel

# boundary_callback on a real GPU, used directly with SciMLBase.solve (without propagate), in Float32.
# Included by gpu_tests.jl only when there is a GPU: gpu_backend() and kernel_requests_memory come from there.
# Uses pulsar_rays (callback_tests.jl).

@testset "boundary_callback on the GPU" begin
    n         = 10_000
    spacetime = Kerr.KerrSchildCoordinates(1f0, 0.1f0)
    region    = PulsarRegion(5f0, 50f0)
    data      = pulsar_rays(spacetime, n, Float32)
    cfg       = RayTracingGR.Configuration(spacetime = spacetime, equations = RayTracingGR.GeodesicEquationsVacuum(),
                                           backend = gpu_backend(), u0 = SVector{8}(data[:, 1]), tspan = (0f0, 500f0))
    ensemble  = RayTracingGR.Ensemble_Problem(cfg, data, region)
    callback  = boundary_callback(region, gpu_backend())
    @test callback isa SciMLBase.DiscreteCallback

    solve_gpu(trajectories) = SciMLBase.solve(ensemble, GPUTsit5(), EnsembleGPUKernel(gpu_backend());
                                              trajectories = trajectories, callback = callback, merge_callbacks = true,
                                              adaptive = true, save_everystep = false, save_start = false,
                                              abstol = 1f-6, reltol = 1f-6)
    @test !kernel_requests_memory(() -> solve_gpu(32))

    gpu   = solve_gpu(n)
    r_gpu = [coordinate_radius(spacetime, SVector(u[1], u[2], u[3], u[4])) for u in gpu.u]
    ulps_from_border(r) = min(abs(r - region.R_in) / eps(region.R_in), abs(r - region.R_out) / eps(region.R_out))
    @test maximum(ulps_from_border, r_gpu) <= 3                 # every ray stops at most 3 ulp from a border

    # The first rays again on the CPU (Tsit5 + the CPU callback): same border, except a few grazing rays
    # that enter r < R_in and come back within one GPU step (the GPU condition only sees the end of the step)
    m     = 1000
    cpu   = SciMLBase.solve(ensemble, Tsit5(), SciMLBase.EnsembleThreads(); trajectories = m,
                            callback = boundary_callback(region, KernelAbstractions.CPU()),
                            save_everystep = false, save_start = false, abstol = 1f-6, reltol = 1f-6)
    r_cpu = [coordinate_radius(spacetime, SVector(u[1], u[2], u[3], u[4])) for u in cpu.u]
    @test count((r_cpu .< 10) .!= (r_gpu[1:m] .< 10)) <= m ÷ 500
end
