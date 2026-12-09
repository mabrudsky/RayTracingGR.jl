using RayTracingGR
import Test: @testset, @test
import StaticArrays: SVector
import KernelAbstractions

# propagate on a real GPU, in Float32 (some GPUs have no Float64), compared with Float64 on the CPU.
# Included by gpu_tests.jl only when there is a GPU: gpu_backend() and kernel_requests_memory come from there.
# Uses pulsar_rays (callback_tests.jl) and pulsar_configuration (solve_tests.jl).

radius_of(spacetime, final, j) = coordinate_radius(spacetime, SVector{4}(final[1:4, j]))
ulps_to_border(region, r) = min(abs(r - region.R_in) / eps(region.R_in), abs(r - region.R_out) / eps(region.R_out))

@testset "propagate on the GPU - no memory requested inside the kernel" begin
    spacetime = Kerr.KerrSchildCoordinates(1f0, 0.1f0)
    data      = pulsar_rays(spacetime, 32, Float32)
    cfg       = pulsar_configuration(spacetime, data, gpu_backend())
    disk      = AccretionDiskRegion(R_in = 2.05f0, R_out = 50f0, R_disk_in = 6f0, R_disk_out = 15f0)
    @test !kernel_requests_memory(() -> propagate(cfg, data, PulsarRegion(5f0, 50f0)))
    @test !kernel_requests_memory(() -> propagate(cfg, data, disk))
end

@testset "propagate on the GPU - every ray stops at a border ($n rays)" for n in (10_000, 100_000)
    spacetime = Kerr.KerrSchildCoordinates(1f0, 0.1f0)
    region    = PulsarRegion(5f0, 50f0)
    data      = pulsar_rays(spacetime, n, Float32)
    final     = propagate(pulsar_configuration(spacetime, data, gpu_backend()), data, region)
    ulps      = [ulps_to_border(region, radius_of(spacetime, final, j)) for j in 1:n]
    @test maximum(ulps) <= 3                 # bisection + Newton step: at most 3 ulp from the border
end

@testset "propagate on the GPU - same result as the CPU in Float64" begin
    n           = 2000
    spacetime   = Kerr.KerrSchildCoordinates(1f0, 0.1f0)
    spacetime64 = Kerr.KerrSchildCoordinates(1.0, 0.1)
    data        = pulsar_rays(spacetime, n, Float32)
    gpu = Float64.(propagate(pulsar_configuration(spacetime, data, gpu_backend()), data, PulsarRegion(5f0, 50f0)))
    data64 = Float64.(data)
    cpu = propagate(pulsar_configuration(spacetime64, data64, KernelAbstractions.CPU()), data64, PulsarRegion(5.0, 50.0))
    hits(final) = [radius_of(spacetime64, final, j) < 10 for j in 1:n]
    rel = [maximum(abs.(gpu[:, j] .- cpu[:, j]) ./ max.(abs.(cpu[:, j]), 1)) for j in 1:n]
    @test hits(gpu) == hits(cpu)                          # every ray ends on the same border
    @test sort(rel)[n ÷ 2] < 1e-5                         # median relative difference (A30: 3e-7)
    @test count(>(1e-3), rel) <= n ÷ 500                  # a few rays near the critical orbit
end

@testset "propagate on the GPU - accretion disk" begin
    # The ray stops on the equatorial plane only inside the disk (6 ≤ r ≤ 15), at R_in = 2.05 (falls)
    # or at R_out = 50 (escapes). Crossing the plane outside the disk must not stop it.
    n           = 2000
    spacetime   = Kerr.KerrSchildCoordinates(1f0, 0.1f0)
    spacetime64 = Kerr.KerrSchildCoordinates(1.0, 0.1)
    disk        = AccretionDiskRegion(R_in = 2.05f0, R_out = 50f0, R_disk_in = 6f0, R_disk_out = 15f0)
    disk64      = AccretionDiskRegion(R_in = 2.05, R_out = 50.0, R_disk_in = 6.0, R_disk_out = 15.0)
    data        = pulsar_rays(spacetime, n, Float32)
    data64      = Float64.(data)
    gpu = propagate(pulsar_configuration(spacetime, data, gpu_backend()), data, disk)
    cpu = propagate(pulsar_configuration(spacetime64, data64, KernelAbstractions.CPU()), data64, disk64)
    function where_it_ends(spacetime, region, final, j)
        r = radius_of(spacetime, final, j)
        z = coordinate_z(spacetime, SVector{4}(final[1:4, j]))
        tol = 1e-3 * region.R_out
        abs(r - region.R_in)  < tol ? :fell :
        abs(r - region.R_out) < tol ? :escaped :
        (abs(z) < tol && region.R_disk_in <= r <= region.R_disk_out) ? :disk : :elsewhere
    end
    ends   = [where_it_ends(spacetime, disk, gpu, j) for j in 1:n]
    ends64 = [where_it_ends(spacetime64, disk64, cpu, j) for j in 1:n]
    @test count(==(:elsewhere), ends) == 0
    @test count(==(:disk), ends) > 0 && count(==(:fell), ends) > 0 && count(==(:escaped), ends) > 0
    @test count(ends .!= ends64) <= n ÷ 500                # same ending as the CPU in Float64
end
