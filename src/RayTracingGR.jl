module RayTracingGR
    import ForwardDiff: Dual, Partials, partials, derivative, value
    using StaticArrays
    import LinearAlgebra: dot
    import KernelAbstractions: Backend, CPU, GPU, get_backend, supports_float64
    import SciMLBase: ODEProblem, EnsembleProblem, remake, solve, EnsembleThreads, AbstractODEAlgorithm,
                      VectorContinuousCallback, DiscreteCallback, terminate!
    import OrdinaryDiffEqVerner: Vern9
    import DiffEqGPU: GPUTsit5, EnsembleGPUKernel, GPUODEAlgorithm

    include("RayTracing_types.jl")
    include("configuration/configuration.jl")
    include("spacetime/spacetime.jl")
    include("propagate/propagate.jl")   
    
    # Export spacetime module
    export Kerr

    # Export coordinate systems
    export CartesianCoordinate, SphericalCoordinate
    
    # Export spacetime functions
    export metric, metric_inverse, christoffel, coordinate_radius, coordinate_z, equatorial_coordinate

    # Export integration regions (callbacks)
    export PulsarRegion, AccretionDiskRegion, boundary_callback

    # Export configuration, equation sets and propagation of the rays
    export Configuration, GeodesicEquationsVacuum, ParallelTransportEquationsVacuum
    export propagate

    # Export backends (users do not need to load KernelAbstractions)
    export CPU
    
end