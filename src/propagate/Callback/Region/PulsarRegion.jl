# ======================================================================= #
# Pulsar: the ray is integrated while R_in < r < R_out, where r is the    #
# coordinate_radius of the spacetime (e.g. the Kerr radius).              #
#   R_in  : radius of the neutron star (the ray hits the star)            #
#   R_out : outer radius (the ray escapes towards the observer)           #
# ======================================================================= #
struct PulsarRegion{T<:Union{Float32,Float64}} <: AbstractRegion
    R_in::T
    R_out::T
    function PulsarRegion{T}(R_in, R_out) where {T}
        R_in > zero(T) || throw(ArgumentError("R_in must be positive"))
        R_out > R_in   || throw(ArgumentError("R_out must be greater than R_in"))
        return new{T}(R_in, R_out)
    end
end
PulsarRegion(R_in::T, R_out::T) where {T<:Union{Float32,Float64}} = PulsarRegion{T}(R_in, R_out)  # positional: PulsarRegion(5.0, 50.0)
PulsarRegion(; R_in, R_out) = PulsarRegion(R_in, R_out)                                           # keywords:   PulsarRegion(R_in=5.0, R_out=50.0)
PulsarRegion(R_in::Real, R_out::Real) = throw(ArgumentError("Region parameters must be Float32 or Float64 (both the same type); got R_in::$(typeof(R_in)), R_out::$(typeof(R_out))."))

#------------------------------ surfaces ---------------------------------
@inline function inner_boundary(spacetime::AbstractSpacetime, region::PulsarRegion, x::SVector{4})
    R_in = region.R_in
    r    = coordinate_radius(spacetime, x)
    return r - R_in
end

@inline function outer_boundary(spacetime::AbstractSpacetime, region::PulsarRegion, x::SVector{4})
    R_out = region.R_out
    r     = coordinate_radius(spacetime, x)
    return R_out - r
end

#-------------------------------- CPU ------------------------------------
function condition_pulsar(out, u, t, integrator)
    p         = integrator.p
    spacetime = p.spacetime
    region    = p.region
    x         = SVector(u[1], u[2], u[3], u[4])

    out[1] = inner_boundary(spacetime, region, x)
    out[2] = outer_boundary(spacetime, region, x)
end

affect_pulsar!(integrator, events) = terminate!(integrator)

boundary_callback(::PulsarRegion, ::CPU) =
    VectorContinuousCallback(condition_pulsar, affect_pulsar!, 2; save_positions = (false, false))

#-------------------------------- GPU ------------------------------------
@inline function condition_pulsar_gpu(u, t, integrator)
    p         = integrator.p
    spacetime = p.spacetime
    region    = p.region
    x         = SVector(u[1], u[2], u[3], u[4])

    return inner_boundary(spacetime, region, x) <= 0 || outer_boundary(spacetime, region, x) <= 0
end

@inline function affect_pulsar_gpu!(integrator)
    p         = integrator.p
    spacetime = p.spacetime
    region    = p.region
    u         = integrator.u
    x         = SVector(u[1], u[2], u[3], u[4])

    if inner_boundary(spacetime, region, x) <= 0
        move_to_crossing!(integrator, inner_boundary)
    else
        move_to_crossing!(integrator, outer_boundary)
    end
    terminate!(integrator)
end

boundary_callback(::PulsarRegion, ::GPU) =
    DiscreteCallback(condition_pulsar_gpu, affect_pulsar_gpu!; save_positions = (false, false))
