# ======================================================================= #
# Accretion disk around a black hole: thin disk on the equatorial plane   #
# z = 0 between R_in and R_out. The ray is integrated until:              #
#   - it crosses the equatorial plane inside the disk: it hits the disk;  #
#   - r = R_min: it falls into the black hole (e.g. R_min = r_+ + 0.05);  #
#   - r = R_max: it escapes.                                              #
# Crossing the equatorial plane outside the disk does NOT stop the ray.   #
# ======================================================================= #
struct AccretionDiskRegion{T<:Union{Float32,Float64}} <: AbstractRegion
    R_min::T
    R_max::T
    R_in::T
    R_out::T
    function AccretionDiskRegion{T}(R_min, R_max, R_in, R_out) where {T}
        R_min >= zero(T) || throw(ArgumentError("R_min must be non-negative"))
        R_in >= R_min    || throw(ArgumentError("R_in must be greater than or equal to R_min"))
        R_out >= R_in    || throw(ArgumentError("R_out must be greater than or equal to R_in"))
        R_max > R_out    || throw(ArgumentError("R_max must be greater than R_out"))
        return new{T}(R_min, R_max, R_in, R_out)
    end
end
AccretionDiskRegion(R_min::T, R_max::T, R_in::T, R_out::T) where {T<:Union{Float32,Float64}} =
    AccretionDiskRegion{T}(R_min, R_max, R_in, R_out)                    # positional: AccretionDiskRegion(2.0, 6000.0, 2.0, 15.0)
AccretionDiskRegion(; R_min, R_max, R_in, R_out) = AccretionDiskRegion(R_min, R_max, R_in, R_out)   # keywords
AccretionDiskRegion(R_min::Real, R_max::Real, R_in::Real, R_out::Real) =
    throw(ArgumentError("Region parameters must be Float32 or Float64 (all the same type); got " *
                        "$(typeof(R_min)), $(typeof(R_max)), $(typeof(R_in)), $(typeof(R_out))."))

#------------------------------ surfaces ---------------------------------
@inline function inner_boundary(spacetime::AbstractSpacetime, region::AccretionDiskRegion, x::SVector{4})
    R_min = region.R_min
    r     = coordinate_radius(spacetime, x)
    return r - R_min
end

@inline function outer_boundary(spacetime::AbstractSpacetime, region::AccretionDiskRegion, x::SVector{4})
    R_max = region.R_max
    r     = coordinate_radius(spacetime, x)
    return R_max - r
end

@inline equatorial_plane(spacetime::AbstractSpacetime, region::AccretionDiskRegion, x::SVector{4}) = coordinate_z(spacetime, x)

@inline function on_disk(spacetime::AbstractSpacetime, region::AccretionDiskRegion, x::SVector{4})
    R_in  = region.R_in
    R_out = region.R_out
    r     = coordinate_radius(spacetime, x)
    return R_in <= r <= R_out
end

#-------------------------------- CPU ------------------------------------
function condition_disk(out, u, t, integrator)
    p         = integrator.p
    spacetime = p.spacetime
    region    = p.region
    x         = SVector(u[1], u[2], u[3], u[4])

    out[1] = inner_boundary(spacetime, region, x)
    out[2] = outer_boundary(spacetime, region, x)
    out[3] = equatorial_plane(spacetime, region, x)
end

# events[i] ≠ 0: surface i was crossed. The equatorial plane only stops the ray on the disk.
function affect_disk!(integrator, events)
    p         = integrator.p
    spacetime = p.spacetime
    region    = p.region
    u         = integrator.u
    x         = SVector(u[1], u[2], u[3], u[4])

    crosses_boundary = events[1] != 0 || events[2] != 0
    hits_disk        = events[3] != 0 && on_disk(spacetime, region, x)
    (crosses_boundary || hits_disk) && terminate!(integrator)
end

boundary_callback(::AccretionDiskRegion, ::CPU) =
    VectorContinuousCallback(condition_disk, affect_disk!, 3; save_positions = (false, false))

#-------------------------------- GPU ------------------------------------
@inline function condition_disk_gpu(u, t, integrator)
    p         = integrator.p
    spacetime = p.spacetime
    region    = p.region
    uprev     = integrator.uprev
    x         = SVector(u[1], u[2], u[3], u[4])
    xprev     = SVector(uprev[1], uprev[2], uprev[3], uprev[4])

    crosses_plane = signbit(equatorial_plane(spacetime, region, xprev)) != signbit(equatorial_plane(spacetime, region, x))
    return inner_boundary(spacetime, region, x) <= 0 ||
           outer_boundary(spacetime, region, x) <= 0 ||
           (on_disk(spacetime, region, x) && crosses_plane)
end

@inline function affect_disk_gpu!(integrator)
    p         = integrator.p
    spacetime = p.spacetime
    region    = p.region
    u         = integrator.u
    x         = SVector(u[1], u[2], u[3], u[4])

    if inner_boundary(spacetime, region, x) <= 0
        move_to_crossing!(integrator, inner_boundary)
    elseif outer_boundary(spacetime, region, x) <= 0
        move_to_crossing!(integrator, outer_boundary)
    else
        move_to_crossing!(integrator, equatorial_plane)
    end
    terminate!(integrator)
end

boundary_callback(::AccretionDiskRegion, ::GPU) =
    DiscreteCallback(condition_disk_gpu, affect_disk_gpu!; save_positions = (false, false))
