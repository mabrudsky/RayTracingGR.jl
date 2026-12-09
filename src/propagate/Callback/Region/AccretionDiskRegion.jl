# ======================================================================= #
# Accretion disk around a black hole: thin disk on the equatorial plane   #
# z = 0 between R_disk_in and R_disk_out. The ray is integrated until:    #
#   - it crosses the equatorial plane inside the disk: it hits the disk;  #
#   - r = R_in: it falls into the black hole (e.g. R_in = r_+ + 0.05);    #
#   - r = R_out: it escapes.                                              #
# Crossing the equatorial plane outside the disk does NOT stop the ray.   #
# ======================================================================= #
struct AccretionDiskRegion{T<:Union{Float32,Float64}} <: AbstractRegion
    R_in::T
    R_out::T
    R_disk_in::T
    R_disk_out::T
    function AccretionDiskRegion{T}(R_in, R_out, R_disk_in, R_disk_out) where {T}
        R_in >= zero(T)         || throw(ArgumentError("R_in must be non-negative"))
        R_disk_in >= R_in       || throw(ArgumentError("R_disk_in must be greater than or equal to R_in"))
        R_disk_out >= R_disk_in || throw(ArgumentError("R_disk_out must be greater than or equal to R_disk_in"))
        R_out > R_disk_out      || throw(ArgumentError("R_out must be greater than R_disk_out"))
        return new{T}(R_in, R_out, R_disk_in, R_disk_out)
    end
end
AccretionDiskRegion(R_in::T, R_out::T, R_disk_in::T, R_disk_out::T) where {T<:Union{Float32,Float64}} =
    AccretionDiskRegion{T}(R_in, R_out, R_disk_in, R_disk_out)          # positional: AccretionDiskRegion(2.0, 6000.0, 2.0, 15.0)
AccretionDiskRegion(; R_in, R_out, R_disk_in, R_disk_out) = AccretionDiskRegion(R_in, R_out, R_disk_in, R_disk_out)   # keywords
AccretionDiskRegion(R_in::Real, R_out::Real, R_disk_in::Real, R_disk_out::Real) =
    throw(ArgumentError("Region parameters must be Float32 or Float64 (all the same type); got " *
                        "$(typeof(R_in)), $(typeof(R_out)), $(typeof(R_disk_in)), $(typeof(R_disk_out))."))

#------------------------------ surfaces ---------------------------------
# Zero at r = R_in and at r = R_out
@inline function radial_boundary(spacetime::AbstractSpacetime, region::AccretionDiskRegion, x::SVector{4})
    R_in  = region.R_in
    R_out = region.R_out
    r     = coordinate_radius(spacetime, x)
    return (r - R_in) * (R_out - r)
end

@inline equatorial_plane(spacetime::AbstractSpacetime, region::AccretionDiskRegion, x::SVector{4}) = equatorial_coordinate(spacetime, x)

@inline function on_disk(spacetime::AbstractSpacetime, region::AccretionDiskRegion, x::SVector{4})
    R_disk_in  = region.R_disk_in
    R_disk_out = region.R_disk_out
    r          = coordinate_radius(spacetime, x)
    return R_disk_in <= r <= R_disk_out
end

#-------------------------------- CPU ------------------------------------
function condition_disk(out, u, t, integrator)
    p         = integrator.p
    spacetime = p.spacetime
    region    = p.region
    x         = SVector(u[1], u[2], u[3], u[4])

    out[1] = radial_boundary(spacetime, region, x)
    out[2] = equatorial_plane(spacetime, region, x)
end

# events[i] ≠ 0: surface i was crossed. The equatorial plane only stops the ray on the disk.
function affect_disk!(integrator, events)
    p         = integrator.p
    spacetime = p.spacetime
    region    = p.region
    u         = integrator.u
    x         = SVector(u[1], u[2], u[3], u[4])

    crosses_boundary = events[1] != 0
    hits_disk        = events[2] != 0 && on_disk(spacetime, region, x)
    (crosses_boundary || hits_disk) && terminate!(integrator)
end

boundary_callback(::AccretionDiskRegion, ::CPU) =
    VectorContinuousCallback(condition_disk, affect_disk!, 2; save_positions = (false, false))

#-------------------------------- GPU ------------------------------------
@inline function condition_disk_gpu(u, t, integrator)
    p         = integrator.p
    spacetime = p.spacetime
    region    = p.region
    uprev     = integrator.uprev
    x         = SVector(u[1], u[2], u[3], u[4])
    xprev     = SVector(uprev[1], uprev[2], uprev[3], uprev[4])

    radial_boundary(spacetime, region, x) <= 0 && return true

    # The plane is crossed inside the step: the ray stops if the crossing point is on the disk
    crosses_plane = signbit(equatorial_plane(spacetime, region, xprev)) != signbit(equatorial_plane(spacetime, region, x))
    crosses_plane || return false
    u_cross = integrator(crossing_time(integrator, equatorial_plane, integrator.tprev, integrator.t))
    return on_disk(spacetime, region, SVector(u_cross[1], u_cross[2], u_cross[3], u_cross[4]))
end

@inline function affect_disk_gpu!(integrator)
    p         = integrator.p
    spacetime = p.spacetime
    region    = p.region
    u         = integrator.u
    x         = SVector(u[1], u[2], u[3], u[4])

    if radial_boundary(spacetime, region, x) <= 0
        move_to_crossing!(integrator, radial_boundary)
    else
        move_to_crossing!(integrator, equatorial_plane)
    end
    terminate!(integrator)
end

boundary_callback(::AccretionDiskRegion, ::GPU) =
    DiscreteCallback(condition_disk_gpu, affect_disk_gpu!; save_positions = (false, false))
