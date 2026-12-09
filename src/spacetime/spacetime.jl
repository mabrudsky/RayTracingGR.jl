include("spacetime_types.jl")
include("coordinates.jl")
include("christoffel.jl")

#= Declare "metric" and "metric_inverse" here first, with no
   implementation yet, so that every spacetime module (Kerr,
   Schwarzschild, etc.) adds to these SAME functions instead of
   each one creating its own.
=#
function metric end
function metric_inverse end
function numtype end        # numtype(spacetime) -> Float32 or Float64 (precision of the spacetime parameters)
function coordinate_radius end   # coordinate_radius(spacetime, point) -> radius associated with each coordinate system (used for the cuts)
function coordinate_z end        # coordinate_z(spacetime, point) -> height above the equatorial plane, z = r cos θ (used for the disk)
function equatorial_coordinate end   # equatorial_coordinate(spacetime, point) -> coordinate that is zero on the equatorial plane and > 0 above it (used for the disk crossing)

include("Kerr/Kerr.jl")