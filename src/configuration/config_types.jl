# Parameters p of the integrator: read by the equations (spacetime) and by the callbacks (region).
# If a future equation set needs parameters, they live inside its struct and it is added here as a field.
Base.@kwdef struct IntegrationParameters{S <: AbstractSpacetime, R} <: AbstractConfiguration
    spacetime::S
    region::R
end

Base.@kwdef struct Configuration{N, T <: Union{Float32,Float64}, S <: AbstractSpacetime, E <: AbstractEquationSet, B <: Backend} <: AbstractConfiguration
    spacetime::S
    equations::E
    backend::B
    u0::SVector{N,T}
    tspan::Tuple{T,T}
end
