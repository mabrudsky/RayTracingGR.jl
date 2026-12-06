# ================================================================================ #
# boundary_callback(region, backend): callback that stops each ray at the boundary #
# of the region. One file per region in Region/, with its surfaces and its         #
# condition / affect! functions:                                                   #
#   CPU() -> VectorContinuousCallback + terminate!                                 #
#   GPU   -> DiscreteCallback + move_to_crossing! + terminate!                     #
# The region is read from the parameters p = IntegrationParameters.                #
# ================================================================================ #
function boundary_callback end

include("move_to_crossing.jl")

include("Region/PulsarRegion.jl")
include("Region/AccretionDiskRegion.jl")

function boundary_callback(region::AbstractRegion, configuration::Configuration)
    backend = configuration.backend
    return boundary_callback(region, backend)
end
