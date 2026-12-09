# ================================================================================ #
# GPU: tools of the DiscreteCallbacks to find where the ray crosses a surface      #
# surface(spacetime, region, x) = 0 inside the last step tprev → t, using the      #
# interpolation of the integrator, integrator(t).                                  #
# ContinuousCallback does not work in EnsembleGPUKernel (DiffEqGPU issue #219).    #
# ================================================================================ #

# Time between t_in and t_out at which the surface changes sign (bisection on the interpolation)
@inline function crossing_time(integrator, surface, t_in, t_out)
    p         = integrator.p
    spacetime = p.spacetime
    region    = p.region
    u_in      = integrator(t_in)
    side      = surface(spacetime, region, SVector(u_in[1], u_in[2], u_in[3], u_in[4])) > 0

    for _ in 1:50
        t_mid = (t_in + t_out) / 2
        u_mid = integrator(t_mid)
        (surface(spacetime, region, SVector(u_mid[1], u_mid[2], u_mid[3], u_mid[4])) > 0) == side ? (t_in = t_mid) : (t_out = t_mid)
    end
    return t_out
end

#------------------------- move to the surface ---------------------------
# Moves the state of the integrator to the crossing of the surface inside the last step,
# then one Newton step along the ray (Float32: from ~9 to 1-2 ulp of the surface):
#   Δλ = -g / (dg/dλ),   dg/dλ = ∂_μ g k^μ   (dual numbers x + ε k)
# The state is moved by hand: change_t_via_interpolation! of DiffEqGPU does Int(round(...)),
# which can throw InexactError and makes the kernel request memory (does not compile on Intel or Apple)
@inline function move_to_crossing!(integrator, surface)
    p         = integrator.p
    spacetime = p.spacetime
    region    = p.region
    f         = integrator.f

    t  = crossing_time(integrator, surface, integrator.tprev, integrator.t)
    u  = integrator(t)
    x  = SVector(u[1], u[2], u[3], u[4])
    k  = SVector(u[5], u[6], u[7], u[8])
    g  = surface(spacetime, region, Dual.(x, k))
    Δλ = -value(g) / partials(g, 1)
    integrator.t = t
    integrator.u = u + Δλ * f(u, p, t)
end
