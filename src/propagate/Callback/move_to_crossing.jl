# ================================================================================ #
# GPU: moves the state of the integrator to the crossing surface(spacetime,        #
# region, x) = 0 inside the last step: bisection on the interpolation, then one    #
# Newton step along the ray (Float32: from ~9 to 1-2 ulp of the surface)           #
#   Δλ = -g / (dg/dλ),   dg/dλ = ∂_μ g k^μ   (dual numbers x + ε k)                #
# ContinuousCallback does not work in EnsembleGPUKernel (DiffEqGPU issue #219).    #
# ================================================================================ #
@inline function move_to_crossing!(integrator, surface)
    p         = integrator.p
    spacetime = p.spacetime
    region    = p.region
    uprev     = integrator.uprev
    xprev     = SVector(uprev[1], uprev[2], uprev[3], uprev[4])
    side      = surface(spacetime, region, xprev) > 0
    t_in      = integrator.tprev
    t_out     = integrator.t

    for _ in 1:50
        t_mid = (t_in + t_out) / 2
        u_mid = integrator(t_mid)
        x_mid = SVector(u_mid[1], u_mid[2], u_mid[3], u_mid[4])
        (surface(spacetime, region, x_mid) > 0) == side ? (t_in = t_mid) : (t_out = t_mid)
    end
    change_t_via_interpolation!(integrator, t_out)

    u  = integrator.u
    t  = integrator.t
    f  = integrator.f
    x  = SVector(u[1], u[2], u[3], u[4])
    k  = SVector(u[5], u[6], u[7], u[8])
    g  = surface(spacetime, region, Dual.(x, k))
    Δλ = -value(g) / partials(g, 1)
    integrator.u = u + Δλ * f(u, p, t)
end
