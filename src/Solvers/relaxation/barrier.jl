function _update_monotone!(
    barrier::MadNLPCore.AbstractBarrierUpdate{T},
    solver::RelaxationSolver{T},
    sc::T,
) where {T}
    ipm = solver.ipm
    rnlp = ipm.nlp
    ncc = get_ncc(solver.mpcc)
    inf_compl_mu = MadCore.get_inf_compl(
        ipm.x_lr,
        ipm.xl_r,
        ipm.zl_r,
        ipm.xu_r,
        ipm.x_ur,
        ipm.zu_r,
        ipm.mu,
        sc,
    )
    inf_pr = ipm.inf_pr
    while (ipm.mu > max(barrier.mu_min, ipm.opt.tol/10)) &&
        (max(inf_pr, ipm.inf_du, inf_compl_mu) <= ipm.opt.barrier_tol_factor*ipm.mu)
        mu_new = MadCore.get_mu(
            ipm.mu,
            barrier.mu_min,
            barrier.mu_linear_decrease_factor,
            barrier.mu_superlinear_decrease_power,
            ipm.opt.tol,
            ipm.opt.barrier_tol_factor,
        )
        mu_new == ipm.mu && break
        ipm.mu = mu_new
        ipm.tau = MadCore.get_tau(ipm.mu, ipm.opt.tau_min)
        inf_compl_mu = MadCore.get_inf_compl(
            ipm.x_lr,
            ipm.xl_r,
            ipm.zl_r,
            ipm.xu_r,
            ipm.x_ur,
            ipm.zu_r,
            ipm.mu,
            sc,
        )

        # calculate new sigma
        sigma_candidate = sigma_from_mu(solver, solver.opts.relaxation_update, ipm.mu)
        inf_relaxed_cc = zero(T)
        sigma_old = get_relaxation(rnlp)
        for ii in 1:ncc
            row = length(ipm.c)-ncc+ii
            c = ipm.c[row] + ipm.cb.con_scale[row]*(sigma_old[ii]-sigma_candidate)
            inf_relaxed_cc = max(inf_relaxed_cc, abs(c))
        end
        inf_pr = max(inf_pr, inf_relaxed_cc)
        empty!(ipm.filter)
        push!(ipm.filter, (ipm.theta_max, -Inf))
    end
    return
end

function MadNLPCore.update_barrier!(
    barrier::MadNLPCore.MonotoneUpdate{T},
    solver::RelaxationSolver{T},
    sc::T,
) where {T}
    return _update_monotone!(barrier, solver, sc)
end

function MadNLPCore.get_adaptive_mu(
    solver::RelaxationSolver{T},
    barrier::MadNLPCore.LOQOUpdate{T},
) where {T}
    ipm = solver.ipm
    mu = MadCore.get_average_complementarity(solver) # get average complementarity.
    min_cc = MadCore.get_min_complementarity(solver)
    xi = min_cc/mu
    sigma = barrier.gamma*min((1-barrier.r)*((1-xi)/xi), 2)^3
    return clamp(sigma * mu, barrier.mu_min, barrier.mu_max)
end

# Set RHS
function set_aug_rhs_aff!(
    solver::RelaxationSolver,
    kkt::MadCore.AbstractKKTSystem,
    c::AbstractVector,
)
    ipm = solver.ipm
    px = MadCore.primal(ipm.p)
    x = MadCore.primal(ipm.x)
    f = MadCore.primal(ipm.f)
    xl = MadCore.primal(ipm.xl)
    xu = MadCore.primal(ipm.xu)
    zl = MadCore.full(ipm.zl)
    zu = MadCore.full(ipm.zu)
    py = MadCore.dual(ipm.p)
    pzl = MadCore.dual_lb(ipm.p)
    pzu = MadCore.dual_ub(ipm.p)

    ncon = get_ncon(solver.mpcc)
    ncc = get_ncc(solver.mpcc)

    px .= .-f .+ zl .- zu .- ipm.jacl
    py .= .-c
    rows = (ncon+1):(ncon+ncc)
    @views py[rows] .-= ipm.cb.con_scale[rows] .* get_relaxation(solver.rnlp)
    pzl .= (ipm.xl_r .- ipm.x_lr) .* ipm.zl_r
    pzu .= (ipm.xu_r .- ipm.x_ur) .* ipm.zu_r
    return
end

function MadNLPCore.set_centering_aug_rhs!(
    solver::RelaxationSolver,
    kkt::MadCore.AbstractKKTSystem,
    mu,
)
    ipm = solver.ipm
    px = MadCore.primal(ipm.p)
    py = MadCore.dual(ipm.p)
    pzl = MadCore.dual_lb(ipm.p)
    pzu = MadCore.dual_ub(ipm.p)

    ncon = get_ncon(solver.mpcc)
    ncc = get_ncc(solver.mpcc)

    px .= 0
    py .= 0
    py[(ncon+1):(ncon+ncc)] .+= mu
    pzl .= mu
    pzu .= -mu
    return
end

function MadNLPCore._check_progress(
    barrier::MadNLPCore.AbstractAdaptiveUpdate{T},
    solver::RelaxationSolver{T},
) where {T}
    # TODO(@anton): We need need to specialize the filter here if we want to be correct
    #               for now we try without.
    ipm = solver.ipm
    if !barrier.globalization
        return true
    end
    kappa_1 = T(1e-5) # filter margin width
    kappa_2 = T(1.0)  # filter margin maximum width
    # Check current progress using filter line search
    theta = MadNLPCore.get_theta(ipm.c)
    varphi = MadNLPCore.get_varphi(ipm.obj_val, ipm.x_lr, ipm.xl_r, ipm.xu_r, ipm.x_ur, ipm.mu)
    kkt_error = max(ipm.inf_pr, ipm.inf_du, ipm.inf_compl, solver.inf_pr_cc)
    delta = kappa_1 * min(kappa_2, kkt_error)
    return MadNLPCore.is_filter_acceptable(ipm.filter, theta + delta, varphi + delta)
end

function MadNLPCore.get_fixed_mu(
    solver::RelaxationSolver{T},
    barrier::MadNLPCore.AbstractAdaptiveUpdate{T},
) where {T}
    # TODO(@anton) This maybe only makes sense if we have the proportional sigma update
    mu = T(0.8) * MadCore.get_average_complementarity(solver)
    return clamp(mu, barrier.mu_min, barrier.mu_max)
end

function MadNLPCore._evaluate_quality_function(
    solver::RelaxationSolver,
    sigma,
    step_aff,
    step_cen,
    res_dual,
    res_primal,
)
    ipm = solver.ipm
    n, m = ipm.n, ipm.m
    ncc = get_ncc(solver.mpcc)
    ind_cc1 = solver.ind_cc1
    ind_cc2 = solver.ind_cc2
    nlb, nub = ipm.nlb, ipm.nub
    tau = ipm.tau
    d = ipm.d # Load buffer
    x_pr = MadCore.variable(ipm.x)
    xl_pr = MadCore.variable(ipm.xl)
    dx_pr = MadCore.primal(ipm.d)

    # Δ(σ) = Δ_aff + σ Δ_cen
    MadCore.full(d) .= MadCore.full(step_aff) .+ sigma .* MadCore.full(step_cen)
    # Primal step
    alpha_pr = MadCore.get_alpha_max(
        MadCore.primal(ipm.x),
        MadCore.primal(ipm.xl),
        MadCore.primal(ipm.xu),
        MadCore.primal(d),
        tau,
    )
    # Dual step
    alpha_du =
        MadCore.get_alpha_z(ipm.zl_r, ipm.zu_r, MadCore.dual_lb(d), MadCore.dual_ub(d), tau)

    # (x + αp Δx - xl)ᵀ (zl + αd Δzl)
    inf_compl_lb = mapreduce(
        (x, xl, dx, z, dz) -> ((x + alpha_pr * dx - xl) * (z + alpha_du * dz))^2,
        +,
        ipm.x_lr,
        ipm.xl_r,
        ipm.dx_lr,
        ipm.zl_r,
        MadCore.dual_lb(d);
        init = 0.0,
    )
    # (xu - x - αp Δx)ᵀ (zu + αd Δzu)
    inf_compl_ub = mapreduce(
        (x, xu, dx, z, dz) -> ((xu - x - alpha_pr * dx) * (z + alpha_du * dz))^2,
        +,
        ipm.x_ur,
        ipm.xu_r,
        ipm.dx_ur,
        ipm.zu_r,
        MadCore.dual_ub(d);
        init = 0.0,
    )
    @views begin
        inf_compl_pr =
            mapreduce(
                (x1, x1l, x2, x2l, dx1, dx2) ->
                    ((x1 + (alpha_pr * dx1) - x1l) * (x2 + (alpha_pr * dx2) - x2l))^2,
                +,
                x_pr[ind_cc1],
                xl_pr[ind_cc1],
                x_pr[ind_cc2],
                xl_pr[ind_cc2],
                dx_pr[ind_cc1],
                dx_pr[ind_cc2];
                init = 0.0,
            ) / ncc
    end

    # Primal infeasibility
    inf_pr = (1.0 - alpha_pr)^2 * res_primal^2 / n
    # Dual infeasibility
    inf_du = (1.0 - alpha_du)^2 * res_dual^2 / (m-ncc)
    # Complementarity infeasibility
    inf_compl = (inf_compl_lb + inf_compl_ub) / (nlb + nub)

    # Quality function qL defined in Eq. (4.2)
    return inf_du + inf_pr + inf_compl + inf_compl_pr
end

function MadNLPCore._run_golden_search!(
    solver::RelaxationSolver,
    barrier,
    sigma_lb,
    sigma_ub,
    step_aff,
    step_cen,
    res_primal,
    res_dual,
)
    ipm = solver.ipm
    gfac = 0.5 * (3.0 - sqrt(5.0))

    sigma_1, sigma_2 = sigma_lb, sigma_ub
    phi_1 = MadNLPCore._evaluate_quality_function(
        solver,
        sigma_1,
        step_aff,
        step_cen,
        res_primal,
        res_dual,
    )
    phi_2 = MadNLPCore._evaluate_quality_function(
        solver,
        sigma_2,
        step_aff,
        step_cen,
        res_primal,
        res_dual,
    )

    sigma_mid1 = sigma_lb + gfac * (sigma_ub - sigma_lb)
    sigma_mid2 = sigma_lb + (1.0 - gfac) * (sigma_ub - sigma_lb)
    phi_mid1 = MadNLPCore._evaluate_quality_function(
        solver,
        sigma_mid1,
        step_aff,
        step_cen,
        res_primal,
        res_dual,
    )
    phi_mid2 = MadNLPCore._evaluate_quality_function(
        solver,
        sigma_mid2,
        step_aff,
        step_cen,
        res_primal,
        res_dual,
    )

    # Golden search
    for i in 1:barrier.max_gs_iter
        if phi_mid1 > phi_mid2
            sigma_1 = sigma_mid1
            phi_1 = phi_mid1
            sigma_mid1 = sigma_mid2
            sigma_mid2 = sigma_1 + (1.0 - gfac) * (sigma_2 - sigma_1)
            phi_mid2 = MadNLPCore._evaluate_quality_function(
                solver,
                sigma_mid2,
                step_aff,
                step_cen,
                res_primal,
                res_dual,
            )
        else
            sigma_2 = sigma_mid2
            phi_2 = phi_mid2
            sigma_mid2 = sigma_mid1
            sigma_mid1 = sigma_1 + gfac * (sigma_2 - sigma_1)
            phi_mid1 = MadNLPCore._evaluate_quality_function(
                solver,
                sigma_mid1,
                step_aff,
                step_cen,
                res_primal,
                res_dual,
            )
        end

        if sigma_2 - sigma_1 < barrier.sigma_tol * sigma_2
            break
        end
    end
    # Compute final sigma
    sigma, phi = phi_mid1 < phi_mid2 ? (sigma_mid1, phi_mid1) : (sigma_mid2, phi_mid2)
    return sigma
end

function MadNLPCore.get_adaptive_mu(
    solver::RelaxationSolver,
    barrier::MadNLPCore.QualityFunctionUpdate,
)
    ipm = solver.ipm
    linear_solver = ipm.kkt.linear_solver
    step_aff = ipm._w3 # buffer 1
    step_cen = ipm._w4 # buffer 2
    if ipm.cnt.factorization_cnt == 0
        MadCore.factorize_wrapper!(ipm)
    end
    # Affine step
    set_aug_rhs_aff!(solver, ipm.kkt, ipm.c)
    # Get primal and dual infeasibility directly 1from the values in RHS p
    res_primal = norm(@view(MadCore.dual(ipm.p)[1:get_ncon(solver.mpcc)]))
    res_dual = norm(MadCore.primal(ipm.p))

    # Get approximate solution without iterative refinement
    copyto!(MadCore.full(step_aff), MadCore.full(ipm.p))
    MadCore.solve_kkt!(ipm.kkt, step_aff)

    # Get average complementarity
    mu = MadCore.get_average_complementarity(solver)
    # Centering step
    MadNLPCore.set_centering_aug_rhs!(solver, ipm.kkt, mu)
    # NOTE(@anton) Ipopt also applies the dual infeasibility perturbation for some reason???
    MadCore.dual_inf_perturbation!(
        MadCore.primal(ipm.p),
        ipm.ind_llb,
        ipm.ind_uub,
        mu,
        ipm.opt.kappa_d,
    )
    # Get (again) approximate solution without iterative refinement
    copyto!(MadCore.full(step_cen), MadCore.full(ipm.p))
    MadCore.solve_kkt!(ipm.kkt, step_cen)

    # Refine the search interval using Ipopt's heuristics
    # First, check if sigma is greater than 1.
    phi1 = MadNLPCore._evaluate_quality_function(
        solver,
        1.0,
        step_aff,
        step_cen,
        res_primal,
        res_dual,
    )
    sigma_1m = 1.0 - 1e-4
    phi1m = MadNLPCore._evaluate_quality_function(
        solver,
        sigma_1m,
        step_aff,
        step_cen,
        res_primal,
        res_dual,
    )
    # Restrict search interval
    if phi1m > phi1
        sigma_min = 1.0
        sigma_max = min(barrier.sigma_max, barrier.mu_max / mu)
    else
        sigma_min = max(barrier.sigma_min, barrier.mu_min / mu)
        sigma_max = min(max(sigma_min, sigma_1m), barrier.mu_max / mu)
    end

    # Run Golden-section search (assume the quality function is unimodal)
    sigma_opt = MadNLPCore._run_golden_search!(
        solver,
        barrier,
        sigma_min,
        sigma_max,
        step_aff,
        step_cen,
        res_primal,
        res_dual,
    )
    ipm.barrier_state.n_update += 1
    return clamp(sigma_opt * mu, barrier.mu_min, barrier.mu_max)
end

function MadNLPCore.update_barrier!(
    barrier::MadNLPCore.AbstractAdaptiveUpdate{T},
    solver::RelaxationSolver{T},
    sc::T,
) where {T}
    ipm = solver.ipm
    if !solver.opts.use_specialized_barrier_update
        return MadNLPCore.update_barrier!(barrier, ipm, sc)
    end
    state = ipm.barrier_state
    is_barrier_updated = false
    progress = MadNLPCore._check_progress(barrier, solver)
    # Update state of barrier algorithm
    if !state.free_mode
        if progress
            MadCore.@trace(solver.logger, "Moving adaptive barrier back to free mode.")
            state.free_mode = true
        else
            MadNLPCore._update_monotone!(barrier, ipm, sc)
        end
    else
        if !progress
            MadCore.@trace(solver.logger, "Moving adaptive barrier to monotone mode.")
            state.free_mode = false
            state.kkt_ref = max(ipm.inf_pr, ipm.inf_du, ipm.inf_compl, solver.inf_pr_cc)
            # Reset barrier parameter using current average complementarity
            ipm.mu = MadNLPCore.get_fixed_mu(solver, barrier)
            is_barrier_updated = true
        else
            MadCore.@trace(solver.logger, "Keeping adaptive barrier in free mode.")
        end
    end
    if state.free_mode
        ipm.mu = MadNLPCore.get_adaptive_mu(solver, barrier)
        is_barrier_updated = true
    end
    # Update tau and reset filter is barrier has been updated
    if is_barrier_updated
        ipm.tau = MadCore.get_tau(ipm.mu, ipm.opt.tau_min)
        empty!(ipm.filter)
        push!(ipm.filter, (ipm.theta_max, -Inf))
    end
    return
end
