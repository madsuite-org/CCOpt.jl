# MadNLP stores c = scale * (product - sigma) - slack on the last ncc rows.
function set_solver_relaxation!(rnlp, solver, sigma)
    ipm = solver.ipm
    old_sigma = get_relaxation(rnlp)
    rows = (length(ipm.c)-length(old_sigma)+1):length(ipm.c)
    @views ipm.c[rows] .+= ipm.cb.con_scale[rows] .* (old_sigma .- sigma)
    set_relaxation(rnlp, sigma)
    return nothing
end

function update_sigma!(
    relax::Union{ProportionalRelaxationUpdate{T},RolloffRelaxationUpdate{T}},
    rnlp::AbstractMPCCRelaxation{T},
    solver::RelaxationSolver{T},
) where {T}
    sigma = sigma_from_mu(relax, solver.ipm.mu)
    if relax.monotone
        sigma = min(get_relaxation(rnlp)[1], sigma)
    end
    # The barrier update decides whether to reset the filter.
    set_solver_relaxation!(rnlp, solver, sigma)
    return nothing
end

function get_sigma(
    sigma,
    sigma_min,
    sigma_linear_decrease_factor,
    sigma_superlinear_decrease_power,
    tol,
)
    a = min(99.0 * sigma_min / tol, 0.01)
    return max(
        sigma_min,
        a * tol,
        min(sigma_linear_decrease_factor*sigma, sigma^sigma_superlinear_decrease_power),
    )
end

function get_accuracy(relax::ScheduledRelaxationUpdate{T}, sigma::T) where {T}
    if sigma >= relax.accuracy_shoulder
        return relax.base_accuracy
    else
        return sigma*(relax.base_accuracy/relax.accuracy_shoulder)
    end
end

function update_sigma!(
    relax::ScheduledRelaxationUpdate{T},
    rnlp::AbstractMPCCRelaxation{T},
    solver::RelaxationSolver{T},
) where {T}
    ipm = solver.ipm
    rnlp = ipm.nlp
    ncc = get_ncc(solver.mpcc)
    sc = MadCore.get_sc(ipm.zl_r, ipm.zu_r, T(ipm.opt.s_max))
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
    sigma = get_relaxation(rnlp)[1]
    accuracy = get_accuracy(relax, sigma)
    while (sigma > max(relax.sigma_min, ipm.opt.tol/10)) &&
        (max(inf_pr, ipm.inf_du, inf_compl_mu) <= accuracy)
        sigma_new = get_sigma(
            sigma,
            relax.sigma_min,
            relax.sigma_linear_decrease_factor,
            relax.sigma_superlinear_decrease_power,
            ipm.opt.tol,
        )
        set_solver_relaxation!(rnlp, solver, sigma_new)
        sigma = sigma_new
        accuracy = get_accuracy(relax, sigma)
        ipm.mu = accuracy # This is a hack but seems to work?
        inf_relaxed_cc = norm(@view(ipm.c[(end-ncc+1):end]), Inf)
        inf_pr = max(inf_pr, inf_relaxed_cc)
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
        empty!(ipm.filter)
        push!(ipm.filter, (ipm.theta_max, -Inf))
    end
    return
end

function update_sigma!(
    relax::LOQORelaxationUpdate{T},
    rnlp::AbstractMPCCRelaxation{T},
    solver::RelaxationSolver{T},
) where {T}
    ipm = solver.ipm
    mpcc = solver.mpcc
    ncc = get_ncc(mpcc)
    # Calculate mean primal complementarity
    cc_pr = @views dot(
        MadCore.variable(ipm.x)[solver.ind_cc1] - MadCore.variable(ipm.xl)[solver.ind_cc1],
        MadCore.variable(ipm.x)[solver.ind_cc2] - MadCore.variable(ipm.xl)[solver.ind_cc2],
    )
    mean_cc = cc_pr/ncc
    # Calculate minimum primal complementarity
    min_cc_pr = @views mapreduce(
        (x1, xl1, x2, x2l) -> (x1-xl1)*(x2-x2l),
        min,
        MadCore.variable(ipm.x)[solver.ind_cc1],
        MadCore.variable(ipm.xl)[solver.ind_cc1],
        MadCore.variable(ipm.x)[solver.ind_cc2],
        MadCore.variable(ipm.xl)[solver.ind_cc2],
        init = T(Inf),
    )
    # Calculate the factor to multiply the mean complementarity by.
    xi = min_cc_pr/mean_cc
    gamma_sigma = max(relax.gamma_min, relax.gamma*min((1-relax.r)*((1-xi)/xi), 2)^3)
    # TODO(@anton) in principle we would like to not reduce this too much depending on how close we are to the KKT conds
    sigma = max(gamma_sigma*mean_cc, relax.sigma_min, relax.mu_factor*ipm.mu)
    set_solver_relaxation!(rnlp, solver, sigma)
    # Throw out the filter as the barrier problem has changed
    empty!(ipm.filter)
    push!(ipm.filter, (ipm.theta_max, -Inf))
    return nothing
end

function kkt_residual_norm(
    rnlp::ScholtesRelaxation{T},
    solver::RelaxationSolver{T},
    δ1,
    δ2,
    σ,
) where {T}
    ipm = solver.ipm
    mpcc = solver.mpcc
    ncon = get_ncon(solver.mpcc)
    ncc = get_ncc(solver.mpcc)
    ind_cc1 = solver.ind_cc1
    ind_cc2 = solver.ind_cc2
    # Reset bounds:
    # NOTE(@anton): HERE BE DRAGONS! Due to using the original lvars we need to use two different
    #               index sets, due to fixed variable treatment
    MadCore.variable(ipm.xl)[ind_cc1] .= @view(get_lvar(mpcc)[get_ind_cc1(mpcc)]) .- δ1
    MadCore.variable(ipm.xl)[ind_cc2] .= @view(get_lvar(mpcc)[get_ind_cc2(mpcc)]) .- δ2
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
    c = ipm.c

    px .= .-f .+ zl .- zu .- ipm.jacl
    py .= .-c
    # `c` holds x₁x₂ - σ in the Scholtes rows: evaluate them at the trial relaxation instead.
    rows = (length(py)-ncc+1):length(py)
    @views py[rows] .-= ipm.cb.con_scale[rows] .* (rnlp.σ .- σ)
    pzl .= (ipm.xl_r .- ipm.x_lr) .* ipm.zl_r
    pzu .= (ipm.xu_r .- ipm.x_ur) .* ipm.zu_r

    return norm(MadCore.full(ipm.p), Inf)
end

function set_pair_relaxation!(rnlp::ScholtesRelaxation, ipm, i, sigma)
    row = length(ipm.c) - length(rnlp.σ) + i
    ipm.c[row] += ipm.cb.con_scale[row] * (rnlp.σ[i] - sigma)
    rnlp.σ[i] = sigma
    return nothing
end

function update_sigma!(
    relax::TwoSidedScholtesUpdate{T},
    rnlp::ScholtesRelaxation{T},
    solver::RelaxationSolver{T},
) where {T}
    ipm = solver.ipm
    mpcc = solver.mpcc
    ncc = get_ncc(mpcc)
    ncon = get_ncon(mpcc)
    ind_cc1 = solver.ind_cc1
    ind_cc2 = solver.ind_cc2
    # TODO(@anton) This is inefficient
    r = kkt_residual_norm(rnlp, solver, rnlp.δ1opt, rnlp.δ2opt, rnlp.σopt) # kkt norm
    rl = r^(1+relax.tau)
    ru = r^(1-relax.tau)
    MadCore.variable(ipm.xl)[ind_cc1] .= @view(get_lvar(mpcc)[get_ind_cc1(mpcc)]) .- rnlp.δ1
    MadCore.variable(ipm.xl)[ind_cc2] .= @view(get_lvar(mpcc)[get_ind_cc2(mpcc)]) .- rnlp.δ2
    updated = false
    for ii in 1:ncc
        cc1 = ind_cc1[ii]
        cc2 = ind_cc2[ii]
        cc1_orig = get_ind_cc1(mpcc)[ii]
        cc2_orig = get_ind_cc2(mpcc)[ii]

        nu1 = solver.multipliers_cc1[ii]
        nu2 = solver.multipliers_cc2[ii]
        # These are the rules from
        if nu1 > ru
            rnlp.δ1[ii] = min(relax.kappa*rnlp.δ1[ii], rl)
            MadCore.variable(ipm.xl)[cc1] = get_lvar(mpcc)[cc1_orig] - rnlp.δ1[ii]
            rnlp.δ1opt[ii] = 0.0
            updated = true
        else
            rnlp.δ1opt[ii] = rnlp.δ1[ii]
        end

        if nu2 > ru
            rnlp.δ2[ii] = min(relax.kappa*rnlp.δ2[ii], rl)
            MadCore.variable(ipm.xl)[cc2] = get_lvar(mpcc)[cc2_orig] - rnlp.δ2[ii]
            rnlp.δ2opt[ii] = 0.0
            updated = true
        else
            rnlp.δ2opt[ii] = rnlp.δ2[ii]
        end

        if nu1 < -ru || nu2 < -ru
            if min(relax.kappa*rnlp.σ[ii], rl) >= relax.sigma_min
                sigma = max(min(relax.kappa*rnlp.σ[ii], rl), relax.sigma_min)
                set_pair_relaxation!(rnlp, ipm, ii, sigma)
                rnlp.σopt[ii] = 0.0
                updated = true
            end
        else
            rnlp.σopt[ii] = rnlp.σ[ii]
        end
    end
    if !updated && ipm.mu <= 1e-4 # Standard rules make no progress
        for ii in 1:ncc
            cc1 = ind_cc1[ii]
            cc2 = ind_cc2[ii]
            cc1_orig = get_ind_cc1(mpcc)[ii]
            cc2_orig = get_ind_cc2(mpcc)[ii]
            x1 = MadCore.variable(ipm.x)[cc1] - get_lvar(mpcc)[cc1_orig]
            x2 = MadCore.variable(ipm.x)[cc2] - get_lvar(mpcc)[cc2_orig]

            if x1 <= 0 # we are lower bound infeasible:
                max_decrease =
                    (
                        relax.k_ftb
                    )*(MadCore.variable(ipm.x)[cc1] - MadCore.variable(ipm.xl)[cc1])
                rnlp.δ1[ii] = max(relax.kappa*rnlp.δ1[ii], rnlp.δ1[ii]-max_decrease)
                MadCore.variable(ipm.xl)[cc1] = get_lvar(mpcc)[cc1_orig] - rnlp.δ1[ii]
                updated = true
            end
            if x2 <= 0 # we are lower bound infeasible:
                max_decrease =
                    (
                        relax.k_ftb
                    )*(MadCore.variable(ipm.x)[cc2] - MadCore.variable(ipm.xl)[cc2])
                rnlp.δ2[ii] = max(relax.kappa*rnlp.δ2[ii], rnlp.δ2[ii]-max_decrease)
                MadCore.variable(ipm.xl)[cc2] = get_lvar(mpcc)[cc2_orig] - rnlp.δ2[ii]
                updated = true
            end
            if x1 >= 0 && x2 >= 0 && x1*x2 >= solver.ipm.opt.tol
                sigma = max(relax.kappa*rnlp.σ[ii], relax.sigma_min)
                set_pair_relaxation!(rnlp, ipm, ii, sigma)
                updated = true
            end
        end
    end
    if updated
        empty!(ipm.filter)
        push!(ipm.filter, (ipm.theta_max, -Inf))
    end
end

# LOQO uses mu until the interior primal point is available.
initial_sigma(::LOQORelaxationUpdate, mu) = mu
initial_sigma(relax::AbstractFixedRelaxationUpdate, mu) = sigma_from_mu(relax, mu)
initial_sigma(relax::ScheduledRelaxationUpdate, mu) = relax.sigma_init

function initial_sigma(relax::TwoSidedScholtesUpdate, mu)
    return max(relax.sigma_mu_ratio * mu^relax.sigma_mu_exp, relax.sigma_min)
end

function init_sigma!(relax::AbstractRelaxationUpdate, rnlp, solver)
    set_solver_relaxation!(rnlp, solver, initial_sigma(relax, solver.ipm.opt.barrier.mu_init))
    return nothing
end

function init_sigma!(relax::LOQORelaxationUpdate, rnlp, solver)
    return update_sigma!(relax, rnlp, solver)
end

# TODO(@anton) this is a hack. Refactor parameter updates entirely at some point
function sigma_from_mu(
    solver::RelaxationSolver{T},
    relax::AbstractAdaptiveRelaxationUpdate{T},
    mu::T,
) where {T}
    return get_relaxation(solver.rnlp)[1] # Assume all the same for now
end

function sigma_from_mu(solver::RelaxationSolver, relax::AbstractFixedRelaxationUpdate, mu)
    return sigma_from_mu(relax, mu)
end

function sigma_from_mu(relax::ProportionalRelaxationUpdate{T}, mu::T) where {T}
    sigma_candidate = relax.sigma_mu_ratio*(mu^relax.sigma_mu_exp)
    return max(sigma_candidate, relax.sigma_min)
end

function sigma_from_mu(relax::RolloffRelaxationUpdate{T}, mu::T) where {T}
    sigma_candidate =
        relax.rolloff_max*(
            mu^relax.rolloff_slope
        )/(sqrt((mu^relax.rolloff_slope)^2) + relax.rolloff_point)
    return max(sigma_candidate, relax.sigma_min)
end
