
function get_eta_heuristic(solver::RelaxationSolver)
    if solver.ipm.mu ≤ solver.opts.mu_thresh
        return solver.opts.eta_factor*solver.ipm.mu/(
            1+max(maximum(MadCore.full(solver.ipm.zu)), maximum(MadCore.full(solver.ipm.zl)))
        )
    else
        return 0.0
    end
end

function MadCore.set_aug_diagonal!(
    kkt::MadCore.AbstractKKTSystem{T},
    solver::RelaxationSolver{T,VT},
    eta::T,
) where {T,VT}
    ipm = solver.ipm
    n = length(ipm.x_ur)
    ncc = get_ncc(ipm.nlp.mpcc)

    fill!(kkt.reg, ipm.opt.default_primal_regularization)
    fill!(kkt.du_diag, -ipm.opt.default_dual_regularization)
    kkt.l_diag .= ipm.xl_r .- ipm.x_lr   # (Xˡ - X)
    kkt.u_diag .= ipm.x_ur .- ipm.xu_r   # (X - Xᵘ)
    copyto!(kkt.l_lower, ipm.zl_r)
    copyto!(kkt.u_lower, ipm.zu_r)

    # Regularize with 𝜂 using vicente-wright
    if solver.opts.kkt_regularization == :vicente_wright
        MadCore.@debug(
            solver.logger,
            "Applying regularization to complementarity slacks eta = $(eta)"
        )
        kkt.u_diag[(n-ncc+1):n] .= @views min.(kkt.u_diag[(n-ncc+1):n], -eta)
        kkt.u_lower[(n-ncc+1):n] .= @views max.(kkt.u_lower[(n-ncc+1):n], eta)
        # Lower bounds
        kkt.l_diag[solver.ind_cc1_lb] .= @views min.(kkt.l_diag[solver.ind_cc1_lb], -eta)
        kkt.l_lower[solver.ind_cc1_lb] .= @views max.(kkt.l_lower[solver.ind_cc1_lb], eta)
        kkt.l_diag[solver.ind_cc2_lb] .= @views min.(kkt.l_diag[solver.ind_cc2_lb], -eta)
        kkt.l_lower[solver.ind_cc2_lb] .= @views max.(kkt.l_lower[solver.ind_cc2_lb], eta)
    end

    if solver.opts.kkt_regularization == :vicente_wright_sum
        MadCore.@debug(
            solver.logger,
            "Applying regularization to complementarity slacks eta = $(eta)"
        )
        kkt.u_diag[(n-ncc+1):n] .-= @views eta .* kkt.u_lower[(n-ncc+1):n]

        # Lower bounds
        kkt.l_diag[solver.ind_cc1_lb] .-= @views eta .* kkt.l_lower[solver.ind_cc1_lb]
        kkt.l_diag[solver.ind_cc2_lb] .-= @views eta .* kkt.l_lower[solver.ind_cc2_lb]
    end

    MadCore.set_aug_diagonal!(kkt)
    return
end

function MadCore.set_aug_diagonal!(
    kkt::MadCore.ScaledSparseKKTSystem{T},
    solver::RelaxationSolver{T,VT},
    eta::T,
) where {T,VT}
    ipm = solver.ipm
    n = length(ipm.x_ur)
    ncc = get_ncc(ipm.nlp.mpcc)

    fill!(kkt.reg, ipm.opt.default_primal_regularization)
    fill!(kkt.du_diag, -ipm.opt.default_dual_regularization)
    # Ensure l_diag and u_diag have only non negative entries
    kkt.l_diag .= ipm.x_lr .- ipm.xl_r   # (X - Xˡ)
    kkt.u_diag .= ipm.xu_r .- ipm.x_ur   # (Xᵘ - X)
    copyto!(kkt.l_lower, ipm.zl_r)
    copyto!(kkt.u_lower, ipm.zu_r)

    if solver.opts.kkt_regularization == :vicente_wright
        MadCore.@debug(
            solver.logger,
            "Applying regularization to complementarity slacks eta = $(eta)"
        )
        kkt.u_diag[(n-ncc+1):n] .= @views max.(kkt.u_diag[(n-ncc+1):n], eta)
        kkt.u_lower[(n-ncc+1):n] .= @views max.(kkt.u_lower[(n-ncc+1):n], eta)
    end

    return MadCore.set_aug_diagonal!(kkt)
end

function solve_homotopy!(
    nlp::ST,
    solver::RelaxationSolver;
    kwargs...,
) where {ST<:AbstractMPCCRelaxation}
    return solve_homotopy!(nlp, solver, CCOptExecutionStats(solver); kwargs...)
end

function solve_homotopy!(solver::RelaxationSolver; kwargs...)
    return solve_homotopy!(solver.rnlp, solver; kwargs...)
end

function solve_homotopy!(
    nlp::ST,
    solver::RelaxationSolver,
    stats::CCOptExecutionStats;
    x = nothing,
    y = nothing,
    zl = nothing,
    zu = nothing,
    kwargs...,
) where {ST<:AbstractMPCCRelaxation}
    ipm = solver.ipm
    MadCore._reset_regions!(ipm.cnt)
    ipm.cnt.start_time = MadCore._now()
    solver.cnt.start_time = ipm.cnt.start_time
    if x != nothing
        MadCore.full(ipm.x)[1:get_nvar(nlp)] .= x
    end
    if y != nothing
        ipm.y[1:get_ncon(nlp)] .= y
    end
    if zl != nothing
        MadCore.full(ipm.zl)[1:get_nvar(nlp)] .= zl
    end
    if zu != nothing
        MadCore.full(ipm.zu)[1:get_nvar(nlp)] .= zu
    end

    if !isempty(kwargs)
        MadCore.@warn(ipm.logger, "The options set during resolve may not have an effect")
        MadCore.set_options!(ipm.opt, kwargs)
    end

    try
        # TODO(@anton) Probably should specialize `initialize!` as order of initalizing things is important.
        if ipm.status == MadCore.INITIAL
            MadCore.@notice(
                solver.logger,
                "This is $(MadCore.introduce()), using CCOpt extension, running with $(MadCore.introduce(ipm.kkt.linear_solver))\n"
            )
            MadCore.print_init(ipm)
            # Also reset sigma
            ipm.status = MadCore.initialize!(solver)
            init_sigma!(solver.opts.relaxation_update, solver.rnlp, solver)
            solver.inf_pr_cc = CCOpt.get_inf_pr_cc(solver)
        else # resolving the problem
            # Also reset sigma
            init_sigma!(solver.opts.relaxation_update, solver.rnlp, solver)
            ipm.status = MadNLPCore.reinitialize!(ipm)
            solver.inf_pr_cc = CCOpt.get_inf_pr_cc(solver)
        end
        # possibly fix complementarity variable upper bounds:
        if solver.opts.respect_comp_bounds
            MadCore.variable(ipm.xl)[solver.ind_cc1] .= get_lvar(solver.mpcc)[solver.ind_cc1]
            MadCore.variable(ipm.xl)[solver.ind_cc2] .= get_lvar(solver.mpcc)[solver.ind_cc2]
        end

        while ipm.status >= MadCore.REGULAR
            ipm.status == MadCore.REGULAR && (ipm.status = CCOpt.homotopy!(solver))
            ipm.status == MadCore.RESTORE && (ipm.status = MadNLPCore.restore!(ipm))
            ipm.status == MadCore.ROBUST && (ipm.status = MadNLPCore.robust!(ipm))
        end
        MadCore.unpack_x!(solver.x, ipm.cb, MadCore.variable(ipm.x))
    catch e
        if e isa MadCore.InvalidNumberException
            if e.callback == :obj
                ipm.status=MadCore.INVALID_NUMBER_OBJECTIVE
            elseif e.callback == :grad
                ipm.status=MadCore.INVALID_NUMBER_GRADIENT
            elseif e.callback == :cons
                ipm.status=MadCore.INVALID_NUMBER_CONSTRAINTS
            elseif e.callback == :jac
                ipm.status=MadCore.INVALID_NUMBER_JACOBIAN
            elseif e.callback == :hess
                ipm.status=MadCore.INVALID_NUMBER_HESSIAN_LAGRANGIAN
            else
                ipm.status=MadCore.INVALID_NUMBER_DETECTED
            end
        elseif e isa MadCore.NotEnoughDegreesOfFreedomException
            ipm.status=MadCore.NOT_ENOUGH_DEGREES_OF_FREEDOM
        elseif e isa MadCore.LinearSolverException
            ipm.status=MadCore.ERROR_IN_STEP_COMPUTATION;
            ipm.opt.rethrow_error && rethrow(e)
        elseif e isa Base.InterruptException
            ipm.status=MadCore.USER_REQUESTED_STOP
            ipm.opt.rethrow_error && rethrow(e)
        else
            ipm.status=MadCore.INTERNAL_ERROR
            ipm.opt.rethrow_error && rethrow(e)
        end
    finally
        MadCore.timer_flush!(ipm.cnt.timer, ipm.cnt)
        log_iter(solver.iterate_logger, solver)
        update!(stats, solver)
        ipm.cnt.total_time = MadCore._now() - ipm.cnt.start_time
        if !(ipm.status < MadCore.SOLVE_SUCCEEDED)
            MadCore.print_summary(solver)
        end

        ipm.opt.disable_garbage_collector && (
            GC.enable(true);
            MadCore.@warn(ipm.logger, "Julia garbage collector is turned back on")
        )
        Base.finalize(ipm.logger)
        Base.finalize(solver.logger)
        finalize(solver.iterate_logger)
    end

    return stats
end

function initialize_comps!(solver::RelaxationSolver{T}) where {T}
    ipm = solver.ipm
    mpcc = solver.mpcc
    nlp = ipm.nlp
    opts = solver.opts

    if opts.center_complementarities
        # TODO(@anton): There are a lot of options here, for now lets assume proportional.
        #               The correct way is probably to do this at the first iterate or call
        #               update_mu! and update_sigma!, in initialize! (though this is maybe
        #               difficult due to the circular dependency of it all (particularly
        #               in the case of the quality function.

        # We initialize here by moving the initial values of the two complementarities and
        # the initial slack to be on the x1=x2 line and a factor (centering_factor) away
        # from the inequality constraint.
        x_vec = MadCore.variable(ipm.x)
        s_vec = MadCore.slack(ipm.x)
        sigma_0 = ipm.opt.barrier.mu_init
        ind_cc1 = solver.ind_cc1
        ind_cc2 = solver.ind_cc2
        ncc = get_ncc(mpcc)
        x_vec[ind_cc1] .=
            opts.centering_factor*sqrt(sigma_0) .+ get_lvar(mpcc)[get_ind_cc1(mpcc)]
        x_vec[ind_cc2] .=
            opts.centering_factor*sqrt(sigma_0) .+ get_lvar(mpcc)[get_ind_cc2(mpcc)]
        s_vec[(end-ncc+1):end] .= -sqrt(2*(1-opts.centering_factor*sigma_0))
    end
end

function MadCore.initialize!(solver::RelaxationSolver{T}) where {T}
    ipm = solver.ipm
    nlp = ipm.nlp
    opt = ipm.opt

    # Initializing variables
    MadCore.@trace(ipm.logger, "Initializing variables.")
    MadCore.initialize!(
        ipm.cb,
        ipm.x,
        ipm.xl,
        ipm.xu,
        ipm.y,
        ipm.rhs,
        ipm.ind_ineq;
        tol = opt.bound_relax_factor,
        bound_push = opt.bound_push,
        bound_fac = opt.bound_fac,
    )

    # Do custom initialization of the complementarity variables
    initialize_comps!(solver)

    fill!(ipm.jacl, zero(T))
    fill!(ipm.zl_r, T(opt.bound_mult_init_val))
    fill!(ipm.zu_r, T(opt.bound_mult_init_val))

    # Initializing scaling factors
    if opt.nlp_scaling
        MadCore.set_scaling!(
            ipm.cb,
            ipm.x,
            ipm.xl,
            ipm.xu,
            ipm.y,
            ipm.rhs,
            ipm.ind_ineq,
            opt.nlp_scaling_max_gradient,
        )
    end

    # Initializing KKT system
    MadCore.initialize!(ipm.kkt)

    # Initializing jacobian and gradient
    MadCore.eval_jac_wrapper!(ipm, ipm.kkt, ipm.x)
    MadCore.eval_grad_f_wrapper!(ipm, ipm.f, ipm.x)

    MadCore.@trace(ipm.logger, "Initializing constraint duals.")
    if !ipm.opt.dual_initialized
        MadNLPCore.initialize_dual(ipm, opt.dual_initialization_method)
    end

    # Initializing
    ipm.obj_val = MadCore.eval_f_wrapper(ipm, ipm.x)
    MadCore.eval_cons_wrapper!(ipm, ipm.c, ipm.x)
    MadCore.eval_lag_hess_wrapper!(ipm, ipm.kkt, ipm.x, ipm.y)

    theta = MadNLPCore.get_theta(ipm.c)
    ipm.theta_max = 1e4*max(1, theta)
    ipm.theta_min = 1e-4*max(1, theta)

    mu_init = ipm.opt.barrier.mu_init
    ipm.mu = mu_init
    ipm.tau = max(ipm.opt.tau_min, 1-mu_init)
    push!(ipm.filter, (ipm.theta_max, -Inf))

    return MadCore.REGULAR
end

function homotopy!(solver::RelaxationSolver{T,VT}) where {T,VT}
    opts = solver.opts
    ipm = solver.ipm
    mpcc = solver.mpcc
    while true
        if (ipm.cnt.k!=0 && !ipm.opt.jacobian_constant)
            MadCore.eval_jac_wrapper!(ipm, ipm.kkt, ipm.x)
        end
        # Set σ to zero for constraint infeasibility calculations
        MadCore.jtprod!(ipm.jacl, ipm.kkt, ipm.y)
        sd = MadCore.get_sd(ipm.y, ipm.zl_r, ipm.zu_r, T(ipm.opt.s_max))
        sc = MadCore.get_sc(ipm.zl_r, ipm.zu_r, T(ipm.opt.s_max))
        solver.inf_pr_cc = CCOpt.get_inf_pr_cc(solver)
        ipm.inf_pr =
            max(MadCore.get_inf_pr(@view(ipm.c[1:get_ncon(mpcc)])), solver.inf_pr_cc)
        ipm.inf_du = MadCore.get_inf_du(
            MadCore.full(ipm.f),
            MadCore.full(ipm.zl),
            MadCore.full(ipm.zu),
            ipm.jacl,
            sd,
        )
        ipm.inf_compl = MadCore.get_inf_compl(
            ipm.x_lr,
            ipm.xl_r,
            ipm.zl_r,
            ipm.xu_r,
            ipm.x_ur,
            ipm.zu_r,
            zero(T),
            sc,
        )
        estimate_mpec_multipliers(solver)

        MadCore.print_iter(solver)
        # evaluate termination criteria
        MadCore.@trace(ipm.logger, "Evaluating termination criteria.")
        if !(MadNLPCore.get_intermediate_callback(ipm)(ipm, MadCore.UserCallbackRegular())::Bool)
            return MadCore.USER_REQUESTED_STOP
        end

        max(ipm.inf_pr, ipm.inf_du, ipm.inf_compl) <= ipm.opt.tol &&
            return MadCore.SOLVE_SUCCEEDED
        max(ipm.inf_pr, ipm.inf_du, ipm.inf_compl) <= ipm.opt.acceptable_tol ?
        (
            ipm.cnt.acceptable_cnt < ipm.opt.acceptable_iter ? ipm.cnt.acceptable_cnt+=1 :
            return MadCore.SOLVED_TO_ACCEPTABLE_LEVEL
        ) : (ipm.cnt.acceptable_cnt = 0)
        max(ipm.inf_pr, ipm.inf_du, ipm.inf_compl) >= ipm.opt.diverging_iterates_tol &&
            return MadCore.DIVERGING_ITERATES
        ipm.cnt.k>=ipm.opt.max_iter && return MadCore.MAXIMUM_ITERATIONS_EXCEEDED
        MadCore._now()-ipm.cnt.start_time>=ipm.opt.max_wall_time &&
            return MadCore.MAXIMUM_WALLTIME_EXCEEDED

        # Now go back to using relaxed inf_pr
        ipm.inf_pr = MadCore.get_inf_pr(ipm.c)
        MadCore.@trace(solver.logger, "Get eta.")
        eta_k = get_eta_heuristic(solver)

        # Evaluate the hessian of the lagrangian
        MadCore.@trace(ipm.logger, "Evaluating nabla L.")
        if (ipm.cnt.k!=0)
            MadCore.eval_lag_hess_wrapper!(ipm, ipm.kkt, ipm.x, ipm.y)
        end
        MadCore.set_aug_diagonal!(ipm.kkt, solver, eta_k)

        # update the homotopy parameter
        # TODO(@anton) this should be done in a specific order depending on
        #              the types of ipm.opt.barrier, solver.opts.relaxation_update,
        #              and solver.endgame_strategy

        # First update mu.
        MadCore.@trace(ipm.logger, "Updating the barrier parameter.")
        mu_old = ipm.mu
        MadNLPCore.update_barrier!(ipm.opt.barrier, solver, sc)
        mu_updated = ipm.mu != mu_old
        MadCore.@debug(
            solver.logger,
            "Updated the barrier parameter from mu=$(mu_old) to mu=$(ipm.mu)"
        )

        # Next update tau
        MadCore.@trace(solver.logger, "Updating the relaxation parameter.")
        MadCore.set_aug_rhs!(ipm, ipm.kkt, ipm.c, ipm.mu)
        update_sigma!(solver.opts.relaxation_update, solver.rnlp, solver)

        # Then do endgame strategy.
        kkt_error = max(ipm.inf_pr, ipm.inf_du, ipm.inf_compl, solver.inf_pr_cc)
        if kkt_error <= solver.opts.endgame_threshold
            MadCore.@trace(solver.logger, "In endgame, using requested endgame strategy.")
            do_endgame!(solver, solver.rnlp, solver.opts.endgame_strategy)
        end
        log_iter(solver.iterate_logger, solver)

        if mu_updated && solver.opts.reset_slacks_on_update
            ind_cc1 = solver.ind_cc1
            ind_cc2 = solver.ind_cc2
            ncc = get_ncc(mpcc)
            @views begin
                x1 = MadCore.variable(solver.ipm.x)[ind_cc1]
                x2 = MadCore.variable(solver.ipm.x)[ind_cc2]
                MadCore.slack(solver.ipm.x)[(end-ncc+1):end] .=
                    min.(.-(x1 .* x2 .- get_relaxation(solver.rnlp)), -ipm.mu)
            end
        end
        MadCore.@trace(ipm.logger, "Calculating the newton step.")
        # TODO(@anton) update ipm.x ipm.zl, ipm.zu
        MadCore.set_aug_diagonal!(ipm.kkt, solver, eta_k)
        MadCore.set_aug_rhs!(ipm, ipm.kkt, ipm.c, ipm.mu)
        MadCore.dual_inf_perturbation!(
            MadCore.primal(ipm.p),
            ipm.ind_llb,
            ipm.ind_uub,
            ipm.mu,
            ipm.opt.kappa_d,
        )
        MadNLPCore.inertia_correction!(ipm.inertia_corrector, solver) || return MadCore.ROBUST

        MadCore.@trace(ipm.logger, "Backtracking line search initiated.")
        status = MadNLPCore.filter_line_search!(ipm)
        if status != MadCore.LINESEARCH_SUCCEEDED
            return status
        end

        MadCore.@trace(ipm.logger, "Updating primal-dual variables.")
        copyto!(MadCore.full(ipm.x), MadCore.full(ipm.x_trial))
        copyto!(ipm.c, ipm.c_trial)
        ipm.obj_val = ipm.obj_val_trial
        MadCore.adjust_boundary!(ipm.x_lr, ipm.xl_r, ipm.x_ur, ipm.xu_r, ipm.mu)

        LinearAlgebra.axpy!(ipm.alpha, MadCore.dual(ipm.d), ipm.y)

        ipm.zl_r .+= ipm.alpha_z .* MadCore.dual_lb(ipm.d)
        ipm.zu_r .+= ipm.alpha_z .* MadCore.dual_ub(ipm.d)
        MadCore.reset_bound_dual!(
            MadCore.primal(ipm.zl),
            MadCore.primal(ipm.x),
            MadCore.primal(ipm.xl),
            ipm.mu,
            ipm.opt.kappa_sigma,
        )
        MadCore.reset_bound_dual!(
            MadCore.primal(ipm.zu),
            MadCore.primal(ipm.xu),
            MadCore.primal(ipm.x),
            ipm.mu,
            ipm.opt.kappa_sigma,
        )

        MadCore.eval_grad_f_wrapper!(ipm, ipm.f, ipm.x)

        ipm.cnt.k+=1
        MadCore.@trace(ipm.logger, "Proceeding to the next interior point iteration.")
    end
end

function update!(stats::CCOptExecutionStats, solver::RelaxationSolver{T,VT}) where {T,VT}
    ipm = solver.ipm
    n, m = NLPModels.get_nvar(ipm.nlp), get_ncon(solver.mpcc)
    ncc = get_ncc(solver.mpcc)

    stats.status = solver.ipm.status
    MadCore.unpack_x!(stats.solution, ipm.cb, MadCore.variable(ipm.x))
    MadCore.unpack_y!(stats.multipliers, ipm.cb, ipm.y)
    MadCore.unpack_z!(stats.multipliers_L, ipm.cb, MadCore.variable(ipm.zl))
    MadCore.unpack_z!(stats.multipliers_U, ipm.cb, MadCore.variable(ipm.zu))

    MadCore.update_z!(
        ipm.cb,
        stats.solution,
        stats.multipliers,
        stats.multipliers_L,
        stats.multipliers_U,
        ipm.jacl,
    )

    ind_cc1 = get_ind_cc1(solver.mpcc)
    ind_cc2 = get_ind_cc2(solver.mpcc)
    for ii in 1:ncc
        icc1 = ind_cc1[ii]
        icc2 = ind_cc2[ii]
        y_cc = stats.multipliers[end-ncc+ii]

        stats.multipliers_x1[ii] =
            stats.multipliers_L[icc1] -
            y_cc * (stats.solution[icc2] - get_lvar(solver.mpcc)[icc2])
        stats.multipliers_x2[ii] =
            stats.multipliers_L[icc2] -
            y_cc * (stats.solution[icc1] - get_lvar(solver.mpcc)[icc1])
    end
    stats.objective = MadCore.unpack_obj(ipm.cb, ipm.obj_val)
    MadCore.unpack_cons!(stats.constraints, ipm.cb, ipm.c)
    stats.constraints .+= ipm.rhs
    @views stats.constraints[ipm.ind_ineq] .+= MadCore.slack(ipm.x)
    # Cut out scholtes constraints now we don't need them to calculate multipliers
    resize!(stats.multipliers, m)
    resize!(stats.constraints, m)
    stats.dual_feas = ipm.inf_du
    stats.primal_feas = ipm.inf_pr
    stats.iter = ipm.cnt.k
    stats.inf_pr_cc = solver.inf_pr_cc
    solver.cnt.solve_time = MadCore._now() - solver.cnt.start_time
    solver.cnt.total_time = solver.cnt.solve_time + solver.cnt.init_time
    solver.cnt.solver_time =
        solver.cnt.total_time - solver.cnt.init_time - ipm.cnt.linear_solver_time -
        ipm.cnt.eval_function_time
    return stats
end

function MadCore.print_summary(solver::RelaxationSolver)
    # TODO inquire this from nlpmodel wrapper
    ipm = solver.ipm
    obj_scale = ipm.cb.obj_scale[]
    cnt_ipm = ipm.cnt
    cnt = solver.cnt
    MadCore.@notice(ipm.logger, "")
    MadCore.@notice(ipm.logger, "Number of Iterations....: $(cnt_ipm.k)\n")
    MadCore.@notice(
        ipm.logger,
        "                                   (scaled)                 (unscaled)"
    )
    MadCore.@notice(
        ipm.logger,
        @sprintf(
            "Objective...............:  % 1.16e   % 1.16e",
            ipm.obj_val,
            ipm.obj_val/obj_scale
        )
    )
    MadCore.@notice(
        ipm.logger,
        @sprintf(
            "Dual infeasibility......:   %1.16e    %1.16e",
            ipm.inf_du,
            ipm.inf_du/obj_scale
        )
    )
    MadCore.@notice(
        ipm.logger,
        @sprintf(
            "Constraint violation....:   %1.16e    %1.16e",
            norm(ipm.c, Inf),
            ipm.inf_pr
        )
    )
    MadCore.@notice(
        ipm.logger,
        @sprintf(
            "Complementarity.........:   %1.16e    %1.16e",
            ipm.inf_compl*obj_scale,
            ipm.inf_compl
        )
    )
    MadCore.@notice(
        ipm.logger,
        @sprintf(
            "Primal Complementarity..:   %1.16e    %1.16e",
            solver.inf_pr_cc,
            solver.inf_pr_cc
        )
    )
    MadCore.@notice(
        ipm.logger,
        @sprintf(
            "Overall NLP error.......:   %1.16e    %1.16e\n",
            max(ipm.inf_du*obj_scale, norm(ipm.c, Inf), ipm.inf_compl, solver.inf_pr_cc),
            max(ipm.inf_du, ipm.inf_pr, ipm.inf_compl, solver.inf_pr_cc)
        )
    )

    MadCore.@notice(
        ipm.logger,
        "Number of objective function evaluations              = $(cnt_ipm.obj_cnt)"
    )
    MadCore.@notice(
        ipm.logger,
        "Number of objective gradient evaluations              = $(cnt_ipm.obj_grad_cnt)"
    )
    MadCore.@notice(
        ipm.logger,
        "Number of constraint evaluations                      = $(cnt_ipm.con_cnt)"
    )
    MadCore.@notice(
        ipm.logger,
        "Number of constraint Jacobian evaluations             = $(cnt_ipm.con_jac_cnt)"
    )
    MadCore.@notice(
        ipm.logger,
        "Number of Lagrangian Hessian evaluations              = $(cnt_ipm.lag_hess_cnt)"
    )
    MadCore.@notice(
        ipm.logger,
        "Number of KKT factorizations                          = $(cnt_ipm.factorization_cnt)"
    )
    MadCore.@notice(
        ipm.logger,
        "Number of KKT backsolves                              = $(cnt_ipm.backsolve_cnt)\n"
    )
    MadCore.@notice(
        ipm.logger,
        "Total wall secs in initialization                     = $(MadCore.format_time(cnt.init_time))"
    )
    MadCore.@notice(
        ipm.logger,
        "Total wall secs in linear solver                      = $(MadCore.format_time(cnt_ipm.linear_solver_time))"
    )
    MadCore.@notice(
        ipm.logger,
        "Total wall secs in NLP function evaluations           = $(MadCore.format_time(cnt_ipm.eval_function_time))"
    )
    MadCore.@notice(
        ipm.logger,
        "Total wall secs in solver (w/o init./fun./lin. alg.)  = $(MadCore.format_time(cnt.total_time - cnt.init_time - cnt_ipm.linear_solver_time - cnt_ipm.eval_function_time))"
    )
    MadCore.@notice(
        ipm.logger,
        "Total wall secs                                       = $(MadCore.format_time(cnt.total_time))\n"
    )
end
