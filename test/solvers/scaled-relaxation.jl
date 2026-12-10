import ADNLPModels
import CCOpt
import MPCCModels
import MadCore
import MadNLPCore
import Test

struct MissingBarrierMapping <: CCOpt.AbstractFixedRelaxationUpdate{Float64} end

Test.@testset "Fixed relaxation rule without a barrier mapping" begin
    Test.@test_throws MethodError CCOpt.initial_sigma(MissingBarrierMapping(), 0.1)
end

Test.@testset "Scaled Scholtes rows" begin
    # The first product row is scaled by 0.01, the second is unscaled.
    nlp = ADNLPModels.ADNLPModel(
        x -> sum(abs2, x),
        [1e4, 0.0, 1.0, 0.0],
        zeros(4),
        fill(Inf, 4),
    )
    mpcc = MPCCModels.MPCCModel(nlp, [1, 3], [2, 4])
    for update in (
        CCOpt.ProportionalRelaxationUpdate(sigma_mu_ratio = 1000.0),
        CCOpt.ScheduledRelaxationUpdate(sigma_init = 100.0),
    )
        solver = CCOpt.RelaxationSolver(
            mpcc;
            solver_opts = CCOpt.RelaxationOptions(relaxation_update = update),
            barrier = MadNLPCore.MonotoneUpdate(mu_init = 0.1),
            bound_push = 1e-4,
            print_level = MadCore.ERROR,
        )
        ipm = solver.ipm
        MadCore.initialize!(solver)
        CCOpt.init_sigma!(update, solver.rnlp, solver)
        Test.@test ipm.cb.con_scale ≈ [0.01, 1.0]
        fresh = similar(ipm.c)
        MadCore.eval_cons_wrapper!(ipm, fresh, ipm.x)
        Test.@test ipm.c ≈ fresh atol = 1e-12
        # Both relaxed products start strictly inside the upper bound.
        Test.@test maximum(abs, fresh) < 1e-12

        ipm.mu = 0.01
        ipm.inf_pr = ipm.inf_du = 0.0
        # Permit a single scheduled reduction. The next residual exceeds 1.
        ipm.zl_r .= ipm.mu ./ (ipm.x_lr .- ipm.xl_r)
        ipm.zu_r .= ipm.mu ./ (ipm.xu_r .- ipm.x_ur)
        CCOpt.update_sigma!(update, solver.rnlp, solver)
        Test.@test CCOpt.get_relaxation(solver.rnlp) ≈ [10.0, 10.0]
        MadCore.eval_cons_wrapper!(ipm, fresh, ipm.x)
        Test.@test ipm.c ≈ fresh
        Test.@test fresh ≈ [0.9, 90.0]
    end
end
