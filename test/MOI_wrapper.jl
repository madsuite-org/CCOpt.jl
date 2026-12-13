module TestMOI

using Test
import MathOptInterface as MOI
import SolverCore
using MathOptComplements
import NLPModelsJuMP
using CCOpt

# Add bridges defined in MathOptComplements
const _ALL_BRIDGE_TYPES = Any[
    MathOptComplements.Bridges.SpecifySetTypeBridge,
    MathOptComplements.Bridges.ComplementsVectorizeBridge,
    MathOptComplements.Bridges.SplitIntervalBridge,
    MathOptComplements.Bridges.FlipSignBridge,
    MathOptComplements.Bridges.ToZerosBridge,
    MathOptComplements.Bridges.VerticalBridge,
]

function _add_all_bridges(model::MOI.ModelLike, ::Type{T} = Float64) where {T}
    for bridge_type in _ALL_BRIDGE_TYPES
        MOI.Bridges.add_bridge(model, bridge_type{T})
    end
    return
end

function test_runtests()
    model = MOI.instantiate(CCOpt.Optimizer, with_bridge_type = Float64)
    _add_all_bridges(model)
    MOI.set(model, MOI.Silent(), true) # comment this to enable output
    config = MOI.Test.Config(
        atol = 1e-4,
        optimal_status = MOI.LOCALLY_SOLVED,
        infeasible_status = MOI.LOCALLY_INFEASIBLE,
        exclude = Any[
            MOI.ConstraintBasisStatus,
            MOI.VariableBasisStatus,
            MOI.ConstraintName,
            MOI.VariableName,
            MOI.ObjectiveBound,
            MOI.SolverVersion,
            # TODO dual not done yet
            MOI.DualObjectiveValue,
        ],
    )
    MOI.Test.runtests(
        model,
        config,
        exclude = [
            "test_basic_VectorAffineFunction_Complements", # CC RHS is mispecified
            "test_basic_VectorQuadraticFunction_Complements", # CC RHS is mispecified
            r"test_linear_DUAL_INFEASIBLE*", # diverging iterate
            "test_linear_integration_delete_variables",
            "test_linear_VectorAffineFunction_empty_row",
            "test_nonlinear_expression_hs109",
            "test_nonlinear_mixed_complementarity", # issue with MathOptComplements
            "test_nonlinear_qp_complementarity_constraint", # issue with MathOptComplements
            "test_solve_TerminationStatus_DUAL_INFEASIBLE", # diverging iterate
            r"test_solve_VariableIndex_ConstraintDual*", # symbolic exception
            r"test_conic*",
        ],
    )
    return
end

mutable struct CountingAD <: MOI.Nonlinear.AbstractAutomaticDifferentiation
    calls::Int
end

function MOI.Nonlinear.Evaluator(
    model::MOI.Nonlinear.Model,
    backend::CountingAD,
    variables::Vector{MOI.VariableIndex},
)
    backend.calls += 1
    return MOI.Nonlinear.Evaluator(model, MOI.Nonlinear.SparseReverseMode(), variables)
end

function MOI.Nonlinear.model(::CountingAD)
    return MOI.Nonlinear.ModelWithOracles(
        MOI.Nonlinear.ModelWithQuad(MOI.Nonlinear.Model()),
    )
end

function test_ad_backend()
    opt = MOI.instantiate(CCOpt.Optimizer)
    attr = MOI.AutomaticDifferentiationBackend()
    @test MOI.supports(opt, attr)
    @test MOI.get(opt, attr) === MOI.Nonlinear.SparseReverseMode()
    @test !MOI.supports(opt, MOI.NLPBlock())
    @test :sin in MOI.get(opt, MOI.ListOfSupportedNonlinearOperators())
    MOI.set(opt, MOI.Silent(), true)
    @test MOI.is_empty(opt)
    @test MOI.get(opt, MOI.ResultCount()) == 0
    for complementarity in (false, true)
        src = MOI.Utilities.UniversalFallback(MOI.Utilities.Model{Float64}())
        unused, x, y = MOI.add_variables(src, 3)
        MOI.delete(src, unused)
        f = MOI.ScalarNonlinearFunction(
            :-,
            Any[7.0, MOI.ScalarNonlinearFunction(:+, Any[_sq(x, 2.0), _sq(y, 0.0)])],
        )
        MOI.set(src, MOI.ObjectiveFunction{typeof(f)}(), f)
        MOI.set(src, MOI.ObjectiveSense(), MOI.MAX_SENSE)
        if complementarity
            for v in (x, y)
                MOI.add_constraint(src, v, MOI.GreaterThan(0.0))
            end
            set = MathOptComplements.ComplementsWithSetType{MOI.Nonnegatives}(2)
            ci = MOI.add_constraint(src, MOI.VectorOfVariables([x, y]), set)
        end
        backend = CountingAD(0)
        MOI.set(opt, attr, backend)
        @test MOI.get(opt, attr) === backend
        indices, copied = MOI.optimize!(opt, src)
        @test !copied
        if complementarity
            @test indices[ci] == typeof(ci)(1)
        end
        @test backend.calls == 1
        @test !MOI.is_empty(opt)
        @test MOI.get(opt, MOI.TerminationStatus()) == MOI.LOCALLY_SOLVED
        @test MOI.get(opt, MOI.ObjectiveValue()) ≈ 7.0 atol = 1e-6
        @test MOI.get(opt, MOI.VariablePrimal(), indices[x]) ≈ 2.0 atol = 1e-5

        MOI.set(opt, attr, MOI.Nonlinear.SparseReverseMode())
        @test MOI.get(opt, MOI.ResultCount()) == 0
        g = MOI.ScalarNonlinearFunction(:+, Any[f, 1.0])
        MOI.set(src, MOI.ObjectiveFunction{typeof(g)}(), g)
        indices, copied = MOI.optimize!(opt, src)
        @test !copied
        @test backend.calls == 1
        @test MOI.get(opt, MOI.ObjectiveValue()) ≈ 8.0 atol = 1e-6
    end
    MOI.empty!(opt)
    @test MOI.is_empty(opt)
    src = MOI.Utilities.UniversalFallback(MOI.Utilities.Model{Float64}())
    evaluator = MOI.Nonlinear.Evaluator(
        MOI.Nonlinear.Model(),
        MOI.Nonlinear.SparseReverseMode(),
        MOI.VariableIndex[],
    )
    MOI.set(src, MOI.NLPBlock(), MOI.NLPBlockData(MOI.NLPBoundsPair[], evaluator, false))
    @test_throws MOI.UnsupportedAttribute{MOI.NLPBlock} MOI.optimize!(opt, src)
    return
end

function test_vector_oracle()
    # Maximize x subject to 2x ≤ 4 using an oracle with first derivatives only.
    src = MOI.Utilities.UniversalFallback(MOI.Utilities.Model{Float64}())
    x = MOI.add_variable(src)
    oracle = MOI.VectorNonlinearOracle(;
        dimension = 1,
        l = [-Inf],
        u = [4.0],
        eval_f = (ret, x) -> (ret[1] = 2x[1]),
        jacobian_structure = [(1, 1)],
        eval_jacobian = (ret, x) -> (ret[1] = 2.0),
    )
    ci = MOI.add_constraint(src, MOI.VectorOfVariables([x]), oracle)
    MOI.set(src, MOI.ObjectiveFunction{typeof(x)}(), x)
    MOI.set(src, MOI.ObjectiveSense(), MOI.MAX_SENSE)
    opt = MOI.instantiate(CCOpt.Optimizer)
    MOI.set(opt, MOI.Silent(), true)
    @test MOI.supports_constraint(opt, MOI.VectorOfVariables, typeof(oracle))
    for complementarity in (false, true)
        if complementarity
            y = MOI.add_variable(src)
            MOI.add_constraint(src, x, MOI.GreaterThan(0.0))
            MOI.add_constraint(src, y, MOI.GreaterThan(0.0))
            MOI.set(src, MOI.VariablePrimalStart(), x, 1.0)
            set = MathOptComplements.ComplementsWithSetType{MOI.Nonnegatives}(2)
            MOI.add_constraint(src, MOI.VectorOfVariables([x, y]), set)
        end
        indices, copied = MOI.optimize!(opt, src)
        @test !copied
        @test MOI.get(opt, MOI.TerminationStatus()) == MOI.LOCALLY_SOLVED
        @test MOI.get(opt, MOI.ObjectiveValue()) ≈ 2.0 atol = 1e-6
        @test MOI.get(opt, MOI.ConstraintPrimal(), indices[ci]) ≈ [2.0] atol = 1e-6
        @test MOI.get(opt, MOI.LagrangeMultiplier(), indices[ci]) ≈ [-0.5] atol = 1e-6
        @test MOI.get(opt, MOI.ConstraintDual(), indices[ci]) ≈ [-1.0] atol = 1e-6
    end
    return
end

function test_raw_status_string()
    # 0 <= x1 _|_ x2 >= 0, minimising the distance to (1, 1): optima at (1, 0) and (0, 1).
    inner = MOI.instantiate(CCOpt.Optimizer, with_bridge_type = Float64)
    _add_all_bridges(inner)
    model = MOI.Utilities.CachingOptimizer(
        MOI.Utilities.UniversalFallback(MOI.Utilities.Model{Float64}()),
        inner,
    )
    MOI.set(model, MOI.Silent(), true)
    x = MOI.add_variables(model, 2)
    for xi in x
        MOI.add_constraint(model, xi, MOI.GreaterThan(0.0))
    end
    MOI.add_constraint(model, MOI.VectorOfVariables(x), MOI.Complements(2))
    f = MOI.ScalarQuadraticFunction(
        [MOI.ScalarQuadraticTerm(2.0, xi, xi) for xi in x],
        [MOI.ScalarAffineTerm(-2.0, xi) for xi in x],
        2.0,
    )
    MOI.set(model, MOI.ObjectiveFunction{typeof(f)}(), f)
    MOI.set(model, MOI.ObjectiveSense(), MOI.MIN_SENSE)
    MOI.optimize!(model)
    @test MOI.get(model, MOI.TerminationStatus()) ∈
          [MOI.LOCALLY_SOLVED, MOI.ALMOST_LOCALLY_SOLVED]
    status = MOI.get(model, MOI.RawStatusString())
    @test status isa String
    @test status in (SolverCore.STATUSES[:first_order], SolverCore.STATUSES[:acceptable])
    return
end

function _caching_model()
    inner = MOI.instantiate(CCOpt.Optimizer, with_bridge_type = Float64)
    _add_all_bridges(inner)
    model = MOI.Utilities.CachingOptimizer(
        MOI.Utilities.UniversalFallback(MOI.Utilities.Model{Float64}()),
        inner,
    )
    MOI.set(model, MOI.Silent(), true)
    return model
end

_sq(f, a) = MOI.ScalarNonlinearFunction(:^, Any[MOI.ScalarNonlinearFunction(:-, Any[f, a]), 2])
_quad(x) =
    MOI.ScalarQuadraticFunction([MOI.ScalarQuadraticTerm(2.0, x, x)], MOI.ScalarAffineTerm{Float64}[], 0.0)

# Separable problem with two constraints of each kind (added in interleaved order) and
# analytic duals:
#   min x₁ + x₂ + (z-3)² + (t-0)² + (w-3)² + (u-3)² + (v-2)²
#   s.t. w² ≤ 1, z ≤ 1, exp(v) ≤ e, u² ≤ 4, 2t ≥ 8, [0 ≤ x₁ ⟂ x₂ ≥ 0]
function _constrained_model(; complementarity::Bool)
    model = _caching_model()
    x1, x2, z, w, v, u, t = MOI.add_variables(model, 7)
    MOI.add_constraint(model, x1, MOI.GreaterThan(0.0))
    MOI.add_constraint(model, x2, MOI.GreaterThan(0.0))
    cons = [
        MOI.add_constraint(model, _quad(w), MOI.LessThan(1.0)) => -2.0,
        MOI.add_constraint(model, 1.0 * z, MOI.LessThan(1.0)) => -4.0,
        MOI.add_constraint(model, MOI.ScalarNonlinearFunction(:exp, Any[v]), MOI.LessThan(exp(1.0))) =>
            -2 / exp(1.0),
        MOI.add_constraint(model, _quad(u), MOI.LessThan(4.0)) => -0.5,
        MOI.add_constraint(model, 2.0 * t, MOI.GreaterThan(8.0)) => 4.0,
    ]
    if complementarity
        MOI.add_constraint(model, MOI.VectorOfVariables([x1, x2]), MOI.Complements(2))
    end
    obj = MOI.ScalarNonlinearFunction(
        :+,
        Any[x1, x2, _sq(z, 3.0), _sq(t, 0.0), _sq(w, 3.0), _sq(u, 3.0), _sq(v, 2.0)],
    )
    MOI.set(model, MOI.ObjectiveFunction{MOI.ScalarNonlinearFunction}(), obj)
    MOI.set(model, MOI.ObjectiveSense(), MOI.MIN_SENSE)
    return model, [x1, x2, z, w, v, u, t], cons
end

function test_constraint_duals()
    # NLPModelsJuMP used to give every quadratic constraint the same index, so
    # the second quadratic constraint reported the dual of the first.
    for complementarity in (true, false) # `false` exercises the fallback to MadNLP
        model, x, cons = _constrained_model(; complementarity)
        MOI.optimize!(model)
        @test MOI.get(model, MOI.TerminationStatus()) == MOI.LOCALLY_SOLVED
        @test MOI.get(model, MOI.DualStatus()) == MOI.FEASIBLE_POINT
        @test MOI.get.(model, MOI.VariablePrimal(), x) ≈ [0, 0, 1, 1, 1, 2, 4] atol = 1e-6
        for (ci, dual) in cons
            @test MOI.get(model, MOI.ConstraintDual(), ci) ≈ dual atol = 1e-6
        end
        @test MOI.get(model, MOI.SolveTimeSec()) isa Float64
    end
    return
end

function test_infeasible_dual_status()
    # 0 ≤ x₁ ⟂ x₂ ≥ 0 with x₁ + x₂ ≤ -1: locally infeasible.
    model = _caching_model()
    x = MOI.add_variables(model, 2)
    for xi in x
        MOI.add_constraint(model, xi, MOI.GreaterThan(0.0))
    end
    MOI.add_constraint(model, 1.0 * x[1] + 1.0 * x[2], MOI.LessThan(-1.0))
    MOI.add_constraint(model, MOI.VectorOfVariables(x), MOI.Complements(2))
    MOI.set(model, MOI.ObjectiveFunction{MOI.ScalarAffineFunction{Float64}}(), 1.0 * x[1])
    MOI.set(model, MOI.ObjectiveSense(), MOI.MIN_SENSE)
    MOI.optimize!(model)
    status = MOI.get(model, MOI.TerminationStatus())
    @test status == MOI.LOCALLY_INFEASIBLE
    if status == MOI.LOCALLY_INFEASIBLE
        @test MOI.get(model, MOI.DualStatus()) == MOI.UNKNOWN_RESULT_STATUS
    end
    return
end

function runtests()
    for name in names(@__MODULE__; all = true)
        if startswith("$(name)", "test_")
            @testset "$(name)" begin
                getfield(@__MODULE__, name)()
            end
        end
    end
    return
end

end  # module

TestMOI.runtests()
