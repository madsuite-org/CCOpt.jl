module CCOptMathOptInterface

import CCOpt
import MadNLP
import MathOptComplements
import MathOptInterface as MOI
import MPCCModels
import NLPModels
import NLPModelsJuMP
import SolverCore

const NonnegativeComplements = MathOptComplements.ComplementsWithSetType{MOI.Nonnegatives}

function __init__()
    optimizer =
        MOI.OptimizerWithAttributes(NLPModelsJuMP.Optimizer, "solver" => CCOpt.ccopt)
    setglobal!(CCOpt, :Optimizer, optimizer)
    return
end

include("model.jl")

struct MPCCFormat <: NLPModelsJuMP.AbstractFormat end

function NLPModelsJuMP.model_format(::typeof(CCOpt.ccopt))
    return MPCCFormat()
end

function NLPModelsJuMP.supports_constraint(
    ::MPCCFormat,
    model,
    ::Type{MOI.VectorOfVariables},
    ::Type{NonnegativeComplements},
)
    return true
end

function _nlp_source(src, components)
    filtered = MOI.Utilities.ModelFilter(src) do item
        return item != (MOI.VectorOfVariables, NonnegativeComplements)
    end
    # CCOpt enforces (x - lower_x) ⟂ (y - lower_y). An operand with a
    # different lower bound needs a zero-based slack to enforce x ⟂ y.
    zero_based(v) = iszero(first(MOI.Utilities.get_bounds(src, Float64, v)))
    if all(zero_based, components)
        return filtered, components, nothing
    end
    cache = MOI.Utilities.UniversalFallback(MOI.Utilities.Model{Float64}())
    to_cache = MOI.copy_to(cache, filtered)
    variables = map(components) do v
        x = to_cache[v]
        if zero_based(v)
            return x
        end
        slack, _ = MOI.add_constrained_variable(cache, MOI.GreaterThan(0.0))
        MOI.add_constraint(cache, 1.0 * slack - x, MOI.EqualTo(0.0))
        return slack
    end
    return cache, variables, to_cache
end

function NLPModelsJuMP.nlp_model(
    ::MPCCFormat,
    src::MOI.ModelLike,
    dest::NLPModelsJuMP.ModelWithLin,
    backend::NLPModelsJuMP.LinAD,
)
    indices = MOI.get(
        src,
        MOI.ListOfConstraintIndices{MOI.VectorOfVariables,NonnegativeComplements}(),
    )
    components = MOI.VariableIndex[]
    for ci in indices
        variables = MOI.get(src, MOI.ConstraintFunction(), ci).variables
        if isodd(length(variables))
            throw(
                DimensionMismatch(
                    "Complementarity constraints require pairs of variables.",
                ),
            )
        end
        n = length(variables) ÷ 2
        for j in 1:n
            push!(components, variables[j], variables[n+j])
        end
    end
    source, variables, to_cache = _nlp_source(src, components)
    inner, index_map =
        NLPModelsJuMP.nlp_model(NLPModelsJuMP.NLPFormat(), source, dest, backend)
    left = Int[index_map[variables[j]].value for j in 1:2:length(variables)]
    right = Int[index_map[variables[j]].value for j in 2:2:length(variables)]
    if !isnothing(to_cache)
        for (original, copied) in to_cache
            to_cache[original] = index_map[copied]
        end
        index_map = to_cache
    end
    for (i, ci) in enumerate(indices)
        index_map[ci] = typeof(ci)(i)
    end
    return ComplementarityModel(inner, left, right, inner.meta), index_map
end

const SOLVER_STATUSES = Dict(
    MadNLP.SOLVE_SUCCEEDED => :first_order,
    MadNLP.SOLVED_TO_ACCEPTABLE_LEVEL => :acceptable,
    MadNLP.SEARCH_DIRECTION_BECOMES_TOO_SMALL => :small_step,
    MadNLP.DIVERGING_ITERATES => :unbounded,
    MadNLP.INFEASIBLE_PROBLEM_DETECTED => :infeasible,
    MadNLP.MAXIMUM_ITERATIONS_EXCEEDED => :max_iter,
    MadNLP.MAXIMUM_WALLTIME_EXCEEDED => :max_time,
    MadNLP.USER_REQUESTED_STOP => :user,
)

function CCOpt.ccopt(
    model::ComplementarityModel;
    verbose = 1,
    print_level = MadNLP.INFO,
    kwargs...,
)
    nlp = model.inner
    level = verbose == 0 ? MadNLP.ERROR : print_level
    relax, options = Dict{Symbol,Any}(), Dict{Symbol,Any}()
    for (key, value) in kwargs
        if hasfield(CCOpt.RelaxationOptions, key)
            relax[key] = value
        else
            options[key] = value
        end
    end
    if !nlp.meta.hess_available
        get!(options, :hessian_approximation, MadNLP.CompactLBFGS)
    end
    if isempty(model.left)
        raw = MadNLP.solve!(MadNLP.MadNLPSolver(nlp; print_level = level, options...))
    else
        mpcc = MPCCModels.MPCCModel(nlp, model.left, model.right)
        solver = CCOpt.RelaxationSolver(
            mpcc;
            solver_opts = CCOpt.RelaxationOptions(; print_level = level, relax...),
            print_level = level,
            options...,
        )
        raw = CCOpt.solve_homotopy!(solver)
    end
    stats = SolverCore.GenericExecutionStats(nlp)
    status = get(SOLVER_STATUSES, raw.status, :exception)
    SolverCore.set_status!(stats, status)
    SolverCore.set_iter!(stats, raw.iter)
    SolverCore.set_time!(stats, raw.counters.total_time)
    if status != :exception
        SolverCore.set_solution!(stats, raw.solution)
        SolverCore.set_objective!(stats, raw.objective)
        primal =
            raw isa CCOpt.CCOptExecutionStats ? max(raw.primal_feas, raw.inf_pr_cc) :
            raw.primal_feas
        SolverCore.set_residuals!(stats, primal, raw.dual_feas)
        SolverCore.set_constraint_multipliers!(stats, raw.multipliers)
        if NLPModels.has_bounds(nlp)
            SolverCore.set_bounds_multipliers!(stats, raw.multipliers_L, raw.multipliers_U)
        end
    end
    SolverCore.set_solver_specific!(stats, :native_stats, raw)
    return stats
end

end
