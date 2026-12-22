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

function NLPModelsJuMP.nlp_model(
    ::MPCCFormat,
    src::MOI.ModelLike,
    dest::NLPModelsJuMP.ModelWithLin,
    backend::NLPModelsJuMP.LinAD,
)
    filtered = MOI.Utilities.ModelFilter(src) do item
        return item != (MOI.VectorOfVariables, NonnegativeComplements)
    end
    left, right = Int[], Int[]
    function add_pairs(dest, index_map)
        function operand(v)
            x = index_map[v]
            if iszero(first(MOI.Utilities.get_bounds(src, Float64, v)))
                return x.value
            end
            # MPCCModel measures complementarity from each operand's lower bound.
            slack, _ = MOI.add_constrained_variable(dest.inner, MOI.GreaterThan(0.0))
            MOI.add_constraint(dest, 1.0 * slack - x, MOI.EqualTo(0.0))
            return slack.value
        end
        indices = MOI.get(
            src,
            MOI.ListOfConstraintIndices{MOI.VectorOfVariables,NonnegativeComplements}(),
        )
        for (i, ci) in enumerate(indices)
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
                push!(left, operand(variables[j]))
                push!(right, operand(variables[n+j]))
            end
            index_map[ci] = typeof(ci)(i)
        end
        return
    end
    inner, index_map = NLPModelsJuMP.nlp_model(
        NLPModelsJuMP.NLPFormat(),
        filtered,
        dest,
        backend;
        after_copy = add_pairs,
    )
    return MPCCModels.MPCCModel(inner, left, right), index_map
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
    model::MPCCModels.MPCCModel;
    verbose = 1,
    print_level = MadNLP.INFO,
    kwargs...,
)
    nlp = model.nlp
    level = verbose == 0 ? MadNLP.ERROR : print_level
    relax, options = Dict{Symbol,Any}(), Dict{Symbol,Any}()
    for (key, value) in kwargs
        if hasfield(CCOpt.RelaxationOptions, key)
            relax[key] = value
        else
            options[key] = value
        end
    end
    if iszero(MPCCModels.get_ncc(model))
        if !NLPModels.get_hess_available(nlp)
            get!(options, :hessian_approximation, MadNLP.CompactLBFGS)
        end
        raw = MadNLP.solve!(MadNLP.MadNLPSolver(nlp; print_level = level, options...))
    else
        hessian = get(options, :hessian_approximation, MadNLP.ExactHessian)
        if !NLPModels.get_hess_available(nlp) || hessian !== MadNLP.ExactHessian
            throw(ArgumentError("The CCOpt relaxation requires an exact Hessian."))
        end
        solver = CCOpt.RelaxationSolver(
            model;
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
        # CCOpt removes the Scholtes rows from raw.multipliers. The pair multipliers
        # are available in native_stats.multipliers_x1 and native_stats.multipliers_x2.
        SolverCore.set_constraint_multipliers!(stats, raw.multipliers)
        if NLPModels.has_bounds(nlp)
            SolverCore.set_bounds_multipliers!(stats, raw.multipliers_L, raw.multipliers_U)
        end
    end
    SolverCore.set_solver_specific!(stats, :native_stats, raw)
    return stats
end

end
