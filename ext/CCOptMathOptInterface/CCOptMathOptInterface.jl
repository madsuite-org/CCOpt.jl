################################################################################
# This code is adapted from NLPModelsJuMP.
#
# Original source-code:
# https://github.com/JuliaSmoothOptimizers/NLPModelsJuMP.jl/blob/main/src/MOI_wrapper.jl
#
# Copyright (c) 2018-2019: Abel Soares Siqueira and Dominique Orban
# NLPModelsJuMP.jl is licensed under the [MPL version 2.0](https://www.mozilla.org/MPL/2.0/).
################################################################################
module CCOptMathOptInterface

using MathOptComplements
using CCOpt
using MadNLP
using MPCCModels
using NLPModelsJuMP

const MOI = MathOptComplements.MOI

function __init__()
    setglobal!(CCOpt, :Optimizer, Optimizer)
    return
end

const _CC_SETS = MathOptComplements.ComplementsWithSetType{MOI.Nonnegatives}

mutable struct Optimizer <: MOI.AbstractOptimizer
    options::Dict{String, Any}
    ad_backend::NLPModelsJuMP.LinAD
    model::MOI.ModelLike
    data::Union{Nothing, NLPModelsJuMP.NLPModelData}
    ind_cc1::Vector{Int}
    ind_cc2::Vector{Int}
    stats::Union{
        Nothing,
        CCOpt.CCOptExecutionStats{Float64, Vector{Float64}},
        MadNLP.MadNLPExecutionStats{Float64, Vector{Float64}},
    }
    silent::Bool
    function Optimizer()
        ad = NLPModelsJuMP.LinAD(MOI.Nonlinear.SparseReverseMode())
        return new(
            Dict{String, Any}(),
            ad,
            MOI.Nonlinear.model(ad),
            nothing,
            Int[],
            Int[],
            nothing,
            false,
        )
    end
end

MOI.get(::Optimizer, ::MOI.SolverName) = "CCOpt"

function MOI.is_empty(optimizer::Optimizer)
    return isnothing(optimizer.data) && MOI.is_empty(optimizer.model)
end

function MOI.empty!(optimizer::Optimizer)
    if !MOI.is_empty(optimizer.model)
        optimizer.model = MOI.Nonlinear.model(optimizer.ad_backend)
    end
    optimizer.data = nothing
    empty!(optimizer.ind_cc1)
    empty!(optimizer.ind_cc2)
    optimizer.stats = nothing
    return
end

###
### MOI.RawOptimizerAttribute
###

function MOI.set(optimizer::Optimizer, param::MOI.RawOptimizerAttribute, value)
    return optimizer.options[param.name] = value
end

function MOI.get(optimizer::Optimizer, param::MOI.RawOptimizerAttribute)
    return optimizer.options[param.name]
end

###
### MOI.Silent
###

MOI.supports(::Optimizer, ::MOI.Silent) = true

function MOI.set(optimizer::Optimizer, ::MOI.Silent, value::Bool)
    optimizer.silent = value
    return
end

MOI.get(optimizer::Optimizer, ::MOI.Silent) = optimizer.silent

###
### MOI.AbstractModelAttribute
###

function MOI.get(optimizer::Optimizer, attr::MOI.ListOfSupportedNonlinearOperators)
    return MOI.get(optimizer.model.inner, attr)
end

function MOI.supports(optimizer::Optimizer, attr::MOI.AbstractModelAttribute)
    return MOI.supports(optimizer.model, attr)
end

MOI.supports(::Optimizer, ::MOI.AutomaticDifferentiationBackend) = true

function MOI.get(optimizer::Optimizer, ::MOI.AutomaticDifferentiationBackend)
    return optimizer.ad_backend.inner
end

function MOI.set(
    optimizer::Optimizer,
    ::MOI.AutomaticDifferentiationBackend,
    backend::MOI.Nonlinear.AbstractAutomaticDifferentiation,
)
    ad = NLPModelsJuMP.LinAD(backend)
    model = MOI.Nonlinear.model(ad)
    if typeof(model) != typeof(optimizer.model)
        if !MOI.is_empty(optimizer)
            error(
                "The automatic-differentiation backend must be set before " *
                "adding model data.",
            )
        end
        optimizer.model = model
    end
    optimizer.ad_backend = ad
    return
end

###
### MOI.AbstractVariableAttribute
###

function MOI.supports(::Optimizer, ::MOI.VariablePrimalStart, ::Type{MOI.VariableIndex})
    return true
end

###
### `supports_constraint`
###

function MOI.supports_constraint(
    optimizer::Optimizer,
    F::Type{<:MOI.AbstractFunction},
    S::Type{<:MOI.AbstractSet},
)
    return MOI.supports_constraint(optimizer.model, F, S)
end

# Support for complementarity constraint
# The problem should be reformulated before using the MathOptComplements's bridges
function MOI.supports_constraint(
    ::Optimizer,
    ::Type{MOI.VectorOfVariables},
    ::Type{_CC_SETS},
)
    return true
end

function MOI.copy_to(dest::Optimizer, src::MOI.ModelLike)
    MOI.empty!(dest)
    filtered_src = MOI.Utilities.ModelFilter(src) do item
        return item != (MOI.VectorOfVariables, _CC_SETS)
    end
    data, index_map = NLPModelsJuMP.copy_nlp_model(dest.model, filtered_src)
    indices = MOI.get(src, MOI.ListOfConstraintIndices{MOI.VectorOfVariables, _CC_SETS}())
    for (i, ci) in enumerate(indices)
        variables = MOI.get(src, MOI.ConstraintFunction(), ci).variables
        n = length(variables) ÷ 2
        for j in 1:n
            push!(dest.ind_cc1, index_map[variables[j]].value)
            push!(dest.ind_cc2, index_map[variables[n+j]].value)
        end
        index_map[ci] = typeof(ci)(i)
    end
    dest.data = data
    return index_map
end

function MOI.optimize!(dest::Optimizer)
    dest.stats = nothing
    nlp = NLPModelsJuMP.MathOptNLPModel(dest.data, dest.ad_backend)
    options =
        Dict{Symbol, Any}(Symbol(key) => value for (key, value) in dest.options)
    # Parse options for homotopy
    relax_options = Dict{Symbol, Any}()
    for key in keys(options)
        if hasfield(CCOpt.RelaxationOptions, key)
            relax_options[key] = options[key]
            delete!(options, key)
        end
    end
    # Check if silent is activated
    if dest.silent
        options[:print_level] = MadNLP.ERROR
        relax_options[:print_level] = MadNLP.ERROR
    end

    if !nlp.meta.hess_available
        get!(options, :hessian_approximation, MadNLP.CompactLBFGS)
    end
    if isempty(dest.ind_cc1)
        @warn "The model does not have any complementarity constraints. Switching to MadNLP."
        dest.stats = MadNLP.solve!(MadNLP.MadNLPSolver(nlp; options...))
    else
        mpcc = MPCCModel(nlp, dest.ind_cc1, dest.ind_cc2)
        solver = CCOpt.RelaxationSolver(
            mpcc;
            solver_opts = CCOpt.RelaxationOptions(; relax_options...),
            options...,
        )
        dest.stats = CCOpt.solve_homotopy!(solver)
    end
    return
end

function MOI.get(optimizer::Optimizer, ::MOI.SolveTimeSec)
    cnt = optimizer.stats.counters
    return cnt.total_time
end

function MOI.get(optimizer::Optimizer, ::MOI.RawStatusString)
    if optimizer.stats === nothing
        return "Optimize not called"
    end
    # Both CCOptExecutionStats and MadNLPExecutionStats carry MadNLP's options.
    return MadNLP.get_status_output(optimizer.stats.status, optimizer.stats.options)
end

struct RawStatus <: MOI.AbstractModelAttribute
    name::Symbol
end

MOI.is_set_by_optimize(::RawStatus) = true

function MOI.get(optimizer::Optimizer, attr::RawStatus)
    return getfield(optimizer.stats, attr.name)
end

const TERMINATION_STATUS = Dict{MadNLP.Status, MOI.TerminationStatusCode}(
    MadNLP.SOLVE_SUCCEEDED => MOI.LOCALLY_SOLVED,
    MadNLP.SOLVED_TO_ACCEPTABLE_LEVEL => MOI.ALMOST_LOCALLY_SOLVED,
    MadNLP.SEARCH_DIRECTION_BECOMES_TOO_SMALL => MOI.SLOW_PROGRESS,
    MadNLP.DIVERGING_ITERATES => MOI.INFEASIBLE_OR_UNBOUNDED,
    MadNLP.INFEASIBLE_PROBLEM_DETECTED => MOI.LOCALLY_INFEASIBLE,
    MadNLP.MAXIMUM_ITERATIONS_EXCEEDED => MOI.ITERATION_LIMIT,
    MadNLP.MAXIMUM_WALLTIME_EXCEEDED => MOI.TIME_LIMIT,
    MadNLP.INITIAL => MOI.OPTIMIZE_NOT_CALLED,
    MadNLP.RESTORATION_FAILED => MOI.NUMERICAL_ERROR,
    MadNLP.INVALID_NUMBER_DETECTED => MOI.INVALID_MODEL,
    MadNLP.ERROR_IN_STEP_COMPUTATION => MOI.NUMERICAL_ERROR,
    MadNLP.NOT_ENOUGH_DEGREES_OF_FREEDOM => MOI.INVALID_MODEL,
    MadNLP.USER_REQUESTED_STOP => MOI.INTERRUPTED,
    MadNLP.INTERNAL_ERROR => MOI.OTHER_ERROR,
    MadNLP.INVALID_NUMBER_OBJECTIVE => MOI.INVALID_MODEL,
    MadNLP.INVALID_NUMBER_GRADIENT => MOI.INVALID_MODEL,
    MadNLP.INVALID_NUMBER_CONSTRAINTS => MOI.INVALID_MODEL,
    MadNLP.INVALID_NUMBER_JACOBIAN => MOI.INVALID_MODEL,
    MadNLP.INVALID_NUMBER_HESSIAN_LAGRANGIAN => MOI.INVALID_MODEL,
)

function MOI.get(optimizer::Optimizer, ::MOI.TerminationStatus)
    if isnothing(optimizer.stats)
        return MOI.OPTIMIZE_NOT_CALLED
    end
    return TERMINATION_STATUS[optimizer.stats.status]
end

function MOI.get(optimizer::Optimizer, attr::MOI.ObjectiveValue)
    MOI.check_result_index_bounds(optimizer, attr)
    if MOI.get(optimizer.model.inner, MOI.ObjectiveSense()) == MOI.MAX_SENSE
        return -optimizer.stats.objective
    end
    return optimizer.stats.objective
end

function MOI.get(optimizer::Optimizer, attr::MOI.PrimalStatus)
    if attr.result_index > MOI.get(optimizer, MOI.ResultCount())
        return MOI.NO_SOLUTION
    elseif MOI.get(optimizer, MOI.TerminationStatus()) == MOI.LOCALLY_SOLVED
        return MOI.FEASIBLE_POINT
    elseif MOI.get(optimizer, MOI.TerminationStatus()) == MOI.ALMOST_LOCALLY_SOLVED
        return MOI.NEARLY_FEASIBLE_POINT
    elseif MOI.get(optimizer, MOI.TerminationStatus()) == MOI.LOCALLY_INFEASIBLE
        return MOI.INFEASIBLE_POINT
    else
        return MOI.UNKNOWN_RESULT_STATUS
    end
end

function MOI.get(optimizer::Optimizer, attr::MOI.DualStatus)
    if !(1 <= attr.result_index <= MOI.get(optimizer, MOI.ResultCount()))
        return MOI.NO_SOLUTION
    end
    status = MOI.get(optimizer, MOI.TerminationStatus())
    if status == MOI.LOCALLY_SOLVED
        return MOI.FEASIBLE_POINT
    elseif status == MOI.ALMOST_LOCALLY_SOLVED
        return MOI.NEARLY_FEASIBLE_POINT
    elseif status == MOI.LOCALLY_INFEASIBLE
        return MOI.INFEASIBLE_POINT
    else
        return MOI.UNKNOWN_RESULT_STATUS
    end
end

function MOI.get(optimizer::Optimizer, attr::MOI.VariablePrimal, vi::MOI.VariableIndex)
    MOI.check_result_index_bounds(optimizer, attr)
    return optimizer.stats.solution[vi.value]
end

function MOI.get(optimizer::Optimizer, ::MOI.ResultCount)
    return isnothing(optimizer.stats) ? 0 : 1
end

function MOI.get(
    optimizer::Optimizer,
    attr::MOI.ConstraintDual,
    ci::MOI.ConstraintIndex{<:Union{MOI.AbstractScalarFunction, MOI.VectorAffineFunction}},
)
    MOI.check_result_index_bounds(optimizer, attr)
    return -optimizer.stats.multipliers[MOI.Utilities.rows(optimizer.model, ci)]
end

function MOI.get(
    optimizer::Optimizer,
    attr::MOI.ConstraintPrimal,
    ci::MOI.ConstraintIndex{MOI.VectorOfVariables, MOI.VectorNonlinearOracle{Float64}},
)
    MOI.check_result_index_bounds(optimizer, attr)
    f = MOI.get(optimizer.model.inner, MOI.ConstraintFunction(), ci)
    return MOI.get.(optimizer, MOI.VariablePrimal(attr.result_index), f.variables)
end

function MOI.get(
    optimizer::Optimizer,
    attr::MOI.LagrangeMultiplier,
    ci::MOI.ConstraintIndex{MOI.VectorOfVariables, MOI.VectorNonlinearOracle{Float64}},
)
    MOI.check_result_index_bounds(optimizer, attr)
    return -optimizer.stats.multipliers[MOI.Utilities.rows(optimizer.model, ci)]
end

function MOI.get(
    optimizer::Optimizer,
    attr::MOI.ConstraintDual,
    ci::MOI.ConstraintIndex{MOI.VectorOfVariables, MOI.VectorNonlinearOracle{Float64}},
)
    λ = MOI.get(optimizer, MOI.LagrangeMultiplier(attr.result_index), ci)
    set = MOI.get(optimizer.model.inner, MOI.ConstraintSet(), ci)
    x = MOI.get(optimizer, MOI.ConstraintPrimal(attr.result_index), ci)
    jacobian = zeros(length(set.jacobian_structure))
    set.eval_jacobian(jacobian, x)
    dual = zeros(length(x))
    for ((row, col), value) in zip(set.jacobian_structure, jacobian)
        dual[col] += λ[row] * value
    end
    return dual
end

function MOI.get(
    model::Optimizer,
    attr::MOI.ConstraintDual,
    ci::MOI.ConstraintIndex{MOI.VariableIndex, S},
) where {
    S <: Union{
        MOI.LessThan{Float64},
        MOI.GreaterThan{Float64},
        MOI.EqualTo{Float64},
        MOI.Interval{Float64},
    },
}
    MOI.check_result_index_bounds(model, attr)
    if S <: MOI.GreaterThan{Float64}
        return model.stats.multipliers_L[ci.value]
    elseif S <: MOI.LessThan{Float64}
        return -model.stats.multipliers_U[ci.value]
    else
        return model.stats.multipliers_L[ci.value] - model.stats.multipliers_U[ci.value]
    end
end

end
