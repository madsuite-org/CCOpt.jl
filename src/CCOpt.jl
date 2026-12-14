module CCOpt
using NLPModels, MPCCModels, SolverCore, LinearAlgebra, SparseArrays
using Serialization
using Printf
using DataStructures: CircularBuffer, isfull
using DocStringExtensions # I hate I have to do this.

import MadNLP

include("types.jl")
include("LinearModel.jl")
include("LPCCModel.jl")
include("MPCCRelaxationModel.jl")
include("MPCCPenaltyModel.jl")

include("Models/scholtes_relaxation.jl")
include("Models/branch_nlp.jl")
include("Models/l1_exact_penalty.jl")
include("Models/big_m_model.jl")

include("utils.jl")
include("Solvers/common.jl")
include("Solvers/AbstractMPCCSolver.jl")
include("Solvers/homotopy_solver.jl")
include("Solvers/relaxation/Relaxation.jl")
include("Solvers/penalty/Penalty.jl")
include("Solvers/crossover.jl")

"""
    ccopt(model; verbose = 1, kwargs...)

Solve the complementarity model built by the NLPModelsJuMP format and return
`SolverCore.GenericExecutionStats`. This is the solver used by `CCOpt.Optimizer`.
"""
function ccopt end

"""
    CCOpt.Optimizer

The NLPModelsJuMP optimizer configured with `CCOpt.ccopt`. Load MathOptComplements
and NLPModelsJuMP to use `Model(CCOpt.Optimizer)` or `MOI.instantiate(CCOpt.Optimizer)`.
"""
global Optimizer

end # module CCOpt
