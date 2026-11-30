# Using the active-set crossover in CCOpt
The _crossover_ solver in CCOpt implements the `mpecopt` solver which alternates in solving Branch NLPs (BNLPs) and Linear Programs with Complementarity Constraints (LPCCs).
This functionality requires a nearly feasible starting point which is used to calculate a feasible initial branch.

## Tutorial
In this tutorial we will show how to use the active-set crossover to solve a large scale security-constrained optimal power flow problem.
This problem comes from the `MPCCBenchmark` package, and we use `JuMP` for modelling and `ExaModels` for fast automatic differentiation.

```julia
using MPCCBenchmark, JuMP, ExaModels
using MadNLP
using CCOpt

model = MPCCBenchmark.load_model(("case_ACTIVSg500", 5), MPCCBenchmark.SCOPFBenchmark(matpower_dir))
model = MPCCBenchmark.reformulate_to_vertical!(JuMP.backend(model))
ind_cc1, ind_cc2 = MPCCBenchmark.reformulate_to_standard_form!(model)
ind_x1 = getfield.(ind_cc1, :value)
ind_x2 = getfield.(ind_cc2, :value)

nlp = ExaModel(model)
mpcc = CCOpt.MPCCModelVarVar(nlp, ind_x1, ind_x2)

```

First we solve the problem to a low tolerance to give ourselves a good initial guess
```julia
relaxation_opts = CCOpt.RelaxationOptions(
    ;
    print_level=MadNLP.INFO,
    relaxation=CCOpt.ScholtesRelaxation,
    relaxation_update=CCOpt.RolloffRelaxationUpdate(sigma_min=tol),
)
solver = CCOpt.RelaxationSolver(
    mpcc;
    solver_opts=relaxation_opts,
    print_level=MadNLP.INFO,
    bound_relax_factor=0.0,
    max_iter=3000,
    tol=1e-4,
)
stats = CCOpt.solve_homotopy!(solver)
```

Then we use the `CCOpt.crossover` with `CCOpt.RelaxationSolver` as the LPCC solver.
```julia


crossover_options = CCOpt.CrossoverOptions(
    ;
    lpcc_solver_opts=CCOpt.RelaxationOptions(print_level=MadNLP.ERROR),
    lpcc_solver_kwargs=(print_level=MadNLP.ERROR,
                        tol=1e-8,,
                        bound_relax_factor=0,
                        bound_push=1e-4),
    bnlp_solver_kwargs=(print_level=MadNLP.ERROR),
    proj_tr=proj_tr,
    stationarity_tol=1e-7,
    s_stat_tol=1e-7
)

crossover_stats = CCOpt.crossover(mpcc, x_relax, crossover_options);
```

Because the complementarity branch selection is done explicitly this allows us to find the optimal solution up to machine precision with respect to the complementarity residual.

## Alternative LPCC solvers
CCOpt provides additional functionality to use either the `HiGHS` or `gurobi` mixed integer linear solvers to solve the LPCC sub problems.
These are provided in the `CCOptHiGHS` and `CCOptGurobi` extensions and are enabled whenever the user imports the corresponding packages into their environment, e.g.
```julia
using HiGHS
using Gurobi
```