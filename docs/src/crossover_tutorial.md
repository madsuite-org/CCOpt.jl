# Using the active-set crossover in CCOpt
The _crossover_ solver in CCOpt implements the `mpecopt` solver which alternates in solving Branch NLPs (BNLPs) and Linear Programs with Complementarity Constraints (LPCCs).
This functionality requires a nearly feasible starting point which is used to calculate a feasible initial branch.

## Tutorial
In this tutorial we will show how to use the active-set crossover to solve a large scale security-constrained optimal power flow problem.
This problem comes from the `MPCCBenchmark` package, and we use `JuMP` for modelling and `ExaModels` for fast automatic differentiation.

```@example crossover_tutorial
using MPCCBenchmark, JuMP, ExaModels
using MPCCModels
using MadNLP
using CCOpt

model = MPCCBenchmark.load_model(("case_ACTIVSg500", 10), MPCCBenchmark.SCOPFBenchmark(pwd()))
model = MPCCBenchmark.reformulate_to_vertical!(JuMP.backend(model))
ind_cc1, ind_cc2 = MPCCBenchmark.reformulate_to_standard_form!(model)
ind_x1 = getfield.(ind_cc1, :value)
ind_x2 = getfield.(ind_cc2, :value)

nlp = ExaModel(model)
mpcc = MPCCModel(nlp, ind_x1, ind_x2)

```

First we solve the problem to a loose tolerance (``1\times 10^{-3}`` in this case) to provide a good initial guess for the crossover.
```@example crossover_tutorial
relaxation_opts = CCOpt.RelaxationOptions(
    ;
    print_level=MadNLP.INFO,
    relaxation=CCOpt.ScholtesRelaxation,
    relaxation_update=CCOpt.RolloffRelaxationUpdate(sigma_min=1e-3),
)
solver = CCOpt.RelaxationSolver(
    mpcc;
    solver_opts=relaxation_opts,
    print_level=MadNLP.INFO,
    bound_relax_factor=0.0,
    max_iter=3000,
    tol=1e-3,
)
stats = CCOpt.solve_homotopy!(solver)
nothing
```

Then we use the `CCOpt.crossover`function call with `CCOpt.RelaxationSolver` as the LPCC solver.
```@example crossover_tutorial
crossover_options = CCOpt.CrossoverOptions(
    ;
    lpcc_solver_opts=CCOpt.RelaxationOptions(print_level=MadNLP.ERROR),
    lpcc_solver_kwargs=(print_level=MadNLP.ERROR,
                        tol=1e-8,
                        bound_relax_factor=0.0,
                        bound_push=1e-4),
    bnlp_solver_kwargs=(print_level=MadNLP.ERROR,),
    stationarity_tol=1e-7,
    s_stat_tol=1e-7
)

crossover_stats = CCOpt.crossover(mpcc, stats.solution, crossover_options);
nothing
```

Because the complementarity branch selection is done explicitly this allows us to find the optimal solution up to machine precision with respect to the complementarity residual.
```@example crossover_tutorial
println("MPCC crossover status: $(CCOpt.CROSSOVER_STATUSES[crossover_stats.status])")
println("MPCC complementarity residual: $(MPCCModels.comp_residual(mpcc, crossover_stats.solution))")
```
## Alternative LPCC solvers
CCOpt provides additional functionality to use either the `HiGHS` or `gurobi` mixed integer linear solvers to solve the LPCC sub problems.
These are provided in the `CCOptHiGHS` and `CCOptGurobi` extensions and are enabled whenever the user imports the corresponding packages into their environment, e.g.
```julia
using HiGHS
using Gurobi
```

These methods can often be faster in the cases of small to medium (``n\le 1000`` and ``n_{cc}\le 100``) problems.
However, in cases of huge problems such as the SC-OPF benchmark suite, the mixed-integer approaches to solving LPCCs begin to become unnacceptably slow.