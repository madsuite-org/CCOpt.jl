const QUIET = (; print_level = MadNLP.ERROR)

# LPCC solvers used inside `crossover`. Gurobi needs a license, so its tests only run when
# `CCOPT_TEST_GUROBI=true` and Gurobi.jl is available in the test environment.
const LPCC_BACKENDS = Pair{String,Any}[
    "Relaxation" => (
        lpcc_solver_opts = CCOpt.RelaxationOptions(; QUIET...),
        lpcc_solver_kwargs = QUIET,
    ),
    "HiGHS" => (lpcc_solver_opts = CCOpt.HiGHSLPCCSolverOptions(), lpcc_solver_kwargs = (;)),
]
if get(ENV, "CCOPT_TEST_GUROBI", "false") == "true"
    @eval using Gurobi
    push!(
        LPCC_BACKENDS,
        "Gurobi" => (
            lpcc_solver_opts = CCOpt.GurobiLPCCSolverOptions(),
            lpcc_solver_kwargs = (display = 0,),
        ),
    )
end

# (name, problem, starting point (nothing: the known solution), expected status)
const CROSSOVER_CASES = [
    ("start at the solution", multi_pair_constrained, nothing, :b_stat),
    ("start at a biactive point", multi_pair_constrained, [0.5, 0, 0, 1, 0, sqrt(0.5), 0], :b_stat),
    ("biactive S-stationary solution", biactive_s_stationary, nothing, :b_stat),
    ("maximization from a biactive point", shifted_bounds_max, [1.0, -1.0], :b_stat),
    # The origin is C-stationary but not B-stationary: crossover must leave it.
    ("spurious C-stationary point", two_branches, [0.0, 0.0], :b_stat),
    # w + p₁ = 2 cannot be met from w = 10 inside the projection trust region on w.
    ("infeasible projection", multi_pair_constrained, [10.0, 0, 0, 1, 0, sqrt(0.5), 0], :proj_failed),
]

# Known failures, as (backend, case) => reason.
const CROSSOVER_BROKEN = Dict(
    # `LPCCModel` puts no trust region on the complementarity variables, so at the origin
    # (∇f = (-2, -2)) the LPCC is unbounded. The big-M MILP is bounded by M, but the
    # relaxation IPM cannot solve an unbounded LPCC and the projection fails.
    ("Relaxation", "spurious C-stationary point") => "unbounded LPCC",
)

@testset "Crossover" begin
    @testset "Status strings" begin
        # Every status `crossover` can return must have a description (`:tiny_step` used to
        # be registered as `:tiny_steps`, so `getStatus` threw a KeyError).
        src = read(joinpath(pkgdir(CCOpt), "src", "Solvers", "crossover.jl"), String)
        returned = Set(
            Symbol(m.captures[1]) for
            m in eachmatch(r"CrossoverExecutionStats\(\s*opts,\s*:(\w+)", src)
        )
        @test !isempty(returned)
        opts = CCOpt.CrossoverOptions()
        @testset "$status" for status in returned
            stats = CCOpt.CrossoverExecutionStats(
                opts,
                status,
                0.0,
                [0.0],
                [true],
                CCOpt.CrossoverCounters(),
            )
            @test SolverCore.getStatus(stats) isa String
        end
    end

    @testset "$backend" for (backend, backend_opts) in LPCC_BACKENDS
        opts = CCOpt.CrossoverOptions(; bnlp_solver_kwargs = QUIET, backend_opts...)
        @testset "$case" for (case, build, x0, expected) in CROSSOVER_CASES
            prob = build(Float64)
            x0 = something(x0, first(prob.x_star))
            # `crossover` prints its progress with `println`.
            stats = redirect_stdout(devnull) do
                return CCOpt.crossover(prob.mpcc, x0, opts)
            end
            broken = haskey(CROSSOVER_BROKEN, (backend, case))
            @test stats.status == expected broken = broken
            @test SolverCore.getStatus(stats) isa String
            if expected == :b_stat && !broken
                @test any(x -> isapprox(stats.solution, x; atol = 1e-6), prob.x_star)
                @test stats.objective ≈ prob.f_star atol = 1e-6
                @test length(stats.active_set) == get_ncc(prob.mpcc)
            elseif expected == :proj_failed
                @test stats.solution == x0
            end
        end
    end
end
