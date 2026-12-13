module TestNLPModelsJuMP

using Test
import CCOpt
import JuMP
import MathOptInterface as MOI

@testset "CCOpt optimizer factory" begin
    @test CCOpt.Optimizer isa MOI.OptimizerWithAttributes
    opt = MOI.instantiate(CCOpt.Optimizer)
    @test MOI.get(opt, MOI.RawOptimizerAttribute("solver")) === CCOpt.ccopt
end

import MadNLP
import MathOptComplements
import NLPModels
import NLPModelsJuMP

@testset "Complementarity format" begin
    src = JuMP.Model()
    unused = JuMP.@variable(src)
    x = JuMP.@variable(src, [1:6], lower_bound = 0)
    JuMP.delete(src, unused)
    set = MathOptComplements.ComplementsWithSetType{MOI.Nonnegatives}
    c1 = JuMP.@constraint(src, [x[3], x[1], x[4], x[2]] in set(4))
    c2 = JuMP.@constraint(src, [x[6], x[5]] in set(2))
    JuMP.@objective(src, Min, sum(xi^2 for xi in x))
    JuMP.@constraint(src, x[1] + x[2] <= 2)
    JuMP.@constraint(src, exp(x[3]) >= 1)
    format = NLPModelsJuMP.model_format(CCOpt.ccopt)
    nlp, indices = NLPModelsJuMP.nlp_model(format, src)
    @test nlp isa NLPModels.AbstractNLPModel
    @test nlp.meta.ncon == 2
    vars = [indices[JuMP.index(xi)].value for xi in x]
    @test nlp.left == vars[[3, 1, 6]]
    @test nlp.right == vars[[4, 2, 5]]
    @test indices[JuMP.index(c1)].value == 1
    @test indices[JuMP.index(c2)].value == 2
    point, v, y = ones(6), collect(1.0:6.0), [2.0, 3.0]
    @test NLPModels.obj(nlp, point) == 6
    @test NLPModels.grad(nlp, point) == 2point
    @test NLPModels.cons(nlp, point) ≈ [2.0, exp(1.0) - 1]
    J = NLPModels.jac(nlp.inner, point)
    @test NLPModels.jac(nlp, point) == J
    @test NLPModels.jprod(nlp, point, v) ≈ J * v
    @test NLPModels.jtprod(nlp, point, y) ≈ J' * y
    H = NLPModels.hess(nlp.inner, point, y)
    @test NLPModels.hess(nlp, point, y) == H
    @test NLPModels.hprod(nlp, point, y, v) ≈ H * v
    invalid = JuMP.Model()
    z = JuMP.@variable(invalid, [1:3])
    JuMP.@constraint(invalid, z in set(3))
    @test_throws DimensionMismatch NLPModelsJuMP.nlp_model(format, invalid)
end

@testset "JuMP with the CCOpt solver" begin
    model = JuMP.Model(CCOpt.Optimizer)
    MathOptComplements.Bridges.add_all_bridges(model)
    JuMP.set_silent(model)
    x = JuMP.@variable(model, lower_bound = 0, start = 0.01)
    y = JuMP.@variable(model, lower_bound = 0, start = 2)
    JuMP.@objective(model, Min, (x - 0.2)^2 + (y - 2)^2)
    JuMP.@constraint(model, [x, y] in MOI.Complements(2))
    JuMP.optimize!(model)
    @test JuMP.termination_status(model) == MOI.LOCALLY_SOLVED
    @test JuMP.objective_value(model) ≈ 0.04 atol = 1e-6
    @test JuMP.value(x) ≈ 0 atol = 1e-6
    @test JuMP.value(y) ≈ 2 atol = 1e-5
    raw =
        MOI.get(JuMP.unsafe_backend(model), NLPModelsJuMP.RawStatus(:solver_specific))[:native_stats]
    @test raw isa CCOpt.CCOptExecutionStats
end

@testset "Complementarity is relative to zero" begin
    model = JuMP.Model(CCOpt.Optimizer)
    MathOptComplements.Bridges.add_all_bridges(model)
    JuMP.set_silent(model)
    x = JuMP.@variable(model, lower_bound = 1, start = 1.1)
    y = JuMP.@variable(model, lower_bound = 0, start = 0.1)
    JuMP.@constraint(model, [x, y] in MOI.Complements(2))
    c = JuMP.@constraint(model, 2x + y >= 2.5)
    JuMP.@objective(model, Min, (x - 1)^2 + (y - 2)^2)
    JuMP.optimize!(model)
    @test JuMP.termination_status(model) == MOI.LOCALLY_SOLVED
    @test JuMP.value(x) ≈ 1.25 atol = 1e-6
    @test JuMP.value(y) ≈ 0 atol = 1e-6
    @test JuMP.value(c) ≈ 2.5 atol = 1e-6
    @test JuMP.objective_value(model) ≈ 4.0625 atol = 1e-6
end

@testset "Ordinary NLP through the same format" begin
    model = JuMP.Model(NLPModelsJuMP.Optimizer)
    JuMP.set_attribute(model, "solver", CCOpt.ccopt)
    JuMP.set_silent(model)
    x = JuMP.@variable(model)
    JuMP.@objective(model, Max, 5 - (x - 3)^2)
    JuMP.optimize!(model)
    @test JuMP.termination_status(model) == MOI.LOCALLY_SOLVED
    @test JuMP.value(x) ≈ 3.0
    @test JuMP.objective_value(model) ≈ 5.0
    raw =
        MOI.get(JuMP.unsafe_backend(model), NLPModelsJuMP.RawStatus(:solver_specific))[:native_stats]
    @test raw isa MadNLP.MadNLPExecutionStats
    JuMP.set_attribute(model, "max_iter", 0)
    JuMP.optimize!(model)
    @test JuMP.termination_status(model) == MOI.ITERATION_LIMIT
end

end
