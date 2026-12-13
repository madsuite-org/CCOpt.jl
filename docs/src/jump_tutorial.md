# JuMP Tutorial
On this page we provide a brief documentation for how to use `CCOpt` with the `JuMP` modeller.

## Prerequisites
In order to use `CCOpt` to solve complementarity problems modelled in [`JuMP`](https://jump.dev/JuMP.jl/stable/) you need to first install the required packages:
```@example JuMP_tutorial
using JuMP
using MathOptComplements
using NLPModelsJuMP
using CCOpt
```

The package [`MathOptComplements`](https://github.com/jump-dev/MathOptComplements.jl) in particular provides the required reformulations which take `MOI.Complements` constraints applies the necessary reformulation to the structure of problem required by `CCOpt`.

## Modelling
```@example JuMP_tutorial
model = Model()
@variable(model, z[1:2] >= 0)
@objective(model, Min, z[1] + z[2])
@constraint(model, c1, z[2]^2 >= 1)
@constraint(model, comp, [z[1], z[2]] ∈ MOI.Complements(2))
println(model)
```

Modelling an MPCC in `JuMP` is done through the use of [`∈ MOI.Complements(2)`](@extref JuMP :jl:type:`MathOptInterface.Complements`).
Note that mixed complementarity constraints are automatically reformulated to standard complementarity constraints by `MathOptComplements`, as these are not supported directly by `CCOpt`.

## Solving
```@example JuMP_tutorial
MathOptComplements.Bridges.add_all_bridges(model)
set_optimizer(model, CCOpt.Optimizer)
set_attribute(model, MOI.AutomaticDifferentiationBackend(), MOI.Nonlinear.SymbolicMode())
JuMP.optimize!(model)
```

In order to solve the problem using CCOpt, add the required `MathOptComplements` bridges, set the optimizer and call `optimize!` as you are used to.

To extract the solution you can use:

```@example JuMP_tutorial
println(solution_summary(model))
println("z: $(value(z))")
```

## Using the NLPModelsJuMP optimizer

Select `CCOpt.ccopt` as the solver and add the complementarity bridges. The
optimizer uses CCOpt for complementarity problems and MadNLP for ordinary NLPs.

```julia
model = Model(optimizer_with_attributes(NLPModelsJuMP.Optimizer, "solver" => CCOpt.ccopt))
MathOptComplements.Bridges.add_all_bridges(model)
@variable(model, z[1:2] >= 0)
@constraint(model, [z[1], z[2]] in MOI.Complements(2))
@objective(model, Min, (z[1] - 0.2)^2 + (z[2] - 2)^2)
optimize!(model)
```
