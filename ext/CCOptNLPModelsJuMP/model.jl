# The ordinary NLP rows and derivatives belong to the inner model. The two
# index vectors give CCOpt the additional variable complementarity pairs.
struct ComplementarityModel{T,V,M<:NLPModels.AbstractNLPModel{T,V},Meta} <:
       NLPModels.AbstractNLPModel{T,V}
    inner::M
    left::Vector{Int}
    right::Vector{Int}
    meta::Meta
end

NLPModels.@default_counters ComplementarityModel inner

function NLPModels.obj(model::ComplementarityModel, x::AbstractVector)
    return NLPModels.obj(model.inner, x)
end

for op in (:grad!, :cons_lin!, :cons_nln!, :jac_lin_coord!, :jac_nln_coord!)
    @eval function NLPModels.$op(
        model::ComplementarityModel,
        x::AbstractVector,
        out::AbstractVector,
    )
        return NLPModels.$op(model.inner, x, out)
    end
end

for op in (:jac_lin_structure!, :jac_nln_structure!, :hess_structure!)
    @eval function NLPModels.$op(
        model::ComplementarityModel,
        rows::AbstractVector{<:Integer},
        cols::AbstractVector{<:Integer},
    )
        return NLPModels.$op(model.inner, rows, cols)
    end
end

for op in (:jprod_lin!, :jprod_nln!, :jtprod_lin!, :jtprod_nln!)
    @eval function NLPModels.$op(
        model::ComplementarityModel,
        x::AbstractVector,
        v::AbstractVector,
        out::AbstractVector,
    )
        return NLPModels.$op(model.inner, x, v, out)
    end
end

function NLPModels.hess_coord!(
    model::ComplementarityModel,
    x::AbstractVector,
    y::AbstractVector,
    vals::AbstractVector;
    kwargs...,
)
    return NLPModels.hess_coord!(model.inner, x, y, vals; kwargs...)
end

function NLPModels.hprod!(
    model::ComplementarityModel,
    x::AbstractVector,
    y::AbstractVector,
    v::AbstractVector,
    out::AbstractVector;
    kwargs...,
)
    return NLPModels.hprod!(model.inner, x, y, v, out; kwargs...)
end
