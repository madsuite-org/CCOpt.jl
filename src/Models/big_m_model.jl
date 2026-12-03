######################### BigM Relaxation of LPCCs #########################
# TODO(@anton) implement a x-less eval of grad etc.
struct BigMModel{T,VT,MT<:LPCCModel} <: AbstractNLPModel{T,VT}
    lpcc::MT
    meta::NLPModels.NLPModelMeta{T,VT}
    # Sparse contribution of big-M constraints
    Mrows::IndexSet
    Mcols::IndexSet
    Mvals::VT
end

function BigMModel(lpcc::LPCCModel{T,VT}, M::T) where {T,VT}
    if !is_vertical(lpcc)
        error(
            "BigM Relaxation currently expects a vertical form LPCC, use vertical_form(lpcc) to convert it.",
        )
    end
    nvar = get_nvar(lpcc)
    ncon = get_ncon(lpcc)
    ncc = get_ncc(lpcc)
    ind_cc1 = get_ind_cc1(lpcc)
    ind_cc2 = get_ind_cc2(lpcc)

    # Update only what needs to be updated
    lcon = vcat(get_lcon(lpcc), .-get_lvar(lpcc)[ind_cc1], .-get_lvar(lpcc)[ind_cc2] .- M)
    ucon = vcat(get_ucon(lpcc), typemax(T)*ones(T, 2*ncc))
    y0 = vcat(get_y0(lpcc), zeros(T, 2*ncc))
    x0 = vcat(get_x0(lpcc), zeros(T, ncc))
    lvar = vcat(get_lvar(lpcc), zeros(T, ncc))
    uvar = vcat(get_uvar(lpcc), ones(T, ncc))

    nnzj = get_nnzj(lpcc) + 4*get_ncc(lpcc)
    lin_nnzj = get_nnzj(lpcc) + 4*get_ncc(lpcc)

    meta = NLPModels.NLPModelMeta(
        lpcc.nlp.meta;
        nvar = nvar+ncc,
        ncon = ncon+2*ncc,
        lcon = lcon,
        ucon = ucon,
        lvar = lvar,
        uvar = uvar,
        y0 = y0,
        x0 = x0,
        nnzj = nnzj,
        lin_nnzj = lin_nnzj,
        nln_nnzj = 0,
        lin = 1:(ncon+2*ncc),
    )

    # build bigm addition
    Mrows = IndexSet(undef, 4*ncc)
    Mcols = IndexSet(undef, 4*ncc)
    Mvals = VT(undef, 4*ncc)

    for ii in 1:ncc
        # Ms-x_1 > -lbx_1
        Mrows[4*ii-3] = ncon + ii
        Mrows[4*ii-2] = ncon + ii
        Mcols[4*ii-3] = ind_cc1[ii]
        Mcols[4*ii-2] = nvar + ii
        Mvals[4*ii-3] = -1.0
        Mvals[4*ii-2] = M
        # -Ms-x_2 > -M - lbx_2
        Mrows[4*ii-1] = ncon + ncc + ii
        Mrows[4*ii] = ncon + ncc + ii
        Mcols[4*ii-1] = ind_cc2[ii]
        Mcols[4*ii] = nvar + ii
        Mvals[4*ii-1] = -1.0
        Mvals[4*ii] = -M
    end

    return BigMModel(lpcc, meta, Mrows, Mcols, Mvals)
end

# Counters should be forwarded
function Base.getproperty(bigm::BigMModel, sym::Symbol)
    if sym ∈ [:counters]
        getproperty(bigm.lpcc.nlp, sym)
    else
        getfield(bigm, sym)
    end
end

######################### NLPModels Callbacks #########################
function NLPModels.obj(bigm::BigMModel, x::AbstractVector)
    @views(NLPModels.obj(bigm.lpcc, x[1:get_nvar(bigm.lpcc)]))
end

function NLPModels.grad!(bigm::BigMModel, x::AbstractVector, gx::AbstractVector)
    @views(NLPModels.grad!(bigm.lpcc, x[1:get_nvar(bigm.lpcc)], gx[1:get_nvar(bigm.lpcc)]))
    gx[(get_nvar(bigm.lpcc)+1):bigm.meta.nvar] .= 0
    return gx
end

function NLPModels.objgrad!(bigm::BigMModel, x::AbstractVector, g::AbstractVector)
    nvar = get_nvar(bigm.lpcc)
    f, _ = @views NLPModels.objgrad!(bigm.lpcc, x[1:nvar], g[1:nvar])
    g[(nvar+1):bigm.meta.nvar] .= 0
    return f, g
end

# Big-M rows, in the order of `Mrows`/`Mvals`:
#   -x₁ᵢ + M sᵢ ≥ -l₁ᵢ          (x₁ᵢ - l₁ᵢ ≤ M sᵢ)
#   -x₂ᵢ - M sᵢ ≥ -l₂ᵢ - M      (x₂ᵢ - l₂ᵢ ≤ M (1 - sᵢ))
function _bigm_cons!(bigm::BigMModel, x::AbstractVector, cx::AbstractVector)
    ncon, ncc, nvar = get_ncon(bigm.lpcc), get_ncc(bigm.lpcc), get_nvar(bigm.lpcc)
    ind_cc1, ind_cc2 = get_ind_cc1(bigm.lpcc), get_ind_cc2(bigm.lpcc)
    for ii in 1:ncc
        M1 = bigm.Mvals[4*ii-2]
        M2 = bigm.Mvals[4*ii]
        cx[ncon+ii] = -x[ind_cc1[ii]] + M1 * x[nvar+ii]
        cx[ncon+ncc+ii] = -x[ind_cc2[ii]] + M2 * x[nvar+ii]
    end
    return cx
end

function NLPModels.cons!(bigm::BigMModel, x::AbstractVector, cx::AbstractVector)
    ncon = get_ncon(bigm.lpcc)
    if ncon > 0
        @views cons!(bigm.lpcc, x[1:get_nvar(bigm.lpcc)], cx[1:ncon])
    end
    return _bigm_cons!(bigm, x, cx)
end

# All the constraints of a big-M model are linear.
function NLPModels.cons_lin!(bigm::BigMModel, x::AbstractVector, cx::AbstractVector)
    return NLPModels.cons!(bigm, x, cx)
end

NLPModels.cons_nln!(bigm::BigMModel, x::AbstractVector, cx::AbstractVector) = cx

function NLPModels.jprod!(
    bigm::BigMModel,
    x::AbstractVector,
    v::AbstractVector,
    Jv::AbstractVector,
)
    return mul!(Jv, jac(bigm, x), v)
end

function NLPModels.jprod_lin!(
    bigm::BigMModel,
    x::AbstractVector,
    v::AbstractVector,
    Jv::AbstractVector,
)
    return mul!(Jv, jac(bigm, x), v)
end

function NLPModels.jtprod!(
    bigm::BigMModel,
    x::AbstractVector,
    v::AbstractVector,
    Jtv::AbstractVector,
)
    return mul!(Jtv, transpose(jac(bigm, x)), v)
end

function NLPModels.jtprod_lin!(
    bigm::BigMModel,
    x::AbstractVector,
    v::AbstractVector,
    Jtv::AbstractVector,
)
    return mul!(Jtv, transpose(jac(bigm, x)), v)
end

function NLPModels.jac_structure!(
    bigm::BigMModel,
    rows::AbstractVector{<:Integer},
    cols::AbstractVector{<:Integer},
)
    @views jac_structure!(
        bigm.lpcc,
        rows[1:get_nnzj(bigm.lpcc)],
        cols[1:get_nnzj(bigm.lpcc)],
    ) # get including complementarities

    rows[(get_nnzj(bigm.lpcc)+1):end] .= bigm.Mrows
    cols[(get_nnzj(bigm.lpcc)+1):end] .= bigm.Mcols

    return rows, cols
end

function NLPModels.jac_lin_structure!(
    bigm::BigMModel,
    rows::AbstractVector{<:Integer},
    cols::AbstractVector{<:Integer},
)
    @views jac_lin_structure!(
        bigm.lpcc,
        rows[1:get_lin_nnzj(bigm.lpcc)],
        cols[1:get_lin_nnzj(bigm.lpcc)],
    ) # get including complementarities

    rows[(get_lin_nnzj(bigm.lpcc)+1):end] .= bigm.Mrows
    cols[(get_lin_nnzj(bigm.lpcc)+1):end] .= bigm.Mcols

    return rows, cols
end

function NLPModels.jac_coord!(bigm::BigMModel, x::AbstractVector, j::AbstractVector)
    @views(jac_coord!(bigm.lpcc, x[1:get_nvar(bigm.lpcc)], j[1:get_nnzj(bigm.lpcc)]))

    j[(get_nnzj(bigm.lpcc)+1):end] .= bigm.Mvals
    return j
end

function NLPModels.jac_lin_coord!(bigm::BigMModel, x::AbstractVector, j::AbstractVector)
    @views(
        jac_lin_coord!(bigm.lpcc, x[1:get_nvar(bigm.lpcc)], j[1:get_lin_nnzj(bigm.lpcc)])
    )

    j[(get_lin_nnzj(bigm.lpcc)+1):end] .= bigm.Mvals

    return j
end

function calculate_M_from_bounds!(bigm::BigMModel, M_max::T) where {T<:Real}
    lpcc = bigm.lpcc
    ncon = get_ncon(lpcc)
    ncc = get_ncc(lpcc)
    for ii in 1:ncc
        # Calculate M1 = min(ubx_1 - lbx_1, M)
        l = get_lvar(lpcc)[get_ind_cc1(bigm.lpcc)[ii]]
        u = get_uvar(lpcc)[get_ind_cc1(bigm.lpcc)[ii]]
        M = min(M_max, u-l)
        bigm.Mvals[4*ii-2] = M
        # Calculate M2 = min(ubx_2 - lbx_2, M)
        l = get_lvar(lpcc)[get_ind_cc2(bigm.lpcc)[ii]]
        u = get_uvar(lpcc)[get_ind_cc2(bigm.lpcc)[ii]]
        M = min(M_max, u-l)
        bigm.Mvals[4*ii] = -M
        # We also have to update the lb of the M2 row.
        # This is because M enters the RHS of:
        #   -x₂ᵢ - M sᵢ ≥ -l₂ᵢ - M      (x₂ᵢ - l₂ᵢ ≤ M (1 - sᵢ))
        bigm.meta.lcon[ncon+ncc+ii] = -l - M
    end
end
