# NLPModels callbacks of the models used by `crossover`, checked against the original
# (ADNLPModels) problem. `multi_pair_constrained` has both a linear and a nonlinear
# constraint, a free variable and three complementarity pairs.

# Test the full callback API of `nlp` at `x` against reference functions.
function test_callbacks(nlp, x; f, g, c, J, H = nothing, y = nothing)
    n, m = get_nvar(nlp), get_ncon(nlp)
    v = collect(range(-1, 1; length = n))
    w = collect(range(1, 2; length = m))
    @test obj(nlp, x) ≈ f
    @test grad(nlp, x) ≈ g
    @test objgrad(nlp, x)[1] ≈ f
    @test objgrad(nlp, x)[2] ≈ g
    @test cons(nlp, x) ≈ c
    @test Matrix(jac(nlp, x)) ≈ J
    @test jprod(nlp, x, v) ≈ J * v
    @test jtprod(nlp, x, w) ≈ J' * w
    if H !== nothing
        @test Matrix(hess(nlp, x, y)) ≈ tril(H)
        @test hprod(nlp, x, y, v) ≈ H * v
    end
    return nothing
end

@testset "Crossover models" begin
    prob = multi_pair_constrained(Float64)
    mpcc = prob.mpcc
    nlp = mpcc.nlp
    n = get_nvar(nlp)
    x = [0.3, 0.7, 0.2, 1.1, 0.4, 0.9, 0.1]
    y = [0.5, -1.5]

    @testset "LinearModel" begin
        # The linearization at x, in the step d = x⁺ - x.
        tr = 0.5
        lp = CCOpt.LinearModel(nlp, x; tr = tr)
        d = collect(range(-0.2, 0.2; length = n))
        A = Matrix(jac(nlp, x))
        @test get_nvar(lp) == n
        @test get_ncon(lp) == get_ncon(nlp)
        @test get_x0(lp) == zeros(n)
        @test get_lvar(lp) ≈ max.(-tr, get_lvar(nlp) .- x)
        @test get_uvar(lp) ≈ min.(tr, get_uvar(nlp) .- x)
        @test get_lcon(lp) ≈ get_lcon(nlp) .- cons(nlp, x)
        @test get_ucon(lp) ≈ get_ucon(nlp) .- cons(nlp, x)
        test_callbacks(
            lp,
            d;
            f = obj(nlp, x) + dot(grad(nlp, x), d),
            g = grad(nlp, x),
            c = A * d,
            J = A,
            H = zeros(n, n),
            y = y,
        )
    end

    @testset "LPCCModel" begin
        tr = 0.5
        lpcc = CCOpt.LPCCModel(mpcc, x; tr = tr)
        @test get_ind_cc1(lpcc) == get_ind_cc1(mpcc)
        @test get_ind_cc2(lpcc) == get_ind_cc2(mpcc)
        # The trust region does not apply to the complementarity variables.
        is_cc = falses(n)
        is_cc[get_ind_cc1(mpcc)] .= true
        is_cc[get_ind_cc2(mpcc)] .= true
        @test get_lvar(lpcc)[is_cc] ≈ (get_lvar(nlp) .- x)[is_cc]
        @test get_uvar(lpcc)[is_cc] == (get_uvar(nlp) .- x)[is_cc]
        @test get_lvar(lpcc)[.!is_cc] ≈ max.(-tr, get_lvar(nlp) .- x)[.!is_cc]
        @test get_uvar(lpcc)[.!is_cc] ≈ min.(tr, get_uvar(nlp) .- x)[.!is_cc]
    end

    @testset "BranchNLP" begin
        # b[i] = true keeps x₁ᵢ free and fixes x₂ᵢ at its bound, and vice versa.
        b = [true, false, true]
        bnlp = CCOpt.BranchNLP(mpcc, b)
        ind1, ind2 = get_ind_cc1(mpcc), get_ind_cc2(mpcc)
        @test get_lvar(bnlp) == get_lvar(nlp)
        @test get_uvar(bnlp)[ind1] == [Inf, 0, Inf]
        @test get_uvar(bnlp)[ind2] == [0, 10.0, 0]
        # Changing the branch's starting point must not change the MPCC's.
        x0 = copy(get_x0(mpcc))
        get_x0(bnlp) .= 5
        @test get_x0(mpcc) == x0

        H = Matrix(Symmetric(Matrix(hess(nlp, x, y)), :L))
        test_callbacks(
            bnlp,
            x;
            f = obj(nlp, x),
            g = grad(nlp, x),
            c = cons(nlp, x),
            J = Matrix(jac(nlp, x)),
            H = H,
            y = y,
        )
    end

    @testset "BigMModel" begin
        M = 100.0
        lpcc = CCOpt.LPCCModel(mpcc, x; tr = 0.5)
        bigm = CCOpt.BigMModel(lpcc, M)
        ncon, ncc = get_ncon(lpcc), get_ncc(lpcc)
        ind1, ind2 = get_ind_cc1(lpcc), get_ind_cc2(lpcc)
        @test get_nvar(bigm) == n + ncc
        @test get_ncon(bigm) == ncon + 2 * ncc
        # One binary s per pair.
        @test get_lvar(bigm) == [get_lvar(lpcc); zeros(ncc)]
        @test get_uvar(bigm) == [get_uvar(lpcc); ones(ncc)]

        # Rows: x₁ - l₁ ≤ M s  ⇔  -x₁ + M s ≥ -l₁,
        #       x₂ - l₂ ≤ M(1 - s)  ⇔  -x₂ - M s ≥ -l₂ - M.
        A = Matrix(jac(lpcc, zeros(n)))
        J = zeros(ncon + 2 * ncc, n + ncc)
        J[1:ncon, 1:n] .= A
        for i in 1:ncc
            J[ncon+i, ind1[i]] = -1
            J[ncon+i, n+i] = M
            J[ncon+ncc+i, ind2[i]] = -1
            J[ncon+ncc+i, n+i] = -M
        end
        l = get_lvar(lpcc)
        @test get_lcon(bigm) ≈ [get_lcon(lpcc); -l[ind1]; -l[ind2] .- M]
        @test all(==(Inf), get_ucon(bigm)[(ncon+1):end])

        z = [collect(range(-0.2, 0.2; length = n)); [1.0, 0.0, 1.0]]
        test_callbacks(
            bigm,
            z;
            f = obj(lpcc, z[1:n]),
            g = [grad(lpcc, z[1:n]); zeros(ncc)],
            c = J * z,
            J = J,
        )
        @test cons_lin(bigm, z) ≈ J * z

        # Test calculating M from bounds
        CCOpt.calculate_M_from_bounds!(bigm, M)
        u = get_uvar(lpcc)
        @test get_lcon(bigm)[(ncon+ncc+1):end] ≈ (.-l[ind2] .- min.(u[ind2] .- l[ind2], M))
        J_updated = zeros(ncon + 2 * ncc, n + ncc)
        J_updated[1:ncon, 1:n] .= A
        for ii in 1:ncc
            J_updated[ncon+ii, ind1[ii]] = -1
            J_updated[ncon+ii, n+ii] = min(u[ind1[ii]] - l[ind1[ii]], M)
            J_updated[ncon+ncc+ii, ind2[ii]] = -1
            J_updated[ncon+ncc+ii, n+ii] = -min(u[ind2[ii]] - l[ind2[ii]], M)
        end

        test_callbacks(
            bigm,
            z;
            f = obj(lpcc, z[1:n]),
            g = [grad(lpcc, z[1:n]); zeros(ncc)],
            c = J_updated * z,
            J = J_updated,
        )
    end
end
