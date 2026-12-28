using ADTypes
using DifferentiationInterface
using FiniteDiff
using ForwardDiff
using LinearAlgebra
using SciMLOperators
using Test
using Zygote

@testset "HessianOperator" begin
    # Issue #450 example: f(x) = sum(x.^4), H(x) = diag(12 x.^2)
    f(x) = sum(x .^ 4)
    analytic_hess(x) = Diagonal(12 .* x .^ 2)

    # Non-diagonal test function: f(x) = x[1]^2 * x[2] + sin(x[2]) * x[3]^2
    g(x) = x[1]^2 * x[2] + sin(x[2]) * x[3]^2
    function analytic_hess_g(x)
        return [
            2 * x[2]           2 * x[1]                  0.0
            2 * x[1]           -sin(x[2]) * x[3]^2       2 * cos(x[2]) * x[3]
            0.0                2 * cos(x[2]) * x[3]      2 * sin(x[2])
        ]
    end

    @testset "Lazy construction and evaluation" for (backend, atol) in (
            (AutoForwardDiff(), 1.0e-12),
            (SecondOrder(AutoFiniteDiff(), AutoForwardDiff()), 1.0e-4),
            (SecondOrder(AutoForwardDiff(), AutoZygote()), 1.0e-12),
        )
        H = HessianOperator(f, backend)
        @test H isa SciMLOperators.AbstractSciMLOperator
        @test islinear(H)
        @test !isconstant(H)
        @test has_mul(H)
        @test !has_mul!(H)
        @test !isconvertible(H)
        @test !has_concretization(H)
        @test !iscached(H)
        @test_throws ArgumentError size(H)
        @test_throws ArgumentError H * ones(2)
        @test_throws ArgumentError update_coefficients!(H, ones(2), nothing, nothing)
        @test occursin("uninitialized", sprint(show, H))

        u, v = ones(2), ones(2)
        Hv = H(v, u, nothing, nothing)
        @test Hv ≈ [12.0, 12.0] atol = atol

        u2 = [2.0, 3.0]
        v2 = [1.5, -0.5]
        @test H(v2, u2, nothing, nothing) ≈ analytic_hess(u2) * v2 atol = atol

        w = zeros(2)
        @test H(w, v2, u2, nothing, nothing) ≈ analytic_hess(u2) * v2 atol = atol
        @test w ≈ analytic_hess(u2) * v2 atol = atol

        w_scale = [1.0, 2.0]
        @test H(w_scale, v2, u2, nothing, nothing, 2.0, 3.0) ≈
            2.0 .* (analytic_hess(u2) * v2) .+ 3.0 .* [1.0, 2.0] atol = atol
    end

    @testset "Eager construction, updates, aliasing, and algebra" for (backend, atol) in (
            (AutoForwardDiff(), 1.0e-12),
            (SecondOrder(AutoFiniteDiff(), AutoForwardDiff()), 1.0e-4),
        )
        u0 = [1.0, 0.5, -1.2]
        H = HessianOperator(g, backend, u0)
        @test H isa SciMLOperators.AbstractSciMLOperator
        @test size(H) == (3, 3)
        @test issquare(H)
        @test islinear(H)
        @test !isconstant(H)
        @test has_mul(H)
        @test has_mul!(H)
        @test has_adjoint(H)
        @test issymmetric(H)
        @test ishermitian(H)
        @test !isconvertible(H)
        @test has_concretization(H)
        @test iscached(H)
        @test H' === H
        @test transpose(H) === H
        @test occursin("(3, 3)", sprint(show, H))

        # Initial point copied, not aliased
        u0_copy = copy(u0)
        u0 .= 99.0
        v = [0.3, -0.7, 1.1]
        H_ref = analytic_hess_g(u0_copy)
        @test H * v ≈ H_ref * v atol = atol
        @test concretize(H) ≈ H_ref atol = atol
        @test Matrix(H) ≈ H_ref atol = atol

        # Out-of-place update does not mutate original H
        u1 = [2.0, -0.4, 0.8]
        H1 = update_coefficients(H, u1, nothing, nothing)
        @test !iscached(H1)
        @test H * v ≈ H_ref * v atol = atol
        @test H1 * v ≈ analytic_hess_g(u1) * v atol = atol
        H1c = cache_operator(H1, v)
        @test iscached(H1c)
        w = zeros(3)
        @test mul!(w, H1c, v) ≈ analytic_hess_g(u1) * v atol = atol

        # In-place update returns nothing and updates state
        @test update_coefficients!(H, u1, nothing, nothing) === nothing
        H1_ref = analytic_hess_g(u1)
        @test H * v ≈ H1_ref * v atol = atol
        @test mul!(w, H, v) ≈ H1_ref * v atol = atol
        @test mul!(w, H, v, 2.0, 0.5) ≈ 2.0 .* (H1_ref * v) .+ 0.5 .* (H1_ref * v) atol = atol

        # β = 0 overwrites NaN safely
        fill!(w, NaN)
        @test mul!(w, H, v, 2.0, 0.0) ≈ 2.0 .* (H1_ref * v) atol = atol

        # Aliasing w === v and w === H.u
        wv = copy(v)
        @test mul!(wv, H, wv) ≈ H1_ref * v atol = atol
        wv = copy(v)
        @test mul!(wv, H, wv, 1.5, -0.5) ≈ 1.5 .* (H1_ref * v) .- 0.5 .* v atol = atol

        # Batched matrix application
        V = [0.3 1.0; -0.7 0.2; 1.1 -0.5]
        W = zeros(3, 2)
        @test H * V ≈ H1_ref * V atol = atol
        @test mul!(W, H, V) ≈ H1_ref * V atol = atol
        @test mul!(W, H, V, 2.0, 3.0) ≈ 5.0 .* (H1_ref * V) atol = atol

        # Lazy SciMLOperators composition
        L = 2.0 * H + IdentityOperator(3)
        L = cache_operator(L, v)
        @test L(v, u0_copy, nothing, nothing) ≈ (2.0 * H_ref + I) * v atol = atol
        @test L(w, v, u1, nothing, nothing) ≈ (2.0 * H1_ref + I) * v atol = atol

        # copy produces independent state
        Hc = copy(H)
        update_coefficients!(Hc, u0_copy, nothing, nothing)
        @test H * v ≈ H1_ref * v atol = atol
        @test Hc * v ≈ H_ref * v atol = atol

        # DimensionMismatch checks
        @test_throws DimensionMismatch H * ones(2)
        @test_throws DimensionMismatch mul!(zeros(2), H, ones(3))
        @test_throws DimensionMismatch mul!(zeros(3, 3), H, V)
        @test_throws DimensionMismatch update_coefficients!(H, ones(2), nothing, nothing)
    end

    @testset "Float32 element type preservation" begin
        u32 = Float32[1.0, 2.0]
        v32 = Float32[0.5, -1.0]
        H32 = HessianOperator(f, AutoForwardDiff(), u32)
        @test eltype(H32) === Float32
        Hv32 = H32 * v32
        @test eltype(Hv32) === Float32
        @test Hv32 ≈ Float32[6.0, -48.0]
        @test concretize(H32) isa Matrix{Float32}
        @test concretize(H32) ≈ Float32[12.0 0.0; 0.0 48.0]
    end
end

@testset "JacobianOperator" begin
    # Non-square mapping R^3 -> R^2
    f_oop(x) = [x[1]^2 * x[2], sin(x[2]) + 3 * x[3]]
    function f_iip!(y, x)
        y[1] = x[1]^2 * x[2]
        y[2] = sin(x[2]) + 3 * x[3]
        return nothing
    end
    function analytic_jac(x)
        return [
            2 * x[1] * x[2]  x[1]^2       0.0
            0.0              cos(x[2])    3.0
        ]
    end

    @testset "Out-of-place lazy and eager" for (jb, vb, atol) in (
            (AutoForwardDiff(), AutoForwardDiff(), 1.0e-12),
            (AutoForwardDiff(), AutoZygote(), 1.0e-12),
            (AutoFiniteDiff(), AutoFiniteDiff(), 1.0e-4),
        )
        J_lazy = SciMLOperators.JacobianOperator(f_oop, jb; vjp_backend = vb)
        @test J_lazy isa SciMLOperators.AbstractSciMLOperator
        @test islinear(J_lazy)
        @test !isconstant(J_lazy)
        @test has_mul(J_lazy)
        @test !has_mul!(J_lazy)
        @test has_adjoint(J_lazy)
        @test !isconvertible(J_lazy)
        @test !has_concretization(J_lazy)
        @test_throws ArgumentError size(J_lazy)
        @test_throws ArgumentError J_lazy * ones(3)
        @test_throws ArgumentError update_coefficients!(J_lazy, ones(3), nothing, nothing)
        @test occursin("uninitialized", sprint(show, J_lazy))

        u1 = [1.5, -0.7, 2.0]
        v_jvp = [0.4, -1.2, 0.5]
        v_vjp = [2.0, -0.3]
        J1_ref = analytic_jac(u1)

        @test J_lazy(v_jvp, u1, nothing, nothing) ≈ J1_ref * v_jvp atol = atol
        @test J_lazy'(v_vjp, u1, nothing, nothing) ≈ J1_ref' * v_vjp atol = atol
        w2 = zeros(2)
        @test J_lazy(w2, v_jvp, u1, nothing, nothing) ≈ J1_ref * v_jvp atol = atol
        @test w2 ≈ J1_ref * v_jvp atol = atol

        J = SciMLOperators.JacobianOperator(f_oop, jb, u1; vjp_backend = vb)
        @test size(J) == (2, 3)
        @test size(J') == (3, 2)
        @test size(transpose(J)) == (3, 2)
        @test has_mul!(J)
        @test has_concretization(J)
        @test !isconvertible(J)
        @test iscached(J)
        @test occursin("(2, 3)", sprint(show, J))
        @test occursin("VJP", sprint(show, J'))

        @test J * v_jvp ≈ J1_ref * v_jvp atol = atol
        @test J' * v_vjp ≈ J1_ref' * v_vjp atol = atol
        @test concretize(J) ≈ J1_ref atol = atol
        @test concretize(J') ≈ J1_ref' atol = atol
        @test Matrix(J) ≈ J1_ref atol = atol

        # Batched matrix application
        V_jvp = [0.4 1.0; -1.2 0.2; 0.5 -0.8]
        W_jvp = zeros(2, 2)
        @test J * V_jvp ≈ J1_ref * V_jvp atol = atol
        @test mul!(W_jvp, J, V_jvp) ≈ J1_ref * V_jvp atol = atol
        @test mul!(W_jvp, J, V_jvp, 2.0, 3.0) ≈ 5.0 .* (J1_ref * V_jvp) atol = atol

        # Normal form J' * J via lazy ComposedOperator
        N = J' * J
        N = cache_operator(N, v_jvp)
        @test N * v_jvp ≈ J1_ref' * (J1_ref * v_jvp) atol = atol
        u2 = [-0.5, 1.3, 0.2]
        J2_ref = analytic_jac(u2)
        @test N(v_jvp, u2, nothing, nothing) ≈ J2_ref' * (J2_ref * v_jvp) atol = atol
        w3 = zeros(3)
        @test N(w3, v_jvp, u2, nothing, nothing) ≈ J2_ref' * (J2_ref * v_jvp) atol = atol

        # Out-of-place update does not mutate J
        update_coefficients!(J, u1, nothing, nothing)
        J2 = update_coefficients(J, u2, nothing, nothing)
        @test J * v_jvp ≈ J1_ref * v_jvp atol = atol
        @test J2 * v_jvp ≈ J2_ref * v_jvp atol = atol

        # copy produces independent state
        Jc = copy(J)
        update_coefficients!(Jc, u2, nothing, nothing)
        @test J * v_jvp ≈ J1_ref * v_jvp atol = atol
        @test Jc * v_jvp ≈ J2_ref * v_jvp atol = atol

        # DimensionMismatch checks
        @test_throws DimensionMismatch J * ones(2)
        @test_throws DimensionMismatch mul!(zeros(3), J, ones(3))
        @test_throws DimensionMismatch J' * ones(3)
    end

    @testset "In-place JacobianOperator" for (jb, vb, atol) in (
            (AutoForwardDiff(), AutoForwardDiff(), 1.0e-12),
            (AutoFiniteDiff(), AutoFiniteDiff(), 1.0e-4),
        )
        u1 = [1.5, -0.7, 2.0]
        fu1 = zeros(2)
        f_iip!(fu1, u1)
        J1_ref = analytic_jac(u1)

        J = SciMLOperators.JacobianOperator(f_iip!, jb, u1, fu1; vjp_backend = vb)
        @test size(J) == (2, 3)
        @test size(J') == (3, 2)
        @test iscached(J)
        @test occursin("iip = true", sprint(show, J))

        v_jvp = [0.4, -1.2, 0.5]
        v_vjp = [2.0, -0.3]
        w2 = zeros(2)
        w3 = zeros(3)
        @test J * v_jvp ≈ J1_ref * v_jvp atol = atol
        @test mul!(w2, J, v_jvp) ≈ J1_ref * v_jvp atol = atol
        @test mul!(w2, J, v_jvp, 2.0, 0.5) ≈ 2.5 .* (J1_ref * v_jvp) atol = atol
        @test J' * v_vjp ≈ J1_ref' * v_vjp atol = atol
        @test mul!(w3, J', v_vjp) ≈ J1_ref' * v_vjp atol = atol
        @test concretize(J) ≈ J1_ref atol = atol
        @test concretize(J') ≈ J1_ref' atol = atol

        # Aliasing w === J.u or w === J.fu
        u_alias = copy(J.u)
        mul!(J.fu, J, v_jvp)
        @test J.fu ≈ J1_ref * v_jvp atol = atol
        @test J.u == u_alias

        # Update out-of-place does not alias fu scratch
        u2 = [-0.5, 1.3, 0.2]
        J2_ref = analytic_jac(u2)
        J2 = update_coefficients(J, u2, nothing, nothing)
        @test J2.fu !== J.fu
        @test J2 * v_jvp ≈ J2_ref * v_jvp atol = atol
        @test J * v_jvp ≈ J1_ref * v_jvp atol = atol

        # Update in-place returns nothing
        @test update_coefficients!(J, u2, nothing, nothing) === nothing
        @test mul!(w2, J, v_jvp) ≈ J2_ref * v_jvp atol = atol

        # β = 0 overwrites NaN safely
        fill!(w2, NaN)
        @test mul!(w2, J, v_jvp, 3.0, 0.0) ≈ 3.0 .* (J2_ref * v_jvp) atol = atol

        # Normal form
        N = cache_operator(J' * J, v_jvp)
        @test N * v_jvp ≈ J2_ref' * (J2_ref * v_jvp) atol = atol
    end

    @testset "One-sided backends and validation" begin
        @test_throws ArgumentError SciMLOperators.JacobianOperator(f_oop, nothing; vjp_backend = nothing)

        u = [1.5, -0.7, 2.0]
        J_jvp = SciMLOperators.JacobianOperator(f_oop, AutoForwardDiff(), u; vjp_backend = nothing)
        @test !has_adjoint(J_jvp)
        @test_throws ArgumentError adjoint(J_jvp)
        @test J_jvp * ones(3) ≈ analytic_jac(u) * ones(3)

        J_vjp = SciMLOperators.JacobianOperator(f_oop, nothing, u; vjp_backend = AutoForwardDiff())
        @test !has_adjoint(J_vjp') # J_vjp itself is in JVPMode with no jvp_backend
        @test has_adjoint(J_vjp)
        @test_throws ArgumentError J_vjp * ones(3)
        @test J_vjp' * ones(2) ≈ analytic_jac(u)' * ones(2)

        # Traits follow the active direction
        @test !has_mul(J_vjp)
        @test !has_mul!(J_vjp)
        @test !has_concretization(J_vjp)
        @test_throws ArgumentError concretize(J_vjp)
        @test has_mul(J_vjp')
        @test has_mul!(J_vjp')
        @test has_concretization(J_vjp')
        @test concretize(J_vjp') ≈ analytic_jac(u)' atol = 1.0e-12
        @test has_mul(J_jvp) && has_mul!(J_jvp) && has_concretization(J_jvp)
        @test concretize(J_jvp) ≈ analytic_jac(u) atol = 1.0e-12

        # Zygote does not support in-place pushforward/pullback
        @test_throws ArgumentError SciMLOperators.JacobianOperator(
            f_iip!, AutoZygote(), u, zeros(2); vjp_backend = AutoZygote()
        )
    end

    @testset "State ownership and update types" begin
        u1 = [1.5, -0.7, 2.0]
        u2 = [-0.5, 1.3, 0.2]
        v = [0.4, -1.2, 0.5]
        fu1 = zeros(2)
        f_iip!(fu1, u1)

        @testset "update_coefficients does not alias the caller state" for J in (
                SciMLOperators.JacobianOperator(f_oop, AutoForwardDiff(), u1),
                SciMLOperators.JacobianOperator(f_iip!, AutoForwardDiff(), u1, fu1),
                SciMLOperators.JacobianOperator(f_oop, AutoForwardDiff(), u1)',
            )
            u_in = [3.0, -1.0, 0.5]
            u_in_orig = copy(u_in)
            J1 = update_coefficients(J, u_in, nothing, nothing)
            @test J1.u !== u_in
            update_coefficients!(J1, u2, nothing, nothing)
            @test u_in == u_in_orig
            ref = size(J1) == (2, 3) ? analytic_jac(u2) : analytic_jac(u2)'
            @test Matrix(J1) ≈ ref atol = 1.0e-12
        end

        H = HessianOperator(x -> sum(x .^ 4), AutoForwardDiff(), [1.0, 2.0])
        u_in = [3.0, 4.0]
        H1 = update_coefficients(H, u_in, nothing, nothing)
        @test H1.u !== u_in
        update_coefficients!(H1, [5.0, 6.0], nothing, nothing)
        @test u_in == [3.0, 4.0]
        @test H1 * ones(2) ≈ 12 .* [25.0, 36.0] atol = 1.0e-12

        @testset "In-place update with same-size state of another type" begin
            J = SciMLOperators.JacobianOperator(f_iip!, AutoForwardDiff(), u1, fu1)
            buf = [0.0; u2; 0.0]
            for Ju in (J, J')
                ref = size(Ju) == (2, 3) ? analytic_jac(u2) : analytic_jac(u2)'
                Jv = update_coefficients(Ju, view(buf, 2:4), nothing, nothing)
                @test Matrix(Jv) ≈ ref atol = 1.0e-12
                Jf = update_coefficients(Ju, Float32.(u2), nothing, nothing)
                @test Matrix(Jf) ≈ ref atol = 1.0e-5
            end
            @test_throws DimensionMismatch update_coefficients(J, ones(4), nothing, nothing)

            # Differentiate through the state of an in-place operator
            g(u) = sum(update_coefficients(J, u, nothing, nothing) * v)
            @test ForwardDiff.gradient(g, u1) ≈ ForwardDiff.gradient(u -> sum(analytic_jac(u) * v), u1) atol = 1.0e-10
        end

        @testset "Lazy operator keeps the fu prototype" begin
            fu_proto = zeros(2)
            J = SciMLOperators.JacobianOperator(f_oop, AutoForwardDiff(); fu = fu_proto)
            @test J.fu == fu_proto
            @test J.fu !== fu_proto
            @test copy(J).fu == fu_proto
            J1 = update_coefficients(J, u1, nothing, nothing)
            @test J1 * v ≈ analytic_jac(u1) * v atol = 1.0e-12
            @test J1.fu == fu_proto
            @test size(J1) == (2, 3)
        end

        @testset "Input tangent aliasing the internal output buffer" for (jb, vb) in (
                (AutoForwardDiff(), AutoForwardDiff()),
            )
            f_sq!(y, x) = (y[1] = x[1]^2 * x[2]; y[2] = sin(x[2]) + 3 * x[3]; y[3] = x[1] * x[3]; nothing)
            u = [1.5, -0.7, 2.0]
            y0 = zeros(3)
            f_sq!(y0, u)
            Jsq = SciMLOperators.JacobianOperator(f_sq!, jb, u, y0; vjp_backend = vb)
            M = Matrix(Jsq)
            for Jx in (Jsq, Jsq')
                Mx = Jx === Jsq ? M : M'
                Jx.fu .= [0.3, -1.1, 0.7]
                vin = copy(Jx.fu)
                out = zeros(3)
                @test mul!(out, Jx, Jx.fu) ≈ Mx * vin atol = 1.0e-12
            end
        end
    end
end
