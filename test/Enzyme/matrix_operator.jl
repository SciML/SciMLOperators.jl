using SciMLOperators, Enzyme, LinearAlgebra, Random, SparseArrays, Test

Random.seed!(0)

finite_difference(f, x::Real; h = 1.0e-6) = (f(x + h) - f(x - h)) / 2h
finite_difference(f, x::Complex) = finite_difference(h -> f(x + h), 0.0) + im * finite_difference(h -> f(x + im * h), 0.0)
function finite_difference(f, x::AbstractArray)
    return map(eachindex(x)) do i
        finite_difference(xᵢ -> f(setindex!(copy(x), xᵢ, i)), x[i])
    end
end

"Compare the gradient of `f` with respect to each one of `args` with finite differences"
function test_gradient(f, args...; mode)
    shadows = map(zero, args)
    autodiff(mode, Const(f), Active, map(Duplicated, map(copy, args), shadows)...)
    for (i, shadow) in enumerate(shadows)
        fᵢ(x) = f(Base.setindex(args, x, i)...)
        @test vec(shadow) ≈ vec(finite_difference(fᵢ, args[i])) rtol = 1.0e-6
    end
    return nothing
end

@testset "Sparse MatrixOperator ($T, size(v) = $((5, cols...)), runtime_activity = $runtime_activity)" for
    T in (Float64, ComplexF64), cols in ((), (3,)), runtime_activity in (false, true)

    mode = set_runtime_activity(Reverse, runtime_activity)
    A = sprand(T, 6, 5, 0.5)
    w₀, c, v = randn(T, 6, cols...), randn(T, 6, cols...), randn(T, 5, cols...)
    operator(entries) = MatrixOperator(SparseMatrixCSC(size(A)..., A.colptr, A.rowval, entries))

    # `v` is overwritten after the product, and must not change the gradient
    function loss_mul(entries, v, w₀, αβ)
        w, x = copy(w₀), copy(v)
        operator(entries)(w, x, nothing, nothing, 0.0, αβ[1], αβ[2])
        fill!(x, 0)
        return real(dot(c, w)) + sum(abs2, w)
    end
    test_gradient(loss_mul, nonzeros(A), v, w₀, [0.7, -0.4]; mode)

    # Sum of a constant and of a scaled operator, as in a linear ODE with parameters
    function loss_sum(v, p)
        L = MatrixOperator(A) + ScalarOperator(0.0, (a, u, p, t) -> p[1] * t) * MatrixOperator(2A)
        w = similar(c)
        L(w, v, nothing, p, 0.5)
        return real(dot(c, w)) + sum(abs2, w)
    end
    test_gradient(loss_sum, v, [0.3]; mode)
end

@testset "Sparse MatrixOperator (batches)" begin
    A, w₀, v, αβ = sprand(6, 5, 0.5), randn(6), randn(5), [0.7, -0.4]
    f!(w, v, αβ) = (MatrixOperator(A)(w, v, nothing, nothing, 0.0, αβ[1], αβ[2]); nothing)
    seeds = (randn(6), randn(6))
    dw, dv, dαβ = map(copy, seeds), (zero(v), zero(v)), (zero(αβ), zero(αβ))
    autodiff(Reverse, Const(f!), Const, BatchDuplicated(copy(w₀), dw), BatchDuplicated(v, dv), BatchDuplicated(αβ, dαβ))
    for (i, seed) in enumerate(seeds)
        @test dw[i] ≈ αβ[2] * seed
        @test dv[i] ≈ αβ[1] * A' * seed
        @test dαβ[i] ≈ [dot(seed, A * v), dot(seed, w₀)]
    end
end

@testset "Sparse MatrixOperator (active parameters and time)" begin
    A, c, v = sprand(6, 5, 0.5), randn(6), randn(5)
    function loss(v, p, t)
        w = similar(c)
        MatrixOperator(A)(w, v, nothing, p, t)
        return dot(c, w) * p.a * t
    end
    dv, dp, dt = autodiff(set_runtime_activity(Reverse), Const(loss), Active, Const(v), Active((; a = 2.0)), Active(3.0))[1]
    @test isnothing(dv)
    @test dp.a ≈ 3 * dot(c, A * v)
    @test dt ≈ 2 * dot(c, A * v)
end
