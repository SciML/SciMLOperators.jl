using SciMLOperators, Enzyme, JLArrays, LinearAlgebra, Random, SparseArrays, Test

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

entries(A::DenseMatrix) = vec(A)
entries(A::SparseMatrixCSC) = nonzeros(A)
with_entries(A::DenseMatrix, x) = reshape(x, size(A))
with_entries(A::SparseMatrixCSC, x) = SparseMatrixCSC(size(A)..., A.colptr, A.rowval, x)

@testset "$matrix MatrixOperator ($T, size(v) = $((5, cols...)), runtime_activity = $runtime_activity)" for
    (matrix, random) in (("Dense", randn), ("Sparse", (T, m, n) -> sprandn(T, m, n, 0.5))),
        T in (Float64, ComplexF64), cols in ((), (3,)), runtime_activity in (false, true)

    mode = set_runtime_activity(Reverse, runtime_activity)
    A = random(T, 6, 5)
    w₀, c, v = randn(T, 6, cols...), randn(T, 6, cols...), randn(T, 5, cols...)

    # `v` is overwritten after the product, and must not change the gradient
    function loss_mul(a, v, w₀, αβ)
        w, x = copy(w₀), copy(v)
        MatrixOperator(with_entries(A, a))(w, x, nothing, nothing, 0.0, αβ[1], αβ[2])
        fill!(x, 0)
        return real(dot(c, w)) + sum(abs2, w)
    end
    test_gradient(loss_mul, entries(A), v, w₀, [0.7, -0.4]; mode)

    # Sum of a constant and of a scaled operator, as in a linear ODE with parameters
    function loss_sum(v, p)
        L = MatrixOperator(A) + ScalarOperator(0.0, (a, u, p, t) -> p[1] * t) * MatrixOperator(2A)
        w = similar(c)
        L(w, v, nothing, p, 0.5)
        return real(dot(c, w)) + sum(abs2, w)
    end
    test_gradient(loss_sum, v, [0.3]; mode)
end

# The first call compiles
function allocations(dx, dA, A, y, x, α)
    SciMLOperators.add_adjoint_products!(dx, dA, A, y, x, α)
    return @allocated SciMLOperators.add_adjoint_products!(dx, dA, A, y, x, α)
end

@testset "Products of the rule for a sparse matrix" begin
    A, y, x = sprandn(ComplexF64, 6, 5, 0.5), randn(ComplexF64, 6), randn(ComplexF64, 5)
    @test allocations(zero(x), copy(A), A, y, x, 0.7) == 0
    # Without its stored entries, the derivative of the matrix would be written out of bounds
    @test_throws DimensionMismatch SciMLOperators.add_adjoint_products!(zero(x), zero(A), A, y, x, 0.7)
end

@testset "$matrix MatrixOperator (batches)" for (matrix, A) in (("Dense", randn(6, 5)), ("Sparse", sprandn(6, 5, 0.5)))
    w₀, v, αβ = randn(6), randn(5), [0.7, -0.4]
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

@testset "MatrixOperator (active parameters and time)" begin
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

# These operators don't use the rule, and must not be affected by it
@testset "$name (matrix with derivative = $active)" for (name, L, T) in (
            ("Real sparse matrix with complex vectors", MatrixOperator(sprandn(5, 5, 0.5)), ComplexF64),
            ("Diagonal matrix", MatrixOperator(Diagonal(randn(5))), Float64),
            ("Matrix with an update function", MatrixOperator(zeros(5, 5); update_func! = (A, u, p, t) -> (A .= p[1])), Float64),
        ),
        active in (false, true)

    c, v, p = randn(T, 5), randn(T, 5), [0.5]
    dv = zero(v)
    f!(w, v, p, L) = (L(w, v, nothing, p, 0.0); nothing)
    dL = active ? Duplicated(L, make_zero(L)) : Const(L)
    autodiff(set_runtime_activity(Reverse), Const(f!), Const, Duplicated(zero(c), copy(c)), Duplicated(v, dv), Duplicated(p, zero(p)), dL)
    update_coefficients!(L, nothing, p, 0.0)
    @test dv ≈ L.A' * c
end

# `JLArray` runs the code of a GPU array on the CPU, and doesn't allow indexing single elements. It has no sparse product
const JLSparse = Union{JLSparseMatrixCSC, JLSparseMatrixCSR}
cpu(A::JLSparse) = SparseMatrixCSC(A)
cpu(A::Adjoint) = cpu(parent(A))'
for M in (JLSparse, Adjoint{<:Any, <:JLSparse})
    @eval LinearAlgebra.mul!(w::JLArray, A::$M, v::JLArray, α::Number, β::Number) = copyto!(w, mul!(Array(w), cpu(A), Array(v), α, β))
end

@testset "GPU MatrixOperator ($(nameof(typeof(A))), $T, size(v) = $((5, cols...)))" for
    T in (Float64, ComplexF64), cols in ((), (3,)),
        A in (JLArray(randn(T, 6, 5)), JLSparseMatrixCSC(sprandn(T, 6, 5, 0.5)), JLSparseMatrixCSR(sprandn(T, 6, 5, 0.5)))

    seed, w₀, v, αβ = randn(T, 6, cols...), randn(T, 6, cols...), randn(T, 5, cols...), [0.7, -0.4]
    f!(w, v, αβ, L) = (L(w, v, nothing, nothing, 0.0, αβ[1], αβ[2]); nothing)
    L, dw, dv, dαβ = MatrixOperator(A), jl(seed), jl(zero(v)), zero(αβ)
    dL = make_zero(L)
    autodiff(set_runtime_activity(Reverse), Const(f!), Const, Duplicated(jl(w₀), dw), Duplicated(jl(v), dv), Duplicated(αβ, dαβ), Duplicated(L, dL))

    host = A isa JLArray ? Array : SparseMatrixCSC
    A₀, dA = host(A), host(dL.A)
    @test Array(dw) ≈ αβ[2] * seed
    @test Array(dv) ≈ αβ[1] * A₀' * seed
    @test dαβ ≈ [real(dot(seed, A₀ * v)), real(dot(seed, w₀))]
    @test dA ≈ map((a, da) -> iszero(a) ? zero(da) : da, A₀, αβ[1] * reshape(seed, 6, :) * reshape(v, 5, :)')
end
