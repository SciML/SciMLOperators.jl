using SciMLOperators, LinearAlgebra, SparseArrays
using Random

using SciMLOperators: ComposedOperator

Random.seed!(0)
N = 4
ts = (0.0, 0.3, 1.7)

# the matrix of L at time t
at(L, t) = concretize(update_coefficients(L, nothing, nothing, t))

A, B, C, D = (MatrixOperator(rand(ComplexF64, N, N)) for _ in 1:4)
α = ScalarOperator(0.0im; update_func = (a, u, p, t) -> exp(im * t))
β = ScalarOperator(0.0im; update_func = (a, u, p, t) -> t^2)
# a sum inside a product, a scaling inside a product, and a constant term
L = (α * A + B) * C + β * D * A + D

@testset "linear_map: block of a product" begin
    f = M -> M[1:2, 3:4]
    @test all(at(linear_map(f, L; expand = true), t) ≈ f(at(L, t)) for t in ts)

    # the example of the docstring: the block of a product is not the product of the blocks
    X = MatrixOperator([0.0 1.0; 1.0 0.0])
    λ = ScalarOperator(0.0; update_func = (a, u, p, t) -> t)
    g = M -> M[1:1, 1:1]
    v = ones(1)
    @test linear_map(g, λ * X * X; expand = true)(v, nothing, nothing, 2.0) ≈ [2.0]
    @test linear_map(g, λ * X * X)(v, nothing, nothing, 2.0) ≈ [0.0]
end

@testset "linear_map: map that preserves products" begin
    P = sparse(Matrix{Float64}(I, N, N)[randperm(N), :])
    f = M -> P * M * P'
    for expand in (false, true)
        @test all(at(linear_map(f, L; expand), t) ≈ f(at(L, t)) for t in ts)
    end

    # without expanding, the products stay lazy
    Lf = linear_map(f, L)
    @test any(op -> op isa ComposedOperator, Lf.ops)
    v = rand(ComplexF64, N)
    @test Lf(v, nothing, nothing, 0.3) ≈ f(at(L, 0.3)) * v
end

@testset "linear_map: coefficients" begin
    for expand in (false, true)
        @test all(at(linear_map(conj, conj, L; expand), t) ≈ conj(at(L, t)) for t in ts)
    end
    # the adjoint reverses the order of products, so it needs expand = true
    @test all(at(linear_map(conj, adjoint, L; expand = true), t) ≈ at(L, t)' for t in ts)
end

@testset "linear_map: sparse and Float32 matrices" begin
    γ = ScalarOperator(0.0f0; update_func = (a, u, p, t) -> Float32(t))
    S, T = (MatrixOperator(sprand(Float32, N, N, 0.5)) for _ in 1:2)
    Ls = γ * S * T + T
    f = M -> M[1:2, 1:2]
    # slicing is exact only with expand = true
    @test all(at(linear_map(f, Ls; expand = true), t) ≈ f(at(Ls, t)) for t in ts)
    # both modes keep the matrices sparse and the element type
    for expand in (false, true)
        Lf = linear_map(f, Ls; expand)
        @test issparse(at(Lf, 0.3))
        @test eltype(Lf) == Float32
    end
end

@testset "linear_map: leaves" begin
    f = M -> M[1:2, 1:2]
    λ = ScalarOperator(0.0; update_func = (a, u, p, t) -> t)
    K = MatrixOperator(rand(N, N)) + λ * IdentityOperator(N) + TensorProductOperator(rand(2, 2), rand(2, 2))
    for expand in (false, true)
        @test all(at(linear_map(f, K; expand), t) ≈ f(at(K, t)) for t in ts)
    end

    # a time-dependent matrix cannot be mapped once
    M = MatrixOperator(rand(N, N); update_func = (A, u, p, t) -> t * A)
    @test_throws ArgumentError linear_map(f, M)
    @test_throws ArgumentError linear_map(f, λ * M; expand = true)
end
