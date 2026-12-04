using LinearAlgebra, SciMLOperators, Test

@testset "Documented public operator API" begin
    owner_public_names = (
        :AbstractSciMLOperator,
        :AbstractSciMLScalarOperator,
        :AbstractWOperator,
        :ScaledOperator,
        :AddedOperator,
        :ComposedOperator,
        :InvertedOperator,
        :AdjointOperator,
        :TransposedOperator,
        :AddedScalarOperator,
        :ComposedScalarOperator,
        :InvertedScalarOperator,
        :has_tensor_outer_mul_fast,
        :tensor_outer_mul_fast!,
        :getcache,
        :update_cache,
        :adopt_cache,
    )

    for name in owner_public_names
        @test isdefined(SciMLOperators, name)
        @test !Base.isexported(SciMLOperators, name)
        @static if isdefined(Base, :ispublic)
            @test Base.ispublic(SciMLOperators, name)
        end

        @static if isdefined(Base.Docs, :hasdoc)
            @test Base.Docs.hasdoc(SciMLOperators, name)
        else
            doc = sprint(
                show,
                MIME"text/plain"(),
                Base.Docs.doc(Base.Docs.Binding(SciMLOperators, name)),
            )
            @test !occursin("No documentation found", doc)
        end
    end
end

mutable struct GenericDiagonalOperator{T} <: SciMLOperators.AbstractSciMLOperator{T}
    diagonal::Vector{T}
    scale::T
end

Base.size(L::GenericDiagonalOperator) = (length(L.diagonal), length(L.diagonal))
Base.:*(L::GenericDiagonalOperator, v::AbstractVector) = L.scale .* L.diagonal .* v
Base.convert(::Type{AbstractMatrix}, L::GenericDiagonalOperator) = Diagonal(L.scale .* L.diagonal)

function LinearAlgebra.mul!(w::AbstractVector, L::GenericDiagonalOperator, v::AbstractVector)
    w .= L.scale .* L.diagonal .* v
    return w
end

function LinearAlgebra.mul!(
        w::AbstractVector, L::GenericDiagonalOperator, v::AbstractVector, α, β
    )
    w .= α .* L.scale .* L.diagonal .* v .+ β .* w
    return w
end

SciMLOperators.islinear(::GenericDiagonalOperator) = true
SciMLOperators.isconvertible(::GenericDiagonalOperator) = true
SciMLOperators.has_concretization(::GenericDiagonalOperator) = true
SciMLOperators.isconstant(::GenericDiagonalOperator) = false

function SciMLOperators.update_coefficients(
        L::GenericDiagonalOperator, u, p, t; scale = p
    )
    return GenericDiagonalOperator(copy(L.diagonal), scale)
end

function SciMLOperators.update_coefficients!(
        L::GenericDiagonalOperator, u, p, t; scale = p
    )
    L.scale = scale
    return nothing
end

@testset "AbstractSciMLOperator generic interface" begin
    L = GenericDiagonalOperator([2.0, 3.0], 1.0)
    v = [4.0, 5.0]
    w = [7.0, 11.0]

    @test size(L) == (2, 2)
    @test issquare(L)
    @test islinear(L)
    @test !isconstant(L)
    @test isconvertible(L)
    @test has_concretization(L)
    @test has_mul(L)
    @test has_mul!(L)
    @test !has_ldiv(L)
    @test !has_ldiv!(L)
    @test iscached(L)
    @test cache_operator(L, v) === L
    @test concretize(L) == Diagonal([2.0, 3.0])

    updated = update_coefficients(L, nothing, 4.0, 0.0)
    @test updated !== L
    @test updated * v == [32.0, 60.0]
    @test L * v == [8.0, 15.0]
    @test L(v, nothing, 4.0, 0.0) == [32.0, 60.0]

    @test update_coefficients!(L, nothing, 5.0, 0.0) === nothing
    @test L * v == [40.0, 75.0]

    L(w, v, nothing, 2.0, 0.0)
    @test w == [16.0, 30.0]

    L(w, v, nothing, 3.0, 0.0, 2.0, 0.5)
    @test w == [56.0, 105.0]
end

mutable struct GenericWOperator <: SciMLOperators.AbstractWOperator{Float64}
    matrix::Matrix{Float64}
    stale::Bool
end

Base.size(W::GenericWOperator) = size(W.matrix)
Base.:*(W::GenericWOperator, v::AbstractVector) = W.matrix * v
function LinearAlgebra.mul!(w::AbstractVector, W::GenericWOperator, v::AbstractVector)
    mul!(w, W.matrix, v)
    return w
end
function LinearAlgebra.mul!(
        w::AbstractVector, W::GenericWOperator, v::AbstractVector, α, β
    )
    mul!(w, W.matrix, v, α, β)
    return w
end
SciMLOperators.jacobian_stale(W::GenericWOperator) = W.stale
function SciMLOperators.mark_jacobian_updated!(W::GenericWOperator)
    W.stale = true
    return W
end
function SciMLOperators.mark_jacobian_current!(W::GenericWOperator)
    W.stale = false
    return W
end

@testset "AbstractWOperator generic interface" begin
    W = GenericWOperator([2.0 0.0; 0.0 3.0], true)
    v = [4.0, 5.0]
    w = zeros(2)

    @test size(W) == (2, 2)
    @test has_mul!(W)
    @test W * v == [8.0, 15.0]
    @test mul!(w, W, v) === w
    @test w == [8.0, 15.0]
    @test mul!(w, W, v, 2.0, 0.5) === w
    @test w == [20.0, 37.5]
    @test jacobian_stale(W)
    @test mark_jacobian_current!(W) === W
    @test !jacobian_stale(W)
    @test mark_jacobian_updated!(W) === W
    @test jacobian_stale(W)
end

mutable struct GenericScalarOperator <: SciMLOperators.AbstractSciMLScalarOperator{Float64}
    value::Float64
end

Base.convert(::Type{Number}, L::GenericScalarOperator) = L.value
SciMLOperators.isconstant(::GenericScalarOperator) = false
SciMLOperators.has_ldiv(L::GenericScalarOperator) = !iszero(L.value)
SciMLOperators.has_ldiv!(L::GenericScalarOperator) = !iszero(L.value)

function SciMLOperators.update_coefficients(
        L::GenericScalarOperator, u, p, t; scale = p
    )
    return GenericScalarOperator(scale)
end

function SciMLOperators.update_coefficients!(
        L::GenericScalarOperator, u, p, t; scale = p
    )
    L.value = scale
    return nothing
end

@testset "AbstractSciMLScalarOperator generic interface" begin
    L = GenericScalarOperator(2.0)
    v = [4.0, 5.0]
    w = [7.0, 11.0]

    @test size(L) == ()
    @test islinear(L)
    @test !isconstant(L)
    @test has_mul(L)
    @test has_mul!(L)
    @test has_ldiv(L)
    @test has_ldiv!(L)
    @test has_concretization(L)
    @test concretize(L) == 2.0
    @test L * v == [8.0, 10.0]
    @test mul!(copy(w), L, v) == [8.0, 10.0]

    updated = update_coefficients(L, nothing, 3.0, 0.0)
    @test updated !== L
    @test updated * v == [12.0, 15.0]
    @test L(v, nothing, 4.0, 0.0) == [16.0, 20.0]

    @test update_coefficients!(L, nothing, 5.0, 0.0) === nothing
    @test L * v == [20.0, 25.0]
    L(w, v, nothing, 3.0, 0.0)
    @test w == [12.0, 15.0]
end

# A `WOperator` used to answer `true` here regardless of what it held, so one over a
# matrix-free Jacobian claimed a concrete form it cannot produce and callers guarding on
# the trait still threw from `convert`.
# See https://github.com/SciML/LinearSolve.jl/issues/1236.
@testset "has_concretization follows a WOperator's Jacobian" begin
    n = 6
    J = rand(n, n)
    fj(v, u, p, t) = J * v
    fj(w, v, u, p, t) = mul!(w, J, v)
    Jfree = FunctionOperator(fj, zeros(n), zeros(n); islinear = true)

    Wfree = SciMLOperators.WOperator{true}(I, 0.1, Jfree, zeros(n))
    Wdense = SciMLOperators.WOperator{true}(I, 0.1, J, zeros(n))

    @test !has_concretization(Wfree)
    @test has_concretization(Wdense)

    # The trait has to agree with what `convert` will actually do.
    @test_throws MethodError convert(AbstractMatrix, Wfree)
    @test convert(AbstractMatrix, Wdense) ≈ J - I / 0.1
end

struct OutOfPlaceDiag <: SciMLOperators.AbstractSciMLOperator{Float64}
    d::Vector{Float64}
end
struct InPlaceDiag <: SciMLOperators.AbstractSciMLOperator{Float64}
    d::Vector{Float64}
end
const CustomDiag = Union{OutOfPlaceDiag, InPlaceDiag}
Base.size(L::CustomDiag) = (length(L.d), length(L.d))
Base.:*(L::CustomDiag, v::AbstractVecOrMat) = L.d .* v
function LinearAlgebra.mul!(w::AbstractVecOrMat, L::CustomDiag, v::AbstractVecOrMat)
    return w .= L.d .* v
end
function LinearAlgebra.mul!(w::AbstractVecOrMat, L::CustomDiag, v::AbstractVecOrMat, α, β)
    return w .= α .* L.d .* v .+ β .* w
end
SciMLOperators.isconstant(::CustomDiag) = false
function SciMLOperators.update_coefficients(L::OutOfPlaceDiag, u, p, t; kwargs...)
    return OutOfPlaceDiag(t .* [1.0, 2.0])
end
function SciMLOperators.update_coefficients!(L::InPlaceDiag, u, p, t; kwargs...)
    L.d .= t .* [1.0, 2.0]
    return nothing
end

@testset "TensorSumOperator with custom stateful leaves" begin
    v = [1.0, 2.0, 3.0, 4.0]
    w0 = [4.0, 3.0, 2.0, 1.0]
    α, β = 0.7, 0.3
    expected = [4.0, 14.0, 12.0, 28.0]

    for (T, stored) in ((OutOfPlaceDiag, [1.0, 2.0]), (InPlaceDiag, [3.0, 6.0]))
        leaf = T([1.0, 2.0])
        L = kronsum(Matrix(1.0I, 2, 2), leaf)
        for Lt in (L, cache_operator(L, v))
            w = zeros(4)
            Lt(w, v, v, nothing, 3.0)
            @test w == expected

            w = copy(w0)
            Lt(w, v, v, nothing, 3.0, α, β)
            @test w ≈ α * expected + β * w0
        end
        @test leaf.d == stored
    end
end
