using SciMLOperators, LinearAlgebra, SparseArrays
using ArrayInterface
using Random

using SciMLOperators: IdentityOperator,
    NullOperator,
    ScaledOperator,
    AddedOperator,
    ComposedOperator,
    AddedScalarOperator,
    AdjointOperator,
    TransposedOperator,
    InvertedOperator, AbstractAdjointVecOrMat,
    AbstractTransposedVecOrMat, getops,
    cache_operator, AbstractSciMLOperator

Random.seed!(0)
N = 8
K = 12

@testset "eltype on operator types" begin
    # `eltype` must work on the type, not just on an instance: the previous
    # `::Type{AbstractSciMLOperator{T}}` signature matched only the abstract type
    # itself, so concrete operator types fell through to `Base.eltype(::Type) = Any`.
    Ar = MatrixOperator(rand(N, N))
    Ac = MatrixOperator(rand(ComplexF64, N, N))

    for op in (Ar, Ac, ScalarOperator(rand()), IdentityOperator(N), Ar + Ac, Ar * Ar)
        @test eltype(typeof(op)) === eltype(op)
        @test eltype(typeof(op)) !== Any
    end

    @test eltype(typeof(Ar)) === Float64
    @test eltype(typeof(Ar + Ac)) === ComplexF64
end

@testset "IdentityOperator" begin
    A = rand(N, N) |> MatrixOperator
    u = rand(N, K)
    v = rand(N, K)
    w = zeros(N, K)
    p = nothing
    t = 0
    α = rand()
    β = rand()
    Id = IdentityOperator(N)

    @test issquare(Id)
    @test islinear(Id)
    @test convert(AbstractMatrix, Id) == Matrix(I, N, N)

    _Id = one(A)
    @test _Id isa IdentityOperator
    @test size(_Id) == (N, N)

    @test iscached(Id)
    @test size(Id) == (N, N)
    @test Id' isa IdentityOperator
    @test isconstant(Id)
    @test !ArrayInterface.issingular(Id)
    @test_throws MethodError resize!(Id, N)

    for op in (*, \)
        @test op(Id, u) ≈ u
    end

    # Test with new interface - same update and action vector
    @test Id(u, u, p, t) ≈ u

    # Test with different vectors for update and action
    @test Id(v, u, p, t) ≈ v

    # Test in-place operation
    copy!(w, zeros(N, K))
    Id(w, v, u, p, t)
    @test w ≈ v

    # Test in-place with scaling
    copy!(w, rand(N, K))
    orig_w = copy(w)
    Id(w, v, u, p, t, α, β)
    @test w ≈ α * v + β * orig_w

    # Original tests
    v = rand(N, K)
    @test mul!(v, Id, u) ≈ u
    v = rand(N, K)
    w_orig = copy(v)
    @test mul!(v, Id, u, α, β) ≈ α * (I * u) + β * w_orig

    v = rand(N, K)
    @test ldiv!(v, Id, u) ≈ u
    v = copy(u)
    @test ldiv!(Id, u) ≈ v

    # Wrong-length destination must throw and must not resize the caller's buffer
    v1 = rand(N)
    for w_bad in (zeros(N - 1), zeros(N + 1))
        w_len = length(w_bad)
        @test_throws DimensionMismatch mul!(w_bad, Id, v1)
        @test length(w_bad) == w_len
        @test_throws DimensionMismatch ldiv!(w_bad, Id, v1)
        @test length(w_bad) == w_len
        @test_throws DimensionMismatch Id(w_bad, v1, v1, p, t)
        @test length(w_bad) == w_len
    end

    for op in (*, ∘)
        @test op(Id, A) isa MatrixOperator
        @test op(A, Id) isa MatrixOperator
    end
end

@testset "NullOperator" begin
    A = rand(N, N) |> MatrixOperator
    B = rand(N + 3, N + 2) |> MatrixOperator
    C = rand(N, N + 3) |> MatrixOperator
    u = rand(N, K)
    v = rand(N, K)
    w = zeros(N, K)
    p = nothing
    t = 0
    α = rand()
    β = rand()
    Z = NullOperator(N)

    @test issquare(Z)
    @test islinear(Z)
    @test isconstant(Z)
    @test_throws MethodError resize!(Z, N)
    @test convert(AbstractMatrix, Z) == zeros(size(Z))

    _Z = zero(A)
    @test _Z isa NullOperator
    @test size(_Z) == (N, N)

    @test iscached(Z)
    @test size(Z) == (N, N)
    @test Z' isa NullOperator
    @test size(Z') == (N, N)

    @test Z * u ≈ zero(u)

    # Test with new interface - same update and action vector
    @test Z(u, u, p, t) ≈ zero(u)

    # Test with different vectors for update and action
    @test Z(v, u, p, t) ≈ zero(v)

    # Test in-place operation
    copy!(w, ones(N, K))
    Z(w, v, u, p, t)
    @test w ≈ zero(v)

    # Test in-place with scaling
    copy!(w, rand(N, K))
    orig_w = copy(w)
    Z(w, v, u, p, t, α, β)
    @test w ≈ β * orig_w

    # Original tests
    v = rand(N, K)
    @test mul!(v, Z, u) ≈ zero(u)
    v = rand(N, K)
    w_orig = copy(v)
    @test mul!(v, Z, u, α, β) ≈ α * (0 * u) + β * w_orig

    # β = 0 must ignore destination contents (BLAS semantics)
    v = rand(N, K)
    w_nan = fill(NaN, N, K)
    w_zero = zeros(N, K)
    mul!(w_nan, Z, v, 2.0, 0.0)
    mul!(w_zero, Z, v, 2.0, 0.0)
    @test w_nan == w_zero
    w_nan = fill(NaN, N, K)
    w_zero = zeros(N, K)
    Z(w_nan, v, u, p, t, 2.0, 0.0)
    Z(w_zero, v, u, p, t, 2.0, 0.0)
    @test w_nan == w_zero

    for op in (*, ∘)
        @test op(Z, A) isa NullOperator
        @test op(A, Z) isa NullOperator
    end
    for op in (+, -)
        @test op(Z, A) isa MatrixOperator
        @test op(A, Z) isa MatrixOperator
    end

    Zrect = NullOperator(N + 2, N)
    urect = rand(N, K)
    wrect = zeros(N + 2, K)

    @test !issquare(Zrect)
    @test !issymmetric(Zrect)
    @test !ishermitian(Zrect)
    @test size(Zrect) == (N + 2, N)
    @test convert(AbstractMatrix, Zrect) == zeros(Bool, size(Zrect))
    @test size(Zrect') == (N, N + 2)
    @test size(transpose(Zrect)) == (N, N + 2)

    @test Zrect * urect ≈ zero(wrect)
    @test Zrect(urect, urect, p, t) ≈ zero(wrect)

    copy!(wrect, ones(N + 2, K))
    Zrect(wrect, urect, urect, p, t)
    @test wrect ≈ zero(wrect)

    copy!(wrect, rand(N + 2, K))
    orig_wrect = copy(wrect)
    Zrect(wrect, urect, urect, p, t, α, β)
    @test wrect ≈ β * orig_wrect

    @test mul!(wrect, Zrect, urect) ≈ zero(wrect)
    copy!(wrect, rand(N + 2, K))
    orig_wrect = copy(wrect)
    @test mul!(wrect, Zrect, urect, α, β) ≈ β * orig_wrect

    @test size(Zrect * C) == (N + 2, N + 3)
    @test size(B * Zrect) == (N + 3, N)
    @test size(Zrect ∘ C) == (N + 2, N + 3)
    @test size(B ∘ Zrect) == (N + 3, N)
end

@testset "BlockDiagonalOperator" begin
    A = rand(3, 2)
    B = rand(4, 5)
    L = BlockDiagonalOperator(MatrixOperator(A), MatrixOperator(B))
    Lmat = [A zeros(3, 5); zeros(4, 2) B]
    v = rand(7, K)
    u = rand(7, K)
    w = zeros(7, K)
    p = nothing
    t = 0
    α = rand()
    β = rand()

    @test size(L) == (7, 7)
    @test islinear(L)
    @test isconstant(L)
    @test convert(AbstractMatrix, L) ≈ Lmat
    @test BlockDiagonalOperator(A, B) isa BlockDiagonalOperator

    @test L * v ≈ Lmat * v
    @test L(v, u, p, t) ≈ Lmat * v

    mul!(w, L, v)
    @test w ≈ Lmat * v

    copy!(w, rand(7, K))
    orig_w = copy(w)
    mul!(w, L, v, α, β)
    @test w ≈ α * Lmat * v + β * orig_w

    copy!(w, zeros(7, K))
    L(w, v, u, p, t)
    @test w ≈ Lmat * v

    copy!(w, rand(7, K))
    orig_w = copy(w)
    L(w, v, u, p, t, α, β)
    @test w ≈ α * Lmat * v + β * orig_w

    x = rand(7)
    @test L * x ≈ Lmat * x
    @test convert(AbstractMatrix, L') ≈ Lmat'
    @test convert(AbstractMatrix, transpose(L)) ≈ transpose(Lmat)
end

@testset "Unary +/-" begin
    A = MatrixOperator(rand(N, N))
    v = rand(N, K)

    # Test unary +
    @test +A === A

    # Test unary - on constant MatrixOperator (simplified to MatrixOperator)
    minusA = -A
    @test minusA isa ScaledOperator
    @test minusA * v ≈ -A.A * v
    @test eltype(minusA.λ) == eltype(A.A)
end

@testset "Division by a number" begin
    A = MatrixOperator(rand(ComplexF32, N, N))
    B = MatrixOperator(rand(ComplexF32, N, N))
    v = rand(ComplexF32, N, K)

    # As for arrays, an integer divisor keeps the precision and a Float64 one promotes
    for (op, M) in ((A / 2, A.A / 2), (2 \ A, 2 \ A.A), ((A + B) / 2, (A.A + B.A) / 2))
        @test eltype(op) == ComplexF32
        @test op * v ≈ M * v
    end
    @test eltype(A / 2.0) == ComplexF64
end

@testset "ScaledOperator" begin
    A = rand(N, N)
    D = Diagonal(rand(N))
    u = rand(N, K)       # Update vector
    v = rand(N, K)       # Action vector
    w = zeros(N, K)      # Output vector
    p = nothing
    t = 0
    α = rand()
    β = rand()
    a = rand()
    b = rand()

    op = ScaledOperator(α, MatrixOperator(A))

    @test op isa ScaledOperator
    @test isconstant(op)
    @test iscached(op)
    @test issquare(op)
    @test islinear(op)

    @test α * A * v ≈ op * v
    @test (β * op) * v ≈ β * α * A * v

    # Test with new interface - same vector for update and action
    @test op(u, u, p, t) ≈ α * A * u

    # Test with different vectors for update and action
    @test op(v, u, p, t) ≈ α * A * v

    # Test in-place operation
    copy!(w, zeros(N, K))
    op(w, v, u, p, t)
    @test w ≈ α * A * v

    # Test in-place with scaling
    copy!(w, rand(N, K))
    orig_w = copy(w)
    op(w, v, u, p, t, a, b)
    @test w ≈ a * (α * A * v) + b * orig_w

    opF = factorize(op)

    @test opF isa ScaledOperator
    @test isconstant(opF)
    @test iscached(opF)

    @test α * A ≈ convert(AbstractMatrix, op) ≈ convert(AbstractMatrix, opF)

    w = rand(N, K)
    @test mul!(w, op, v) ≈ α * A * v
    w = rand(N, K)
    w_orig = copy(w)
    @test mul!(w, op, v, a, b) ≈ a * (α * A * v) + b * w_orig

    op = ScaledOperator(α, MatrixOperator(D))
    w = rand(N, K)
    @test ldiv!(v, op, w) ≈ (α * D) \ w
    w = copy(v)
    @test ldiv!(op, w) ≈ (α * D) \ v

    # Zero scale: β = 0 must ignore destination contents (BLAS semantics)
    op0 = ScaledOperator(0.0, MatrixOperator(A))
    v = rand(N, K)
    w_nan = fill(NaN, N, K)
    w_zero = zeros(N, K)
    mul!(w_nan, op0, v, 2.0, 0.0)
    mul!(w_zero, op0, v, 2.0, 0.0)
    @test w_nan == w_zero
end

@testset "AddedOperator" begin
    A = rand(N, N) |> MatrixOperator
    B = rand(N, N) |> MatrixOperator
    C = rand(N, N) |> MatrixOperator
    α = rand()
    β = rand()
    u = rand(N, K)       # Update vector
    v = rand(N, K)       # Action vector
    w = zeros(N, K)      # Output vector
    p = nothing
    t = 0

    for op in (+, -)
        op1 = op(A, B)
        op2 = op(α * A, B)
        op3 = op(A, β * B)
        op4 = op(α * A, β * B)

        @test op1 isa AddedOperator
        @test op2 isa AddedOperator
        @test op3 isa AddedOperator
        @test op4 isa AddedOperator

        @test isconstant(op1)
        @test isconstant(op2)
        @test isconstant(op3)
        @test isconstant(op4)

        @test op1 * u ≈ op(A * u, B * u)
        @test op2 * u ≈ op(α * A * u, B * u)
        @test op3 * u ≈ op(A * u, β * B * u)
        @test op4 * u ≈ op(α * A * u, β * B * u)

        # Test new interface - combined case
        @test op1(u, u, p, t) ≈ op(A * u, B * u)
        @test op2(u, u, p, t) ≈ op(α * A * u, B * u)
        @test op3(u, u, p, t) ≈ op(A * u, β * B * u)
        @test op4(u, u, p, t) ≈ op(α * A * u, β * B * u)

        # Test new interface - separate vectors
        @test op1(v, u, p, t) ≈ op(A * v, B * v)
        @test op2(v, u, p, t) ≈ op(α * A * v, B * v)
        @test op3(v, u, p, t) ≈ op(A * v, β * B * v)
        @test op4(v, u, p, t) ≈ op(α * A * v, β * B * v)

        # Test in-place operation
        copy!(w, zeros(N, K))
        op1(w, v, u, p, t)
        @test w ≈ op(A * v, B * v)

        # Test in-place with scaling
        copy!(w, rand(N, K))
        orig_w = copy(w)
        op1(w, v, u, p, t, α, β)
        @test w ≈ α * op(A * v, B * v) + β * orig_w
    end

    op = AddedOperator(A, B)
    @test iscached(op)

    v = rand(N, K)
    @test mul!(v, op, u) ≈ (A + B) * u
    v = rand(N, K)
    w_orig = copy(v)
    @test mul!(v, op, u, α, β) ≈ α * (A + B) * u + β * w_orig

    # β = 0 must ignore destination contents (BLAS semantics)
    v = rand(N, K)
    w_nan = fill(NaN, N, K)
    w_zero = zeros(N, K)
    mul!(w_nan, op, v, 2.0, 0.0)
    mul!(w_zero, op, v, 2.0, 0.0)
    @test w_nan == w_zero

    # Test flattening of nested AddedOperators via direct constructor
    A = MatrixOperator(rand(N, N))
    B = MatrixOperator(rand(N, N))
    C = MatrixOperator(rand(N, N))

    # Create nested structure: (A + B) is an AddedOperator
    AB = A + B
    @test AB isa AddedOperator

    # When we create AddedOperator((AB, C)), it should flatten
    L = AddedOperator((AB, C))
    @test L isa AddedOperator
    @test length(L.ops) == 3  # Should have A, B, C (not AB and C)
    @test all(op -> !isa(op, AddedOperator), L.ops)

    # Verify correctness
    test_vec = rand(N, K)
    @test L * test_vec ≈ (A + B + C) * test_vec

    ## Time-Dependent Coefficients
    for T in (Float32, Float64, ComplexF32, ComplexF64)
        N = 100
        A = sprand(T, N, N, 2 / N)

        func1(a, u, p, t) = t
        func2(a, u, p, t) = t^2
        func3(a, u, p, t) = t^3
        func4(a, u, p, t) = t^4
        func5(a, u, p, t) = t^5

        O1 = MatrixOperator(A) + ScalarOperator(0.0, func1) * MatrixOperator(A) + ScalarOperator(0.0, func2) * MatrixOperator(A)

        O2 = MatrixOperator(A) + ScalarOperator(0.0, func3) * MatrixOperator(A) + ScalarOperator(0.0, func4) * MatrixOperator(A)

        O3 = MatrixOperator(A) + ScalarOperator(0.0, func5) * MatrixOperator(A)

        Op = -1im * (O1 - O2)

        @test length(Op.ops) == length(O1.ops) + length(O2.ops)
        @inferred Op + O3
    end
end

@testset "AddedOperator cache sharing" begin
    v = rand(N)
    nbuf(cache) = length(unique(objectid, [b for b in cache if b !== nothing]))
    # `getcache`, not `op.cache`: a wrapper such as `ScaledOperator` has no cache field and
    # reports the one belonging to the operator it wraps.
    nbuffers(L) = nbuf([b for op in L.ops for b in SciMLOperators.getcache(op)])

    # Summands with interchangeable caches reuse one set of buffers.
    C1 = MatrixOperator(rand(N, N)) * MatrixOperator(rand(N, N))
    C2 = MatrixOperator(rand(N, N)) * MatrixOperator(rand(N, N))
    L = cache_operator(C1 + C2, v)

    @test nbuffers(L) == 2                          # 4 without sharing
    @test L.ops[1].cache[1] !== L.ops[1].cache[2]   # slots live at once stay distinct
    @test L * v ≈ C1 * v + C2 * v
    @test mul!(zeros(N), L, v) ≈ C1 * v + C2 * v
    @test (@inferred cache_operator(C1 + C2, v)) isa AddedOperator

    # Setup allocates one cache, not one per summand: a summand takes an earlier one's
    # buffers outright rather than allocating its own and discarding them. Without that,
    # this grows by a full cache for every extra summand.
    let n = 4096, vn = rand(n)
        mk(M) = sum(
            ntuple(
                _ -> MatrixOperator(sprand(n, n, 1 / n)) * MatrixOperator(sprand(n, n, 1 / n)),
                M
            )
        )
        setup(M) = (Lm = mk(M); cache_operator(Lm, vn); @allocated cache_operator(Lm, vn))
        @test setup(8) < 2 * setup(2)
    end

    # Caches whose slots differ in eltype are never interchanged, even though both
    # summands are `ComposedOperator{ComplexF64}` of the same shape — `cache_self` takes
    # each slot's eltype from the inner factor, not from the composite.
    Ar = MatrixOperator(rand(N, N)) * MatrixOperator(rand(ComplexF64, N, N))
    Ac = MatrixOperator(rand(ComplexF64, N, N)) * MatrixOperator(rand(N, N))
    Lm = cache_operator(Ar + Ac, v)

    @test eltype(Ar) === eltype(Ac) === ComplexF64
    @test eltype(Lm.ops[1].cache[1]) === ComplexF64
    @test eltype(Lm.ops[2].cache[1]) === Float64

    # A square TensorProductOperator aliases cache slot 5 onto slot 1; sharing keeps it.
    T = TensorProductOperator(MatrixOperator(rand(2, 2)), MatrixOperator(rand(4, 4)))
    vt = rand(8)
    Lt = cache_operator(T + T, vt)

    @test Lt.ops[2].cache[1] === Lt.ops[1].cache[1]
    @test Lt.ops[2].cache[1] === Lt.ops[2].cache[5]
    @test nbuffers(Lt) == nbuf(cache_operator(T, vt).cache)   # two summands, one set
    @test mul!(zeros(8), Lt, vt) ≈ 2 * (T * vt)

    # A wrapper holding no scratch of its own reports and replaces the cache of the operator
    # it wraps. `A - B` lowers to `AddedOperator(A, -B)` with `-B` a `ScaledOperator`, so
    # without this the commonest sum of all would share nothing.
    @test nbuffers(cache_operator(2.0 * C1 + 3.0 * C2, v)) == 2   # 4 without forwarding
    @test nbuffers(cache_operator(C1 - C2, v)) == 2               # 4 without forwarding
    @test mul!(zeros(N), cache_operator(C1 - C2, v), v) ≈ C1 * v - C2 * v

    let C = cache_operator(C1, v)
        @test SciMLOperators.getcache(AdjointOperator(C)) === SciMLOperators.getcache(C)
    end

    # A tensor product whose factors are themselves composite shares as one with plain
    # factors does. Its `cache_internals` used to re-run `cache_self` whenever any factor
    # was uncached — the state `cache_operator` calls it in — discarding a donated cache.
    Tc() = TensorProductOperator(
        MatrixOperator(rand(2, 2)) * MatrixOperator(rand(2, 2)),
        MatrixOperator(rand(4, 4)) * MatrixOperator(rand(4, 4))
    )
    T1, T2 = Tc(), Tc()
    Lc = cache_operator(T1 + T2, vt)

    @test Lc.ops[1].cache[1] === Lc.ops[2].cache[1]
    @test mul!(zeros(8), Lc, vt) ≈ T1 * vt + T2 * vt

    # Which slots alias each other is part of the layout, so a cache that folds two slots
    # into one buffer is not interchangeable with one that keeps them apart, even when
    # every slot matches in type and size.
    let a = rand(4), b = rand(4)
        @test SciMLOperators._slots_match((a, a), (b, b))
        @test !SciMLOperators._slots_match((a, a), (rand(4), rand(4)))
        @test !SciMLOperators._slots_match((a, b), (b, b))
    end
end

@testset "ComposedOperator" begin
    A = rand(N, N)
    B = rand(N, N)
    C = rand(N, N)
    u = rand(N, K)       # Update vector
    v = rand(N, K)       # Action vector
    w = zeros(N, K)      # Output vector
    p = nothing
    t = 0
    α = rand()
    β = rand()

    ABCmulu = (A * B * C) * u
    ABCdivu = (A * B * C) \ u

    op = ∘(MatrixOperator.((A, B, C))...)

    @test op isa ComposedOperator
    @test isconstant(op)

    @test *(op.ops...) isa ComposedOperator
    @test issquare(op)
    @test islinear(op)

    opF = factorize(op)

    @test opF isa ComposedOperator
    @test isconstant(opF)
    @test issquare(opF)
    @test islinear(opF)

    @test ABCmulu ≈ op * u
    @test ABCdivu ≈ op \ u ≈ opF \ u

    # Test new interface - combined case
    @test op(u, u, p, t) ≈ ABCmulu

    # Test new interface - separate vectors
    @test op(v, u, p, t) ≈ (A * B * C) * v

    @test !iscached(op)
    op = cache_operator(op, u)
    @test iscached(op)

    # Test in-place operation with new interface
    copy!(w, zeros(N, K))
    op(w, v, u, p, t)
    @test w ≈ (A * B * C) * v

    # Test in-place with scaling with new interface
    copy!(w, rand(N, K))
    orig_w = copy(w)
    op(w, v, u, p, t, α, β)
    @test w ≈ α * ((A * B * C) * v) + β * orig_w

    # Original tests
    v = rand(N, K)
    @test mul!(v, op, u) ≈ ABCmulu
    v = rand(N, K)
    w_orig = copy(v)
    @test mul!(v, op, u, α, β) ≈ α * ABCmulu + β * w_orig

    A = rand(N) |> Diagonal
    B = rand(N) |> Diagonal
    C = rand(N) |> Diagonal

    op = ∘(MatrixOperator.((A, B, C))...)
    @test !iscached(op)
    op = cache_operator(op, u)
    @test iscached(op)
    v = rand(N, K)
    @test ldiv!(v, op, u) ≈ (A * B * C) \ u
    v = copy(u)
    @test ldiv!(op, u) ≈ (A * B * C) \ v

    # ensure composedoperators doesn't nest
    A = MatrixOperator(rand(N, N))
    L = A * (A * A) * A
    @test L isa ComposedOperator
    for op in L.ops
        @test !isa(op, ComposedOperator)
    end

    # Test caching of composed operator when inner ops do not support Base.:*
    # ComposedOperator caching was modified in PR # 174
    inner_op = qr(MatrixOperator(rand(N, N)))
    op = inner_op * factorize(MatrixOperator(rand(N, N)))
    @test !iscached(op)
    @test_nowarn op = cache_operator(op, rand(N))
    @test iscached(op)
    u = rand(N)
    @test ldiv!(rand(N), op, u) ≈ op \ u
end

@testset "ComposedOperator update_func once" begin
    update_count = Ref(0)
    λ = ScalarOperator(0.0; update_func = (a, u, p, t) -> (update_count[] += 1; t))
    A = rand(N, N)
    B = rand(N, N)
    L = cache_operator((λ * MatrixOperator(A)) * MatrixOperator(B), zeros(N))
    u = rand(N)
    v = rand(N)
    w = zeros(N)
    p = nothing
    t = 1.7
    α = 2.3
    β = 0.4

    expected4 = (t * A) * (B * v)
    update_count[] = 0
    fill!(w, 0)
    L(w, v, u, p, t)
    @test update_count[] == 1
    @test w ≈ expected4
    @test convert(Number, L.ops[1].λ) == t

    expected5 = α * expected4 + β * ones(N)
    update_count[] = 0
    fill!(w, 1)
    L(w, v, u, p, t, α, β)
    @test update_count[] == 1
    @test w ≈ expected5
    @test convert(Number, L.ops[1].λ) == t
end

@testset "ComposedOperator shared coefficient matrix" begin
    function shared_composition(v)
        M = Matrix{Float64}(I, 2, 2)
        update_count = Ref(0)
        function setcoef!(A, u, p, t)
            update_count[] += 1
            A[1, 1] = A[2, 2] = t
            return nothing
        end
        A = MatrixOperator(M; update_func! = setcoef!)
        B = MatrixOperator(M)
        return cache_operator(A * B, v), update_count
    end

    v = [1.0, 2.0]
    L, update_count = shared_composition(v)
    w = copy(v)
    L(w, v, v, nothing, 2.0)
    @test w == [4.0, 8.0]
    @test update_count[] == 1

    Ls, scaled_update_count = shared_composition(v)
    ws = copy(v)
    Ls(ws, v, v, nothing, 2.0, 0.5, 0.25)
    @test ws == [2.25, 4.5]
    @test scaled_update_count[] == 1
end

struct TimeDiagonal <: AbstractSciMLOperator{Float64}
    D::Diagonal{Float64, Vector{Float64}}
    updates::Base.RefValue{Int}
end

Base.size(::TimeDiagonal) = (2, 2)
Base.:*(L::TimeDiagonal, v::AbstractVecOrMat) = L.D * v
LinearAlgebra.mul!(w::AbstractVecOrMat, L::TimeDiagonal, v::AbstractVecOrMat) =
    mul!(w, L.D, v)
LinearAlgebra.mul!(w::AbstractVecOrMat, L::TimeDiagonal, v::AbstractVecOrMat, α, β) =
    mul!(w, L.D, v, α, β)
SciMLOperators.isconstant(::TimeDiagonal) = false

function SciMLOperators.update_coefficients(L::TimeDiagonal, u, p, t; rate = 2.0, kwargs...)
    L.updates[] += 1
    return TimeDiagonal(Diagonal([t, rate * t]), L.updates)
end

struct CallableTimeDiagonal <: AbstractSciMLOperator{Float64}
    L::TimeDiagonal
end

Base.size(L::CallableTimeDiagonal) = size(L.L)
SciMLOperators.isconstant(::CallableTimeDiagonal) = false

function (L::CallableTimeDiagonal)(w, v, u, p, t, α = true, β = false; kwargs...)
    return mul!(w, update_coefficients(L.L, u, p, t; kwargs...), v, α, β)
end

@testset "ComposedOperator replacement coefficient updates" begin
    updates = Ref(0)
    D = TimeDiagonal(Diagonal([1.0, 2.0]), updates)
    S = kronsum(Matrix{Float64}(I, 2, 2), D)
    M = MatrixOperator(2 * Matrix{Float64}(I, 4, 4))
    M2 = MatrixOperator(2 * Matrix{Float64}(I, 2, 2))

    for (name, factor, matrix, diag) in (
            ("Kronecker sum", S, M, [4.0, 10.0, 4.0, 10.0]),
            ("added Kronecker sum", S + M, M, [6.0, 12.0, 6.0, 12.0]),
            ("scaled Kronecker sum", 2S, M, [8.0, 20.0, 8.0, 20.0]),
            ("added callable factor", CallableTimeDiagonal(D) + M2, M2, [5.0, 11.0]),
            ("zero-scaled callable factor", ScalarOperator(0.0) * CallableTimeDiagonal(D), M2, zeros(2)),
        )
        @testset "$name" begin
            v = collect(1.0:length(diag))
            expected = 2 .* diag .* v
            for (side, op) in (("left", factor * matrix), ("right", matrix * factor))
                @testset "$side" begin
                    L = cache_operator(op, v)
                    w = copy(v)
                    updates[] = 0
                    L(w, v, v, nothing, 3.0; rate = 3.0)
                    @test w == expected
                    @test updates[] == 1

                    copyto!(w, v)
                    updates[] = 0
                    L(w, v, v, nothing, 3.0, 0.5, 0.25; rate = 3.0)
                    @test w == 0.5 .* expected + 0.25 .* v
                    @test updates[] == 1
                end
            end
        end
    end
end

struct RecursiveMatrixFactor{O} <: AbstractSciMLOperator{Float64}
    op::O
end

Base.size(L::RecursiveMatrixFactor) = size(L.op)
SciMLOperators.getops(L::RecursiveMatrixFactor) = (L.op,)
SciMLOperators.has_right_mul!(L::RecursiveMatrixFactor) = has_right_mul!(L.op)
LinearAlgebra.mul!(w::AbstractVecOrMat, L::RecursiveMatrixFactor, v::AbstractVecOrMat, args...) =
    mul!(w, L.op, v, args...)
LinearAlgebra.mul!(w::AbstractVecOrMat, v::AbstractVecOrMat, L::RecursiveMatrixFactor, args...) =
    mul!(w, v, L.op, args...)

@testset "ComposedOperator callable fallback" begin
    function changing_factor(M, updates)
        function setcoef!(A, u, p, t)
            updates[] += 1
            A[1, 1] = A[2, 2] = t
            return nothing
        end
        return RecursiveMatrixFactor(MatrixOperator(M; update_func! = setcoef!))
    end

    v = [1.0, 2.0]
    for left in (true, false), args in ((), (0.5, 0.25))
        M = Matrix{Float64}(I, 2, 2)
        A = changing_factor(M, Ref(0))
        B = MatrixOperator(M)
        L = cache_operator(left ? A * B : B * A, v)
        w = copy(v)
        L(w, v, v, nothing, 2.0, args...)
        @test w == (isempty(args) ? [4.0, 8.0] : [2.25, 4.5])
    end

    A = RecursiveMatrixFactor(MatrixOperator(Diagonal([2.0, 3.0])))
    B = MatrixOperator(Diagonal([1.0, 2.0]))
    @test mul!(copy(v), TransposedOperator(A), v, 0.5, 0.25) == [1.25, 3.5]
    for wrapper in (AdjointOperator, TransposedOperator)
        D = wrapper(A)
        for op in (D * B, B * D), args in ((), (0.5, 0.25))
            L = cache_operator(op, v)
            w = copy(v)
            L(w, v, v, nothing, 2.0, args...)
            @test w == (isempty(args) ? [2.0, 12.0] : [1.25, 6.5])
        end
    end

    v = ones(4)
    for mixed in (false, true), args in ((), (0.5, 0.25))
        mutations, replacements = Ref(0), Ref(0)
        A = mixed ? TimeDiagonal(Diagonal(ones(2)), replacements) : Diagonal(ones(2))
        B = changing_factor(Matrix{Float64}(I, 2, 2), mutations)
        L = cache_operator(kronsum(A, B) * MatrixOperator(Diagonal(fill(2.0, 4))), v)
        w = copy(v)
        L(w, v, v, nothing, 2.0, args...; rate = 1.0)
        expected = mixed ? 8.0 : 6.0
        @test w == fill(isempty(args) ? expected : 0.5 * expected + 0.25, 4)
        @test mutations[] == (isempty(args) ? 1 : 2)
        @test replacements[] == Int(mixed)
    end
end

@testset "ComposedOperator nested callable fallback" begin
    v = [1.0, 2.0]
    unit = MatrixOperator(Diagonal(ones(2)))
    for (wrap, coefficient) in (
                (identity, 6.0),
                (op -> 2.0 * op, 12.0),
                (op -> op + unit, 7.0),
                (op -> unit + op, 7.0),
            ), args in ((), (0.5, 0.25))
        A_coeff = Diagonal(ones(2))
        B_coeff = Diagonal(ones(2))
        A = MatrixOperator(
            A_coeff; update_func! = (M, u, p, t) -> (M.diag .= B_coeff.diag .+ 1)
        )
        B = MatrixOperator(B_coeff; update_func! = (M, u, p, t) -> fill!(M.diag, t))
        function overwrite_shared!(w, v, u, p, t)
            fill!(B_coeff.diag, 5.0)
            return copyto!(w, v)
        end
        C = FunctionOperator(overwrite_shared!, v, v; u = v, isinplace = true, outofplace = false)
        L = cache_operator(ComposedOperator(wrap(A * B), C), v)
        w = copy(v)
        L(w, v, v, nothing, 2.0, args...)
        expected = isempty(args) ? coefficient : 0.5 * coefficient + 0.25
        @test w == expected .* v
        @test A_coeff.diag == [3.0, 3.0]
        @test B_coeff.diag == [2.0, 2.0]
    end
end

@testset "ComposedOperator multiple coefficient updates" begin
    v = [1.0, 2.0]
    function check(L, expected, args; p = nothing, t = 2.0)
        w = [4.0, 8.0]
        @test L(w, v, v, p, t, args...) === w
        @test w == (isempty(args) ? expected : 0.5 .* expected .+ 0.25 .* [4.0, 8.0])
    end
    function shared_pair()
        M = Diagonal(ones(2))
        A = MatrixOperator(M; update_func! = (M, u, p, t) -> fill!(M.diag, t))
        B = MatrixOperator(M; update_func! = (M, u, p, t) -> fill!(M.diag, 2t))
        return A, B
    end

    @testset "$(isempty(args) ? "4-arg" : "6-arg")" for args in ((), (0.5, 0.25))
        A, B = shared_pair()
        check(cache_operator(A * B, v), 8.0 .* v, args)

        A, B = shared_pair()
        C = MatrixOperator(Diagonal([3.0, 5.0]))
        check(cache_operator((A + B) * C, v), [18.0, 60.0], args)

        p = (diag = ones(2),)
        A = MatrixOperator(Diagonal(ones(2)); update_func! = (M, u, p, t) -> (M.diag .= p.diag .+ 1))
        B = MatrixOperator(
            Diagonal(ones(2)); update_func! = (M, u, p, t) -> (M.diag .= fill!(p.diag, t))
        )
        L = cache_operator(A * B, v)
        for t in (2.0, 3.0)
            check(L, (t + 1) * t .* v, args; p, t)
        end
    end
end

@testset "ComposedOperator single update keeps callable kernels" begin
    @testset "row destination $name" for (name, scalar, coefficient) in (
                ("plain", nothing, 1.0),
                ("constant scaled", ScalarOperator(3.0), 3.0),
                ("updated scaled", ScalarOperator(0.0; update_func = (a, u, p, t) -> t), 2.0),
            ), args in ((), (0.5, 0.25))
        A = [1.0 2.0]
        B = reshape([3.0, 4.0], 2, 1)
        v = reshape([1.0, 2.0, 3.0], 1, 3)
        t = 2.0
        update_count = Ref(0)
        left = MatrixOperator(copy(A); update_func! = (M, u, p, t) -> (update_count[] += 1; nothing))
        isnothing(scalar) || (left = scalar * left)
        L = cache_operator(left * MatrixOperator(B), v)
        expected = vec(coefficient * (A * B * v))
        isempty(args) || (expected = 0.5 * expected .+ 0.25 * 4.0)
        for buffer in (fill(4.0, 3), view(fill(4.0, 4), 1:3))
            w = transpose(buffer)
            update_count[] = 0
            @test L(w, v, v, nothing, t, args...) === w
            @test buffer == expected
            if isnothing(scalar) || isconstant(scalar)
                @test update_count[] == 1
            end
        end
    end

    @testset "zero scaling $(isempty(args) ? "4-arg" : "6-arg")" for args in ((), (0.5, 0.25))
        A = [1.0 2.0; 3.0 4.0]
        v = [NaN 1.0; 2.0 3.0]
        λ = ScalarOperator(1.0; update_func = (a, u, p, t) -> 0.0)
        M = MatrixOperator(A)
        L = cache_operator((λ * (M * M)) * M, v)
        w = fill(4.0, 2, 2)
        expected = 0.0 .* (A * (A * (A * v)))
        isempty(args) || (expected = 0.5 .* expected .+ 0.25 .* w)
        @test L(w, v, v, nothing, 1.0, args...) === w
        @test isequal(w, expected)
    end

    @testset "transposed matrix destination" begin
        rng = MersenneTwister(1)
        A1, A2, B = (randn(rng, N, N) for _ in 1:3)
        v = randn(rng, N, K)
        L = cache_operator((MatrixOperator(A1) + MatrixOperator(A2)) * MatrixOperator(B), v)
        w = transpose(zeros(K, N))
        @test L(w, v, v, nothing, 0.0) === w
        Bv = B * v
        expected = transpose(zeros(K, N))
        mul!(expected, A1, Bv)
        mul!(expected, A2, Bv, true, true)
        @test w == expected
    end
end

@testset "rectangular and single-factor ComposedOperator 5-arg mul!" begin
    rng = MersenneTwister(2)
    α, β = 2.0, 3.0
    v = randn(rng, 5, 2)
    for dims in ((3, 5), (5, 5), (3, 4, 5), (3, 4, 6, 5), (7, 4, 6, 5))
        mats = [randn(rng, dims[i], dims[i + 1]) for i in 1:(length(dims) - 1)]
        dense = foldl(*, mats)
        for x in (v, v[:, 1])
            L = cache_operator(ComposedOperator(MatrixOperator.(mats)...), x)
            w0 = randn(rng, dims[1], size(x)[2:end]...)

            # repeated, as the first call may resize the cache
            for _ in 1:2
                @test mul!(copy(w0), L, x) ≈ dense * x
                @test mul!(copy(w0), L, x, α, β) ≈ α * (dense * x) + β * w0
                w = copy(w0)
                L(w, x, x, nothing, 0.0, α, β)
                @test w ≈ α * (dense * x) + β * w0
            end
            for zero_β in (false, 0.0)
                @test mul!(fill(NaN, size(w0)), L, x, α, zero_β) ≈ α * (dense * x)
                w = fill(NaN, size(w0))
                L(w, x, x, nothing, 0.0, α, zero_β)
                @test w ≈ α * (dense * x)
            end
        end
    end

    # one factor: `w` is not saved in the cache, which has the eltype of `v`
    x = ones(Float32, 5)
    L = cache_operator(ComposedOperator(MatrixOperator(ones(3, 5))), x)
    @test mul!(fill(1.0e40, 3), L, x, 2.0, 3.0) ≈ fill(3.0e40, 3)
end

@testset "update_coefficients type stability" begin
    u = rand(N)
    p = nothing
    t = 1.0
    α = ScalarOperator(1.0; update_func = (a, u, p, t) -> t)
    A = MatrixOperator(rand(N, N))
    Lcomp = (α * A) * A
    @test Lcomp isa ComposedOperator
    @inferred update_coefficients(Lcomp, u, p, t)

    α2 = ScalarOperator(1.0; update_func = (a, u, p, t) -> t)
    A2 = MatrixOperator(rand(2, 2))
    B2 = MatrixOperator(rand(3, 3))
    Ltsr = TensorProductOperator(α2 * A2, B2)
    @test Ltsr isa TensorProductOperator
    @inferred update_coefficients(Ltsr, rand(2 * 3), p, t)

    α3 = ScalarOperator(1.0; update_func = (a, u, p, t) -> t)
    A3 = MatrixOperator(rand(2, 2))
    B3 = MatrixOperator(rand(3, 3))
    Lsum = TensorSumOperator(α3 * A3, B3)
    @test Lsum isa TensorSumOperator
    @inferred update_coefficients(Lsum, rand(2 * 3), p, t)

    α4 = ScalarOperator(1.0; update_func = (a, u, p, t) -> t)
    β4 = ScalarOperator(2.0; update_func = (a, u, p, t) -> t + 1)
    Ladd = α4 + β4
    @test Ladd isa AddedScalarOperator
    @inferred update_coefficients(Ladd, u, p, t)
end

@testset "has_concretization composites" begin
    A = MatrixOperator(rand(N, N))
    B = MatrixOperator(rand(N, N))
    F = FunctionOperator(
        (du, u, p, t) -> copyto!(du, u),
        zeros(N),
        zeros(N);
        isinplace = true,
        T = Float64,
        islinear = true
    )

    @test has_concretization(A)
    @test has_concretization(2A)
    @test has_concretization(A + B)
    @test has_concretization(A * B)
    @test has_concretization(inv(A))
    @test !has_concretization(F)
    @test !has_concretization(F * A)
    @test !has_concretization(A + F)
    @test !ishermitian(F * A)
end

@testset "Adjoint, Transpose" begin
    for (
            op,
            LType,
            VType,
        ) in (
            (adjoint, AdjointOperator, AbstractAdjointVecOrMat),
            (transpose, TransposedOperator, AbstractTransposedVecOrMat),
        )
        A = rand(N, N)
        D = Bidiagonal(rand(N, N), :L)
        u = rand(N, K)       # Update vector
        v = rand(N, K)       # Action vector
        w = zeros(N, K)      # Output vector
        p = nothing
        t = 0
        α = rand()
        β = rand()
        a = rand()
        b = rand()

        At = op(A)
        Dt = op(D)

        @test issquare(At)
        @test issquare(Dt)

        @test islinear(At)
        @test islinear(Dt)

        AA = MatrixOperator(A)
        DD = MatrixOperator(D)

        AAt = LType(AA)
        DDt = LType(DD)

        @test isconstant(AAt)
        @test isconstant(DDt)

        @test AAt.L === AA
        @test op(u) isa VType
    end
end

@testset "Multiplication and division from the right" begin
    # Adjoint and transposed operators, applied to adjoint and transposed arrays
    for (op, LType) in ((adjoint, AdjointOperator), (transpose, TransposedOperator))
        A = rand(ComplexF64, N, N)
        D = Bidiagonal(rand(ComplexF64, N, N), :L)
        u = rand(ComplexF64, N, K)
        α = rand(ComplexF64)
        β = rand(ComplexF64)

        AAt = LType(MatrixOperator(A))
        DDt = LType(MatrixOperator(D))

        @test op(u) * AAt ≈ op(A * u)
        @test op(u) / AAt ≈ op(A \ u)

        v = rand(ComplexF64, N, K)
        @test mul!(op(v), op(u), AAt) ≈ op(A * u)
        v = rand(ComplexF64, N, K)
        w_orig = copy(v)
        @test mul!(op(v), op(u), AAt, α, β) ≈ α * op(A * u) + β * op(w_orig)

        v = rand(ComplexF64, N, K)
        @test ldiv!(op(v), op(u), DDt) ≈ op(D \ u)
        v = copy(u)
        @test ldiv!(op(u), DDt) ≈ op(D \ v)

        # Called as a function, also for a matrix-free operator with an adjoint but no transpose
        F = FunctionOperator(
            (w, v, u, p, t) -> mul!(w, A, v), zeros(ComplexF64, N), zeros(ComplexF64, N);
            op_adjoint = (w, v, u, p, t) -> mul!(w, A', v), isinplace = true, islinear = true
        )
        x = rand(ComplexF64, N)
        w = rand(ComplexF64, N)
        for L in (AAt, LType(F))
            @test L(x, nothing, nothing, 0.0) ≈ op(A) * x
            @test L(copy(w), x, nothing, nothing, 0.0) ≈ op(A) * x
            @test L(copy(w), x, nothing, nothing, 0.0, α, β) ≈ α * op(A) * x + β * w
        end
        @test has_right_mul!(AAt)
        @test !has_right_mul!(LType(F))
    end

    A = rand(ComplexF64, N, N)
    B = sprand(ComplexF64, N, N, 0.5)
    u = rand(ComplexF64, N, N)
    α = rand(ComplexF64)
    β = rand(ComplexF64)
    allocs(v, u, L, α, β) = @allocated mul!(v, u, L, α, β)

    # MatrixOperator with an adjoint or transposed destination, also a row vector
    for op in (adjoint, transpose)
        v = rand(ComplexF64, N, N)
        @test mul!(op(copy(v)), MatrixOperator(B), op(u)) ≈ B * op(u)
        @test mul!(op(copy(v)), MatrixOperator(B), op(u), α, β) ≈ α * B * op(u) + β * op(v)
        @test mul!(op(zeros(Int, 3)), MatrixOperator([1 2]), [2 1 4; 3 2 1]) == [8 5 6]
        @test mul!(op(ones(Int, 3)), MatrixOperator([1 2]), [2 1 4; 3 2 1], 2, 3) == [19 13 15]
    end

    for L in (
            MatrixOperator(A),
            MatrixOperator(B),
            (1 + 2im) * MatrixOperator(B),
            MatrixOperator(A) + 2 * MatrixOperator(B),
            MatrixOperator(A) * MatrixOperator(B),
            ScalarOperator(2im) * (MatrixOperator(B') * MatrixOperator(B)) + MatrixOperator(A),
            # with an IdentityOperator
            MatrixOperator(B) + 2.0,
            AdjointOperator(MatrixOperator(A) * MatrixOperator(B)),
            TransposedOperator(MatrixOperator(B)),
            # through the generic fallback (L' u')'
            TensorProductOperator(rand(ComplexF64, 2, 2), rand(ComplexF64, 4, 4)),
        )
        L = cache_operator(L, u)
        M = convert(AbstractMatrix, L)

        v = rand(ComplexF64, N, N)
        @test mul!(copy(v), u, L) ≈ u * M
        @test mul!(copy(v), u, L, α, β) ≈ α * u * M + β * v
        # Before Julia 1.12, LinearAlgebra's five-argument mul! of dense matrices allocates
        if !(L isa TensorProductOperator) && VERSION >= v"1.12"
            @test allocs(v, u, L, α, β) == 0
        end

        for op in (adjoint, transpose)
            @test mul!(op(copy(v)), op(u), L) ≈ op(u) * M
            @test mul!(op(copy(v)), op(u), L, α, β) ≈ α * op(u) * M + β * op(v)
        end

        # more rows than the cache was set up for
        L isa TensorProductOperator && continue
        uK = rand(ComplexF64, K, N)
        vK = rand(ComplexF64, K, N)
        @test mul!(copy(vK), uK, L, α, β) ≈ α * uK * M + β * vK
    end

    @test mul!(copy(u), u, NullOperator(N), α, β) ≈ β * u
    @test has_right_mul!(MatrixOperator(A) * (2.0 * MatrixOperator(B) + IdentityOperator(N)))

    # Row vectors. F acts as A only on vectors, and has an adjoint but no transpose.
    x = rand(ComplexF64, N)
    F = FunctionOperator(
        (w, v, u, p, t) -> mul!(w, A, v), zeros(ComplexF64, N), zeros(ComplexF64, N);
        op_adjoint = (w, v, u, p, t) -> mul!(w, A', v), isinplace = true, islinear = true
    )
    @test !has_right_mul!(MatrixOperator(B) + F)
    for (L, M) in (
            (MatrixOperator(B) * MatrixOperator(A), B * A),
            (F, A),
            (MatrixOperator(B) + F, B + A),
            (MatrixOperator(B) * F, B * A),
            (F * MatrixOperator(B), A * B),
        )
        L = cache_operator(L, x)
        # Only an operator that multiplies from the right takes mixed wrappers
        for opx in (adjoint, transpose), opy in (adjoint, transpose)
            (opx === opy || has_right_mul!(L)) || continue
            y = rand(ComplexF64, N)
            @test mul!(opy(copy(y)), opx(x), L) ≈ opx(x) * M
            @test mul!(opy(copy(y)), opx(x), L, α, β) ≈ α * opx(x) * M + β * opy(y)
        end
    end

    # G maps real vectors to complex ones, and its adjoint complex vectors to real ones
    G = FunctionOperator(
        (w::Vector{ComplexF64}, v::Vector{Float64}, u, p, t) -> mul!(w, A, v), zeros(N), zeros(ComplexF64, N);
        op_adjoint = (w::Vector{Float64}, v::Vector{ComplexF64}, u, p, t) -> (w .= real.(A' * v)),
        isinplace = true, islinear = true
    )
    # with a real or a complex second factor
    for R in (rand(N, N), rand(ComplexF64, N, N))
        L = cache_operator(G * MatrixOperator(R), zeros(N))
        M = real.(A' * x)' * R
        y = rand(eltype(R), N)
        @test mul!(copy(y)', x', L) ≈ M
        @test mul!(copy(y)', x', L, 2.0, -3.0) ≈ 2 * M - 3 * y'
    end

    # With β = 0, a complex matrix-free transpose writes into an uninitialized destination
    Ab, xb = Complex{BigFloat}.(A), Complex{BigFloat}.(x)
    fb(w, v, u, p, t, a = true, b = false) = mul!(w, Ab, v, a, b)
    fbt(w, v, u, p, t, a = true, b = false) = mul!(w, Ab', v, a, b)
    Fb = FunctionOperator(fb, xb, xb; op_adjoint = fbt, islinear = true, u = xb, t = 0.0)
    @test mul!(similar(xb), transpose(Fb), xb, α, 0) ≈ α * transpose(Ab) * xb
    @test transpose(Fb)(similar(xb), xb, xb, nothing, 0.0, α, 0) ≈ α * transpose(Ab) * xb

    # Sums of Bool products are integers, without a cache, with an Int one and with a Bool one
    P = MatrixOperator(ones(Bool, 2, 2))
    for L in (P * P, cache_operator(P * P, zeros(Int, 2)), cache_operator(P * P, ones(Bool, 2)))
        for (u, v) in ((ones(Bool, 2, 2), ones(Int, 2, 2)), (ones(Bool, 2)', ones(Int, 2)'), (transpose(ones(Bool, 2)), transpose(ones(Int, 2))))
            @test mul!(copy(v), u, L) == fill(4, size(v))
            @test mul!(copy(v), u, L, 2, 3) == fill(11, size(v))
        end
    end

    # Plain-vector destination with a single-column MatrixOperator
    L1 = MatrixOperator(reshape([2.0], 1, 1))
    u1 = ones(2)
    v1 = zeros(2)
    @test mul!(v1, u1, L1) === v1
    @test v1 == [2.0, 2.0]
    @test mul!(v1, u1, L1, 2.0, 3.0) === v1
    @test v1 == [10.0, 10.0]
    L31 = MatrixOperator(reshape([1.0, 2.0, 3.0], 3, 1))
    u23 = [1.0 2.0 3.0; 4.0 5.0 6.0]
    v2 = zeros(2)
    @test mul!(v2, u23, L31) === v2
    @test v2 == [14.0, 32.0]
    @test mul!(v2, u23, L31, 2.0, 3.0) === v2
    @test v2 == [70.0, 160.0]

    # Row vectors reach the sparse kernels, thousands of times faster than the generic ones
    S = MatrixOperator(spdiagm(-1 => rand(4095), 0 => rand(4096), 1 => rand(4095)))
    xs = rand(4096)
    ys = rand(4096)
    for op in (adjoint, transpose)
        kernel = minimum(@elapsed(mul!(ys, op(S.A), xs, 2.0, 1.0)) for _ in 1:5)
        @test minimum(@elapsed(mul!(op(ys), op(xs), S)) for _ in 1:5) < 10 * kernel
        @test minimum(@elapsed(mul!(op(ys), op(xs), S, 2.0, 1.0)) for _ in 1:5) < 10 * kernel
    end

    # Wrapped matrix batches preserve the wrapper through ComposedOperator scratch
    wrapped_allocs3(V, U, L, op) = @allocated mul!(op(V), op(U), L)
    wrapped_allocs5(V, U, L, α, β, op) = @allocated mul!(op(V), op(U), L, α, β)
    for (S1, S2, Ur, αr, βr) in (
            (
                sprand(512, 448, 0.02),
                sprand(448, 384, 0.02),
                rand(512, 32),
                2.0,
                3.0,
            ),
            (
                sprand(ComplexF64, 128, 112, 0.05),
                sprand(ComplexF64, 112, 96, 0.05),
                rand(ComplexF64, 128, 16),
                α,
                β,
            ),
        )
        T = promote_type(eltype(S1), eltype(S2), eltype(Ur))
        Lr = cache_operator(MatrixOperator(S1) * MatrixOperator(S2), Ur)
        Vr = fill(one(T), size(S2, 2), size(Ur, 2))
        tmpr = similar(Ur, T, size(S1, 2), size(Ur, 2))
        Vref = copy(Vr)
        for op in (adjoint, transpose)
            mul!(op(Vr), op(Ur), Lr)
            mul!(tmpr, op(S1), Ur)
            mul!(Vref, op(S2), tmpr)
            @test op(Vr) ≈ op(Vref)
            @test wrapped_allocs3(Vr, Ur, Lr, op) == 0

            fill!(Vr, one(T))
            fill!(Vref, one(T))
            mul!(op(Vr), op(Ur), Lr, αr, βr)
            mul!(tmpr, op(S1), Ur)
            mul!(Vref, op(S2), tmpr, op(αr), op(βr))
            @test op(Vr) ≈ op(Vref)
            @test wrapped_allocs5(Vr, Ur, Lr, αr, βr, op) == 0

            # Larger batch than the cache was built for still computes the right result
            Ur_big = rand(T, size(S1, 1), size(Ur, 2) + 8)
            Vr_big = fill(one(T), size(S2, 2), size(Ur_big, 2))
            tmp_big = similar(Ur_big, T, size(S1, 2), size(Ur_big, 2))
            Vref_big = copy(Vr_big)
            mul!(op(Vr_big), op(Ur_big), Lr, αr, βr)
            mul!(tmp_big, op(S1), Ur_big)
            mul!(Vref_big, op(S2), tmp_big, op(αr), op(βr))
            @test op(Vr_big) ≈ op(Vref_big)
        end
    end

    # Two-factor sparse composition on wrapped rectangular batches reaches the sparse kernels
    SS = cache_operator(S * S, rand(4096, 64))
    Us = rand(4096, 64)
    Vs = fill(1.0, 4096, 64)
    tmps = similar(Us)
    Vrefs = copy(Vs)
    for op in (adjoint, transpose)
        mul!(tmps, op(S.A), Us)
        mul!(Vrefs, op(S.A), tmps, 2.0, 1.0)
        mul!(op(Vs), op(Us), SS)
        mul!(op(Vs), op(Us), SS, 2.0, 1.0)
        kernel = minimum(@elapsed((mul!(tmps, op(S.A), Us); mul!(Vrefs, op(S.A), tmps, 2.0, 1.0))) for _ in 1:5)
        @test minimum(@elapsed(mul!(op(Vs), op(Us), SS)) for _ in 1:5) < 10 * kernel
        @test minimum(@elapsed(mul!(op(Vs), op(Us), SS, 2.0, 1.0)) for _ in 1:5) < 10 * kernel
    end
end

@testset "InvertedOperator" begin
    s = rand(N)
    D = Diagonal(s) |> MatrixOperator
    Di = InvertedOperator(D)
    u = rand(N)       # Update vector
    v = rand(N)       # Action vector
    w = zeros(N)      # Output vector
    p = nothing
    t = 0
    α = rand()
    β = rand()

    @test !iscached(Di)
    Di = cache_operator(Di, u)
    @test isconstant(Di)
    @test iscached(Di)

    @test issquare(Di)
    @test islinear(Di)

    @test Di * u ≈ u ./ s

    # Test new interface - same vectors
    @test Di(u, u, p, t) ≈ u ./ s

    # Test new interface - separate vectors
    @test Di(v, u, p, t) ≈ v ./ s

    # Test in-place operation
    copy!(w, zeros(N))
    Di(w, v, u, p, t)
    @test w ≈ v ./ s

    # Test in-place with scaling
    copy!(w, rand(N))
    orig_w = copy(w)
    Di(w, v, u, p, t, α, β)
    @test w ≈ α * (v ./ s) + β * orig_w

    # Original tests
    v = rand(N)
    @test mul!(v, Di, u) ≈ u ./ s
    v = rand(N)
    w_orig = copy(v)
    @test mul!(v, Di, u, α, β) ≈ α * (u ./ s) + β * w_orig

    @test Di \ u ≈ u .* s
    v = rand(N)
    @test ldiv!(v, Di, u) ≈ u .* s
    v = copy(u)
    @test ldiv!(Di, u) ≈ v .* s
end
