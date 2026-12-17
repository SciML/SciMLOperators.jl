using SciMLOperators, Random, SparseArrays, Test, LinearAlgebra
using SciMLOperators: IdentityOperator,
    NullOperator,
    ScaledOperator,
    AddedOperator,
    ComposedOperator,
    cache_operator,
    _has_single_composed_update

function apply_op!(H, w, v, u, p, t, args::Vararg{Any, N}) where {N}
    H(w, v, u, p, t, args...)
    return nothing
end

test_apply_noalloc(H, w, v, u, p, t) = @test (@allocations apply_op!(H, w, v, u, p, t)) == 0

struct AllocTestDiagonal <: SciMLOperators.AbstractSciMLOperator{Float64}
    diagonal::Diagonal{Float64, Vector{Float64}}
end

Base.size(L::AllocTestDiagonal) = size(L.diagonal)
LinearAlgebra.mul!(w::AbstractVecOrMat, L::AllocTestDiagonal, v::AbstractVecOrMat, args...) =
    mul!(w, L.diagonal, v, args...)
function SciMLOperators.update_coefficients!(L::AllocTestDiagonal, u, p, t; kwargs...)
    fill!(L.diagonal.diag, t)
    return nothing
end

function test_custom_composition(L, w, v, args::Vararg{Any, N}) where {N}
    apply_op!(L, w, v, v, nothing, 2.0, args...)
    copyto!(w, v)
    @test (@allocated apply_op!(L, w, v, v, nothing, 2.0, args...)) == 0
    @test w == (isempty(args) ? 8v : 4.25v)
    return nothing
end

function count_updates!(L, w, v, u, p, t, count, args::Vararg{Any, N}) where {N}
    count[] = 0
    L(w, v, u, p, t, args...)
    return count[]
end

function cached_call_allocations(L, w, v, u, p, t, args::Vararg{Any, N}) where {N}
    L(w, v, u, p, t, args...)
    update_coefficients!(L, u, p, t)
    update = @allocated update_coefficients!(L, u, p, t)
    call = @allocated L(w, v, u, p, t, args...)
    eligible = @allocations _has_single_composed_update(L)
    return (; update, call, eligible)
end

@testset "Allocations Check" begin
    Random.seed!(0)
    N = 8
    K = 12
    A = rand(N, N) |> MatrixOperator
    B = rand(N, N) |> MatrixOperator
    u = rand(N, K)       # Update vector
    v = rand(N, K)       # Action vector
    w = zeros(N, K)      # Output vector
    p = ()
    t = 0
    op = AddedOperator(A, B)

    apply_op!(op, w, v, u, p, t) # Warm up
    if VERSION < v"1.10" || VERSION >= v"1.11"
        test_apply_noalloc(op, w, v, u, p, t)
    else
        # Julia 1.10 has a known allocation issue with AddedOperator
        @test (@allocations apply_op!(op, w, v, u, p, t)) == 2
    end

    for T in (Float32, Float64, ComplexF32, ComplexF64)
        N = 100
        A1_sparse = MatrixOperator(sprand(T, N, N, 5 / N))
        A2_sparse = MatrixOperator(sprand(T, N, N, 5 / N))
        A3_sparse = MatrixOperator(sprand(T, N, N, 5 / N))

        A1_dense = MatrixOperator(rand(T, N, N))
        A2_dense = MatrixOperator(rand(T, N, N))
        A3_dense = MatrixOperator(rand(T, N, N))

        coeff1(a, u, p, t) = sin(p.ω * t)
        coeff2(a, u, p, t) = cos(p.ω * t)
        coeff3(a, u, p, t) = sin(p.ω * t) * cos(p.ω * t)

        c1 = ScalarOperator(rand(T), coeff1)
        c2 = ScalarOperator(rand(T), coeff2)
        c3 = ScalarOperator(rand(T), coeff3)

        H_sparse = c1 * A1_sparse + c2 * A2_sparse + c3 * A3_sparse
        H_dense = c1 * A1_dense + c2 * A2_dense + c3 * A3_dense

        u = rand(T, N)
        v = rand(T, N)
        w = similar(u)
        p = (ω = 0.1,)
        t = 0.1

        apply_op!(H_sparse, w, v, u, p, t) # Warm up
        apply_op!(H_dense, w, v, u, p, t) # Warm up
        test_apply_noalloc(H_sparse, w, v, u, p, t)
        test_apply_noalloc(H_dense, w, v, u, p, t)
    end

    # Test ComposedOperator allocations (PR #316)
    # Before the fix, tuple splatting caused many allocations.
    # After the fix, we should have minimal allocations (Julia 1.11 has 1, earlier versions have 0).
    @testset "ComposedOperator minimal allocations" begin
        N = 100

        # Create operators for composition
        A1 = MatrixOperator(rand(N, N))
        A2 = MatrixOperator(rand(N, N))
        A3 = MatrixOperator(rand(N, N))

        # Create ComposedOperator
        L = A1 * A2 * A3

        # Set up cache
        v = rand(N)
        w = similar(v)
        L = cache_operator(L, v)

        u = rand(N)
        p = nothing
        t = 0.0

        # Warm up
        mul!(w, L, v)
        L(w, v, u, p, t)

        # Test mul! - should have minimal allocations
        # Julia 1.11 has a known minor allocation issue (1 allocation)
        # Earlier versions should have 0 allocations
        allocs_mul = @allocations mul!(w, L, v)
        @test allocs_mul <= 1

        # Test operator call - should have minimal allocations
        allocs_call = @allocations L(w, v, u, p, t)
        @test allocs_call <= 1

        # Test with matrices
        K = 5
        V = rand(N, K)
        W = similar(V)
        L_mat = cache_operator(A1 * A2 * A3, V)

        # Warm up
        mul!(W, L_mat, V)
        L_mat(W, V, u, p, t)

        # Test with matrices - should have minimal allocations
        allocs_mul_mat = @allocations mul!(W, L_mat, V)
        @test allocs_mul_mat <= 1

        allocs_call_mat = @allocations L_mat(W, V, u, p, t)
        @test allocs_call_mat <= 1
    end

    @testset "Cached custom composition" begin
        v = collect(1.0:8.0)
        A, B, C = ntuple(_ -> AllocTestDiagonal(Diagonal(ones(8))), 3)
        L = cache_operator(A * B * C, v)
        test_custom_composition(L, copy(v), v)
        test_custom_composition(L, copy(v), v, 0.5, 0.25)
    end

    @testset "Wide composition update eligibility" begin
        N = 32
        n = 40
        count = Ref(0)
        A = MatrixOperator(
            Diagonal(ones(N)); update_func! = (D, u, p, t) -> begin
                count[] += 1
                fill!(D.diag, t)
            end
        )
        B = MatrixOperator(Diagonal(fill(1.01, N)))
        ops = (A, ntuple(_ -> B, n - 1)...)
        v = ones(N)
        w = zeros(N)
        u = v
        p = nothing
        t = 2.0

        product = cache_operator(ComposedOperator(ops...), v)
        sum_in_product = cache_operator(B * reduce(+, ops), v)
        cases = (
            (product, t * 1.01^(n - 1) .* v),
            (sum_in_product, 1.01 * (t + (n - 1) * 1.01) .* v),
        )

        for (L, exact) in cases, args in ((), (0.5, 0.25))
            fill!(w, 0)
            @test count_updates!(L, w, v, u, p, t, count, args...) == 1
            @test w ≈ (isempty(args) ? exact : first(args) * exact)
            allocations = cached_call_allocations(L, w, v, u, p, t, args...)
            @test allocations.eligible == 0
            # Coverage instrumentation changes the apply kernels' allocations.
            if Base.JLOptions().code_coverage == 0
                @test allocations.call <= allocations.update
            end
        end
    end

    # Test accepted_kwargs allocations (PR #313)
    # With Val(tuple), kwarg filtering should be compile-time with minimal allocations
    @testset "accepted_kwargs with Val" begin
        N = 50

        # Create a MatrixOperator with accepted_kwargs using Val for compile-time filtering
        J = rand(N, N)

        update_func! = (M, u, p, t; dtgamma = 1.0) -> begin
            M .= dtgamma .* J
            nothing
        end

        op = MatrixOperator(
            copy(J);
            update_func! = update_func!,
            accepted_kwargs = Val((:dtgamma,))  # Use Val for compile-time filtering
        )

        u = rand(N)
        p = nothing
        t = 0.0

        # Warm up
        update_coefficients!(op, u, p, t; dtgamma = 0.5)

        # Test that update_coefficients! with accepted_kwargs has minimal allocations
        # The Val approach significantly reduces allocations compared to plain tuples
        allocs_update = @allocations update_coefficients!(op, u, p, t; dtgamma = 0.5)
        @test allocs_update <= 6  # Some allocations may occur due to Julia version/kwarg handling

        # Test with different dtgamma values - should have similar behavior
        allocs_update2 = @allocations update_coefficients!(op, u, p, t; dtgamma = 1.0)
        @test allocs_update2 <= 6

        allocs_update3 = @allocations update_coefficients!(op, u, p, t; dtgamma = 2.0)
        @test allocs_update3 <= 6

        # Test operator application after update
        v = rand(N)
        w = similar(v)
        op(w, v, u, p, t; dtgamma = 0.5)  # Warm up
        allocs_call = @allocations op(w, v, u, p, t; dtgamma = 0.5)
        @test allocs_call <= 6
    end
end
