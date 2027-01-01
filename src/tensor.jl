#
TENSOR_PROD_DOC = """
Computes the lazy pairwise Kronecker product, or tensor product,
operator of `AbstractMatrix`, and `AbstractSciMLOperator` subtypes.
Calling `⊗(ops...)` is equivalent to `Base.kron(ops...)`. Fast
operator evaluation is performed without forming the full tensor
product operator.

```
TensorProductOperator(A, B) = A ⊗ B
TensorProductOperator(A, B, C) = A ⊗ B ⊗ C

(A ⊗ B)(v) = vec(B * reshape(v, M, N) * transpose(A))
```
where `M = size(B, 2)`, and `N = size(A, 2)`

# Arguments

  - `A`: Left tensor factor, an `AbstractMatrix` or
    `AbstractSciMLOperator`.
  - `B`: Right tensor factor, an `AbstractMatrix` or
    `AbstractSciMLOperator`.
  - `ops...`: Additional factors for the variadic constructor.

# Returns

A lazy `TensorProductOperator` with the product size and action. Applying it
does not form the full Kronecker matrix; `cache_operator` may be used before
repeated in-place multiplication.

# Interface Rules

The factors must have compatible matrix dimensions for the requested action.
The vector or batch input is interpreted using the tensor-product layout, and
the output has the same batch shape with the product leading dimension.
Use `convert(AbstractMatrix, L)` only when every factor supports eager
materialization.

# Errors

Application throws a dimension error when the input does not match the
product's leading dimension. Eager conversion throws when any factor lacks a
concrete matrix representation.

# Examples

```
using SciMLOperators, LinearAlgebra

# Create basic operators
A = rand(3, 3)
B = rand(4, 4)
A_op = MatrixOperator(A)
B_op = MatrixOperator(B)

# Create tensor product operator
T = SciMLOperators.⊗(A_op, B_op)

# Apply to a vector using the new interface
v = rand(3*4)    # Action vector
u = rand(3*4)    # Update vector
p = nothing
t = 0.0

# Out-of-place application
result = T(v, u, p, t)

# For in-place operations, need to cache the operator first
T_cached = cache_operator(T, v)

# In-place application
w = zeros(size(T, 1))
T_cached(w, v, u, p, t)

# In-place with scaling
w_orig = copy(w)
α = 2.0
β = 0.5
T_cached(w, v, u, p, t, α, β) # w = α*(T*v) + β*w_orig
```
"""

"""
$SIGNATURES

$TENSOR_PROD_DOC
"""
struct TensorProductOperator{T, O, C} <: AbstractSciMLOperator{T}
    ops::O
    cache::C

    function TensorProductOperator(
            ops::NTuple{
                2,
                Union{AbstractMatrix, AbstractSciMLOperator},
            },
            cache::Union{Tuple, Nothing}
        )
        T = reduce(_promote_operator_eltype, ops)

        return new{
            T,
            typeof(ops),
            typeof(cache),
        }(ops, cache)
    end
end

function TensorProductOperator(
        outer::Union{AbstractMatrix, AbstractSciMLOperator},
        inner::Union{AbstractMatrix, AbstractSciMLOperator};
        cache = nothing
    )
    outer = outer isa AbstractMatrix ? MatrixOperator(outer) : outer
    inner = inner isa AbstractMatrix ? MatrixOperator(inner) : inner

    return TensorProductOperator((outer, inner), cache)
end

# constructors
TensorProductOperator(ops...) = foldr(TensorProductOperator, ops)
TensorProductOperator(op::AbstractSciMLOperator) = op
TensorProductOperator(op::AbstractMatrix) = MatrixOperator(op)
function TensorProductOperator(ii1::IdentityOperator, ii2::IdentityOperator)
    return IdentityOperator(ii1.len * ii2.len)
end
function TensorProductOperator(ii::IdentityOperator, op::TensorProductOperator)
    left = TensorProductOperator(ii, op.ops[1])
    if op.ops[2] isa IdentityOperator
        # We call the main method to avoid recursion with the method below
        return TensorProductOperator((left, op.ops[2]), nothing)
    end
    return TensorProductOperator(left, op.ops[2])
end
function TensorProductOperator(op::TensorProductOperator, ii::IdentityOperator)
    right = TensorProductOperator(op.ops[2], ii)
    if op.ops[1] isa IdentityOperator
        # We call the main method to avoid recursion with the method above
        return TensorProductOperator((op.ops[1], right), nothing)
    end
    return TensorProductOperator(op.ops[1], right)
end

"""
$SIGNATURES

$TENSOR_PROD_DOC
"""
⊗(ops::Union{AbstractMatrix, AbstractSciMLOperator}...) = TensorProductOperator(ops...)

"""
$SIGNATURES

Construct a lazy representation of the Kronecker product `A ⊗ B`. One of the
two factors can be an `AbstractMatrix`, which is then promoted to a
`MatrixOperator` automatically. To avoid fallback to the generic
[`Base.kron`](@ref), at least one of `A` and `B` must be an
`AbstractSciMLOperator`.
"""
Base.kron(A::AbstractSciMLOperator, B::AbstractSciMLOperator) = TensorProductOperator(A, B)
Base.kron(A::AbstractMatrix, B::AbstractSciMLOperator) = TensorProductOperator(A, B)
Base.kron(A::AbstractSciMLOperator, B::AbstractMatrix) = TensorProductOperator(A, B)

Base.kron(ops::AbstractSciMLOperator...) = TensorProductOperator(ops...)

function Base.convert(::Type{AbstractMatrix}, L::TensorProductOperator)
    return kron(map(op -> convert(AbstractMatrix, op), L.ops)...)
end

#LinearAlgebra.opnorm(L::TensorProductOperator) = prod(opnorm, L.ops)

function Base.show(io::IO, L::TensorProductOperator)
    print(io, "(")
    show(io, L.ops[1])
    print(io, " ⊗ ")
    show(io, L.ops[2])
    return print(io, ")")
end
Base.size(L::TensorProductOperator) = mapreduce(size, .*, L.ops)

for op in (
        :adjoint,
        :transpose,
    )
    @eval function Base.$op(L::TensorProductOperator)
        return TensorProductOperator(
            map($op, L.ops)...;
            cache = issquare(L.ops[2]) ? L.cache : nothing
        )
    end
end
function Base.conj(L::TensorProductOperator)
    return TensorProductOperator(map(conj, L.ops)...; cache = L.cache)
end

function update_coefficients(L::TensorProductOperator, u, p, t; kwargs...)
    ops = map(op -> update_coefficients(op, u, p, t; kwargs...), L.ops)

    return @reset L.ops = ops
end

getops(L::TensorProductOperator) = L.ops
getcache(L::TensorProductOperator) = L.cache
adopt_cache(L::TensorProductOperator, cache, v) = cache_internals(update_cache(L, cache), v)

# Copy method to avoid aliasing
function Base.copy(L::TensorProductOperator)
    return TensorProductOperator(
        map(copy, L.ops),
        L.cache === nothing ? nothing : deepcopy(L.cache)
    )
end

islinear(L::TensorProductOperator) = mapreduce(islinear, &, L.ops)
isconvertible(::TensorProductOperator) = false
has_concretization(L::TensorProductOperator) = all(has_concretization, L.ops)
Base.iszero(L::TensorProductOperator) = mapreduce(iszero, |, L.ops)
has_adjoint(L::TensorProductOperator) = mapreduce(has_adjoint, &, L.ops)
has_mul(L::TensorProductOperator) = mapreduce(has_mul, &, L.ops)
has_mul!(L::TensorProductOperator) = mapreduce(has_mul!, &, L.ops)
has_ldiv(L::TensorProductOperator) = mapreduce(has_ldiv, &, L.ops)
has_ldiv!(L::TensorProductOperator) = mapreduce(has_ldiv!, &, L.ops)

factorize(L::TensorProductOperator) = TensorProductOperator(map(factorize, L.ops)...)

"""
$(TYPEDEF)

Lazy Kronecker sum operator.

# Arguments

  - `outer`: A square matrix or `AbstractSciMLOperator` representing the first
    term in `outer ⊗ I`.
  - `inner`: A square matrix or `AbstractSciMLOperator` representing the second
    term in `I ⊗ inner`.

# Fields

$(FIELDS)

# Interface Rules

`TensorSumOperator(outer, inner)` represents `outer ⊗ I + I ⊗ inner` without
eagerly forming the Kronecker products. Both input operators must be square.
The operator forwards state updates to `outer` and `inner`, and its cached
application stores the two tensor-product terms needed by `mul!`.

`isconvertible(::TensorSumOperator)` is `false` because eager fusion is not the
default algebra path, but `has_concretization(L)` is `true` when both operands
can be materialized.

# Examples

```julia
using LinearAlgebra, SciMLOperators

A = MatrixOperator([1.0 2.0; 3.0 4.0])
B = MatrixOperator(Diagonal([5.0, 6.0, 7.0]))
L = TensorSumOperator(A, B)

v = ones(6)
L * v == Matrix(L) * v
```
"""
struct TensorSumOperator{T, O, P} <: AbstractSciMLOperator{T}
    ops::O
    products::P

    function TensorSumOperator(
            ops::NTuple{2, Union{AbstractMatrix, AbstractSciMLOperator}},
            products::NTuple{2, AbstractSciMLOperator}
        )
        outer, inner = ops
        @assert issquare(outer)
        @assert issquare(inner)
        T = reduce(_promote_operator_eltype, ops)
        return new{T, typeof(ops), typeof(products)}(ops, products)
    end
end

function TensorSumOperator(
        outer::Union{AbstractMatrix, AbstractSciMLOperator},
        inner::Union{AbstractMatrix, AbstractSciMLOperator}
    )
    outer = outer isa AbstractMatrix ? MatrixOperator(outer) : outer
    inner = inner isa AbstractMatrix ? MatrixOperator(inner) : inner
    @assert issquare(outer)
    @assert issquare(inner)
    products = (
        TensorProductOperator(outer, IdentityOperator(size(inner, 1))),
        TensorProductOperator(IdentityOperator(size(outer, 1)), inner),
    )
    return TensorSumOperator((outer, inner), products)
end

"""
$SIGNATURES

Construct the lazy Kronecker sum `A ⊗ I + I ⊗ B`.

# Arguments

  - `A`: A square matrix or `AbstractSciMLOperator`.
  - `B`: A square matrix or `AbstractSciMLOperator`.

# Returns

A `TensorSumOperator` whose action is equivalent to
`kron(A, I(size(B, 1))) + kron(I(size(A, 1)), B)`.

# Interface Rules

Both inputs must be square. Matrix inputs are wrapped in `MatrixOperator` so
the returned object participates in the `AbstractSciMLOperator` update,
caching, multiplication, and trait interfaces.

# Examples

```julia
using LinearAlgebra, SciMLOperators

A = [1.0 2.0; 3.0 4.0]
B = Diagonal([5.0, 6.0, 7.0])
L = kronsum(A, B)

v = ones(6)
L * v == Matrix(L) * v
```
"""
kronsum(A::Union{AbstractMatrix, AbstractSciMLOperator}, B::Union{AbstractMatrix, AbstractSciMLOperator}) = TensorSumOperator(A, B)

Base.convert(::Type{AbstractMatrix}, L::TensorSumOperator) = sum(map(op -> convert(AbstractMatrix, op), L.products))

function Base.show(io::IO, L::TensorSumOperator)
    print(io, "(")
    show(io, L.ops[1])
    print(io, " ⊕ ")
    show(io, L.ops[2])
    return print(io, ")")
end

Base.size(L::TensorSumOperator) = size(first(L.products))

for op in (
        :adjoint,
        :transpose,
    )
    @eval Base.$op(L::TensorSumOperator) = TensorSumOperator(map($op, L.ops)...)
end
Base.conj(L::TensorSumOperator) = TensorSumOperator(map(conj, L.ops)...)

function update_coefficients(L::TensorSumOperator, u, p, t; kwargs...)
    ops = map(op -> update_coefficients(op, u, p, t; kwargs...), L.ops)
    return TensorSumOperator(ops...)
end

getops(L::TensorSumOperator) = L.products

function Base.copy(L::TensorSumOperator)
    return TensorSumOperator(map(copy, L.ops)...)
end

islinear(L::TensorSumOperator) = all(islinear, L.ops)
isconvertible(::TensorSumOperator) = false
has_concretization(L::TensorSumOperator) = all(has_concretization, L.ops)
Base.iszero(L::TensorSumOperator) = all(iszero, L.ops)
has_adjoint(L::TensorSumOperator) = all(has_adjoint, L.ops)
has_mul(L::TensorSumOperator) = all(has_mul, L.ops)
has_mul!(L::TensorSumOperator) = all(has_mul!, L.ops)

function cache_internals(L::TensorSumOperator, v::AbstractVecOrMat)
    products = map(op -> cache_operator(op, v), L.products)
    return TensorSumOperator(L.ops, products)
end

function Base.:*(L::TensorSumOperator, v::AbstractVecOrMat)
    return sum(op -> op * v, L.products)
end

function LinearAlgebra.mul!(w::AbstractVecOrMat, L::TensorSumOperator, v::AbstractVecOrMat)
    mul!(w, L.products[1], v)
    mul!(w, L.products[2], v, true, true)
    return w
end

function LinearAlgebra.mul!(
        w::AbstractVecOrMat,
        L::TensorSumOperator,
        v::AbstractVecOrMat,
        α,
        β
    )
    mul!(w, L.products[1], v, α, β)
    mul!(w, L.products[2], v, α, true)
    return w
end

function (L::TensorSumOperator)(v::AbstractVecOrMat, u, p, t; kwargs...)
    L = update_coefficients(L, u, p, t; kwargs...)
    return L * v
end

function _cache_tensorsum_call(
        L::TensorSumOperator, updated::TensorSumOperator, v::Union{Vector, Matrix}
    )
    if L.ops isa Tuple{MatrixOperator, MatrixOperator} &&
            updated.ops isa Tuple{MatrixOperator, MatrixOperator} &&
            L.products isa Tuple{TensorProductOperator, TensorProductOperator}
        # MatrixOperator factors have no caches of their own to rebuild.
        left, right = map(getcache, L.products)
        if _tensorsum_cache_matches(left, updated, v) && right !== nothing
            products = (
                TensorProductOperator(updated.products[1].ops, left),
                TensorProductOperator(updated.products[2].ops, right),
            )
            return TensorSumOperator(updated.ops, products)
        end
    end
    return cache_operator(updated, v)
end

_cache_tensorsum_call(L, updated, v) = cache_operator(updated, v)

_tensorsum_cache_matches(::Nothing, L, v) = false

function _tensorsum_cache_matches(cache::Tuple, L, v)
    A, B = L.ops
    n, k = size(v, 1), size(v, 2)
    n == size(L, 2) || return false
    c1, c2, _, c4 = cache
    c1 isa Matrix{eltype(v)} && size(c1) == (size(B, 1), size(A, 2) * k) || return false
    v isa Vector && return c4 === nothing
    return c2 isa Array{eltype(v), 3} && size(c2) == (size(A, 2), size(B, 1), k) &&
        c4 isa Matrix{eltype(v)} && size(c4) == (n, k)
end

function (L::TensorSumOperator)(
        w::AbstractVecOrMat, v::AbstractVecOrMat, u, p, t; kwargs...
    )
    updated = update_coefficients(L, u, p, t; kwargs...)
    cached = _cache_tensorsum_call(L, updated, v)
    return mul!(w, cached, v)
end

function (L::TensorSumOperator)(
        w::AbstractVecOrMat, v::AbstractVecOrMat, u, p, t, α, β; kwargs...
    )
    updated = update_coefficients(L, u, p, t; kwargs...)
    cached = _cache_tensorsum_call(L, updated, v)
    return mul!(w, cached, v, α, β)
end

_supports_tensor_batch(L) = false
_supports_tensor_batch(::Union{StridedMatrix, IdentityOperator}) = true
_supports_tensor_batch(L::MatrixOperator) = _supports_tensor_batch(L.A)
_supports_tensor_batch(L::ScaledOperator) = _supports_tensor_batch(L.L)

# operator application
function Base.:*(L::TensorProductOperator, v::AbstractVecOrMat)
    outer, inner = L.ops

    _, ni = size(inner)
    _, no = size(outer)
    m, n = size(L)
    k = size(v, 2)

    U = reshape(v, (ni, no * k))
    C = if U isa Matrix && _supports_tensor_batch(inner) && size(U, 2) != 0
        inner * U
    else
        stack([inner * _v for _v in eachcol(U)])
    end

    V = outer_mul(L, v, C)

    return v isa AbstractMatrix ? reshape(V, (m, k)) : reshape(V, (m,))
end

function Base.:\(L::TensorProductOperator, v::AbstractVecOrMat)
    outer, inner = L.ops

    mi, _ = size(inner)
    mo, _ = size(outer)
    m, n = size(L)
    k = size(v, 2)

    U = reshape(v, (mi, mo * k))
    C = inner \ U

    V = outer_div(L, v, C)

    return v isa AbstractMatrix ? reshape(V, (n, k)) : reshape(V, (n,))
end

# `c1` (3 and 5 arg `mul!`) and `c5` (3 arg `ldiv!`) are read for every input shape.
function _cache_self_c1_c5(L::TensorProductOperator, v::AbstractVecOrMat)
    outer, inner = L.ops

    mi, ni = size(inner)
    mo, no = size(outer)
    k = size(v, 2)

    c1 = outer isa IdentityOperator ? nothing :
        fill!(similar(v, (mi, no * k)), zero(eltype(v))) # c1 = inner * v

    if mapreduce(issquare, &, L.ops)
        c5 = c1
    else
        c5 = fill!(similar(v, (ni, mo * k)), zero(eltype(v))) # c5 = inner \ v
    end

    return c1, c5
end

# Cache slots 2, 3, 4, 6 and 7 are read only by the `k > 1` branches of `outer_mul!`
# and `outer_div!` — every path that reaches them returns early when the input has a
# single column. A vector input therefore only ever touches `c1` and `c5`, so the rest
# are left unallocated: 4 buffers down to 1 for square factors, 7 down to 2 otherwise.
function cache_self(L::TensorProductOperator, v::AbstractVector)
    c1, c5 = _cache_self_c1_c5(L, v)

    @reset L.cache = (c1, nothing, nothing, nothing, c5, nothing, nothing)
    return L
end

function cache_self(L::TensorProductOperator, v::AbstractMatrix)
    outer, inner = L.ops

    mi, ni = size(inner)
    mo, no = size(outer)
    k = size(v, 2)

    is_outer_identity = outer isa IdentityOperator

    # 3 and 5 arg mul!, 3 arg ldiv!
    c1, c5 = _cache_self_c1_c5(L, v)

    # 3 arg mul!
    c2 = is_outer_identity ? nothing :
        fill!(similar(v, (no, mi, k)), zero(eltype(v))) # permute (2, 1, 3)
    c3 = is_outer_identity ? nothing :
        fill!(similar(v, (mo, mi * k)), zero(eltype(v))) # c3 = outer * c2

    # 5 arg mul!
    c4 = is_outer_identity ? nothing :
        fill!(similar(v, (mo * mi, k)), zero(eltype(v))) # cache v in 5 arg mul!

    # 3 arg ldiv!
    if mapreduce(issquare, &, L.ops)
        c6, c7 = c2, c3
    else
        c6 = fill!(similar(v, (mo, ni, k)), zero(eltype(v))) # permute (2, 1, 3)
        c7 = fill!(similar(v, (no, ni * k)), zero(eltype(v))) # c7 = outer \ c6
    end

    @reset L.cache = (c1, c2, c3, c4, c5, c6, c7)
    return L
end

function cache_internals(L::TensorProductOperator, v::AbstractVecOrMat)
    # Only this operator's own buffers are in question here — `iscached` is recursive, so
    # testing it would re-run `cache_self` and throw away a perfectly good cache whenever a
    # factor happens to be uncached, which is exactly the state `cache_operator` calls this
    # in. `ComposedOperator` guards the same way.
    if isnothing(L.cache)
        L = cache_self(L, v)
    end

    outer, inner = L.ops

    mi, ni = size(inner)
    _, no = size(outer)
    k = size(v, 2)

    vinner = reshape(v, (ni, no * k))
    @reset L.ops[2] = cache_operator(inner, vinner)

    # `outer` acts on a `(no, mi * k)` intermediate, which only fits in `v` if `mi <= ni`.
    # Cache `outer` in each branch so `cache_operator` never gets a `Union` prototype.
    if mi <= ni
        vouter = reshape(@view(v[1:(no * mi * k)]), (no, mi * k))
        @reset L.ops[1] = cache_operator(outer, vouter)
    else
        vouter = fill!(similar(v, (no, mi * k)), zero(eltype(v)))
        @reset L.ops[1] = cache_operator(outer, vouter)
    end
    return L
end

function LinearAlgebra.mul!(
        w::AbstractVecOrMat,
        L::TensorProductOperator,
        v::AbstractVecOrMat
    )
    @assert iscached(L) """cache needs to be set up for operator of type
    $L. Set up cache by calling `cache_operator(L, u)`"""

    outer, inner = L.ops

    mi, ni = size(inner)
    mo, no = size(outer)
    k = size(v, 2)

    C1 = first(L.cache)
    U = reshape(v, (ni, no * k))

    #=
        v .= kron(B, A) * v
        V .= A * U * B'
    =#

    outer isa IdentityOperator && return mul!(reshape(w, (mi, no * k)), inner, U)

    # C .= A * U
    mul!(C1, inner, U)

    # V .= U * B' <===> V' .= B * C'
    outer_mul!(w, L, v)

    return w
end

function LinearAlgebra.mul!(
        w::AbstractVecOrMat,
        L::TensorProductOperator,
        v::AbstractVecOrMat,
        α,
        β
    )
    @assert iscached(L) """cache needs to be set up for operator of type
    $L. Set up cache by calling `cache_operator(L, u)`"""

    outer, inner = L.ops

    mi, ni = size(inner)
    mo, no = size(outer)
    k = size(v, 2)

    C1 = first(L.cache)
    U = reshape(v, (ni, no * k))

    """
        v .= α * kron(B, A) * u + β * v
        V .= α * (A * U * B') + β * v
    """

    outer isa IdentityOperator && return mul!(reshape(w, (mi, no * k)), inner, U, α, β)

    # C .= A * U
    mul!(C1, inner, U)

    # V = α(C * B') + β(V)
    c = reshape(C1, (mi * no, k))
    outer_mul!(w, L, c, α, β)

    return w
end

function LinearAlgebra.ldiv!(
        w::AbstractVecOrMat,
        L::TensorProductOperator,
        v::AbstractVecOrMat
    )
    @assert iscached(L) """cache needs to be set up for operator of type
    $L. Set up cache by calling `cache_operator(L, u)`"""

    outer, inner = L.ops

    mi, ni = size(inner)
    mo, no = size(outer)
    k = size(v, 2)

    C5 = L.cache[5]
    U = reshape(v, (mi, mo * k))

    """
        v .= kron(B, A) ldiv v
        V .= (A ldiv U) / B'
    """

    # C .= A \ U
    ldiv!(C5, inner, U)

    # V .= C / B' <==> V' .= B \ C'
    c = reshape(C5, (ni * mo, k))
    outer_div!(w, L, c)

    return w
end

function LinearAlgebra.ldiv!(L::TensorProductOperator, v::AbstractVecOrMat)
    outer, inner = L.ops

    msg = "Two-argument ldiv! is only available for square operators"
    @assert issquare(L) msg
    @assert issquare(inner) msg
    @assert issquare(outer) msg

    @assert iscached(L) """cache needs to be set up for operator of type
    $L. Set up cache by calling `cache_operator(L, v)`"""

    mi = size(inner, 1)
    mo = size(outer, 1)
    k = size(v, 2)

    U = reshape(v, (mi, mo * k))

    """
        u .= kron(B, A) ldiv u
        U .= (A ldiv U) / B'
    """

    # U .= A \ U
    ldiv!(inner, U)

    # U .= U / B' <==> U' .= B \ U'
    outer_div!(L, v)

    return v
end

# helper functions
const PERM = (2, 1, 3)

"""
    has_tensor_outer_mul_fast(outer) -> Bool

Return whether `outer` provides the specialized
[`tensor_outer_mul_fast!`](@ref) contract used by batched
`TensorProductOperator` multiplication.

# Developer API

This hook is for extension authors implementing an allocation-free fast path
for an `outer` operator type. Return `true` only when the corresponding
`tensor_outer_mul_fast!` methods are defined for both the unscaled and scaled
call signatures. End users should rely on `mul!` or `TensorProductOperator`
instead of calling or extending this hook directly.
"""
has_tensor_outer_mul_fast(outer) = false

"""
    tensor_outer_mul_fast!(w, outer, C, mi, mo, no, k[, α, β]) -> w

Write the batched outer multiplication used by `TensorProductOperator` into
`w` without allocating intermediate arrays.

# Arguments

  - `w`: destination with `mi * mo` rows and `k` columns.
  - `outer`: operator of size `(mo, no)`.
  - `C`: cached intermediate data with `mi * no` rows and `k` columns.
  - `mi`, `mo`, `no`, `k`: dimensions derived from the tensor-product factors
    and the batch size.
  - `α`, `β`: optional scaling coefficients; the scaled method must compute
    `w = α * outer_product + β * w`.

# Developer API

Only implement this hook together with
[`has_tensor_outer_mul_fast`](@ref) returning `true` for the same `outer`
type. Implement both call signatures, preserve the stated destination shape,
and return `w`. This contract exists for package extensions; ordinary callers
should use `mul!` on the enclosing `TensorProductOperator`.
"""
function tensor_outer_mul_fast! end

function outer_mul(L::TensorProductOperator, v::AbstractVecOrMat, C::AbstractVecOrMat)
    outer, inner = L.ops

    if outer isa IdentityOperator
        return C
    elseif outer isa ScaledOperator
        return outer.λ * outer_mul(outer.L, v, C)
    end

    k = size(v, 2)
    if k == 1
        return transpose(outer * transpose(C))
    end

    mi, _ = size(inner)
    mo, no = size(outer)
    #   m , n  = size(L)

    C = reshape(C, (mi, no, k))
    C = permutedims(C, PERM)
    C = reshape(C, (no, mi * k))

    V = outer * C
    V = reshape(V, (mo, mi, k))
    V = permutedims(V, PERM)

    return V
end

function outer_mul!(w::AbstractVecOrMat, L::TensorProductOperator, v::AbstractVecOrMat)
    outer, inner = L.ops

    C1 = first(L.cache)

    if outer isa ScaledOperator
        outer_mul!(w, outer.L, v)
        lmul!(outer.λ, w)
        return w
    end

    mi, _ = size(inner)
    mo, no = size(outer)
    #   m , n  = size(L)
    k = size(v, 2)

    if k == 1
        W = reshape(w, (mi, mo))
        C1 = reshape(C1, (mi, no))
        mul!(transpose(W), outer, transpose(C1))
        return w
    end

    if has_tensor_outer_mul_fast(outer)
        tensor_outer_mul_fast!(w, outer, C1, mi, mo, no, k)
        return w
    end

    C2, C3 = L.cache[2:3]

    C1 = reshape(C1, (mi, no, k))
    permutedims!(C2, C1, PERM)
    C2 = reshape(C2, (no, mi * k))
    mul!(C3, outer, C2)
    C3 = reshape(C3, (mo, mi, k))
    W = reshape(w, (mi, mo, k))
    permutedims!(W, C3, PERM)

    return w
end

function outer_mul!(
        w::AbstractVecOrMat, L::TensorProductOperator,
        v::AbstractVecOrMat, α, β
    )
    outer, inner = L.ops

    m, _ = size(L)
    k = size(v, 2)

    if outer isa ScaledOperator
        a = convert(Number, α * outer.λ)
        outer_mul!(w, outer.L, v, a, β)
        return w
    end

    mi, _ = size(inner)
    mo, no = size(outer)

    if k == 1
        W = reshape(w, (mi, mo))
        C = reshape(v, (mi, no))
        mul!(transpose(W), outer, transpose(C), α, β)
        return w
    end

    if has_tensor_outer_mul_fast(outer)
        tensor_outer_mul_fast!(w, outer, v, mi, mo, no, k, α, β)
        return w
    end

    C2, C3, c4 = L.cache[2:4]

    C = reshape(v, (mi, no, k))
    permutedims!(C2, C, PERM)
    C2 = reshape(C2, (no, mi * k))
    mul!(C3, outer, C2)
    C3 = reshape(C3, (mo, mi, k))
    W = reshape(w, (mi, mo, k))
    copy!(c4, w)
    permutedims!(W, C3, PERM)
    axpby!(β, c4, α, w)

    return w
end

function outer_div(L::TensorProductOperator, v::AbstractVecOrMat, C::AbstractVecOrMat)
    outer, inner = L.ops

    if outer isa IdentityOperator
        return C
    elseif outer isa ScaledOperator
        return outer.λ \ outer_div(outer.L, v, C)
    end

    k = size(v, 2)
    if k == 1
        return transpose(outer \ transpose(C))
    end

    _, ni = size(inner)
    mo, no = size(outer)

    C = reshape(C, (ni, mo, k))
    C = permutedims(C, PERM)
    C = reshape(C, (mo, ni * k))

    V = outer \ C
    V = reshape(V, (no, ni, k))
    V = permutedims(V, PERM)

    return V
end

function outer_div!(v::AbstractVecOrMat, L::TensorProductOperator, c::AbstractVecOrMat)
    outer, inner = L.ops

    if outer isa IdentityOperator
        copyto!(v, c)
        return v
    elseif outer isa ScaledOperator
        outer_div!(v, outer.L, c)
        ldiv!(outer.λ, v)
        return v
    end

    mi, ni = size(inner)
    mo, no = size(outer)
    k = size(c, 2)

    if k == 1
        V = reshape(v, (ni, no))
        C = reshape(c, (ni, mo))
        ldiv!(transpose(V), outer, transpose(C))
        return v
    end

    C6, C7 = L.cache[6:7]

    C = reshape(c, (ni, mo, k))
    permutedims!(C6, C, PERM)
    C6 = reshape(C6, (mo, ni * k))
    ldiv!(C7, outer, C6)
    C7 = reshape(C7, (no, ni, k))
    V = reshape(v, (ni, no, k))
    permutedims!(V, C7, PERM)

    return v
end

function outer_div!(L::TensorProductOperator, v::AbstractVecOrMat)
    outer, inner = L.ops

    if outer isa IdentityOperator
        return v
    elseif outer isa ScaledOperator
        outer_div!(outer.L, v)
        ldiv!(outer.λ, v)
        return u
    end

    _, ni = size(inner)
    _, no = size(outer)
    k = size(v, 2)

    U = reshape(v, (ni, no * k))

    if k == 1
        ldiv!(outer, transpose(U))
        return v
    end

    C = first(L.cache)

    U = reshape(U, (ni, no, k))
    C = reshape(C, (no, ni, k))
    permutedims!(C, U, PERM)
    C = reshape(C, (no, ni * k))
    ldiv!(outer, C)
    C = reshape(C, (no, ni, k))
    permutedims!(U, C, PERM)

    return v
end

# Out-of-place: v is action vector, u is update vector
function (L::TensorProductOperator)(v::AbstractVecOrMat, u, p, t; kwargs...)
    L = update_coefficients(L, u, p, t; kwargs...)
    return L * v
end

# In-place: w is destination, v is action vector, u is update vector
function (L::TensorProductOperator)(
        w::AbstractVecOrMat, v::AbstractVecOrMat, u, p, t; kwargs...
    )
    update_coefficients!(L, u, p, t; kwargs...)
    mul!(w, L, v)
    return w
end

# In-place with scaling: w = α*(L*v) + β*w
function (L::TensorProductOperator)(
        w::AbstractVecOrMat, v::AbstractVecOrMat, u, p, t, α, β; kwargs...
    )
    update_coefficients!(L, u, p, t; kwargs...)
    mul!(w, L, v, α, β)
    return w
end
#
