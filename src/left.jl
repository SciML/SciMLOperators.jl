#
###
# left multiplication
###

for op in (:*, :\)
    @eval function Base.$op(u::AbstractVecOrMat, L::AbstractSciMLOperator)
        oper = u isa Transpose ? transpose : adjoint
        return $op(oper(L), oper(u)) |> oper
    end
end

# Fallback for v = u L, as (L' u')' or (Lᵀ uᵀ)ᵀ, not through AdjointOperator(L), which comes back here
function LinearAlgebra.mul!(
        v::AbstractVecOrMat,
        u::AbstractVecOrMat,
        L::AbstractSciMLOperator
    )
    op = (u isa Transpose) | (v isa Transpose) | (L' isa AdjointOperator) ? transpose : adjoint
    mul!(op(v), op(L), op(u))
    return v
end

# (α u L + β v)' = α' L' u' + β' v'
function LinearAlgebra.mul!(
        v::AbstractVecOrMat,
        u::AbstractVecOrMat,
        L::AbstractSciMLOperator,
        α,
        β
    )
    op = (u isa Transpose) | (v isa Transpose) | (L' isa AdjointOperator) ? transpose : adjoint
    mul!(op(v), op(L), op(u), op(α), op(β))
    return v
end

function LinearAlgebra.ldiv!(
        v::AbstractVecOrMat,
        u::AbstractVecOrMat,
        L::AbstractSciMLOperator
    )
    op = (u isa Transpose) | (v isa Transpose) ? transpose : adjoint
    ldiv!(op(v), op(L), op(u))
    return v
end

function LinearAlgebra.ldiv!(u::AbstractVecOrMat, L::AbstractSciMLOperator)
    op = (u isa Transpose) ? transpose : adjoint
    ldiv!(op(L), op(u))
    return u
end

###
# fallback wrappers
###

"""
$TYPEDEF
    AdjointOperator(L)

Lazy adjoint wrapper for an `AbstractSciMLOperator`.

# Arguments

  - `L::AbstractSciMLOperator`: Operator to adjoint.

# Fields

  - `L`: Wrapped operator.

# Interface Rules

Construct through `adjoint(L)` or `L'`. The wrapper delegates updates to `L` and
applies `L'` through the multiplication of `L` from the right, as ``L'v = (v'L)'``.
"""
struct AdjointOperator{T, LType} <: AbstractSciMLOperator{T}
    L::LType

    function AdjointOperator(L::AbstractSciMLOperator{T}) where {T}
        return new{T, typeof(L)}(L)
    end
end

"""
$TYPEDEF
    TransposedOperator(L)

Lazy transpose wrapper for an `AbstractSciMLOperator`.

# Arguments

  - `L::AbstractSciMLOperator`: Operator to transpose.

# Fields

  - `L`: Wrapped operator.

# Interface Rules

Construct through `transpose(L)`. The wrapper delegates updates to `L` and
applies `transpose(L)` through the multiplication of `L` from the right, as
``L^T v = (v^T L)^T``, when `has_right_mul!(L)`. Otherwise it applies `L'`, and
conjugates for a complex `L`, or the matrix of `L` if `L` has no adjoint.
"""
struct TransposedOperator{T, LType} <: AbstractSciMLOperator{T}
    L::LType

    function TransposedOperator(L::AbstractSciMLOperator{T}) where {T}
        return new{T, typeof(L)}(L)
    end
end

AbstractAdjointVecOrMat = Adjoint{T, <:AbstractVecOrMat} where {T}
AbstractTransposedVecOrMat = Transpose{T, <:AbstractVecOrMat} where {T}

has_adjoint(::AdjointOperator) = true
has_adjoint(L::TransposedOperator) = isreal(L) & has_adjoint(L.L)

islinear(L::AdjointOperator) = islinear(L.L)
islinear(L::TransposedOperator) = islinear(L.L)

Base.transpose(L::AdjointOperator) = conj(L.L)
Base.adjoint(L::TransposedOperator) = conj(L.L)

function Base.show(io::IO, L::AdjointOperator)
    show(io, L.L)
    return print(io, "'")
end

function Base.show(io::IO, L::TransposedOperator)
    print(io, "transpose(")
    show(io, L.L)
    return print(io, ")")
end

for (op, LType, VType) in (
        (:adjoint, :AdjointOperator, :AbstractAdjointVecOrMat),
        (:transpose, :TransposedOperator, :AbstractTransposedVecOrMat),
    )
    # constructor
    @eval Base.$op(L::AbstractSciMLOperator) = $LType(L)

    @eval Base.convert(::Type{AbstractMatrix}, L::$LType) = $op(
        convert(
            AbstractMatrix,
            L.L
        )
    )
    @eval has_concretization(L::$LType) = has_concretization(L.L)

    # traits
    @eval Base.size(L::$LType) = size(L.L) |> reverse
    @eval Base.resize!(L::$LType, n::Integer) = (resize!(L.L, n); L)
    @eval Base.$op(L::$LType) = L.L

    @eval getops(L::$LType) = (L.L,)

    # Copy method to avoid aliasing
    @eval Base.copy(L::$LType) = $LType(copy(L.L))

    # Method forwarding (previously using @forward from MacroTools)
    # LinearAlgebra methods
    @eval LinearAlgebra.issymmetric(L::$LType) = LinearAlgebra.issymmetric(L.L)
    @eval LinearAlgebra.ishermitian(L::$LType) = LinearAlgebra.ishermitian(L.L)
    @eval LinearAlgebra.isposdef(L::$LType) = LinearAlgebra.isposdef(L.L)
    @eval LinearAlgebra.opnorm(L::$LType) = LinearAlgebra.opnorm(L.L)

    # SciML methods
    @eval isconstant(L::$LType) = isconstant(L.L)
    @eval has_mul(L::$LType) = has_mul(L.L)
    @eval has_mul!(L::$LType) = has_mul!(L.L)
    @eval has_ldiv(L::$LType) = has_ldiv(L.L)
    @eval has_ldiv!(L::$LType) = has_ldiv!(L.L)

    # Not reshape(u, size(L, 1)), which fails for matrices and non-square L
    @eval function cache_internals(L::$LType, u::AbstractVecOrMat)
        @reset L.L = cache_operator(L.L, similar(u, size(L, 1), size(u)[2:end]...))
        return L
    end

    # Like `ScaledOperator`, these wrappers hold no scratch of their own and so are
    # transparent to the sharing described in `getcache`.
    @eval getcache(L::$LType) = getcache(L.L)
    @eval update_cache(L::$LType, new_cache) = @reset L.L = update_cache(L.L, new_cache)

    @eval function adopt_cache(L::$LType, cache, u::AbstractVecOrMat)
        inner = adopt_cache(L.L, cache, similar(u, size(L, 1), size(u)[2:end]...))
        return inner === nothing ? nothing : (@reset L.L = inner)
    end

    # operator application
    @eval Base.:*(u::$VType, L::$LType) = $op(L.L * u.parent)
    @eval Base.:/(u::$VType, L::$LType) = $op(L.L \ u.parent)

    # v = u op(L.L), by L.L's own op(L.L) from the right, otherwise as op(v) = L.L op(u)
    @eval has_right_mul!(L::$LType) = has_right_mul!(L.L)
    @eval function LinearAlgebra.mul!(v::AbstractVecOrMat, u::AbstractVecOrMat, L::$LType)
        A = $op(L.L)
        has_right_mul!(A) && !(A isa $LType) && return mul!(v, u, A)
        mul!($op(v), L.L, $op(u))
        return v
    end
    @eval function LinearAlgebra.mul!(v::AbstractVecOrMat, u::AbstractVecOrMat, L::$LType, α, β)
        A = $op(L.L)
        has_right_mul!(A) && !(A isa $LType) && return mul!(v, u, A, α, β)
        mul!($op(v), L.L, $op(u), $op(α), $op(β))
        return v
    end

    @eval update_coefficients(L::$LType, u, p, t; kwargs...) = $LType(update_coefficients(L.L, u, p, t; kwargs...))
    @eval function Base.:*(L::$LType, v::AbstractVecOrMat)
        w = similar(v, promote_type(eltype(L), eltype(v)), size(L, 1), size(v)[2:end]...)
        return mul!(w, L, v)
    end

    # v' ← u' / A'
    # v  ← A  \ u
    @eval function LinearAlgebra.ldiv!(v::$VType, u::$VType, L::$LType)
        ldiv!(v.parent, L.L, u.parent)
        return v
    end

    # u' ← u' / A'
    # u  ← A  \ u
    @eval function LinearAlgebra.ldiv!(u::$VType, L::$LType)
        ldiv!(L.L, u.parent)
        return u
    end
end

# L.L' v = (v' L.L)'
function LinearAlgebra.mul!(w::AbstractVecOrMat, L::AdjointOperator, v::AbstractVecOrMat)
    mul!(w', v', L.L)
    return w
end
function LinearAlgebra.mul!(w::AbstractVecOrMat, L::AdjointOperator, v::AbstractVecOrMat, α, β)
    mul!(w', v', L.L, conj(α), conj(β))
    return w
end

_conjugated_input(v::AbstractArray) = conj(v)
function _conjugated_input(v::SubArray)
    # Adjoint callbacks may dispatch on the input view.
    return conj!(view(copy(parent(v)), parentindices(v)...))
end

# transpose(L.L) v = transpose(transpose(v) L.L), or else conj(L.L' conj(v)), or else by the matrix
function LinearAlgebra.mul!(w::AbstractVecOrMat, L::TransposedOperator, v::AbstractVecOrMat)
    if has_right_mul!(L.L)
        mul!(transpose(w), transpose(v), L.L)
    elseif L.L' isa AdjointOperator
        mul!(w, concretize(L), v)
    elseif isreal(L.L)
        mul!(w, L.L', v)
    else
        mul!(w, L.L', _conjugated_input(v))
        conj!(w)
    end
    return w
end
function LinearAlgebra.mul!(w::AbstractVecOrMat, L::TransposedOperator, v::AbstractVecOrMat, α, β)
    if has_right_mul!(L.L)
        mul!(transpose(w), transpose(v), L.L, α, β)
    elseif L.L' isa AdjointOperator
        mul!(w, concretize(L), v, α, β)
    elseif isreal(L.L)
        iszero(β) && fill!(w, zero(eltype(w)))
        mul!(w, L.L', v, α, β)
    else
        x = _conjugated_input(v)
        iszero(β) ? fill!(w, zero(eltype(w))) : conj!(w)
        try
            mul!(w, L.L', x, conj(α), conj(β))
        finally
            conj!(w)
        end
    end
    return w
end
#
