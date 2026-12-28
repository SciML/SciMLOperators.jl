module SciMLOperatorsEnzymeCoreSparseArraysExt

using EnzymeCore: EnzymeRules, Active, Annotation, Const, make_zero
using LinearAlgebra: dot, mul!, rmul!
using SciMLOperators: FilterKwargs, MatrixOperator
using SparseArrays: SparseMatrixCSC, nonzeros, nzrange, rowvals

const NoUpdate = Union{Nothing, FilterKwargs{Nothing}}
const ConstantSparseOperator = MatrixOperator{<:Number, <:SparseMatrixCSC, <:NoUpdate, <:NoUpdate}

# Shadow of the batch `i`, or `nothing` for a constant. With runtime activity, a constant can have its own value as shadow
shadow(config, ::Const, i) = nothing
function shadow(config, x::Annotation, i)
    dx = EnzymeRules.width(config) == 1 ? x.dval : x.dval[i]
    return EnzymeRules.runtime_activity(config) && dx === x.val ? nothing : dx
end

accumulate!(::Nothing, i, x) = nothing
Base.@propagate_inbounds accumulate!(dx, i, x) = (dx[i] += x; nothing)

# The derivative of a real number is real, also if the vectors are complex
cotangent(::Active{T}, x) where {T <: Real} = convert(T, real(x))
cotangent(::Active{T}, x) where {T <: Number} = convert(T, x)
cotangent(::Const, x) = nothing

# Enzyme expects a tuple only with more than one batch
join_batches(::Const, dx...) = nothing
join_batches(::Active, dx) = dx
join_batches(::Active, dx...) = dx

# Cotangent of an argument that has no effect
no_effect(::Annotation, batches) = nothing
no_effect(x::Active, batches) = join_batches(x, ntuple(_ -> make_zero(x.val), batches)...)

"""
    pullback!(dA, dv, dw, A, v, α)

Given the cotangent `dw` of `w = α * A * v + β * w₀`, accumulate the cotangents of the stored entries of `A` in `dA` and of
`v` in `dv` (`nothing` to skip them), and return the one of `α`. It has the cost of a single product.
"""
function pullback!(dA, dv, dw, A, v, α)
    rows, vals = rowvals(A), nonzeros(A)
    dα = zero(eltype(dw))
    @inbounds for k in axes(dw, 2), j in axes(A, 2)
        v̄ = conj(v[j, k])
        Aᴴdw = zero(eltype(dw))
        @simd for i in nzrange(A, j)
            x = dw[rows[i], k]
            Aᴴdw += conj(vals[i]) * x
            accumulate!(dA, i, conj(α) * x * v̄)
        end
        accumulate!(dv, CartesianIndex(j, k), conj(α) * Aᴴdw)
        dα += v̄ * Aᴴdw
    end
    return dα
end

"""
    scalings(αβ...)

The annotated `(α, β)` of an operator call, with their default values if they are not given.
"""
scalings() = (Const(true), Const(false))
scalings(α, β) = (α, β)

"""
Reverse rule for `L(w, v, u, p, t)` and `L(w, v, u, p, t, α, β)`. Since `L` is constant, its matrix is not copied, unlike in
the rule of Enzyme for a sparse matrix, and `u`, `p` and `t` have no effect.
"""
function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig, L::Annotation{<:ConstantSparseOperator}, ::Type,
        w::Annotation{<:AbstractVecOrMat}, v::Annotation{<:AbstractVecOrMat}, u::Annotation, p::Annotation, t::Annotation,
        αβ::Annotation{<:Number}...; kwargs...
    )
    α, β = scalings(αβ...)
    tape = (α isa Const && L isa Const ? nothing : copy(v.val), β isa Const ? nothing : copy(w.val))
    mul!(w.val, L.val.A, v.val, α.val, β.val)

    primal = EnzymeRules.needs_primal(config) ? w.val : nothing
    dprimal = EnzymeRules.needs_shadow(config) ? w.dval : nothing
    return EnzymeRules.AugmentedReturn(primal, dprimal, tape)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfigWidth{N}, L::Annotation{<:ConstantSparseOperator}, ::Type, (v₀, w₀),
        w::Annotation{<:AbstractVecOrMat}, v::Annotation{<:AbstractVecOrMat}, u::Annotation, p::Annotation, t::Annotation,
        αβ::Annotation{<:Number}...; kwargs...
    ) where {N}
    α, β = scalings(αβ...)
    dαβ = ntuple(Val(N)) do i
        dw, dL, dv = shadow(config, w, i), shadow(config, L, i), shadow(config, v, i)
        isnothing(dw) && return map(x -> cotangent(x, false), αβ)

        dA = isnothing(dL) ? nothing : nonzeros(dL.A)
        dα = pullback!(dA, dv, dw, L.val.A, something(v₀, v.val), α.val)
        dβ = isnothing(w₀) ? false : dot(w₀, dw)
        isone(β.val) || rmul!(dw, conj(β.val))
        return isempty(αβ) ? () : map(cotangent, αβ, (dα, dβ))
    end
    return (nothing, nothing, map(x -> no_effect(x, Val(N)), (u, p, t))..., map(join_batches, αβ, dαβ...)...)
end

end
