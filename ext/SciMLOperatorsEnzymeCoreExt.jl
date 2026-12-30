module SciMLOperatorsEnzymeCoreExt

using EnzymeCore: EnzymeRules, Active, Annotation, Const, make_zero
using LinearAlgebra: dot, mul!
using SciMLOperators: FilterKwargs, MatrixOperator, add_adjoint_products!
using SparseArrays: AbstractSparseMatrix

const NoUpdate = Union{Nothing, FilterKwargs{Nothing}}
const ConstantOperator{T} = MatrixOperator{T, <:Union{DenseMatrix{T}, AbstractSparseMatrix{T}}, <:NoUpdate, <:NoUpdate}

# Shadow of the batch `i`, or `nothing` for a constant. With runtime activity, a constant can have its own value as shadow
shadow(config, ::Const, i) = nothing
function shadow(config, x::Annotation, i)
    dx = EnzymeRules.width(config) == 1 ? x.dval : x.dval[i]
    return EnzymeRules.runtime_activity(config) && dx === x.val ? nothing : dx
end

# Cotangent `x̄` of a scaling. The one of a real number is real, also if the vectors are complex
cotangent(::Const, x̄) = nothing
cotangent(::Active{T}, x̄) where {T} = convert(T, T <: Real ? real(x̄) : x̄)

zero_cotangent(::Annotation) = nothing
zero_cotangent(x::Active) = make_zero(x.val)

# Enzyme expects a tuple only with more than one batch
join_batches(::Annotation, dx...) = nothing
join_batches(::Active, dx) = dx
join_batches(::Active, dx...) = dx

# The annotated `(α, β)` of an operator call, with their default values if they are not given
scalings() = (Const(true), Const(false))
scalings(α, β) = (α, β)

"""
Reverse rule for `L(w, v, u, p, t)` and `L(w, v, u, p, t, α, β)`, with a dense or sparse matrix, also on the GPU. Since `L` is
constant, its matrix is not copied, unlike in the rules of Enzyme for the matrix products, and `u`, `p` and `t` have no effect.
"""
function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig, L::Annotation{<:ConstantOperator{T}}, ::Type,
        w::Annotation{<:AbstractVecOrMat{T}}, v::Annotation{<:AbstractVecOrMat{T}},
        u::Annotation, p::Annotation, t::Annotation, αβ::Annotation{<:Number}...; kwargs...
    ) where {T}
    α, β = scalings(αβ...)
    tape = (α isa Const && L isa Const ? nothing : copy(v.val), β isa Const ? nothing : copy(w.val))
    mul!(w.val, L.val.A, v.val, α.val, β.val)

    primal = EnzymeRules.needs_primal(config) ? w.val : nothing
    dprimal = EnzymeRules.needs_shadow(config) ? w.dval : nothing
    return EnzymeRules.AugmentedReturn(primal, dprimal, tape)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfigWidth{N}, L::Annotation{<:ConstantOperator{T}}, ::Type, (v₀, w₀),
        w::Annotation{<:AbstractVecOrMat{T}}, v::Annotation{<:AbstractVecOrMat{T}},
        u::Annotation, p::Annotation, t::Annotation, αβ::Annotation{<:Number}...; kwargs...
    ) where {N, T}
    α, β = scalings(αβ...)
    dαβ = ntuple(Val(N)) do i
        dw, dL, dv = shadow(config, w, i), shadow(config, L, i), shadow(config, v, i)
        isnothing(dw) && return map(zero_cotangent, αβ)

        ᾱ = add_adjoint_products!(dv, isnothing(dL) ? nothing : dL.A, L.val.A, dw, v₀, conj(α.val))
        dα, dβ = cotangent(α, ᾱ), β isa Const ? nothing : cotangent(β, dot(w₀, dw))
        isone(β.val) || (dw .*= conj(β.val))
        return isempty(αβ) ? () : (dα, dβ)
    end
    no_effect = map(x -> join_batches(x, ntuple(_ -> zero_cotangent(x), Val(N))...), (u, p, t))
    return (nothing, nothing, no_effect..., map(join_batches, αβ, dαβ...)...)
end

end
