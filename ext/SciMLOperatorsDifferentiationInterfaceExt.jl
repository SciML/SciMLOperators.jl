module SciMLOperatorsDifferentiationInterfaceExt

import ADTypes
import ArrayInterface
import DifferentiationInterface as DI
import LinearAlgebra
using LinearAlgebra: axpby!, rmul!
import SciMLOperators
using SciMLOperators:
    AbstractSciMLOperator,
    TransposedOperator

# ============================================================================
# Shared helpers
# ============================================================================

_dense_ad(::Nothing) = nothing
function _dense_ad(ad::ADTypes.AutoSparse)
    dense = ADTypes.dense_ad(ad)
    @warn lazy"Sparse AD backend $(ad) is being used for matrix-free derivative-vector products. Using dense backend $(dense) instead."
    return dense
end
_dense_ad(ad::ADTypes.AbstractADType) = ad

_is_enzyme_ad(::Nothing) = false
_is_enzyme_ad(ad::ADTypes.AutoSparse) = _is_enzyme_ad(ADTypes.dense_ad(ad))
_is_enzyme_ad(ad::ADTypes.AbstractADType) = ad isa ADTypes.AutoEnzyme

function _shaped_like(
        template::AbstractArray, values::AbstractArray, autodiff,
        ::Type{ET} = eltype(values)
    ) where {ET}
    shaped = size(values) == size(template) ? values : reshape(values, size(template))
    _is_enzyme_ad(autodiff) || return shaped
    shaped isa typeof(template) && return shaped
    return _coerce_container_like(template, shaped, ET)
end

function _coerce_container_like(template::AbstractArray, shaped::AbstractArray, ::Type{ET}) where {ET}
    if ArrayInterface.ismutable(template)
        out = similar(template, ET)
        copyto!(out, shaped)
        return out
    end
    T = typeof(template)
    eltype(T) === ET || return shaped
    return applicable(convert, T, shaped) ? convert(T, shaped) : shaped
end

function _output_tangent_buffer(template::AbstractArray, buffer::AbstractArray, autodiff)
    shaped = size(buffer) == size(template) ? buffer : reshape(buffer, size(template))
    _is_enzyme_ad(autodiff) || return shaped, false
    shaped isa typeof(template) && return shaped, false
    if ArrayInterface.ismutable(template)
        return similar(template, eltype(buffer)), true
    end
    return shaped, false
end

_copy_if_mutable(x) = ArrayInterface.ismutable(x) ? copy(x) : x
_make_pair_cache(u::AbstractArray) = (similar(u), similar(u))
_make_jac_cache(u::AbstractArray, fu::AbstractArray) = (similar(u), similar(fu))

function _get_scratch(template::AbstractArray, cache_buf, ::Type{T}) where {T}
    if cache_buf !== nothing &&
            eltype(cache_buf) === T &&
            size(cache_buf) == size(template) &&
            ArrayInterface.ismutable(cache_buf)
        return cache_buf
    end
    return ArrayInterface.ismutable(template) ? similar(template, T) : Array{T}(undef, size(template))
end

function _materialize_matrix(L::AbstractSciMLOperator)
    m, n = size(L)
    T = eltype(L)
    M = Matrix{T}(undef, m, n)
    e = zeros(T, n)
    @inbounds for j in 1:n
        e[j] = one(T)
        LinearAlgebra.mul!(view(M, :, j), L, e)
        e[j] = zero(T)
    end
    return M
end

function _update_point!(target::AbstractArray, x::AbstractArray)
    size(x) == size(target) || throw(
        DimensionMismatch(lazy"expected state of size $(size(target)), got $(size(x))")
    )
    copyto!(target, x)
    return target
end

function _prepare_hvp(f, backend::ADTypes.AbstractADType, u::AbstractArray)
    v = _copy_if_mutable(u)
    return DI.prepare_hvp(f, backend, u, (v,); strict = Val(false))
end

function _prepare_jvp_oop(f, backend::ADTypes.AbstractADType, u::AbstractArray)
    v = _copy_if_mutable(u)
    return DI.prepare_pushforward(f, backend, u, (v,); strict = Val(false))
end

function _prepare_vjp_oop(
        f, backend::ADTypes.AbstractADType, u::AbstractArray, fu::AbstractArray
    )
    v = _copy_if_mutable(fu)
    return DI.prepare_pullback(f, backend, u, (v,); strict = Val(false))
end

function _prepare_jvp_iip(
        f!, backend::ADTypes.AbstractADType, u::AbstractArray, fu::AbstractArray
    )
    DI.check_inplace(backend) || throw(
        ArgumentError(lazy"AD backend $(backend) does not support in-place functions.")
    )
    v = _copy_if_mutable(u)
    return DI.prepare_pushforward(f!, fu, backend, u, (v,); strict = Val(false))
end

function _prepare_vjp_iip(
        f!, backend::ADTypes.AbstractADType, u::AbstractArray, fu::AbstractArray
    )
    DI.check_inplace(backend) || throw(
        ArgumentError(lazy"AD backend $(backend) does not support in-place functions.")
    )
    v = _copy_if_mutable(fu)
    return DI.prepare_pullback(f!, fu, backend, u, (v,); strict = Val(false))
end

# ============================================================================
# HessianOperator
# ============================================================================

mutable struct ADHessianOperator{T, F, B, U, P, C} <: AbstractSciMLOperator{T}
    const f::F
    const backend::B
    u::U
    prep::P
    cache::C
end

function SciMLOperators.HessianOperator(
        f::F, backend::ADTypes.AbstractADType; u = nothing
    ) where {F}
    u === nothing || return SciMLOperators.HessianOperator(f, backend, u)
    b = _dense_ad(backend)
    return ADHessianOperator{Any, F, typeof(b), Nothing, Nothing, Nothing}(
        f, b, nothing, nothing, nothing
    )
end

function SciMLOperators.HessianOperator(
        f::F, backend::ADTypes.AbstractADType, u::AbstractArray{T}
    ) where {F, T}
    b = _dense_ad(backend)
    u_stored = _copy_if_mutable(u)
    prep = _prepare_hvp(f, b, u_stored)
    cache = ArrayInterface.ismutable(u_stored) ? _make_pair_cache(u_stored) : nothing
    return ADHessianOperator{T, F, typeof(b), typeof(u_stored), typeof(prep), typeof(cache)}(
        f, b, u_stored, prep, cache
    )
end

# Traits
SciMLOperators.islinear(::ADHessianOperator) = true
SciMLOperators.isconstant(::ADHessianOperator) = false
SciMLOperators.has_mul(::ADHessianOperator) = true
SciMLOperators.has_mul!(H::ADHessianOperator) = !isnothing(H.u)
SciMLOperators.has_adjoint(::ADHessianOperator{T}) where {T} = T <: Real
SciMLOperators.isconvertible(::ADHessianOperator) = false
SciMLOperators.has_concretization(H::ADHessianOperator) = !isnothing(H.u)

LinearAlgebra.issymmetric(::ADHessianOperator{T}) where {T} = T <: Real
LinearAlgebra.ishermitian(::ADHessianOperator{T}) where {T} = T <: Real

Base.adjoint(H::ADHessianOperator{T}) where {T <: Real} = H
Base.transpose(H::ADHessianOperator{T}) where {T <: Real} = H

function Base.size(H::ADHessianOperator)
    H.u === nothing && throw(
        ArgumentError(
            "Size of an uninitialized HessianOperator is unknown; provide an initial point `u` or call `update_coefficients`."
        )
    )
    n = length(H.u)
    return (n, n)
end

function SciMLOperators.cache_operator(H::ADHessianOperator, ::AbstractVecOrMat)
    H.u === nothing && return H
    H.cache !== nothing && return H
    ArrayInterface.ismutable(H.u) || return H
    cache = _make_pair_cache(H.u)
    return ADHessianOperator{
        eltype(H), typeof(H.f), typeof(H.backend), typeof(H.u), typeof(H.prep), typeof(cache),
    }(
        H.f, H.backend, H.u, H.prep, cache
    )
end

function Base.copy(H::ADHessianOperator)
    H.u === nothing && return SciMLOperators.HessianOperator(H.f, H.backend)
    return SciMLOperators.HessianOperator(H.f, H.backend, H.u)
end

function Base.show(io::IO, H::ADHessianOperator)
    return if H.u === nothing
        print(io, "HessianOperator(uninitialized, backend = ", H.backend, ")")
    else
        print(io, "HessianOperator(size = ", size(H), ", backend = ", H.backend, ")")
    end
end

# State updates
function SciMLOperators.update_coefficients(H::ADHessianOperator, u, p, t; kwargs...)
    u === nothing && return H
    if H.u === nothing
        return SciMLOperators.HessianOperator(H.f, H.backend, u)
    end
    if typeof(u) === typeof(H.u) && size(u) == size(H.u)
        u_new = _copy_if_mutable(u)
        return ADHessianOperator{
            eltype(u), typeof(H.f), typeof(H.backend), typeof(u_new), typeof(H.prep), Nothing,
        }(
            H.f, H.backend, u_new, H.prep, nothing
        )
    end
    return SciMLOperators.HessianOperator(H.f, H.backend, u)
end

function SciMLOperators.update_coefficients!(H::ADHessianOperator, u, p, t; kwargs...)
    u === nothing && return nothing
    if H.u === nothing
        throw(
            ArgumentError(
                "Cannot update an uninitialized HessianOperator in-place; construct it with an initial point `u` (i.e. `HessianOperator(f, backend, u)`) or use `update_coefficients`."
            )
        )
    end
    if ArrayInterface.ismutable(H.u)
        _update_point!(H.u, u)
    else
        size(u) == size(H.u) || throw(
            DimensionMismatch(lazy"expected state of size $(size(H.u)), got $(size(u))")
        )
        H.u = u
    end
    return nothing
end

# Evaluation convenience for uninitialized operators
function (H::ADHessianOperator{T, F, B, Nothing})(w, v, u, p, t; kwargs...) where {T, F, B}
    return LinearAlgebra.mul!(w, SciMLOperators.update_coefficients(H, u, p, t; kwargs...), v)
end

function (H::ADHessianOperator{T, F, B, Nothing})(
        w, v, u, p, t, α, β; kwargs...
    ) where {T, F, B}
    return LinearAlgebra.mul!(w, SciMLOperators.update_coefficients(H, u, p, t; kwargs...), v, α, β)
end

# Action: out-of-place
function _check_hvp_initialized(H::ADHessianOperator)
    H.u === nothing && throw(
        ArgumentError(
            "Cannot apply an uninitialized HessianOperator; provide an initial point `u`, or call `H(v, u, p, t)` / `update_coefficients(H, u, p, t)`."
        )
    )
    return nothing
end

function Base.:*(H::ADHessianOperator, v::AbstractArray)
    _check_hvp_initialized(H)
    if v isa AbstractMatrix && size(v) != size(H.u)
        size(v, 1) == size(H, 2) || throw(
            DimensionMismatch(
                lazy"operator has size $(size(H)), got matrix with $(size(v, 1)) rows"
            )
        )
        T = promote_type(eltype(H), eltype(v))
        W = similar(v, T, size(H, 1), size(v, 2))
        LinearAlgebra.mul!(W, H, v)
        return W
    end
    length(v) == size(H, 2) || throw(
        DimensionMismatch(lazy"operator has size $(size(H)), got array of length $(length(v))")
    )
    v_shaped = _shaped_like(H.u, v, H.backend)
    res = only(DI.hvp(H.f, H.prep, H.backend, H.u, (v_shaped,)))
    return size(res) == size(v) ? res : reshape(res, size(v))
end

# Action: in-place
function _hvp_single!(w::AbstractArray, H::ADHessianOperator, v::AbstractArray)
    v_buf = H.cache === nothing ? nothing : H.cache[1]
    w_buf = H.cache === nothing ? nothing : H.cache[2]

    v_arg = if _is_enzyme_ad(H.backend) && !(v isa typeof(H.u))
        if ArrayInterface.ismutable(H.u)
            tmp_v = _get_scratch(H.u, v_buf, eltype(v))
            copyto!(tmp_v, v)
            tmp_v
        else
            _shaped_like(H.u, v, H.backend)
        end
    else
        size(v) == size(H.u) ? v : reshape(v, size(H.u))
    end

    if w === v || w === H.u || !ArrayInterface.ismutable(H.u)
        tmp_w = _get_scratch(H.u, w_buf, eltype(w))
        if ArrayInterface.ismutable(H.u)
            DI.hvp!(H.f, (tmp_w,), H.prep, H.backend, H.u, (v_arg,))
            copyto!(w, tmp_w)
        else
            res = only(DI.hvp(H.f, H.prep, H.backend, H.u, (v_arg,)))
            copyto!(w, res)
        end
    else
        dy, copy_back = _output_tangent_buffer(H.u, w, H.backend)
        DI.hvp!(H.f, (dy,), H.prep, H.backend, H.u, (v_arg,))
        copy_back && copyto!(w, dy)
    end
    return w
end

function LinearAlgebra.mul!(w::AbstractArray, H::ADHessianOperator, v::AbstractArray)
    _check_hvp_initialized(H)
    if v isa AbstractMatrix && size(v) != size(H.u)
        size(w) == size(v) || throw(
            DimensionMismatch(lazy"destination has size $(size(w)), source has size $(size(v))")
        )
        size(v, 1) == size(H, 2) || throw(
            DimensionMismatch(
                lazy"operator has size $(size(H)), got matrix with $(size(v, 1)) rows"
            )
        )
        for j in axes(v, 2)
            _hvp_single!(view(w, :, j), H, view(v, :, j))
        end
        return w
    end
    length(v) == length(w) == size(H, 2) || throw(
        DimensionMismatch(
            lazy"operator has size $(size(H)), got destination length $(length(w)) and source length $(length(v))"
        )
    )
    return _hvp_single!(w, H, v)
end

function LinearAlgebra.mul!(
        w::AbstractArray, H::ADHessianOperator, v::AbstractArray, α::Number, β::Number
    )
    _check_hvp_initialized(H)
    if iszero(β)
        LinearAlgebra.mul!(w, H, v)
        isone(α) || rmul!(w, α)
        return w
    end
    if v isa AbstractMatrix && size(v) != size(H.u)
        size(w) == size(v) || throw(
            DimensionMismatch(lazy"destination has size $(size(w)), source has size $(size(v))")
        )
        size(v, 1) == size(H, 2) || throw(
            DimensionMismatch(
                lazy"operator has size $(size(H)), got matrix with $(size(v, 1)) rows"
            )
        )
        for j in axes(v, 2)
            LinearAlgebra.mul!(view(w, :, j), H, view(v, :, j), α, β)
        end
        return w
    end
    length(v) == length(w) == size(H, 2) || throw(
        DimensionMismatch(
            lazy"operator has size $(size(H)), got destination length $(length(w)) and source length $(length(v))"
        )
    )
    w_buf = H.cache === nothing ? nothing : H.cache[2]
    tmp_w = _get_scratch(H.u, w_buf, promote_type(eltype(H), eltype(v), eltype(w)))
    _hvp_single!(tmp_w, H, v)
    axpby!(α, vec(tmp_w), β, vec(w))
    return w
end

function Base.convert(::Type{AbstractMatrix}, H::ADHessianOperator)
    _check_hvp_initialized(H)
    return _materialize_matrix(H)
end

Base.Matrix(H::ADHessianOperator) = convert(AbstractMatrix, H)

# ============================================================================
# JacobianOperator
# ============================================================================

struct JVPMode end
struct VJPMode end

_flip_mode(::JVPMode) = VJPMode()
_flip_mode(::VJPMode) = JVPMode()

mutable struct ADJacobianOperator{iip, T, M, F, JB, VB, U, FU, JP, VP, C} <:
    AbstractSciMLOperator{T}
    const mode::M
    const f::F
    const jvp_backend::JB
    const vjp_backend::VB
    u::U
    fu::FU
    jvp_prep::JP
    vjp_prep::VP
    cache::C
end

function _validate_jac_backends(jvp_backend, vjp_backend)
    if jvp_backend === nothing && vjp_backend === nothing
        throw(
            ArgumentError(
                "At least one of `jvp_backend` or `vjp_backend` must be provided."
            )
        )
    end
    return _dense_ad(jvp_backend), _dense_ad(vjp_backend)
end

function SciMLOperators.JacobianOperator(
        f::F, jvp_backend::Union{Nothing, ADTypes.AbstractADType};
        vjp_backend::Union{Nothing, ADTypes.AbstractADType} = jvp_backend,
        u = nothing, fu = nothing
    ) where {F}
    u === nothing || return SciMLOperators.JacobianOperator(f, jvp_backend, u; vjp_backend, fu)
    jb, vb = _validate_jac_backends(jvp_backend, vjp_backend)
    fu_stored = _copy_if_mutable(fu)
    return ADJacobianOperator{
        false, Any, JVPMode, F, typeof(jb), typeof(vb),
        Nothing, typeof(fu_stored), Nothing, Nothing, Nothing,
    }(
        JVPMode(), f, jb, vb, nothing, fu_stored, nothing, nothing, nothing
    )
end

function SciMLOperators.JacobianOperator(
        f::F, jvp_backend::Union{Nothing, ADTypes.AbstractADType}, u::AbstractArray;
        vjp_backend::Union{Nothing, ADTypes.AbstractADType} = jvp_backend,
        fu = nothing
    ) where {F}
    jb, vb = _validate_jac_backends(jvp_backend, vjp_backend)
    u_stored = _copy_if_mutable(u)
    fu_val = fu === nothing ? f(u_stored) : _copy_if_mutable(fu)
    T = promote_type(eltype(u_stored), eltype(fu_val))
    jp = jb === nothing ? nothing : _prepare_jvp_oop(f, jb, u_stored)
    vp = vb === nothing ? nothing : _prepare_vjp_oop(f, vb, u_stored, fu_val)
    cache = (ArrayInterface.ismutable(u_stored) && ArrayInterface.ismutable(fu_val)) ?
        _make_jac_cache(u_stored, fu_val) : nothing
    return ADJacobianOperator{
        false, T, JVPMode, F, typeof(jb), typeof(vb),
        typeof(u_stored), typeof(fu_val), typeof(jp), typeof(vp), typeof(cache),
    }(
        JVPMode(), f, jb, vb, u_stored, fu_val, jp, vp, cache
    )
end

function SciMLOperators.JacobianOperator(
        f!::F, jvp_backend::Union{Nothing, ADTypes.AbstractADType},
        u::AbstractArray, fu::AbstractArray;
        vjp_backend::Union{Nothing, ADTypes.AbstractADType} = jvp_backend
    ) where {F}
    jb, vb = _validate_jac_backends(jvp_backend, vjp_backend)
    u_stored = _copy_if_mutable(u)
    fu_stored = copy(fu)
    T = promote_type(eltype(u_stored), eltype(fu_stored))
    jp = jb === nothing ? nothing : _prepare_jvp_iip(f!, jb, u_stored, fu_stored)
    vp = vb === nothing ? nothing : _prepare_vjp_iip(f!, vb, u_stored, fu_stored)
    cache = _make_jac_cache(u_stored, fu_stored)
    return ADJacobianOperator{
        true, T, JVPMode, F, typeof(jb), typeof(vb),
        typeof(u_stored), typeof(fu_stored), typeof(jp), typeof(vp), typeof(cache),
    }(
        JVPMode(), f!, jb, vb, u_stored, fu_stored, jp, vp, cache
    )
end

# Helper constructors preserving mode
function _with_mode(J::ADJacobianOperator{iip, T}, mode::M) where {iip, T, M}
    return ADJacobianOperator{
        iip, T, M, typeof(J.f), typeof(J.jvp_backend), typeof(J.vjp_backend),
        typeof(J.u), typeof(J.fu), typeof(J.jvp_prep), typeof(J.vjp_prep), typeof(J.cache),
    }(
        mode, J.f, J.jvp_backend, J.vjp_backend, J.u, J.fu,
        J.jvp_prep, J.vjp_prep, J.cache
    )
end

# Traits
SciMLOperators.islinear(::ADJacobianOperator) = true
SciMLOperators.isconstant(::ADJacobianOperator) = false
SciMLOperators.has_mul(J::ADJacobianOperator) = !isnothing(_active_backend(J))
SciMLOperators.has_mul!(J::ADJacobianOperator) = !isnothing(J.u) && !isnothing(_active_backend(J))
function SciMLOperators.has_adjoint(J::ADJacobianOperator)
    return J.mode isa JVPMode ? !isnothing(J.vjp_backend) : !isnothing(J.jvp_backend)
end
SciMLOperators.isconvertible(::ADJacobianOperator) = false
SciMLOperators.has_concretization(J::ADJacobianOperator) = !isnothing(J.u) && !isnothing(_active_backend(J))

function Base.adjoint(J::ADJacobianOperator)
    if J.mode isa JVPMode && J.vjp_backend === nothing
        throw(
            ArgumentError(
                "VJP backend was not provided; pass `vjp_backend` to `JacobianOperator` to evaluate the adjoint."
            )
        )
    elseif J.mode isa VJPMode && J.jvp_backend === nothing
        throw(
            ArgumentError(
                "JVP backend was not provided; pass `jvp_backend` to `JacobianOperator` to evaluate the adjoint."
            )
        )
    end
    return _with_mode(J, _flip_mode(J.mode))
end

function Base.transpose(J::ADJacobianOperator{iip, T}) where {iip, T}
    T <: Real && return adjoint(J)
    return TransposedOperator(J)
end

function Base.size(J::ADJacobianOperator)
    J.u === nothing && throw(
        ArgumentError(
            "Size of an uninitialized JacobianOperator is unknown; provide an initial point `u` or call `update_coefficients`."
        )
    )
    m, n = length(J.fu), length(J.u)
    return J.mode isa JVPMode ? (m, n) : (n, m)
end

function SciMLOperators.cache_operator(J::ADJacobianOperator{iip, T}, ::AbstractVecOrMat) where {iip, T}
    J.u === nothing && return J
    J.cache !== nothing && return J
    (ArrayInterface.ismutable(J.u) && ArrayInterface.ismutable(J.fu)) || return J
    cache = _make_jac_cache(J.u, J.fu)
    return ADJacobianOperator{
        iip, T, typeof(J.mode), typeof(J.f), typeof(J.jvp_backend), typeof(J.vjp_backend),
        typeof(J.u), typeof(J.fu), typeof(J.jvp_prep), typeof(J.vjp_prep), typeof(cache),
    }(
        J.mode, J.f, J.jvp_backend, J.vjp_backend, J.u, J.fu,
        J.jvp_prep, J.vjp_prep, cache
    )
end

function Base.copy(J::ADJacobianOperator{iip}) where {iip}
    if J.u === nothing
        J_new = SciMLOperators.JacobianOperator(
            J.f, J.jvp_backend; vjp_backend = J.vjp_backend, fu = J.fu
        )
        return J.mode isa JVPMode ? J_new : _with_mode(J_new, J.mode)
    end
    J_new = if iip
        SciMLOperators.JacobianOperator(J.f, J.jvp_backend, J.u, J.fu; vjp_backend = J.vjp_backend)
    else
        SciMLOperators.JacobianOperator(J.f, J.jvp_backend, J.u; vjp_backend = J.vjp_backend, fu = J.fu)
    end
    return J.mode isa JVPMode ? J_new : _with_mode(J_new, J.mode)
end

function Base.show(io::IO, J::ADJacobianOperator{iip}) where {iip}
    mode_str = J.mode isa JVPMode ? "JVP" : "VJP"
    return if J.u === nothing
        print(
            io, "JacobianOperator(", mode_str, ", uninitialized, jvp = ",
            J.jvp_backend, ", vjp = ", J.vjp_backend, ")"
        )
    else
        print(
            io, "JacobianOperator(", mode_str, ", iip = ", iip, ", size = ", size(J),
            ", jvp = ", J.jvp_backend, ", vjp = ", J.vjp_backend, ")"
        )
    end
end

# State updates
function SciMLOperators.update_coefficients(
        J::ADJacobianOperator{iip, T}, u, p, t; kwargs...
    ) where {iip, T}
    u === nothing && return J
    if J.u === nothing
        J_new = SciMLOperators.JacobianOperator(
            J.f, J.jvp_backend, u; vjp_backend = J.vjp_backend, fu = J.fu
        )
        return J.mode isa JVPMode ? J_new : _with_mode(J_new, J.mode)
    end
    if typeof(u) === typeof(J.u) && size(u) == size(J.u)
        u_new = _copy_if_mutable(u)
        fu_new = iip ? copy(J.fu) : J.fu
        return ADJacobianOperator{
            iip, T, typeof(J.mode), typeof(J.f), typeof(J.jvp_backend), typeof(J.vjp_backend),
            typeof(u_new), typeof(fu_new), typeof(J.jvp_prep), typeof(J.vjp_prep), Nothing,
        }(
            J.mode, J.f, J.jvp_backend, J.vjp_backend, u_new, fu_new,
            J.jvp_prep, J.vjp_prep, nothing
        )
    end
    J_new = if iip
        size(u) == size(J.u) || throw(
            DimensionMismatch(
                lazy"in-place JacobianOperator expects state of size $(size(J.u)), got $(size(u))"
            )
        )
        fu_new = similar(J.fu, promote_type(eltype(J.fu), eltype(u)))
        SciMLOperators.JacobianOperator(
            J.f, J.jvp_backend, u, fu_new; vjp_backend = J.vjp_backend
        )
    else
        SciMLOperators.JacobianOperator(J.f, J.jvp_backend, u; vjp_backend = J.vjp_backend)
    end
    return J.mode isa JVPMode ? J_new : _with_mode(J_new, J.mode)
end

function SciMLOperators.update_coefficients!(J::ADJacobianOperator, u, p, t; kwargs...)
    u === nothing && return nothing
    if J.u === nothing
        throw(
            ArgumentError(
                "Cannot update an uninitialized JacobianOperator in-place; construct it with an initial point `u` or use `update_coefficients`."
            )
        )
    end
    if ArrayInterface.ismutable(J.u)
        _update_point!(J.u, u)
    else
        size(u) == size(J.u) || throw(
            DimensionMismatch(lazy"expected state of size $(size(J.u)), got $(size(u))")
        )
        J.u = u
    end
    return nothing
end

# Evaluation convenience for uninitialized operators
function (J::ADJacobianOperator{false, T, M, F, JB, VB, Nothing})(
        w, v, u, p, t; kwargs...
    ) where {T, M, F, JB, VB}
    return LinearAlgebra.mul!(w, SciMLOperators.update_coefficients(J, u, p, t; kwargs...), v)
end

function (J::ADJacobianOperator{false, T, M, F, JB, VB, Nothing})(
        w, v, u, p, t, α, β; kwargs...
    ) where {T, M, F, JB, VB}
    return LinearAlgebra.mul!(w, SciMLOperators.update_coefficients(J, u, p, t; kwargs...), v, α, β)
end

# Helpers for active direction
function _check_jac_initialized(J::ADJacobianOperator)
    J.u === nothing && throw(
        ArgumentError(
            "Cannot apply an uninitialized JacobianOperator; provide an initial point `u`, or call `J(v, u, p, t)` / `update_coefficients(J, u, p, t)`."
        )
    )
    if J.mode isa JVPMode && J.jvp_backend === nothing
        throw(
            ArgumentError(
                "JVP backend was not provided; pass `jvp_backend` to `JacobianOperator`."
            )
        )
    elseif J.mode isa VJPMode && J.vjp_backend === nothing
        throw(
            ArgumentError(
                "VJP backend was not provided; pass `vjp_backend` to `JacobianOperator`."
            )
        )
    end
    return nothing
end

_in_template(J::ADJacobianOperator) = J.mode isa JVPMode ? J.u : J.fu
_out_template(J::ADJacobianOperator) = J.mode isa JVPMode ? J.fu : J.u
_active_backend(J::ADJacobianOperator) = J.mode isa JVPMode ? J.jvp_backend : J.vjp_backend
_in_cache(J::ADJacobianOperator) = J.cache === nothing ? nothing : (J.mode isa JVPMode ? J.cache[1] : J.cache[2])
_out_cache(J::ADJacobianOperator) = J.cache === nothing ? nothing : (J.mode isa JVPMode ? J.cache[2] : J.cache[1])

function _jac_oop(J::ADJacobianOperator, v_arg)
    if J.mode isa JVPMode
        return only(DI.pushforward(J.f, J.jvp_prep, J.jvp_backend, J.u, (v_arg,)))
    else
        return only(DI.pullback(J.f, J.vjp_prep, J.vjp_backend, J.u, (v_arg,)))
    end
end

function _jac_iip!(dy, J::ADJacobianOperator, v_arg)
    if J.mode isa JVPMode
        DI.pushforward!(J.f, J.fu, (dy,), J.jvp_prep, J.jvp_backend, J.u, (v_arg,))
    else
        DI.pullback!(J.f, J.fu, (dy,), J.vjp_prep, J.vjp_backend, J.u, (v_arg,))
    end
    return dy
end

# Action: out-of-place
function Base.:*(J::ADJacobianOperator{iip}, v::AbstractArray) where {iip}
    _check_jac_initialized(J)
    in_tmpl = _in_template(J)
    if v isa AbstractMatrix && size(v) != size(in_tmpl)
        size(v, 1) == size(J, 2) || throw(
            DimensionMismatch(
                lazy"operator has size $(size(J)), got matrix with $(size(v, 1)) rows"
            )
        )
        T = promote_type(eltype(J), eltype(v))
        W = similar(v, T, size(J, 1), size(v, 2))
        LinearAlgebra.mul!(W, J, v)
        return W
    end
    length(v) == size(J, 2) || throw(
        DimensionMismatch(lazy"operator has size $(size(J)), got array of length $(length(v))")
    )
    if iip
        out_tmpl = _out_template(J)
        T = promote_type(eltype(J), eltype(v))
        w = if v isa AbstractVector && !(out_tmpl isa AbstractVector)
            similar(v, T, size(J, 1))
        else
            similar(out_tmpl, T)
        end
        _jac_single!(w, J, v)
        return size(w) == size(v) && size(in_tmpl) == size(out_tmpl) ? w :
            (v isa AbstractVector ? vec(w) : w)
    else
        v_shaped = _shaped_like(in_tmpl, v, _active_backend(J))
        res = _jac_oop(J, v_shaped)
        out_tmpl = _out_template(J)
        if v isa AbstractVector && !(res isa AbstractVector)
            return vec(res)
        elseif size(v) == size(in_tmpl) && size(res) == size(out_tmpl)
            return res
        else
            return reshape(res, size(J, 1))
        end
    end
end

# Action: in-place
function _jac_single!(
        w::AbstractArray, J::ADJacobianOperator{iip}, v::AbstractArray
    ) where {iip}
    in_tmpl = _in_template(J)
    out_tmpl = _out_template(J)
    backend = _active_backend(J)
    enzyme = _is_enzyme_ad(backend)

    # Enzyme pairs each in-place Jacobian tangent with its primal.
    v_arg = if enzyme && !(v isa typeof(in_tmpl))
        T = iip ? eltype(in_tmpl) : eltype(v)
        if ArrayInterface.ismutable(in_tmpl)
            tmp_v = _get_scratch(in_tmpl, _in_cache(J), T)
            copyto!(tmp_v, v)
            tmp_v
        else
            _shaped_like(in_tmpl, v, backend, T)
        end
    else
        size(v) == size(in_tmpl) ? v : reshape(v, size(in_tmpl))
    end

    if !iip
        res = _jac_oop(J, v_arg)
        copyto!(w, res)
        return w
    end

    if v_arg === J.fu || v === J.fu
        v_arg = copy(v_arg)
    end

    T = enzyme ? eltype(out_tmpl) : eltype(w)
    if w === v || w === J.u || w === J.fu || T !== eltype(w)
        tmp_w = _get_scratch(out_tmpl, _out_cache(J), T)
        _jac_iip!(tmp_w, J, v_arg)
        copyto!(w, tmp_w)
    else
        dy, copy_back = _output_tangent_buffer(out_tmpl, w, backend)
        _jac_iip!(dy, J, v_arg)
        copy_back && copyto!(w, dy)
    end
    return w
end

function LinearAlgebra.mul!(w::AbstractArray, J::ADJacobianOperator, v::AbstractArray)
    _check_jac_initialized(J)
    in_tmpl = _in_template(J)
    if v isa AbstractMatrix && size(v) != size(in_tmpl)
        size(w) == (size(J, 1), size(v, 2)) || throw(
            DimensionMismatch(
                lazy"destination has size $(size(w)), expected $((size(J, 1), size(v, 2)))"
            )
        )
        size(v, 1) == size(J, 2) || throw(
            DimensionMismatch(
                lazy"operator has size $(size(J)), got matrix with $(size(v, 1)) rows"
            )
        )
        for j in axes(v, 2)
            _jac_single!(view(w, :, j), J, view(v, :, j))
        end
        return w
    end
    (length(v) == size(J, 2) && length(w) == size(J, 1)) || throw(
        DimensionMismatch(
            lazy"operator has size $(size(J)), got destination length $(length(w)) and source length $(length(v))"
        )
    )
    return _jac_single!(w, J, v)
end

function LinearAlgebra.mul!(
        w::AbstractArray, J::ADJacobianOperator, v::AbstractArray, α::Number, β::Number
    )
    _check_jac_initialized(J)
    if iszero(β)
        LinearAlgebra.mul!(w, J, v)
        isone(α) || rmul!(w, α)
        return w
    end
    in_tmpl = _in_template(J)
    if v isa AbstractMatrix && size(v) != size(in_tmpl)
        size(w) == (size(J, 1), size(v, 2)) || throw(
            DimensionMismatch(
                lazy"destination has size $(size(w)), expected $((size(J, 1), size(v, 2)))"
            )
        )
        size(v, 1) == size(J, 2) || throw(
            DimensionMismatch(
                lazy"operator has size $(size(J)), got matrix with $(size(v, 1)) rows"
            )
        )
        for j in axes(v, 2)
            LinearAlgebra.mul!(view(w, :, j), J, view(v, :, j), α, β)
        end
        return w
    end
    (length(v) == size(J, 2) && length(w) == size(J, 1)) || throw(
        DimensionMismatch(
            lazy"operator has size $(size(J)), got destination length $(length(w)) and source length $(length(v))"
        )
    )
    out_tmpl = _out_template(J)
    tmp_w = _get_scratch(
        out_tmpl, _out_cache(J), promote_type(eltype(J), eltype(v), eltype(w))
    )
    _jac_single!(tmp_w, J, v)
    axpby!(α, vec(tmp_w), β, vec(w))
    return w
end

function Base.convert(::Type{AbstractMatrix}, J::ADJacobianOperator)
    _check_jac_initialized(J)
    return _materialize_matrix(J)
end

Base.Matrix(J::ADJacobianOperator) = convert(AbstractMatrix, J)

end
