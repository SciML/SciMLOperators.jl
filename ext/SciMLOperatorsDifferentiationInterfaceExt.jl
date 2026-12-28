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

_copy_if_mutable(x) = ArrayInterface.ismutable(x) ? copy(x) : x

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

mutable struct ADHessianOperator{T, F, B, U, P, C} <: AbstractSciMLOperator{T}
    const f::F
    const backend::B
    u::U
    prep::P
    cache::C
end

ADHessianOperator(f, b, u, prep, cache) =
    ADHessianOperator{u === nothing ? Any : eltype(u), typeof(f), typeof(b), typeof(u), typeof(prep), typeof(cache)}(
    f, b, u, prep, cache
)

function SciMLOperators.HessianOperator(f, backend::ADTypes.AbstractADType; u = nothing)
    return u === nothing ? ADHessianOperator(f, _dense_ad(backend), nothing, nothing, nothing) :
        SciMLOperators.HessianOperator(f, backend, u)
end

function SciMLOperators.HessianOperator(f, backend::ADTypes.AbstractADType, u::AbstractArray)
    b = _dense_ad(backend)
    x = _copy_if_mutable(u)
    prep = DI.prepare_hvp(f, b, x, (_copy_if_mutable(x),); strict = Val(false))
    return ADHessianOperator(f, b, x, prep, _make_cache(x, x))
end

SciMLOperators.has_adjoint(::ADHessianOperator{T}) where {T} = T <: Real
LinearAlgebra.issymmetric(::ADHessianOperator{T}) where {T} = T <: Real
LinearAlgebra.ishermitian(::ADHessianOperator{T}) where {T} = T <: Real

Base.adjoint(H::ADHessianOperator{T}) where {T <: Real} = H
Base.transpose(H::ADHessianOperator{T}) where {T <: Real} = H

Base.size(H::ADHessianOperator) = (_check_initialized(H); (length(H.u), length(H.u)))

Base.copy(H::ADHessianOperator) = SciMLOperators.HessianOperator(H.f, H.backend; u = H.u)

function Base.show(io::IO, H::ADHessianOperator)
    state = H.u === nothing ? "uninitialized" : "size = $(size(H))"
    return print(io, "HessianOperator(", state, ", backend = ", H.backend, ")")
end

function SciMLOperators.update_coefficients(H::ADHessianOperator, u, p, t; kwargs...)
    u === nothing && return H
    if _same_shape_type(H.u, u)
        return ADHessianOperator(H.f, H.backend, _copy_if_mutable(u), H.prep, nothing)
    end
    return SciMLOperators.HessianOperator(H.f, H.backend, u)
end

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

function _jacobian(::Val{iip}, mode, f, jb, vb, u, fu, jp, vp, cache) where {iip}
    T = u === nothing ? Any : promote_type(eltype(u), eltype(fu))
    return ADJacobianOperator{
        iip, T, typeof(mode), typeof(f), typeof(jb), typeof(vb),
        typeof(u), typeof(fu), typeof(jp), typeof(vp), typeof(cache),
    }(mode, f, jb, vb, u, fu, jp, vp, cache)
end

function _prepare_jacobian(prepare::P, f::F, args, backend, u, seed) where {P, F}
    backend === nothing && return nothing
    isempty(args) || DI.check_inplace(backend) ||
        throw(ArgumentError(lazy"AD backend $backend does not support in-place functions."))
    return prepare(f, args..., backend, u, (_copy_if_mutable(seed),); strict = Val(false))
end

function _build_jacobian(iip::Val{I}, mode, f, jb, vb, u, fu) where {I}
    (jb === nothing && vb === nothing) && throw(ArgumentError("Provide a JVP or VJP backend."))
    jb, vb = _dense_ad(jb), _dense_ad(vb)
    x = _copy_if_mutable(u)
    y = if I
        copy(fu)
    elseif u !== nothing && fu === nothing
        f(x)
    else
        _copy_if_mutable(fu)
    end
    if u === nothing
        return _jacobian(iip, mode, f, jb, vb, x, y, nothing, nothing, nothing)
    end
    args = I ? (y,) : ()
    jp = _prepare_jacobian(DI.prepare_pushforward, f, args, jb, x, x)
    vp = _prepare_jacobian(DI.prepare_pullback, f, args, vb, x, y)
    cache = I ? (similar(x), similar(y)) : _make_cache(x, y)
    return _jacobian(iip, mode, f, jb, vb, x, y, jp, vp, cache)
end

const OptionalBackend = Union{Nothing, ADTypes.AbstractADType}

function SciMLOperators.JacobianOperator(f, jb::OptionalBackend; vjp_backend::OptionalBackend = jb, u::Union{Nothing, AbstractArray} = nothing, fu = nothing)
    return _build_jacobian(Val(false), JVPMode(), f, jb, vjp_backend, u, fu)
end

function SciMLOperators.JacobianOperator(f, jb::OptionalBackend, u::AbstractArray; vjp_backend::OptionalBackend = jb, fu = nothing)
    return _build_jacobian(Val(false), JVPMode(), f, jb, vjp_backend, u, fu)
end

function SciMLOperators.JacobianOperator(f, jb::OptionalBackend, u::AbstractArray, fu::AbstractArray; vjp_backend::OptionalBackend = jb)
    return _build_jacobian(Val(true), JVPMode(), f, jb, vjp_backend, u, fu)
end

function SciMLOperators.has_adjoint(J::ADJacobianOperator)
    return (J.mode isa JVPMode ? J.vjp_backend : J.jvp_backend) !== nothing
end

function Base.adjoint(J::ADJacobianOperator{iip}) where {iip}
    SciMLOperators.has_adjoint(J) || throw(ArgumentError("Provide a backend for the adjoint direction."))
    return _jacobian(
        Val(iip), _flip_mode(J.mode), J.f, J.jvp_backend, J.vjp_backend,
        J.u, J.fu, J.jvp_prep, J.vjp_prep, J.cache
    )
end

function Base.transpose(J::ADJacobianOperator{iip, T}) where {iip, T}
    T <: Real && return adjoint(J)
    return TransposedOperator(J)
end

function Base.size(J::ADJacobianOperator)
    _check_initialized(J)
    return (length(_out_template(J)), length(_in_template(J)))
end

function Base.copy(J::ADJacobianOperator{iip}) where {iip}
    return _build_jacobian(Val(iip), J.mode, J.f, J.jvp_backend, J.vjp_backend, J.u, J.fu)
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

function SciMLOperators.update_coefficients(J::ADJacobianOperator{iip}, u, p, t; kwargs...) where {iip}
    u === nothing && return J
    if _same_shape_type(J.u, u)
        fu = iip ? copy(J.fu) : J.fu
        return _jacobian(
            Val(iip), J.mode, J.f, J.jvp_backend, J.vjp_backend,
            _copy_if_mutable(u), fu, J.jvp_prep, J.vjp_prep, nothing
        )
    end
    fu = J.fu
    if iip
        _check_state_size(J.u, u)
        fu = similar(fu, promote_type(eltype(fu), eltype(u)))
    elseif J.u !== nothing
        fu = nothing
    end
    return _build_jacobian(Val(iip), J.mode, J.f, J.jvp_backend, J.vjp_backend, u, fu)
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

function _apply(J::ADJacobianOperator{true}, v)
    out = _out_template(J)
    T = promote_type(eltype(J), eltype(v))
    w = v isa AbstractVector && !(out isa AbstractVector) ? similar(v, T, length(out)) : similar(out, T)
    return _apply!(w, J, v)
end

function _apply(J::ADJacobianOperator{false}, v)
    input = _in_template(J)
    res = _jac_oop(J, _shaped_like(input, v, _active_backend(J)))
    if v isa AbstractVector && !(res isa AbstractVector)
        return vec(res)
    end
    return size(v) == size(input) && size(res) == size(_out_template(J)) ?
        res : reshape(res, size(J, 1))
end

function _apply!(
        w::AbstractArray, J::ADJacobianOperator{iip}, v::AbstractArray
    ) where {iip}
    in_tmpl = _in_template(J)
    out_tmpl = _out_template(J)
    backend = _active_backend(J)
    enzyme = _is_enzyme_ad(backend)

    # Enzyme pairs each in-place Jacobian tangent with its primal.
    v_arg = _seed(J, v, enzyme && iip ? eltype(in_tmpl) : eltype(v))

    if !iip
        res = _jac_oop(J, v_arg)
        copyto!(w, res)
        return w
    end

    if v_arg === J.fu || v === J.fu
        v_arg = copy(v_arg)
    end

    T = enzyme ? eltype(out_tmpl) : eltype(w)
    dy, copy_back = _destination(w, v, J, out_tmpl, T)
    _jac_iip!(dy, J, v_arg)
    copy_back && copyto!(w, dy)
    return w
end

const ADOperator = Union{ADHessianOperator, ADJacobianOperator}
const LazyADOperator = Union{
    ADHessianOperator{T, F, B, Nothing} where {T, F, B},
    ADJacobianOperator{false, T, M, F, JB, VB, Nothing} where {T, M, F, JB, VB},
}

_make_cache(x, y) = ArrayInterface.ismutable(x) && ArrayInterface.ismutable(y) ?
    (similar(x), similar(y)) : nothing
_same_shape_type(old, u) = typeof(old) === typeof(u) && size(old) == size(u)
_check_state_size(old, u) = size(old) == size(u) ||
    throw(DimensionMismatch(lazy"expected state of size $(size(old)), got $(size(u))"))
_check_initialized(L::ADOperator) = L.u !== nothing ||
    throw(ArgumentError("Provide an initial point or call update_coefficients before applying the operator."))

_in_template(H::ADHessianOperator) = H.u
_out_template(H::ADHessianOperator) = H.u
_active_backend(H::ADHessianOperator) = H.backend
_in_cache(H::ADHessianOperator) = H.cache === nothing ? nothing : H.cache[1]
_out_cache(H::ADHessianOperator) = H.cache === nothing ? nothing : H.cache[2]
_aliases_state(H::ADHessianOperator, w) = w === H.u
_aliases_state(J::ADJacobianOperator, w) = w === J.u || w === J.fu

SciMLOperators.islinear(::ADOperator) = true
SciMLOperators.isconstant(::ADOperator) = false
SciMLOperators.isconvertible(::ADOperator) = false
SciMLOperators.has_mul(L::ADOperator) = _active_backend(L) !== nothing
SciMLOperators.has_mul!(L::ADOperator) = L.u !== nothing && SciMLOperators.has_mul(L)
SciMLOperators.has_concretization(L::ADOperator) = SciMLOperators.has_mul!(L)

function _cache(L::ADHessianOperator, c)
    return ADHessianOperator(L.f, L.backend, L.u, L.prep, c)
end

function _cache(J::ADJacobianOperator{iip}, c) where {iip}
    return _jacobian(
        Val(iip), J.mode, J.f, J.jvp_backend, J.vjp_backend,
        J.u, J.fu, J.jvp_prep, J.vjp_prep, c
    )
end

function SciMLOperators.cache_operator(L::ADOperator, ::AbstractVecOrMat)
    (L.u === nothing || L.cache !== nothing) && return L
    c = _make_cache(_in_template(L), _out_template(L))
    return c === nothing ? L : _cache(L, c)
end

function SciMLOperators.update_coefficients!(L::ADOperator, u, p, t; kwargs...)
    u === nothing && return nothing
    _check_initialized(L)
    _check_state_size(L.u, u)
    if ArrayInterface.ismutable(L.u)
        copyto!(L.u, u)
    else
        L.u = u
    end
    return nothing
end

function (L::LazyADOperator)(w, v, u, p, t; kwargs...)
    return LinearAlgebra.mul!(w, SciMLOperators.update_coefficients(L, u, p, t; kwargs...), v)
end

function (L::LazyADOperator)(w, v, u, p, t, α, β; kwargs...)
    return LinearAlgebra.mul!(w, SciMLOperators.update_coefficients(L, u, p, t; kwargs...), v, α, β)
end

function _destination(w, v, L, out, T)
    shaped = size(w) == size(out) ? w : reshape(w, size(out))
    if w === v || _aliases_state(L, w) || T !== eltype(w) ||
            (_is_enzyme_ad(_active_backend(L)) && !(shaped isa typeof(out)) && ArrayInterface.ismutable(out))
        return _get_scratch(out, _out_cache(L), T), true
    end
    return shaped, false
end

function _apply(H::ADHessianOperator, v)
    arg = _shaped_like(H.u, v, H.backend)
    res = only(DI.hvp(H.f, H.prep, H.backend, H.u, (arg,)))
    return size(res) == size(v) ? res : reshape(res, size(v))
end

function _apply!(w, H::ADHessianOperator, v)
    if !ArrayInterface.ismutable(H.u)
        copyto!(w, _apply(H, v))
        return w
    end
    arg = _seed(H, v, eltype(v))
    dy, copy_back = _destination(w, v, H, H.u, eltype(w))
    DI.hvp!(H.f, (dy,), H.prep, H.backend, H.u, (arg,))
    copy_back && copyto!(w, dy)
    return w
end

function _seed(L, v, T)
    input = _in_template(L)
    backend = _active_backend(L)
    if _is_enzyme_ad(backend) && !(v isa typeof(input)) && ArrayInterface.ismutable(input)
        b = _get_scratch(input, _in_cache(L), T)
        copyto!(b, v)
        return b
    end
    return _shaped_like(input, v, backend, T)
end

_isbatch(L, v) = v isa AbstractMatrix && size(v) != size(_in_template(L))

function _check_action(L, v)
    _check_initialized(L)
    SciMLOperators.has_mul(L) || throw(ArgumentError("Provide a backend for this operator direction."))
    n = _isbatch(L, v) ? size(v, 1) : length(v)
    return n == size(L, 2) || throw(DimensionMismatch(lazy"operator has size $(size(L)), got input dimension $n"))
end

function Base.:*(L::ADOperator, v::AbstractArray)
    _check_action(L, v)
    _isbatch(L, v) || return _apply(L, v)
    w = similar(v, promote_type(eltype(L), eltype(v)), size(L, 1), size(v, 2))
    return LinearAlgebra.mul!(w, L, v)
end

function _scaled_apply!(w, L, v, α, β)
    if iszero(β)
        _apply!(w, L, v)
        isone(α) || rmul!(w, α)
    else
        tmp = _get_scratch(
            _out_template(L), _out_cache(L),
            promote_type(eltype(L), eltype(v), eltype(w))
        )
        _apply!(tmp, L, v)
        axpby!(α, vec(tmp), β, vec(w))
    end
    return w
end

function LinearAlgebra.mul!(w::AbstractArray, L::ADOperator, v::AbstractArray)
    return LinearAlgebra.mul!(w, L, v, true, false)
end

function LinearAlgebra.mul!(w::AbstractArray, L::ADOperator, v::AbstractArray, α::Number, β::Number)
    _check_action(L, v)
    m = size(L, 1)
    if _isbatch(L, v)
        size(w) == (m, size(v, 2)) || throw(DimensionMismatch(lazy"invalid batch destination size $(size(w))"))
        for j in axes(v, 2)
            _scaled_apply!(view(w, :, j), L, view(v, :, j), α, β)
        end
    else
        length(w) == m || throw(DimensionMismatch(lazy"expected destination length $m, got $(length(w))"))
        _scaled_apply!(w, L, v, α, β)
    end
    return w
end

function Base.convert(::Type{AbstractMatrix}, L::ADOperator)
    _check_initialized(L)
    return _materialize_matrix(L)
end

Base.Matrix(L::ADOperator) = convert(AbstractMatrix, L)

end
