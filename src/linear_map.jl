"""
    linear_map(f, L::AbstractSciMLOperator; expand = false)
    linear_map(fλ, f, L::AbstractSciMLOperator; expand = false)

Apply `f` to every matrix of `L` and `fλ` to every scalar coefficient. The
coefficients keep their update functions, so a time-dependent `L` gives a
time-dependent result, and `f` is called once per matrix when the operator is
built, not at every `(u, p, t)`.

`L` is read as a tree of sums, products and scalings (`AddedOperator`,
`ComposedOperator` and `ScaledOperator`). Every other operator of the tree is a
leaf, which must be constant and concretizable, and is replaced by
`MatrixOperator(f(concretize(leaf)))`.

# Arguments

  - `fλ`: Function applied to the coefficient `λ` of every `ScaledOperator`, an
    `AbstractSciMLScalarOperator`. Defaults to `identity`.
  - `f`: Function applied to every matrix.
  - `L::AbstractSciMLOperator`: Operator to map.

# Keyword Arguments

  - `expand = false`: How a product `A * B` is mapped.

      + `false`: the tree of `L` is kept and every factor is mapped, giving
        `f(A) * f(B)`. This is equal to `f(A * B)` only when `f` preserves
        products, e.g. `M -> P * M * P'` with `P' * P == I`.
      + `true`: the products of sums are expanded into sums of products, the
        matrices of each product are multiplied, and `f` is applied to the
        result, giving `f(A * B)`. This is exact for every linear `f`, but the
        number of terms of a product is the product of the numbers of terms of
        its factors.

# Returns

An `AbstractSciMLOperator` built from `MatrixOperator`s, `ScaledOperator`s,
`AddedOperator`s and, when `expand = false`, `ComposedOperator`s.

# Errors

Throws an `ArgumentError` if a leaf of `L` is not constant (`isconstant`) or
not concretizable (`has_concretization`), e.g. a `MatrixOperator` with an
update function.

# Examples

The top-left block of a product is not the product of the top-left blocks:

```julia
using SciMLOperators

A = MatrixOperator([0.0 1.0; 1.0 0.0])
λ = ScalarOperator(0.0; update_func = (a, u, p, t) -> t)
L = λ * A * A                          # L(t) = t * I
f = M -> M[1:1, 1:1]                   # top-left block

L1 = linear_map(f, L; expand = true)   # f(A * A): L1(t) = [t]
L2 = linear_map(f, L)                  # f(A) * f(A): L2(t) = [0]

v = ones(1)
L1(v, nothing, nothing, 2.0)           # [2.0]
L2(v, nothing, nothing, 2.0)           # [0.0]
```

With `fλ = conj`, antilinear maps work too, e.g. the adjoint, which reverses
the order of products and therefore needs `expand = true`:

```julia
Ladj = linear_map(conj, adjoint, L; expand = true)   # Ladj(t) = L(t)'
```
"""
function linear_map(fλ, f, L::AbstractSciMLOperator; expand::Bool = false)
    return expand ? _expanded_map(fλ, f, L) : _tree_map(fλ, f, L)
end
linear_map(f, L::AbstractSciMLOperator; kwargs...) = linear_map(identity, f, L; kwargs...)

# expand = false: map every coefficient and every leaf, keeping the tree
_tree_map(fλ, f, L::ScaledOperator) = ScaledOperator(fλ(L.λ), _tree_map(fλ, f, L.L))
_tree_map(fλ, f, L::AddedOperator) = AddedOperator(map(op -> _tree_map(fλ, f, op), L.ops))
_tree_map(fλ, f, L::ComposedOperator) = ComposedOperator(
    map(op -> _tree_map(fλ, f, op), L.ops)...
  )
_tree_map(fλ, f, L::AbstractSciMLOperator) = MatrixOperator(f(_leaf_matrix(L)))

# expand = true: write L as a sum of terms λ * M
function _expanded_map(fλ, f, L::AbstractSciMLOperator)
    return sum(_terms(L)) do (λ, M)
        isnothing(λ) ? MatrixOperator(f(M)) : fλ(λ) * MatrixOperator(f(M))
    end
end

# the terms (λ, M) of L, where λ is `nothing` for a term without a coefficient;
# the matrices of a product are multiplied, so that f is applied to the product
_terms(L::ScaledOperator) = [(_mul(L.λ, λ), M) for (λ, M) in _terms(L.L)]
_terms(L::AddedOperator) = mapreduce(_terms, vcat, L.ops)
_terms(L::ComposedOperator) = mapfoldl(
  _terms, (A, B) -> [(_mul(λa, λb), Ma * Mb) for (λa, Ma) in A for (λb, Mb) in B], L.ops
)
_terms(L::AbstractSciMLOperator) = [(nothing, _leaf_matrix(L))]

# product of two coefficients, where `nothing` means no coefficient
_mul(a, b) = isnothing(a) ? b : isnothing(b) ? a : a * b

# the matrix of a leaf of the tree, which f is applied to once, * to ensure size
function _leaf_matrix(L::AbstractSciMLOperator)
    has_concretization(L) || throw(
        ArgumentError("linear_map cannot map a $(nameof(typeof(L))): it has no matrix form (`has_concretization` is false).")
    )
    isconstant(L) || throw(
        ArgumentError("linear_map cannot map a time-dependent $(nameof(typeof(L))). Put the time dependence in a coefficient instead, e.g. `ScalarOperator(0.0; update_func) * MatrixOperator(A)`.")
    )
    return concretize(L)
end
