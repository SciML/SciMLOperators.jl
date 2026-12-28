"""
    HessianOperator(f, backend; u = nothing)
    HessianOperator(f, backend, u)

Construct a matrix-free, state-dependent [`AbstractSciMLOperator`](@ref) representing
the Hessian ``\\nabla^2 f(u)`` of a scalar-valued function `f(x)` using
`DifferentiationInterface.jl` Hessian-vector products (`hvp` / `hvp!`).

Requires loading `DifferentiationInterface` (and an AD backend providing an
`ADTypes.AbstractADType`, such as `AutoForwardDiff()`, `AutoEnzyme()`,
`AutoFiniteDiff()`, or `AutoZygote()`) to activate the
`SciMLOperatorsDifferentiationInterfaceExt` package extension.

# Arguments

  - `f`: Scalar-valued callable `f(x)`.
  - `backend`: An `ADTypes.AbstractADType` backend compatible with
    `DifferentiationInterface.hvp`.
  - `u`: Optional initial point. When omitted (`nothing`), the operator is constructed
    lazily and prepared on the first state update (for example, `H(v, u, p, t)`). When
    provided, `H` is eagerly prepared at `u` and supports `mul!`, `*`, `size`, and
    `concretize` immediately.

# Interface Rules

The operator is linear in the action vector `v`, non-constant (`isconstant(H) == false`),
and symmetric/Hermitian for real `eltype`. Calling `update_coefficients!(H, u, p, t)`
updates the linearization point in place without re-preparing the AD backend and returns
`nothing`; calling `update_coefficients(H, u, p, t)` returns a new operator evaluated at
`u`. `isconvertible(H)` is `false` to avoid eager dense fusion in lazy algebra, while
`has_concretization(H)` is `true` once `u` is set so `concretize(H)` and `Matrix(H)`
materialize the Hessian column by column.

# Examples

```julia
using SciMLOperators, DifferentiationInterface, ForwardDiff

f(x) = sum(x .^ 4)
H = HessianOperator(f, AutoForwardDiff())

u, v = ones(2), ones(2)
H(v, u, nothing, nothing) # [12.0, 12.0]
```
"""
function HessianOperator end

"""
    JacobianOperator(f, jvp_backend; vjp_backend = jvp_backend, u = nothing, fu = nothing)
    JacobianOperator(f, jvp_backend, u; vjp_backend = jvp_backend, fu = nothing)
    JacobianOperator(f!, jvp_backend, u, fu; vjp_backend = jvp_backend)

Construct a matrix-free, state-dependent [`AbstractSciMLOperator`](@ref) representing
the Jacobian ``\\partial f(u) / \\partial u`` of an out-of-place function `f(x)` or an
in-place function `f!(y, x)` using `DifferentiationInterface.jl` pushforwards (JVP) and
pullbacks (VJP).

Requires loading `DifferentiationInterface` (and an AD backend providing an
`ADTypes.AbstractADType`, such as `AutoForwardDiff()`, `AutoEnzyme()`,
`AutoFiniteDiff()`, or `AutoZygote()`) to activate the
`SciMLOperatorsDifferentiationInterfaceExt` package extension.

# Arguments

  - `f` / `f!`: Out-of-place callable `f(x)` returning the output array, or in-place
    callable `f!(y, x)` writing the output into `y`.
  - `jvp_backend`: An `ADTypes.AbstractADType` backend for Jacobian-vector products
    (`pushforward` / `pushforward!`), or `nothing` to skip JVP preparation.
  - `u`: Optional initial point. When omitted (`nothing`) for out-of-place `f`, the
    operator is constructed lazily and prepared on the first state update.
  - `fu`: Optional prototype output array `f(u)` (required for in-place `f!`).

# Keyword Arguments

  - `vjp_backend`: An `ADTypes.AbstractADType` backend for vector-Jacobian products
    (`pullback` / `pullback!`), defaulting to `jvp_backend`. Pass `nothing` to skip VJP
    preparation.

# Interface Rules

By default the operator applies the JVP (`J * v`). Taking `adjoint(J)` (or
`transpose(J)` for real element types) lazily switches to VJP mode (`J' * v`) without
copying the underlying AD preparation. Both directions share the same state `u`, and
composing `J' * J` produces a lazy normal-form operator. `isconvertible(J)` is `false`
to avoid eager dense fusion, while `has_concretization(J)` is `true` once `u` is set so
`concretize(J)` and `Matrix(J)` materialize the current operator column by column.

# Examples

```julia
using SciMLOperators, DifferentiationInterface, ForwardDiff

f(x) = x .^ 2
J = SciMLOperators.JacobianOperator(f, AutoForwardDiff())

u, v = [1.0, 2.0], [3.0, 4.0]
J(v, u, nothing, nothing)  # [6.0, 16.0]
J'(v, u, nothing, nothing) # [6.0, 16.0]
```
"""
function JacobianOperator end
