module SciMLOperatorsSparseArraysExt

import SciMLOperators
import SparseArrays: sparse, issparse
import SparseArrays
import LinearAlgebra

SparseArrays.sparse(L::SciMLOperators.MatrixOperator) = sparse(L.A)
SparseArrays.issparse(L::SciMLOperators.MatrixOperator) = issparse(L.A)
SparseArrays.sparse(L::SciMLOperators.ScaledOperator) = L.λ * sparse(L.L)
SparseArrays.sparse(L::SciMLOperators.AddedOperator) = sum(sparse, L.ops)
SparseArrays.sparse(L::SciMLOperators.ComposedOperator) = prod(sparse, L.ops)
SparseArrays.sparse(L::SciMLOperators.IdentityOperator) = sparse(LinearAlgebra.I, size(L))
function SparseArrays.sparse(L::SciMLOperators.TensorProductOperator)
    return Base.kron(sparse.(L.ops)...)
end
function SparseArrays.sparse(L::SciMLOperators.BlockDiagonalOperator)
    return SparseArrays.blockdiag(sparse.(L.ops)...)
end
function SparseArrays.sparse(L::SciMLOperators.NullOperator)
    return SparseArrays.spzeros(eltype(L), size(L))
end
SparseArrays.sparse(L::SciMLOperators.TensorSumOperator) = sum(sparse, L.products)

# A single pass over the stored entries, which are the same in `A` and `dA`
function SciMLOperators.add_adjoint_products!(dx, dA::SparseArrays.SparseMatrixCSC, A::SparseArrays.SparseMatrixCSC, y, x, α)
    SparseArrays.nnz(dA) == SparseArrays.nnz(A) || throw(DimensionMismatch("a sparse matrix and its derivative must have the same stored entries"))
    rows, vals, dvals = SparseArrays.rowvals(A), SparseArrays.nonzeros(A), SparseArrays.nonzeros(dA)
    s = zero(eltype(y))
    @inbounds for k in axes(x, 2), j in axes(A, 2)
        x̄, Aᴴy = conj(x[j, k]), zero(eltype(y))
        @simd for i in SparseArrays.nzrange(A, j)
            yᵢ = y[rows[i], k]
            Aᴴy += conj(vals[i]) * yᵢ
            dvals[i] += α * yᵢ * x̄
        end
        isnothing(dx) || (dx[j, k] += α * Aᴴy)
        s += x̄ * Aᴴy
    end
    return s
end

end
