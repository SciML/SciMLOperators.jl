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

# Both products in a single pass over the stored entries
function SciMLOperators.adjoint_product!(dA::SparseArrays.SparseMatrixCSC, A::SparseArrays.SparseMatrixCSC, y, x, α)
    rows, vals, dvals = SparseArrays.rowvals(A), SparseArrays.nonzeros(A), SparseArrays.nonzeros(dA)
    Aᴴy = similar(x)
    @inbounds for k in axes(x, 2), j in axes(A, 2)
        αx̄ = α * conj(x[j, k])
        s = zero(eltype(Aᴴy))
        @simd for i in SparseArrays.nzrange(A, j)
            yᵢ = y[rows[i], k]
            s += conj(vals[i]) * yᵢ
            dvals[i] += yᵢ * αx̄
        end
        Aᴴy[j, k] = s
    end
    return Aᴴy
end

end
