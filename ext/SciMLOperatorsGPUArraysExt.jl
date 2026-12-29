module SciMLOperatorsGPUArraysExt

using GPUArrays: AbstractGPUSparseMatrixCSC, AbstractGPUSparseMatrixCSR
using SciMLOperators: SciMLOperators
using SparseArrays: nonzeros

# Column (or row) of each stored entry, from the compressed pointers
expand(ptr, inds) = (similar(inds) .= searchsortedlast.(Ref(ptr), 1:length(inds)))

stored_indices(A::AbstractGPUSparseMatrixCSC) = (A.rowVal, expand(A.colPtr, A.rowVal))
stored_indices(A::AbstractGPUSparseMatrixCSR) = (expand(A.rowPtr, A.colVal), A.colVal)

function SciMLOperators.adjoint_product!(
        dA::Union{AbstractGPUSparseMatrixCSC, AbstractGPUSparseMatrixCSR}, A, y, x, α
    )
    rows, cols = stored_indices(dA)
    nonzeros(dA) .+= α .* vec(sum(y[rows, :] .* conj.(x[cols, :]); dims = 2))
    return A' * y
end

end
