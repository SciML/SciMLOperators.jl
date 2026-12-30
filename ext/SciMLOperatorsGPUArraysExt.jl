module SciMLOperatorsGPUArraysExt

using GPUArrays: AbstractGPUSparseMatrixCSC, AbstractGPUSparseMatrixCSR
using SciMLOperators: SciMLOperators
using SparseArrays: nonzeros

# Column (or row) of each stored entry, from the compressed pointers
expand(ptr, inds) = (similar(inds) .= searchsortedlast.(Ref(ptr), 1:length(inds)))

stored_indices(A::AbstractGPUSparseMatrixCSC) = (A.rowVal, expand(A.colPtr, A.rowVal))
stored_indices(A::AbstractGPUSparseMatrixCSR) = (expand(A.rowPtr, A.colVal), A.colVal)

function SciMLOperators.add_outer_product!(dA::Union{AbstractGPUSparseMatrixCSC, AbstractGPUSparseMatrixCSR}, y, x, α)
    rows, cols = stored_indices(dA)
    nonzeros(dA) .+= α .* vec(mapreduce((yᵢ, xⱼ) -> yᵢ * conj(xⱼ), +, view(y, rows, :), view(x, cols, :); dims = 2))
    return dA
end

end
