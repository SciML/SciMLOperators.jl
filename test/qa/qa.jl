using SciMLOperators
using SciMLTesting: run_qa
using ADTypes, DifferentiationInterface, EnzymeCore, LoopVectorization, SparseArrays

# Names needed by the Enzyme rules and `adjoint_product!`, which are not declared public
run_qa(
    SciMLOperators;
    ei_kwargs = (;
        all_explicit_imports_are_public = (; ignore = (:EnzymeRules, :FilterKwargs, :adjoint_product!, :make_zero)),
        all_qualified_accesses_are_public = (; ignore = (:adjoint_product!, :augmented_primal, :reverse)),
    ),
)
