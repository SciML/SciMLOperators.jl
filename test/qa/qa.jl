using SciMLOperators
using SciMLTesting: run_qa
using ADTypes, DifferentiationInterface, EnzymeCore, LoopVectorization, SparseArrays

# Names needed by the Enzyme rules and `add_adjoint_products!`, which are not declared public
run_qa(
    SciMLOperators;
    ei_kwargs = (;
        all_explicit_imports_are_public = (; ignore = (:EnzymeRules, :FilterKwargs, :add_adjoint_products!, :make_zero)),
        all_qualified_accesses_are_public = (; ignore = (:add_adjoint_products!, :augmented_primal, :reverse)),
    ),
)
