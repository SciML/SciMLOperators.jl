using SciMLOperators
using SciMLTesting: run_qa
using ADTypes, DifferentiationInterface, EnzymeCore, LoopVectorization, SparseArrays

# Names needed by the Enzyme rules, which are not declared public
run_qa(
    SciMLOperators;
    ei_kwargs = (;
        all_explicit_imports_are_public = (; ignore = (:EnzymeRules, :FilterKwargs, :make_zero)),
        all_qualified_accesses_are_public = (; ignore = (:augmented_primal, :reverse)),
    ),
)
