using SciMLOperators, Test

# SciMLJacobianOperators exports its own `JacobianOperator`. A module that loads both
# packages must keep resolving the unqualified constructor to SciMLJacobianOperators.
@testset "JacobianOperator next to SciMLJacobianOperators" begin
    m = Module(:JacobianExportCheck)
    Core.eval(
        m, quote
            using ADTypes: AutoForwardDiff
            using DifferentiationInterface
            using ForwardDiff
            using SciMLBase: NonlinearProblem
            using SciMLJacobianOperators
            using SciMLOperators

            prob = NonlinearProblem((u, p) -> u .^ 2, [2.0, 3.0])
            u = [2.0, 3.0]
            J = JacobianOperator(
                prob, u .^ 2, u; jvp_autodiff = AutoForwardDiff(),
                vjp_autodiff = AutoForwardDiff()
            )
            Jnew = SciMLOperators.JacobianOperator(x -> x .^ 2, AutoForwardDiff(), u)
        end
    )
    @test Core.eval(m, :(J(ones(2), u, nothing))) == [4.0, 6.0]
    @test Core.eval(m, :(Jnew(ones(2), u, nothing, nothing))) == [4.0, 6.0]
end
