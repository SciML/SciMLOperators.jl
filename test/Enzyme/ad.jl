using DifferentiationInterface, LinearAlgebra, SciMLOperators, Test
import Enzyme

@testset "In-place Enzyme Jacobian after a Float32 state update" begin
    function f!(y, x)
        y[1] = x[1]^2 * x[2]
        y[2] = x[1] * x[2]^2
        return nothing
    end

    J = SciMLOperators.JacobianOperator(f!, AutoEnzyme(), [2.0, -0.5], zeros(2))
    u, v = Float32[1.5, 1.25], Float32[0.5, -1]
    a, b = u
    ref = [2 * a * b a^2; b^2 2 * a * b]
    J32 = update_coefficients(J, u, nothing, nothing)
    J32_adj = update_coefficients(J', u, nothing, nothing)
    @test J32 * Float64.(v) ≈ ref * v
    @test mul!(similar(v), J32, v) ≈ ref * v
    @test J32_adj * v ≈ ref' * v
    @test J'(v, u, nothing, nothing) ≈ ref' * v
    @test Matrix(J32_adj) ≈ ref'

    w = Float64.(v)
    @test mul!(w, J32_adj, w) ≈ ref' * v
    w .= v
    @test mul!(w, J32_adj, v, 2, 3) ≈ 2 * (ref' * v) + 3 * v
end
