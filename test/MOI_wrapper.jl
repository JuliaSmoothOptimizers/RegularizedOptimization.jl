using Test
using JuMP, NLPModelsJuMP, RegularizedOptimization

@testset "MathOptInterface" begin
  model = MOI.instantiate(NLPModelsJuMP.Optimizer, with_bridge_type = Float64)
  MOI.set(model, MOI.RawOptimizerAttribute("solver"), R2)
  MOI.set(model, MOI.Silent(), true)
  config = MOI.Test.Config(exclude = Any[
    # The standard solve tests lack the ℓ₁ regularizer required by the JuMP interface.
    MOI.optimize!,
    # NLPModelsJuMP does not report a solver version.
    MOI.SolverVersion,
  ])
  MOI.Test.runtests(
    model,
    config,
    # This test calls optimize! on feasibility models. The wrapper checks the
    # objective before copying the unsupported attributes.
    exclude = ["test_model_copy_to_UnsupportedAttribute"],
  )

  @testset "R2 with an ℓ₁ regularizer" begin
    MOI.empty!(model)
    x = MOI.add_variable(model)
    h = MOI.ScalarNonlinearFunction(:abs, Any[-2.0 * x])
    f = MOI.ScalarNonlinearFunction(:+, Any[(x - 2.0) ^ 2, h])
    MOI.set(model, MOI.ObjectiveSense(), MOI.MIN_SENSE)
    MOI.set(model, MOI.ObjectiveFunction{typeof(f)}(), f)
    MOI.optimize!(model)
    @test MOI.get(model, MOI.TerminationStatus()) == MOI.LOCALLY_SOLVED
    @test MOI.get(model, MOI.PrimalStatus()) == MOI.FEASIBLE_POINT
    @test MOI.get(model, MOI.DualStatus()) == MOI.NO_SOLUTION
    @test MOI.get(model, MOI.VariablePrimal(), x) ≈ 1.0 atol = 1e-4
    @test MOI.get(model, MOI.ObjectiveValue()) ≈ 3.0 atol = 1e-6
  end
end
