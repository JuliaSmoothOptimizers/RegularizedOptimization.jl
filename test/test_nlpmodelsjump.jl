using Test
using JuMP, NLPModelsJuMP, RegularizedOptimization
import RegularizedProblems

function lasso(; bounds = false, subset = false)
  model = Model(NLPModelsJuMP.Optimizer)
  set_attribute(model, "solver", R2)
  set_silent(model)
  if bounds
    @variable(model, -5 <= x[1:2] <= 5, start = 1.0)
  else
    @variable(model, x[1:2], start = 1.0)
  end
  h = subset ? 3 * abs(x[1]) : 3 * sum(abs.(x))
  # argmin (t - 2)^2 + 3|t| is t = 1/2
  @objective(model, Min, (x[1] - 2)^2 + exp(x[2] - 2) - x[2] + x[2]^2 / 2 + h)
  optimize!(model)
  return model, x
end

@testset "JuMP: R2" begin
  model, x = lasso()
  nlp, _ = NLPModelsJuMP.nlp_model(NLPModelsJuMP.model_format(R2), model)
  @test nlp isa RegularizedProblems.RegularizedNLPModel
  @test termination_status(model) == MOI.LOCALLY_SOLVED
  # x₂: e^(t-2) - 1 + t + 3 sign(t) = 0 has no solution with t > 0, so t = 0
  @test value.(x) ≈ [0.5, 0.0] atol = 1e-4
  @test objective_value(model) ≈ 2.25 + exp(-2) + 1.5 atol = 1e-6
end

@testset "JuMP: regularizer on a subset" begin
  @test_throws ErrorException lasso(subset = true)
  model, x = lasso(bounds = true, subset = true)
  @test termination_status(model) == MOI.LOCALLY_SOLVED
  # x₂ minimizes e^(t-2) - t + t²/2, i.e. e^(t-2) - 1 + t = 0, t ≈ 0.84
  @test value(x[1]) ≈ 0.5 atol = 1e-4
  @test exp(value(x[2]) - 2) - 1 + value(x[2]) ≈ 0 atol = 1e-4
end

@testset "JuMP: no regularizer" begin
  model = Model(NLPModelsJuMP.Optimizer)
  set_attribute(model, "solver", R2)
  @variable(model, x)
  @objective(model, Min, x^2)
  @test_throws ErrorException optimize!(model)
end
