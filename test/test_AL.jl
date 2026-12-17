using Test
using ADNLPModels, NLPModelsModifiers, OptimizationProblems.ADNLPProblems
using ProximalOperators, RegularizedOptimization

@testset "Augmented Lagrangian multipliers" begin
  # At x = 1, stationarity of x² + |x| + y(x - 1) gives y = -3.
  nlp = ADNLPModel(x -> x[1]^2, [1.0], x -> [x[1] - 1], [0.0], [0.0])
  stats = AL(nlp, NormL1(1.0), y = [-3.0], init_subtol = 1e-6, max_iter = 1)
  @test stats.status == :first_order
  @test stats.solution ≈ [1.0]
  @test stats.multipliers_reliable
  @test stats.multipliers ≈ [-3.0]
end

problem_list = [:hs8]

@testset "Augmented Lagrangian" begin
  for problem in problem_list
    nlp = eval(problem)(backend = :optimized)
    for h in (NormL1(1.0),)
      stats =
        AL(nlp, h, subsolver = R2Solver, atol = 1e-3, verbose = 1, sub_kwargs = (max_iter = 1000,))
      @test stats.status == :first_order
      @test stats.primal_feas <= 1e-2
      @test stats.dual_feas <= 1e-2
      @test length(stats.solution) == nlp.meta.nvar
      @test typeof(stats.solution) == typeof(nlp.meta.x0)

      stats = AL(
        LBFGSModel(nlp),
        h,
        subsolver = R2NSolver,
        atol = 1e-3,
        verbose = 1,
        sub_kwargs = (max_iter = 1000,),
      )
      @test stats.status == :first_order
      @test stats.primal_feas <= 1e-2
      @test stats.dual_feas <= 1e-2
      @test length(stats.solution) == nlp.meta.nvar
      @test typeof(stats.solution) == typeof(nlp.meta.x0)
    end
    finalize(nlp)
  end
end
