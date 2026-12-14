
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

@testset "Equality residual at the returned subproblem solution" begin
  c(x) = [x[1]]
  for nlp in (
    ADNLPModel(x -> (x[1] - 2)^2, [0.0], c, [1.0], [1.0]),
    ADNLSModel(x -> [x[1] - 2], [0.0], 1, c, [1.0], [1.0]),
  )
    # Either the initial point is stationary or all trial steps are rejected.
    for (weight, sub_kwargs) in ((100.0, NamedTuple()), (0.0, (η1 = Inf, max_iter = 1)))
      problem = RegularizedNLPModel(nlp, NormL1(weight))
      reported = Float64[]
      stats = solve!(
        ALSolver(problem),
        problem;
        max_iter = 1,
        init_subtol = 0.1,
        atol = 0.1,
        sub_kwargs = sub_kwargs,
        callback = (pb, solver, stats) -> push!(reported, stats.primal_feas),
      )
      @test stats.solution == [0.0]
      residual = norm(cons(nlp, stats.solution) - nlp.meta.lcon, Inf)
      @test length(reported) >= 2
      @test all(==(residual), reported)
      @test stats.primal_feas == residual
      @test stats.status == :max_iter
    end
  end
end
