# RegularizedOptimization

[![CI](https://github.com/JuliaSmoothOptimizers/RegularizedOptimization.jl/actions/workflows/ci.yml/badge.svg)](https://github.com/JuliaSmoothOptimizers/RegularizedOptimization.jl/actions/workflows/ci.yml)
[![](https://img.shields.io/badge/docs-latest-3f51b5.svg)](https://JuliaSmoothOptimizers.github.io/RegularizedOptimization.jl/dev)
[![codecov](https://codecov.io/gh/JuliaSmoothOptimizers/RegularizedOptimization.jl/branch/master/graph/badge.svg?token=lTbRmyBspS)](https://codecov.io/gh/JuliaSmoothOptimizers/RegularizedOptimization.jl)
[![DOI](https://zenodo.org/badge/160387219.svg)](https://zenodo.org/badge/latestdoi/160387219)

## How to cite

If you use RegularizedOptimization.jl in your work, please cite using the format given in [CITATION.bib](CITATION.bib).

## Synopsis

This package contains solvers to solve regularized optimization problems of the form

<p align="center">
minₓ f(x) + h(x)
</p>

where f: ℝⁿ → ℝ has Lipschitz-continuous gradient and h: ℝⁿ → ℝ is lower semi-continuous and proper.
The smooth term f describes the objective to minimize while the role of the regularizer h is to select
a solution with desirable properties: minimum norm, sparsity below a certain level, maximum sparsity, etc.
Both f and h can be nonconvex.

## Installation

To install the package, hit `]` from the Julia command line to enter the package manager and type
```julia
pkg> add RegularizedOptimization
```

## Use with JuMP

To use RegularizedOptimization with [JuMP](https://jump.dev/), install JuMP and
[NLPModelsJuMP](https://github.com/JuliaSmoothOptimizers/NLPModelsJuMP.jl) v0.16.
This example uses `NLPModelsJuMP.Optimizer` with the `R2` solver to minimize an
ℓ₁-regularized least-squares objective.

```julia
using JuMP, NLPModelsJuMP, RegularizedOptimization

model = Model(NLPModelsJuMP.Optimizer)
set_attribute(model, "solver", R2)
set_silent(model)
@variable(model, x[1:2])
@objective(model, Min, (x[1] - 2)^2 + (x[2] + 1)^2 + 3 * sum(abs.(x)))
optimize!(model)
assert_is_solved_and_feasible(model)
value.(x)  # approximately [0.5, 0.0]
```

`R2` accepts unconstrained and bound-constrained problems. Write the objective as
a smooth function plus `λ * sum(abs.(x))` with a common nonnegative weight `λ`.
With variable bounds, you can regularize just a subset of the variables.

## What is Implemented?

Please refer to the documentation.

## Related Software

* [RegularizedProblems.jl](https://github.com/JuliaSmoothOptimizers/RegularizedProblems.jl)
* [ShiftedProximalOperators.jl](https://github.com/JuliaSmoothOptimizers/ShiftedProximalOperators.jl)

## References

1. A. Y. Aravkin, R. Baraldi and D. Orban, *A Proximal Quasi-Newton Trust-Region Method for Nonsmooth Regularized Optimization*, SIAM Journal on Optimization, 32(2), pp.900&ndash;929, 2022. Technical report: https://arxiv.org/abs/2103.15993
2. A. Y. Aravkin, R. Baraldi and D. Orban, *A Levenberg-Marquardt Method for Nonsmooth Regularized Least Squares*, SIAM Journal on Scientific Computing, 46(4), pp.A2557&ndash;A2581, 2024. Technical report: https://arxiv.org/abs/2301.02347
3. G. Leconte and D. Orban, *The Indefinite Proximal Gradient Method*, Computational Optimization and Applications, 91(2), pp.861&ndash;903, 2025. Technical report: https://arxiv.org/abs/2309.08433

```bibtex
@article{   aravkin-baraldi-orban-2022,
  author  = {Aravkin, Aleksandr Y. and Baraldi, Robert and Orban, Dominique},
  title   = {A Proximal Quasi-{N}ewton Trust-Region Method for Nonsmooth Regularized Optimization},
  journal = {SIAM J. Optim.},
  year    = 2022,
  volume  = 32,
  number  = 2,
  pages   = {900--929},
  doi     = {10.1137/21M1409536},
}

@article{   aravkin-baraldi-orban-2024,
  author  = {A. Y. Aravkin and R. Baraldi and D. Orban},
  title   = {A {L}evenberg–{M}arquardt Method for Nonsmooth Regularized Least Squares},
  journal = {SIAM J. Sci. Comput.},
  year    = 2024,
  volume  = 46,
  number  = 4,
  pages   = {A2557--A2581},
  doi     = {10.1137/22M1538971},
}

@article{   leconte-orban-2025,
  author  = {G. Leconte and D. Orban},
  title   = {The Indefinite Proximal Gradient Method},
  journal = {Comput. Optim. Appl.},
  year    = 2025,
  volume  = 91,
  number  = 2,
  pages   = {861--903},
  doi     = {10.1007/s10589-024-00604-5},
}
```

## Contributing 

Please refer to [this](https://jso.dev/contributing/) for contribution guidelines.
