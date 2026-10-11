module RegularizedOptimizationNLPModelsJuMPExt

import NLPModelsJuMP
import RegularizedOptimization
using ProximalOperators: NormL1
using RegularizedProblems: RegularizedNLPModel

const MOI = NLPModelsJuMP.MOI
const RO = RegularizedOptimization

# Solvers of `f + h` for a smooth `f`, given as a `RegularizedNLPModel`.
const _RegularizedSolver = Union{
  Type{<:RO.R2Solver},
  Type{<:RO.R2NSolver},
  Type{<:RO.R2DHSolver},
  Type{<:RO.TRSolver},
  Type{<:RO.TRDHSolver},
}

const _RegularizedSolverInstance =
  Union{RO.R2Solver, RO.R2NSolver, RO.R2DHSolver, RO.TRSolver, RO.TRDHSolver}

function NLPModelsJuMP.execution_stats(::_RegularizedSolverInstance, nlp)
  return RO.RegularizedExecutionStats(nlp)
end

# The terms `λ * abs(x[i])` of `f` as `i => λ`, or `nothing` if `f` is not a
# (scaled) sum of such terms.
_l1_terms(::Any) = nothing

function _l1_terms(f::MOI.ScalarNonlinearFunction)
  if f.head === :abs && length(f.args) == 1
    arg = only(f.args)
    arg isa MOI.VariableIndex && return [arg => 1.0]
    if arg isa MOI.ScalarAffineFunction && iszero(MOI.constant(arg))
      arg = MOI.Utilities.canonical(arg)
      if length(arg.terms) == 1
        term = only(arg.terms)
        return [term.variable => abs(term.coefficient)]
      end
    end
  elseif f.head === :* && length(f.args) == 2
    for (c, g) in (f.args, reverse(f.args))
      c isa Real && c >= 0 || continue
      terms = _l1_terms(g)
      terms === nothing || return [vi => c * λ for (vi, λ) in terms]
    end
  elseif f.head === :+
    terms = map(_l1_terms, f.args)
    any(isnothing, terms) || return reduce(vcat, terms)
  end
  return nothing
end

"""
Split the objective `f + h` of `src` into the smooth part `f` and the terms
`i => λ` of `h(x) = Σ λ * |x[i]|`. The summands of the objective recognized as
part of `h` are those of the form `λ * abs(x[i])` or sums of such terms; `f` is
the sum of the other summands.
"""
function _split_objective(src::MOI.ModelLike)
  MOI.get(src, MOI.ObjectiveSense()) == MOI.MIN_SENSE ||
    error("RegularizedOptimization solvers can only minimize")
  F = MOI.get(src, MOI.ObjectiveFunctionType())
  objective = MOI.get(src, MOI.ObjectiveFunction{F}())
  summands = if objective isa MOI.ScalarNonlinearFunction && objective.head === :+
    objective.args
  else
    Any[objective]
  end
  smooth = Any[]
  regularizer = Pair{MOI.VariableIndex, Float64}[]
  for summand in summands
    terms = _l1_terms(summand)
    terms === nothing ? push!(smooth, summand) : append!(regularizer, terms)
  end
  isempty(regularizer) && error(
    "The objective must be the sum of a smooth function and of a regularizer of the form `λ * abs(x[i])`",
  )
  f = if isempty(smooth)
    zero(MOI.ScalarAffineFunction{Float64})
  elseif length(smooth) == 1 && !(only(smooth) isa Real)
    only(smooth)
  else
    MOI.ScalarNonlinearFunction(:+, smooth)
  end
  return f, regularizer
end

function _regularizer(regularizer, index_map, nlp)
  λ = last(first(regularizer))
  all(term -> last(term) ≈ λ, regularizer) ||
    error("The regularizer `Σ λᵢ * |x[i]|` must have the same coefficient `λᵢ` for every variable")
  selected = [index_map[vi].value for vi in first.(regularizer)]
  allunique(selected) || error("Each variable must appear in at most one `abs` of the regularizer")
  sort!(selected)
  # Without bounds, the solvers apply `h` to every variable.
  has_bounds = any(isfinite, nlp.meta.lvar) || any(isfinite, nlp.meta.uvar)
  if !has_bounds && selected != 1:(nlp.meta.nvar)
    error("A regularizer on a subset of the variables is only supported with variable bounds")
  end
  return NormL1(λ), selected
end

function NLPModelsJuMP.nlp_model(::_RegularizedSolver, src::MOI.ModelLike; kws...)
  f, regularizer = _split_objective(src)
  smooth = MOI.Utilities.UniversalFallback(MOI.Utilities.Model{Float64}())
  smooth_map = MOI.copy_to(smooth, src)
  f = MOI.Utilities.map_indices(smooth_map, f)
  MOI.set(smooth, MOI.ObjectiveFunction{typeof(f)}(), f)
  nlp, nlp_map = NLPModelsJuMP.nlp_model(smooth; kws...)
  index_map = MOI.Utilities.IndexMap()
  for vi in MOI.get(src, MOI.ListOfVariableIndices())
    index_map[vi] = nlp_map[smooth_map[vi]]
  end
  h, selected = _regularizer(regularizer, index_map, nlp)
  return RegularizedNLPModel(nlp, h, selected), index_map
end

end
