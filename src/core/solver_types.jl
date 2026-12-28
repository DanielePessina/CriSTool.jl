## Solver
"""
    AbstractSolver

Abstract supertype for all numerical solvers used in crystallization simulations.
"""
abstract type AbstractSolver end

"""
    AbstractDiscretisedSolver <: AbstractSolver

Abstract supertype for discretised numerical solvers.
"""
abstract type AbstractDiscretisedSolver <: AbstractSolver end

"""
    AbstractMomentSolver <: AbstractSolver

Abstract supertype for compact population solvers that work with moment or
quadrature representations of the crystal-size distribution rather than values
on a fixed length mesh. `MoM` and `QMOM` evolve raw moments; `DQMOM` evolves
the corresponding direct quadrature variables.
"""
abstract type AbstractMomentSolver <: AbstractSolver end

"""
    FiniteVol <: AbstractDiscretisedSolver

Finite volume solver for crystallization population balance equations.

Fields:
- `meshsize::Int64`: Number of mesh points (default: 200)
- `lmin::Float64`: Minimum crystal size (default: 0.0)
- `lmax::Float64`: Maximum crystal size (default: 50.0e-6)
- `cell_face::LinRange{Float64,Int64}`: Cell face positions
- `cell_centre::LinRange{Float64,Int64}`: Cell center positions
- `cell_dL::Float64`: Cell size
- `timestepping_algorithm`: an OrdinaryDiffEq algorithm instance such as
  `Tsit5()` or `SSPRK43()`, or `nothing` (default) for the solver's own choice.
- `reltol::Float64`: Scalar relative tolerance for ODE solver.
- `abstol::Float64`: Scalar absolute tolerance for ODE solver.
- `auto_abstol::Bool`: `false` uses the fixed `abstol`/`reltol` pair; `true` attaches
the DiffEqCallbacks `AutoAbstol` callback (per-component running absolute tolerance
`abstol[i] = max(configured floor[i], max(|u[i]| so far) * reltol)`) for disparate-scale states.
- `cfl::Float64`: Largest time step as a CFL number, `|G| dt / cell_dL`, with `G` the net
  growth or dissolution rate at the start of the step (default: 0.5; `Inf` removes the
  limit). Above about 0.8, gradients can be badly wrong although the simulated values stay
  accurate. An explicitly empty `callback = CallbackSet()` also turns the limit off for
  one `solve`.
"""
Base.@kwdef @concrete struct FiniteVol <: AbstractDiscretisedSolver
    meshsize::Int64 = 200
    lmin::Float64 = 0.0
    lmax::Float64 = 50.0e-6
    cell_face::LinRange{Float64, Int64} = LinRange(lmin, lmax, meshsize + 1)
    cell_centre::LinRange{Float64,
                          Int64} = 0.5 .*
                                   (cell_face[2:end] .+ cell_face[1:(end - 1)])
    cell_dL::Float64 = cell_centre[2] - cell_centre[1]
    timestepping_algorithm = nothing
    # Tolerances re-derived for the SI seconds kernel (Step 3): the default
    # loose pair (1e-2/1e-6) made FV gradients disagree with finite differences
    # and allowed negative-density overshoot under the faster nm/s dynamics.
    reltol::Float64 = 1e-4
    abstol::Float64 = 1e-10
    auto_abstol::Bool = false
    cfl::Float64 = 0.5
end

"""
    WENO <: AbstractDiscretisedSolver

Weighted Essentially Non-Oscillatory (WENO) solver for crystallization population balance equations.

Fields:
- `meshsize::Int64`: Number of mesh points (default: 200)
- `lmin::Float64`: Minimum crystal size (default: 0.0)
- `lmax::Float64`: Maximum crystal size (default: 50.0e-6)
- `cell_face::LinRange{Float64,Int64}`: Cell face positions
- `cell_centre::LinRange{Float64,Int64}`: Cell center positions
- `cell_dL::Float64`: Cell size
- `timestepping_algorithm`: an OrdinaryDiffEq algorithm instance such as
  `Tsit5()` or `SSPRK43()`, or `nothing` (default) for the solver's own choice.
- `reltol::Float64`: Scalar relative tolerance for ODE solver.
- `abstol::Float64`: Scalar absolute tolerance for ODE solver.
- `auto_abstol::Bool`: `false` uses the fixed `abstol`/`reltol` pair; `true` attaches
the DiffEqCallbacks `AutoAbstol` callback (per-component running absolute tolerance
`abstol[i] = max(configured floor[i], max(|u[i]| so far) * reltol)`) for disparate-scale states.
- `cfl::Float64`: Largest time step as a CFL number, `|G| dt / cell_dL`, with `G` the net
  growth or dissolution rate at the start of the step (default: 0.5, as in `FiniteVol`; `Inf` removes the
  limit). Above about 0.8, gradients can be badly wrong although the simulated values stay
  accurate. An explicitly empty `callback = CallbackSet()` also turns the limit off for
  one `solve`.
"""
Base.@kwdef @concrete struct WENO <: AbstractDiscretisedSolver
    meshsize::Int64 = 200
    lmin::Float64 = 0.0
    lmax::Float64 = 50.0e-6
    cell_face::LinRange{Float64, Int64} = LinRange(lmin, lmax, meshsize + 1)
    cell_centre::LinRange{Float64,
                          Int64} = 0.5 .*
                                   (cell_face[2:end] .+ cell_face[1:(end - 1)])
    cell_dL::Float64 = cell_centre[2] - cell_centre[1]
    timestepping_algorithm = nothing
    # Tolerances re-derived for the SI seconds kernel (Step 3); see FiniteVol.
    reltol::Float64 = 1e-4
    abstol::Float64 = 1e-10
    auto_abstol::Bool = false
    cfl::Float64 = 0.5
end

"""
    MoM <: AbstractMomentSolver

Method of Moments solver for crystallization population balance equations.

Fields:
- `nmoments::Int64`: Highest tracked moment order. The state holds
  moments `µ0 .. µ_nmoments` plus the solvent-phase concentration
  (`nmoments + 2` states). Must be `>= 2` (the concentration closure uses
  `µ2`); `d43 = µ4/µ3` requires `nmoments >= 4` (the default).
- `timestepping_algorithm`: an OrdinaryDiffEq algorithm instance such as
  `Tsit5()` or `SSPRK43()`, or `nothing` (default) for the solver's own choice.
- `reltol::Float64`: Scalar relative tolerance for ODE solver.
- `abstol::Float64`: Scalar absolute tolerance for ODE solver.
- `auto_abstol::Bool`: `false` uses the fixed `abstol`/`reltol` pair; `true` attaches
the DiffEqCallbacks `AutoAbstol` callback (per-component running absolute tolerance
`abstol[i] = max(configured floor[i], max(|u[i]| so far) * reltol)`) for disparate-scale states.
"""
Base.@kwdef @concrete struct MoM <: AbstractMomentSolver
    nmoments::Int64 = 4
    timestepping_algorithm = nothing
    reltol::Float64 = 1e-10
    abstol::Float64 = 1e-8
    auto_abstol::Bool = false
end

"""
    QMOM <: AbstractMomentSolver

Classical one-dimensional Quadrature Method of Moments solver.  A QMOM with
`nquadrature = N` evolves the raw physical moments `M₀:M₂N₋₁` and reconstructs
an `N`-node Gaussian quadrature when a size-dependent closure is required.

The configuration values are intentionally kept on the solver, while the
nodes and weights reconstructed from a state live in `QMOMQuadrature`.

Fields:
- `nquadrature::Int64`: Number of Gaussian quadrature nodes (at least 2 for
  the crystallisation volume closure; default: 3).
- `coordinate_scale::Float64`: Physical length represented by one scaled
  quadrature coordinate (default: `1e-6` m).
- `realizability_tolerance::Float64`: Absolute tolerance used for support and
  recurrence checks in the scaled coordinate.
- `empty_population_tolerance::Float64`: Absolute `M₀` threshold below which
  the population is represented by an empty rule.
- `node_coalescence_tolerance::Float64`: Threshold for rank deflation when a
  recurrence coefficient indicates coalescing support (scaled coordinates).
  The threshold is raised to `reltol` times the magnitude of the terms that
  cancel in the recurrence, because integrated moments are only accurate to
  that relative error.
- `minimum_size::Float64`: Lower support bound in physical metres. Under
  dissolution a quadrature node that reaches it is removed (its crystals have
  dissolved) and its remaining volume is released as solute.
- `timestepping_algorithm`: OrdinaryDiffEq algorithm instance, or `nothing`
  (default) for `Tsit5()`.
- `reltol::Float64`, `abstol::Float64`: ODE tolerances.
- `auto_abstol::Bool`: attach the DiffEqCallbacks `AutoAbstol` callback instead of
  the fixed scalar `abstol` (see `FiniteVol`).
"""
Base.@kwdef @concrete struct QMOM <: AbstractMomentSolver
    nquadrature::Int64 = 3
    coordinate_scale::Float64 = 1e-6
    realizability_tolerance::Float64 = 1e-10
    empty_population_tolerance::Float64 = 1e-14
    node_coalescence_tolerance::Float64 = 1e-10
    minimum_size::Float64 = 0.0
    timestepping_algorithm = nothing
    # QMOM is a closure approximation; a 1e-7 relative solve tolerance keeps
    # the default materially cheaper while preserving the benchmark outputs.
    reltol::Float64 = 1e-7
    abstol::Float64 = 1e-8
    auto_abstol::Bool = false
end

"""
    DQMOM <: AbstractMomentSolver

Direct Quadrature Method of Moments solver for a one-dimensional crystal-size
population balance.  Unlike `QMOM`, the ODE state contains the quadrature
weights and physical crystal nodes rather than raw moments; the solver
converts the public state to weighted, scaled nodes internally.

The first implementation requires a nonempty seeded population with positive,
pairwise-distinct nodes.  Empty populations are rejected, and a solve stops
with `ReturnCode.Failure` (and a one-time warning) when dissolution carries a
node down to `minimum_size`, because removing a node needs a separate
boundary-flux model.  Use `QMOM`, `FiniteVol` or `WENO` when crystals may
dissolve completely.

Fields:
- `nquadrature::Int64`: Number of direct quadrature nodes (default: 3).
- `coordinate_scale::Float64`: Physical length represented by one scaled node
  coordinate (default: `1e-6` m).
- `weight_scale::Float64`: Number-density scale used for the internal ODE
  state (default: `1e12`).
- `realizability_tolerance::Float64`: Tolerance for seeded-state checks.
- `node_coalescence_tolerance::Float64`: Minimum node separation in scaled
  coordinates.
- `minimum_size::Float64`: Lower physical support bound for active nodes.
- `timestepping_algorithm`: OrdinaryDiffEq algorithm instance, or `nothing`
  (default) for `Tsit5()`.
- `reltol::Float64`, `abstol::Float64`: ODE tolerances.
- `auto_abstol::Bool`: attach the DiffEqCallbacks `AutoAbstol` callback instead of
  the fixed scalar `abstol` (see `FiniteVol`).
"""
Base.@kwdef @concrete struct DQMOM <: AbstractMomentSolver
    nquadrature::Int64 = 3
    coordinate_scale::Float64 = 1e-6
    weight_scale::Float64 = 1e12
    realizability_tolerance::Float64 = 1e-10
    node_coalescence_tolerance::Float64 = 1e-10
    minimum_size::Float64 = 0.0
    timestepping_algorithm = nothing
    reltol::Float64 = 1e-7
    abstol::Float64 = 1e-8
    auto_abstol::Bool = false
end

"""Highest tracked raw-moment order for a moment solver."""
moment_order(solver::MoM) = solver.nmoments
moment_order(solver::QMOM) = 2 * solver.nquadrature - 1
moment_order(solver::DQMOM) = 2 * solver.nquadrature - 1

"""Number of raw moments represented by a moment solver state."""
moment_count(solver::MoM) = solver.nmoments + 1
moment_count(solver::QMOM) = 2 * solver.nquadrature
moment_count(solver::DQMOM) = 2 * solver.nquadrature

"""Number of population states before the named solvent variables."""
_population_state_count(solver::AbstractDiscretisedSolver) = solver.meshsize
_population_state_count(solver::AbstractMomentSolver) = moment_count(solver)
_population_state_count(solver::AbstractSolver) =
    throw(ArgumentError("No population-state size is defined for $(typeof(solver))."))

"""Size coordinate (cell centres, m) of a discretised solver."""
_length_mesh(solver::AbstractDiscretisedSolver) = solver.cell_centre
_length_mesh(solver::AbstractSolver) =
    throw(ArgumentError("Length-dependent kinetics require a discretised solver mesh; " *
                        "$(typeof(solver)) has none."))

"""
    QuadratureStatus

How a quadrature was reconstructed, a scoped enum like `ReturnCode`:

- `QuadratureStatus.OK`: every requested node is active.
- `QuadratureStatus.Empty`: an empty population, with no active nodes.
- `QuadratureStatus.Deflated`: the moments support fewer distinct nodes than
  requested, so the trailing nodes are inactive.

Failed realizability checks throw before a quadrature exists, so there is no
failure value.
"""
@enumx QuadratureStatus OK Empty Deflated

"""
    QMOMInversionDiagnostics

Numerical diagnostics returned alongside a QMOM quadrature; `status` is a
`QuadratureStatus`.
"""
struct QMOMInversionDiagnostics{T}
    status::QuadratureStatus.T
    active_nodes::Int
    minimum_node::T
    minimum_weight::T
    minimum_recurrence::T
    reconstruction_error::T
end

"""
    DQMOMProjectionDiagnostics

Diagnostics for one saved DQMOM state.  The condition estimate is computed
during ordinary post-processing and intentionally kept out of the
ForwardDiff-valued RHS. `status` is a `QuadratureStatus`; a saved state that
cannot be projected is a reconstruction failure instead.
"""
struct DQMOMProjectionDiagnostics{T}
    status::QuadratureStatus.T
    minimum_weight::T
    minimum_node::T
    minimum_node_gap::T
    condition_estimate::T
end

"""
    QMOMQuadrature

Gaussian quadrature reconstructed from a raw moment vector.  `nodes` are
physical crystal lengths in metres, `weights` are particle-number weights in
the same number-density units as `M₀`, and `active_nodes` records the rule
rank after empty/rank-deficient support handling.
"""
struct QMOMQuadrature{TN <: AbstractVector, TW <: AbstractVector, TD}
    nodes::TN
    weights::TW
    active_nodes::Int
    diagnostics::TD
end

Base.length(quadrature::QMOMQuadrature) = quadrature.active_nodes
Base.isempty(quadrature::QMOMQuadrature) = quadrature.active_nodes == 0
