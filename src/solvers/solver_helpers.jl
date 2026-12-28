###### Solver functions ######

"""
    crystallisation_odeproblem(problem::CrystallisationProblem, solver::AbstractSolver)
        -> (odeproblem, default_algorithm)

Build the ODE problem that `solve(problem, solver)` integrates over
`problem.tspan`, together with that solver's default OrdinaryDiffEq algorithm
(or the configured `timestepping_algorithm`). `problem.p` becomes the ODE
parameter `p`; its element type sets the state element type (e.g. ForwardDiff
duals). Each solver type provides one internal
`crystallisation_odeproblem(solver, discretised_problem, tspan, kinetic_values)` method.
"""
function crystallisation_odeproblem(problem::CrystallisationProblem, solver::AbstractSolver)
    discretised_problem = DiscretisedProblem(problem, solver)
    kinetic_values = _validate_kinetic_values(discretised_problem, problem.p)
    return crystallisation_odeproblem(solver, discretised_problem, problem.tspan, kinetic_values)
end

"""
    _solver_callbacks(problem, odeproblem) -> callback or `nothing`

Package event callbacks of `problem.solver` for one solve of `odeproblem`
(dissolution extinction, node removal). ODE templates never
store callbacks: callbacks can hold mutable event state, so each solve builds
its own and templates stay immutable and shareable. Each solver type with
events provides one `_solver_callbacks(solver, problem, odeproblem)` method.
"""
_solver_callbacks(problem::DiscretisedProblem, odeproblem) =
    _solver_callbacks(problem.solver, problem, odeproblem)
_solver_callbacks(solver::AbstractSolver, problem::DiscretisedProblem, odeproblem) = nothing

"""
    _default_step_limit(callback, problem, odeproblem) -> callback or `nothing`

The step limit that a solve applies by default: the CFL limit of a mesh solver.
An explicitly empty user callback, `callback = CallbackSet()`, opts out; any
other callback is added to the limit.
"""
_default_step_limit(callback, problem::DiscretisedProblem, odeproblem) =
    _step_limit_callback(problem.solver, problem, odeproblem)
_default_step_limit(::CallbackSet{Tuple{}, Tuple{}}, problem::DiscretisedProblem, odeproblem) = nothing
_step_limit_callback(solver::AbstractSolver, problem::DiscretisedProblem, odeproblem) = nothing

"""Check the step-limit settings of a solver; only mesh solvers have one."""
_validate_step_limit(solver::AbstractSolver) = nothing

"""Configured algorithm of `solver`, or `default_algorithm` when it is `nothing`."""
_timestepping_algorithm(solver::AbstractSolver, default_algorithm) =
    something(solver.timestepping_algorithm, default_algorithm)

"""
    _size_boundary_flow_state(solver, problem, ode_solution) -> NamedTuple

Signed lower/upper size-boundary solid-mass flows (kg/s) of a mesh solution;
moment and quadrature solvers have no size boundary.
"""
_size_boundary_flow_state(solver::AbstractDiscretisedSolver, problem, ode_solution) =
    _mesh_boundary_flow_state(solver, problem, ode_solution)
_size_boundary_flow_state(solver::AbstractMomentSolver, problem, ode_solution) = (;)

"""
    _reconstruct_solution(problem, ode_solution) -> AbstractSolution or ReconstructionFailure

Physical solution of an ODE solution, or the `ReconstructionFailure` of a
saved state that has no physical size metrics or quadrature. Each solver type
provides one `_wrap_solution(solver, problem, ode_solution, boundary_flow_state)`
method with this contract. Mesh boundary diagnostics re-enter user rate laws at
the saved times, so exceptions from user code still propagate.
"""
_reconstruct_solution(problem::DiscretisedProblem, ode_solution) =
    _wrap_solution(problem.solver, problem, ode_solution,
                   _size_boundary_flow_state(problem.solver, problem, ode_solution))

"""Physical solution of an ODE solution; a reconstruction failure throws its `DomainError`."""
_wrap_solution(problem::DiscretisedProblem, ode_solution) =
    _reconstructed_or_throw(_reconstruct_solution(problem, ode_solution))

"""
    _on_reconstructed(continue_with, reconstruction, failure_handler, ode_solution)

`continue_with(physical_result)` for a reconstructed result. A
`ReconstructionFailure` goes to `failure_handler(ode_solution, domain_error)`,
or is thrown as its `DomainError` when the handler is `nothing`.
"""
_on_reconstructed(continue_with, physical_result, failure_handler, ode_solution) =
    continue_with(physical_result)
_on_reconstructed(continue_with, failure::ReconstructionFailure, ::Nothing, ode_solution) =
    throw(_reconstruction_domain_error(failure))
_on_reconstructed(continue_with, failure::ReconstructionFailure, failure_handler, ode_solution) =
    failure_handler(ode_solution, _reconstruction_domain_error(failure))

"""
    weno_flux(y::AbstractArray{T}, i::Integer) where {T<:Real}

Calculate the WENO (Weighted Essentially Non-Oscillatory) reconstruction of the flux at cell interface i+1/2.

Uses a 5th order WENO scheme with three candidate stencils for high accuracy in smooth regions while avoiding
oscillations near discontinuities.

# Arguments
- `y`: Array of cell-averaged values
- `i`: Cell index for reconstruction

# Returns
- Reconstructed value at cell interface i+1/2
"""
weno_flux(cell_averages::AbstractArray{<:Real}, left_cell_index::Integer) =
    _weno_flux_left(cell_averages, left_cell_index)

"""
    _get_initial_state(problem) -> Vector

The configured `initial_state`, or an empty population followed by the
operation and solvent initial values.
"""
_get_initial_state(problem) =
    [something(problem.initial_population, zeros(_population_state_count(problem.solver)));
     _operation_initial_state(problem.operation); collect(values(problem.initial_solvent_state))]

@inline function _concentration_depletion(cell_dL, numberdensity, scalar_growth_rate, cell_centre)
    derivative_type = promote_type(eltype(numberdensity), typeof(scalar_growth_rate))
    acc = zero(derivative_type)
    @inbounds for i in eachindex(numberdensity, cell_centre)
        acc += cell_dL * numberdensity[i] * scalar_growth_rate *
               (cell_centre[i] * cell_centre[i])
    end
    return acc
end

@inline function _concentration_depletion(cell_dL, numberdensity,
                                           net_growth_rates::AbstractVector,
                                           cell_centre)
    length(numberdensity) == length(net_growth_rates) == length(cell_centre) ||
        throw(ArgumentError("numberdensity, net_growth_rates, and cell_centre must have the same length."))
    derivative_type = promote_type(eltype(numberdensity), eltype(net_growth_rates))
    acc = zero(derivative_type)
    @inbounds for i in eachindex(numberdensity, net_growth_rates, cell_centre)
        acc += cell_dL * numberdensity[i] * net_growth_rates[i] *
               (cell_centre[i] * cell_centre[i])
    end
    return acc
end

@inline _rate_zero(growth_rate::Number) = zero(growth_rate)
@inline _rate_zero(net_growth_rates::AbstractVector) = zero(eltype(net_growth_rates))

"""
    _mesh_transport_divergence!(population_derivative, face_flux, solver,
                                cell_centre_cubed = solver.cell_centre .^ 3) -> solid_volume_rate

Write the conservative transport divergence `-(F[i+1] - F[i]) / ΔL` of the mesh
face fluxes `F` (number/m³/s) into `population_derivative` and return the
crystal volume per suspension volume that this transport step creates
(m³/m³/s), the quantity the solute supplies:

    Σᵢ cᵢ³ (Fᵢ - Fᵢ₊₁) + F_{N+1} lmax³ - F₁ lmin³ = Σⱼ Fⱼ (ℓⱼ³ - ℓⱼ₋₁³)

with cell centres `cᵢ` and transport points `ℓ₀ = lmin`, `ℓⱼ = cⱼ` (1 ≤ j ≤ N),
`ℓ_{N+1} = lmax` (the right-hand side is the summation-by-parts face form,
the discrete counterpart of `3∫G L² n dL = ∫ G n d(L³)`).
The first sum is exactly the rate of the cell-centre third moment
`µ3 = Σᵢ cᵢ³ nᵢ ΔL` (the moment reported by mesh solutions and steady
balances) under these fluxes. The boundary terms are the crystal volume
crossing `lmax` and `lmin` at the face sizes, i.e. the reported
size-boundary solid flows, which the solute balance treats as exchanges with
the unrepresented size range. Hence `C + ρ kv µ3` changes only through
operation flows and these size-boundary flows, to round-off, for every flux
the scheme produces (nucleation inflow, growth, dissolution through `lmin`).

RHS callers pass `cell_centre_cubed` precomputed once per ODE construction:
indexing the `LinRange` mesh costs a division per cell on every call.
"""
@inline function _mesh_transport_divergence!(population_derivative, face_flux,
                                             solver::AbstractDiscretisedSolver,
                                             cell_centre_cubed::AbstractVector =
                                                 solver.cell_centre .^ 3)
    cell_dL = solver.cell_dL
    transported_volume_rate = zero(eltype(face_flux))
    @inbounds for cell_index in eachindex(population_derivative, cell_centre_cubed)
        face_flux_difference = face_flux[cell_index + 1] - face_flux[cell_index]
        population_derivative[cell_index] = -face_flux_difference / cell_dL
        transported_volume_rate -= cell_centre_cubed[cell_index] * face_flux_difference
    end
    lower_length = first(solver.cell_face)
    upper_length = last(solver.cell_face)
    return transported_volume_rate + last(face_flux) * upper_length^3 -
           first(face_flux) * lower_length^3
end

"""
    _write_mesh_solvent_derivatives!(derivative, problem, state, time, growth, solid_volume_rate)

Solvent block of a mesh RHS. `DefaultSolventDynamics` takes the solute from
`solid_volume_rate` of [`_mesh_transport_divergence!`](@ref), so the discrete
scheme conserves `C + ρ kv µ3`; every other solvent variable has zero rate.
Custom solvent dynamics keep the `(problem, state, time, growth)` contract.
"""
@inline _write_mesh_solvent_derivatives!(derivative, problem, state, time, growth,
                                         solid_volume_rate) =
    _write_mesh_solvent_derivatives!(problem.solvent_dynamics, derivative, problem,
                                     state, time, growth, solid_volume_rate)

@inline function _write_mesh_solvent_derivatives!(::DefaultSolventDynamics, derivative,
                                                  problem, state, time, growth,
                                                  solid_volume_rate)
    @inbounds for solvent_index in _solvent_state_range(problem)
        derivative[solvent_index] = zero(eltype(derivative))
    end
    material_system = problem.model.system
    derivative[_solvent_state_index(problem, :concentration)] =
        -material_system.volume_shape_factor * material_system.crystal_density *
        solid_volume_rate
    return nothing
end

@inline function _write_mesh_solvent_derivatives!(solvent_dynamics, derivative, problem,
                                                  state, time, growth, solid_volume_rate)
    _write_solvent_derivatives!(derivative, problem,
                                _solvent_derivatives(problem, state, time, growth,
                                                     solvent_dynamics))
    return nothing
end

@inline function _signed_upwind_flux(growth_rate, left_density, right_density)
    if growth_rate > zero(growth_rate)
        return growth_rate * left_density
    elseif growth_rate < zero(growth_rate)
        return growth_rate * right_density
    end
    return zero(growth_rate)
end

"""Largest step that keeps `|growth_rate| dt / cell_dL` within `cfl`; `Inf` without transport."""
@inline function _cfl_step_bound(cell_dL, cfl, growth_rate)
    speed = abs(growth_rate)
    return speed == zero(speed) ? Inf : cfl * cell_dL / speed
end

@inline function _cfl_step_bound(cell_dL, cfl, net_growth_rates::AbstractVector)
    isempty(net_growth_rates) && return Inf
    speed = maximum(abs, net_growth_rates)
    return speed == zero(speed) ? Inf : cfl * cell_dL / speed
end

"""
    _fill_signed_first_order_flux!(flux, numberdensity, net_growth_rates,
                                   nucleation_rate)

Fill conservative first-order upwind fluxes for a mesh-aligned, possibly
sign-changing growth rate.  Nucleation is a lower-boundary inflow only when
the lower-face growth rate is positive; the opposite boundary is a zero-inflow
boundary for negative growth rate.
"""
function _fill_signed_first_order_flux!(flux::AbstractVector,
                                        numberdensity::AbstractVector,
                                        net_growth_rates::AbstractVector,
                                        nucleation_rate)
    n_cells = length(numberdensity)
    length(flux) == n_cells + 1 ||
        throw(ArgumentError("flux must have one more entry than numberdensity."))
    length(net_growth_rates) == n_cells ||
        throw(ArgumentError("net_growth_rates and numberdensity must have the same length."))

    @inbounds begin
        lower_rate = net_growth_rates[1]
        flux[1] = lower_rate > zero(lower_rate) ? nucleation_rate :
                  lower_rate < zero(lower_rate) ? lower_rate * numberdensity[1] :
                  zero(lower_rate)

        for face in 2:n_cells
            face_rate = 0.5 * (net_growth_rates[face - 1] + net_growth_rates[face])
            flux[face] = _signed_upwind_flux(face_rate,
                                             numberdensity[face - 1],
                                             numberdensity[face])
        end

        upper_rate = net_growth_rates[end]
        flux[end] = upper_rate > zero(upper_rate) ? upper_rate * numberdensity[end] :
                    zero(upper_rate)
    end
    return flux
end

"""
    _parameter_eltype(odeproblem.p)

Scalar element type carried by an ODE problem's parameter container, or
`Float64` for parameter containers without an element type.
"""
_parameter_eltype(ode_parameters::AbstractArray) = eltype(ode_parameters)
_parameter_eltype(ode_parameters) = Float64

"""
    _auto_abstol_opts(solver, u0, absolute_floor, scalar_type=Float64; reltol=solver.reltol)

Allocate solve-local component tolerances and an AutoAbstol callback. With
`solver.auto_abstol`, each component retains its physical absolute floor while its tolerance
tracks its own largest magnitude. Scalar mode leaves the supplied floor intact.

The `AutoAbstol` mutable magnitude cache and the `abstol` buffer it writes back
into are built at `scalar_type`. When ODE parameter derivatives promote the
integrated state to `ForwardDiff.Dual`, both buffers must accept Dual
assignment; promoting them keeps the callback derivative-safe while preserving
the physical per-component floors and per-solve cache isolation.
"""
function _auto_abstol_opts(solver::AbstractSolver, u0::AbstractVector,
                           absolute_floor, scalar_type::Type = Float64;
                           reltol = solver.reltol)
    if solver.auto_abstol
        component_floor = absolute_floor isa AbstractVector ? collect(absolute_floor) :
                          fill(float(absolute_floor), length(u0))
        promoted_floor = scalar_type.(component_floor)
        return promoted_floor,
               AutoAbstol(false; init_curmax = promoted_floor ./ reltol)
    end
    return absolute_floor isa AbstractVector ? copy(absolute_floor) : absolute_floor, nothing
end

_solver_absolute_floor(configured_problem::DiscretisedProblem, odeproblem) =
    _solver_absolute_floor(configured_problem, odeproblem, configured_problem.solver)

_solver_absolute_floor(configured_problem, odeproblem, configured_solver::AbstractSolver) =
    configured_solver.abstol

function _solver_absolute_floor(configured_problem, odeproblem, qmom_solver::QMOM)
    n_moments = moment_count(qmom_solver)
    moment_zero = abs(odeproblem.u0[1])
    # A scalar tolerance cannot resolve SI raw moments with disparate dimensions.
    moment_tolerances = [max(qmom_solver.abstol *
                             max(moment_zero * qmom_solver.coordinate_scale^index,
                                 eps(Float64) * qmom_solver.coordinate_scale^index),
                             eps(Float64) * qmom_solver.coordinate_scale^index)
                         for index in 0:(n_moments - 1)]
    return _state_shaped_values(odeproblem.u0,
                                vcat(moment_tolerances,
                                     fill(qmom_solver.abstol, length(odeproblem.u0) - n_moments)))
end

# Per-component values in the state's own container. A static state takes a
# static tolerance vector so the step error norm does not allocate a heap array
# on every step.
_state_shaped_values(state::SVector{N}, component_values) where {N} = SVector{N}(component_values)
_state_shaped_values(state, component_values) = component_values

"""
    _checked_ode_options(ode_options) -> NamedTuple

Integrator keywords collected by a solve, an `EstimationProblem` or `predict`,
including `callback` and `callback_factory`. Keywords that CriSTool sets itself
are an `ArgumentError`; the ODE solver rejects names it does not know.
"""
function _checked_ode_options(ode_options)
    :solve_options in keys(ode_options) && throw(ArgumentError(
        "solve_options was removed; pass its entries as plain keywords, e.g. `dtmax = 10.0`."))
    for option_name in keys(ode_options)
        option_name in (:u0, :p, :tspan, :saveat, :save_idxs, :merge_callbacks, :save_start, :save_end,
                        :save_everystep, :initialize_save, :timeseries_steps, :dense) &&
            throw(ArgumentError("The keyword $option_name is set by CriSTool and cannot be passed here."))
    end
    return NamedTuple(ode_options)
end

"""
    _primal_error_norm(error_values, time)

Step-size error norm on primal values only. The default SciML norm also counts
ForwardDiff partials, so a dual-number solve adapts its steps to the accuracy
of the derivatives. Kinetic parameters span many magnitudes (a growth
coefficient near 1e-11), which gives partials far larger than the state and
can multiply the step count by up to 1e6. Here a dual solve takes the steps the
primal solve takes, and its gradient is the exact derivative of that discrete
solution, the gradient consistent with the loss it accompanies. Plain
`Float64` solves are unchanged. Pass `internalnorm = ...` to restore derivative error control.
"""
_primal_error_norm(error_value::Number, time) = abs(SciMLBase.value(error_value))
_primal_error_norm(error_values::AbstractArray, time) =
    sqrt(sum(error_value -> abs2(SciMLBase.value(error_value)), error_values) /
         length(error_values))

"""
    _solve_crystallisation_ode(problem, odeproblem, algorithm, saveat, event_callback=nothing;
                              dense=false, callback=nothing, callback_factory=nothing, ode_options...)

Shared direct/prepared option policy. The user's `callback` and the fresh one
that `callback_factory(odeproblem)` builds for this solve are composed with the
package callbacks: the solver's events, its default step limit (which
`callback = CallbackSet()` turns off) and `event_callback`, the caller's own
package event. `ode_options` override the package defaults.
"""
function _solve_crystallisation_ode(problem::DiscretisedProblem, odeproblem,
                                    algorithm, saveat, event_callback = nothing;
                                    dense::Bool = false, callback = nothing,
                                    callback_factory = nothing, ode_options...)
    solver_defaults = (reltol = problem.solver.reltol,
                       abstol = _solver_absolute_floor(problem, odeproblem),
                       _solver_initial_step(problem.solver)...,
                       dense, maxiters = CRISTOOL_MAX_SOLVER_ITERS,
                       internalnorm = _primal_error_norm)
    selected_options = merge(solver_defaults, NamedTuple(ode_options))
    scalar_type = promote_type(eltype(odeproblem.u0), _parameter_eltype(odeproblem.p))
    abstol, auto_callback = _auto_abstol_opts(problem.solver, odeproblem.u0,
                                              selected_options.abstol, scalar_type;
                                              reltol = selected_options.reltol)
    # Package events precede the tolerance and user callbacks.
    solve_callback = CallbackSet(_solver_callbacks(problem, odeproblem),
                                 _default_step_limit(callback, problem, odeproblem),
                                 auto_callback, event_callback,
                                 _user_callbacks(callback, callback_factory, odeproblem))
    return solve(odeproblem, algorithm; selected_options..., abstol = abstol,
                 saveat = saveat, _reached_end_option(saveat)..., callback = solve_callback)
end

"""The user's `callback`, followed by the fresh one `callback_factory(odeproblem)` builds for this solve."""
_user_callbacks(callback, ::Nothing, odeproblem) = CallbackSet(callback)
_user_callbacks(callback, callback_factory, odeproblem) = CallbackSet(callback, callback_factory(odeproblem))

# A step `saveat` saves the time the solve reached even when it stops early. Older
# OrdinaryDiffEqCore releases do so only with an explicit `save_end`.
_reached_end_option(save_step::Real) = (; save_end = true)
_reached_end_option(save_times) = (;)

"""
    _solver_initial_step(solver) -> NamedTuple

First integrator step, as a `dt` integrator option. Mesh populations have
sharp seed edges or empty cells that nucleation fills, so the Hairer-Wanner
initial-step estimate falls below machine epsilon and OrdinaryDiffEq falls
back to `dt = 1e-6` s with a warning. Mesh solvers start from that step
directly; the adaptive controller grows it within a few steps. The keyword
`dt` overrides it. Moment solvers keep the estimate.
"""
_solver_initial_step(::AbstractSolver) = (;)
_solver_initial_step(::AbstractDiscretisedSolver) = (; dt = CRISTOOL_MESH_INITIAL_STEP)

"""Check prepared save times: finite, nonnegative SI seconds in increasing order."""
function _validate_save_times(save_times)
    length(save_times) >= 1 ||
        throw(ArgumentError("saveat must contain at least one time."))
    all(time -> time isa Real && isfinite(time) && time >= 0, save_times) ||
        throw(ArgumentError("saveat must contain finite nonnegative SI times in seconds."))
    length(save_times) == 1 || all(diff(collect(save_times)) .> 0) ||
        throw(ArgumentError("saveat must be strictly increasing."))
    return save_times
end

"""
    _checked_saveat(saveat, tspan)

`saveat` as `solve` passes it to the ODE solver. A number is a save step (s)
from `t0`, with `tf` (or the time an early stop reached) also saved; a
collection lists the save times, strictly increasing inside `tspan`; an empty
collection saves every accepted step.
"""
function _checked_saveat(save_step::Real, tspan::Tuple{Float64, Float64})
    isfinite(save_step) && save_step > 0 ||
        throw(ArgumentError("A saveat step must be finite and strictly positive; got $save_step."))
    return Float64(save_step)
end
function _checked_saveat(save_times::AbstractVector{<:Real}, tspan::Tuple{Float64, Float64})
    checked_times = collect(Float64, save_times)
    all(save_time -> first(tspan) <= save_time <= last(tspan), checked_times) ||
        throw(ArgumentError("saveat times must lie inside tspan = $tspan."))
    all(>(0), diff(checked_times)) ||
        throw(ArgumentError("saveat times must be strictly increasing."))
    return checked_times
end
_checked_saveat(saveat, tspan) =
    throw(ArgumentError("saveat must be a time step or a vector of times in seconds; got $(typeof(saveat))."))

"""
    solve(problem::CrystallisationProblem, solver::AbstractSolver; saveat=Float64[],
          dense=false, alg=nothing, callback=nothing, callback_factory=nothing,
          ode_options...) -> CrystallisationSolution

Integrate `problem` over `problem.tspan` with the population-balance `solver`
(`MoM()`, `QMOM()`, `DQMOM()`, `FiniteVol()`, `WENO()`) and return its
physical trajectory. `saveat` is a save step or a vector of save times inside
`tspan`, as in OrdinaryDiffEq; by default every accepted step is saved. `alg`
replaces the solver's default OrdinaryDiffEq algorithm (e.g. `alg = Rodas5P()`).
Inspect the result with `sol.t`, `sol.retcode`, `successful_retcode(sol)` and
`sol[:concentration]`.

The other keywords are those of OrdinaryDiffEq: `reltol` and `abstol` (by
default the solver's own), `tstops`, `maxiters`, `dtmax`, ... Unknown keywords
are an error, and so are the ones CriSTool sets itself, such as `save_idxs`.

`callback` takes any SciML callback or `CallbackSet`; it runs after the package
callbacks and sees the solver's numerical state, `integrator.u`. It is added to
the CFL step limit of `FiniteVol` and `WENO` (their `cfl` field), except that an
explicitly empty `callback = CallbackSet()` turns that limit off. A callback that
changes the state needs its default `save_positions` when `dense = true`,
because the interpolant cannot otherwise represent the jump.
`callback_factory(odeproblem)` instead builds a fresh callback for each solve,
which a callback with its own mutable state needs when solves run on threads or
with dual numbers. When both are given, both run, `callback` first.

`dense = true` keeps the integrator's interpolant, so `sol(t)` returns the
one-point solution at any `t` in the solved span and `sol(t, :d43)` one value.
The saved trajectory is unchanged: the ODE saves every step and the solution
is read at the `saveat` times from the interpolant, as OrdinaryDiffEq does for
`saveat`. Dense output stores every step; the default `dense = false` keeps
only the saved times, and calling `sol(t)` on it is an `ArgumentError`.
"""
SciMLBase.solve(problem::CrystallisationProblem, solver::AbstractSolver; solve_settings...) =
    _solve_discretised(DiscretisedProblem(problem, solver), problem.tspan, problem.p; solve_settings...)

"""
    _solve_discretised(discretised_problem, tspan, kinetic_values; saveat=Float64[],
                       dense=false, alg=nothing, ode_options...)

Transient solve of an already discretised problem, the body of the public
`solve`. Each solver type provides the two methods
`crystallisation_odeproblem(solver, problem, tspan, kinetic_values) -> (odeproblem, default_algorithm)`
and `_wrap_solution(solver, problem, ode_solution, boundary_flow_state)`.
"""
function _solve_discretised(discretised_problem::DiscretisedProblem, tspan::Tuple{Float64, Float64},
                            kinetic_values; saveat = Float64[], dense::Bool = false, alg = nothing,
                            ode_options...)
    checked_options = _checked_ode_options(ode_options)
    checked_saveat = _checked_saveat(saveat, tspan)
    checked_values = _validate_kinetic_values(discretised_problem, kinetic_values)
    ode_problem, default_algorithm = crystallisation_odeproblem(discretised_problem.solver,
        discretised_problem, tspan, checked_values)
    dense || return _wrap_solution(discretised_problem, _solve_crystallisation_ode(discretised_problem,
        ode_problem, something(alg, default_algorithm), checked_saveat; checked_options...))
    dense_solution = _solve_crystallisation_ode(discretised_problem, ode_problem, something(alg, default_algorithm),
        Float64[]; checked_options..., dense = true)
    saved_solution = _wrap_solution(discretised_problem,
        _interpolated_ode_solution(dense_solution, _dense_save_times(checked_saveat, dense_solution)))
    return ConstructionBase.setproperties(saved_solution;
        interpolation = _DenseCrystallisationInterpolation(discretised_problem, dense_solution))
end

"""The dense ODE solution and the solve-time problem that reconstructs physical values from it."""
struct _DenseCrystallisationInterpolation{Problem <: DiscretisedProblem, DenseODESolution}
    problem::Problem
    ode_solution::DenseODESolution
end

# Save times read from a dense solve; they match the non-dense solve with the same
# `saveat`. Without saveat, every step. Otherwise the requested times the solve
# reached, plus the reached end itself for a step `saveat`, or when the DQMOM
# boundary forces a save there and stops the solve with `ReturnCode.Failure`.
_dense_save_times(save_times::Vector{Float64}, dense_solution) =
    isempty(save_times) ? copy(dense_solution.t) : _reached_save_times(save_times, dense_solution)
function _dense_save_times(save_step::Float64, dense_solution)
    start_time, end_time = dense_solution.prob.tspan
    # OrdinaryDiffEq's own grid; `start_time:save_step:end_time` can round to other times.
    step_times = [start_time; (start_time + save_step):save_step:end_time]
    reached_times = _reached_save_times(step_times, dense_solution)
    return unique!(push!(reached_times, last(dense_solution.t)))
end
function _reached_save_times(save_times::Vector{Float64}, dense_solution)
    reached_end = last(dense_solution.t)
    reached_times = filter(<=(reached_end), save_times)
    dense_solution.retcode == ReturnCode.Failure && (isempty(reached_times) || last(reached_times) != reached_end) &&
        push!(reached_times, reached_end)
    return reached_times
end

"""
A non-dense ODE solution holding the interpolated states of `dense_solution` at
`save_times`. The reached end keeps the integrator's own last state:
interpolating there can round a state that sits on a boundary (a DQMOM node at
`minimum_size`) just past it.
"""
function _interpolated_ode_solution(dense_solution, save_times::Vector{Float64})
    saved_states = dense_solution(save_times).u
    isempty(save_times) || last(save_times) != last(dense_solution.t) ||
        (saved_states[end] = last(dense_solution.u))
    # A callback's jump is saved as two equal times; interpolation reads the state before it for both.
    for save_index in 2:length(save_times)
        save_times[save_index] == save_times[save_index - 1] || continue
        saved_states[save_index] = dense_solution.u[searchsortedlast(dense_solution.t, save_times[save_index])]
    end
    return SciMLBase.build_solution(dense_solution.prob, dense_solution.alg, save_times, saved_states;
        retcode = dense_solution.retcode, stats = dense_solution.stats)
end

"""
    (solution::CrystallisationSolution)(t)
    (solution::CrystallisationSolution)(t, name::Symbol)

The one-point solution at time `t`, or the value of observable `name` there
(a number, or a vector for `:moments`). Needs `solve(...; dense = true)`.
"""
(solution::CrystallisationSolution)(solution_time::Real) =
    _dense_solution_at(solution.interpolation, Float64(solution_time))
(solution::CrystallisationSolution)(solution_time::Real, observable_name::Symbol) =
    _single_time_value(observable_values(solution(solution_time), observable_name))

_dense_solution_at(::Nothing, solution_time) = throw(ArgumentError(
    "This solution holds only its saved times; solve with dense = true to evaluate it at t = $solution_time."))
function _dense_solution_at(dense_interpolation::_DenseCrystallisationInterpolation, solution_time::Float64)
    start_time, reached_end = first(dense_interpolation.ode_solution.t), last(dense_interpolation.ode_solution.t)
    start_time <= solution_time <= reached_end || throw(ArgumentError(
        "t = $solution_time lies outside the solved span ($start_time, $reached_end)."))
    return _wrap_solution(dense_interpolation.problem,
        _interpolated_ode_solution(dense_interpolation.ode_solution, [solution_time]))
end
_single_time_value(observable_trajectory::AbstractVector) = only(observable_trajectory)
_single_time_value(observable_trajectory::AbstractMatrix) = vec(observable_trajectory)
