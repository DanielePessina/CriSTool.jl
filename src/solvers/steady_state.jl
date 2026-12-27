"""
    _SteadyRelaxationSettings

Validated settings of one MSMPR steady-state relaxation, built by
`_steady_relaxation_settings` from the keywords of
`solve(::CrystallisationSteadyStateProblem, solver; ...)` (documented there) and
`SteadyMode(; ...)`. In prepared inference a `nothing` horizon is resolved when
the run template is built, so the template's ODE span is the horizon.
"""
struct _SteadyRelaxationSettings
    relaxation_horizon::Union{Nothing, Float64}
    minimum_relaxation::Float64
    reltol::Float64
    abstol::Float64
    residual_scales::Union{Nothing, Vector{Float64}}
    balance_reltol::Float64
end

function _steady_relaxation_settings(; relaxation_horizon::Union{Nothing, Real} = nothing,
        minimum_relaxation::Real = 0.0, reltol::Real = 1e-10, abstol::Real = 1e-12,
        residual_scales::Union{Nothing, AbstractVector{<:Real}} = nothing, balance_reltol::Real = 1e-5)
    isnothing(relaxation_horizon) || (isfinite(relaxation_horizon) && relaxation_horizon > 0) ||
        throw(ArgumentError("relaxation_horizon must be finite and strictly positive."))
    isfinite(minimum_relaxation) && minimum_relaxation >= 0 ||
        throw(ArgumentError("minimum_relaxation must be finite and nonnegative."))
    isnothing(relaxation_horizon) || minimum_relaxation <= relaxation_horizon ||
        throw(ArgumentError("minimum_relaxation must not exceed relaxation_horizon."))
    all(tolerance -> isfinite(tolerance) && tolerance >= 0, (reltol, abstol)) ||
        throw(ArgumentError("Steady reltol and abstol must be finite and nonnegative."))
    reltol + abstol > 0 || throw(ArgumentError("At least one of reltol and abstol must be strictly positive."))
    isnothing(residual_scales) || all(scale -> isfinite(scale) && scale > 0, residual_scales) ||
        throw(ArgumentError("residual_scales must contain finite positive state scales."))
    isfinite(balance_reltol) && balance_reltol > 0 ||
        throw(ArgumentError("balance_reltol must be finite and strictly positive."))
    return _SteadyRelaxationSettings(_steady_horizon_value(relaxation_horizon), Float64(minimum_relaxation),
        Float64(reltol), Float64(abstol), _steady_scales_value(residual_scales), Float64(balance_reltol))
end
_steady_horizon_value(::Nothing) = nothing
_steady_horizon_value(relaxation_horizon::Real) = Float64(relaxation_horizon)
_steady_scales_value(::Nothing) = nothing
_steady_scales_value(residual_scales::AbstractVector) = collect(Float64, residual_scales)


"""
Result of relaxing an autonomous MSMPR to a numerically checked steady state.

`steady.equilibrium` holds the equilibrium values as one named tuple:
`t`, `concentration`, `d43`, `d32`, other solvent and size scalars, and
population vectors such as `moments` or `numberdensity`. The underlying
one-sample physical solver result is `steady.solution`; `observable_values`,
`state_vars` and `size_metrics` return its one-sample trajectories, so a
steady result can be used wherever a transient result is expected.

Fields:
- `solution`: one-sample `CrystallisationSolution` at the equilibrium time.
- `equilibrium`: the same values as scalars (and population vectors).
- `residual`, `scaled_residual`: native ODE right-hand side and its components
  multiplied by the residence time and divided by their state scale.
- `hydraulics`: `(; volume, inflow, outflow, residence_time)`.
- `product`: `(; dissolved_solute_flow, solid_mass_flow)` outlet flows (kg/s).
- `diagnostics`: convergence (`converged`, residual norms and limit), physical
  state, total-API balance and integration details, including the relaxation
  solve's own `ode_retcode`. For discretised solvers,
  `population_density_diagnostics` records the raw density minimum, peak scale,
  negative-cell count and machine-roundoff tolerance; accepted undershoots stay
  in the raw state and are labeled in `physical_state_status`.
- `ode_stats`: from the relaxation solve.
- `retcode::ReturnCode.T`: `Success` when the solver, residual, physical and
  balance checks all passed; otherwise the failed relaxation solve's own code,
  `MaxIters` when the residual did not converge within the relaxation
  horizon, or `Failure` when the physical state or flow balance is invalid.
"""
@concrete struct CrystallisationSteadyStateSolution <: AbstractSolution
    solution
    equilibrium
    residual
    scaled_residual
    hydraulics
    product
    diagnostics
    ode_stats
    retcode::SciMLBase.ReturnCode.T
end

"""
    _steady_retcode(ode_retcode, converged, physical_valid, balance_valid)

Return code of a steady relaxation: the ODE code when the integration failed,
`MaxIters` when the horizon ran out before the residual converged, `Failure`
for an invalid physical state or flow balance, and `Success` otherwise.
"""
function _steady_retcode(ode_retcode::SciMLBase.ReturnCode.T, converged::Bool,
                         physical_valid::Bool, balance_valid::Bool)
    SciMLBase.successful_retcode(ode_retcode) || return ode_retcode
    converged || return SciMLBase.ReturnCode.MaxIters
    physical_valid && balance_valid || return SciMLBase.ReturnCode.Failure
    return SciMLBase.ReturnCode.Success
end

"""A direct steady solve ended without a validated physical equilibrium."""
struct SteadyStateConvergenceError{TSolution <: CrystallisationSteadyStateSolution} <: Exception
    solution::TSolution
end

function Base.showerror(io::IO, error::SteadyStateConvergenceError)
    result = error.solution
    print(io, "MSMPR steady-state solve failed: retcode=$(result.retcode), ",
          "converged=$(result.diagnostics.converged), scaled residual=",
          result.diagnostics.scaled_residual_norm,
          ", physical status=", result.diagnostics.physical_state_status,
          ", flow balance valid=", result.diagnostics.balance_valid, ".")
end

# A steady result has one saved sample: trajectories collapse to that value
# and population-by-time matrices to their single column.
_steady_point_value(value::AbstractVector) = length(value) == 1 ? only(value) : value
_steady_point_value(value::AbstractMatrix) = size(value, 2) == 1 ? vec(value) : value
_steady_point_value(value) = value

# Equilibrium values of a one-sample solution: `time`, the solvent and reactor
# variables, population arrays as vectors and size metrics as scalars.
_equilibrium_values(endpoint_solution) =
    map(_steady_point_value, merge((; t = endpoint_solution.t), state_vars(endpoint_solution),
                                   size_metrics(endpoint_solution)))

state_vars(steady::CrystallisationSteadyStateSolution) = state_vars(steady.solution)
reactor_vars(steady::CrystallisationSteadyStateSolution) = reactor_vars(steady.solution)
size_metrics(steady::CrystallisationSteadyStateSolution) = size_metrics(steady.solution)

"""
    observable_values(steady::CrystallisationSteadyStateSolution, name::Symbol)

One-sample trajectory of a state or size observable at the equilibrium.
Resolved population fields keep their population-by-time matrix shape.
"""
observable_values(steady::CrystallisationSteadyStateSolution, name::Symbol) =
    observable_values(steady.solution, name)

function _steady_state_autonomy_issues(problem::DiscretisedProblem)
    operation = problem.operation
    issues = Symbol[]
    _is_time_invariant(operation.inflow) || push!(issues, :inflow)
    _is_time_invariant(operation.feed.concentration) &&
        all(_is_time_invariant, values(operation.feed.solvent_state)) ||
        push!(issues, :feed_profile)
    _is_time_invariant(problem.temp_profile) || push!(issues, :temperature_profile)
    _is_time_invariant(problem.model.system.saturation_model) || push!(issues, :saturation_model)
    problem.solvent_dynamics === default_solvent_dynamics ||
        push!(issues, :solvent_dynamics)
    isnothing(operation.feed.transport) || push!(issues, :feed_transport)

    for (name, kinetic_model) in ((:nucleation_kinetics, problem.model.nucleation),
                                  (:growth_kinetics, problem.model.growth),
                                  (:dissolution_kinetics, problem.model.dissolution),
                                  (:aggregation_kinetics, problem.model.aggregation),
                                  (:breakage_kinetics, problem.model.breakage))
        _is_time_invariant(kinetic_model) || push!(issues, name)
    end
    return unique(issues)
end

function _validate_steadystate_problem(problem::DiscretisedProblem;
                                       autonomous::Bool = false)
    problem.operation isa MSMPROperation ||
        throw(ArgumentError("A steady-state solve only supports fixed-volume MSMPROperation problems."))
    _validate_discretised_problem(problem)
    flow = operation_flows(problem.operation, 0.0).inflow
    flow > 0.0 ||
        throw(ArgumentError("A steady MSMPR solve requires a strictly positive constant inflow."))
    issues = _steady_state_autonomy_issues(problem)
    if !autonomous && !isempty(issues)
        issue_list = join(string.(issues), ", ")
        throw(ArgumentError("Steady-state solving requires autonomous operation profiles and kinetics; " *
                            "declare autonomous=true only when every opaque callable is time invariant. " *
                            "Profiles needing an explicit declaration: $issue_list."))
    end

    _validate_steady_solver(problem.solver)
    return nothing
end

# The steady result always reports dissolved and third-moment solid product
# flow. A lower-order MoM cannot supply that inventory independently.
_validate_steady_solver(solver::AbstractSolver) = nothing
function _validate_steady_solver(solver::MoM)
    solver.nmoments >= 3 ||
        throw(ArgumentError("A steady MoM result requires at least three tracked moments to report solid product flow."))
    return nothing
end

function _steady_state_reference_scales(problem, ode_problem, user_scales)
    state = collect(ode_problem.u0)
    if !isnothing(user_scales)
        length(user_scales) == length(state) ||
            throw(ArgumentError("residual_scales has length $(length(user_scales)); " *
                                "expected $(length(state)) for the ODE state."))
        return collect(user_scales)
    end

    scales = abs.(state)
    _include_feed_population_scales!(scales, problem.solver, problem,
                                     _operation_feed_population(problem))
    feed_concentration = _feed_concentration(problem.operation.feed, ode_problem.tspan[1])
    concentration_index = _solvent_state_index(problem, :concentration)
    scales[concentration_index] = max(scales[concentration_index],
                                       abs(feed_concentration))
    return scales
end

"""
    _include_feed_population_scales!(scales, solver, problem, feed_population)

Raise population residual scales to the feed population. DQMOM feeds are
physical moments rather than weight/node states, so they do not apply.
"""
function _include_feed_population_scales!(scales, solver::AbstractSolver, problem, feed_population)
    @inbounds for (state_index, population_index) in zip(_population_state_range(problem),
                                                          eachindex(feed_population))
        scales[state_index] = max(scales[state_index], abs(feed_population[population_index]))
    end
    return scales
end
_include_feed_population_scales!(scales, solver::DQMOM, problem, feed_population) = scales

"""How the population block of a steady residual is scaled."""
abstract type AbstractSteadyPopulationScaling end
"""Every mesh cell shares the peak density scale."""
struct SharedDensityPeakScaling <: AbstractSteadyPopulationScaling end
"""Every state component uses its own scale."""
struct PerComponentScaling <: AbstractSteadyPopulationScaling end

function _steady_scaled_residual(problem, ode_problem, state, parameters,
                                 simulation_time, residence_time, reference_scales,
                                 population_scaling::AbstractSteadyPopulationScaling)
    residual = _steady_rhs!(_steady_rhs_buffer(ode_problem), ode_problem, state, parameters,
                            simulation_time)
    scaled = similar(residual)
    population_range = _population_state_range(problem)
    population_scale = _steady_population_scale(problem, state, reference_scales,
                                                 population_scaling)
    @inbounds for state_index in eachindex(residual, state, reference_scales)
        scaled[state_index] = _steady_scaled_component(residual, state, reference_scales,
            state_index, population_range, population_scale, population_scaling,
            residence_time)
    end
    return residual, scaled
end

"""Population scaling of a steady solve: shared peak for meshes without user `residual_scales`."""
_steady_population_scaling(solver::AbstractDiscretisedSolver, ::Nothing) = SharedDensityPeakScaling()
_steady_population_scaling(solver::AbstractSolver, residual_scales) = PerComponentScaling()

"""User-visible diagnostic label of a population scaling."""
_steady_population_scaling_label(::SharedDensityPeakScaling) = :density_peak
_steady_population_scaling_label(::PerComponentScaling) = :per_component

"""Shared residual scale of a mesh population block; zero when components scale individually."""
_steady_population_scale(problem, state, reference_scales, ::SharedDensityPeakScaling) =
    max(maximum(abs, view(state, _population_state_range(problem))),
        maximum(view(reference_scales, _population_state_range(problem))), floatmin(Float64))
_steady_population_scale(problem, state, reference_scales, ::PerComponentScaling) =
    zero(eltype(reference_scales))

"""Positive scale of state component `i`: the shared peak for a mesh population block, else its own magnitude."""
@inline _steady_component_scale(state, reference_scales, state_index, population_range,
                                population_scale, ::SharedDensityPeakScaling) =
    state_index in population_range ? population_scale :
        max(abs(state[state_index]), reference_scales[state_index], floatmin(Float64))
@inline _steady_component_scale(state, reference_scales, state_index, population_range,
                                population_scale, ::PerComponentScaling) =
    max(abs(state[state_index]), reference_scales[state_index], floatmin(Float64))

"""`|residual[i]|` times the residence time over the state scale of component `i`."""
@inline function _steady_scaled_component(residual, state, reference_scales, state_index,
                                          population_range, population_scale,
                                          population_scaling::AbstractSteadyPopulationScaling,
                                          residence_time)
    scale = _steady_component_scale(state, reference_scales, state_index, population_range,
                                    population_scale, population_scaling)
    return abs(residual[state_index]) * residence_time / scale
end

"""Scale of every state component in the convergence test of a steady relaxation; 1 for a zero scale."""
function _steady_convergence_scales(problem, state, reference_scales,
                                    population_scaling::AbstractSteadyPopulationScaling)
    population_range = _population_state_range(problem)
    population_scale = _steady_population_scale(problem, state, reference_scales, population_scaling)
    return [_nonzero_scale(_steady_component_scale(state, reference_scales, state_index, population_range,
                                                   population_scale, population_scaling))
            for state_index in eachindex(state, reference_scales)]
end

# A zero component has the scale `floatmin`, which would overflow the scaled equations.
_nonzero_scale(scale) = scale > floatmin(Float64) / eps(Float64) ? scale : one(scale)

"""
    _steady_state_scales(problem, ode_problem, state)

Positive magnitude of every component of a steady `state`, which scales the
linear system of its derivatives. Every component takes its own magnitude;
mesh densities below machine epsilon of the population peak are roundoff and
take that floor. A component that is zero, as in an empty tank, takes 1.
User `residual_scales` set only the convergence test.
"""
function _steady_state_scales(problem, ode_problem, state)
    reference_scales = _steady_state_reference_scales(problem, ode_problem, nothing)
    population_range = _population_state_range(problem)
    component_scales = [_steady_component_scale(state, reference_scales, state_index, population_range,
                                                zero(eltype(reference_scales)), PerComponentScaling())
                        for state_index in eachindex(state, reference_scales)]
    population_scales = @view component_scales[population_range]
    population_scales .= max.(population_scales, _steady_population_floor(problem.solver, population_scales))
    return map(_nonzero_scale, component_scales)
end
_steady_population_floor(solver::AbstractMomentSolver, population_scales) = zero(eltype(population_scales))
_steady_population_floor(solver::AbstractDiscretisedSolver, population_scales) =
    eps(Float64) * maximum(population_scales)

"""
    _is_washed_out(problem, ode_problem, state)

Whether a relaxed tank has lost the crystals it started with: its crystal
amounts are at most 1e-6 of the initial and feed values. What is left is mostly
a decaying remnant, not a steady population. Tanks without seeds never qualify.
"""
function _is_washed_out(problem, ode_problem, state)
    population_range = _population_state_range(problem)
    reference_scales = _steady_state_reference_scales(problem, ode_problem, nothing)
    crystal_amounts = _crystal_amounts(problem.solver, state[population_range])
    seed_amounts = _crystal_amounts(problem.solver, reference_scales[population_range])
    return any(>(0.0), seed_amounts) && all(crystal_amounts .<= 1e-6 .* seed_amounts)
end

"""Population values that vanish with the crystals: moments, DQMOM weights or the peak density of a mesh."""
_crystal_amounts(solver::AbstractMomentSolver, population) = population
_crystal_amounts(solver::DQMOM, population) = population[1:solver.nquadrature]
_crystal_amounts(solver::AbstractDiscretisedSolver, population) = maximum(population)

"""
    _steady_rhs_buffer(ode_problem)

Right-hand-side buffer reused by the per-step convergence check: a vector at
the solve's scalar type (Dual when the parameters are) for an in-place ODE,
`nothing` for an out-of-place one.
"""
function _steady_rhs_buffer(ode_problem)
    SciMLBase.isinplace(ode_problem) || return nothing
    scalar_type = promote_type(eltype(ode_problem.u0), _parameter_eltype(ode_problem.p))
    return similar(ode_problem.u0, scalar_type)
end
_steady_rhs!(::Nothing, ode_problem, state, parameters, simulation_time) =
    ode_problem.f(state, parameters, simulation_time)
function _steady_rhs!(derivative_buffer::AbstractVector, ode_problem, state, parameters,
                      simulation_time)
    ode_problem.f(derivative_buffer, state, parameters, simulation_time)
    return derivative_buffer
end

function _steady_autostop_callback(problem, ode_problem, reference_scales,
                                   residence_time, minimum_relaxation,
                                   residual_reltol, residual_abstol,
                                   population_scaling::AbstractSteadyPopulationScaling)
    start_time = ode_problem.tspan[1]
    tolerance = residual_reltol + residual_abstol
    population_range = _population_state_range(problem)
    derivative_buffer = _steady_rhs_buffer(ode_problem)
    # Checked after every accepted step: every scaled component must be finite
    # and within tolerance, evaluated without allocating.
    condition = (state, simulation_time, integrator) -> begin
        simulation_time - start_time >= minimum_relaxation || return false
        simulation_time > start_time || return false
        residual = _steady_rhs!(derivative_buffer, ode_problem, state, integrator.p,
                                simulation_time)
        population_scale = _steady_population_scale(problem, state, reference_scales,
                                                    population_scaling)
        for state_index in eachindex(residual, state, reference_scales)
            scaled_component = _steady_scaled_component(residual, state, reference_scales,
                state_index, population_range, population_scale, population_scaling,
                residence_time)
            isfinite(scaled_component) && scaled_component <= tolerance || return false
        end
        return true
    end
    return DiscreteCallback(condition,
                            integrator -> SciMLBase.terminate!(integrator);
                            save_positions = (false, true))
end

"""Third raw moment of a population vector in the solver's coordinates (raw moments for moment solvers)."""
_third_raw_moment(solver::AbstractDiscretisedSolver, numberdensity) =
    momentcalculator(solver.cell_centre, numberdensity, 3)
_third_raw_moment(solver::AbstractMomentSolver, raw_moments) = raw_moments[4]

"""Final saved population of a physical result, as densities or raw moments."""
_final_population_values(population::MeshPopulation) = population.numberdensity[:, end]
_final_population_values(population::Union{MomentPopulation, QuadraturePopulation}) =
    population.moments[:, end]

"""Raw density extremes and roundoff tolerance of a mesh steady state; `nothing` otherwise."""
_steady_population_density_diagnostics(solver::AbstractMomentSolver, problem, raw_state) = nothing
function _steady_population_density_diagnostics(solver::AbstractDiscretisedSolver, problem, raw_state)
    population_density = @view raw_state[_population_state_range(problem)]
    minimum_density = minimum(population_density)
    density_scale = maximum(abs, population_density)
    # Density can span many orders of magnitude at the finite-domain tail. Allow
    # only 128 machine epsilons relative to its peak; preserve the raw state and
    # report any accepted undershoot instead of clipping it or using solve tol.
    scalar_type = eltype(raw_state) <: AbstractFloat ? eltype(raw_state) : Float64
    roundoff_tolerance = 128 * eps(scalar_type) *
                         max(density_scale, floatmin(scalar_type))
    negative_count = count(value -> value < zero(value), population_density)

    return (; minimum = minimum_density,
              scale = density_scale,
              roundoff_tolerance,
              negative_count)
end

function _steady_physical_constraints(problem, raw_state, physical_result, density_diagnostics)
    all(isfinite, raw_state) || return false, :nonfinite_state
    concentration = raw_state[_solvent_state_index(problem, :concentration)]
    concentration >= 0.0 || return false, :negative_concentration
    return _steady_population_constraints(problem.solver, problem, raw_state, physical_result,
                                          density_diagnostics)
end

"""`(valid, status)` of the solver's population at a candidate steady state."""
function _steady_population_constraints(solver::AbstractDiscretisedSolver, problem, raw_state,
                                        physical_result, density_diagnostics)
    density_diagnostics.negative_count > 0 || return true, :ok
    density_diagnostics.minimum >= -density_diagnostics.roundoff_tolerance ||
        return false, :negative_number_density
    return true, :roundoff_negative_number_density
end

function _steady_population_constraints(solver::DQMOM, problem, raw_state, physical_result,
                                        density_diagnostics)
    population = physical_result.population
    all(value -> isfinite(value) && value > 0.0, population.weights) ||
        return false, :nonpositive_quadrature_weight
    all(value -> isfinite(value) && value > solver.minimum_size, population.nodes) ||
        return false, :invalid_quadrature_node
    return true, :ok
end

function _steady_population_constraints(solver::QMOM, problem, raw_state, physical_result,
                                        density_diagnostics)
    # Every saved quadrature was inverted, so it is realizable: unrealizable moments throw earlier.
    return true, :ok
end

function _steady_population_constraints(solver::MoM, problem, raw_state, physical_result,
                                        density_diagnostics)
    moments = @view raw_state[_population_state_range(problem)]
    all(value -> isfinite(value) && value >= 0.0, moments) ||
        return false, :negative_moment
    for index in 2:(length(moments) - 1)
        left = moments[index]^2
        right = moments[index - 1] * moments[index + 1]
        left <= right + 1e-10 * max(abs(left), abs(right), floatmin(Float64)) ||
            return false, :non_logconvex_moments
    end
    return true, :ok
end

"""Final lower and upper size-boundary solid mass flows; moment solvers have none."""
_steady_size_boundary_flows(solver::AbstractMomentSolver, boundary_values, zero_flow) =
    (zero_flow, zero_flow)
_steady_size_boundary_flows(solver::AbstractDiscretisedSolver, boundary_values, zero_flow) =
    (last(boundary_values.size_boundary_lower_solid_mass_flow),
     last(boundary_values.size_boundary_upper_solid_mass_flow))

function _steady_product_diagnostics(problem, raw_state, physical_result,
                                     simulation_time)
    operation = problem.operation::MSMPROperation
    flows = operation_flows(operation, simulation_time)
    volume = reactor_volume(problem, raw_state)
    residence_time = volume / flows.inflow
    moment3 = _third_raw_moment(problem.solver, _final_population_values(physical_result.population))
    feed_moment3 = _third_raw_moment(problem.solver, _operation_feed_population(problem))
    concentration = raw_state[_solvent_state_index(problem, :concentration)]
    density = problem.model.system.crystal_density * problem.model.system.volume_shape_factor
    inlet_dissolved_flow = flows.inflow * _feed_concentration(operation.feed, simulation_time)
    outlet_dissolved_flow = flows.outflow * concentration
    inlet_solid_flow = flows.inflow * density * feed_moment3
    outlet_solid_flow = flows.outflow * density * moment3
    total_inlet_flow = inlet_dissolved_flow + inlet_solid_flow
    total_outlet_flow = outlet_dissolved_flow + outlet_solid_flow
    lower_boundary_flow, upper_boundary_flow = _steady_size_boundary_flows(
        problem.solver, reactor_vars(physical_result), zero(total_outlet_flow))
    size_boundary_flow = lower_boundary_flow + upper_boundary_flow
    balance_residual = total_inlet_flow - total_outlet_flow - size_boundary_flow
    balance_scale = max(abs(total_inlet_flow), abs(total_outlet_flow), abs(size_boundary_flow), floatmin(Float64))
    relative_balance_error = abs(balance_residual) / balance_scale
    hydraulics = (; volume, inflow = flows.inflow, outflow = flows.outflow,
                    residence_time)
    product = (; dissolved_solute_flow = outlet_dissolved_flow,
                 solid_mass_flow = outlet_solid_flow)
    balance = (; inlet_dissolved_solute = inlet_dissolved_flow,
                 inlet_solid_mass = inlet_solid_flow,
                 outlet_dissolved_solute = outlet_dissolved_flow,
                 outlet_solid_mass = outlet_solid_flow,
                 total_inlet_api = total_inlet_flow,
                 total_outlet_api = total_outlet_flow,
                 size_boundary_lower_solid_mass_flow = lower_boundary_flow,
                 size_boundary_upper_solid_mass_flow = upper_boundary_flow,
                 total_api_residual = balance_residual,
                 relative_error = relative_balance_error)
    return hydraulics, product, balance
end

# Growth and nucleation feedback can damp slowly: lysozyme cases on 200-cell meshes need
# up to about 180 residence times. A candidate that never settles costs this whole horizon.
_default_steady_relaxation_horizon(problem) =
    250.0 * (problem.operation.volume / operation_flows(problem.operation, 0.0).inflow)

"""
    _steady_relaxation_solve(problem, ode_problem, algorithm;
                           steady_settings=_steady_relaxation_settings(), ode_options=(;))

Internal prepared-loss entry point. `ode_problem` is authoritative: in
particular, its `p` may be a candidate-specific `ComponentArray` with Dual
values. Without an explicit `relaxation_horizon` the ODE span is the horizon.
The returned result records failure in `retcode` and `diagnostics` instead of
throwing. Callers validate `problem` with `_validate_steadystate_problem` once:
a direct steady `solve` per call, prepared inference when it builds the run
template.
"""
function _steady_relaxation_solve(problem::DiscretisedProblem, ode_problem,
                                algorithm;
                                steady_settings::_SteadyRelaxationSettings = _steady_relaxation_settings(),
                                ode_options::NamedTuple = (;),
                                reconstruction_failure_handler = nothing)
    relax_to_steady(candidate_ode_problem) = _relax_to_steady(problem, candidate_ode_problem, algorithm;
        steady_settings, ode_options...)
    assemble_steady(steady_relaxation, equilibrium_sample) = _assemble_steady_result(
        problem, steady_relaxation, equilibrium_sample, reconstruction_failure_handler)
    scalar_type = promote_type(eltype(ode_problem.u0), _parameter_eltype(ode_problem.p))
    return _differentiated_steady_result(scalar_type, relax_to_steady, assemble_steady, problem, ode_problem)
end

"""
    _differentiated_steady_result(scalar_type, relax_to_steady, assemble_steady, problem, ode_problem)

Steady result of `ode_problem` for states of `scalar_type`. This method relaxes
the ODE in that number type. For ForwardDiff duals, `CriSToolForwardDiffExt`
relaxes the primal ODE and adds the derivatives at the steady state from the
implicit function theorem. Dual numbers exist only when ForwardDiff is loaded,
and that also loads the extension.

`relax_to_steady(ode_problem)` integrates to the steady state, and
`assemble_steady(steady_relaxation, equilibrium_sample)` builds the result from
a one-sample ODE solution of `steady_relaxation.ode_problem`.
"""
_differentiated_steady_result(scalar_type::Type, relax_to_steady, assemble_steady, problem, ode_problem) =
    _relaxed_steady_result(relax_to_steady(ode_problem), assemble_steady)

function _relaxed_steady_result(steady_relaxation, assemble_steady)
    raw_solution = steady_relaxation.raw_solution
    final_sample_index = lastindex(raw_solution.u)
    return assemble_steady(steady_relaxation,
        SciMLBase.solution_slice(raw_solution, final_sample_index:final_sample_index))
end

"""Integrate `ode_problem` until its scaled residual converges or the relaxation horizon ends."""
function _relax_to_steady(problem::DiscretisedProblem, ode_problem, algorithm;
                          steady_settings::_SteadyRelaxationSettings, callback = nothing,
                          callback_factory = nothing, ode_options...)
    start_time, original_end_time = ode_problem.tspan
    horizon = something(steady_settings.relaxation_horizon, original_end_time - start_time)
    steady_settings.minimum_relaxation <= horizon ||
        throw(ArgumentError("minimum_relaxation must not exceed relaxation_horizon."))
    end_time = start_time + horizon
    active_ode_problem = end_time == original_end_time ? ode_problem :
                         remake(ode_problem; tspan = (start_time, end_time))

    residual_limit = steady_settings.reltol + steady_settings.abstol
    flow = operation_flows(problem.operation, start_time).inflow
    residence_time = problem.operation.volume / flow
    reference_scales = _steady_state_reference_scales(problem, active_ode_problem,
                                                      steady_settings.residual_scales)
    population_scaling = _steady_population_scaling(problem.solver, steady_settings.residual_scales)
    convergence_callback = _steady_autostop_callback(
        problem, active_ode_problem, reference_scales, residence_time,
        steady_settings.minimum_relaxation, steady_settings.reltol, steady_settings.abstol,
        population_scaling)

    # A transient solver tolerance can be much looser than the requested
    # equilibrium residual. Steady relaxation defaults to consistent precision
    # and a hydraulic step bound; explicit caller options still win.
    integration_options = merge((;
        reltol = min(problem.solver.reltol,
            residual_limit / (100 * sqrt(length(ode_problem.u0)))),
        dtmax = residence_time / 4), NamedTuple(ode_options))
    raw_solution = _solve_crystallisation_ode(
        problem, active_ode_problem, algorithm, [end_time]; integration_options...,
        callback = CallbackSet(convergence_callback, callback), callback_factory)
    return (; ode_problem = active_ode_problem, raw_solution, steady_settings, integration_options,
              residual_limit, residence_time, reference_scales, population_scaling)
end

"""Check a one-sample `equilibrium_sample` of a finished relaxation and build its steady result."""
function _assemble_steady_result(problem::DiscretisedProblem, steady_relaxation, equilibrium_sample,
                                 reconstruction_failure_handler)
    (; steady_settings, residual_limit, reference_scales, population_scaling) = steady_relaxation
    final_ode_state = only(equilibrium_sample.u)
    raw_state = collect(final_ode_state)
    final_time = only(equilibrium_sample.t)
    residual, scaled_residual = _steady_scaled_residual(
        problem, steady_relaxation.ode_problem, final_ode_state, equilibrium_sample.prob.p, final_time,
        steady_relaxation.residence_time, reference_scales, population_scaling)
    scaled_residual_norm = maximum(scaled_residual)
    solver_success = SciMLBase.successful_retcode(equilibrium_sample.retcode)
    converged = solver_success && all(isfinite, scaled_residual) &&
                scaled_residual_norm <= residual_limit

    return _on_reconstructed(_reconstruct_solution(problem, equilibrium_sample),
                             reconstruction_failure_handler, equilibrium_sample) do physical_result
        density_diagnostics = _steady_population_density_diagnostics(problem.solver, problem, raw_state)
        physical_valid, physical_status = _steady_physical_constraints(
            problem, raw_state, physical_result, density_diagnostics)
        hydraulics, product, balance = _steady_product_diagnostics(
            problem, raw_state, physical_result, final_time)
        balance_valid = balance.relative_error <= steady_settings.balance_reltol
        diagnostics = (; converged,
                        residual_norm = norm(residual, Inf),
                        scaled_residual_norm, residual_limit,
                        residual_scales = reference_scales,
                        population_scaling = _steady_population_scaling_label(population_scaling),
                        physical_state_valid = physical_valid,
                        physical_state_status = physical_status,
                        population_density_diagnostics = density_diagnostics,
                        total_api_balance = balance,
                        balance_reltol = steady_settings.balance_reltol,
                        balance_valid,
                        equilibrium_time = final_time,
                        ode_final_state = raw_state,
                        steady_relaxation.integration_options,
                        solver_success,
                        ode_retcode = equilibrium_sample.retcode)

        return CrystallisationSteadyStateSolution(physical_result, _equilibrium_values(physical_result),
                                                   residual, scaled_residual,
                                                   hydraulics, product, diagnostics,
                                                   equilibrium_sample.stats,
                                                   _steady_retcode(equilibrium_sample.retcode, converged,
                                                                   physical_valid, balance_valid))
    end
end

"""
    CrystallisationSteadyStateProblem(problem::CrystallisationProblem; autonomous=false, u0=nothing)

Steady-state counterpart of a transient `problem`, solved with
`solve(steady_problem, solver; relaxation_horizon, reltol, abstol, ...)`:
relax a constant, autonomous fixed-volume MSMPR to a stable steady state.
`autonomous = true` declares that opaque time profiles and user-defined
kinetics are time invariant. `u0` is an optional initial guess as a complete
state vector in the solver's layout; without it the relaxation starts from the
problem's conditions. The problem's `tspan` is not used: the relaxation runs
from `t0` over the relaxation horizon.

SciMLBase's `SteadyStateProblem` wraps an `ODEFunction` and an initial state,
both of which depend on the solver here, so CriSTool owns this steady type.
"""
struct CrystallisationSteadyStateProblem{Problem <: CrystallisationProblem,
                                         Guess <: Union{Nothing, Vector{Float64}}} <:
       SciMLBase.AbstractSciMLProblem
    problem::Problem
    u0::Guess
    autonomous::Bool
end

CrystallisationSteadyStateProblem(problem::CrystallisationProblem; autonomous::Bool = false,
                                  u0::Union{Nothing, AbstractVector} = nothing) =
    CrystallisationSteadyStateProblem(problem, _steady_initial_guess(u0), autonomous)

_steady_initial_guess(::Nothing) = nothing
_steady_initial_guess(initial_guess::AbstractVector) = collect(Float64, initial_guess)

"""The solve-time problem, starting from the steady initial guess when one is given."""
_steady_initial_problem(discretised_problem::DiscretisedProblem, ::Nothing) = discretised_problem
_steady_initial_problem(discretised_problem::DiscretisedProblem, initial_guess::Vector{Float64}) =
    _validate_discretised_problem(_problem_with_initial_state(discretised_problem, initial_guess))

"""
    solve(steady_problem::CrystallisationSteadyStateProblem, solver::AbstractSolver;
          relaxation_horizon=nothing, minimum_relaxation=0.0, reltol=1e-10, abstol=1e-12,
          residual_scales=nothing, balance_reltol=1e-5,
          alg=nothing, callback=nothing, callback_factory=nothing, ode_options...)
        -> CrystallisationSteadyStateSolution

Integrate the generated ODE of `solver` and stop early only when the scaled
full-state RHS residual is within `reltol + abstol`.

- `relaxation_horizon` (s): longest relaxation time; `nothing` uses 250
  residence times.
- `minimum_relaxation` (s): earliest time at which the residual stop may fire.
- `reltol`, `abstol`: steady residual tolerances, as in SciML's `DynamicSS`.
  The integrator takes `abstol` from the solver, and the smaller of the solver's
  `reltol` and a value derived from the residual tolerances.
- `residual_scales`: optional positive per-state residual scales.
- `balance_reltol`: accepted relative total-API flow-balance error.
- `callback`, `callback_factory` and other integrator keywords (`dtmax`,
  `maxiters`, `tstops`, ...) act as in the transient `solve`.

The result's `retcode` reports the outcome; when it is unsuccessful
(relaxation horizon, residual, physical constraints or total-API flow balance)
the direct solve throws `SteadyStateConvergenceError`, which carries the
unsuccessful result and its diagnostics. `steady.equilibrium` holds the
equilibrium values (`steady.equilibrium.concentration`, `.d43`).

With ForwardDiff dual numbers in `problem.p`, the relaxation runs on primal
values and the derivatives come from one linear solve at the steady state, so a
gradient costs about one steady solve. Callbacks then see primal
numbers, and a failed solve carries primal values.

Opaque time profiles and user-defined kinetics require
`CrystallisationSteadyStateProblem(problem; autonomous = true)` as an explicit
declaration that their behavior is time invariant. Batch and fed-batch
problems remain transient `solve(problem, solver)` workflows.
"""
function SciMLBase.solve(steady_problem::CrystallisationSteadyStateProblem, solver::AbstractSolver;
                         alg = nothing, solve_keywords...)
    relaxation_settings, integrator_keywords = _split_steady_keywords(NamedTuple(solve_keywords))
    ode_options = _checked_ode_options(integrator_keywords)
    steady_settings = _steady_relaxation_settings(; relaxation_settings...)
    transient_problem = steady_problem.problem
    discretised_problem = _steady_initial_problem(DiscretisedProblem(transient_problem, solver),
                                                  steady_problem.u0)
    _validate_steadystate_problem(discretised_problem; autonomous = steady_problem.autonomous)
    kinetic_values = _validate_kinetic_values(discretised_problem, transient_problem.p)
    horizon = something(steady_settings.relaxation_horizon,
                        _default_steady_relaxation_horizon(discretised_problem))
    start_time = first(transient_problem.tspan)
    ode_problem, default_algorithm = crystallisation_odeproblem(
        solver, discretised_problem, (start_time, start_time + horizon), kinetic_values)
    steady = _steady_relaxation_solve(
        discretised_problem, ode_problem, something(alg, default_algorithm);
        steady_settings, ode_options)
    SciMLBase.successful_retcode(steady) || throw(SteadyStateConvergenceError(steady))
    return steady
end

"""Split the keywords of a steady `solve` into relaxation settings and integrator options."""
function _split_steady_keywords(solve_keywords::NamedTuple)
    is_relaxation_setting = in(fieldnames(_SteadyRelaxationSettings))
    return solve_keywords[filter(is_relaxation_setting, keys(solve_keywords))],
           solve_keywords[filter(!is_relaxation_setting, keys(solve_keywords))]
end

const _CrystallisationEnsemble = EnsembleProblem{<:Union{CrystallisationProblem, CrystallisationSteadyStateProblem}}

"""
    solve(ensemble::EnsembleProblem, solver::AbstractSolver, ensemblealg=EnsembleThreads();
          trajectories, batch_size=trajectories, solve_keywords...) -> EnsembleSolution

Solve `trajectories` variations of a `CrystallisationProblem` with SciMLBase's
ensemble machinery. `EnsembleProblem(problem; prob_func, output_func, reduction)`
is SciML's own type: with SciMLBase 3, `prob_func(problem, ctx)` returns the
problem of trajectory `ctx.sim_id`, usually by `remake`. `solve_keywords`
(`saveat`, `reltol`, `callback`, ...) go to every `solve(problem, solver)`, and
the solution of trajectory `i` is `ensemble_solution.u[i]`. `EnsembleThreads()`
and `EnsembleSerial()` give identical trajectories: each solve builds its own
caches. Give a callback with mutable state as a `callback_factory`, because all
trajectories share one `callback`.

A `CrystallisationSteadyStateProblem` works too; a trajectory that does not
converge throws, as in its single `solve`.
"""
SciMLBase.solve(ensemble_problem::_CrystallisationEnsemble, solver::AbstractSolver,
                ensemblealg::SciMLBase.BasicEnsembleAlgorithm; ensemble_keywords...) =
    SciMLBase.__solve(ensemble_problem, solver, ensemblealg; ensemble_keywords...)
SciMLBase.solve(ensemble_problem::_CrystallisationEnsemble, solver::AbstractSolver; ensemble_keywords...) =
    solve(ensemble_problem, solver, EnsembleThreads(); ensemble_keywords...)
