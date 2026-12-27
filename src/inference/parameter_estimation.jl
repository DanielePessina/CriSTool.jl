"""
Prepared solve templates and objective evaluation shared by `fit`, `predict` and
the Bayesian/ABC workflows.
"""

"""
    AbstractSimulationMode

How a prepared run is solved: `TransientMode()` integrates the trajectory over
the observation times; `SteadyMode(; ...)` relaxes an autonomous MSMPR to its
equilibrium and compares the steady values with every observation.
"""
abstract type AbstractSimulationMode end

"""
    TransientMode()

Integrate each run from time zero and compare the trajectory with observations
at their measured times. This is the default for `EstimationProblem` and `predict`.
"""
struct TransientMode <: AbstractSimulationMode end

"""
    SteadyMode(; autonomous=false, relaxation_horizon=nothing, minimum_relaxation=0.0,
               reltol=1e-10, abstol=1e-12, residual_scales=nothing, balance_reltol=1e-5)

Relax each run to its MSMPR steady state and compare the steady values with
every observation, regardless of observation time. Run conditions must be
numeric. `autonomous` is the declaration of
`CrystallisationSteadyStateProblem` (callable kinetic laws need
`autonomous = true`); the other keywords are those of the steady `solve`,
with the same defaults: without `relaxation_horizon`, each run relaxes for up to
250 residence times.
"""
struct SteadyMode <: AbstractSimulationMode
    autonomous::Bool
    settings::_SteadyRelaxationSettings
end
SteadyMode(; autonomous::Bool = false, relaxation_settings...) =
    SteadyMode(autonomous, _steady_relaxation_settings(; relaxation_settings...))

"""
    PreparedRun

One configured run resolved for the prepared solver (a `DiscretisedProblem`)
with its `ODEProblem` template, resolved ODE algorithm, save times and
composite kinetic `paramaxis`. The template and axis are built once and reused
across parameter vectors with `remake`, so the estimation loop never
reconstructs them (a callable law rebuilds its axis from its parameter values on every
`paramaxis` call).
"""
struct PreparedRun{Problem <: DiscretisedProblem, Template, Algorithm, ParameterAxis}
    problem::Problem
    odeproblem::Template
    algorithm::Algorithm
    saveat::Vector{Float64}
    parameter_axis::ParameterAxis
end

"""
    PreparedSolves

Prepared runs that share one simulation mode and one set of numerical solve
settings. `requested_algorithm` is the caller's ODE algorithm `alg` (or `nothing`),
kept so predictions reuse the same request. `ode_options` are the integrator
keywords of every solve, including `callback` and `callback_factory`.
"""
struct PreparedSolves{Runs <: AbstractVector{<:PreparedRun}, Mode <: AbstractSimulationMode,
                      Algorithm, ODEOptions <: NamedTuple}
    runs::Runs
    mode::Mode
    requested_algorithm::Algorithm
    ode_options::ODEOptions
end

# A numerical return-code failure must remain a failed candidate even if its
# truncated population cannot be reconstructed into physical size metrics.
# Its `retcode` is the ODE code of a failed solve, or `Failure` when the saved
# states could not be reconstructed; `reason` keeps that code or the DomainError.
struct FailedPreparedSimulation{TS, TR} <: AbstractSolution
    t::Vector{Float64}
    concentration::Vector{Float64}
    d32::Vector{Float64}
    d43::Vector{Float64}
    d50q::Vector{Float64}
    ode_stats::TS
    reason::TR
    retcode::SciMLBase.ReturnCode.T
end
state_vars(failed_solution::FailedPreparedSimulation) = (; concentration = failed_solution.concentration)
size_metrics(failed_solution::FailedPreparedSimulation) =
    (; d32 = failed_solution.d32, d43 = failed_solution.d43, d50q = failed_solution.d50q)

function _failed_prepared_simulation(prepared_run::PreparedRun, ode_solution, reason)
    missing_values = fill(NaN, length(prepared_run.saveat))
    return FailedPreparedSimulation(copy(prepared_run.saveat), missing_values,
        copy(missing_values), copy(missing_values), copy(missing_values), ode_solution.stats, reason,
        _failed_prepared_retcode(reason))
end
_failed_prepared_retcode(failed_retcode::SciMLBase.ReturnCode.T) = failed_retcode
_failed_prepared_retcode(reconstruction_error::DomainError) = SciMLBase.ReturnCode.Failure

"""
    LossSetup

Prepared solves bundled with the measured experiments they are scored against:
the observable order, the scored sample indices per experiment, the observable
weights resolved from the preparation loss, and local observable projections.
Built with `prepare_loss` (normally through `EstimationProblem`) and evaluated with
`loss(lf, setup, params)`.
"""
struct LossSetup{Solves <: PreparedSolves, Weights <: NamedTuple, Projections <: NamedTuple,
                 Parallel <: SciMLBase.BasicEnsembleAlgorithm}
    solves::Solves
    experiments::Vector{CrystallisationExperiment}
    observable_names::Vector{Symbol}
    included_observations::Vector{Dict{Symbol, Vector{Int}}}
    observable_weights::Weights
    observable_projections::Projections
    parallel::Parallel
end

# Transient runs always start at time zero; steady runs need no start.
function _run_save_times(::TransientMode, observation_times::AbstractVector)
    first(observation_times) >= 0 ||
        throw(ArgumentError("Observation times must be nonnegative; runs start at time zero."))
    return sort!(unique!(vcat(0.0, observation_times)))
end
_run_save_times(::SteadyMode, observation_times::AbstractVector) = collect(Float64, observation_times)

_integration_times(::TransientMode, configured_problem, save_times) = save_times
function _integration_times(steady_mode::SteadyMode, configured_problem, save_times)
    _validate_steadystate_problem(configured_problem; autonomous = steady_mode.autonomous)
    relaxation_horizon = something(steady_mode.settings.relaxation_horizon,
        _default_steady_relaxation_horizon(configured_problem))
    return [0.0, Float64(relaxation_horizon)]
end

"""
    _prepare_solves(configured_problems, observation_times, mode; solver,
                    alg=nothing, ode_options...) -> PreparedSolves

Build one `ODEProblem` template per configured problem under `solver`.
`observation_times[i]` are the times at which run `i` is compared or reported;
they, not the problem's `tspan`, set the integration span. The problems must
share the kinetic parameter axis. `ode_options` are the integrator keywords of
`solve(problem, solver)`.
"""
function _prepare_solves(configured_problems::AbstractVector{<:CrystallisationProblem},
                         observation_times::AbstractVector, simulation_mode::AbstractSimulationMode;
                         solver::AbstractSolver, alg = nothing, ode_options...)
    checked_options = _checked_ode_options(ode_options)
    isempty(configured_problems) && throw(ArgumentError("At least one run is required."))
    length(configured_problems) == length(observation_times) ||
        throw(ArgumentError("Supply one set of observation times per run."))
    parameter_axis = paramaxis(first(configured_problems))
    all(paramaxis(configured) == parameter_axis for configured in configured_problems) ||
        throw(ArgumentError("Configured problems must share the same kinetic parameter axis."))
    prepared_runs = map(configured_problems, observation_times) do configured, run_times
        discretised_run = DiscretisedProblem(configured, solver)
        kinetic_values = _validate_kinetic_values(discretised_run, configured.p)
        save_times = _run_save_times(simulation_mode, run_times)
        _validate_save_times(save_times)
        integration_times = _integration_times(simulation_mode, discretised_run, save_times)
        _validate_save_times(integration_times)
        odeproblem, default_algorithm = crystallisation_odeproblem(solver, discretised_run,
            (first(integration_times), last(integration_times)), kinetic_values)
        PreparedRun(discretised_run, odeproblem, something(alg, default_algorithm), save_times,
                    parameter_axis)
    end
    _check_ode_option_names(first(prepared_runs); checked_options...)
    return PreparedSolves(prepared_runs, simulation_mode, alg, checked_options)
end

# The ODE solver alone knows its keywords, so one `init` reports a misspelt one when the
# problem is built and not at the first loss evaluation.
function _check_ode_option_names(prepared_run::PreparedRun; callback = nothing, callback_factory = nothing,
                                 ode_options...)
    isempty(ode_options) && return nothing
    SciMLBase.init(prepared_run.odeproblem, prepared_run.algorithm;
        _solver_initial_step(prepared_run.problem.solver)..., ode_options...)
    return nothing
end

"""
    prepare_loss(configured_problems, experiments; solver, mode=TransientMode(), loss_function=nothing,
                 observable_order=nothing, observable_projections=(;), solve settings...) -> LossSetup

Prepare one explicitly configured problem per experiment, solved with `solver`. Initial conditions,
seeds, temperature and physical properties come from those problems; observations
supply targets and times. Time-zero observations that a run reads through
`FromObservation` conditions are its initial values and are not scored.
`loss_function` supplies the observable weights; without it every weight is 1.
"""
function prepare_loss(configured_problems::AbstractVector{<:CrystallisationProblem},
                      experiments::AbstractVector{<:CrystallisationExperiment};
                      solver::AbstractSolver, mode::AbstractSimulationMode = TransientMode(),
                      loss_function = nothing,
                      observable_order = nothing, observable_projections::NamedTuple = (;),
                      alg = nothing, parallel::SciMLBase.BasicEnsembleAlgorithm = EnsembleSerial(),
                      ode_options...)
    length(configured_problems) == length(experiments) && !isempty(experiments) ||
        throw(ArgumentError("Supply one configured problem per experiment."))
    prepared_solves = _prepare_solves(configured_problems, map(_observation_times, experiments), mode;
        solver, alg, ode_options...)
    _validate_loss_projection_names(prepared_solves, observable_projections)
    schemas = [collect(propertynames(expt.observables)) for expt in experiments]
    heterogeneous_schema = any(Set(schema) != Set(first(schemas)) for schema in schemas)
    all_names = union(schemas...)
    names = isnothing(observable_order) ?
        (heterogeneous_schema ? sort(all_names) : first(schemas)) : collect(Symbol, observable_order)
    length(unique(names)) == length(names) && Set(names) == Set(all_names) ||
        throw(ArgumentError("observable_order must list every measured observable exactly once."))
    included = [Dict(name => _scored_indices(expt, name) for name in propertynames(expt.observables))
                for expt in experiments]
    observable_weights = _observable_weights(loss_function, names,
        heterogeneous_schema && isnothing(observable_order))
    return LossSetup(prepared_solves, collect(CrystallisationExperiment, experiments), names, included,
                     observable_weights, observable_projections, parallel)
end

const _BUILTIN_LOSS_PROJECTION_NAMES = (
    :concentration, :d10, :d32, :d43, :d10q, :d50q, :d90q, :moment2,
    :numberdensity, :voldensity, :moments, :quadrature_nodes,
    :quadrature_weights, :weights, :nodes, :volume,
    :size_boundary_lower_solid_mass_flow, :size_boundary_upper_solid_mass_flow)

function _validate_loss_projection_names(prepared_solves::PreparedSolves, observable_projections)
    isempty(observable_projections) && return nothing
    builtin_names = Set(_BUILTIN_LOSS_PROJECTION_NAMES)
    for prepared_run in prepared_solves.runs
        union!(builtin_names, propertynames(prepared_run.problem.initial_solvent_state))
    end
    collisions = sort!(collect(intersect(Set(propertynames(observable_projections)),
                                         builtin_names)))
    isempty(collisions) && return nothing
    collision_names = join((":$name" for name in collisions), ", ")
    throw(ArgumentError("Local projections must not replace built-in or configured " *
                        "solvent observables: $collision_names."))
end

# Time-zero samples that a run reads as initial values are its conditions, not targets.
function _scored_indices(expt::CrystallisationExperiment, name::Symbol)
    measured_times = getproperty(expt.observables, name).time
    name in observation_sources(expt.conditions) || return collect(eachindex(measured_times))
    return [sample_index for sample_index in eachindex(measured_times) if !iszero(measured_times[sample_index])]
end

"""Observable weights by name, resolved once from the preparation loss."""
_observable_weights(loss_function, names, ambiguous_order::Bool) =
    NamedTuple{Tuple(names)}(ntuple(_ -> 1.0, length(names)))
_observable_weights(loss_function::Union{GaussianNLL, MeanAbsoluteError}, names, ambiguous_order::Bool) =
    NamedTuple{Tuple(names)}(Tuple(_checked_weight.(_weights_in_order(loss_function.weighting, names, ambiguous_order))))

function _weights_in_order(weighting::Union{NamedTuple, AbstractDict}, names, ambiguous_order::Bool)
    extra_names = setdiff(collect(keys(weighting)), names)
    isempty(extra_names) || throw(ArgumentError("Weights refer to unmeasured observables: $extra_names"))
    return [get(weighting, name, 1.0) for name in names]
end

function _weights_in_order(weighting::AbstractVector, names, ambiguous_order::Bool)
    ordered_weights = [objective_index <= length(weighting) ? weighting[objective_index] : 1.0
                       for objective_index in eachindex(names)]
    ambiguous_order && !allequal(ordered_weights) && throw(ArgumentError(
        "Nonuniform vector weights with different observable subsets require observable_order; use named weights instead."))
    return ordered_weights
end

function _checked_weight(weight)
    weight isa Real && isfinite(weight) && weight >= 0 ||
        throw(ArgumentError("Observable weights must be finite nonnegative numbers."))
    return Float64(weight)
end

_kinetic_parameter_count(prepared_run::PreparedRun) = ComponentArrays.last_index(prepared_run.parameter_axis)
_kinetic_parameter_count(prepared_solves::PreparedSolves) = _kinetic_parameter_count(first(prepared_solves.runs))
_kinetic_parameter_count(setup::LossSetup) = _kinetic_parameter_count(setup.solves)

"""
    _params_to_p(prepared_run, params) -> ComponentArray

Split a flat parameter vector into the named parameter container used by the
ODE right-hand sides, in the canonical order
`[p_nucleation; p_growth; p_dissolution; p_aggregation; p_breakage]`.
"""
_params_to_p(prepared_run::PreparedRun, params) = _kinetic_values_on_axis(prepared_run.parameter_axis, params)

function _kinetic_values_on_axis(parameter_axis, params)
    params isa AbstractVector || throw(ArgumentError("Kinetic parameters must be a vector."))
    expected_parameters = ComponentArrays.last_index(parameter_axis)
    length(params) == expected_parameters ||
        throw(ArgumentError("Expected $expected_parameters kinetic parameters, received $(length(params))."))
    # ComponentArray with the composite kinetic axis: `p.nucl`/`p.gr` are
    # views, so the rate functions' `_named_params` short-circuits without
    # rebuilding the parameter container on every ODE step.
    return ComponentArray(params isa ComponentArray ? getdata(params) : params, parameter_axis)
end

"""
    _solve_prepared(prepared_solves, prepared_run, params) -> AbstractSolution

Solve one prepared run for a parameter vector: `remake` its template with the
named parameter container and solve it in the prepared simulation mode.
"""
_solve_prepared(prepared_solves::PreparedSolves, prepared_run::PreparedRun, params) =
    _solve_prepared(prepared_solves.mode, prepared_run,
        remake(prepared_run.odeproblem; p = _params_to_p(prepared_run, params)),
        prepared_solves.ode_options)

function _solve_prepared(steady_mode::SteadyMode, prepared_run::PreparedRun, remade_problem,
                         ode_options::NamedTuple)
    return _steady_relaxation_solve(prepared_run.problem, remade_problem, prepared_run.algorithm;
        steady_settings = steady_mode.settings, ode_options,
        reconstruction_failure_handler = (raw_solution, reconstruction_error) ->
            _failed_prepared_simulation(prepared_run, raw_solution, reconstruction_error))
end

function _solve_prepared(::TransientMode, prepared_run::PreparedRun, remade_problem,
                         ode_options::NamedTuple)
    raw_solution = _solve_crystallisation_ode(prepared_run.problem, remade_problem,
        prepared_run.algorithm, prepared_run.saveat; ode_options...)
    SciMLBase.successful_retcode(raw_solution.retcode) ||
        return _failed_prepared_simulation(prepared_run, raw_solution, raw_solution.retcode)
    return _on_reconstructed(identity, _reconstruct_solution(prepared_run.problem, raw_solution),
        (failed_solution, reconstruction_error) ->
            _failed_prepared_simulation(prepared_run, failed_solution, reconstruction_error),
        raw_solution)
end

"""Sorted distinct times of every observable measured in `expt`."""
function _observation_times(expt::CrystallisationExperiment)
    times = Float64[]
    for measured in values(expt.observables)
        append!(times, measured.time)
    end
    return sort!(unique!(times))
end

function _variance_at(observable::Observable, index::Int)
    return observable.variance === nothing ? nothing : observable.variance[index]
end

function _scaled_variance_floor(mean_value, relative_variance_floor)
    value_scale = max(abs(mean_value), eps(float(one(mean_value))))
    return relative_variance_floor * value_scale^2
end

function _measurement_variance(observable, mean_value, index,
                               ::MeasuredVariance, relative_variance_floor)
    measured_variance = _variance_at(observable, index)
    measured_variance isa Real && isfinite(measured_variance) && measured_variance > 0 ||
        throw(ArgumentError("Gaussian likelihood requires supplied strictly positive measurement variance."))
    return measured_variance
end

function _measurement_variance(observable, mean_value, index,
                               model::RelativeVariance, relative_variance_floor)
    variance_floor = _scaled_variance_floor(mean_value, relative_variance_floor)
    return max(variance_floor, (0.01 * model.percent * abs(mean_value))^2)
end

function _linear_interpolate(xs::AbstractVector, ys::AbstractVector, x::Real)
    x <= xs[1] && return ys[1]
    x >= xs[end] && return ys[end]
    right = searchsortedfirst(xs, x)
    right == 1 && return ys[1]
    xs[right] == x && return ys[right]
    left = right - 1
    fraction = (x - xs[left]) / (xs[right] - xs[left])
    return ys[left] + fraction * (ys[right] - ys[left])
end

# Projections always see a trajectory; a steady result exposes scalars, so they get its endpoint solution.
_projection_trajectory(solution::AbstractSolution) = solution
_projection_trajectory(steady_result::CrystallisationSteadyStateSolution) = steady_result.solution

function _projected_values(observable_projections::NamedTuple, solution::AbstractSolution, name::Symbol)
    hasproperty(observable_projections, name) || return observable_values(solution, name)
    solution = _projection_trajectory(solution)
    projected_values = getproperty(observable_projections, name)(solution)
    projected_values isa AbstractVector && length(projected_values) == length(solution.t) ||
        throw(ArgumentError("Projection :$name must return a trajectory matching the solution times."))
    all(projected_value isa Real && isfinite(projected_value) for projected_value in projected_values) ||
        throw(ArgumentError("Projection :$name must contain finite real values."))
    return projected_values
end

"""
    _predicted_series(mode, observable_projections, solution, name, target_times)

Simulated `name` at `target_times`: interpolated along a transient trajectory,
or the single steady value repeated for every target time.
"""
function _predicted_series(::TransientMode, observable_projections::NamedTuple,
                           solution::AbstractSolution, name::Symbol, target_times::AbstractVector)
    projected_values = _projected_values(observable_projections, solution, name)
    projected_values isa AbstractVector ||
        throw(ArgumentError("Simulated observable :$name must be a trajectory."))
    all(first(solution.t) <= measured_time <= last(solution.t) for measured_time in target_times) ||
        throw(ArgumentError("Observation times for :$name lie outside the simulated time span."))
    return [_linear_interpolate(solution.t, projected_values, measured_time) for measured_time in target_times]
end

_predicted_series(::SteadyMode, observable_projections::NamedTuple, solution::AbstractSolution,
                  name::Symbol, target_times::AbstractVector) =
    fill(only(_projected_values(observable_projections, solution, name)), length(target_times))

# One scored measurement's contribution, and how an observable's contributions pool.
function _residual_term(likelihood::GaussianNLL, measured::Observable, measurement_index::Int, residual)
    variance = _measurement_variance(measured, measured.mean[measurement_index], measurement_index,
        likelihood.variance_model, likelihood.relative_variance_floor)
    return 0.5 * (log(2π * variance) + residual^2 / variance)
end
_residual_term(::MeanAbsoluteError, measured::Observable, measurement_index::Int, residual) = abs(residual)

_pooled(::GaussianNLL, objective_sum, observation_count::Int) = objective_sum
_pooled(::MeanAbsoluteError, objective_sum, observation_count::Int) =
    observation_count > 0 ? objective_sum / observation_count : objective_sum

"""
    _experiment_solutions(parallel, prepared_solves, params)

One solution per prepared run, in run order. `EnsembleSerial` returns a lazy
generator, so a loss that stops at the first failed solve never pays for the
remaining runs. `EnsembleThreads` solves the runs on a threaded loop; runs own
distinct templates, so no task shares mutable solver state with another.
Scoring then consumes the solutions in run order in both cases, which keeps
threaded and serial losses bitwise identical.
"""
_experiment_solutions(::EnsembleSerial, prepared_solves::PreparedSolves, params) =
    (_solve_prepared(prepared_solves, prepared_run, params) for prepared_run in prepared_solves.runs)

function _experiment_solutions(::EnsembleThreads, prepared_solves::PreparedSolves, params)
    run_solutions = Vector{AbstractSolution}(undef, length(prepared_solves.runs))
    run_failures = Vector{Any}(nothing, length(prepared_solves.runs))
    Threads.@threads for run_index in eachindex(prepared_solves.runs)
        # Keep each run's exception so the first one in run order is rethrown as it is, not
        # wrapped in a task failure; serial and threaded losses then raise the same error.
        try
            run_solutions[run_index] = _solve_prepared(prepared_solves, prepared_solves.runs[run_index], params)
        catch run_failure
            run_failures[run_index] = run_failure
        end
    end
    first_failure = findfirst(!isnothing, run_failures)
    first_failure === nothing || throw(run_failures[first_failure])
    return run_solutions
end

_experiment_solutions(unsupported::SciMLBase.BasicEnsembleAlgorithm, prepared_solves, params) =
    _unsupported_parallel(unsupported)

"""Reject an ensemble algorithm other than `EnsembleSerial()` or `EnsembleThreads()`."""
_unsupported_parallel(unsupported::SciMLBase.BasicEnsembleAlgorithm) =
    throw(ArgumentError("parallel must be EnsembleSerial() or EnsembleThreads(), got $(typeof(unsupported))."))

"""
    _loss_objectives(lf, setup, params) -> Vector

One weighted objective per observable in `setup.observable_names`, pooled over
every scored measurement of every experiment. A numerically failed solve gives
each observable its weighted penalty.
"""
function _loss_objectives(lossfunction::Union{GaussianNLL, MeanAbsoluteError}, setup::LossSetup, params)
    expected_count = _kinetic_parameter_count(setup)
    length(params) == expected_count || throw(DimensionMismatch(
        "Expected $expected_count kinetic parameters, received $(length(params))."))
    observable_weights = setup.observable_weights
    objective_sums = [zero(eltype(params)) for _ in setup.observable_names]
    observation_counts = zeros(Int, length(setup.observable_names))
    prepared_solves = setup.solves
    experiment_solutions = _experiment_solutions(setup.parallel, prepared_solves, params)
    for (experiment_index, (solution, expt)) in enumerate(zip(experiment_solutions, setup.experiments))
        # Numerical failures have a definite penalty. Exceptions from data,
        # kinetics and custom observables propagate, including DomainError.
        SciMLBase.successful_retcode(solution) || return [zero(eltype(params)) + observable_weight * CRISTOOL_FAILED_SIMULATION_PENALTY
                                    for observable_weight in observable_weights]
        _accumulate_experiment_objectives!(objective_sums, observation_counts, lossfunction,
                                           setup, experiment_index, expt, solution)
    end
    return [observable_weights[objective_index] *
            _pooled(lossfunction, objective_sums[objective_index], observation_counts[objective_index])
            for objective_index in eachindex(setup.observable_names)]
end

"""
    _accumulate_experiment_objectives!(objective_sums, observation_counts, lf, setup,
                                       experiment_index, expt, solution)

Add the scored residual terms of one experiment to the per-observable sums.
The solver result type is only known at run time, so this function barrier
lets each solution type compile its own observable lookups.
"""
function _accumulate_experiment_objectives!(objective_sums, observation_counts, lossfunction,
                                            setup::LossSetup, experiment_index::Int,
                                            expt::CrystallisationExperiment, solution::AbstractSolution)
    observable_weights = setup.observable_weights
    prepared_solves = setup.solves
    for (objective_index, name) in enumerate(setup.observable_names)
        hasproperty(expt.observables, name) || continue
        iszero(observable_weights[objective_index]) && continue
        included_indices = setup.included_observations[experiment_index][name]
        isempty(included_indices) && continue
        measured = getproperty(expt.observables, name)
        predicted = _predicted_series(prepared_solves.mode, setup.observable_projections,
            solution, name, measured.time)
        for measurement_index in included_indices
            residual = predicted[measurement_index] - measured.mean[measurement_index]
            objective_sums[objective_index] += _residual_term(lossfunction, measured, measurement_index, residual)
            observation_counts[objective_index] += 1
        end
    end
    return objective_sums
end

"""
    loss(lf, setup::LossSetup, params)

Sum named observable objectives across experiments. MAE pools each observable's
included points before averaging; likelihood sums their NLL contributions.
Observable weights are those resolved from the loss the setup was prepared with.
Unsuccessful numerical solves receive a penalty. Invalid inputs and user-code
exceptions propagate to the caller.
"""
loss(lossfunction::Union{MeanAbsoluteError, GaussianNLL}, setup::LossSetup, params) =
    sum(_loss_objectives(lossfunction, setup, params))
