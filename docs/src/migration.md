# Migration to named model workflows

This redesign intentionally changes the recommended interface:

| Earlier workflow | Model workflow |
| --- | --- |
| Kinetic law plus an ordered flat vector | `law(name = value, ...)` holds the values as fields |
| Rebuild physical keyword settings in each routine | Reuse `CrystallisationModel` |
| `runsimulation` returns problem and solution | `solve(CrystallisationProblem(model, conditions, tspan), solver; saveat)` returns solution |
| Separate fixed and free variants | Select a subset in a study specification |
| Positional PE/MCMC/ABCDE routines | `EstimationProblem` then `solve(problem, alg)` |
| Prior arrays indexed by kinetic block order | Named `priors` of an `EstimationProblem` |
| First concentration sample treated as C0 | Require mapped time-zero observations |
| Missing likelihood variance gets a fallback | Supplied positive variance or an error loss |
| Seed mesh rescaled to recover omitted mass | Checked support/domain and no silent rescaling |
| Anonymous ensemble matrices | Named joint `ParameterSamples` with sample IDs |

The numerical solver implementations and solution accessors remain reusable.
`solve(remake(problem; p = values), solver)` is the low-level interface for
automatic differentiation and sensitivity work. The vector-assembly helpers
(`prepare_loss`, `LossSetup`, `run_ensemble`) are internal and no longer
exported. Advanced configured solver and SciML interfaces retain their distinct
capabilities.

## Removed positional routines

The positional inference, ensemble and plotting routines were deleted. Their
replacements are:

| Removed | Replacement |
| --- | --- |
| `PE_Routine`, `PE_Routine_Optimisation`, `MH_minimizer` | `solve(EstimationProblem(model, experiments; bounds), alg)`; the minimiser is `result.parameters` |
| `batchLF_procSO`, `batchLF_procMO` | `loss(estimation_problem, values)` and `loss_terms(estimation_problem, values)` |
| `MCMC_Routine`, positional `nuts_model(experiments, prior, nucl, ...)` | `sample(EstimationProblem(model, experiments; priors), NUTS(), MCMCThreads(), n_samples, n_chains)` |
| `run_abc`, `ABCDE_Routine`, `ABCDE_Turner_Routine` | `sample(EstimationProblem(model, experiments; priors, loss), ABCDE(), n_particles; target)`, or `ABCDETurner()` |
| `kinetic_parameter_symbols` | named paths in `result.samples.names` |
| positional `run_ensemble(distribution or matrix, measurements, nucl, ...)`, `run_ensemble_fixed` | `predict(result)`, `predict(result, runs)` or `predict(model, runs, samples; solver)` |
| `EnsembleMoMSolution`, `EnsembleFVSolution` | `PredictionResult` holding `PredictionEnsemble`s; summarise with `prediction_summary` |
| `distribution_to_matrix`, `prior_to_matrix`, `create_product_prior` | `parameter_samples(names, distribution)` with `product_distribution([...])` |
| `chains_to_matrix` (export) | `result.samples`; the chain stays in `result.original` |
| `plot_measurements_vs_ensemble`, `plot_ps_measurements_vs_ensemble`, `plot_measurements_vs_simulation`, `plot_ps_measurements_vs_simulation`, `ChainMeasurementPlots`, `ABCplot` | `plot_predictions(predictions, experiments)` |
| `ChainPairPlots`, DataFrame `plot_posterior_pairplot` methods | `plot_posterior_pairplot(result)` or `plot_posterior_pairplot(samples; prior, reference)` |
| `CriSTool.forwardsensitivity(problem, saveat)` (SciMLSensitivity `ODEForwardSensitivityProblem`, MoM and FiniteVol batch only) | `ForwardDiff.jacobian(θ -> solve(remake(problem; p = θ), solver; saveat).concentration, θ)`, which covers every solver and operation; see [Sensitivity analysis](sensitivity.md) |
| `CRISTOOL_PALETTE`, terminal start/end panels, `outputdir` persistence | removed; plotting functions return a `Makie.Figure`; save it with `save(path, figure)` |
| `ChainStatsPlots(chain; burnin, title, show_title, saveplot, savestring, savedir, showplot)` | `plot_chain_diagnostics(chain; burnin, title)`; an empty `title` draws none |
| `savename`, `savedir`, `showplot` keywords of `plot_predictions` and `plot_posterior_pairplot` | removed; the figure is returned, never saved or displayed: `save(path, figure)`, `display(figure)` |

## Run conditions, law binding and study settings

A second cleanup moved run conditions out of problems and experiments and
moved study settings out of `fit` keywords. The *After* column shows the current
estimation API (see *SciML-shaped estimation* below).

| Before | After |
| --- | --- |
| `CrystallisationModel(system = s, nucleation = ..., growth = ...)` | `CrystallisationModel(s; nucleation = ..., growth = ...)` |
| `KineticModel(nucl_CNT(); parameters = (ln_nucleation_prefactor = 38.0, surface_energy = 6e-4))` | `CNTNucleation(ln_nucleation_prefactor = 38.0, surface_energy = 6e-4)` |
| `CrystallisationProblem(model; initial_conditions = (concentration = 18.0,), temperature = ConstantTemperature(293.15), initial_crystals = seed, operation = op, solver)` | `CrystallisationProblem(model, RunConditions(temperature = 293.15, concentration = 18.0, crystals = seed, operation = op), tspan)`; the solver goes to `solve` |
| `simulate(problem; saveat)` | `solve(problem, solver; saveat)` |
| `CrystallisationExperiment(...; temperature, initial_from = (concentration = :concentration,), seed_shape, operation, relaxation_initial)` | `CrystallisationExperiment(; observables, exp_id, conditions = RunConditions(...), metadata)` |
| `initial_from = (crystals = (mass_concentration = :seed_mass, d43 = :d43),)` with `seed_shape = (family = :lognormal, geometric_std = 1.2)` | `crystals = LogNormalInitialCrystals(mass_concentration = FromObservation(:seed_mass), d43 = FromObservation(:d43), geometric_std = 1.2)` |
| `relaxation_initial = (...)` for steady fits | numeric values in the experiment's `RunConditions` |
| `load_measurements(path; initial_from, seed_shape, operation, relaxation_initial)` | `load_measurements(path; conditions = (crystals = ..., operation = ...))` |
| `expt.temperature`, `expt.initial_crystals` | `expt.conditions.temperature`, `expt.conditions.crystals` |
| `fit(prepared; algorithm = DE(...), adtype, searchoptions)` | `solve(EstimationProblem(model, experiments; bounds), DE(...))`; an Optimization.jl optimiser takes `adtype` and its options at `solve` |
| `fit(prepared; sampler = NUTS(), n_samples, n_chains)` | `sample(EstimationProblem(model, experiments; priors), NUTS(), MCMCThreads(), n_samples, n_chains)`; requires `using Turing` (a weak dependency) |
| `fit(prepared; sampler, nparticles, generations, earlystop)` | `sample(problem, ABCDE(), n_particles; target, n_generations, stopping)` |
| `HPC = true` | `solve(problem, alg; parallel = EnsembleThreads())` or `sample(problem, sampler, n; parallel = EnsembleThreads())` |
| `fit(prepared; threaded = true)` | `solve(problem, alg; parallel = EnsembleThreads())`; the algorithm picks candidate or experiment threading |
| ABC target derived by a Wilks test from `confidenceinterval` | `sample(problem, ABCDE(), n_particles; target = ...)` takes an explicit finite number |
| `parameter_samples(posterior)` | `posterior.samples` |
| `predict(model, runs, samples)` with a default solver | `predict(result)` or `predict(result, runs)` reuse the fit's solver, mode and options; `predict(model, runs, samples; solver)` requires `solver` |
| `examples/model_helpers.jl` | removed; the tutorials use the package API directly |

Placeholders are resolved per experiment and the time-zero observations they
consume are not scored. Steady fits relax from explicit numeric conditions, so
their conditions must not contain placeholders.

## Simulation modes and prepared losses

| Before | After |
| --- | --- |
| `prepare_fit(...; mode = :steady, steady_options = SteadyStateOptions(...))` | `EstimationProblem(...; mode = SteadyMode(; relaxation_horizon, reltol, abstol, ...))` |
| `predict(model, runs, samples; solver, mode = :steady, steady_options)` | `predict(model, runs, samples; solver, mode = SteadyMode(...))` |
| `mode = :transient` | `mode = TransientMode()` (the default) |
| `loss(lf, problem, params, experiments)` on a template problem | `loss(EstimationProblem(model, experiments; bounds), values)` |
| `logMLE().string`, `logMLE().symbols`, `mae().string` | removed |
| `logMLE(weighting = [1.0, 1.0])` default | `weighting = (;)`: every observable weighs 1 |
| `ensemble.concentration` on a `PredictionEnsemble` | `observable_values(ensemble, :concentration)` |
| `prepare_fit(...; initial_time)` (always rejected) | not a keyword; runs start at time zero |

`PredictionEnsemble` is no longer an `AbstractSolution`. Observable weights are
resolved once when the loss is prepared and stored with the prepared setup.

## One solution type and method-based solvers

The four solver-specific result types were merged, and solver configuration
flags became values rather than symbols.

| Before | After |
| --- | --- |
| `CrystallisationMoMSolution`, `CrystallisationFVSolution`, `CrystallisationQMOMSolution`, `CrystallisationDQMOMSolution` | `CrystallisationSolution{Population}` with `population::MomentPopulation`, `MeshPopulation` or `QuadraturePopulation`; dispatch on `CrystallisationSolution{<:MeshPopulation}` |
| `solution.numberdensity`, `solution.voldensity`, `solution.d50q` | `solution.population.numberdensity` (etc.), or `state_vars(solution)` / `size_metrics(solution)` |
| `solution.moments`, `solution.nodes`, `solution.weights` | `solution.population.moments` / `.nodes` / `.weights`; MoM solutions now also carry `moments` |
| `solution.quadrature_nodes`, `solution.quadrature_weights`, `inversion_diagnostics`, `projection_diagnostics` | `solution.population.nodes`, `.weights`, `.diagnostics` |
| `qmom_quadrature(solution, i)`, `dqmom_quadrature(solution, i)` | `quadrature(solution, i)` |
| `getmomentsizes(problem, solution)` | `size_metrics(solution)` |
| `get_characteristic_size(solution)` | `solution.d43[end]` or `solution.population.d50q[end]` |
| `nmoments(::QMOM)` | `moment_order(solver)` |
| `steady.concentration`, `steady.d43`, `steady.time`, `steady.moments` | `steady.equilibrium.concentration` (etc.); `steady.solution` is the one-sample `CrystallisationSolution` |
| `timestepping_algorithm = :ssprk43` (`:auto`) | `timestepping_algorithm = SSPRK43()` (`nothing`) |
| `CriSTool.OrdinaryDiffEq.Euler()` and other algorithms through CriSTool's `OrdinaryDiffEq` dependency | load the algorithm's subpackage yourself (for example `using OrdinaryDiffEqLowOrderRK: Euler`, or `using OrdinaryDiffEq`); CriSTool depends only on `OrdinaryDiffEqTsit5` and `OrdinaryDiffEqSSPRK` |
| `tolerance_mode = :auto` (`:scalar`) | `auto_abstol = true` (`false`) |
| `QMOM(inversion_algorithm = :wheeler)`, solver `string` fields | removed |
| `runsimulation(params, nucl, gr, agg, br, c0; ...)`, `runsimulation(params; nucl, gr, ..., initial_crystals)` | `solve(remake(problem; p = params), solver; saveat)` |
| `DistributionInitialCrystals(...; weighting = :number)`, `weighting = :volume` | `weighting = NumberWeighted()` (default), `weighting = VolumeWeighted()`; the `weighting` field holds the singleton |

Every seed description now passes through one resolution. Lognormal and
Gaussian seeds become a `DistributionInitialCrystals`, and mesh solvers
receive exact cell integrals of its density whichever entry point built the
state (model conditions, experiments, `initial_state_from_characteristics` or
feeds). Previously experiment seeds were point-sampled on the cell centres and
rescaled to the target mass.

## Kinetic laws: names, dissolution slot and parameter schema

Kinetic laws and losses now use CamelCase type names. There are no aliases;
replace each old name.

| Before | After |
| --- | --- |
| `nucl_CNT` | `CNTNucleation` |
| `nucl_CNTnoS` | `CNTNucleationNoSupersaturation` |
| `nucl_empirical` | `EmpiricalNucleation` |
| `nucl_empirical_energy` | `ArrheniusNucleation` |
| `nucl_secondary` | `SecondaryNucleation` |
| `nucl_prim_plus_second`, `nucl_CNT_plus_second` | `CombinedNucleation(primary, secondary)` for any two nucleation laws; parameters nest under `primary` and `secondary` |
| `growth_empirical` | `EmpiricalGrowth` |
| `growth_empirical_length` | `EmpiricalLengthGrowth` |
| `growth_energy`, `growth_energy_est` | `ArrheniusGrowth`, with `activation_energy` a parameter between `log10_growth_coefficient` and `growth_order` |
| `growth_BCF` | `BCFGrowth` |
| `growth_BpS` | `BirthSpreadGrowth` |
| `growth_dissolution` | `ArrheniusDissolution`, in the `dissolution` slot |
| `growth_dissolution_length` | `ArrheniusLengthDissolution`, in the `dissolution` slot |
| `growth_energy_dissolution` | `growth = ArrheniusGrowth(...)` with `activation_energy = 53e3`, plus `dissolution = ArrheniusDissolution(...)` |
| `nodissolution`, `nondissolution` | `NoDissolution` |
| `noaggregation` | `NoAggregation` |
| `aggr_scalar` | `ConstantAggregation` |
| `aggr_linear` | `SizeSumAggregation` |
| `aggr_linearvol` | `VolumeSumAggregation` |
| `aggr_avg` | `AverageAggregation` |
| `nobreakage` | `NoBreakage` |
| `breakage_empirical` | `EmpiricalBreakage` |
| `breakage_uniform` | `UniformBreakage` |
| `logMLE` | `GaussianNLL` |
| `mae` | `MeanAbsoluteError` |
| `AbstractFPScalarGrowthFunction`, `AbstractFPLengthGrowthFunction` | `AbstractScalarGrowthFunction`, `AbstractLengthGrowthFunction` |
| `AbstractFPScalarDissolutionFunction`, `AbstractFPLengthDissolutionFunction` | `AbstractScalarDissolutionFunction`, `AbstractLengthDissolutionFunction` |
| `AbstractFPNucleationFunction`, `AbstractFPGrowthFunction` | `AbstractNucleationFunction`, `AbstractGrowthFunction` |

Other changes to kinetic laws:

| Before | After |
| --- | --- |
| A dissolution law in the `growth` slot | Dissolution laws form their own family and go in the `dissolution` slot; `AbstractDissolutionFunction` is no longer a subtype of `AbstractGrowthFunction` |
| `nucl_CNT_fixed`, `nucl_empirical_fixed`, `growth_empirical_fixed` | give the ordinary law its values and leave its parameters out of the fit selection; switch nucleation off with `NoNucleation()` (the `CrystallisationModel` default) |
| `law.nparams`, `law.string`, `law.symbols` | `paramaxis(law)` is the only parameter declaration |
| custom laws without `paramaxis` (generic `θ1, θ2, ...` axis) | the default `paramaxis` names the law's fields |
| `paramaxis(nucl, gr, agg, br)` | `paramaxis(nucl, gr, diss, agg, br)` |
| `ConstantSaturation`, `PolynomialSaturation`, `CallableSaturation`, `AbstractSaturationModel`, `lysozyme_saturation` | the `*Solubility` names |
| `net_growthrate` | `net_growth_rate` |
| `AbstractExperiment`, `AbstractObservable`, `AbstractCrystallisationProblem`, `AbstractDDNucleationFunction`, `AbstractDDGrowthFunction`, `AbstractDDScalarGrowthFunction` | removed |

## Configured problems: one source per value

`CrystallisationProblem` now holds the `CrystallisationModel` and the run
conditions instead of copies of their fields, and its only public constructor is
`CrystallisationProblem(model, conditions, tspan, p; solvent_dynamics,
solid_mass_concentration_threshold)`; *SciML-shaped simulation* below lists the
latest changes.

| Before | After |
| --- | --- |
| `CrystallisationProblem(; kinetics_nucleationfunction, parameterset_nucleation, crystal_density, initial_concentration, ...)` | `CrystallisationProblem(model, RunConditions(...), tspan)`; give kinetic values in the `CrystallisationModel` laws |
| `problem.kinetics_growthfunction` (and the other four slots) | `problem.model.growth` |
| `problem.parameterset_growth` (and the other four slots) | `kinetic_parameter_vector(problem).gr`, or the fields of `problem.model.growth` |
| `problem.crystal_density`, `.volume_shape_factor`, `.molecular_volume`, `.saturation_model`, `.material_system` | `problem.model.system.crystal_density` (etc.); `problem.model.system` |
| `problem.initial_concentration` | `initial_concentration(problem)` (stored once in `problem.conditions`) |
| `problem.initial_state` (full state vector) | `initial_state_from_characteristics(problem, solver, seed)`; the seed in `problem.conditions` becomes a solver population at `solve` time |
| `problem.R_gas_constant`, `problem.boltzmann_constant` | module constants `CriSTool.CRISTOOL_GAS_CONSTANT`, `CriSTool.CRISTOOL_BOLTZMANN_CONSTANT` |
| `crystallisation_odeproblem(solver, problem, saveat)` solver method | `crystallisation_odeproblem(problem, solver)`; `problem.p` becomes the ODE parameter `p` |
| `system.offset` for an entry of `CrystallisationSystem(properties = (offset = ...,))` | `system.properties.offset` (`system_properties(context).offset` in callable laws) |
| `context.system` in callable laws (`KineticContext` field) | removed; `system_properties(context)` for extra properties, `context.problem.model.system` for the system |
| `CallableNucleation((values, context) -> 0.0; parameters = (;))` to switch nucleation off | `NoNucleation()`, the default `nucleation` of `CrystallisationModel`; built in and time invariant, so steady solves need no `autonomous = true` for it |
| Unknown `CrystallisationProblem` keywords copied onto the problem | `ArgumentError` naming the unsupported settings |

## SciML-shaped simulation

Simulation now follows the SciML problem/solve pattern. A
`CrystallisationProblem` no longer stores the solver; it gains a time span and
the kinetic values `p`, and the solver is the second argument of `solve`, as
the algorithm is for an `ODEProblem`. There are no deprecation shims.

| Before | After |
| --- | --- |
| `simulate(model, conditions; solver, saveat)` | `solve(CrystallisationProblem(model, conditions, tspan), solver; saveat)` |
| `CrystallisationProblem(model, conditions; solver)` | `CrystallisationProblem(model, conditions, tspan)`; pass the solver to `solve(problem, solver)` |
| `simulate(problem; saveat)` | `solve(problem, solver; saveat)`; `saveat` is a step or a vector of times inside `tspan` |
| `runsimulation(params, problem; save_idx)` | `solve(remake(problem; p = params), solver; saveat)` |
| `runsimulation(problem; save_idx)` | `solve(problem, solver; saveat)` |
| `algorithm = Tsit5()` on a direct simulation | `alg = Tsit5()` on `solve`, `EstimationProblem` and `predict` |
| `solution.time`, `ensemble.time` | `solution.t`, `ensemble.t` |
| `solution.success` | `solution.retcode` (`ReturnCode.T`) or `successful_retcode(solution)` |
| `observable_values(solution, :d43)` | also `solution[:d43]` (any named trajectory) |
| `solve_steadystate(problem; options, initial_guess, algorithm)` | `solve(CrystallisationSteadyStateProblem(problem; u0), solver; alg, relaxation_horizon, reltol, abstol, ...)` |
| `steady.success` | `steady.retcode` (`Success`, `MaxIters`, `Failure` or the ODE code) or `successful_retcode(steady)`; the ODE code is `steady.diagnostics.ode_retcode` |
| `steady.equilibrium.time` | `steady.equilibrium.t` |
| `crystallisation_odeproblem(problem, saveat, values)` | `crystallisation_odeproblem(remake(problem; p = values), solver)` |
| `crystallisation_solution(problem, ode_solution)` | `crystallisation_solution(problem, solver, ode_solution)` |
| `initial_state_from_characteristics(problem, seed)` | `initial_state_from_characteristics(problem, solver, seed)` |
| `seed_domain_diagnostics(problem, seed)` | `seed_domain_diagnostics(solver, seed)` |
| `problem.solver`, `problem.initial_population`, `problem.temp_profile` | the solver is a `solve` argument; `problem.conditions` holds temperature, solvent values, seed and operation |
| `rate(law, values, prob::CrystallisationProblem, state, t)` in custom laws | leave `prob` untyped: laws receive the internal solve-time problem, read with `supersaturation(prob, state, t)`, `solvent_state(prob, state)` and `prob.model` |
| `CrystallisationProblem(...)` throwing on a seed outside the mesh or an unsupported solver/kinetics combination | the same `ArgumentError` from `solve` |

## SciML-shaped estimation

Estimation follows the same problem/solve pattern as simulation. An
`EstimationProblem` replaces the study specifications and `prepare_fit`; it
prepares the solve templates once at construction and subtypes
`SciMLBase.AbstractSciMLProblem`. `solve(problem, alg)` replaces `fit` and
dispatches on the algorithm. There are no deprecation shims.

| Before | After |
| --- | --- |
| `prepare_fit(model, experiments, OptimisationSpec(; bounds, algorithm = DE(...)))` then `fit(prepared)` | `solve(EstimationProblem(model, experiments; bounds), DE(...))` |
| `OptimisationSpec(; bounds, algorithm = LBFGS(), adtype, searchoptions = (maxiters = 50,))` | `solve(EstimationProblem(model, experiments; bounds), LBFGS(); adtype, maxiters = 50)` |
| `BayesianSpec(; priors, sampler = NUTS(), n_samples, n_chains)` | `sample(rng, EstimationProblem(model, experiments; priors), NUTS(), MCMCThreads(), n_samples, n_chains; progress)`; the `rng` of `fit(prepared; rng, progress)` is the first argument |
| `BayesianSpec(; sampler = nothing)` | pass the sampler explicitly: `sample(problem, NUTS(), n_samples)` |
| `ABCSpec(; priors, target, sampler = ABCDESampler(), n_particles, n_generations, early_stop)` | `sample(EstimationProblem(model, experiments; priors, loss = MeanAbsoluteError()), ABCDE(), n_particles; target, n_generations, stopping)` |
| `early_stop = true` / `false` | `stopping = StopAtTarget()` / `AllGenerations()` |
| `ABCDETurner(kernel = :gaussian)`, `:laplace`, `:none` | `ABCDETurner(kernel = GaussianABCKernel())`, `LaplaceABCKernel()`, `FlatABCKernel()` |
| `ABCSpec`'s default `loss = MeanAbsoluteError()` | every `EstimationProblem` defaults to `loss = GaussianNLL()`; pass `loss = MeanAbsoluteError()` for an error discrepancy |
| `ABCDESampler(α)`, `ABCDETurnerSampler(...)` | `ABCDE(; α)`, `ABCDETurner(...)` |
| `prepare_fit(...; solver, mode, problem_options, observable_order, observable_projections, algorithm, solve_options, callback_factory)` | the same `EstimationProblem` keywords, except that the ODE algorithm is `alg` and the entries of `solve_options` are plain keywords |
| `prepare_fit(...; parallel = EnsembleThreads())`, `fit(prepared; parallel)` | `solve(problem, alg; parallel = EnsembleThreads())` |
| `loss(prepared, values)`, `loss_terms(prepared, values)` | `loss(problem, values)`, `loss_terms(problem, values)` |
| `nuts_model(prepared)` | `nuts_model(problem)` |
| rebuilding a preparation with another loss or solver | `remake(problem; loss, solver, ...)` |
| `result.preparation`, `result.preparation.specification` | `result.estimation_problem`; the algorithm is `result.alg` |
| `predict(model, runs, samples; solver, algorithm)` | `predict(model, runs, samples; solver, alg)` |
| `CriSTool.PreparedFit` | `EstimationProblem` |

A prior-only problem cannot be optimised and a bounds-only problem cannot be
sampled; give both, with the same names in the same order, to do both with one
problem. Validation that belonged to a sampler specification (a likelihood loss
for posterior sampling, positive counts, a finite ABC target) now happens when
`solve` is called, before any sampling.

## Version 1 API

Version 1 makes the remaining interfaces follow Julia and SciML conventions.
The numerical methods are unchanged. Mesh solves now take a fixed first step
(see the table), so their results can differ within the solver tolerances.
There are no deprecation shims.

| Before | After |
| --- | --- |
| `KineticModel(law; parameters = (...))`, a law bound to a `NamedTuple` | the law holds its values as fields: `EmpiricalGrowth(growth_coefficient = 1e-9, growth_order = 2.0)`, like a `Distributions.jl` distribution; `KineticModel` is removed |
| `CNTNucleation()`, the unbound law | every parameter keyword is required (`UndefKeywordError` otherwise); a positional call `CNTNucleation(38.0, 6e-4)` takes the fields in order |
| `model.growth.law` | `model.growth` |
| `model.growth.parameters.growth_order` | `model.growth.growth_order`; a callable law keeps `model.growth.parameters` |
| `EmpiricalLengthGrowth(Lref = 2e-6)`, configuration without values | `EmpiricalLengthGrowth(growth_coefficient = ..., ..., Lref = 2e-6)`; configuration fields keep their defaults and stay out of `paramaxis` |
| a custom law `struct MyGrowth <: AbstractScalarGrowthFunction end` plus `paramaxis(::MyGrowth)` and `KineticModel(MyGrowth(); parameters)` | `Base.@kwdef struct MyGrowth{T <: Real} <: AbstractScalarGrowthFunction` with one field per parameter; the default `paramaxis` names the fields |
| `solve(problem, NUTS(); n_samples = 500)` | `sample(problem, NUTS(), 500)`, the `Turing.sample` argument order |
| `solve(problem, NUTS(); n_samples, n_chains = 4, parallel = EnsembleThreads())` | `sample(problem, NUTS(), MCMCThreads(), n_samples, 4)`; `parallel` now only threads the experiments of each chain |
| `solve(problem, NUTS(); rng = MersenneTwister(1))` | `sample(MersenneTwister(1), problem, NUTS(), n)` |
| `solve(problem, ABCDE(); target, n_particles = 128)` | `sample(problem, ABCDE(), 128; target)`; an optional first `rng` argument now makes ABC draws reproducible |
| `solve(problem, sampler)` | an `ArgumentError`: `solve` runs optimisers only |
| `result.backend_result` | `result.original` |
| `sum(values(fit.objectives))` | `fit.objective` |
| selected values as a vector: `last.(…leaves of fit.parameters)` | `fit.u` |
| no status on fits and posteriors | `fit.retcode`, `posterior.retcode` and `successful_retcode(result)`; an ABC run whose generations end before every particle reaches `target` is `ReturnCode.MaxIters`, and a fit whose optimum failed to simulate is `ReturnCode.Failure`, whatever the optimiser reports |
| `posterior.objective`, `posterior.u` | not defined: a posterior is a set of draws, held in `posterior.samples` |
| `using CriSTool, Metaheuristics` | still works, but `sample` is then ambiguous: write `using Metaheuristics: DE, Options` (or `using CriSTool: sample`) |
| `CrystallisationSteadyStateProblem(problem; options = SteadyStateOptions(relaxation_horizon = 400.0, autonomous = true))` | `CrystallisationSteadyStateProblem(problem; autonomous = true)`, then `solve(steady_problem, solver; relaxation_horizon = 400.0)`; `SteadyStateOptions` is removed |
| `SteadyStateOptions(residual_reltol, residual_abstol)` | `solve(steady_problem, solver; reltol, abstol)`: steady residual tolerances, as in SciML's `DynamicSS` |
| `SteadyMode(SteadyStateOptions(...))` | `SteadyMode(; autonomous, relaxation_horizon, reltol, abstol, ...)` |
| `merge(conditions; concentration = 20.0)` | `remake(conditions; concentration = 20.0)` |
| no dense output; `sol(t)` undefined | `solve(problem, solver; dense = true)`, then `sol(t)` (one-point solution) or `sol(t, :d43)`; without `dense = true`, `sol(t)` is an `ArgumentError` |
| `FiniteVol` and `WENO` start from OrdinaryDiffEq's estimated first step, which falls back to `1e-6` s with a `dt_epsilon` warning on sharp or empty meshes | they always start from `dt = 1e-6` s; the keyword `dt` overrides it |
| a DQMOM node dissolving to `minimum_size` throws a `DomainError` | the solve stops at the crossing with `ReturnCode.Failure` and a one-time warning, keeping the trajectory up to it |
| `ensemble.diagnostics[i]` as a `NamedTuple` | an `EnsembleSampleDiagnostics` with the same fields (`success`, `retcode`, `ode_stats`, `initial_conditions`, `convergence`, `reason`); `reason` is now the failure message as text |
| `rule.diagnostics.status == :deflated` (also `:ok`, `:empty`) | `rule.diagnostics.status == QuadratureStatus.Deflated` (`QuadratureStatus.OK`, `.Empty`), a scoped enum like `ReturnCode` |

### Integrator keywords

`solve_options` is removed from `solve`, `EstimationProblem`, `remake` and
`predict`. Its entries are now plain keywords, as in OrdinaryDiffEq. Passing it is
an `ArgumentError`. Default results are unchanged.

| Before | After |
| --- | --- |
| `solve(problem, solver; solve_options = (; reltol = 1e-9, dtmax = 10.0))` | `solve(problem, solver; reltol = 1e-9, dtmax = 10.0)` |
| `EstimationProblem(...; solve_options = (; maxiters = 10_000))`, and the same in `predict` | `EstimationProblem(...; maxiters = 10_000)` |
| `remake(estimation; solve_options = (; reltol = 1e-9))` replaced all options | `remake(estimation; reltol = 1e-9)` replaces that one and keeps the others |
| `solve(steady_problem, solver; solve_options = (; reltol, abstol))` | set the integrator tolerances on the solver, `MoM(; reltol, abstol)`; the keywords `reltol` and `abstol` of a steady `solve` remain the residual tolerances. The integrator's `reltol` is never looser than the residual tolerances need |
| `callback_factory = odeproblem -> callback` for a callback without its own state | `callback = callback`; `callback_factory` remains for a fresh callback per solve |
| a loop or `Threads.@threads` over `solve(remake(problem; ...), solver)` | `solve(EnsembleProblem(problem; prob_func), solver, EnsembleThreads(); trajectories)` |

### Rates near equilibrium

The built-in rate laws now act much closer to `S = 1`. Runs that reach
equilibrium end at the solubility instead of 0.1 % away from it, and their
ForwardDiff gradients no longer keep the sensitivities of the moment the rates
switched off. Runs that stay further than 0.1 % from equilibrium are unchanged.

| Before | After |
| --- | --- |
| growth and nucleation act for `S > 1.001`, dissolution for `S < 0.999` | `S > 1 + 1e-6` and `S < 1 - 1e-6` |
| a custom law copied from the guide with `S > 1.001 ? ... : 0.0` | change it to `S > 1 + 1e-6 ? ... : 0.0` for the same behaviour as the built-in laws |

### Time-step limit on `FiniteVol` and `WENO`

Both mesh solvers now have a `cfl` option, by default 0.5. `FiniteVol` had no
limit before, which could make its gradients badly wrong; `WENO` had a fixed limit
of 0.9. Results shift slightly: `d43` changed by up to 5e-6 (relative) in our
comparisons. Solves with weak breakage need about 1.1 to 2.3 times more
right-hand-side evaluations, those with length-dependent growth up to about 1.7
times more, and most others are unchanged.

| Before | After |
| --- | --- |
| `FiniteVol()`, no limit | `FiniteVol(cfl = Inf)`, or `callback = CallbackSet()` for one call; do not use gradients of such a solve |
| `WENO()`, fixed limit 0.9 | `WENO(cfl = 0.9)` |
| `callback = CallbackSet()`, the same as no callback | turns the time-step limit off; leave `callback` out, or pass `nothing`, to keep it |
