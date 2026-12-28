# Changelog

## 0.1.0 — unreleased

- CriSTool is now licensed under the PolyForm Noncommercial License 1.0.0
  instead of BSD-3-Clause. Commercial use needs a separate licence; see the
  README. Copies already received under an earlier licence keep that licence.

- Version 1 API (see the migration guide's *Version 1 API* table):
  - Kinetic laws hold their parameter values as fields, like Distributions.jl
    distributions: `EmpiricalGrowth(growth_coefficient = 1e-9, growth_order = 2.0)`
    or `EmpiricalGrowth(1e-9, 2.0)`. `KineticModel` is removed, and `model.growth.law`
    is now `model.growth`.
  - Samplers use `sample`: `sample([rng], problem, NUTS(), n)`,
    `sample([rng], problem, NUTS(), MCMCThreads(), n, n_chains)` and
    `sample([rng], problem, ABCDE(), n_particles; target)`. `solve(problem, sampler)`
    throws an `ArgumentError`. The `rng` now reaches the ABC sampler, so ABC draws
    are reproducible.
  - `FitResult` gains `u`, `objective` and `retcode`; `InferenceResult` gains
    `retcode`; both rename `backend_result` to `original` and support
    `successful_retcode`. A fit whose optimum scores the failed-simulation penalty
    is `ReturnCode.Failure`, whatever the optimiser reports. An ABC run that ends
    before every particle reaches `target` is `ReturnCode.MaxIters`.
  - Steady-state relaxation settings are keywords of
    `solve(CrystallisationSteadyStateProblem(problem; autonomous, u0), solver; ...)`
    and of `SteadyMode(; ...)`. `SteadyStateOptions` is removed.
  - `remake(conditions; ...)` replaces `merge(::RunConditions)`.
  - Opt-in dense output: `solve(...; dense = true)`, then `sol(t)` or `sol(t, :d43)`.
    The saved times are those of the same solve without `dense`.
  - A DQMOM node that dissolves to `minimum_size` stops the solve with
    `ReturnCode.Failure` and a one-time warning, instead of throwing a `DomainError`.
  - `run_ensemble` streams into preallocated rows, and its per-sample diagnostics
    are `CriSTool.EnsembleSampleDiagnostics`. `QMOMInversionDiagnostics.status` is a
    `QuadratureStatus` enum, not a `Symbol`.
  - `FiniteVol` and `WENO` start every solve from `dt = 1e-6` s, the step that
    OrdinaryDiffEq's initial-step fallback took on sharp or empty meshes. This
    removes the `dt_epsilon` warnings. Results can differ within the solver
    tolerances; the keyword `dt` overrides the first step.
  - Only forward-mode AD (`AutoForwardDiff`) is supported in v1.

- The solve interface takes plain SciML keywords:
  - `solve`, `EstimationProblem` and `predict` accept OrdinaryDiffEq keywords
    directly (`reltol`, `abstol`, `tstops`, `maxiters`, `dtmax`, ...). `solve_options`
    is removed; passing it is an `ArgumentError`. A misspelt keyword is an error.
    In a steady `solve`, `reltol` and `abstol` remain the residual tolerances.
  - `callback` takes any SciML callback or `CallbackSet` and runs after the
    package callbacks. `callback_factory` still builds a fresh callback per
    solve; when both are given, both run.
  - `EnsembleProblem(problem; prob_func, output_func, reduction)` works with
    `solve(ensemble, solver, EnsembleThreads(); trajectories, saveat, ...)`.
  - `solve(...; dense = true)` without `saveat` keeps both sides of a callback's jump.

- Growth and nucleation act for `S > 1 + 1e-6` and dissolution for `S < 1 - 1e-6`;
  the limits were 1.001 and 0.999. Runs that reach equilibrium now end at the
  solubility, with the matching gradients, and slow temperature cycles across
  `S = 1` need far fewer steps.

- `FiniteVol` and `WENO` have a `cfl` option that limits each time step to
  `cfl * cell_dL / max|G|`, by default 0.5. `FiniteVol` had no limit, and its
  gradients could be wrong by many orders of magnitude while the values stayed
  accurate; `WENO` had a fixed limit of 0.9. The limit is a default callback:
  `callback = CallbackSet()` or `cfl = Inf` removes it.

- Steady MSMPR gradients use the implicit function theorem: the tank relaxes on
  primal values and one linear solve at the steady state gives the derivatives,
  in direct solves and in `SteadyMode` estimation. A gradient now costs about one
  steady solve, 2 to 6 times less than before. `callback_factory` receives the
  primal ODE problem, and a failed dual solve carries primal values. Dual numbers
  in run conditions still differentiate the whole relaxation. Derivatives that
  the steady state does not determine are returned as `NaN` with a warning, and
  a tank that has washed out also warns. The method is in a package extension
  that loads with ForwardDiff.
- The default steady relaxation horizon is 250 residence times instead of 100, so
  slowly damped oscillations converge. Candidates that never settle take up to
  2.5 times longer; set `relaxation_horizon` to shorten them.

- Estimation follows the SciML problem/solve pattern: `EstimationProblem(model,
  experiments; bounds, priors, loss, solver, ...)` replaces `OptimisationSpec`,
  `BayesianSpec`, `ABCSpec` and `prepare_fit`, and `solve(problem, alg)` replaces
  `fit`, dispatching on Metaheuristics algorithms, Optimization.jl optimisers,
  Turing samplers (`NUTS()`) and `ABCDE()`/`ABCDETurner()` (renamed from
  `ABCDESampler`/`ABCDETurnerSampler`). `parallel` is a `solve` keyword, results
  record `alg` and `estimation_problem`, and the ODE algorithm keyword of
  `EstimationProblem` and `predict` is `alg`. See the migration guide.
- Opt-in `static` test group (`test_args = ["static"]`, also in `"all"`): asserts zero
  allocations per ODE right-hand-side call for Float64 and ForwardDiff dual state and
  parameters on every solver, plus JET optimisation analysis of those right-hand sides.
  CI runs it as its own job and adds a non-blocking `JET.report_package` job.
- REPL display: run conditions, seeds, solvers, operations and feeds, kinetic
  and crystallisation models, solutions (transient and steady), fits,
  inference results and predictions print a readable summary, with a compact
  one-line form inside containers. Sizes are shown in µm; stored values are
  unchanged.
- Opt-in multithreading across experiments: `prepare_fit`, `fit` and `predict`
  accept `parallel = EnsembleThreads()` (`EnsembleSerial()` and `EnsembleThreads()`
  are re-exported from SciMLBase). Loss values, ForwardDiff gradients, fits and
  predictions are bitwise identical to serial. Losses and fits default to
  `EnsembleSerial()`; `predict` keeps threading its (run, draw) pairs by default
  and now accepts `parallel = EnsembleSerial()` to opt out.

- Plotting moved to package extensions: `using CairoMakie` (or another Makie
  backend) enables `plot_predictions` and `plot_chain_diagnostics` (renamed
  from `ChainStatsPlots`); `PairPlots` additionally enables
  `plot_posterior_pairplot`. `using CriSTool` no longer loads Makie. Plotting
  functions return a `Makie.Figure` and never save or display it; the
  `savename`, `savedir`, `showplot`, `saveplot`, `savestring` and `show_title`
  keywords are removed. Save with Makie's `save(path, figure)`.
- `DistributionInitialCrystals(...; weighting)` takes the singletons
  `NumberWeighted()` (default) or `VolumeWeighted()` instead of `:number`/`:volume`.
- `KineticContext` no longer stores a `system` field; `system_properties(context)`
  returns the material system's additional `properties`.
- Makie conversion traits for solutions: `lines(solution)`, `lines(solution, :d43)`
  (any `observable_values` name) and `lines(solution, solver, time_index)` for
  mesh size distributions; `plot(solution)` draws concentration against time.
- Turing is a weak dependency: `fit` on a `BayesianSpec` needs `using Turing`
  (`CriSToolTuringExt`), and `BayesianSpec`'s default `sampler` is now `nothing`,
  meaning `Turing.NUTS()`. `using CriSTool` no longer loads Turing, and
  `predict` extends `StatsAPI.predict` (the function Turing exports), so
  `using CriSTool, Turing` has no name clash. The AIS-versus-
  DynamicPPL ambiguity guard moved into the extension.
- Depend on `OrdinaryDiffEqTsit5`, `OrdinaryDiffEqSSPRK` and `SciMLBase` instead
  of the full `OrdinaryDiffEq`. Other time steppers come from the user's own
  environment (for example `OrdinaryDiffEqSDIRK` or `OrdinaryDiffEq`).
- FlexiChains is a weak dependency; `CriSToolFlexiChainsExt` resolves the
  vendored AIS `bundle_samples` dispatch ambiguity when FlexiChains is loaded.
- Removed the unexported `forwardsensitivity` helper and the SciMLSensitivity
  dependency. Differentiate `runsimulation(parameters, problem)` with
  ForwardDiff for local sensitivities; it covers every solver and operation.
- Named material and kinetic models reused across simulation, selected-parameter
  optimisation, explicit-prior Bayesian/ABC inference and joint predictions.
- Callable scalar/node-dependent kinetics with supported named parameter and
  physical context interfaces; generic material properties fail when required
  values are missing instead of inheriting lysozyme values.
- Time-zero initial-observation mappings and explicit seed shapes, preserved by
  data loading, balancing and bootstrap. Likelihood scoring requires supplied
  positive variances; no default noise variance is invented.
- Distribution-based seed populations with number/volume conversion, checked
  improper moments and mesh mass-loss diagnostics without silent renormalisation.
- Fitted models returned without input mutation, named joint uncertainty draws,
  retained failed samples and explicit optional future-measurement noise.
- Positional inference/ensemble routines are no longer exported; see the named
  workflow and migration guides. Low-level numerical interfaces remain available.

- Dynamic batch, fixed-volume MSMPR, and variable-volume fed-batch population
  balances, with independent initial seeds and crystal-bearing or clear feeds.
- Explicit autonomous MSMPR steady solving by dynamic relaxation, checked with
  scaled full-state residuals, physical constraints, product flows and inventory
  balance diagnostics.
- Configured physical problems and prepared setups supported across simulation,
  parameter estimation, ABC, NUTS/MCMC and posterior prediction.
- Named observables and weights, pooled objectives across irregular experiment
  subsets, local observable projections and retained failed-sample diagnostics.
- Convenience preparation rejects late concentration samples used as initial
  conditions; projections cannot shadow built-in outputs or configured solvent
  fields from any experiment.
- Preserved initial populations, independent initial concentration, temperature
  profiles and reactor configuration during prepared simulation.
- Public conversion of package-generated SciML solutions into physical results.
- Corrected MoM population/solvent layout, finite-volume gradient signs and OSPRE
  reconstruction, and positive WENO smoothness indicators and boundary units.
- Consistent direct/prepared solver tolerances and solve-local callback ownership,
  including derivative-safe AutoAbstol and dimensional QMOM tolerances.
- WENO enforces a solve-local CFL step bound while preserving a caller's
  smaller timestep cap. Length-dependent rate calculations and mesh output
  construction avoid repeated work; unused WENO caches are removed.
- Prepared finite-volume and WENO losses validate the number of scalar kinetic
  parameters, including empty parameter blocks.
- FV/WENO boundary-flow diagnostics use the solved candidate's kinetic
  parameters, including when checking prepared steady-state mass balances.
- Default ensemble observables follow each prepared experiment's system;
  one-parameter ensembles also accept univariate distributions.
- Captured-data NUTS models avoid DynamicPPL's generated argument-conversion
  failure on Julia 1.12/1.13 while preserving conditioning and task-local setups.
- Steady reconstruction failures become failed candidates during inference.
  User kinetic errors during mesh boundary post-processing still propagate.
  Mesh steady results preserve and report machine-roundoff undershoots while
  rejecting larger negative populations.
- Direct and prepared steady workflows share one default relaxation
  budget; unsupported steady reactor configurations reject during preparation.
  Convergence saves the actual equilibrium after extinction events, and steady
  observables contain only that final sample even when callbacks save events.
- ABC thresholds selected for the discrepancy, with explicit targets for custom
  discrepancies; supplied optimizer configuration is preserved.
- New reactor guides, dynamic-versus-steady MSMPR and fed-batch tutorials, and
  independent conservation, reconstruction and gradient regression tests.

All dimensional numeric inputs use SI units. Julia compatibility remains
1.10–1.13. DQMOM requires a positive seeded population; unsupported combinations
report explicit errors. Reverse Enzyme differentiation, GPU solving, units
adapters and multidimensional/multivessel models remain outside this release.

This version has not been registered, tagged or published. Release gates and
the final tested commit must be accepted before publication.
- `Compat.jl` is a dependency; supported but non-exported names
  (`CRISTOOL_GAS_CONSTANT`, `CRISTOOL_BOLTZMANN_CONSTANT`,
  `AbstractDiscretisedSolver`, `KissABC`) are marked `public` on Julia 1.11 and
  later.
- Added `CONTRIBUTING.md` and a CompatHelper workflow. The Distributions
  compat range is now open-ended (`0.25.88`) instead of capped at `0.25.126`.
