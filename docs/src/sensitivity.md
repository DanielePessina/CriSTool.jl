# Sensitivity analysis

Sensitivity analysis evaluates how changes in kinetic parameters affect a
chosen simulation output. The package supplies the forward model through
`solve(remake(problem; p = parameters), solver)`, which replaces the problem's
kinetic values with a flat vector and accepts dual numbers for automatic
differentiation; the sampling and sensitivity estimators come from
GlobalSensitivity.jl and QuasiMonteCarlo.jl.

Local (forward) sensitivities are ForwardDiff derivatives of the same map;
see [Local sensitivities](#Local-sensitivities).

[Tutorial 3 — Sensitivity Analysis](https://github.com/DanielePessina/CriSTool.jl/blob/main/examples/Tutorial%203%20Sensitivity%20Analysis.jl)
is the full runnable example. It uses the terminal concentration as its
scalar output and computes Sobol and DGSM measures over parameter bounds.

## Build a parameter-to-output map

Configure the problem once from a model and run conditions. The parameter
vector replaces its kinetic blocks in the composite `paramaxis(problem)` order
`[nucleation; growth; dissolution; aggregation; breakage]`; here only
nucleation and growth carry parameters. A sensitivity tool can then call the
forward map with each sampled parameter vector.

```julia
using CriSTool
using GlobalSensitivity
using QuasiMonteCarlo
using Distributions

baseline_model = CrystallisationModel(LysozymeSystem();
    nucleation = CNTNucleation(ln_nucleation_prefactor = 38.0, surface_energy = 0.0007),
    growth = EmpiricalGrowth(growth_coefficient = 1e-9 / 60, growth_order = 3.0))
save_grid = 0.0:360.0:21600.0
problem = CrystallisationProblem(baseline_model,
    RunConditions(temperature = 293.15, concentration = 18.0), (0.0, last(save_grid)))

simulate_terminal_concentration = function (parameters)
    solution = solve(remake(problem; p = parameters), MoM(); saveat = save_grid)
    return solution.concentration[end]
end
```

## Local sensitivities

Differentiate
`solve(remake(problem; p = parameters), solver)` with ForwardDiff to get, for
example, the sensitivity of the concentration at every save time to every
kinetic parameter. This works for every solver, operation and kinetic law that
`solve` supports:

```julia
import ForwardDiff

save_times = [0.0, 3600.0, 7200.0, 10800.0]
concentration_of(parameters) =
    solve(remake(problem; p = parameters), MoM(); saveat = save_times).concentration
# Row i, column j is dC(save_times[i]) / d parameters[j].
local_sensitivities = ForwardDiff.jacobian(concentration_of,
    collect(kinetic_parameter_vector(problem)))
```

Steady MSMPR solves are differentiated the same way, at about the cost of one
solve; see [Gradients of steady solves](operations.md#Gradients-of-steady-solves).

## Sobol indices

Generate two quasi-random design matrices over the bounds and pass them to
GlobalSensitivity's `gsa` function:

```julia
baseline = [38.0, 0.0007, 1e-9 / 60, 3.0]
lower = 0.5 .* baseline
upper = 1.5 .* baseline
A, B = QuasiMonteCarlo.generate_design_matrices(
    256, lower, upper, SobolSample())

sobol = gsa(
    simulate_terminal_concentration,
    Sobol(order = [0, 1, 2], nboot = 32, conf_level = 0.95),
    A,
    B;
    Ei_estimator = :Sobol2007,
)

sobol.S1  # first-order indices
sobol.ST  # total-order indices
```

`S1` measures the first-order contribution of a parameter. `ST` includes its
interactions with the other sampled parameters. Increase the design size and
bootstrap count when the reported indices need tighter numerical precision.

## DGSM indices

DGSM uses a prior for each parameter instead of the two-design-matrix Sobol
interface:

```julia
priors = [Uniform(lower[i], upper[i]) for i in eachindex(lower)]
dgsm = gsa(simulate_terminal_concentration, DGSM(), priors; samples = 256)
```

The complete sampling settings and reproducible seed are kept in Tutorial 3.
