# CriSTool

Build a material system and kinetic model once, then reuse it for simulation,
parameter estimation and uncertainty propagation. CriSTool supports batch,
MSMPR and fed-batch population balances with five solver families.

```julia
using CriSTool

crystal_model = CrystallisationModel(LysozymeSystem();
    nucleation = CNTNucleation(ln_nucleation_prefactor = 38.0, surface_energy = 0.0006),
    growth = EmpiricalGrowth(growth_coefficient = 1e-9 / 60, growth_order = 3.0))

batch_run = RunConditions(temperature = 293.15, concentration = 18.0)
problem = CrystallisationProblem(crystal_model, batch_run, (0.0, 28_800.0))
trajectory = solve(problem, MoM(); saveat = 3600.0)
successful_retcode(trajectory)
trajectory[:concentration][end]
trajectory[:d43][end]
```

Each law holds its parameter values as fields, e.g.
`CNTNucleation(ln_nucleation_prefactor = 38.0, surface_energy = 6e-4)`. `RunConditions` hold everything else about a run:
temperature, initial concentration, an optional seed and the reactor operation.
The problem holds no solver; pass one to `solve`, as with an `ODEProblem`.
`solve(remake(problem; p = values), solver)` is the differentiable interface for
automatic differentiation and sensitivity work.

Start with [Model workflow](model-workflow.md) and [Running simulations](simulation.md).
Then follow [Measurements](measurements.md), [Parameter estimation](parameter-estimation.md)
and [Uncertainty](uq-ensembles.md). [Migration](migration.md) explains the breaking
changes. [Solvers](solvers.md) lists capabilities and restrictions;
[Reactor operations](operations.md) covers flow and steady-state contracts.

[Custom kinetics](kinetics.md), [Bringing your own system](bring-your-own-system.md),
[Temperature profiles](temperature-profiles.md), [Solubility](saturation-models.md)
and [Sensitivity](sensitivity.md) cover advanced extensions.

Instantiate from a checkout with `julia --project=. -e 'using Pkg; Pkg.instantiate()'`.
Runnable [tutorials](tutorials.md) use the `examples` environment.
See the [API reference](api.md) for exported interfaces.

## Licence

CriSTool is free for noncommercial use under the
[PolyForm Noncommercial License 1.0.0](https://github.com/DanielePessina/CriSTool.jl/blob/main/LICENSE).
Commercial use needs a separate licence. To arrange one, contact any of:

- Maria M. Papathanasiou: [maria.papathanasiou11@imperial.ac.uk](mailto:maria.papathanasiou11@imperial.ac.uk)
- Jerry Y. Y. Heng: [jerry.heng@imperial.ac.uk](mailto:jerry.heng@imperial.ac.uk)
- Daniele Pessina: [danielepessina99@gmail.com](mailto:danielepessina99@gmail.com)
