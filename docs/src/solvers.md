# Solvers

CriSTool provides five solvers for the population balance equation:

- `MoM()` (Method of Moments): fast, returns moments only.
- `QMOM(nquadrature=...)`: evolves raw moments and reconstructs a Gaussian
  quadrature for moment-source closures.
- `DQMOM(nquadrature=...)`: evolves seeded quadrature weights and nodes directly
  while enforcing the first `2N` moment equations.
- `FiniteVol(meshsize=..., lmax=...)`: full PSD, moderate cost.
- `WENO(meshsize=..., lmax=...)`: higher-order finite volume, more accurate for sharp fronts.

The full runnable examples are [Tutorial 6](https://github.com/DanielePessina/CriSTool.jl/blob/main/examples/Tutorial%206%20Dissolution.jl)
for signed dissolution across the three solver families and
[Tutorial 7](https://github.com/DanielePessina/CriSTool.jl/blob/main/examples/Tutorial%207%20QMOM.jl) for moment inversion and
quadrature output.

## Outputs by solver

Every solver returns a `CrystallisationSolution` from
`solve(problem, solver; saveat)`. The shared fields are `t`, `concentration`,
`solvent_state`, `reactor_state`, the moment-derived sizes `d10`, `d32`, `d43`,
`moment2`, `final_state`, `ode_stats` and `retcode` (check it with
`successful_retcode(solution)`). `solution[:name]` reads any named trajectory
without depending on the solver. The solver-specific data live in
`solution.population`:

- **MoM**: `MomentPopulation` with the raw `moments` (`µ0..µ_nmoments`).
- **QMOM**: `QuadraturePopulation` with the raw `moments`, the reconstructed
  quadrature `nodes`/`weights` and the inversion diagnostics. A three-node
  QMOM evolves `M₀:M₅`.
- **DQMOM**: `QuadraturePopulation` with the physical quadrature
  `weights`/`nodes`, the corresponding raw `moments` and projection
  diagnostics. A three-node DQMOM evolves six direct population variables and
  represents `M₀:M₅`.
- **FiniteVol/WENO**: `MeshPopulation` with `numberdensity`, `voldensity`
  and the volume-density quantiles `d10q`, `d50q`, `d90q`.

`state_vars(solution)` and `size_metrics(solution)` return the same data as
named tuples, independently of the solver; `quadrature(solution, index)`
returns one saved QMOM or DQMOM rule.

## Mesh storage

For `FiniteVol` and `WENO`, the mesh data (`cell_face`, `cell_centre`,
`cell_dL`, `meshsize`, `lmin`, and `lmax`) is stored on the solver. The
length-dependent dissolution rate accepts an explicit mesh argument when it
is evaluated outside the solver; use the solver-owned scratch buffer with
`growthrate!` in custom discretised code.

With the default solvent dynamics, mesh solvers take dissolved solute from
the exact change of the cell-centre third moment `µ3 = Σᵢ cᵢ³ nᵢ ΔL` that
their face fluxes `F` produce, plus the crystal volume crossing `lmin` and
`lmax` at face size:

```math
\frac{dC}{dt} = -\rho k_v \Big[\sum_i c_i^3 (F_i - F_{i+1})
  + F_{N+1} L_{\max}^3 - F_1 L_{\min}^3\Big].
```

`C + ρ kv µ3` therefore changes only through operation flows and the reported
size-boundary flows, to round-off, for nucleation, growth and dissolution
through `lmin`. Mesh error shows up in the population, which is spread by
numerical diffusion and so holds slightly more `µ3` than the exact one; the
solute pays for that extra mass, so `concentration` carries the same
first-order error and converges as the mesh is refined. A custom
`solvent_dynamics` callable receives growth rates, not fluxes. If it calls
`default_solvent_dynamics` on a mesh state, that call uses the cell-centre
quadrature of `3∫G L² n dL`, which is first-order consistent but not exactly
conservative.

## Time-step limit on the mesh solvers

`FiniteVol` and `WENO` limit each time step so that crystals cross at most half a
cell in one step. The option is `cfl`, the largest allowed CFL number
`|G| Δt / ΔL`, where `G` is the growth or dissolution rate at the start of the
step (the fastest one, if it depends on size) and `ΔL` is the cell width. The
default is 0.5. It applies to plain solves and gradients alike, so both take the
same steps.

```julia
FiniteVol(meshsize = 200)              # cfl = 0.5
FiniteVol(meshsize = 200, cfl = 0.25)  # smaller steps
FiniteVol(meshsize = 200, cfl = Inf)   # no limit
```

**Raise or remove the limit only when you do not need gradients.** Above a CFL
number of about 0.8, ForwardDiff gradients can be wrong by many orders of
magnitude while the simulated concentrations and sizes still look right. The
tolerances do not catch this, because they control the error of the values only.
In one of our tests with weak breakage and no limit, the final `d43` was accurate
to 2e-5 and its gradient was wrong by a factor of about 1e8. Gradient-based fits and NUTS
use these gradients.

The defaults are a starting point. Check that `reltol`, `abstol` and `cfl` are
tight enough for your problem, particularly with aggregation and breakage:
tighten each one (for example `reltol = 1e-6` and `cfl = 0.25`) and see whether
the results you use, including gradients, change.

The limit is a default callback, added to any `callback` you pass to `solve`,
`EstimationProblem` or `predict`. An explicitly empty one,
`callback = CallbackSet()`, turns it off for that call. Only `callback` does this: whatever a
`callback_factory` returns is added to the limit. The callbacks that handle
complete dissolution always stay. A smaller `dtmax` that you pass is kept. A
callback of your own that sets the integrator's maximum step, such as
`StepsizeLimiter`, replaces the limit.

The limit is updated at the start and after every accepted step from the state
at that time. It does not bound the CFL number at intermediate stages, or in the
single step after a callback of yours raises the growth rate.

## QMOM, DQMOM, and signed rates

QMOM stores raw physical moments in the state and uses `coordinate_scale` only
while inverting those moments. The public quadrature values are crystal
lengths in metres and particle-number weights. Use `quadrature(solution, i)`
to reconstruct the active rule at saved time index `i`.

QMOM accepts scalar growth or dissolution kinetics and the supported
volume-additive aggregation and uniform-in-volume breakage closures. DQMOM
accepts the same validated scalar closures, plus a length-dependent growth
law. Both moment solvers reject `ArrheniusLengthDissolution`; use FiniteVol or
WENO for length-dependent dissolution.

Complete dissolution differs between the two. QMOM removes a quadrature node
when it dissolves down to `minimum_size` and releases its mass as solute. DQMOM
stores each node in its state and cannot remove one mid-solve, so it throws a
`DomainError` at the time a node reaches `minimum_size`. Partial dissolution
that keeps every node above the boundary runs normally; use QMOM, FiniteVol or
WENO when crystals may dissolve completely.

## DQMOM state and contract

DQMOM is a subtype of `AbstractMomentSolver`, but it does not evolve the raw
moment vector used by `MoM` and `QMOM`. Its public population block is

```text
[w₁, …, w_N, L₁, …, L_N, solvent_state…]
```

where `wᵢ` is a particle-number weight in `m⁻³` and `Lᵢ` is a physical crystal
length in metres. The initial weights must be strictly positive and the nodes
must be distinct and above `minimum_size`. DQMOM is seeded-only in this first
implementation: provide a seed through `RunConditions(crystals = ...)`.
An empty initial population is rejected instead of being activated by an
artificial epsilon seed.

For `N` nodes, the internal dimensionless state uses `qᵢ = wᵢ/W` and
`xᵢ = Lᵢ/Lscale`, and stores `(qᵢ, qᵢ xᵢ)`. The direct equations are the
standard DQMOM projection system

```math
\sum_i \left[(1-k)x_i^k\dot q_i
  + kx_i^{k-1}\frac{d}{dt}(q_i x_i)\right] = S_k,
\qquad k=0,\ldots,2N-1,
```

where `Sₖ` is the dimensionless source for the corresponding physical moment.
This is the direct analogue of the raw-moment source equations, not a second
moment inversion at every time step. `DQMOMProjectionDiagnostics` records node
separation, minimum weights, and the projection-matrix condition estimate.

The v1 lower-boundary policy is explicit: scalar dissolution is allowed while
all nodes remain above `minimum_size`, then the solve fails with a
`DomainError`. Node deletion and active-set changes are not silently applied.

### Example: seeded DQMOM

```julia
using CriSTool

growth_only_model = CrystallisationModel(
    LysozymeSystem(saturation_model = ConstantSolubility(10.0));
    growth = EmpiricalGrowth(growth_coefficient = 3e-9, growth_order = 1.2))

seeded_run = RunConditions(temperature = 293.15, concentration = 20.0,
    crystals = LogNormalInitialCrystals(
        mass_concentration = 0.25, d43 = 12e-6, geometric_std = 1.25))

seeded_problem = CrystallisationProblem(growth_only_model, seeded_run, (0.0, 14_400.0))
solution = solve(seeded_problem, DQMOM(nquadrature = 3); saveat = 3600.0)

solution.population.nodes[:, end]
solution.population.weights[:, end]
solution.d43[end]
```

## Example: QMOM

```julia
using CriSTool

crystal_model = CrystallisationModel(LysozymeSystem();
    nucleation = CNTNucleation(ln_nucleation_prefactor = 38.0, surface_energy = 0.0007),
    growth = EmpiricalGrowth(growth_coefficient = 1e-9 / 60, growth_order = 3.0))
batch_run = RunConditions(temperature = 293.15, concentration = 18.0)

batch_problem = CrystallisationProblem(crystal_model, batch_run, (0.0, 28_800.0))
solution = solve(batch_problem, QMOM(nquadrature = 3); saveat = 3600.0)

@show solution.population.moments[:, end]
@show quadrature(solution, length(solution.t)).nodes
@show solution.d43[end]
```

## Example: choosing solvers

The problem stays the same; only the solver passed to `solve` changes.

```julia
save_grid = 0.0:3600.0:28800.0

sol_mom  = solve(batch_problem, MoM(); saveat = save_grid)
sol_fv   = solve(batch_problem, FiniteVol(meshsize = 100, lmax = 50e-6); saveat = save_grid)
sol_weno = solve(batch_problem, WENO(meshsize = 100, lmax = 50e-6); saveat = save_grid)
```

## Overriding the time-stepper

Override the ODE time-stepping algorithm by setting the solver's
`timestepping_algorithm` field to an OrdinaryDiffEq algorithm instance, such
as `Tsit5()`, `SSPRK43()`, `Kvaerno5()` or `KenCarp4()`. The default
`nothing` selects the solver-specific algorithm. The per-call `alg` keyword of
`solve` takes precedence over both.

CriSTool depends only on the OrdinaryDiffEq subpackages that hold its defaults
(`OrdinaryDiffEqTsit5`, `OrdinaryDiffEqSSPRK`). To use another algorithm, add
the subpackage that defines it to your environment, for example
`OrdinaryDiffEqSDIRK` for `Kvaerno5` and `KenCarp4`, or the full
`OrdinaryDiffEq`, which re-exports them all.

```julia
using OrdinaryDiffEqSSPRK: SSPRK43

sol = solve(batch_problem,
    FiniteVol(meshsize = 200, lmax = 50e-6, timestepping_algorithm = SSPRK43());
    saveat = 3600.0)
# equivalently, per call:
sol = solve(batch_problem, FiniteVol(meshsize = 200, lmax = 50e-6); saveat = 3600.0,
    alg = SSPRK43())
```

## Slow solves with breakage

If a `FiniteVol` solve with breakage is slow, try `alg = ROCK4()`. Fast
breakage of large crystals forces the default algorithm to take many small
steps; `ROCK4` is designed for this kind of problem. Add
`OrdinaryDiffEqStabilizedRK` to your environment to use it, version 2.4 or
later; `ROCK4` in the older versions we tried was much slower here.

```julia
using CriSTool
using OrdinaryDiffEqStabilizedRK: ROCK4

breakage_model = CrystallisationModel(LysozymeSystem();
    growth = EmpiricalGrowth(growth_coefficient = 1e-9 / 60, growth_order = 3.0),
    breakage = UniformBreakage(ln_breakage_coefficient = log(1e-5), breakage_size_exponent = 1.0))
seeded_run = RunConditions(temperature = 293.15, concentration = 18.0,
    crystals = LogNormalInitialCrystals(
        mass_concentration = 0.25, d43 = 12e-6, geometric_std = 1.25))
breakage_problem = CrystallisationProblem(breakage_model, seeded_run, (0.0, 14_400.0))

solution = solve(breakage_problem, FiniteVol(meshsize = 200); saveat = 300.0, alg = ROCK4())
```

As one example, on one laptop this solve took about 13 ms with `ROCK4` and 75 ms
with the default, and its gradient about 80 ms and 620 ms. The gradient of `d43`
was accurate to 3e-6 with `ROCK4`. When breakage is weak, `ROCK4` makes little
difference or can be slower.

The [time-step limit](#Time-step-limit-on-the-mesh-solvers) stays on with
`ROCK4`. It costs nothing in this example, because breakage already keeps the
steps shorter. If your breakage is weak and you need only simulated values, not
gradients, you can turn it off:

```julia
using SciMLBase: CallbackSet

solution = solve(breakage_problem, FiniteVol(meshsize = 200); saveat = 300.0,
    alg = ROCK4(), callback = CallbackSet())
```

With breakage 10,000 times weaker (`log(1e-9)`), this took 2 ms instead of 3 ms.
The error of the `d43` gradient rose from 1e-5 to 3e-4 with `ROCK4`, and to a
factor of about 1e8 with the default algorithm.

`ROCK4` can also help with `WENO`, but it was slower than the default in some
of our cases, so compare the two on your own problem first.
