# Breakage on the mesh solvers: default time stepper vs ROCK2 and ROCK4.
#
# Needs an environment with CriSTool, ForwardDiff, OrdinaryDiffEqTsit5,
# OrdinaryDiffEqStabilizedRK and OrdinaryDiffEqVerner. Run one group at a time:
#   julia --project=<env> benchmark/breakage_stepping.jl batch|mesh|aggregation|nucleation|length|dissolution|msmpr|fedbatch|check
#
# Every error is against a tight-tolerance solve on the same mesh, so it is the
# time-stepping error alone:
#   C, d43   largest relative error over the saved times
#   PSD      largest over the saved times of sum|n - n_ref| / sum|n_ref|
#   min n    most negative saved density over the largest density at that time
#   gradient |g - g_ref| / |g_ref| for g = d(final d43)/d(parameters), each entry
#            scaled by its parameter (by 1 for logarithmic parameters)
# Times are the fastest repeat after a compiling call.
using CriSTool, ForwardDiff, Printf, LinearAlgebra
using OrdinaryDiffEqTsit5: Tsit5
using OrdinaryDiffEqStabilizedRK: ROCK2, ROCK4
using OrdinaryDiffEqVerner: Vern7

const STEPPING_HORIZON = 14_400.0
const STEPPING_SAVE_TIMES = collect(0.0:300.0:STEPPING_HORIZON)
const STEPPING_REFERENCE = (alg = Tsit5(), reltol = 1e-9, maxiters = 10^8)
const STEPPING_TIME_LIMIT = 20.0   # wall-clock seconds for one solve before a method is reported as stuck
const STEPPING_METHODS = (("default", nothing), ("ROCK2", ROCK2()), ("ROCK4", ROCK4()))

const STEPPING_SEED = LogNormalInitialCrystals(mass_concentration = 0.25, d43 = 12e-6, geometric_std = 1.25)
const STEPPING_GROWTH = EmpiricalGrowth(growth_coefficient = 1e-9 / 60, growth_order = 3.0)
const STEPPING_LENGTH_GROWTH = EmpiricalLengthGrowth(growth_coefficient = 1e-9 / 60, growth_order = 3.0,
    size_dependence_coefficient = 1.0, size_dependence_exponent = 0.5)
const STEPPING_NUCLEATION = CNTNucleation(ln_nucleation_prefactor = 38.0, surface_energy = 0.0006)
const STEPPING_AGGREGATION = ConstantAggregation(log10_aggregation_coefficient = -14.0)
const STEPPING_DISSOLUTION_SYSTEM = CrystallisationSystem(saturation_model = ConstantSolubility(10.0),
    crystal_density = 1400.0, volume_shape_factor = π / 6)

# Frequency `rate * (L / 1 µm)^3`; the largest cell (50 µm) breaks 1.25e5 * rate times per second.
stepping_breakage(rate) = UniformBreakage(ln_breakage_coefficient = log(rate), breakage_size_exponent = 1.0)
stepping_conditions(; kwargs...) = RunConditions(; temperature = 293.15, concentration = 18.0,
    crystals = STEPPING_SEED, kwargs...)
stepping_problem(model, conditions = stepping_conditions()) =
    CrystallisationProblem(model, conditions, (0.0, STEPPING_HORIZON))
lysozyme_problem(rate, conditions = stepping_conditions(); growth = STEPPING_GROWTH, laws...) =
    stepping_problem(CrystallisationModel(LysozymeSystem(); growth, breakage = stepping_breakage(rate), laws...), conditions)
# C0 = 9.8 below the solubility of 10, with enough seed that crystals survive.
dissolving_problem(rate) = stepping_problem(CrystallisationModel(STEPPING_DISSOLUTION_SYSTEM;
        growth = EmpiricalGrowth(growth_coefficient = 1e-8, growth_order = 1.0),
        dissolution = ArrheniusDissolution(dissolution_coefficient = 1e-8, activation_energy = 0.0, dissolution_order = 1.0),
        breakage = stepping_breakage(rate)),
    RunConditions(temperature = 293.15, concentration = 9.8,
        crystals = LogNormalInitialCrystals(mass_concentration = 2.0, d43 = 12e-6, geometric_std = 1.25)))

stepping_feed() = CrystallisationFeed(concentration = 18.0)
msmpr_conditions() = stepping_conditions(operation = MSMPROperation(volume = 1.0, inflow = 1 / 3600, feed = stepping_feed()))
fed_batch_conditions() = stepping_conditions(
    operation = FedBatchOperation(initial_volume = 1.0, inflow = 1 / STEPPING_HORIZON, feed = stepping_feed()))

both_meshes(meshsize) = (("FV$meshsize", FiniteVol(; meshsize)), ("WENO$meshsize", WENO(; meshsize)))

const STEPPING_GROUPS = Dict(
    "batch" => [("growth + breakage", rate, lysozyme_problem(rate), both_meshes(200))
                for rate in (1e-9, 1e-7, 1e-6, 1e-5, 1e-4)],
    "mesh" => [("growth + breakage", rate, lysozyme_problem(rate), both_meshes(meshsize))
               for meshsize in (100, 400) for rate in (1e-9, 1e-7, 1e-5)],
    "aggregation" => [("growth + aggregation + breakage", rate,
                       lysozyme_problem(rate; aggregation = STEPPING_AGGREGATION), both_meshes(200))
                      for rate in (1e-9, 1e-7, 1e-6, 1e-5)],
    "nucleation" => [("nucleation + growth + breakage", rate,
                      lysozyme_problem(rate; nucleation = STEPPING_NUCLEATION), both_meshes(200))
                     for rate in (1e-9, 1e-7, 1e-6, 1e-5)],
    "length" => [("length-dependent growth + breakage", rate,
                  lysozyme_problem(rate; growth = STEPPING_LENGTH_GROWTH), both_meshes(200))
                 for rate in (1e-9, 1e-7, 1e-6, 1e-5)],
    "dissolution" => [("dissolution + breakage", rate, dissolving_problem(rate), both_meshes(200))
                      for rate in (1e-9, 1e-7, 1e-6, 1e-5)],
    "msmpr" => [("MSMPR", rate, lysozyme_problem(rate, msmpr_conditions(); nucleation = STEPPING_NUCLEATION),
                 both_meshes(200)) for rate in (1e-9, 1e-7, 1e-5)],
    "fedbatch" => [("fed-batch", rate, lysozyme_problem(rate, fed_batch_conditions(); nucleation = STEPPING_NUCLEATION),
                    both_meshes(200)) for rate in (1e-9, 1e-7, 1e-5)],
)

stepping_solve(problem, solver, parameters; options...) =
    solve(remake(problem; p = parameters), solver; saveat = STEPPING_SAVE_TIMES, options...)
stepping_gradient(problem, solver, parameters; options...) =
    ForwardDiff.gradient(values -> last(stepping_solve(problem, solver, values; options...).d43), parameters)

function fastest_time(timed_call; budget = 0.3)
    fastest, spent = Inf, 0.0
    while spent < budget || fastest == Inf
        elapsed = @elapsed timed_call()
        fastest, spent = min(fastest, elapsed), spent + elapsed
    end
    return fastest
end

# Logarithmic parameters (and exponents, which are of order one) keep scale 1.
gradient_scales(problem) = [startswith(string(label), "ln_") || startswith(string(label), "log10_") ? 1.0 : abs(value)
    for (label, value) in zip(CriSTool.ComponentArrays.labels(problem.p), collect(problem.p))]
relative_change(values, reference) = maximum(abs.(values .- reference) ./ abs.(reference))
population_change(densities, reference) =
    maximum(sum(abs, densities[:, k] - reference[:, k]) / sum(abs, reference[:, k]) for k in axes(reference, 2)
            if any(!iszero, reference[:, k]))
lowest_density(densities) =
    minimum(minimum(column) / maximum(column) for column in eachcol(densities) if any(!iszero, column))

function report_case(label, rate, problem, solver_label, solver)
    parameters = collect(Float64, problem.p)
    scales = gradient_scales(problem)
    reference = stepping_solve(problem, solver, parameters; STEPPING_REFERENCE...)
    reference_gradient = scales .* stepping_gradient(problem, solver, parameters; STEPPING_REFERENCE...)
    successful_retcode(reference) || error("reference failed: $(reference.retcode)")
    default_time = default_gradient_time = NaN
    for (method_label, alg) in STEPPING_METHODS
        @printf("%-35s %.0e %-7s %-7s ", label, rate, solver_label, method_label)
        try
            deadline = time() + STEPPING_TIME_LIMIT
            give_up(dt, state, values, solution_time) = time() > deadline || any(isnan, state)
            solution = stepping_solve(problem, solver, parameters; alg, unstable_check = give_up)
            if !successful_retcode(solution)
                @printf("GAVE UP at t = %.0f s after %d evaluations, %d accepted and %d rejected steps\n", last(solution.t),
                    solution.ode_stats.nf, solution.ode_stats.naccept, solution.ode_stats.nreject)
                continue
            end
            gradient = scales .* stepping_gradient(problem, solver, parameters; alg)
            solve_time = fastest_time(() -> stepping_solve(problem, solver, parameters; alg))
            gradient_time = fastest_time(() -> stepping_gradient(problem, solver, parameters; alg))
            alg === nothing && ((default_time, default_gradient_time) = (solve_time, gradient_time))
            stats = solution.ode_stats
            densities = solution.population.numberdensity
            @printf("%-8s %9.2f %6.1fx %7d %6d %5d  %.1e %.1e %.1e %8.1e | %9.2f %6.1fx %.1e\n", solution.retcode,
                1e3 * solve_time, default_time / solve_time, stats.nf, stats.naccept, stats.nreject,
                relative_change(solution.concentration, reference.concentration),
                relative_change(solution.d43, reference.d43),
                population_change(densities, reference.population.numberdensity), lowest_density(densities),
                1e3 * gradient_time, default_gradient_time / gradient_time,
                norm(gradient - reference_gradient) / norm(reference_gradient))
        catch caught_error
            println("FAILED ", first(sprint(showerror, caught_error), 150))
        end
        flush(stdout)
    end
end

# The reference itself: against another method, and its gradient against central differences.
function check_references()
    for (label, problem) in (("growth + breakage 1e-7", lysozyme_problem(1e-7)),
            ("growth + breakage 1e-5", lysozyme_problem(1e-5)),
            ("aggregation + breakage 1e-6", lysozyme_problem(1e-6; aggregation = STEPPING_AGGREGATION)),
            ("length growth + breakage 1e-6", lysozyme_problem(1e-6; growth = STEPPING_LENGTH_GROWTH)),
            ("dissolution + breakage 1e-6", dissolving_problem(1e-6))), (solver_label, solver) in both_meshes(100)
        parameters, scales = collect(Float64, problem.p), gradient_scales(problem)
        reference = stepping_solve(problem, solver, parameters; STEPPING_REFERENCE...)
        other = stepping_solve(problem, solver, parameters; alg = Vern7(), reltol = 1e-10, maxiters = 10^8)
        final_size(values) = last(stepping_solve(problem, solver, values; STEPPING_REFERENCE...).d43)
        differences = map(eachindex(parameters)) do index
            half_step = zeros(length(parameters))
            half_step[index] = 1e-4 * scales[index]
            (final_size(parameters + half_step) - final_size(parameters - half_step)) / 2e-4
        end
        exact = scales .* stepping_gradient(problem, solver, parameters; STEPPING_REFERENCE...)
        @printf("%-30s %-8s d43 vs Vern7 %.1e  PSD %.1e  gradient vs differences %.1e\n", label, solver_label,
            relative_change(reference.d43, other.d43),
            population_change(reference.population.numberdensity, other.population.numberdensity),
            norm(exact - differences) / norm(differences))
    end
end

function run_group(group)
    group == "check" && return check_references()
    @printf("%-35s %-5s %-7s %-7s %-8s %9s %7s %7s %6s %5s  %-7s %-7s %-7s %8s | %9s %7s %s\n", "case", "rate", "mesh",
        "method", "retcode", "ms", "speedup", "nf", "accept", "rej", "C", "d43", "PSD", "min n", "grad ms", "speedup",
        "gradient")
    for (label, rate, problem, solvers) in STEPPING_GROUPS[group], (solver_label, solver) in solvers
        report_case(label, rate, problem, solver_label, solver)
    end
end
foreach(run_group, ARGS)
