# Run: julia --project=benchmark benchmark/model_interface.jl
using CriSTool, BenchmarkTools, ComponentArrays, Test

function benchmark_model_interface()
    benchmark_model = CrystallisationModel(LysozymeSystem();
        nucleation = CNTNucleation(ln_nucleation_prefactor = 38., surface_energy = .0006),
        growth = EmpiricalGrowth(growth_coefficient = 1e-9 / 60, growth_order = 3.))
    benchmark_times = collect(0.:3600.:14400.)
    benchmark_run = CrystallisationProblem(benchmark_model,
        RunConditions(temperature = 293.15, concentration = 18.), (0., last(benchmark_times)))
    native_parameters = [38., .0006, 1e-9 / 60, 3.]
    native_trajectory = solve(remake(benchmark_run; p = native_parameters), MoM(); saveat = benchmark_times)
    named_trajectory = solve(benchmark_run, MoM(); saveat = benchmark_times)
    @test named_trajectory.concentration ≈ native_trajectory.concentration rtol = 1e-12
    benchmark_experiment = CrystallisationExperiment(observables = (
        concentration = Observable(time = benchmark_times, mean = named_trajectory.concentration,
            variance = fill(.01, length(benchmark_times))),), exp_id = 1, conditions = RunConditions(temperature = 293.15))
    selected_preparation = EstimationProblem(benchmark_model, [benchmark_experiment];
        bounds = (growth = (growth_order = (1., 4.),),))
    full_preparation = selected_preparation.setup
    @test loss(selected_preparation, [3.]) ≈ loss(GaussianNLL(), full_preparation, native_parameters) atol = 1e-10

    named_growth_values = kinetic_parameter_vector(benchmark_run).gr
    # Rate laws receive the solve-time problem, whose state layout is the solver's.
    rate_problem = CriSTool.DiscretisedProblem(benchmark_run, MoM())
    rate_state = CriSTool._get_initial_state(rate_problem)
    builtin_growth_law = benchmark_model.growth
    callable_growth_law = CallableGrowth((rate_values, rate_context) -> begin
        driving_force = supersaturation(rate_context)
        driving_force > 1 + 1e-6 ? rate_values.growth_coefficient * (driving_force - 1)^rate_values.growth_order : 0.
    end; parameters = (growth_coefficient = builtin_growth_law.growth_coefficient,
        growth_order = builtin_growth_law.growth_order))
    @test @inferred(growthrate(callable_growth_law, named_growth_values, rate_problem, rate_state, 0.)) ==
        growthrate(builtin_growth_law, named_growth_values, rate_problem, rate_state, 0.)

    measurements = [
        "builtin rate" => @benchmark(growthrate($builtin_growth_law, $named_growth_values, $rate_problem, $rate_state, 0.); seconds = 1),
        "callable rate" => @benchmark(growthrate($callable_growth_law, $named_growth_values, $rate_problem, $rate_state, 0.); seconds = 1),
        "problem solve" => @benchmark(solve($benchmark_run, MoM(); saveat = $benchmark_times); seconds = 1),
        "remade-parameter solve" => @benchmark(solve(remake($benchmark_run; p = $native_parameters), MoM();
            saveat = $benchmark_times); seconds = 1),
        "full loss" => @benchmark(loss(GaussianNLL(), $full_preparation, $native_parameters); seconds = 1),
        "selected loss" => @benchmark(loss($selected_preparation, [3.]); seconds = 1)]
    println("Julia ", VERSION, "; threads=", Threads.nthreads(), "; CPU=", Sys.CPU_NAME)
    for (measurement_name, trial_result) in measurements
        trial_median = BenchmarkTools.median(trial_result)
        println(measurement_name, ": median_ns=", trial_median.time,
            ", bytes=", trial_median.memory, ", allocations=", trial_median.allocs)
    end
end
benchmark_model_interface()
