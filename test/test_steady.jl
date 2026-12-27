# Steady MSMPR end-to-end through the model API. The ideal MSMPR (constant
# birth rate B, constant growth G, clear feed, residence time tau) has the
# closed-form population n(L) = B tau / (G tau) exp(-L / (G tau)), so
#   m_k = B tau k! (G tau)^k,  d43 = 4 G tau,  C* = Cf - rho kv m3
# (crystallised solute leaves as solid). Uses runtests.jl imports and fixtures.jl
# (fixture_system: rho = 1000 kg/m³, kv = 1, constant solubility).

import OptimizationOptimJL

const steady_birth_rate = 5e11      # #/m³/s
const steady_growth_speed = 0.2     # fixture units: G = 2e-7 m/s
const steady_feed_concentration = 1.0
const steady_residence_time = 10.0  # fixture_msmpr: V = 2 m³, Q = 0.2 m³/s

steady_msmpr_model(; birth_rate = steady_birth_rate, speed = steady_growth_speed) =
    CrystallisationModel(fixture_system; nucleation = fixture_constant_nucleation(; birth_rate),
        growth = fixture_constant_growth(; speed))
steady_msmpr_conditions(; concentration = steady_feed_concentration,
        feed = fixture_clear_feed(concentration = steady_feed_concentration), crystals = nothing) =
    RunConditions(; temperature = 298.15, concentration, crystals, operation = fixture_msmpr(; feed))

steady_ideal_moment(moment_order; birth_rate = steady_birth_rate, speed = steady_growth_speed) =
    birth_rate * steady_residence_time * factorial(moment_order) *
    (speed * 1e-6 * steady_residence_time)^moment_order
steady_ideal_d43(; speed = steady_growth_speed) = 4 * speed * 1e-6 * steady_residence_time
steady_ideal_concentration(; birth_rate = steady_birth_rate, speed = steady_growth_speed) =
    steady_feed_concentration - 1000.0 * steady_ideal_moment(3; birth_rate, speed)

# Steady solves relax over their own horizon; the transient span is not used.
steady_transient_problem(model, conditions) = CrystallisationProblem(model, conditions, (0.0, 1000.0))

@testset "Steady washout contract and failure modes" begin
    # No kinetics: the tank washes out to the feed. C* = 2 and the outlet carries Q Cf.
    washout_model = fixture_translation_model(speed = 0.0)
    washout_problem = steady_transient_problem(washout_model,
        RunConditions(temperature = 298.15, concentration = 8.0, operation = fixture_msmpr()))
    washout = solve(CrystallisationSteadyStateProblem(washout_problem; autonomous = true), MoM();
        minimum_relaxation = 250.0)
    @test washout.retcode == ReturnCode.Success
    @test washout.equilibrium.concentration ≈ 2.0 rtol = 1e-8
    @test observable_values(washout, :concentration) ≈ [2.0] rtol = 1e-8
    @test washout[:concentration] == observable_values(washout, :concentration)
    @test washout.equilibrium.t >= 250.0
    @test washout.hydraulics == (; volume = 2.0, inflow = 0.2, outflow = 0.2, residence_time = 10.0)
    @test operation_flows(washout_problem, 0.0) == (; inflow = 0.2, outflow = 0.2)
    @test washout.product.dissolved_solute_flow ≈ 0.4 rtol = 1e-8
    @test washout.product.solid_mass_flow == 0.0

    # Callable laws are opaque: the caller must declare them time invariant.
    @test_throws ArgumentError solve(CrystallisationSteadyStateProblem(washout_problem), MoM())
    # Only a fixed-volume MSMPR has a steady state.
    for transient_operation in (BatchOperation(), fixture_fed_batch())
        @test_throws ArgumentError solve(CrystallisationSteadyStateProblem(steady_transient_problem(washout_model,
            RunConditions(temperature = 298.15, concentration = 8.0, operation = transient_operation));
            autonomous = true), MoM())
    end
    # Relaxation settings are validated before any integration, by solve and by SteadyMode.
    autonomous_washout = CrystallisationSteadyStateProblem(washout_problem; autonomous = true)
    @test_throws ArgumentError solve(autonomous_washout, MoM(); relaxation_horizon = 10.0, minimum_relaxation = 10.1)
    @test_throws ArgumentError solve(autonomous_washout, MoM(); reltol = 0.0, abstol = 0.0)
    @test_throws ArgumentError solve(autonomous_washout, MoM(); balance_reltol = -1.0)
    @test_throws ArgumentError solve(autonomous_washout, MoM(); residual_scales = [1.0, 0.0])
    @test_throws ArgumentError SteadyMode(reltol = -1.0)
    @test_throws "residual_reltol" solve(autonomous_washout, MoM(); residual_reltol = 1e-8)
    # The relaxation owns the save times; other integrator keywords reach the ODE solve.
    @test_throws ArgumentError solve(autonomous_washout, MoM(); saveat = 1.0)
    starved_error = try
        solve(autonomous_washout, MoM(); maxiters = 3)
    catch caught_error
        caught_error
    end
    @test starved_error.solution.diagnostics.ode_retcode == ReturnCode.MaxIters
    # The default horizon is 250 residence times (2500 s here).
    @test_throws ArgumentError solve(autonomous_washout, MoM(); minimum_relaxation = 2_500.1)
    # An initial guess is a complete state in the solver's layout.
    @test_throws ArgumentError solve(CrystallisationSteadyStateProblem(washout_problem; u0 = [8.0],
        autonomous = true), MoM())
    # Starting from the closed-form equilibrium, the relaxation stops at the first check.
    guessed_washout = solve(CrystallisationSteadyStateProblem(washout_problem; u0 = [zeros(5); 2.0],
        autonomous = true), MoM())
    @test guessed_washout.equilibrium.concentration == 2.0
    @test guessed_washout.retcode == ReturnCode.Success

    # Starting at the feed concentration with an empty tank, positive nucleation
    # still leaves a population residual: a concentration-only stop rule would
    # accept this state. An exhausted horizon must report non-convergence.
    ideal_problem = steady_transient_problem(steady_msmpr_model(), steady_msmpr_conditions())
    exhausted_error = try
        solve(CrystallisationSteadyStateProblem(ideal_problem; autonomous = true), MoM();
            relaxation_horizon = 0.1, reltol = 1e-12, abstol = 1e-14)
        nothing
    catch caught_error
        caught_error
    end
    @test exhausted_error isa SteadyStateConvergenceError
    # The integration itself succeeded; the residual did not converge within the horizon.
    @test exhausted_error.solution.retcode == ReturnCode.MaxIters
    @test successful_retcode(exhausted_error.solution.diagnostics.ode_retcode)
    @test !successful_retcode(exhausted_error.solution)
    @test !exhausted_error.solution.diagnostics.converged

    # Saved user-callback events must not leak extra samples into the equilibrium.
    saving_callback = CriSTool.DiscreteCallback(
        (numerical_state, simulation_time, integrator) -> 0.5 <= simulation_time < 0.7,
        integrator -> nothing; save_positions = (true, true))
    equilibrium_start = steady_transient_problem(washout_model,
        RunConditions(temperature = 298.15, concentration = 2.0, operation = fixture_msmpr()))
    event_equilibrium = solve(CrystallisationSteadyStateProblem(equilibrium_start; autonomous = true), MoM();
        minimum_relaxation = 2.0, relaxation_horizon = 5.0, callback = saving_callback, dt = 0.1, adaptive = false)
    @test length(event_equilibrium.solution.t) == 1
    @test event_equilibrium.equilibrium.t >= 2.0
    @test event_equilibrium.equilibrium.concentration == 2.0
end

@testset "Ideal MSMPR closed form across solver representations" begin
    # B = 5e11, G = 2e-7, tau = 10: m = [5e12, 1e7, 40, 2.4e-4, 1.92e-9, 1.92e-14],
    # solid 0.24 kg/m³, C* = 0.76, d43 = 8 µm. Outlet flows: solid Q rho kv m3 =
    # 0.048 kg/s, dissolved Q C* = 0.152 kg/s; together they return the 0.2 kg/s fed.
    expected_moments = steady_ideal_moment.(0:5)
    expected_concentration = steady_ideal_concentration()
    # Meshes differ from the closed form by their 40-cell discretisation
    # (solver_rtol 0.05), but their solute coupling is the exact discrete
    # change of the cell-centre µ3, so the steady flow balance closes to the
    # residual tolerance and every solver passes the default balance_reltol = 1e-5.
    balance_reltol = 1e-5
    for (steady_solver, solver_rtol) in (
            (MoM(reltol = 1e-10, abstol = 1e-24), 2e-6), (QMOM(), 2e-6),
            (FiniteVol(meshsize = 40, lmax = 40e-6), 0.05), (WENO(meshsize = 40, lmax = 40e-6), 0.05))
        @testset "$(nameof(typeof(steady_solver)))" begin
            steady_result = solve(CrystallisationSteadyStateProblem(
                steady_transient_problem(steady_msmpr_model(), steady_msmpr_conditions()); autonomous = true),
                steady_solver; reltol = 1e-8, abstol = 1e-10)
            @test steady_result.retcode == ReturnCode.Success
            @test steady_result.equilibrium.d43 ≈ steady_ideal_d43() rtol = solver_rtol
            @test steady_result.equilibrium.concentration ≈ expected_concentration rtol = solver_rtol
            @test steady_result.product.solid_mass_flow ≈ 0.2 * 1000.0 * expected_moments[4] rtol = solver_rtol
            @test steady_result.product.dissolved_solute_flow ≈ 0.2 * expected_concentration rtol = solver_rtol
            balance = steady_result.diagnostics.total_api_balance
            # Total solute in = dissolved + solid out + solid leaving the size domain.
            @test steady_result.product.dissolved_solute_flow + steady_result.product.solid_mass_flow +
                  balance.size_boundary_lower_solid_mass_flow + balance.size_boundary_upper_solid_mass_flow ≈
                  0.2 * steady_feed_concentration rtol = balance_reltol
            if steady_solver isa MoM
                @test steady_result.solution.final_state[1:5] ≈ expected_moments[1:5] rtol = 2e-6
            elseif steady_solver isa QMOM
                @test steady_result.equilibrium.moments ≈ expected_moments rtol = 2e-6
            end
        end
    end
end

@testset "Steady ensemble reaches each closed-form equilibrium" begin
    ensemble_growth_speeds = [0.1, 0.2]
    # SciMLBase 3 passes prob_func a context, SciMLBase 2 the trajectory index and the repeat count.
    steady_speed_variation = (template, ensemble_context, repeat_count...) -> CrystallisationSteadyStateProblem(
        steady_transient_problem(steady_msmpr_model(speed = ensemble_growth_speeds[
            ensemble_context isa Integer ? ensemble_context : ensemble_context.sim_id]), steady_msmpr_conditions());
        autonomous = true)
    steady_template = CrystallisationSteadyStateProblem(steady_transient_problem(steady_msmpr_model(),
        steady_msmpr_conditions()); autonomous = true)
    steady_ensemble = solve(EnsembleProblem(steady_template; prob_func = steady_speed_variation), MoM(),
        EnsembleThreads(); trajectories = 2)
    @test [steady_trajectory.equilibrium.d43 for steady_trajectory in steady_ensemble.u] ≈
          [steady_ideal_d43(; speed) for speed in ensemble_growth_speeds] rtol = 2e-6
end

@testset "Slowly damped feedback converges within the default horizon" begin
    # B = B0 C^4 with constant G and C* = 1: C - C* obeys (1 + s)^4 = -4 (Cf - C*) / C* = -2 in
    # residence times, so it decays as exp(-0.159 t / tau) and 1e-10 takes about 145 tau.
    damped_steady = solve(CrystallisationSteadyStateProblem(steady_transient_problem(
        steady_feedback_model(), steady_feedback_conditions()); autonomous = true), MoM())
    @test 100 * steady_residence_time < damped_steady.equilibrium.t < 250 * steady_residence_time
    @test damped_steady.equilibrium.concentration ≈ 1.0 rtol = 1e-8
end

@testset "Steady fit recovers growth from equilibrium data" begin
    # Synthetic equilibrium measurements at the closed-form truth (speed = 0.2).
    measured_concentration = steady_ideal_concentration()
    measured_d43 = steady_ideal_d43()
    concentration_variance, d43_variance = 0.01, 1e-14
    steady_experiment = CrystallisationExperiment(; exp_id = 801, conditions = steady_msmpr_conditions(),
        observables = (; concentration = Observable(time = [300.0], mean = [measured_concentration],
                           variance = [concentration_variance]),
                         d43 = Observable(time = [300.0], mean = [measured_d43], variance = [d43_variance])))
    growth_bounds = (growth = (speed = (0.1, 0.3),),)
    steady_estimation = EstimationProblem(steady_msmpr_model(speed = 0.15), [steady_experiment];
        bounds = growth_bounds, mode = SteadyMode(autonomous = true))

    # Gaussian NLL sum_i [log(2 pi var_i) + r_i^2 / var_i] / 2 at closed-form equilibria.
    gaussian_nll(speed) = 0.5 * (log(2pi * concentration_variance) +
        (steady_ideal_concentration(; speed) - measured_concentration)^2 / concentration_variance) +
        0.5 * (log(2pi * d43_variance) + (steady_ideal_d43(; speed) - measured_d43)^2 / d43_variance)
    @test loss(steady_estimation, [0.2]) ≈ gaussian_nll(0.2) atol = 1e-5
    @test loss(steady_estimation, [0.25]) ≈ gaussian_nll(0.25) rtol = 1e-5

    steady_fit = solve(steady_estimation, OptimizationOptimJL.LBFGS())
    @test steady_fit.parameters.growth.speed ≈ 0.2 rtol = 1e-4
    fitted_predictions = predict(steady_fit)
    @test fitted_predictions.ensembles[1].success == [true]
    @test vec(observable_values(fitted_predictions.ensembles[1], :d43)) ≈ [measured_d43] rtol = 1e-4

    # Explicit draws: each relaxes to its own closed-form equilibrium.
    draw_speeds = [0.15, 0.25]
    draw_predictions = predict(steady_msmpr_model(), [steady_experiment],
        ParameterSamples(growth = (speed = draw_speeds,)); solver = MoM(), mode = SteadyMode(autonomous = true))
    @test vec(observable_values(draw_predictions.ensembles[1], :d43)) ≈
          [steady_ideal_d43(; speed) for speed in draw_speeds] rtol = 2e-6
    @test vec(observable_values(draw_predictions.ensembles[1], :concentration)) ≈
          [steady_ideal_concentration(; speed) for speed in draw_speeds] rtol = 2e-6

    # Steady fits need numeric conditions, an MSMPR, and declared autonomy.
    @test_throws ArgumentError EstimationProblem(steady_msmpr_model(), [CrystallisationExperiment(;
        exp_id = 802, observables = steady_experiment.observables,
        conditions = RunConditions(temperature = 298.15, operation = fixture_msmpr()))];
        bounds = growth_bounds, mode = SteadyMode(autonomous = true))
    @test_throws ArgumentError EstimationProblem(steady_msmpr_model(), [CrystallisationExperiment(;
        exp_id = 803, observables = steady_experiment.observables,
        conditions = RunConditions(temperature = 298.15, concentration = 1.0))];
        bounds = growth_bounds, mode = SteadyMode(autonomous = true))
    @test_throws ArgumentError EstimationProblem(steady_msmpr_model(), [steady_experiment];
        bounds = growth_bounds, mode = SteadyMode())

    # A candidate that cannot relax within the horizon is a failed prediction, not an error.
    exhausted_predictions = predict(steady_msmpr_model(), [steady_experiment],
        ParameterSamples(growth = (speed = [0.2],)); solver = MoM(), mode = SteadyMode(relaxation_horizon = 0.01, autonomous = true))
    @test exhausted_predictions.ensembles[1].success == [false]
    @test only(exhausted_predictions.ensembles[1].diagnostics).retcode == ReturnCode.MaxIters
    @test_throws ArgumentError prediction_summary(exhausted_predictions, :d43)
end
