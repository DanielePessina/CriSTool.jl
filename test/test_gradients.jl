# Gradient harness. Every case compares ForwardDiff (through DifferentiationInterface)
# against an independent reference: the derivative of a closed-form trajectory, an
# exact hand value, or a five-point central finite difference of the same function.
# Each distinct differentiation path (solver, operation, steady relaxation, loss,
# forward sensitivity, rate kernels) appears once.

# One shared ForwardDiff tag: the Dual type then depends only on the chunk size,
# so solver code compiled for one objective is reused by the next.
struct GradientHarnessTag end
const gradient_forward_backend = DI.AutoForwardDiff(; tag = GradientHarnessTag())
const gradient_difference_backend = DI.AutoFiniteDifferences(FiniteDifferences.central_fdm(5, 1))

# Lysozyme kinetics in O(1) coordinates so finite-difference steps are well scaled.
gradient_lysozyme_values(scaled_values) =
    [scaled_values[1], scaled_values[2] * 1e-3, scaled_values[3] * 1e-9 / 60, scaled_values[4]]
const gradient_lysozyme_scaled_point = [38.0, 0.7, 1.0, 3.0]

@testset "Fit loss gradient equals the closed-form chain rule" begin
    # Synthetic concentrations from the true speed 0.01; the gradient is taken
    # away from the optimum so it is not trivially zero.
    gradient_times = [0.0, 300.0, 1000.0]
    gradient_observed = fixture_translation_concentration.(gradient_times)
    gradient_experiment = fixture_experiment((time = gradient_times, concentration = gradient_observed),
        fixture_seeded_conditions(); observables = (:concentration,))
    gradient_estimation = EstimationProblem(fixture_translation_model(), [gradient_experiment];
        bounds = (growth = (speed = (0.001, 0.05),),))
    gradient_speed = 0.015
    # d/ds sum (C(t; s) - y)^2 / (2 var), differentiating the analytic trajectory.
    closed_form_gradient = sum(gradient_times .|> elapsed_time ->
        (fixture_translation_concentration(elapsed_time; speed = gradient_speed) -
         fixture_translation_concentration(elapsed_time)) / 0.01 *
        ForwardDiff.derivative(trial_speed -> fixture_translation_concentration(elapsed_time; speed = trial_speed),
            gradient_speed))
    forward_gradient = DI.gradient(trial -> loss(gradient_estimation, trial), gradient_forward_backend, [gradient_speed])
    difference_gradient = DI.gradient(trial -> loss(gradient_estimation, trial), gradient_difference_backend, [gradient_speed])
    @test only(forward_gradient) ≈ closed_form_gradient rtol = 1e-5
    @test forward_gradient ≈ difference_gradient rtol = 1e-6
end

# Nonlinear MoM case: nucleation and growth both depend on supersaturation, and the
# selected parameters are not contiguous in the model's parameter vector.
@testset "Non-contiguous selection gradient (supersaturation-dependent kinetics)" begin
    noncontiguous_model = CrystallisationModel(fixture_system;
        nucleation = CallableNucleation((rate_values, rate_context) -> rate_values.amplitude * 1e9;
            parameters = (amplitude = 0.1,)),
        growth = CallableGrowth((rate_values, rate_context) ->
            rate_values.speed * 1e-6 * supersaturation(rate_context)^rate_values.order;
            parameters = (speed = 0.001, order = 2.0)))
    noncontiguous_experiment = fixture_experiment(
        (time = [0.0, 100.0], concentration = [20.0, 19.0]), fixture_seeded_conditions();
        observables = (:concentration,))
    noncontiguous_estimation = EstimationProblem(noncontiguous_model, [noncontiguous_experiment];
        bounds = (nucleation = (amplitude = (0.01, 0.5),), growth = (order = (1.0, 3.0),)))
    noncontiguous_objective = trial -> loss(noncontiguous_estimation, trial)
    @test DI.gradient(noncontiguous_objective, gradient_forward_backend, [0.2, 2.5]) ≈
          DI.gradient(noncontiguous_objective, gradient_difference_backend, [0.2, 2.5]) rtol = 1e-4 atol = 1e-8
end

@testset "FiniteVol (30 cells) final concentration gradient" begin
    # Tight solve tolerances: the finite-difference reference differences two adaptive
    # solves, so the default reltol (1e-4) would put step-size noise into the oracle.
    finite_volume_problem = CrystallisationProblem(fixture_lysozyme_model, fixture_lysozyme_conditions, (0.0, 14400.0))
    finite_volume_solver = FiniteVol(meshsize = 30, lmax = 50e-6, reltol = 1e-10, abstol = 1e-14)
    finite_volume_objective = scaled_values -> solve(remake(finite_volume_problem;
        p = gradient_lysozyme_values(scaled_values)), finite_volume_solver;
        saveat = [0.0, 7200.0, 14400.0]).concentration[end]
    @test DI.gradient(finite_volume_objective, gradient_forward_backend, gradient_lysozyme_scaled_point) ≈
          DI.gradient(finite_volume_objective, gradient_difference_backend, gradient_lysozyme_scaled_point) rtol = 1e-3 atol = 1e-8
end

@testset "Time-resolved sensitivity dC(t)/dθ (MoM) equals finite differences" begin
    # Forward sensitivities are ForwardDiff through `solve(remake(problem; p))`:
    # one Jacobian row per save time, one column per parameter.
    sensitivity_times = [0.0, 3600.0, 7200.0, 10800.0]
    sensitivity_problem = CrystallisationProblem(fixture_lysozyme_model,
        RunConditions(temperature = 290.15, concentration = 14.67), (0.0, last(sensitivity_times)))
    sensitivity_values = collect(kinetic_parameter_vector(sensitivity_problem))
    # Only the O(1) parameters (ln prefactor, growth order) are differenced directly.
    sensitivity_indices = [1, 4]
    function concentration_trajectory_of(order_one_values)
        kinetic_values = collect(eltype(order_one_values), sensitivity_values)
        kinetic_values[sensitivity_indices] = order_one_values
        return solve(remake(sensitivity_problem; p = kinetic_values), MoM(); saveat = sensitivity_times).concentration
    end
    sensitivity_point = sensitivity_values[sensitivity_indices]
    forward_jacobian = DI.jacobian(concentration_trajectory_of, gradient_forward_backend, sensitivity_point)
    difference_jacobian = DI.jacobian(concentration_trajectory_of, gradient_difference_backend, sensitivity_point)
    @test size(forward_jacobian) == (length(sensitivity_times), length(sensitivity_indices))
    # The initial concentration is a condition, not a kinetic outcome.
    @test all(iszero, forward_jacobian[1, :])
    # Every later time carries a nonzero sensitivity that matches the oracle.
    @test all(!iszero, forward_jacobian[2:end, :])
    @test all(isapprox.(forward_jacobian[2:end, :], difference_jacobian[2:end, :]; rtol = 1e-4))
end

@testset "Fed-batch translation: d C / d speed equals the inventory closed form" begin
    # With no outflow every seed crystal stays: C V = C0 V0 + F Cf t − V0 m0 (E[(L+Gt)^3]/E[L^3] − 1).
    fed_batch_volume, fed_batch_inflow, fed_batch_time = 2.0, 0.002, 1000.0
    fed_batch_problem = CrystallisationProblem(fixture_translation_model(),
        fixture_seeded_conditions(operation = fixture_fed_batch(inflow = fed_batch_inflow)), (0.0, fed_batch_time))
    fed_batch_closed_form(trial_speed) = (20.0 * fed_batch_volume + fed_batch_inflow * 2.0 * fed_batch_time -
        fed_batch_volume * fixture_seed_mass * (fixture_uniform_moment(3, trial_speed * 1e-6 * fed_batch_time) /
        fixture_uniform_moment(3) - 1)) / (fed_batch_volume + fed_batch_inflow * fed_batch_time)
    fed_batch_concentration(trial_speed) = solve(remake(fed_batch_problem; p = [trial_speed]),
        MoM(reltol = 1e-12, abstol = 1e-20); saveat = [0.0, fed_batch_time]).concentration[end]
    @test fed_batch_concentration(0.01) ≈ fed_batch_closed_form(0.01) rtol = 1e-9
    @test DI.derivative(fed_batch_concentration, gradient_forward_backend, 0.01) ≈
          ForwardDiff.derivative(fed_batch_closed_form, 0.01) rtol = 1e-7
end

@testset "DQMOM under MSMPR flow: gradient equals the washout closed form" begin
    # Clear feed Cf, residence time tau: C = Cf + (C0 − Cf + m0 − m0 E[(L+Gt)^3]/E[L^3]) e^{−t/tau}.
    msmpr_time = 4.0
    msmpr_problem = CrystallisationProblem(fixture_translation_model(),
        fixture_seeded_conditions(operation = fixture_msmpr()), (0.0, msmpr_time))
    msmpr_solver = DQMOM(nquadrature = 3, coordinate_scale = 1e-6, weight_scale = 1e12, reltol = 1e-10, abstol = 1e-12)
    msmpr_residence = 2.0 / 0.2
    msmpr_closed_form(trial_speed) = 2.0 + (20.0 - 2.0 - fixture_seed_mass *
        (fixture_uniform_moment(3, trial_speed * 1e-6 * msmpr_time) / fixture_uniform_moment(3) - 1)) *
        exp(-msmpr_time / msmpr_residence)
    msmpr_concentration(trial_values) = solve(remake(msmpr_problem; p = trial_values), msmpr_solver;
        saveat = [0.0, msmpr_time]).concentration[end]
    @test msmpr_concentration([1.0]) ≈ msmpr_closed_form(1.0) rtol = 1e-7
    @test only(DI.gradient(msmpr_concentration, gradient_forward_backend, [1.0])) ≈
          ForwardDiff.derivative(msmpr_closed_form, 1.0) rtol = 1e-5
end

@testset "QMOM with aggregation and breakage: gradient through the moment inversion" begin
    # Binary sources are evaluated on the quadrature rebuilt from the moments at
    # every stage, so this differentiates the Wheeler/Golub-Welsch inversion.
    # The coefficients make aggregation and breakage move d43 by ~10%.
    binary_problem = CrystallisationProblem(
        CrystallisationModel(fixture_system; growth = fixture_constant_growth(),
            aggregation = ConstantAggregation(log10_aggregation_coefficient = -13.0),
            breakage = UniformBreakage(ln_breakage_coefficient = -12.0, breakage_size_exponent = 1.0)),
        fixture_seeded_conditions(), (0.0, 200.0))
    binary_d43(binary_coefficients) = 1e6 * solve(remake(binary_problem;
            p = [0.01, binary_coefficients[1], binary_coefficients[2], 1.0]),
        QMOM(reltol = 1e-10, abstol = 1e-12); saveat = [0.0, 200.0]).d43[end]
    binary_point = [-13.0, -12.0]
    @test DI.gradient(binary_d43, gradient_forward_backend, binary_point) ≈
          DI.gradient(binary_d43, gradient_difference_backend, binary_point) rtol = 1e-6
end

@testset "WENO (30 cells) seeded transport gradient" begin
    weno_time = 20.0
    weno_problem = CrystallisationProblem(fixture_translation_model(), fixture_seeded_conditions(), (0.0, weno_time))
    weno_solver = WENO(meshsize = 30, lmax = 40e-6, reltol = 1e-6, abstol = 1e-10)
    weno_concentration(trial_values) = solve(remake(weno_problem; p = trial_values), weno_solver;
        saveat = [0.0, weno_time]).concentration[end]
    weno_forward = DI.gradient(weno_concentration, gradient_forward_backend, [0.1])
    @test weno_forward ≈ DI.gradient(weno_concentration, gradient_difference_backend, [0.1]) rtol = 2e-5
    # The 30-cell discretisation only approximates the moving seed, so the
    # analytic derivative is a loose physical check.
    @test only(weno_forward) ≈ ForwardDiff.derivative(trial_speed ->
        fixture_translation_concentration(weno_time; speed = trial_speed), 0.1) rtol = 0.05
end

@testset "WENO (200 cells) gradient from an empty population" begin
    # Nucleation into an empty mesh leaves a WENO tail of ~1e-160 densities;
    # dual solves used to stop there as `Unstable` and return a zero gradient.
    # Default solver tolerances, so the finite-difference oracle is loose.
    empty_start_times = collect(0.0:300.0:14400.0)
    empty_start_problem = CrystallisationProblem(fixture_lysozyme_model, fixture_lysozyme_conditions,
        (0.0, last(empty_start_times)))
    empty_start_concentration(scaled_values) = begin
        trajectory = solve(remake(empty_start_problem; p = gradient_lysozyme_values(scaled_values)),
            WENO(meshsize = 200); saveat = empty_start_times)
        successful_retcode(trajectory) || error("WENO solve failed")
        trajectory.concentration[end]
    end
    @test DI.gradient(empty_start_concentration, gradient_forward_backend, gradient_lysozyme_scaled_point) ≈
          DI.gradient(empty_start_concentration, gradient_difference_backend, gradient_lysozyme_scaled_point) rtol = 1e-3
end

@testset "Steady MSMPR: d d43 / dG = 4 tau exactly" begin
    # Constant B and G give n(L) = B/G exp(−L/(G tau)), so d43 = 4 G tau and the
    # GaussianNLL gradient on one d43 datum is (4 G tau − y)/var · 4 tau · 1e-6 per unit speed.
    steady_model = fixture_translation_model(speed = 0.2, nucleation = fixture_constant_nucleation(birth_rate = 3e5))
    steady_residence = 10.0
    steady_observed_d43, steady_variance = 7e-6, 1e-12
    steady_experiment = CrystallisationExperiment(observables = (d43 = Observable(time = [0.0],
            mean = [steady_observed_d43], variance = [steady_variance]),),
        conditions = RunConditions(temperature = 298.15, concentration = 1.0,
            operation = fixture_msmpr(feed = fixture_clear_feed(concentration = 1.0))), exp_id = 1)
    steady_estimation = EstimationProblem(steady_model, [steady_experiment];
        bounds = (growth = (speed = (0.01, 1.0),),), solver = MoM(reltol = 1e-10, abstol = 1e-24), mode = SteadyMode(autonomous = true, relaxation_horizon = 1000.0))
    steady_speed = 0.2
    steady_d43 = 4 * steady_speed * 1e-6 * steady_residence
    steady_gradient = DI.gradient(trial -> loss(steady_estimation, trial), gradient_forward_backend, [steady_speed])
    @test only(steady_gradient) ≈ (steady_d43 - steady_observed_d43) / steady_variance * 4e-6 * steady_residence rtol = 2e-4
    @test steady_gradient ≈ DI.gradient(trial -> loss(steady_estimation, trial),
        DI.AutoFiniteDifferences(FiniteDifferences.central_fdm(5, 1; max_range = 1e-3)), [steady_speed]) rtol = 2e-4
end

# The feedback MSMPR of fixtures.jl in logarithmic (birth rate, speed) coordinates.
const steady_gradient_values = [steady_feedback_birth_rate, 0.2]
function steady_feedback_solve(log_factors, steady_solver; conditions = steady_feedback_conditions(), solve_settings...)
    feedback_problem = remake(CrystallisationProblem(steady_feedback_model(), conditions, (0.0, 1.0));
        p = steady_gradient_values .* exp.(log_factors))
    return solve(CrystallisationSteadyStateProblem(feedback_problem; autonomous = true), steady_solver; solve_settings...)
end

@testset "Steady solve: gradient and Hessian equal the feedback closed form" begin
    # Cf - C = 0.5 exp(q) C^4 with q = z1 + 3 z2, so dC/dq = -(Cf - C) C / (4 Cf - 3 C): -1/6 at
    # C = 1. d43 = 4 G tau does not depend on the birth rate.
    log_weights = [1.0, 3.0]
    for steady_solver in (MoM(), QMOM())
        steady_values = DI.jacobian(gradient_forward_backend, zeros(2)) do log_factors
            steady = steady_feedback_solve(log_factors, steady_solver)
            [steady.equilibrium.concentration, 1e6 * steady.equilibrium.d43,
                steady.product.dissolved_solute_flow, steady.solution.concentration[1]]
        end
        # d43 = 8 µm and dissolved flow Q C with Q = 0.2 m³/s.
        @test steady_values ≈ [-1/6 -0.5; 0.0 8.0; -0.2/6 -0.1; -1/6 -0.5] rtol = 1e-7
    end
    # Differentiating dC/dq again gives zero at C = 1, so take C = 1.2: dC/dq = -0.15 and
    # d2C/dq2 = 0.1875 * -0.15 = -0.028125.
    hessian_point = [log(0.3 / (0.5 * 1.2^4)), 0.0]
    concentration_hessian = ForwardDiff.hessian(log_factors ->
        steady_feedback_solve(log_factors, MoM()).equilibrium.concentration, hessian_point)
    @test concentration_hessian ≈ -0.028125 * log_weights * log_weights' rtol = 1e-6
end

@testset "Steady WENO gradient equals finite differences" begin
    mesh_solver = WENO(meshsize = 40, lmax = 40e-6)
    mesh_values_of(log_factors) = (steady = steady_feedback_solve(log_factors, mesh_solver);
        [steady.equilibrium.concentration, 1e6 * steady.equilibrium.d43, 1e6 * steady.equilibrium.d50q])
    # No warnings: the state Jacobian fits the mesh caches.
    forward_jacobian = @test_logs min_level = Base.CoreLogging.Warn DI.jacobian(mesh_values_of,
        gradient_forward_backend, zeros(2))
    @test forward_jacobian ≈ DI.jacobian(mesh_values_of,
        DI.AutoFiniteDifferences(FiniteDifferences.central_fdm(5, 1; max_range = 3e-3)), zeros(2)) rtol = 1e-6
end

@testset "Final solute does not depend on the rates once it reaches solubility" begin
    solubility_growth = EmpiricalGrowth(growth_coefficient = 3e-8, growth_order = 1.0)
    solubility_dissolution = ArrheniusDissolution(dissolution_coefficient = 1e-7, activation_energy = 0.0, dissolution_order = 1.0)
    solubility_model = CrystallisationModel(fixture_system; growth = solubility_growth, dissolution = solubility_dissolution)
    for solubility_solver in (MoM(), QMOM(), DQMOM(), FiniteVol(meshsize = 60, lmax = 60e-6), WENO(meshsize = 60, lmax = 60e-6)),
            (starting_concentration, transient_time) in ((12.0, 200.0), (9.8, 60.0))
        solubility_problem = CrystallisationProblem(solubility_model, RunConditions(temperature = 293.15,
            concentration = starting_concentration, crystals = LogNormalInitialCrystals(mass_concentration = 2.0,
                d43 = 12e-6, geometric_std = 1.25)), (0.0, 20_000.0))
        # Mid-run and final concentration against relative changes of both rate coefficients.
        solubility_concentrations(log_factors; solve_options...) = solve(remake(solubility_problem;
                p = solubility_problem.p .* [exp(log_factors[1]), 1.0, exp(log_factors[2]), 1.0, 1.0]), solubility_solver;
            saveat = [0.0, transient_time, 20_000.0], solve_options...).concentration[2:3]
        forward_jacobian = DI.jacobian(solubility_concentrations, gradient_forward_backend, zeros(2))
        # Central differences with a 2 % step: the final solute stops anywhere within 1e-5 kg/m³
        # of the solubility, which a smaller step would amplify.
        difference_jacobian = mapreduce(hcat, ([0.02, 0.0], [0.0, 0.02])) do factor_step
            (solubility_concentrations(factor_step; reltol = 1e-10, abstol = 1e-12) -
             solubility_concentrations(-factor_step; reltol = 1e-10, abstol = 1e-12)) ./ 0.04
        end
        @test maximum(abs, forward_jacobian[1, :]) > 0.03
        @test forward_jacobian ≈ difference_jacobian atol = 1e-3
        @test forward_jacobian[2, :] ≈ [0.0, 0.0] atol = 1e-3
    end
end

@testset "Mesh gradients hold where error control allows CFL numbers near one" begin
    # Without a step limit the derivatives of these solves grow by 1e6 and more
    # while the d43 values stay accurate to 1e-5.
    limited_conditions = RunConditions(temperature = 293.15, concentration = 18.0,
        crystals = LogNormalInitialCrystals(mass_concentration = 0.25, d43 = 12e-6, geometric_std = 1.25))
    limited_growth = EmpiricalGrowth(growth_coefficient = 1e-9 / 60, growth_order = 3.0)
    growth_only_model = CrystallisationModel(LysozymeSystem(); growth = limited_growth)
    weak_breakage_model = CrystallisationModel(LysozymeSystem(); growth = limited_growth,
        breakage = UniformBreakage(ln_breakage_coefficient = log(1e-9), breakage_size_exponent = 1.0))
    # Final d43 (µm) against relative changes of the growth coefficient and order.
    function limited_final_d43(log_factors, limited_model, mesh_solver; solve_options...)
        limited_problem = CrystallisationProblem(limited_model, limited_conditions, (0.0, 14_400.0))
        scaled_parameters = [exp.(log_factors) .* limited_problem.p[1:2]; limited_problem.p[3:end]]
        return 1e6 * solve(remake(limited_problem; p = scaled_parameters), mesh_solver;
            saveat = [0.0, 14_400.0], solve_options...).d43[end]
    end
    for (limited_model, mesh_solver) in ((weak_breakage_model, FiniteVol(meshsize = 200)),
            (growth_only_model, FiniteVol(meshsize = 200, abstol = 1e6)),
            (growth_only_model, WENO(meshsize = 100, abstol = 1e10)))
        forward_gradient = DI.gradient(log_factors -> limited_final_d43(log_factors, limited_model, mesh_solver),
            gradient_forward_backend, zeros(2))
        # Finite differences of a tight solve, which do not depend on the differentiated steps.
        difference_gradient = DI.gradient(log_factors -> limited_final_d43(log_factors, limited_model, mesh_solver;
                reltol = 1e-8, abstol = 1e-10), DI.AutoFiniteDifferences(FiniteDifferences.central_fdm(3, 1; max_range = 1e-3)), zeros(2))
        @test forward_gradient ≈ difference_gradient rtol = 1e-3
    end
end

@testset "Gradient through a solve with a user callback" begin
    # Doubling the solute at 50 s gives C(100) = 2 C1(50) + (C1(100) - C1(50)) = C1(50) + C1(100),
    # where C1 is the undoubled closed form.
    doubling_callback = CriSTool.DiscreteCallback((ode_state, elapsed_time, integrator) -> elapsed_time == 50.0,
        integrator -> (integrator.u = Base.setindex(integrator.u, 2 * last(integrator.u), lastindex(integrator.u))))
    doubled_problem = CrystallisationProblem(fixture_translation_model(), fixture_seeded_conditions(), (0.0, 100.0))
    doubled_final(trial_values) = solve(remake(doubled_problem; p = trial_values), MoM(); saveat = [0.0, 100.0],
        callback = doubling_callback, tstops = [50.0])[:concentration][end]
    doubled_exact(speed) = fixture_translation_concentration(50.0; speed) + fixture_translation_concentration(100.0; speed)
    @test doubled_final([0.02]) ≈ doubled_exact(0.02) rtol = 1e-9
    @test only(DI.gradient(doubled_final, gradient_forward_backend, [0.02])) ≈
          ForwardDiff.derivative(doubled_exact, 0.02) rtol = 1e-6
end

@testset "Steady gradient at an empty tank" begin
    # The solids are 1000 * 6 (G tau)^3 B tau kg/m³. Without nucleation (B = 0, G tau = 2 µm) every
    # moment is zero, yet dC/dB = -4.8e-13, and dC/dG = 0.
    empty_tank_conditions = RunConditions(temperature = 298.15, concentration = 1.0,
        operation = fixture_msmpr(feed = fixture_clear_feed(concentration = 1.0)))
    empty_tank_problem = CrystallisationProblem(fixture_translation_model(speed = 0.2,
        nucleation = fixture_constant_nucleation(birth_rate = 0.0)), empty_tank_conditions, (0.0, 1.0))
    empty_tank_gradient = DI.gradient(gradient_forward_backend, [0.0, 0.2]) do trial_values
        solve(CrystallisationSteadyStateProblem(remake(empty_tank_problem; p = trial_values); autonomous = true),
            MoM()).equilibrium.concentration
    end
    @test empty_tank_gradient ≈ [-4.8e-13, 0.0] rtol = 1e-7
end

@testset "Steady gradients relax primal numbers, not duals" begin
    relaxed_number_types = Type[]
    recording_factory = ode_problem -> (push!(relaxed_number_types, eltype(ode_problem.p)); nothing)
    # Direct solve.
    concentration_gradient = DI.gradient(log_factors -> steady_feedback_solve(log_factors, MoM();
        callback_factory = recording_factory).equilibrium.concentration, gradient_forward_backend, zeros(2))
    @test concentration_gradient ≈ [-1/6, -1/2] rtol = 1e-7
    @test relaxed_number_types == [Float64]
    # Prepared estimation: d/dspeed (C - y)^2 / (2 var) = (C - y) / var * dC/dspeed, dC/dspeed = -0.5 / 0.2.
    empty!(relaxed_number_types)
    feedback_experiment = CrystallisationExperiment(observables = (concentration = Observable(time = [0.0],
        mean = [0.9], variance = [0.01]),), conditions = steady_feedback_conditions(), exp_id = 1)
    feedback_estimation = EstimationProblem(steady_feedback_model(), [feedback_experiment];
        bounds = (growth = (speed = (0.1, 0.3),),), callback_factory = recording_factory, mode = SteadyMode(autonomous = true))
    @test only(DI.gradient(trial -> loss(feedback_estimation, trial), gradient_forward_backend, [0.2])) ≈ -25.0 rtol = 1e-7
    @test all(==(Float64), relaxed_number_types)
    # The feed concentration is not in p, so its derivative still comes from a dual relaxation.
    empty!(relaxed_number_types)
    feed_derivative = DI.derivative(gradient_forward_backend, 1.5) do feed_concentration
        steady_feedback_solve(zeros(typeof(feed_concentration), 2), MoM(); callback_factory = recording_factory,
            conditions = steady_feedback_conditions(; feed_concentration)).equilibrium.concentration
    end
    @test feed_derivative ≈ 1/3 rtol = 1e-7
    @test only(relaxed_number_types) <: ForwardDiff.Dual
end

@testset "Dual steady solve that does not converge" begin
    unconverged_error = try
        DI.gradient(log_factors -> steady_feedback_solve(log_factors, MoM();
            relaxation_horizon = 50.0).equilibrium.concentration, gradient_forward_backend, zeros(2))
    catch caught_error
        caught_error
    end
    @test unconverged_error isa SteadyStateConvergenceError
    @test unconverged_error.solution.retcode == ReturnCode.MaxIters
    # In a fit the candidate scores the constant penalty, which has zero gradient.
    failed_experiment = CrystallisationExperiment(observables = (concentration = Observable(time = [0.0],
        mean = [0.9], variance = [0.01]),), conditions = steady_feedback_conditions(), exp_id = 1)
    failed_estimation = EstimationProblem(steady_feedback_model(), [failed_experiment];
        bounds = (growth = (speed = (0.1, 0.3),),), mode = SteadyMode(autonomous = true, relaxation_horizon = 50.0))
    @test loss(failed_estimation, [0.2]) == 1e6
    @test DI.gradient(trial -> loss(failed_estimation, trial), gradient_forward_backend, [0.2]) == [0.0]
end

@testset "Steady state that keeps a path-dependent value" begin
    # A tracer washes out as 2 exp(-t / tau) while `uptake` integrates speed * tracer without
    # leaving the tank: uptake = 2 speed tau = 4, d uptake / d speed = 20. Its rate is zero for any
    # uptake at the end, so the steady equations alone are singular.
    uptake_conditions = RunConditions(temperature = 298.15, concentration = 1.0, solvent = (tracer = 2.0, uptake = 0.0),
        operation = fixture_msmpr(feed = CrystallisationFeed(concentration = 1.0, solvent_state = (tracer = 0.0,),
            transport = (configured_run, numerical_state, clock_time, feed_values, inflow, volume) ->
                (tracer = -inflow / volume * solvent_state(configured_run, numerical_state).tracer, uptake = 0.0))))
    uptake_dynamics(configured_run, numerical_state, clock_time, growth) =
        (uptake = growth * 1e6 * solvent_state(configured_run, numerical_state).tracer,)
    uptake_problem = CrystallisationProblem(fixture_translation_model(speed = 0.2,
        nucleation = fixture_constant_nucleation(birth_rate = 3e5)), uptake_conditions, (0.0, 1.0);
        solvent_dynamics = uptake_dynamics)
    # State: five moments, concentration, tracer, uptake.
    uptake_steady(trial_values, initial_state) = solve(CrystallisationSteadyStateProblem(
        remake(uptake_problem; p = trial_values); autonomous = true, u0 = initial_state), MoM())
    empty_state = [zeros(5); 1.0; 2.0; 0.0]
    settled_uptake = uptake_steady([3e5, 0.2], empty_state)
    @test settled_uptake.equilibrium.uptake ≈ 4.0 rtol = 1e-7
    @test DI.derivative(trial_speed -> uptake_steady([3e5, trial_speed], empty_state).equilibrium.uptake, gradient_forward_backend, 0.2) ≈ 20.0 rtol = 1e-7

    # Started from its own steady state, without tracer, the tank converges at once, before the crystal size has
    # responded to the growth speed (d d43 / d speed = 40 µm). An unsettled derivative must not pass as a number.
    settled_state = [settled_uptake.diagnostics.ode_final_state[1:end-2]; 0.0; 4.0]
    undetermined = @test_logs (:warn, r"derivatives of a steady solve are undetermined") DI.derivative(
        trial_speed -> uptake_steady([3e5, trial_speed], settled_state).equilibrium.d43,
        gradient_forward_backend, 0.2)
    @test isnan(undetermined)
end

@testset "Steady gradient of a washed-out tank warns" begin
    # Seeds L0 ~ Uniform(10, 20) µm wash out with a clear feed while they grow: L = L0 + G t and
    # d43 = m4 / m3 with m_k = E[(L0 + G t)^k], so d d43 / d(G t) = 4 - 3 m4 m2 / m3^2 at the reported time.
    washout_problem = CrystallisationProblem(fixture_translation_model(speed = 0.02),
        fixture_seeded_conditions(concentration = 2.0, operation = fixture_msmpr()), (0.0, 1.0))
    washout_steady(speed) = solve(CrystallisationSteadyStateProblem(
        remake(washout_problem; p = [speed]); autonomous = true), MoM()).equilibrium
    remnant_gradient = @test_logs (:warn, r"crystalliser has washed out") DI.derivative(
        speed -> 1e6 * washout_steady(speed).d43, gradient_forward_backend, 0.02)
    remnant_time = washout_steady(0.02).t
    remnant_moment(order) = fixture_uniform_moment(order, 0.02e-6 * remnant_time)
    @test remnant_gradient ≈ (4 - 3 * remnant_moment(4) * remnant_moment(2) / remnant_moment(3)^2) *
        remnant_time rtol = 1e-6
end

@testset "Steady $(nameof(typeof(mesh_solver))) feed-concentration gradient with seeded feed" for mesh_solver in (
        FiniteVol(meshsize = 80, lmax = 80e-6), WENO(meshsize = 80, lmax = 80e-6))
    # The feed crystals leave a thin tail of densities up to the mesh end, far below the peak.
    feed_crystals = LogNormalInitialCrystals(mass_concentration = 0.3, d43 = 20e-6, geometric_std = 1.3)
    seeded_feed_model = CrystallisationModel(CrystallisationSystem(saturation_model = ConstantSolubility(1.0),
        crystal_density = 1000.0, volume_shape_factor = 1.0);
        growth = EmpiricalGrowth(growth_coefficient = 5e-9, growth_order = 1.5))
    function seeded_feed_values(feed_concentration; solve_settings...)
        feed_conditions = RunConditions(temperature = 293.15, concentration = 2.0, crystals = feed_crystals,
            operation = fixture_msmpr(inflow = 2.0 / 900.0,
                feed = CrystallisationFeed(concentration = feed_concentration, crystals = feed_crystals)))
        seeded_feed_problem = remake(CrystallisationProblem(seeded_feed_model, feed_conditions, (0.0, 1.0));
            p = typeof(feed_concentration)[5e-9, 1.5])
        steady = solve(CrystallisationSteadyStateProblem(seeded_feed_problem), mesh_solver; solve_settings...)
        return [steady.equilibrium.concentration, 1e6 * steady.equilibrium.d43, 1e6 * steady.equilibrium.d50q]
    end
    @test DI.derivative(seeded_feed_values, gradient_forward_backend, 2.5) ≈ DI.derivative(
        feed_concentration -> seeded_feed_values(feed_concentration; minimum_relaxation = 100 * 900.0),
        DI.AutoFiniteDifferences(FiniteDifferences.central_fdm(5, 1; max_range = 1e-2)), 2.5) rtol = 1e-6
end

@testset "Rate-kernel gradients (length growth, binary moment sources)" begin
    kernel_mesh = [0.5e-6, 1.0e-6, 2.0e-6]
    kernel_problem = CriSTool.DiscretisedProblem(CrystallisationProblem(CrystallisationModel(
            LysozymeSystem(saturation_model = ConstantSolubility(10.0));
            growth = EmpiricalLengthGrowth(Lref = 1e-6, growth_coefficient = 3e-8, growth_order = 1.4,
                size_dependence_coefficient = 0.45, size_dependence_exponent = 1.3)),
        RunConditions(temperature = 293.15, concentration = 10.0), (0.0, 1.0)),
        FiniteVol(meshsize = length(kernel_mesh), lmax = 3e-6))
    kernel_state = [zeros(length(kernel_mesh)); 15.0]
    function length_growth_objective(growth_values)
        growth_destination = similar(kernel_mesh, eltype(growth_values))
        CriSTool.growthrate!(growth_destination, EmpiricalLengthGrowth(3e-8, 1.4, 0.45, 1.3, 1e-6), growth_values,
            kernel_problem, kernel_state, 0.0, kernel_mesh)
        return sum([1.0, 2.0, 4.0] .* growth_destination) * 1e8
    end
    length_growth_point = [3e-8, 1.4, 0.45, 1.3]
    @test DI.gradient(length_growth_objective, gradient_forward_backend, length_growth_point) ≈
          DI.gradient(length_growth_objective, gradient_difference_backend, length_growth_point) rtol = 2e-4 atol = 2e-5

    kernel_rule = QMOMQuadrature([0.5e-6, 1.5e-6], [2.0, 3.0])
    aggregation_objective(kernel_values) = aggregation_moment_source(ConstantAggregation(0.0), kernel_values, kernel_rule, 3)[1]
    breakage_objective(kernel_values) = breakage_moment_source(EmpiricalBreakage(1.0, 0.0), kernel_values, kernel_rule, 3)[1]
    @test DI.gradient(aggregation_objective, gradient_forward_backend, [0.0]) ≈
          DI.gradient(aggregation_objective, gradient_difference_backend, [0.0]) rtol = 1e-4
    @test DI.gradient(breakage_objective, gradient_forward_backend, [0.0, 1.0]) ≈
          DI.gradient(breakage_objective, gradient_difference_backend, [0.0, 1.0]) rtol = 1e-4
end

@testset "Threaded experiments: ForwardDiff gradient identical to serial and to finite differences" begin
    gradient_times_by_experiment = [[0.0, 300.0, 1000.0], [0.0, 150.0, 600.0, 900.0], [0.0, 500.0]]
    threaded_experiments = [fixture_experiment((time = elapsed_times,
            concentration = fixture_translation_concentration.(elapsed_times; speed = true_speed)),
        fixture_seeded_conditions(); observables = (:concentration,), exp_id = experiment_index)
        for (experiment_index, (elapsed_times, true_speed)) in
            enumerate(zip(gradient_times_by_experiment, (0.008, 0.01, 0.012)))]
    serial_estimation = EstimationProblem(fixture_translation_model(), threaded_experiments;
        bounds = (growth = (speed = (0.001, 0.05),),))
    # The experiment threading that solve(...; parallel = EnsembleThreads()) gives a gradient optimiser.
    threaded_estimation = CriSTool._with_parallel(serial_estimation, EnsembleThreads())
    trial_speed = [0.015]
    serial_gradient = DI.gradient(trial -> loss(serial_estimation, trial), gradient_forward_backend, trial_speed)
    threaded_gradient = DI.gradient(trial -> loss(threaded_estimation, trial), gradient_forward_backend, trial_speed)
    @test threaded_gradient == serial_gradient
    @test !iszero(only(serial_gradient))
    difference_gradient = DI.gradient(trial -> loss(threaded_estimation, trial), gradient_difference_backend, trial_speed)
    @test threaded_gradient ≈ difference_gradient rtol = 1e-6
end
