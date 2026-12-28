# End-to-end simulation: model → conditions → problem → solve across every solver,
# checked against closed forms (rigid translation, constant-kernel
# aggregation, constant-rate breakage), mass balances and one frozen nonlinear
# regression. Small meshes and short horizons keep the file fast; each
# tolerance is justified next to its assertion.

# Shared helpers (prefix `simulate_` keeps them greppable).
simulate_translation_times = [0.0, 50.0, 100.0]
simulate_mesh_solvers = (FiniteVol(meshsize = 40, lmax = 40e-6), WENO(meshsize = 40, lmax = 40e-6))
# Raw length moment k of a mesh trajectory, per saved time.
simulate_mesh_moment(trajectory, mesh_solver, order) =
    vec(sum(trajectory.population.numberdensity .* mesh_solver.cell_centre .^ order; dims = 1)) .* mesh_solver.cell_dL
simulate_raw_moment(trajectory::CrystallisationSolution{<:QuadraturePopulation}, solver, order) =
    trajectory.population.moments[order + 1, :]
simulate_raw_moment(trajectory::CrystallisationSolution{<:MeshPopulation}, solver, order) =
    simulate_mesh_moment(trajectory, solver, order)
# Solve over exactly the saved span, as most checks below save at both ends.
simulate_saved_span(saveat) = (first(saveat), last(saveat))
simulate_solve(model, conditions, solver; saveat, problem_settings...) =
    solve(CrystallisationProblem(model, conditions, simulate_saved_span(saveat); problem_settings...), solver; saveat)

@testset "Translation closed form on every solver" begin
    # Constant G = 1e-8 m/s for 100 s shifts the uniform [10, 20] µm seed by
    # 1 µm; solute lost equals crystal mass gained.
    expected_concentration = fixture_translation_concentration.(simulate_translation_times)
    expected_d43 = fixture_translation_d43.(simulate_translation_times)
    concentration_drop = 20.0 - expected_concentration[end]   # ≈ 0.05 kg/m³
    # Moment methods are exact for constant growth: only ODE tolerance
    # (reltol ≤ 1e-7) remains. Mesh solvers conserve C + ρkv·µ3 exactly, so
    # the concentration drop equals their discrete solid gain. On 40 cells the
    # scheme smears the sharp-edged uniform seed, and the smeared population
    # holds more third moment than the rigidly shifted one: measured 3.5%
    # (FiniteVol) / 3.4% (WENO) excess on the drop, first order in ΔL (0.53% /
    # 0.45% at 160 cells, 0.075% / 0.055% at 640), and ≤ 5e-3 on d43. Asserted
    # with 1.4x / 3x margin; the 160-cell check below confirms convergence.
    for (solver, drop_rtol, d43_rtol) in ((MoM(), 1e-6, 1e-8), (QMOM(), 1e-5, 1e-6), (DQMOM(), 1e-5, 1e-6),
            (simulate_mesh_solvers[1], 5e-2, 1.5e-2), (simulate_mesh_solvers[2], 5e-2, 1.5e-2),
            (FiniteVol(meshsize = 160, lmax = 40e-6), 8e-3, 3e-3))
        translation_trajectory = simulate_solve(fixture_translation_model(), fixture_seeded_conditions(), solver;
            saveat = simulate_translation_times)
        @test maximum(abs.(translation_trajectory.concentration .- expected_concentration)) <=
              drop_rtol * concentration_drop
        @test translation_trajectory.d43 ≈ expected_d43 rtol = d43_rtol
        if solver isa QMOM
            # Every tracked raw moment follows µ0·E[(L + Gt)^k].
            seed_number = fixture_seed_mass / 1000.0 / fixture_uniform_moment(3)
            @test translation_trajectory.population.moments[:, end] ≈
                  [seed_number * fixture_uniform_moment(order, 1e-6) for order in 0:5] rtol = 1e-6
        elseif solver isa DQMOM
            # Characteristics: nodes move by G·t = 1 µm, weights are constant.
            translation_rules = quadrature(translation_trajectory)
            @test translation_rules[end].nodes ≈ translation_rules[1].nodes .+ 1e-6 rtol = 1e-6
            @test translation_rules[end].weights ≈ translation_rules[1].weights rtol = 1e-8
        end
    end

    # Dense output is opt-in: solution(t) interpolates between the saved times
    # and still matches the closed form (moment methods: ODE tolerance; the
    # 40-cell mesh: its discretisation error, as above).
    translation_problem_dense = CrystallisationProblem(fixture_translation_model(), fixture_seeded_conditions(),
        (0.0, 100.0))
    for (dense_solver, dense_rtol) in ((MoM(), 1e-8), (DQMOM(), 1e-6), (simulate_mesh_solvers[1], 1.5e-2))
        dense_trajectory = solve(translation_problem_dense, dense_solver; saveat = [0.0, 100.0], dense = true)
        @test dense_trajectory.t == [0.0, 100.0]
        @test dense_trajectory(37.5, :d43) ≈ fixture_translation_d43(37.5) rtol = dense_rtol
        @test dense_trajectory(37.5).t == [37.5]
    end
    # A dense solve saves at the times the non-dense solve with the same saveat
    # saves, including after an early MaxIters stop.
    for (parity_saveat, parity_options) in (([0.0, 50.0], (;)), ([25.0, 100.0], (;)), (30.0, (;)),
            ([0.0, 50.0], (; maxiters = 3)), (30.0, (; maxiters = 3)))
        saved_only = solve(translation_problem_dense, MoM(); saveat = parity_saveat, parity_options...)
        saved_dense = solve(translation_problem_dense, MoM(); saveat = parity_saveat, parity_options..., dense = true)
        @test saved_dense.t == saved_only.t
        @test saved_dense.retcode === saved_only.retcode
    end
    # Steps and spans whose save grid rounds differently when it is built from t0 instead of t0 + step.
    for (rounding_span, rounding_step, rounding_options) in (((0.7, 1000.0), 0.1, (; maxiters = 3)),
            ((0.3, 10.200000000000001), 0.3, (;)), ((0.0, 7.7700000000000005), 0.01, (;)))
        rounding_problem = remake(translation_problem_dense; tspan = rounding_span)
        rounding_times = map((false, true)) do keep_dense
            solve(rounding_problem, MoM(); saveat = rounding_step, rounding_options..., dense = keep_dense).t
        end
        @test rounding_times[1] == rounding_times[2]
    end
    # A step saveat keeps the last state an interrupted solve reached; a list of times does not add one.
    # The reached state is on the closed form: µ1 = µ0 (15 µm + G t) for the uniform [10, 20] µm seed.
    for keep_dense in (false, true)
        interrupted_step = solve(translation_problem_dense, MoM(); saveat = 30.0, maxiters = 3,
            dense = keep_dense)
        reached_time = interrupted_step.t[end]
        @test interrupted_step.t[1] == 0.0 && 0.0 < reached_time < 30.0
        reached_moments = interrupted_step[:moments][:, end]
        @test reached_moments[2] / reached_moments[1] ≈ 15e-6 + 1e-8 * reached_time rtol = 1e-9
        @test solve(translation_problem_dense, MoM(); saveat = [0.0, 50.0], maxiters = 3,
            dense = keep_dense).t == [0.0]
    end
    dense_moments = solve(translation_problem_dense, MoM(); dense = true)
    @test dense_moments(37.5, :concentration) ≈ fixture_translation_concentration(37.5) rtol = 1e-9
    # Interpolated moments agree with a solve that saves at the same time.
    @test dense_moments(37.5, :moments) ≈
          vec(observable_values(solve(translation_problem_dense, MoM(); saveat = [37.5]), :moments)) rtol = 1e-6
    @test_throws ArgumentError dense_moments(150.0)
    # Without dense = true only the saved times exist.
    @test_throws ArgumentError solve(translation_problem_dense, MoM(); saveat = [0.0, 100.0])(37.5)

    # Replacing the kinetic values with remake takes effect: doubling the speed
    # doubles the shift (closed form at 2 µm), and the problem's own values are kept.
    translation_problem = CrystallisationProblem(fixture_translation_model(), fixture_seeded_conditions(), (0.0, 100.0))
    remade_trajectory = solve(remake(translation_problem; p = [0.02]), MoM(); saveat = [0.0, 100.0])
    @test remade_trajectory.concentration[end] ≈ fixture_translation_concentration(100.0; speed = 0.02) rtol = 1e-9
    @test solve(translation_problem, MoM(); saveat = [0.0, 100.0]).concentration[end] ≈ expected_concentration[end] rtol = 1e-9
    @test collect(kinetic_parameter_vector(translation_problem)) == [0.01]
    @test_throws ArgumentError remake(translation_problem; p = [0.01, 0.0])
    # A step saveat saves t0, every step and tf, as in OrdinaryDiffEq.
    @test solve(translation_problem, MoM(); saveat = 40.0).t == [0.0, 40.0, 80.0, 100.0]
    # Named access reads the same trajectories as the fields.
    @test remade_trajectory[:concentration] == remade_trajectory.concentration
    @test remade_trajectory[:d43] == remade_trajectory.d43
    @test remade_trajectory.retcode == ReturnCode.Success && successful_retcode(remade_trajectory)
end

@testset "Seed descriptions become solver states" begin
    lognormal_seed = LogNormalInitialCrystals(mass_concentration = 0.25, d43 = 12e-6, geometric_std = 1.25)
    gaussian_seed = GaussianInitialCrystals(mass_concentration = 0.25, d43 = 12e-6, standard_deviation = 2e-6)
    # Moment and quadrature states reproduce the requested mass (rho·kv = 1000)
    # and d43 to roundoff. The 1 µm mesh conserves the exact cell-integrated
    # volume, so the centre-rule µ3 used here differs by the midpoint error
    # ~(ΔL/L)²/4 ≈ 2e-3 (asserted 5e-3); d43 is resolved to the 5% cell width.
    for seed_description in (lognormal_seed, gaussian_seed)
        for (solver, mass_rtol, d43_rtol) in ((MoM(), 1e-12, 1e-12), (QMOM(), 1e-10, 1e-10), (DQMOM(), 1e-10, 1e-10),
                (simulate_mesh_solvers[1], 5e-3, 5e-2), (simulate_mesh_solvers[2], 5e-3, 5e-2))
            # Zero speed keeps the compiled translation RHS but freezes the seed.
            seeded_problem = CrystallisationProblem(fixture_translation_model(speed = 0.0),
                RunConditions(temperature = 293.15, concentration = 20.0, crystals = seed_description), (0.0, 1.0))
            seeded_start = solve(seeded_problem, solver; saveat = [0.0, 1.0])
            seeded_mass = solver isa MoM ? 1000.0 * CriSTool.DiscretisedProblem(seeded_problem, solver).initial_population[4] :
                          1000.0 * first(simulate_raw_moment(seeded_start, solver, 3))
            @test seeded_mass ≈ 0.25 rtol = mass_rtol
            @test seeded_start.d43 ≈ [12e-6, 12e-6] rtol = d43_rtol
            @test seeded_start.concentration == [20.0, 20.0]
        end
    end

    # A volume-weighted lognormal is the number lognormal shifted by 3σ² in
    # log space; both give the same state. Uniform volume weighting on
    # [10, 20] µm has d43 = 15 µm exactly.
    number_seed = DistributionInitialCrystals(LogNormal(log(12e-6), 0.2); mass_concentration = 0.25)
    volume_seed = DistributionInitialCrystals(LogNormal(log(12e-6) + 3 * 0.2^2, 0.2);
        mass_concentration = 0.25, weighting = VolumeWeighted())
    @test number_weighted(volume_seed).distribution == number_seed.distribution
    @test number_weighted(volume_seed).weighting === NumberWeighted()
    @test number_weighted(number_seed) === number_seed
    @test_throws TypeError DistributionInitialCrystals(LogNormal(log(12e-6), 0.2);
        mass_concentration = 0.25, weighting = :volume)
    distribution_conditions(seed_description) = RunConditions(temperature = 293.15, concentration = 20.0, crystals = seed_description)
    distribution_population(seed_description) = CriSTool.DiscretisedProblem(CrystallisationProblem(
        fixture_translation_model(), distribution_conditions(seed_description), (0.0, 1.0)), MoM()).initial_population
    @test distribution_population(number_seed) ≈ distribution_population(volume_seed) rtol = 1e-12
    @test DistributionInitialCrystals(Uniform(10e-6, 20e-6); mass_concentration = 0.25, weighting = VolumeWeighted()).d43 ≈
          15e-6 rtol = 1e-9

    # Every entry point resolves a seed the same way: the state built directly
    # from a parametric seed equals the one the model path stores, on a mesh
    # (cell integrals) and for moments.
    for solver in (simulate_mesh_solvers[1], MoM())
        unseeded_problem = CrystallisationProblem(fixture_translation_model(),
            RunConditions(temperature = 293.15, concentration = 20.0), (0.0, 1.0))
        @test initial_state_from_characteristics(unseeded_problem, solver, lognormal_seed) ==
              CriSTool._get_initial_state(CriSTool.DiscretisedProblem(CrystallisationProblem(fixture_translation_model(),
                  distribution_conditions(lognormal_seed), (0.0, 1.0)), solver))
    end

    # A single save time returns the initial state on every moment solver.
    single_save_start = simulate_solve(fixture_translation_model(), fixture_seeded_conditions(), QMOM(); saveat = [0.0])
    @test single_save_start.t == [0.0]
    @test single_save_start.concentration == [20.0]
    @test single_save_start.d43 ≈ [fixture_translation_d43(0.0)] rtol = 1e-10

    # An empty seed (zero mass) is a valid empty population.
    empty_seed_start = simulate_solve(fixture_translation_model(), RunConditions(temperature = 293.15, concentration = 18.0,
        crystals = LogNormalInitialCrystals(mass_concentration = 0.0, d43 = 0.0, geometric_std = 1.25)), MoM();
        saveat = [0.0, 10.0])
    @test empty_seed_start.concentration == [18.0, 18.0]
end

@testset "Aggregation and breakage closed forms" begin
    # Constant aggregation kernel K and constant breakage selection S with
    # uniform-in-volume binary daughters give the logistic number balance
    #   dµ0/dt = S µ0 - (K/2) µ0²  →  µ0(t) = µ0 e^{St} / (1 + (K µ0/2S)(e^{St} - 1)),
    # while both events conserve crystal volume (µ3) and, with zero growth,
    # the solute. K µ0/2S = 0.5 here, so a sign error in either term moves
    # µ0(100 s) far from the 1.46 µ0 closed form. One combined model keeps the
    # compile cost to one RHS per solver.
    aggregation_kernel = 1.5e-13
    breakage_selection = 0.01
    event_model = CrystallisationModel(fixture_system;
        growth = fixture_constant_growth(speed = 0.0),
        aggregation = ConstantAggregation(log10_aggregation_coefficient = log10(aggregation_kernel)),
        breakage = EmpiricalBreakage(breakage_coefficient = breakage_selection, breakage_size_exponent = 0.0))
    logistic_number(initial_number, elapsed_time) = initial_number * exp(breakage_selection * elapsed_time) /
        (1 + aggregation_kernel * initial_number / (2 * breakage_selection) * expm1(breakage_selection * elapsed_time))
    # Quadrature closures are exact for constant kernels (ODE tolerance only;
    # measured ≤ 2e-8). The 40-cell fixed-pivot mesh conserves number per
    # event exactly but loses aggregates beyond lmax and carries the O(ΔL)
    # breakage volume error checked in test_numerics.jl: measured µ0 3e-5,
    # µ3 6e-3.
    for (solver, number_rtol, volume_rtol) in ((QMOM(), 1e-6, 1e-7), (DQMOM(), 1e-6, 1e-7),
            (simulate_mesh_solvers[1], 2e-4, 2e-2))
        event_trajectory = simulate_solve(event_model, fixture_seeded_conditions(), solver; saveat = simulate_translation_times)
        event_number = simulate_raw_moment(event_trajectory, solver, 0)
        @test event_number ≈ logistic_number.(event_number[1], simulate_translation_times) rtol = number_rtol
        @test simulate_raw_moment(event_trajectory, solver, 3) ≈ fill(fixture_seed_mass / 1000.0, 3) rtol = volume_rtol
        @test event_trajectory.concentration == fill(20.0, 3)
    end
end

@testset "QMOM solve survives an unrealisable Runge-Kutta stage" begin
    # Constant kernel K = 1.5e-13 m³/s on the uniform seed, µ0 = 2.5e-4 /
    # 3.75e-15 = 6.667e10 /m³: µ0(t) = µ0 / (1 + K µ0 t/2) halves in 200 s.
    # Growth at 1e-8 m/s moves mass from solute to crystals, C + ρkv·µ3 = 20.25.
    stage_horizon = 200.0
    stage_problem = CrystallisationProblem(CrystallisationModel(fixture_system; growth = fixture_constant_growth(),
            aggregation = ConstantAggregation(log10_aggregation_coefficient = log10(1.5e-13))),
        fixture_seeded_conditions(), (0.0, stage_horizon))
    # The first trial step spans the horizon, and SSPRK43's second stage is the
    # half Euler step u0 + dt/2 f(u0). It lies outside the realisable set, so
    # the solve must evaluate the rank-one fallback before rejecting the step.
    stage_odeproblem = first(crystallisation_odeproblem(stage_problem, QMOM()))
    initial_rates = stage_odeproblem.f(stage_odeproblem.u0, stage_odeproblem.p, 0.0)
    half_euler_moments = collect(stage_odeproblem.u0 + stage_horizon / 2 * initial_rates)[1:6]
    @test_throws ArgumentError invert_moments(half_euler_moments, QMOM())

    stage_trajectory = solve(stage_problem, QMOM(); saveat = [0.0, stage_horizon], alg = SSPRK43(),
        dt = stage_horizon)
    @test successful_retcode(stage_trajectory)
    # ODE tolerance only (reltol 1e-7): measured 6e-8.
    @test stage_trajectory.population.moments[1, :] ≈ [2.0e11 / 3, 1.0e11 / 3] rtol = 1e-6
    # A linear invariant of the moment equations, kept to roundoff.
    @test stage_trajectory.concentration .+ 1000.0 .* stage_trajectory.population.moments[4, :] ≈
          [20.25, 20.25] rtol = 1e-12
end

@testset "QMOM keeps a rank-deficient population under nonlinear growth" begin
    # Two atoms (10, 20 µm, 1e10 /m³ each) in six moments are a deflated
    # rule. Size-independent growth G(C) translates both rigidly: weights and
    # the 10 µm spacing are invariant and C + ρkv·µ3 = 20 + 1000·1e10·(10³ +
    # 20³)·1e-18 = 20.09. Integration error must not make the saved moments
    # unrealizable (G varies with C, so Tsit5 is not exact here).
    two_atom_nodes = [10e-6, 20e-6]
    two_atom_weights = [1e10, 1e10]
    two_atom_model = CrystallisationModel(fixture_system;
        growth = EmpiricalGrowth(growth_coefficient = 1e-8, growth_order = 2.0))
    # No seed description yields two atoms, so the raw moments replace the
    # population block of the solve-time problem.
    two_atom_configured = CrystallisationProblem(two_atom_model, RunConditions(temperature = 293.15, concentration = 20.0),
        (0.0, 200.0))
    two_atom_problem = CriSTool._problem_with_initial_values(CriSTool.DiscretisedProblem(two_atom_configured, QMOM()),
        [sum(two_atom_weights .* two_atom_nodes .^ order) for order in 0:5], (; concentration = 20.0))
    two_atom_trajectory = CriSTool._solve_discretised(two_atom_problem, two_atom_configured.tspan,
        two_atom_configured.p; saveat = collect(0.0:20.0:200.0))
    two_atom_rules = quadrature(two_atom_trajectory)
    @test all(rule -> rule.active_nodes == 2, two_atom_rules)
    @test all(rule -> isapprox(sort(rule.weights), two_atom_weights; rtol = 1e-6), two_atom_rules)
    @test all(rule -> isapprox(-(extrema(rule.nodes)...), -10e-6; rtol = 1e-6), two_atom_rules)
    @test two_atom_trajectory.concentration .+ 1000.0 .* two_atom_trajectory.population.moments[4, :] ≈
          fill(20.09, length(two_atom_trajectory.t)) rtol = 1e-12
    # The atoms did move: C fell, so the measure is not frozen.
    @test two_atom_trajectory.concentration[end] < 19.99
end

@testset "Dissolution to extinction conserves solute" begin
    # C = 5 < C_sat = 10: the 0.25 kg/m³ seed dissolves completely within
    # seconds and cannot regrow (5.25 < 10), so the closed-form end state is
    # an empty population at C = 5 + 0.25.
    extinction_model = CrystallisationModel(fixture_system;
        growth = EmpiricalGrowth(growth_coefficient = 1e-8, growth_order = 1.0),
        dissolution = ArrheniusDissolution(dissolution_coefficient = 1e-6, activation_energy = 0.0, dissolution_order = 1.0))
    extinction_conditions = fixture_seeded_conditions(concentration = 5.0)
    extinction_problem(end_time; solid_mass_concentration_threshold = 5e-4) = CrystallisationProblem(
        extinction_model, extinction_conditions, (0.0, end_time); solid_mass_concentration_threshold)
    moment_extinction(end_time) = solve(extinction_problem(end_time), MoM(); saveat = [0.0, end_time])
    moment_extinction_trajectory = moment_extinction(60.0)
    @test moment_extinction_trajectory.concentration[end] ≈ 5.25 rtol = 1e-10
    # The moment state is reset to an exactly empty population.
    @test all(iszero, moment_extinction_trajectory.final_state[1:5])
    @test moment_extinction_trajectory.d43[end] == 0.0

    # QMOM nodes translate with G < 0; a node reaching L = 0 carries no
    # volume, so removing it changes only µ0 and never C + ρkv·µ3 (5 + 0.25
    # at every saved time, roundoff only). |G| ≤ 1e-6·(1 - 5/10) = 5e-7 m/s,
    # so at 10 s every crystal is still above 5 µm: up to then both moment
    # solvers integrate the same exact translation and agree to ODE tolerance.
    # Extinction happens either through the solid-mass threshold (5e-4) or,
    # with the default 1e-12 threshold, through the last node's removal.
    for extinction_threshold in (5e-4, 1e-12)
        quadrature_extinction = solve(extinction_problem(60.0; solid_mass_concentration_threshold = extinction_threshold),
            QMOM(); saveat = [0.0, 10.0, 30.0, 60.0])
        @test quadrature_extinction.concentration[end] ≈ 5.25 rtol = 1e-12
        @test quadrature_extinction.concentration .+ 1000.0 .* quadrature_extinction.population.moments[4, :] ≈
              fill(5.25, length(quadrature_extinction.t)) rtol = 1e-12
        @test all(iszero, quadrature_extinction.final_state[1:6])
        @test quadrature_extinction.concentration[findfirst(==(10.0), quadrature_extinction.t)] ≈
              moment_extinction(10.0).concentration[end] rtol = 1e-7
        # Without nucleation dissolution only removes nodes, one at a time.
        active_node_counts = [rule.active_nodes for rule in quadrature(quadrature_extinction)]
        @test active_node_counts[1] == 3 && active_node_counts[end] == 0
        @test all(diff(active_node_counts) .<= 0)
    end

    # Mesh solvers take the solute from the exact discrete change of the
    # cell-centre third moment plus the crystal volume crossing the size
    # boundaries at face size (zero at lmin = 0), so C + ρkv·µ3 is a linear
    # invariant of the RHS: Runge-Kutta steps preserve it to round-off
    # (measured ≤ 3e-14 relative; 1e-11 allows accumulation over the steps).
    # The inventory is the seed as projected on the 40 cells (0.24975, not
    # 0.25 kg/m³), and at 60 s the first-order tail still holds ≤ 1.2e-5
    # kg/m³, so C itself is within 0.2% of the seed mass of 5.25 (measured 0.1%).
    for mesh_solver in simulate_mesh_solvers
        mesh_extinction = solve(extinction_problem(60.0), mesh_solver; saveat = [0.0, 30.0, 60.0])
        mesh_inventory = mesh_extinction.concentration .+
                         1000.0 .* simulate_mesh_moment(mesh_extinction, mesh_solver, 3)
        @test mesh_inventory ≈ fill(mesh_inventory[1], 3) rtol = 1e-11
        @test abs(mesh_extinction.concentration[end] - 5.25) <= 2e-3 * fixture_seed_mass
    end
    # DQMOM cannot drop a node, so the solve stops at the first node's
    # boundary crossing (inside the run, where the other solvers report
    # extinction) with a failure retcode, keeping the trajectory up to it.
    dqmom_extinction = @test_logs (:warn, r"use QMOM, FiniteVol or WENO") match_mode = :any simulate_solve(
        extinction_model, extinction_conditions, DQMOM(); saveat = [0.0, 60.0])
    @test dqmom_extinction.retcode == ReturnCode.Failure
    @test !successful_retcode(dqmom_extinction)
    @test 0.0 < dqmom_extinction.t[end] < 60.0
    # The last state is at the boundary: the smallest node has dissolved to L = 0
    # (the seed nodes start at several µm), and solute + crystal mass is conserved.
    @test minimum(dqmom_extinction.population.nodes[:, end]) < 1e-9
    @test dqmom_extinction.concentration .+ 1000.0 .* dqmom_extinction.population.moments[4, :] ≈
          fill(5.25, length(dqmom_extinction.t)) rtol = 1e-6
    # A dense solve keeps the same saved times, ending at the crossing.
    dense_extinction = solve(CrystallisationProblem(extinction_model, extinction_conditions, (0.0, 60.0)), DQMOM();
        saveat = [0.0, 60.0], dense = true)
    @test dense_extinction.t == dqmom_extinction.t
    @test dense_extinction.retcode == ReturnCode.Failure
end

@testset "Mesh nucleation and growth conserve solute" begin
    # Supersaturated growth (G = 1e-8 m/s at S = 2) with constant nucleation
    # B = 1e10 #/m³/s inserting nuclei at L = 0. Over 60 s no crystal reaches
    # lmax = 40 µm and nothing crosses lmin = 0 with volume, so total solute
    # C + ρkv·µ3 (cell-centre µ3) is invariant. The former continuous
    # 3ρkv·G·µ2 coupling ignored the nuclei and the cell-to-cell volume steps
    # and drifted by 7e-5 of the inventory (4.7% of the solute consumed); the
    # flux-consistent coupling holds it to round-off (measured ≤ 7e-16;
    # 1e-11 as in the extinction check, still 1e-8 of the solute consumed).
    growing_model = CrystallisationModel(fixture_system;
        nucleation = fixture_constant_nucleation(birth_rate = 1e10),
        growth = EmpiricalGrowth(growth_coefficient = 1e-8, growth_order = 1.0))
    for mesh_solver in simulate_mesh_solvers
        growing_trajectory = simulate_solve(growing_model, fixture_seeded_conditions(concentration = 20.0), mesh_solver;
            saveat = [0.0, 30.0, 60.0])
        growing_inventory = growing_trajectory.concentration .+
                            1000.0 .* simulate_mesh_moment(growing_trajectory, mesh_solver, 3)
        # Guard against a vacuous invariant: solute is really consumed.
        @test growing_trajectory.concentration[end] < 20.0 - 0.02
        @test growing_inventory ≈ fill(growing_inventory[1], 3) rtol = 1e-11
    end
end

@testset "Frozen nonlinear lysozyme regression" begin
    # Frozen 2026-10 from MoM (reltol 1e-10) for the README CNT + empirical
    # growth model at 18 kg/m³, 293.15 K. The t = 7200 s value matches the
    # independently frozen WENO-era fixture (11.017412693766), so these
    # numbers guard nonlinear nucleation-growth kinetics end to end.
    lysozyme_times = [0.0, 3600.0, 7200.0]
    lysozyme_trajectory = simulate_solve(fixture_lysozyme_model, fixture_lysozyme_conditions, MoM(); saveat = lysozyme_times)
    @test lysozyme_trajectory.concentration ≈ [18.0, 16.03303066517201, 11.017412694123134] rtol = 1e-7
    @test lysozyme_trajectory.d43[2:3] ≈ [1.102526806574247e-5, 1.5618879025512232e-5] rtol = 1e-6
    # Moment closure identity: (µ0, µ1, µ2, C) is closed, so tracking only
    # µ0..µ2 gives the same concentration; d43 needs µ4 and is NaN without it.
    closure_trajectory = simulate_solve(fixture_lysozyme_model, fixture_lysozyme_conditions, MoM(nmoments = 2);
        saveat = lysozyme_times)
    @test closure_trajectory.concentration ≈ lysozyme_trajectory.concentration rtol = 1e-8
    @test all(isnan, closure_trajectory.d43)
end

# Tutorial-4 style custom pieces: a temperature-linear solubility and a
# smooth linear-in-supersaturation growth law (no deadband).
struct SimulateLinearSolubility <: CriSTool.AbstractSolubilityModel
    slope_per_kelvin::Float64
    intercept::Float64
end
CriSTool.saturation_concentration(solubility::SimulateLinearSolubility, temperature_profile, elapsed_time) =
    solubility.slope_per_kelvin * (CriSTool.temperature(temperature_profile, elapsed_time) - 273.15) + solubility.intercept

struct SimulateLinearGrowth{T <: Real} <: AbstractScalarGrowthFunction
    linear_growth_coefficient::T
end
CriSTool.growthrate(::SimulateLinearGrowth, kinetic_parameters, configured_run, ode_state, elapsed_time) =
    kinetic_parameters[1] * (supersaturation(configured_run, ode_state, elapsed_time) - 1)

@testset "Custom solubility, kinetic law and solvent species" begin
    custom_solubility = SimulateLinearSolubility(0.25, 2.0)
    # Hand value at 303.15 K: 0.25·30 + 2 = 9.5 kg/m³.
    @test saturation_concentration(custom_solubility, ConstantTemperature(303.15), 0.0) == 9.5
    custom_system = CrystallisationSystem(saturation_model = custom_solubility, crystal_density = 1000.0, volume_shape_factor = 1.0)
    custom_model = CrystallisationModel(custom_system;
        growth = SimulateLinearGrowth(1e-5))
    # Extra species: d(tracer)/dt = -1e4·G, so tracer(t) = 1 - 1e4·∫G dt, and
    # ∫G dt is exactly the shift of the mean length d10 = µ1/µ0 (no nucleation).
    tracer_dynamics = (configured_run, ode_state, elapsed_time, growth_rate) -> begin
        default_rates = default_solvent_dynamics(configured_run, ode_state, elapsed_time, growth_rate)
        (; concentration = default_rates[1], tracer = -1e4 * growth_rate)
    end
    custom_conditions = RunConditions(temperature = 303.15, concentration = 10.0, solvent = (; tracer = 1.0),
        crystals = fixture_uniform_seed())
    custom_problem = CrystallisationProblem(custom_model, custom_conditions, (0.0, 400.0); solvent_dynamics = tracer_dynamics)
    custom_trajectory = solve(custom_problem, MoM(); saveat = [0.0, 50.0, 400.0])
    # dC/dt ≈ -3ρkv·k·µ2·(C/9.5 - 1) gives a relaxation time ≲ 20 s, so after
    # 400 s the solute sits at the custom solubility (residual ~e^{-20}).
    @test custom_trajectory.concentration[end] ≈ 9.5 rtol = 1e-6
    @test observable_values(custom_trajectory, :tracer) ≈
          1.0 .- 1e4 .* (custom_trajectory.d10 .- custom_trajectory.d10[1]) rtol = 1e-6
    @test custom_trajectory[:tracer] == observable_values(custom_trajectory, :tracer)
    @test_throws ArgumentError observable_values(custom_trajectory, :unknown_species)
    @test_throws ArgumentError custom_trajectory[:unknown_species]

    # Extra material properties reach callable laws through the context:
    # a speed stored on the system reproduces the translation closed form,
    # and a law requiring an absent property is rejected up front.
    property_system = CrystallisationSystem(saturation_model = ConstantSolubility(10.0), crystal_density = 1000.0,
        volume_shape_factor = 1.0, properties = (; seed_translation_speed = 1e-8))
    property_growth(required_names) = CallableGrowth((rate_values, rate_context) -> system_properties(rate_context).seed_translation_speed;
        parameters = (;), required = required_names)
    property_trajectory = simulate_solve(CrystallisationModel(property_system;
        growth = property_growth((:seed_translation_speed,))), fixture_seeded_conditions(), MoM(); saveat = [0.0, 100.0])
    @test property_trajectory.concentration[end] ≈ fixture_translation_concentration(100.0) rtol = 1e-9
    propertyless_model = CrystallisationModel(fixture_system;
        growth = property_growth((:seed_translation_speed,)))
    @test_throws ArgumentError CrystallisationProblem(propertyless_model, fixture_seeded_conditions(), (0.0, 1.0))

    # Solvent dynamics also apply to an empty population: a constant rate of
    # -1 kg/m³/s over 2 s, integrated with fixed Runge-Kutta steps, is exact.
    draining_problem = CrystallisationProblem(fixture_translation_model(speed = 0.0),
        RunConditions(temperature = 293.15, concentration = 20.0), (0.0, 2.0);
        solvent_dynamics = (configured_run, ode_state, elapsed_time, growth_rate) -> (; concentration = -1.0))
    euler_options(iteration_budget) = (; dt = 0.25, adaptive = false, maxiters = iteration_budget)
    drained_trajectory = solve(draining_problem, MoM(); saveat = [0.0, 2.0], alg = Tsit5(),
        euler_options(8)...)
    @test drained_trajectory.retcode == ReturnCode.Success
    @test drained_trajectory.concentration ≈ [20.0, 18.0] atol = 1e-12
    # Eight steps are needed; a budget of four fails and is reported, not thrown.
    starved_trajectory = solve(draining_problem, MoM(); saveat = [0.0, 2.0], alg = Tsit5(),
        euler_options(4)...)
    @test starved_trajectory.retcode == ReturnCode.MaxIters
    @test !successful_retcode(starved_trajectory)
    # Options owned by the package are refused instead of silently overridden.
    @test_throws ArgumentError solve(draining_problem, MoM(); saveat = [0.0, 2.0], save_idxs = [1])
    # The removed solve_options names its replacement, and a misspelt keyword is not ignored.
    @test_throws "plain keywords" solve(draining_problem, MoM(); solve_options = (; dtmax = 0.1))
    @test_throws "reltoll" solve(draining_problem, MoM(); reltoll = 1e-3)
end

@testset "Mesh solvers cap each step at the CFL option" begin
    # Empty population at C = 2 > C_sat = 1: the exact solution is constant,
    # so error control alone would take huge steps. With 10 µm cells and
    # |G| = 1 µm/s the cap is cfl·10 s: 5 s by default.
    cfl_system = CrystallisationSystem(saturation_model = ConstantSolubility(1.0), crystal_density = 1000.0, volume_shape_factor = 1.0)
    cfl_conditions = RunConditions(temperature = 293.15, concentration = 2.0)
    cfl_problem_of(growth; horizon = 100.0) =
        CrystallisationProblem(CrystallisationModel(cfl_system; growth), cfl_conditions, (0.0, horizon))
    accepted_times = Float64[]
    step_observer = CriSTool.DiscreteCallback((ode_state, elapsed_time, integrator) -> true,
        integrator -> push!(accepted_times, integrator.t); save_positions = (false, false))
    # Largest accepted step of any solve that runs `observed_solve`; each solve starts at time zero.
    function largest_accepted_step(observed_solve)
        empty!(accepted_times)
        observed_solve()
        return maximum(max.(diff([0.0; accepted_times]), 0.0))
    end
    for mesh_type in (FiniteVol, WENO), transport_speed in (1.0, -1.0)
        cfl_problem = cfl_problem_of(fixture_constant_growth(speed = transport_speed))
        timestepping_algorithm = transport_speed < 0 ? SSPRK43() : nothing
        observed_step(; cfl_setting = (;), step_options...) = largest_accepted_step() do
            cfl_trajectory = solve(cfl_problem, mesh_type(; meshsize = 10, lmax = 100e-6, timestepping_algorithm, cfl_setting...);
                saveat = [0.0, 100.0], callback_factory = odeproblem -> step_observer, step_options...)
            @test cfl_trajectory.concentration == [2.0, 2.0]
        end
        @test observed_step() ≈ 5.0
        @test observed_step(cfl_setting = (; cfl = 0.9)) ≈ 9.0
        # A tighter user dtmax wins; it must not leak into the next solve.
        @test observed_step(dtmax = 2.0) ≈ 2.0
        @test observed_step() ≈ 5.0
        # A fixed user dt larger than the cap is still capped.
        @test observed_step(adaptive = false, dt = 50.0) ≈ 5.0
        # An ordinary callback is added to the limit; an empty CallbackSet and cfl = Inf remove it.
        @test observed_step(callback = step_observer) ≈ 5.0
        @test observed_step(callback = CriSTool.CallbackSet()) > 20.0
        @test observed_step(cfl_setting = (; cfl = Inf)) > 20.0
        @test observed_step(callback = CriSTool.CallbackSet(), dtmax = 2.0) ≈ 2.0
        for rejected_cfl in (0.0, -0.5, NaN)
            @test_throws "cfl must be positive" solve(cfl_problem, mesh_type(meshsize = 10, cfl = rejected_cfl))
        end
    end
    # Length-dependent G = 2 µm/s · L/10 µm peaks at the last centre (95 µm):
    # Gmax = 19 µm/s, cap 5/19 s.
    length_cfl_problem = cfl_problem_of(CallableLengthGrowth((rate_values, rate_context, crystal_length) ->
        rate_values.speed * 1e-6 * 2 * crystal_length / 10e-6; parameters = (; speed = 1.0)); horizon = 10.0)
    for mesh_type in (FiniteVol, WENO)
        @test maximum(diff(solve(length_cfl_problem, mesh_type(meshsize = 10, lmax = 100e-6)).t)) ≈ 5 / 19
    end

    # Growth 1e-8 (C / 10 - 1) m/s that slows as the solute runs out: every step obeys the cap at its own start.
    slowing_solver = FiniteVol(meshsize = 200, lmax = 50e-6, abstol = 1e6)
    slowing_cfl_numbers(; solve_options...) = (slowing_trajectory = solve(CrystallisationProblem(CrystallisationModel(fixture_system;
                growth = EmpiricalGrowth(growth_coefficient = 1e-8, growth_order = 1.0)), fixture_seeded_conditions(), (0.0, 3000.0)),
            slowing_solver; solve_options...);
        1e-8 .* (slowing_trajectory.concentration[1:(end - 1)] ./ 10.0 .- 1) .* diff(slowing_trajectory.t) ./ 0.25e-6)
    @test 0.49 < maximum(slowing_cfl_numbers()) <= 0.5 + 1e-9
    @test maximum(slowing_cfl_numbers(callback = CriSTool.CallbackSet())) > 0.6

    # Ensembles, estimation, predictions and steady solves treat the option the same way.
    ensemble_cfl_problem = cfl_problem_of(fixture_constant_growth(speed = 1.0))
    observed_solver = FiniteVol(meshsize = 10, lmax = 100e-6)
    observing_options = (; callback_factory = odeproblem -> step_observer)
    cfl_experiment = CrystallisationExperiment(observables = (concentration = Observable(time = [0.0, 100.0],
        mean = [2.0, 2.0], variance = [0.01, 0.01]),), conditions = cfl_conditions, exp_id = 1)
    solve_by_ensemble(; options...) = solve(EnsembleProblem(ensemble_cfl_problem), observed_solver, EnsembleSerial();
        trajectories = 2, options...)
    solve_by_loss(; options...) = loss(EstimationProblem(ensemble_cfl_problem.model, [cfl_experiment];
        bounds = (growth = (speed = (0.5, 2.0),),), solver = observed_solver, options...), [1.0])
    solve_by_predict(; options...) = predict(ensemble_cfl_problem.model, [cfl_experiment],
        ParameterSamples(growth = (speed = [1.0],)); solver = observed_solver, parallel = EnsembleSerial(), options...)
    for solve_route in (solve_by_ensemble, solve_by_loss, solve_by_predict)
        @test largest_accepted_step(() -> solve_route(; observing_options...)) ≈ 5.0
        @test largest_accepted_step(() -> solve_route(; observing_options..., callback = CriSTool.CallbackSet())) > 20.0
    end
    # Steady tank with G = 0.2 µm/s on 0.5 µm cells: cap 1.25 s, below the hydraulic bound tau / 4 = 2.5 s.
    steady_cfl_problem = CrystallisationSteadyStateProblem(CrystallisationProblem(steady_feedback_model(),
        steady_feedback_conditions(), (0.0, 1.0)); autonomous = true)
    solve_steady(; options...) = solve(steady_cfl_problem, WENO(meshsize = 80, lmax = 40e-6); options...)
    @test largest_accepted_step(() -> solve_steady(; observing_options...)) ≈ 1.25
    @test largest_accepted_step(() -> solve_steady(; observing_options..., callback = CriSTool.CallbackSet())) > 1.5
end

@testset "Growth and dissolution end at the solubility" begin
    # Solubility 10 kg/m³ and far more crystal surface than the solute needs, so
    # every run is complete long before 20 000 s, from above and from below.
    completion_growth = EmpiricalGrowth(growth_coefficient = 3e-8, growth_order = 1.0)
    completion_dissolution = ArrheniusDissolution(dissolution_coefficient = 1e-7, activation_energy = 0.0, dissolution_order = 1.0)
    completion_seed = LogNormalInitialCrystals(mass_concentration = 2.0, d43 = 12e-6, geometric_std = 1.25)
    completion_model = CrystallisationModel(fixture_system; growth = completion_growth, dissolution = completion_dissolution)
    for completion_solver in (MoM(), QMOM(), DQMOM(), FiniteVol(meshsize = 60, lmax = 60e-6), WENO(meshsize = 60, lmax = 60e-6)),
            starting_concentration in (12.0, 9.8)
        completed_trajectory = solve(CrystallisationProblem(completion_model, RunConditions(temperature = 293.15,
            concentration = starting_concentration, crystals = completion_seed), (0.0, 20_000.0)), completion_solver;
            saveat = [0.0, 20_000.0])
        @test completed_trajectory.concentration[end] ≈ 10.0 atol = 3e-5
    end
    # A slow temperature cycle drags the solution back and forth across S = 1. The solute stays
    # close to the solubility without the solver switching the rates on and off at every step.
    cycled_temperature = CallableTemperature(elapsed_time -> 293.15 + 4 * sin(2π * elapsed_time / 7200))
    cycled_trajectory = solve(CrystallisationProblem(CrystallisationModel(LysozymeSystem(); growth = completion_growth,
            dissolution = completion_dissolution), RunConditions(temperature = cycled_temperature, concentration = 2.6,
            crystals = LogNormalInitialCrystals(mass_concentration = 5.0, d43 = 12e-6, geometric_std = 1.25)),
        (0.0, 28_800.0)), MoM(); saveat = [0.0, 28_800.0], maxiters = 20_000)
    @test successful_retcode(cycled_trajectory)
    @test cycled_trajectory.concentration[end] ≈ 2.4726827 rtol = 0.02
end

@testset "Integrator keywords and callbacks act as in OrdinaryDiffEq" begin
    # Constant growth ignores the solute, so a dose of 2 kg/m³ at 50 s adds exactly 2 afterwards.
    keyword_problem = CrystallisationProblem(fixture_translation_model(), fixture_seeded_conditions(), (0.0, 100.0))
    solute_dose(dose_time, dosed_mass) = CriSTool.DiscreteCallback(
        (ode_state, elapsed_time, integrator) -> elapsed_time == dose_time,
        integrator -> (integrator.u = _with_last_added(integrator.u, dosed_mass)))
    _with_last_added(ode_state, added) = ode_state .+ added .* (eachindex(ode_state) .== lastindex(ode_state))
    for (dosed_solver, drop_rtol) in ((MoM(), 1e-9), (QMOM(), 1e-7), (DQMOM(), 1e-7), (simulate_mesh_solvers[1], 1e-3),
            (simulate_mesh_solvers[2], 1e-3))
        dosed_trajectory = solve(keyword_problem, dosed_solver; callback = solute_dose(50.0, 2.0), tstops = [50.0],
            saveat = [0.0, 100.0])
        jump_index = findlast(==(50.0), dosed_trajectory.t)
        @test dosed_trajectory[:concentration][jump_index] - dosed_trajectory[:concentration][jump_index - 1] ≈ 2.0 rtol = 1e-12
        @test dosed_trajectory[:concentration][end] ≈ fixture_translation_concentration(100.0) + 2.0 rtol = drop_rtol
    end
    # Dense output keeps both sides of the jump and the dose afterwards.
    dense_dosed = solve(keyword_problem, MoM(); callback = solute_dose(50.0, 2.0), tstops = [50.0], dense = true)
    @test diff(dense_dosed[:concentration][dense_dosed.t .== 50.0]) ≈ [2.0] rtol = 1e-12
    @test dense_dosed(75.0, :concentration) ≈ fixture_translation_concentration(75.0) + 2.0 rtol = 1e-9
    # A CallbackSet and a factory both run: 1 + 2 + 4 kg/m³ in total.
    combined_doses = solve(keyword_problem, MoM(); saveat = [0.0, 100.0], tstops = [20.0, 40.0, 60.0],
        callback = CriSTool.CallbackSet(solute_dose(20.0, 1.0), solute_dose(40.0, 2.0)),
        callback_factory = odeproblem -> solute_dose(60.0, 4.0))
    @test combined_doses[:concentration][end] ≈ fixture_translation_concentration(100.0) + 7.0 rtol = 1e-9

    # Growth is on only from 500 s to 501 s. Without tstops the integrator steps over the
    # pulse; with them the crystals grow by speed * 1 s = 1 µm.
    pulse_growth = CallableGrowth((rate_values, rate_context) ->
        500.0 <= rate_context.time < 501.0 ? rate_values.speed * 1e-6 : zero(rate_values.speed); parameters = (; speed = 1.0))
    pulse_problem = CrystallisationProblem(CrystallisationModel(fixture_system; growth = pulse_growth),
        fixture_seeded_conditions(), (0.0, 1000.0))
    @test solve(pulse_problem, MoM(); saveat = [0.0, 1000.0])[:concentration][end] == 20.0
    @test solve(pulse_problem, MoM(); saveat = [0.0, 1000.0], tstops = [500.0, 501.0])[:concentration][end] ≈
          fixture_translation_concentration(1.0; speed = 1.0) rtol = 1e-6

    # Growth 1e-8 (1 + sin(t / 5)) m/s shifts the seed by 1e-8 (t + 5 (1 - cos(t / 5))) m.
    oscillating_problem = CrystallisationProblem(CrystallisationModel(fixture_system;
        growth = CallableGrowth((rate_values, rate_context) -> rate_values.speed * 1e-6 * (1 + sin(rate_context.time / 5));
            parameters = (; speed = 0.01))), fixture_seeded_conditions(), (0.0, 100.0))
    oscillating_exact = fixture_translation_concentration(100.0 + 5 * (1 - cos(20.0)))
    oscillating_error(; tolerances...) = abs(solve(oscillating_problem, MoM(); saveat = [0.0, 100.0],
        tolerances...)[:concentration][end] - oscillating_exact)
    @test oscillating_error(reltol = 1e-11, abstol = 1e-20) < 1e-9
    @test oscillating_error(reltol = 1e-2, abstol = 1e-2) > 1e-6
end

@testset "EnsembleProblem trajectories equal individual solves" begin
    ensemble_problem = CrystallisationProblem(fixture_translation_model(), fixture_seeded_conditions(), (0.0, 100.0))
    ensemble_speeds = [0.005, 0.01, 0.02, 0.03]
    # SciMLBase 3 passes prob_func a context, SciMLBase 2 the trajectory index and the repeat count.
    trajectory_index(ensemble_context) = ensemble_context.sim_id
    trajectory_index(trajectory_number::Integer) = trajectory_number
    speed_ensemble = (template, ensemble_context, repeat_count...) ->
        remake(template; p = [ensemble_speeds[trajectory_index(ensemble_context)]])
    for ensemble_solver in (MoM(), simulate_mesh_solvers...), ensemble_algorithm in (EnsembleSerial(), EnsembleThreads())
        ensemble_solution = solve(EnsembleProblem(ensemble_problem; prob_func = speed_ensemble), ensemble_solver,
            ensemble_algorithm; trajectories = 4, saveat = 50.0)
        for (speed, ensemble_trajectory) in zip(ensemble_speeds, ensemble_solution.u)
            single_trajectory = solve(remake(ensemble_problem; p = [speed]), ensemble_solver; saveat = 50.0)
            @test ensemble_trajectory.t == [0.0, 50.0, 100.0]
            @test ensemble_trajectory[:concentration] == single_trajectory[:concentration]
            @test ensemble_trajectory[:d43] == single_trajectory[:d43]
            ensemble_solver isa MoM && @test ensemble_trajectory[:d43] ≈
                  fixture_translation_d43.([0.0, 50.0, 100.0]; speed) rtol = 1e-8
        end
    end
    # output_func keeps the final concentration, reduction sums the batches; threads are the default.
    summed_ensemble = solve(EnsembleProblem(ensemble_problem; prob_func = speed_ensemble,
        output_func = (trajectory, ensemble_context) -> (trajectory[:concentration][end], false),
        reduction = (running_sum, batch_outputs, batch_indices) -> (running_sum + sum(batch_outputs), false),
        u_init = 0.0), MoM(); trajectories = 4, batch_size = 2, saveat = [0.0, 100.0])
    @test summed_ensemble.u ≈ sum(fixture_translation_concentration(100.0; speed) for speed in ensemble_speeds) rtol = 1e-9
end

@testset "Input contracts that guard user mistakes" begin
    # A law needs every parameter value, and only real ones.
    @test_throws UndefKeywordError EmpiricalGrowth(growth_order = 2.0)
    @test_throws MethodError EmpiricalGrowth(growth_coefficient = 1.0, growth_order = 2.0, wrong = 1.0)
    # A law of the wrong family cannot fill a slot.
    @test_throws MethodError CrystallisationModel(fixture_system; nucleation = fixture_constant_growth(),
        growth = fixture_constant_growth())
    # CNT needs a molecular volume the fixture system does not define.
    @test_throws ArgumentError CrystallisationProblem(CrystallisationModel(fixture_system;
        nucleation = CNTNucleation(ln_nucleation_prefactor = 38.0, surface_energy = 6e-4), growth = fixture_constant_growth()),
        fixture_seeded_conditions(), (0.0, 1.0))
    # Missing concentration is an unresolved observation placeholder.
    @test_throws ArgumentError CrystallisationProblem(fixture_translation_model(), RunConditions(temperature = 293.15), (0.0, 1.0))
    @test_throws ArgumentError RunConditions(temperature = 293.15, concentration = 20.0, solvent = (; concentration = 20.0))
    # The seed comes from the conditions and the solver from solve; both overrides are refused.
    @test_throws ArgumentError CrystallisationProblem(fixture_translation_model(), fixture_seeded_conditions(), (0.0, 1.0);
        initial_state = zeros(6))
    @test_throws ArgumentError CrystallisationProblem(fixture_translation_model(), fixture_seeded_conditions(), (0.0, 1.0);
        solver = MoM())
    contract_problem = CrystallisationProblem(fixture_translation_model(), fixture_seeded_conditions(), (0.0, 1.0))
    # Seeds: negative support, and a mesh that would drop most of the seed.
    @test_throws ArgumentError DistributionInitialCrystals(Normal(12e-6, 1e-6); mass_concentration = 0.25)
    @test_throws ArgumentError solve(contract_problem, FiniteVol(meshsize = 40, lmax = 13e-6); saveat = [0.0, 1.0])
    @test_throws ArgumentError solve(CrystallisationProblem(fixture_translation_model(), RunConditions(temperature = 293.15,
        concentration = 20.0, crystals = LogNormalInitialCrystals(mass_concentration = 0.25, d43 = 12e-6, geometric_std = 1.0)),
        (0.0, 1.0)), MoM())
    # Length-dependent laws need a size coordinate: no MoM.
    @test_throws ArgumentError solve(CrystallisationProblem(CrystallisationModel(fixture_system;
        growth = CallableLengthGrowth((rate_values, rate_context, crystal_length) -> rate_values.speed * 1e-6;
            parameters = (; speed = 0.01))), fixture_seeded_conditions(), (0.0, 1.0)), MoM())
    # DQMOM has no empty-population representation.
    @test_throws ArgumentError simulate_solve(fixture_translation_model(), RunConditions(temperature = 293.15, concentration = 20.0),
        DQMOM(); saveat = [0.0, 1.0])
    # The span is finite, nonnegative and ordered; save times are strictly
    # increasing inside it, and a save step is positive.
    @test_throws ArgumentError CrystallisationProblem(fixture_translation_model(), fixture_seeded_conditions(), (10.0, 5.0))
    @test_throws ArgumentError CrystallisationProblem(fixture_translation_model(), fixture_seeded_conditions(), (-1.0, 5.0))
    @test_throws ArgumentError CrystallisationProblem(fixture_translation_model(), fixture_seeded_conditions(), 5.0)
    @test_throws ArgumentError solve(contract_problem, MoM(); saveat = [1.0, 0.5])
    @test_throws ArgumentError solve(contract_problem, MoM(); saveat = [0.0, 2.0])
    @test_throws ArgumentError solve(contract_problem, MoM(); saveat = 0.0)
end
