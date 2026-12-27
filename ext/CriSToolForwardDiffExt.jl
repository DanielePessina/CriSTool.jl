"""
Derivatives of steady MSMPR solves by the implicit function theorem. A steady
state satisfies `f(u, p) = 0`, so its derivative solves the linear system
`(∂f/∂u) du = -(∂f/∂p) dp` at the relaxed state, and the relaxation itself runs
on primal numbers.
"""
module CriSToolForwardDiffExt

using CriSTool: CriSTool, CrystallisationSteadyStateSolution, DiscretisedProblem
import ConstructionBase
import ForwardDiff
using ForwardDiff: Dual
using LinearAlgebra: LAPACK, issuccess, ldiv!, lu!, opnorm
import SciMLBase
using StaticArrays: StaticVector

# Smallest reciprocal 1-norm condition number of the scaled Jacobian accepted for
# the implicit step. Below it the equations at the steady state do not determine
# the state: a component keeps a value that depends on the path, or a fold is close.
const STEADY_JACOBIAN_MIN_RCOND = 1e-10

_fully_primal(number::Dual) = _fully_primal(ForwardDiff.value(number))
_fully_primal(number) = number

"""Number of nested dual levels, which is also the highest derivative order carried."""
_dual_nesting(::Type{Dual{Tag, Value, Count}}) where {Tag, Value, Count} = 1 + _dual_nesting(Value)
_dual_nesting(::Type) = 0

"""Primal number type under every dual level."""
_innermost_type(::Type{Dual{Tag, Value, Count}}) where {Tag, Value, Count} = _innermost_type(Value)
_innermost_type(number_type::Type) = number_type

"""Whether a dual number type appears anywhere in `value_type`, including closure captures."""
_type_carries_dual(::Type{<:Dual}) = true
_type_carries_dual(value_type::DataType) =
    any(parameter -> parameter isa Type && _type_carries_dual(parameter), value_type.parameters)
_type_carries_dual(::Type) = false

"""Dual numbers as a `Float64` matrix view: one column per number, its primal value in row 1."""
_dual_components(dual_numbers::Vector{<:Dual}) =
    reshape(reinterpret(Float64, dual_numbers), :, length(dual_numbers))

function CriSTool._differentiated_steady_result(scalar_type::Type{<:Dual}, relax_to_steady, assemble_steady,
                                                problem::DiscretisedProblem, dual_ode_problem)
    _innermost_type(scalar_type) === Float64 ||
        return CriSTool._relaxed_steady_result(relax_to_steady(dual_ode_problem), assemble_steady)
    # Derivatives with respect to run conditions or material values sit inside the
    # right-hand side, which then has no primal version to relax.
    _type_carries_dual(typeof(problem)) &&
        return _differentiated_relaxation(scalar_type, relax_to_steady, assemble_steady, problem, dual_ode_problem)

    primal_relaxation = relax_to_steady(SciMLBase.remake(dual_ode_problem;
        u0 = _fully_primal.(dual_ode_problem.u0), p = _fully_primal.(dual_ode_problem.p)))
    primal_steady = CriSTool._relaxed_steady_result(primal_relaxation, assemble_steady)
    # Without an equilibrium there is nothing to differentiate: report the primal failure.
    SciMLBase.successful_retcode(primal_steady) || return primal_steady

    # The root of the steady equations is an empty tank, whose crystals have no size.
    washed_out = CriSTool._is_washed_out(problem, primal_relaxation.ode_problem,
                                         last(primal_relaxation.raw_solution.u))
    dual_state = washed_out ? nothing :
                 _implicit_steady_state(scalar_type, problem, primal_relaxation, dual_ode_problem)
    isnothing(dual_state) &&
        return _differentiated_relaxation(scalar_type, relax_to_steady, assemble_steady, problem, dual_ode_problem)
    return _steady_result_at(dual_state, primal_relaxation, primal_steady, assemble_steady, dual_ode_problem)
end

"""Steady result of `checked_relaxation` with its final state replaced by the same state in dual numbers."""
function _steady_result_at(dual_state, checked_relaxation, checked_steady, assemble_steady, dual_ode_problem)
    raw_solution = checked_relaxation.raw_solution
    dual_sample = SciMLBase.build_solution(dual_ode_problem, raw_solution.alg, [last(raw_solution.t)],
        [dual_state]; retcode = raw_solution.retcode, stats = raw_solution.stats)
    dual_relaxation = merge(checked_relaxation, (; ode_problem = dual_ode_problem))
    return _with_steady_checks(assemble_steady(dual_relaxation, dual_sample), checked_steady)
end

# Dual arithmetic rounds differently, so a residual just inside its limit could fail when
# it is evaluated again. The relaxation decides whether the state is a valid equilibrium.
_with_steady_checks(failed_result, checked_steady) = failed_result
function _with_steady_checks(dual_steady::CrystallisationSteadyStateSolution, checked_steady)
    (; converged, physical_state_valid, physical_state_status, balance_valid) = checked_steady.diagnostics
    return ConstructionBase.setproperties(dual_steady; retcode = checked_steady.retcode,
        diagnostics = merge(dual_steady.diagnostics,
            (; converged, physical_state_valid, physical_state_status, balance_valid)))
end

"""
    _implicit_steady_state(scalar_type, problem, primal_relaxation, dual_ode_problem)

The relaxed steady state with the derivatives that `f(u, p) = 0` implies for the
dual parameters, or `nothing` when the linear system cannot determine them.

With the Jacobian `J` factorised once at the primal state, each sweep evaluates
`f` in dual numbers and subtracts `J \\ f` from the derivative parts of `u`. One
sweep gives the exact first derivatives. Nested duals need one sweep per level,
because the error left by using the primal `J` gains one derivative order each time.
"""
function _implicit_steady_state(scalar_type::Type{<:Dual}, problem, primal_relaxation, dual_ode_problem)
    (; raw_solution, residence_time) = primal_relaxation
    primal_ode_problem = primal_relaxation.ode_problem
    primal_state, steady_time = last(raw_solution.u), last(raw_solution.t)
    state_numbers = Vector{scalar_type}(collect(primal_state))
    dual_parameters = dual_ode_problem.p
    primal_parameters = _fully_primal.(dual_parameters)
    # A user callback that changed the parameters in place relaxed another problem.
    raw_solution.prob.p == primal_parameters || return nothing
    all(iszero, @view _dual_components(Vector{scalar_type}(collect(dual_parameters)))[2:end, :]) &&
        return CriSTool._state_shaped_values(primal_state, state_numbers)

    state_scales = CriSTool._steady_state_scales(problem, primal_ode_problem, primal_state)
    factorised_jacobian = _factorised_steady_jacobian(primal_ode_problem, primal_state, primal_parameters,
                                                      steady_time, state_scales, residence_time)
    isnothing(factorised_jacobian) && return nothing

    state_components = _dual_components(state_numbers)
    derivative_buffer = CriSTool._steady_rhs_buffer(dual_ode_problem)
    for _ in 1:_dual_nesting(scalar_type)
        steady_residual = CriSTool._steady_rhs!(derivative_buffer, dual_ode_problem,
            CriSTool._state_shaped_values(primal_state, state_numbers), dual_parameters, steady_time)
        scaled_correction = permutedims(_dual_components(Vector{scalar_type}(collect(steady_residual))))
        scaled_correction .*= residence_time ./ state_scales
        scaled_correction[:, 1] .= 0.0    # the primal state stays as relaxed
        ldiv!(factorised_jacobian, scaled_correction)
        state_components .-= transpose(state_scales .* scaled_correction)
    end
    all(isfinite, state_components) || return nothing
    return CriSTool._state_shaped_values(primal_state, state_numbers)
end

"""
    _differentiated_relaxation(scalar_type, relax_to_steady, assemble_steady, problem, dual_ode_problem)

Steady result with derivatives integrated through the whole relaxation, for the
cases the implicit step cannot treat. The relaxation stops on primal values, so
its derivatives are checked: they must satisfy the differentiated steady
equations. Derivatives that do not are returned as `NaN`, with a warning. A
washed-out tank keeps the derivatives of its remnant, also with a warning.
"""
function _differentiated_relaxation(scalar_type, relax_to_steady, assemble_steady, problem, dual_ode_problem)
    dual_relaxation = relax_to_steady(dual_ode_problem)
    relaxed_steady = CriSTool._relaxed_steady_result(dual_relaxation, assemble_steady)
    SciMLBase.successful_retcode(relaxed_steady) || return relaxed_steady
    if CriSTool._is_washed_out(problem, dual_relaxation.ode_problem, last(dual_relaxation.raw_solution.u))
        @warn "The crystalliser has washed out: almost none of its initial crystals are left, and no steady " *
              "population replaces them. Derivatives of the crystal sizes describe the last remnant and are " *
              "unreliable." maxlog = 1
        return relaxed_steady
    end
    _relaxed_derivatives_settled(scalar_type, problem, dual_relaxation) && return relaxed_steady

    @warn "The derivatives of a steady solve are undetermined: its Jacobian is singular or the " *
          "relaxation stopped before the derivatives settled. They are returned as NaN; a longer " *
          "minimum_relaxation lets them settle if they are determined." maxlog = 1
    final_state = last(dual_relaxation.raw_solution.u)
    state_numbers = Vector{scalar_type}(collect(final_state))
    _dual_components(state_numbers)[2:end, :] .= NaN
    return _steady_result_at(CriSTool._state_shaped_values(final_state, state_numbers), dual_relaxation,
                             relaxed_steady, assemble_steady, dual_ode_problem)
end

"""
Whether the derivative parts of `f(u, p)` vanish at the end of a dual relaxation.
They are scaled like the residual in the convergence test, so mesh cells in the
thin tail of the population share its peak scale. They must be small relative to
the largest of the parameter forcing, the state derivatives and the
initial-state derivatives. The derivatives trail the primal state by a few
decades, so the tolerance is 100 times the residual limit, and at least 1e-6.
"""
function _relaxed_derivatives_settled(scalar_type, problem, dual_relaxation)
    (; ode_problem, raw_solution, residual_limit, residence_time, reference_scales,
       population_scaling) = dual_relaxation
    final_state, steady_time = last(raw_solution.u), last(raw_solution.t)
    primal_state = CriSTool._state_shaped_values(final_state,
        Vector{scalar_type}(collect(_fully_primal.(final_state))))
    state_scales = _fully_primal.(CriSTool._steady_convergence_scales(problem, final_state,
                                                                      reference_scales, population_scaling))
    scaled_derivatives(state_values, scale_factors) = @view permutedims(
        _dual_components(Vector{scalar_type}(collect(state_values))) .* transpose(scale_factors))[:, 2:end]
    steady_rates(state) = CriSTool._steady_rhs!(CriSTool._steady_rhs_buffer(ode_problem), ode_problem,
                                                state, ode_problem.p, steady_time)
    rate_factors = residence_time ./ state_scales
    unsettled_rates = scaled_derivatives(steady_rates(final_state), rate_factors)
    parameter_forcing = scaled_derivatives(steady_rates(primal_state), rate_factors)
    state_derivatives = scaled_derivatives(final_state, 1 ./ state_scales)
    initial_derivatives = scaled_derivatives(ode_problem.u0, 1 ./ state_scales)
    settled_tolerance = max(1e-6, 100 * residual_limit)
    return all(axes(unsettled_rates, 2)) do derivative_index
        largest(values) = maximum(abs, @view values[:, derivative_index])
        largest(unsettled_rates) <= settled_tolerance *
            max(largest(parameter_forcing), largest(state_derivatives), largest(initial_derivatives))
    end
end

"""
LU factors of the dimensionless Jacobian `residence_time * ∂fᵢ/∂uⱼ * scaleⱼ / scaleᵢ`,
or `nothing` when it is nonfinite, singular or too ill-conditioned.
"""
function _factorised_steady_jacobian(primal_ode_problem, primal_state, primal_parameters, steady_time,
                                     state_scales, residence_time)
    # Parameters take the state's number type, as in a dual solve, so rate laws see one type.
    steady_rates(trial_state) = CriSTool._steady_rhs!(_trial_rhs_buffer(primal_ode_problem, trial_state),
        primal_ode_problem, trial_state, eltype(trial_state).(primal_parameters), steady_time)
    state_jacobian = _state_jacobian(steady_rates, primal_state)
    scaled_jacobian = Matrix{Float64}(state_jacobian .* (transpose(state_scales) ./ state_scales) .* residence_time)
    all(isfinite, scaled_jacobian) || return nothing
    jacobian_norm = opnorm(scaled_jacobian, 1)
    jacobian_factors = lu!(scaled_jacobian; check = false)
    issuccess(jacobian_factors) || return nothing
    reciprocal_condition = LAPACK.gecon!('1', jacobian_factors.factors, jacobian_norm)
    return reciprocal_condition >= STEADY_JACOBIAN_MIN_RCOND ? jacobian_factors : nothing
end

_state_jacobian(steady_rates, primal_state::StaticVector) = ForwardDiff.jacobian(steady_rates, primal_state)
# The mesh right-hand sides hold `DiffCache`s of about the mesh size, whose default
# room is at least seven partials (or the mesh size, if smaller). A larger chunk would
# enlarge them with a warning.
function _state_jacobian(steady_rates, primal_state::AbstractVector)
    chunk = ForwardDiff.Chunk{min(7, length(primal_state) - 1)}()
    return ForwardDiff.jacobian(steady_rates, primal_state,
                                ForwardDiff.JacobianConfig(steady_rates, primal_state, chunk))
end

_trial_rhs_buffer(ode_problem, trial_state) =
    SciMLBase.isinplace(ode_problem) ? similar(trial_state) : nothing

end
