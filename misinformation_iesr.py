"""Symbolic and numerical analysis of an IESR misinformation model."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp


@dataclass(frozen=True)
class ModelParameters:
    """Nonnegative model rates; ``mu`` and ``birth_rate`` must be positive."""

    birth_rate: float = 1.0
    mu: float = 0.1
    beta: float = 0.06
    alpha: float = 0.2
    sigma: float = 0.4
    gamma: float = 0.2

    def __post_init__(self) -> None:
        values = np.asarray(
            [
                self.birth_rate,
                self.mu,
                self.beta,
                self.alpha,
                self.sigma,
                self.gamma,
            ],
            dtype=float,
        )
        if not np.all(np.isfinite(values)):
            raise ValueError("All model parameters must be finite.")
        if self.birth_rate <= 0 or self.mu <= 0:
            raise ValueError("birth_rate and mu must be positive.")
        if np.any(values[2:] < 0):
            raise ValueError("beta, alpha, sigma, and gamma must be nonnegative.")


def symbolic_analysis() -> tuple[tuple[sp.Expr, ...], sp.Expr]:
    """Derive the misinformation-free equilibrium and threshold with SymPy."""
    i, e, s, r = sp.symbols("I E S R", nonnegative=True)
    birth, mu, beta, alpha, sigma, gamma = sp.symbols(
        "Lambda mu beta alpha sigma gamma", positive=True
    )
    incidence = beta * i * s / (1 + alpha * s)
    derivatives = (
        birth - incidence - mu * i,
        incidence - (sigma + mu) * e,
        sigma * e - (gamma + mu) * s,
        gamma * s - mu * r,
    )

    dfe = sp.solve(
        [equation.subs(s, 0) for equation in derivatives],
        (i, e, r),
        dict=True,
    )[0]
    dfe[s] = sp.S.Zero

    infected = sp.Matrix((derivatives[1], derivatives[2]))
    infected_variables = sp.Matrix((e, s))
    disease_free_state = {i: dfe[i], e: dfe[e], s: dfe[s], r: dfe[r]}
    new_infections = sp.Matrix((incidence, 0))
    other_transitions = sp.Matrix(((sigma + mu) * e, (gamma + mu) * s - sigma * e))
    f_matrix = new_infections.jacobian(infected_variables).subs(disease_free_state)
    v_matrix = other_transitions.jacobian(infected_variables).subs(disease_free_state)
    next_generation = f_matrix * v_matrix.inv()
    reproduction_threshold = sp.factor(sp.trace(next_generation))

    equilibrium = (dfe[i], dfe[e], dfe[s], dfe[r])
    return equilibrium, reproduction_threshold


def _rhs(parameters: ModelParameters):
    """Return the I, E, and S derivatives; R follows from population balance."""

    def derivative(_time: float, state: np.ndarray) -> tuple[float, float, float]:
        ignorant, exposed, spreader = state
        incidence = (
            parameters.beta
            * ignorant
            * spreader
            / (1.0 + parameters.alpha * spreader)
        )
        return (
            parameters.birth_rate - incidence - parameters.mu * ignorant,
            incidence - (parameters.sigma + parameters.mu) * exposed,
            parameters.sigma * exposed - (parameters.gamma + parameters.mu) * spreader,
        )

    return derivative


def integrate_model(
    parameters: ModelParameters,
    initial_state: np.ndarray,
    final_time: float = 100.0,
    samples: int = 1001,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate the IESR dynamics and reconstruct R using exact mass balance."""
    initial = np.asarray(initial_state, dtype=float)
    if initial.shape != (4,):
        raise ValueError("initial_state must contain exactly four compartment values.")
    if not np.all(np.isfinite(initial)) or np.any(initial < 0):
        raise ValueError("Initial compartment values must be finite and nonnegative.")
    if not np.isfinite(final_time) or final_time <= 0 or samples < 2:
        raise ValueError("final_time must be positive and samples must be at least 2.")

    times = np.linspace(0.0, final_time, samples)
    initial_population = float(np.sum(initial))
    result = solve_ivp(
        _rhs(parameters),
        (0.0, final_time),
        initial[:3],
        method="RK45",
        t_eval=times,
        rtol=1e-9,
        atol=1e-11,
    )
    if not result.success:
        raise RuntimeError(f"ODE integration failed: {result.message}")

    population = parameters.birth_rate / parameters.mu + (
        initial_population - parameters.birth_rate / parameters.mu
    ) * np.exp(-parameters.mu * times)
    recovered = population - np.sum(result.y, axis=0)
    states = np.vstack((result.y, recovered))

    positivity_tolerance = 64 * np.finfo(float).eps * max(1.0, initial_population)
    if np.any(states < -positivity_tolerance):
        raise AssertionError("The integrated trajectory contains a negative state.")
    np.testing.assert_allclose(
        np.sum(states, axis=0),
        population,
        rtol=8 * np.finfo(float).eps,
        atol=8 * np.finfo(float).eps * max(1.0, float(np.max(population))),
        err_msg="Numerical population does not satisfy the exact mass balance.",
    )
    return times, states


def run_saturation_sweep() -> Path:
    """Compare spreader trajectories for the requested saturation values."""
    saturation_values = (0.0, 0.05, 0.2, 0.5)
    initial = np.array((8.0, 0.5, 1.0, 0.5))
    times = np.linspace(0.0, 100.0, 1001)

    fig, axis = plt.subplots(figsize=(8.4, 5.2), constrained_layout=True)
    for alpha in saturation_values:
        parameters = ModelParameters(alpha=alpha)
        _, states = integrate_model(
            parameters, initial, final_time=float(times[-1]), samples=len(times)
        )
        axis.plot(times, states[2], linewidth=2, label=rf"$\alpha={alpha:g}$")

    axis.set(
        title="Misinformation spread under Holling Type II saturation",
        xlabel="Time",
        ylabel="Spreader population, $S(t)$",
    )
    axis.grid(True, alpha=0.3)
    axis.legend(title="Saturation")
    output = Path.cwd() / "iesr_saturation_sweep.png"
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved saturation sweep figure: {output}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Symbolic and numerical analysis of misinformation spread."
    )
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="plot trajectories for alpha = 0, 0.05, 0.2, and 0.5",
    )
    args = parser.parse_args()

    equilibrium, reproduction_threshold = symbolic_analysis()
    print("Misinformation-free equilibrium (I*, E*, S*, R*):")
    print(equilibrium)
    print(f"Control reproduction threshold Rc: {reproduction_threshold}")

    if args.sweep:
        run_saturation_sweep()
        return

    parameters = ModelParameters()
    times, states = integrate_model(
        parameters, np.array((8.0, 0.5, 1.0, 0.5))
    )
    print(
        f"Integrated {len(times)} time points to t={times[-1]:g}; "
        f"final state (I, E, S, R) = {states[:, -1]}"
    )


if __name__ == "__main__":
    main()
