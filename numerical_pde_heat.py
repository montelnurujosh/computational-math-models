"""FTCS and Crank-Nicolson solvers for the one-dimensional heat equation."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import solve_banded


def exact_solution(x: np.ndarray, time: float, diffusivity: float) -> np.ndarray:
    """Fourier solution for the unit-interval sine initial condition."""
    return np.sin(np.pi * x) * np.exp(-diffusivity * np.pi**2 * time)


def solve_heat(
    nx: int = 101,
    final_time: float = 0.1,
    diffusivity: float = 1.0,
    ftcs_cfl: float = 0.4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute FTCS and Crank-Nicolson solutions on a shared stable time grid."""
    if nx < 3:
        raise ValueError("nx must be at least 3.")
    if not np.isfinite(final_time) or final_time <= 0:
        raise ValueError("final_time must be finite and positive.")
    if not np.isfinite(diffusivity) or diffusivity <= 0:
        raise ValueError("diffusivity must be finite and positive.")
    if not np.isfinite(ftcs_cfl) or not 0 < ftcs_cfl <= 0.5:
        raise ValueError("ftcs_cfl must be in (0, 0.5] for FTCS stability.")

    x = np.linspace(0.0, 1.0, nx)
    dx = x[1] - x[0]
    max_dt = ftcs_cfl * dx**2 / diffusivity
    steps = int(np.ceil(final_time / max_dt))
    dt = final_time / steps
    ratio = diffusivity * dt / dx**2
    if ratio > 0.5 + 8 * np.finfo(float).eps:
        raise AssertionError(f"FTCS CFL condition violated: r={ratio:.6g} > 0.5.")

    ftcs = np.sin(np.pi * x)
    crank_nicolson = ftcs.copy()
    ftcs[[0, -1]] = 0.0
    crank_nicolson[[0, -1]] = 0.0
    interior_size = nx - 2
    matrix = np.zeros((3, interior_size), dtype=float)
    matrix[0, 1:] = -0.5 * ratio
    matrix[1, :] = 1.0 + ratio
    matrix[2, :-1] = -0.5 * ratio

    for _ in range(steps):
        old_interior = ftcs[1:-1].copy()
        ftcs[1:-1] = (
            old_interior
            + ratio * (ftcs[2:] - 2.0 * old_interior + ftcs[:-2])
        )

        old_interior = crank_nicolson[1:-1]
        right_hand_side = (
            (1.0 - ratio) * old_interior
            + 0.5 * ratio * (crank_nicolson[2:] + crank_nicolson[:-2])
        )
        crank_nicolson[1:-1] = solve_banded(
            (1, 1), matrix, right_hand_side, check_finite=False
        )

    return x, ftcs, crank_nicolson, exact_solution(x, final_time, diffusivity), ratio


def error_norms(numerical: np.ndarray, exact: np.ndarray, dx: float) -> tuple[float, float]:
    """Return the discrete spatial L2 norm and the Linfinity norm."""
    error = numerical - exact
    l2 = float(np.sqrt(dx * np.sum(error**2)))
    linfinity = float(np.max(np.abs(error)))
    return l2, linfinity


def save_comparison_plot(
    x: np.ndarray,
    ftcs: np.ndarray,
    crank_nicolson: np.ndarray,
    exact: np.ndarray,
    output: Path,
) -> None:
    """Save both numerical profiles and their exact-solution comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
    for axis, numerical, title in (
        (axes[0], ftcs, "FTCS"),
        (axes[1], crank_nicolson, "Crank-Nicolson"),
    ):
        axis.plot(x, exact, color="black", linewidth=2, label="Exact")
        axis.plot(x, numerical, "--", linewidth=1.8, label="Numerical")
        axis.set(title=title, xlabel="$x$", ylabel="$u(x, t_f)$")
        axis.grid(True, alpha=0.3)
        axis.legend()
    fig.suptitle("One-dimensional heat equation")
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare FTCS and Crank-Nicolson heat-equation solvers."
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="save heat_equation_comparison.png in the current directory",
    )
    args = parser.parse_args()

    final_time = 0.1
    diffusivity = 1.0
    x, ftcs, crank_nicolson, exact, ratio = solve_heat(
        final_time=final_time, diffusivity=diffusivity
    )
    dx = float(x[1] - x[0])
    print(f"FTCS stability ratio r = kappa*dt/dx^2 = {ratio:.6g} (must be <= 0.5)")
    for name, numerical in (("FTCS", ftcs), ("Crank-Nicolson", crank_nicolson)):
        l2, linfinity = error_norms(numerical, exact, dx)
        print(f"{name:15s} L2 error = {l2:.6e}; L_inf error = {linfinity:.6e}")

    if args.plot:
        output = Path.cwd() / "heat_equation_comparison.png"
        save_comparison_plot(x, ftcs, crank_nicolson, exact, output)
        print(f"Saved comparison figure: {output}")


if __name__ == "__main__":
    main()
