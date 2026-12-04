# Applied Mathematical Models

**Author: Joshua Nuru**

This repository demonstrates symbolic threshold derivation, compartmental ODE
integration, finite-difference PDE solvers, stability checks, and parameter
sweeps using Python's scientific-computing stack.

## IESR misinformation model

The population is divided into ignorant \(I\), exposed \(E\), spreader \(S\),
and recovered \(R\) compartments. The saturated incidence is

\[
\lambda(I,S) = \frac{\beta I S}{1+\alpha S},
\]

and the governing system is

\[
\begin{aligned}
\dot I &= \Lambda-\lambda(I,S)-\mu I,\\
\dot E &= \lambda(I,S)-(\sigma+\mu)E,\\
\dot S &= \sigma E-(\gamma+\mu)S,\\
\dot R &= \gamma S-\mu R.
\end{aligned}
\]

The total population obeys \(\dot N=\Lambda-\mu N\), with exact solution

\[
N(t)=\frac{\Lambda}{\mu}
+\left(N(0)-\frac{\Lambda}{\mu}\right)e^{-\mu t}.
\]

SymPy solves the equilibrium equations on the misinformation-free branch and
constructs the next-generation matrix for the infected compartments \(E,S\).
The equilibrium and control reproduction threshold are

\[
(I^*,E^*,S^*,R^*)=\left(\frac{\Lambda}{\mu},0,0,0\right),
\qquad
\mathcal{R}_c =
\frac{\beta\Lambda\sigma}{\mu(\sigma+\mu)(\gamma+\mu)}.
\]

The saturation parameter does not enter this threshold because the Holling
denominator equals one at the disease-free equilibrium. SciPy's adaptive
RK45 solver integrates \(I,E,S\); the recovered compartment is reconstructed
from the exact mass-balance solution. This preserves the population invariant
to floating-point precision while remaining equivalent to the fourth ODE.
NumPy checks nonnegativity and the population identity.

Run the baseline model or create the alpha saturation sweep:

```powershell
python misinformation_iesr.py
python misinformation_iesr.py --sweep
```

The sweep compares spreader trajectories for
\(\alpha\in\{0,0.05,0.2,0.5\}\) and writes
`iesr_saturation_sweep.png` to the current directory.

![IESR spreader trajectories across saturation values](iesr_saturation_sweep.png)

## One-dimensional heat equation

The PDE is

\[
u_t=\kappa u_{xx},\quad 0<x<1,\quad
u(0,t)=u(1,t)=0,\quad u(x,0)=\sin(\pi x),
\]

with exact solution

\[
u(x,t)=\sin(\pi x)e^{-\kappa\pi^2t}.
\]

`numerical_pde_heat.py` implements the explicit FTCS scheme and an implicit
Crank-Nicolson scheme. The time step is chosen so that the FTCS ratio
\(r=\kappa\Delta t/\Delta x^2\leq 1/2\); the code checks this condition before
stepping. Crank-Nicolson is unconditionally stable for this diffusion
equation. Both numerical profiles are compared against the Fourier solution,
and discrete spatial \(L_2\) and \(L_\infty\) errors are printed.

```powershell
python numerical_pde_heat.py
python numerical_pde_heat.py --plot
```

The optional plot is saved as `heat_equation_comparison.png`.

![FTCS and Crank-Nicolson solutions compared with the exact heat solution](heat_equation_comparison.png)

## Setup

From the repository directory, create and activate a virtual environment, then
install the minimum supported dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Python 3.10 or newer is recommended. SciPy is constrained to versions 1.10
through 1.15 because newer wheels are blocked by the application-control
policy in the validation environment.
