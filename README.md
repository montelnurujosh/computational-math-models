# Applied Mathematical Models

**Author: Joshua Nuru**

This repository contains two reproducible examples in applied mathematics and
scientific computing: a compartmental ODE model of misinformation spread and
finite-difference solvers for the one-dimensional heat equation. The scripts
combine symbolic analysis, numerical integration, stability checks, error
measurement, and parameter-sweep visualization.

## 1. IESR misinformation model

### 1.1. Compartments, parameters, and governing equations

Let $I(t)$, $E(t)$, $S(t)$, and $R(t)$ denote the ignorant, exposed, spreader,
and recovered populations, respectively. New misinformation exposure transfers
individuals from $I$ to $E$; progression at rate $\sigma$ transfers $E$ to
$S$; recovery at rate $\gamma$ transfers $S$ to $R$. Recruitment enters $I$,
and natural mortality at rate $\mu$ acts on all four compartments.

The force of exposure uses the Holling Type II functional response

$$
\lambda(I,S) = \frac{\beta I S}{1+\alpha S},
$$

where $\beta$ is the transmission coefficient and $\alpha$ controls saturation.
The model implemented in `misinformation_iesr.py` is

$$
\begin{aligned}
\dot I &= \Lambda-\lambda(I,S)-\mu I,\\
\dot E &= \lambda(I,S)-(\sigma+\mu)E,\\
\dot S &= \sigma E-(\gamma+\mu)S,\\
\dot R &= \gamma S-\mu R.
\end{aligned}
$$

The code represents $\Lambda$ as `birth_rate`. Its default parameters are
$\Lambda=1.0$, $\mu=0.1$, $\beta=0.06$, $\alpha=0.2$, $\sigma=0.4$, and
$\gamma=0.2$. The saturation sweep replaces $\alpha$ with each value in
$\{0.0, 0.05, 0.2, 0.5\}$, leaving the other parameters unchanged.

### 1.2. Total-population balance and nonnegative states

For $N(t)=I(t)+E(t)+S(t)+R(t)$, summing the four equations cancels the internal
transfers and yields the exact balance law

$$
\dot N=\Lambda-\mu N.
$$

Thus, for $N(0)=N_0$,

$$
N(t)=\frac{\Lambda}{\mu}
+\left(N_0-\frac{\Lambda}{\mu}\right)e^{-\mu t}.
$$

The total is generally not constant: recruitment and mortality drive it toward
$\Lambda/\mu$. For nonnegative initial compartment values and nonnegative
transmission, progression, recovery, and saturation parameters, the vector
field points into the nonnegative orthant at each compartment boundary. This
makes that orthant positively invariant for the continuous model. In the
numerical implementation, `NumPy` checks nonnegativity at the requested output
times with a floating-point tolerance and verifies the population balance
against the analytical expression.

### 1.3. Symbolic equilibrium and next-generation threshold

`symbolic_analysis()` uses `SymPy` to solve for the misinformation-free
equilibrium (DFE), at which $E^{*}=S^{*}=R^{*}=0$ and recruitment balances mortality
in $I$. It then forms the next-generation matrices for the infected variables
$x=(E,S)^\mathsf{T}$. With the convention $\dot x=\mathcal{F}(x)-\mathcal{V}(x)$,
the Jacobians at the DFE are

$$
F=
\begin{pmatrix}
0 & \beta\Lambda/\mu\\
0 & 0
\end{pmatrix},
\qquad
V=
\begin{pmatrix}
\sigma+\mu & 0\\
-\sigma & \gamma+\mu
\end{pmatrix}.
$$

The next-generation matrix is $K=FV^{-1}$. Its nonzero eigenvalue is the
control reproduction threshold, which the script obtains as
$\mathrm{tr}(K)$:

$$
(I^{*},E^{*},S^{*},R^{*})=
\left(\frac{\Lambda}{\mu},0,0,0\right),
\qquad
\mathcal{R}_c =
\frac{\beta\Lambda\sigma}
{\mu(\sigma+\mu)(\gamma+\mu)}.
$$

The saturation parameter $\alpha$ does not appear in this threshold because
the derivative of $\lambda(I,S)$ with respect to the infected spreader
variable at $S=0$ is $\beta I^{*}$; the Holling denominator equals one at the
DFE.

### 1.4. ODE integration and verification

The script uses `SciPy` `solve_ivp` with `method="RK45"`,
`rtol=1e-9`, and `atol=1e-11` to integrate $I$, $E$, and $S$. It reconstructs
$R$ from the analytical total-population solution minus the numerically
integrated $I+E+S$. This uses the exact mass balance rather than numerically
integrating a fourth component. The solution checks report an integration
failure explicitly, assert sampled state nonnegativity up to roundoff, and
compare the computed total with $N(t)$ using `numpy.testing.assert_allclose`.

Run the baseline model or the saturation parameter sweep from the repository
directory:

```powershell
python misinformation_iesr.py
python misinformation_iesr.py --sweep
```

The `--sweep` option plots the spreader population $S(t)$ for the four specified
$\alpha$ values and saves `iesr_saturation_sweep.png` in the current working
directory.

![IESR spreader trajectories across saturation values](iesr_saturation_sweep.png)

## 2. One-dimensional heat equation

### 2.1. Initial-boundary-value problem

`numerical_pde_heat.py` solves the heat equation on $x\in[0,1]$ with
homogeneous Dirichlet boundary conditions and a sine initial profile:

$$
\begin{aligned}
u_t &= \kappa u_{xx}, && 0<x<1,\quad t>0,\\
u(0,t)&=u(1,t)=0, && t\geq 0,\\
u(x,0)&=\sin(\pi x), && 0\leq x\leq 1.
\end{aligned}
$$

For diffusivity $\kappa>0$, the corresponding exact solution is

$$
u(x,t)=\sin(\pi x)e^{-\kappa\pi^2t}.
$$

The implementation defaults to $n_x=101$, final time $t_f=0.1$, diffusivity
$\kappa=1.0$, and an FTCS time-step fraction of `ftcs_cfl=0.4`.

### 2.2. FTCS stability and Crank--Nicolson discretization

With uniform grid spacing $\Delta x$ and time step $\Delta t$, the FTCS scheme
updates interior grid values as

$$
u_j^{n+1}
=u_j^n+r\left(u_{j+1}^n-2u_j^n+u_{j-1}^n\right),
\qquad
r=\frac{\kappa\Delta t}{\Delta x^2}.
$$

The explicit scheme's stability requirement is

$$
0<r\leq \frac{1}{2}.
$$

The script selects the number of steps to meet its configured `ftcs_cfl`
fraction (default $0.4$), computes the resulting $r$, and explicitly checks
$r\leq 1/2$ before advancing the solution. Both endpoints are held at zero.

The Crank--Nicolson method averages the centered spatial second difference
between time levels $n$ and $n+1$:

$$
\frac{u_j^{n+1}-u_j^n}{\Delta t}
=\frac{\kappa}{2\Delta x^2}
\left[
\left(u_{j+1}^{n+1}-2u_j^{n+1}+u_{j-1}^{n+1}\right)
+\left(u_{j+1}^{n}-2u_j^{n}+u_{j-1}^{n}\right)
\right].
$$

At each step this produces a tridiagonal linear system, solved with
`scipy.linalg.solve_banded`. For the linear diffusion equation, Crank--Nicolson
is unconditionally stable; the script nevertheless uses the same time grid
as the FTCS computation for a direct comparison.

### 2.3. Error norms and comparison

At $t_f$, the code compares each grid solution with the exact Fourier solution.
For grid error $e_j=u_j-u(x_j,t_f)$, it reports the discrete spatial norms

$$
\lVert e\rVert_{2,h}
=\sqrt{\Delta x\sum_j |e_j|^2},
\qquad
\lVert e\rVert_\infty
=\max_j |e_j|.
$$

Run the solver or save the two-panel comparison plot:

```powershell
python numerical_pde_heat.py
python numerical_pde_heat.py --plot
```

The `--plot` option writes `heat_equation_comparison.png` in the current
working directory.

![FTCS and Crank-Nicolson solutions compared with the exact heat solution](heat_equation_comparison.png)

## 3. Installation

Python 3.10 or newer is recommended. Create and activate a virtual environment,
then install the project dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```
