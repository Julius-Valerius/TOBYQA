# TOBYQA: Time-Augmented Model-Based Derivative-Free Optimization

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![Paper](https://img.shields.io/badge/Paper-PDF-brightgreen.svg)](Final_paper/main.pdf)

**TOBYQA** (**T**ime-augmented **O**ptimization **BY** **Q**uadratic **A**pproximation) is a regularized model-based derivative-free optimization (DFO) algorithm for expensive black-box optimization under **observation noise** and **temporal drift**.

---

## Highlights & Main Results

* **Time-Augmented Regularized Model (Section 2.1–2.2)**: Augments Powell's minimum-Frobenius-norm quadratic interpolation framework with a linear temporal column and a ridge term $\rho^{-1} I_m$ on the fourth-order kernel $A$, ensuring unique solvability of the saddle-point KKT system whenever $\operatorname{rank}(X_{\mathrm{aug}}) = n + 2$ (Proposition 2.2, Corollary 2.4).
* **Affine-Drift Invariance (Theorem 2.5)**: Under affine temporal drift $F(\boldsymbol{x}, t) = f(\boldsymbol{x}) + \beta t + \varepsilon(\boldsymbol{x}, t)$, the recovered spatial gradient is algebraically invariant to the drift rate $\beta$ ($\boldsymbol{g} = \boldsymbol{g}^{\mathrm{stat}}$) for any fixed $\rho > 0$, noise realization, and sample radius.
* **Nonlinear-Drift Bias Bound (Theorem 2.7)**: Under smooth $C^2$ drift with $|\mu''(t)| \le L_\mu$, the gradient bias scales as $O(L_\mu \tau_{\max}^2)$ with the temporal span $\tau_{\max}$ of the active set.
* **Residual Covariance Interpretation (Proposition 2.9)**: Under a rotation-invariant Gaussian prior on the objective Hessian, Powell's kernel $A_{ij} = \tfrac{1}{2}(\boldsymbol{d}_i^\top \boldsymbol{d}_j)^2$ is proportional to the spatial covariance of unmodeled quadratic residuals, so the KKT estimator coincides with generalized least squares at $\rho = \sigma_H^2 / \sigma_\varepsilon^2$.
* **Drift-Compensated Cubic Regularization (Section 3, Algorithm 3.1)**: Combines an $O(n)$ closed-form zero-Hessian cubic regularization step, a drift-compensated acceptance test (Proposition 3.1), FIFO non-center sample replacement, and a covariance-based stopping rule.
* **First-Order Evaluation Complexity (Theorem 4.9)**: Establishes an $O(L_g (f(\boldsymbol{x}_0) - f_{\mathrm{low}}) \varepsilon^{-2})$ iteration and evaluation complexity bound above the noise floor.

---

## Algorithmic Architecture

```mermaid
flowchart TD
    A["Initial Coordinate Stencil Y_0 (2n+1 points)"] --> B["Build Time-Augmented KKT System (A, theta, X_aug)"]
    B --> C["Solve KKT for (c, g_k, gamma_k) and Covariance Metric P_norm"]
    C --> D{"Stopping Test:<br>||g_k|| < kappa_tol * sqrt(tr(R_obs P_gg))"}
    D -- Yes --> E["Return Approximate Stationary Point x_k"]
    D -- No --> F["Compute O(n) Closed-Form Cubic Step s_k"]
    F --> G["Evaluate Channel at x_k + s_k at Timestamp t_new"]
    G --> H["Compute Drift-Compensated Reduction:<br>Ared_k = (F_k - F_new) + gamma_k * (t_new - t_k)"]
    H --> I{"Acceptance Test:<br>Ared_k >= -0.5 * kappa_tol * sqrt(2 R_obs)"}
    I -- Step Accepted --> J["Advance Center x_{k+1} = x_k + s_k<br>Update sigma_{k+1} via ratio r_k = Ared_k / Pred_k"]
    I -- Step Rejected --> K["Retain Center x_{k+1} = x_k<br>Increase sigma_{k+1} = gamma_2 * sigma_k"]
    J --> L["FIFO Update Y_{k+1}:<br>Remove oldest non-center sample, insert new evaluation"]
    K --> L
    L --> B
```

---

## Installation

### Prerequisites
* Python $\ge$ 3.9
* `numpy >= 1.22.0`
* `scipy >= 1.8.0`
* `matplotlib >= 3.5.0`

### Setup
```bash
# Clone the repository
git clone https://github.com/Julius-Valerius/TOBYQA.git
cd TOBYQA

# Install dependencies
pip install -r requirements.txt

# (Optional) Install in editable mode
pip install -e .
```

---

## Quickstart

```python
import numpy as np
from TOBYQA import tobyqa_optimize

# 1. Define a noisy, drifting black-box objective
rng = np.random.default_rng(42)

def drifting_objective(x, t):
    # Latent static objective: Rosenbrock
    f_latent = np.sum(100.0 * (x[1:] - x[:-1]**2)**2 + (1.0 - x[:-1])**2)
    # Channel drift: linear trend + periodic oscillation
    channel_drift = 0.02 * t + 0.1 * np.sin(2.0 * np.pi * t / 50.0)
    # Observation noise
    noise = rng.normal(0.0, 1e-3)
    return float(f_latent + channel_drift + noise)

# 2. Run TOBYQA
n_vars = 4
x_start = np.full(n_vars, 0.5)

x_best, history = tobyqa_optimize(
    obj_func=drifting_objective,
    n_vars=n_vars,
    noise_std=1e-3,
    x_start=x_start,
    max_iter=600,
    verbose=0,
)

print("Optimization finished:")
print(f"  Final iterate: {x_best}")
print(f"  Evaluations used: {len(history)}")
```

---

## Reproducing Paper Results

### 1. Theoretical Verification Scripts
```bash
# Verify Theorem 2.5 (Affine-Drift Invariance) and Theorem 2.7 (Nonlinear Drift Scaling)
python verify_drift_decoupling.py

# Verify Proposition 2.9 (Curvature Residual Covariance Kernel)
python verify_curvature_kernel.py
```

### 2. Benchmark Experiments (65 Scalable CUTEst Problems $\times$ 7 Channels)
The benchmark evaluates 65 scalable unconstrained CUTEst problems across 7 observation channels (`Static`, `LinearDrift`, `PeriodicAdd`, `ChaoticDrift`, `Hetero`, `MultCoupling`, `PeriodicMult`) at dimensions $n \in \{6, 10, 20\}$ over 5 independent noise seeds:
```bash
# Quick smoke test
python run_benchmark.py --smoke

# Full benchmark across CPU cores
python run_benchmark.py --db results/full65.sqlite --workers 16

# Generate LaTeX summary tables
python run_benchmark.py --db results/full65.sqlite --analyze --latex-out Final_paper/tables
```

### 3. Generating Figures
```bash
python gen_figures.py --db results/full65.sqlite --out Final_paper/figures
```

### 4. Compiling the Manuscript
```bash
cd Final_paper
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

---

## Repository Structure

```text
TOBYQA/
├── README.md                      # Documentation and quickstart
├── LICENSE                        # MIT License
├── pyproject.toml                 # Package metadata and build configuration
├── requirements.txt               # Python dependencies
│
├── TOBYQA.py                      # Core TOBYQA algorithm (Algorithm 3.1)
├── KKT_posterior.py               # Time-augmented KKT solver & covariance metric
├── ARC_subproblem.py              # Cubic regularization subproblem & O(n) Cauchy step
├── geometry_step.py               # Optional active-set geometry utilities
│
├── verify_drift_decoupling.py     # Numerical verification of Theorems 2.5 and 2.7
├── verify_curvature_kernel.py     # Monte Carlo verification of Proposition 2.9
│
├── bench_problems.py              # Scalable CUTEst problems & 7 drift channels
├── bench_solvers.py               # Solver wrappers (TOBYQA, NEWUOA, Py-BOBYQA, Nelder-Mead, BFGS)
├── run_benchmark.py               # Parallel SQLite benchmark runner & table generator
├── gen_figures.py                 # Publication figure generator (Moré-Wild data profiles)
├── plot_style.py                  # Matplotlib typography and palette settings
│
└── Final_paper/                   # LaTeX manuscript (SIAM siamart171218)
    ├── main.pdf                   # Compiled manuscript (22 pages)
    ├── main.tex                   # Master LaTeX file
    ├── sec1_introduction.tex      # Section 1: Introduction
    ├── sec2_setting_related.tex   # Section 2: Time-Augmented Interpolation Model
    ├── sec3_method.tex            # Section 3: The TOBYQA Algorithm
    ├── sec4_5_complexity.tex      # Section 4: Complexity Analysis
    ├── sec5_experiments.tex       # Section 5: Numerical Experiments
    ├── sec6_conclusion.tex        # Section 6: Conclusion
    ├── references.bib             # BibTeX bibliography
    ├── figures/                   # Vector PDF and PNG benchmark figures
    └── tables/                    # LaTeX benchmark and ablation tables
```

---

## Citation

```bibtex
@article{YaoXie2026TOBYQA,
  author  = {Haoyu Yao and Pengcheng Xie},
  title   = {{TOBYQA}: A Time-Augmented Model-Based Method for Derivative-Free Optimization under Noise and Temporal Drift},
  journal = {arXiv preprint},
  year    = {2026}
}
```

---

## Contact

* **Haoyu Yao** (Department of Electrical Engineering and Computer Sciences, University of California, Berkeley) — `julius06@foxmail.com`
* **Pengcheng Xie** (Lawrence Berkeley National Laboratory) — `pxie@lbl.gov` *(Corresponding Author)*
