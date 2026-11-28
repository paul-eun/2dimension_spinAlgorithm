# BKT Transition Analysis in the 2D XY Model

Numerical study of the Berezinskii-Kosterlitz-Thouless (BKT) transition in the two-dimensional XY model using Monte Carlo simulation, correlation-function analysis, helicity modulus, vortex-antivortex observables, and machine-learning methods.

This repository contains the final analysis code and selected numerical results used for our research poster:

**“2차원 XY 스핀 모델의 BKT 상전이 분석: CNN 온도 예측과 물리적 특성 분석”**

## Model

The model is defined by

\[
\mathbf{S}_i=(\cos\theta_i,\sin\theta_i), \qquad
H=-J\sum_{\langle ij\rangle}\cos(\theta_i-\theta_j),
\]

with \(J=1\), \(k_B=1\), and periodic boundary conditions.

The spin correlation function is

\[
G(r)=\langle\cos(\theta_i-\theta_{i+r})\rangle.
\]

Below the BKT transition, \(G(r)\sim r^{-\eta(T)}\); above it, correlations decay exponentially. At the transition, \(\eta(T_{\mathrm{BKT}})=1/4\).

## Main Results

- **Correlation exponent:** for \(L=256\), the \(\eta=1/4\) crossing gives a finite-size estimate \(T_{\mathrm{BKT}}\approx0.913\).
- **Helicity modulus:** finite-size extrapolation of the \(\Upsilon=2T/\pi\) crossings gives \(T_{\mathrm{BKT}}\approx0.894\), close to the expected value \(0.893\).
- **Vortex analysis:** vortex proliferation increases with temperature, while vortex-antivortex pairing progressively weakens through the BKT region.
- **Machine learning:** CNN phase classification and correlation-exponent regression were studied as auxiliary/comparative tools. The phase-classification transition estimates are systematically higher than the helicity-modulus estimate.

## Repository Structure

```text
.
├── simulation/
│   ├── XYmodel.py
│   └── xy_model_numba.py
├── physics_analysis/
│   ├── correlation/
│   ├── helicity/
│   └── vortex/
├── machine_learning/
│   ├── phase_classification/
│   └── eta_regression/
├── visualization/
│   └── vortex_map/
├── results/
│   ├── helicity/
│   └── phase_classification/
└── README.md
```

## Simulation

Core Monte Carlo simulation code is stored in `simulation/`. The Numba-accelerated implementation is `simulation/xy_model_numba.py`.

Large generated spin configurations and intermediate datasets are excluded from version control.

## Physics Analysis

- Correlation analysis: `physics_analysis/correlation/`
- Helicity modulus: `physics_analysis/helicity/helicity_modulus.py`
- Vortex analysis: `physics_analysis/vortex/`
- Poster vortex-map exporter: `visualization/vortex_map/export_dense_vortex_poster.py`

## Machine Learning

- Phase classification: `machine_learning/phase_classification/`
- Correlation-exponent regression: `machine_learning/eta_regression/`

Selected compact outputs used for the final analysis are retained under `results/`.

## Authors

Kim Yeonwoo, Kim Jihwan, Eun Suhyeon, Lee Dahyun, Jung Jiwoo, Choi Yujeong, Hwang Dohyun

Department of Physics, Hanyang University
