# Orthogonality-Constrained PINNs for Schrodinger Eigenstates (1D)

This repository contains a small PyTorch codebase for solving one-dimensional,
time-independent Schrodinger eigenvalue problems with physics-informed neural
networks. The current focus is boundary-constrained, normalized ground-state
training on analytic potentials, with utilities for extending the model to
multiple eigenstates through orthogonality regularization.

## What is here

- `nqs.pinns.TISEPINN`: a PINN for the 1D time-independent Schrodinger equation.
- `nqs.potential`: analytic 1D potentials including the infinite square well,
  harmonic oscillator, finite wells, barriers, and periodic/step examples.
- `nqs.losses`: normalization, overlap, orthogonality penalty, and Gram-Schmidt
  helpers for multi-eigenstate experiments.
- `nqs.baselines`: a finite-difference eigensolver for reference eigenvalues and
  wavefunctions.
- `generalizedNN`: an experiment prototype that conditions the network on
  `x`, `V(x)`, and a learned energy.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Quick Checks

Run the test suite:

```bash
pytest
```

Run the infinite-well prototype:

```bash
python -m generalizedNN.run
```

The plotting script trains a model on the infinite square well, reports the
learned eigenvalue and normalization integral, then plots the potential and
wavefunction.

## Project Direction

The code is set up for a staged workflow:

1. Train single-state PINNs with PDE residual, boundary, and normalization losses.
2. Validate against analytic systems such as the infinite well and harmonic
   oscillator.
3. Learn several eigenstates together using overlap penalties or Gram-Schmidt
   orthogonalization.
4. Compare PINN eigenvalues and excited-state stability against the
   finite-difference baseline.
