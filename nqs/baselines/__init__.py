"""Reference solvers used to benchmark PINN eigenstates."""

from .finite_difference import FiniteDifferenceResult, solve_schrodinger_1d

__all__ = ["FiniteDifferenceResult", "solve_schrodinger_1d"]
