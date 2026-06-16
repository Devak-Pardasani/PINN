from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.linalg import eigh_tridiagonal

_trapz = getattr(np, "trapezoid", np.trapz)


@dataclass(frozen=True)
class FiniteDifferenceResult:
    """Eigenpairs from a second-order central-difference Hamiltonian."""

    x: np.ndarray
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray


def solve_schrodinger_1d(
    potential: Callable[[np.ndarray], np.ndarray],
    domain: tuple[float, float],
    *,
    num_points: int = 512,
    num_states: int = 4,
    hbar: float = 1.0,
    mass: float = 1.0,
) -> FiniteDifferenceResult:
    """Solve the 1D TISE on a Dirichlet grid with finite differences.

    The returned grid contains only interior points. Eigenvectors are normalized
    in the discrete L2 sense so that trapz(|psi|^2, x) is approximately one.
    """

    if num_points < 3:
        raise ValueError("num_points must be at least 3.")
    if num_states < 1:
        raise ValueError("num_states must be at least 1.")
    if hbar <= 0:
        raise ValueError("hbar must be positive.")
    if mass <= 0:
        raise ValueError("mass must be positive.")

    a, b = map(float, domain)
    if not a < b:
        raise ValueError("domain must be ordered as (a, b) with a < b.")

    x_full = np.linspace(a, b, num_points)
    dx = x_full[1] - x_full[0]
    x = x_full[1:-1]

    v = np.asarray(potential(x), dtype=float)
    if v.shape != x.shape:
        try:
            v = np.broadcast_to(v, x.shape)
        except ValueError as exc:
            raise ValueError("potential(x) must return values broadcastable to x.") from exc

    kinetic = hbar**2 / (2.0 * mass * dx**2)
    diagonal = 2.0 * kinetic + v
    off_diagonal = -kinetic * np.ones(x.size - 1)

    upper = min(num_states - 1, x.size - 1)
    eigenvalues, eigenvectors = eigh_tridiagonal(
        diagonal,
        off_diagonal,
        select="i",
        select_range=(0, upper),
    )

    for col in range(eigenvectors.shape[1]):
        norm = np.sqrt(_trapz(eigenvectors[:, col] ** 2, x))
        eigenvectors[:, col] /= norm

    return FiniteDifferenceResult(x=x, eigenvalues=eigenvalues, eigenvectors=eigenvectors)
