import math

import numpy as np

from nqs.baselines import solve_schrodinger_1d


def test_infinite_well_finite_difference_matches_first_eigenvalue():
    result = solve_schrodinger_1d(
        potential=lambda x: np.zeros_like(x),
        domain=(0.0, 1.0),
        num_points=300,
        num_states=2,
    )

    expected = 0.5 * math.pi**2

    assert result.eigenvalues.shape == (2,)
    assert result.eigenvectors.shape[1] == 2
    assert abs(result.eigenvalues[0] - expected) < 0.02
