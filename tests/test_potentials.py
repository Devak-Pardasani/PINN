import torch

from nqs.potential import (
    AnharmonicQuartic,
    Coulomb,
    DoubleSquareWell,
    FiniteSquareWell,
    HarmonicOscillator,
    InfiniteSquareWell,
    LinearPotential,
    PeriodicCosine,
    QuarticDoubleWell,
    RectangleBarrier,
    SawtoothPotential,
    StepPotential,
)


def test_potentials_preserve_shape_dtype_and_device():
    potentials = [
        AnharmonicQuartic(m=1.0),
        Coulomb(Z=1.0),
        DoubleSquareWell(V0=1.0, w=0.5, d=2.0),
        FiniteSquareWell(L=1.0, V0=2.0),
        HarmonicOscillator(m=1.0, omega=1.0),
        InfiniteSquareWell(L=1.0),
        LinearPotential(F=0.5),
        PeriodicCosine(V0=1.0, period=2.0),
        QuarticDoubleWell(a=1.0, b=1.0),
        RectangleBarrier(V0=1.0, a=0.5),
        SawtoothPotential(F=1.0, period=1.0),
        StepPotential(x0=0.0),
    ]
    x = torch.linspace(-1.0, 1.0, 11, dtype=torch.float64).view(-1, 1)

    for potential in potentials:
        values = potential(x)
        assert values.shape == x.shape
        assert values.dtype == x.dtype
        assert values.device == x.device
        assert potential.domain[0] < potential.domain[1]


def test_infinite_square_well_domain_and_envelope_match_width():
    potential = InfiniteSquareWell(L=2.0)
    x = torch.tensor([[0.0], [1.0], [2.0]])

    assert potential.domain == (0.0, 2.0)
    assert torch.allclose(potential.envelope(x), torch.tensor([[0.0], [1.0], [0.0]]))
