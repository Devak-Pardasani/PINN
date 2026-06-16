import torch

from nqs.pinns import TISEPINN
from nqs.potential import InfiniteSquareWell


def test_tise_pinn_residual_and_boundary_loss_are_scalars_or_grid_shaped():
    potential = InfiniteSquareWell(L=1.0)
    model = TISEPINN(potential)
    x = torch.linspace(0.0, 1.0, 16).view(-1, 1).requires_grad_(True)

    residual = model.residual(x)
    boundary = model.boundary_loss(*potential.domain)

    assert residual.shape == x.shape
    assert boundary.ndim == 0
