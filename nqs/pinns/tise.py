from collections.abc import Callable

import torch
import torch.nn as nn


class MLP(nn.Module):
    """Small tanh MLP used to approximate a 1D wavefunction."""

    def __init__(
        self,
        in_dim: int = 1,
        hidden: int = 128,
        depth: int = 4,
        out_dim: int = 1,
    ) -> None:
        super().__init__()

        layers: list[nn.Module] = []
        width = in_dim
        for _ in range(depth):
            layers.extend([nn.Linear(width, hidden), nn.Tanh()])
            width = hidden
        layers.append(nn.Linear(width, out_dim))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def second_derivative(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Return d2y/dx2 using autograd."""

    if not x.requires_grad:
        raise RuntimeError("x.requires_grad must be True to compute derivatives.")

    dy_dx = torch.autograd.grad(
        outputs=y,
        inputs=x,
        grad_outputs=torch.ones_like(y),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]

    return torch.autograd.grad(
        outputs=dy_dx,
        inputs=x,
        grad_outputs=torch.ones_like(dy_dx),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]


class TISEPINN(nn.Module):
    """PINN for the 1D time-independent Schrodinger equation."""

    def __init__(
        self,
        potential: Callable[[torch.Tensor], torch.Tensor],
        hbar: float = 1.0,
        m: float = 1.0,
        *,
        hidden: int = 256,
        depth: int = 5,
        energy_init: float = 1.0,
    ) -> None:
        super().__init__()
        self.net = MLP(in_dim=1, hidden=hidden, depth=depth, out_dim=1)
        self.potential = potential
        self.hbar = float(hbar)
        self.m = float(m)
        self.E = nn.Parameter(torch.tensor(energy_init, dtype=torch.get_default_dtype()))

    def psi(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate the wavefunction approximation."""

        if x.ndim == 1:
            x = x.view(-1, 1)
        return self.net(x)

    def residual(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate the TISE residual at collocation points."""

        if not x.requires_grad:
            x = x.clone().detach().requires_grad_(True)

        psi = self.psi(x)
        psi_xx = second_derivative(psi, x)

        h2_over_2m = self.hbar**2 / (2.0 * self.m)
        return -h2_over_2m * psi_xx + self.potential(x) * psi - self.E * psi

    def boundary_loss(self, a: float, b: float, n_bc: int = 16) -> torch.Tensor:
        """Penalize homogeneous Dirichlet boundary values at x=a and x=b."""

        if n_bc < 1:
            raise ValueError("n_bc must be at least 1.")

        param = next(self.parameters())
        xa = torch.full((n_bc, 1), float(a), device=param.device, dtype=param.dtype)
        xb = torch.full((n_bc, 1), float(b), device=param.device, dtype=param.dtype)

        return self.psi(xa).pow(2).mean() + self.psi(xb).pow(2).mean()
