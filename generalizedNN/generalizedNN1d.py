import torch
import torch.nn as nn

from nqs.pinns import MLP, second_derivative
from nqs.potential import Potential1D


def set_precision(dtype: torch.dtype = torch.float64) -> None:
    torch.set_default_dtype(dtype)


class TISENN(nn.Module):
    """Potential-conditioned PINN for the 1D time-independent Schrodinger equation."""

    def __init__(
        self,
        hbar: float = 1.0,
        m: float = 1.0,
        hidden: int = 256,
        depth: int = 5,
        E_knot: float = 1.0,
    ) -> None:
        super().__init__()
        set_precision()

        self.a = -5.0
        self.b = 5.0
        self.hbar = float(hbar)
        self.m = float(m)

        self.net = MLP(in_dim=3, hidden=hidden, depth=depth, out_dim=1)
        self.E = nn.Parameter(torch.tensor(E_knot, dtype=torch.get_default_dtype()))

    def psi(self, potential: Potential1D, x: torch.Tensor) -> torch.Tensor:
        """Evaluate psi(x; V, E) = envelope(x) * MLP([x, V(x), E])."""

        if x.ndim == 1:
            x = x.view(-1, 1)

        potential_values = potential(x)
        energy_column = self.E.expand_as(x)
        features = torch.cat([x, potential_values, energy_column], dim=1)

        return potential.envelope(x) * self.net(features)

    def residual(self, potential: Potential1D, x: torch.Tensor) -> torch.Tensor:
        if not x.requires_grad:
            x = x.clone().detach().requires_grad_(True)

        psi = self.psi(potential=potential, x=x)
        psi_xx = second_derivative(psi, x)

        h2_over_2m = self.hbar**2 / (2.0 * self.m)
        return -h2_over_2m * psi_xx + potential(x) * psi - self.E * psi

    @torch.no_grad()
    def eval_on_grid(
        self,
        potential: Potential1D,
        M: int = 512,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        param = next(self.parameters())
        x_grid = torch.linspace(self.a, self.b, M, device=param.device, dtype=param.dtype).view(
            -1, 1
        )
        return x_grid, self.psi(potential=potential, x=x_grid)

    @torch.no_grad()
    def predict(self, potential: Potential1D, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        return self.psi(potential=potential, x=x)

    def fit(
        self,
        *,
        potential: Potential1D,
        steps: int = 5000,
        n_collocation: int = 1024,
        lr: float = 1e-3,
        log_interval: int = 500,
        alpha: float = 0.5,
    ) -> None:
        """Train with PDE residual plus a soft normalization penalty."""

        param = next(self.parameters())
        device = param.device
        dtype = param.dtype
        self.a, self.b = map(float, potential.domain)

        optimizer = torch.optim.AdamW(
            [
                {
                    "params": [p for name, p in self.named_parameters() if name != "E"],
                    "lr": lr,
                    "weight_decay": 1e-4,
                },
                {"params": [self.E], "lr": lr, "weight_decay": 0.0},
            ]
        )

        def sample_x(count: int) -> torch.Tensor:
            x = torch.rand((count, 1), device=device, dtype=dtype) * (self.b - self.a) + self.a
            return x.requires_grad_(True)

        for step in range(1, steps + 1):
            optimizer.zero_grad(set_to_none=True)

            x = sample_x(n_collocation)
            x_grid = torch.linspace(self.a, self.b, 400, device=device, dtype=dtype).view(-1, 1)
            psi_grid = self.psi(potential=potential, x=x_grid)

            density = psi_grid[:, 0] ** 2
            norm = torch.trapz(density, x_grid[:, 0])
            norm_factor = 1.0 / torch.sqrt(norm + 1e-15)

            psi_norm = norm_factor * self.psi(potential=potential, x=x)
            psi_xx_norm = second_derivative(psi_norm, x)

            h2_over_2m = self.hbar**2 / (2.0 * self.m)
            residual = -h2_over_2m * psi_xx_norm + potential(x) * psi_norm - self.E * psi_norm

            pde_loss = residual.pow(2).mean()
            amp_loss = (norm - 1.0).pow(2)
            loss = pde_loss + alpha * amp_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            optimizer.step()

            if step % log_interval == 0 or step in {1, steps}:
                residual_mse = residual.pow(2).mean().item()
                print(
                    f"step {step:5d} | "
                    f"E={self.E.item():.8f} | "
                    f"residual MSE {residual_mse:.3e} | "
                    f"loss {loss.item():.3e} | "
                    f"norm={norm.item():.3e}"
                )
