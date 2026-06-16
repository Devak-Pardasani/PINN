import matplotlib.pyplot as plt
import torch

from generalizedNN import TISENN
from nqs.potential import InfiniteSquareWell


def main() -> None:
    potential = InfiniteSquareWell(L=1.0)
    model = TISENN(hidden=512, depth=5, E_knot=4.9)

    model.fit(potential=potential, steps=2000, n_collocation=1024, lr=1e-3, alpha=0.5)

    a, b = potential.domain
    x_grid = torch.linspace(a, b, 400).view(-1, 1)
    potential_values = potential(x_grid).detach().cpu().squeeze(-1).numpy()
    x_values = x_grid.detach().cpu().squeeze(-1).numpy()

    plot_potential(x=x_values, potential_values=potential_values)
    print_model_summary(model=model, potential=potential, a=a, b=b)
    plot_wavefunction(model=model, potential=potential, a=a, b=b)


def print_model_summary(model: TISENN, potential: InfiniteSquareWell, a: float, b: float) -> None:
    model.eval()
    with torch.no_grad():
        x_dense = torch.linspace(a, b, 600, dtype=torch.get_default_dtype()).view(-1, 1)
        psi_dense = model.psi(potential=potential, x=x_dense)
        norm = torch.trapz(psi_dense[:, 0] ** 2, x_dense[:, 0])

    print(f"Learned energy E = {model.E.item():.8f}")
    print(f"Integral |psi(x)|^2 dx = {norm.item():.6f}")


def plot_potential(x, potential_values) -> None:
    plt.figure()
    plt.plot(x, potential_values, label="V(x)")
    plt.xlabel("x")
    plt.ylabel("V(x)")
    plt.title("Potential")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_wavefunction(model: TISENN, potential: InfiniteSquareWell, a: float, b: float) -> None:
    with torch.no_grad():
        x_grid = torch.linspace(a, b, 600).view(-1, 1)
        psi = model.psi(potential=potential, x=x_grid).squeeze(-1)

        norm = torch.trapz(psi**2, x_grid.squeeze(-1))
        psi = psi / torch.sqrt(norm + 1e-15)

        x_values = x_grid.squeeze(-1).cpu().numpy()
        psi_values = psi.cpu().numpy()

    plt.figure()
    plt.plot(x_values, psi_values, label="PINN psi(x)")
    plt.xlabel("x")
    plt.ylabel("psi(x)")
    plt.title(f"Wavefunction (E = {model.E.item():.6f})")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
