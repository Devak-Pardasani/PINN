from collections.abc import Iterable

import torch


def _prep_grid(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x_1d = x.squeeze(-1) if x.ndim == 2 and x.shape[-1] == 1 else x
    if x_1d.ndim != 1:
        raise ValueError(f"x must be 1D or (N, 1); got shape {tuple(x.shape)}")
    if y.shape[0] != x.shape[0]:
        raise ValueError("psi and x must share the same leading dimension.")

    x_sorted, indices = torch.sort(x_1d)
    y_sorted = y.index_select(0, indices)
    return x_sorted, y_sorted


def _as_column_free(y: torch.Tensor) -> torch.Tensor:
    if y.ndim == 2 and y.shape[-1] == 1:
        return y.squeeze(-1)
    return y


def normalize(psi: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Return the integral of |psi|^2 over x."""

    x_sorted, psi_sorted = _prep_grid(x, psi)
    density = (psi_sorted.conj() * psi_sorted).real
    return torch.trapz(_as_column_free(density), x_sorted)


def overlap(psi_a: torch.Tensor, psi_b: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Return <psi_a | psi_b> over the sampled grid."""

    x_sorted, a_sorted = _prep_grid(x, psi_a)
    _, b_sorted = _prep_grid(x, psi_b)
    product = a_sorted.conj() * b_sorted
    return torch.trapz(_as_column_free(product), x_sorted)


def normalization_loss(psi: torch.Tensor, x: torch.Tensor, target: float = 1.0) -> torch.Tensor:
    """Squared penalty for enforcing integral |psi|^2 dx = target."""

    norm = normalize(psi, x)
    return (norm - psi.new_tensor(target, dtype=norm.dtype)) ** 2


def orthogonality_loss(psis: Iterable[torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    """Pairwise squared-overlap penalty for a set of candidate eigenstates."""

    states = list(psis)
    if not states:
        raise ValueError("orthogonality_loss requires at least one state.")

    first = states[0]
    dtype = (first.real if torch.is_complex(first) else first).dtype
    loss = torch.zeros((), device=first.device, dtype=dtype)

    for i, psi_i in enumerate(states):
        for psi_j in states[i + 1 :]:
            ov = overlap(psi_i, psi_j, x)
            loss = loss + (ov.conj() * ov).real

    return loss


def gram_schmidt(
    psis: Iterable[torch.Tensor],
    x: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> list[torch.Tensor]:
    """Orthogonalize sampled states with the grid overlap as the inner product."""

    orthonormal: list[torch.Tensor] = []
    for psi in psis:
        candidate = psi
        for basis in orthonormal:
            candidate = candidate - overlap(basis, candidate, x) * basis

        norm = torch.sqrt(normalize(candidate, x).real.clamp_min(eps))
        orthonormal.append(candidate / norm)

    return orthonormal
