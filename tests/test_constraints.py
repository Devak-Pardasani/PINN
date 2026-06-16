import torch

from nqs.losses import gram_schmidt, normalization_loss, normalize, orthogonality_loss, overlap


def test_normalization_loss_is_zero_for_unit_constant_on_unit_interval():
    x = torch.linspace(0.0, 1.0, 64).view(-1, 1)
    psi = torch.ones_like(x)

    assert torch.isclose(normalization_loss(psi, x), torch.tensor(0.0))


def test_overlap_and_orthogonality_penalty_for_sine_modes():
    x = torch.linspace(0.0, 1.0, 512).view(-1, 1)
    psi_1 = torch.sqrt(torch.tensor(2.0)) * torch.sin(torch.pi * x)
    psi_2 = torch.sqrt(torch.tensor(2.0)) * torch.sin(2.0 * torch.pi * x)

    assert overlap(psi_1, psi_2, x).abs() < 1e-5
    assert orthogonality_loss([psi_1, psi_2], x) < 1e-8


def test_gram_schmidt_returns_normalized_orthogonal_states():
    x = torch.linspace(0.0, 1.0, 256).view(-1, 1)
    psi_1 = torch.ones_like(x)
    psi_2 = x.clone()

    q_1, q_2 = gram_schmidt([psi_1, psi_2], x)

    assert torch.isclose(normalize(q_1, x), torch.tensor(1.0), atol=1e-4)
    assert torch.isclose(normalize(q_2, x), torch.tensor(1.0), atol=1e-4)
    assert overlap(q_1, q_2, x).abs() < 1e-4
