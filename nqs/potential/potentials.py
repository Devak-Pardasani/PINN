from __future__ import annotations

import math
from abc import ABC, abstractmethod

import torch


class Potential1D(ABC):
    """Base class for analytic one-dimensional potentials."""

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(x):
            raise TypeError("x must be a torch.Tensor")

        values = self.value(x)
        if not torch.is_tensor(values):
            raise TypeError("value(x) must return a torch.Tensor")
        if values.device != x.device or values.dtype != x.dtype:
            values = values.to(device=x.device, dtype=x.dtype)

        try:
            return values + torch.zeros_like(x)
        except RuntimeError as exc:
            raise ValueError(
                f"V(x) shape {tuple(values.shape)} is not broadcast-compatible "
                f"with x shape {tuple(x.shape)}."
            ) from exc

    @property
    def domain(self) -> tuple[float, float]:
        return (-1.0, 1.0)

    @abstractmethod
    def value(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate V(x)."""

    def envelope(self, x: torch.Tensor) -> torch.Tensor:
        """Optional multiplicative factor for hard constraints."""

        return torch.ones_like(x)


class AnharmonicQuartic(Potential1D):
    """Harmonic plus quartic confinement: V = 0.5*m*w^2*x^2 + lambda*x^4."""

    def __init__(
        self,
        m: float,
        omega: float = 0.0,
        lam: float = 1.0,
        center: float = 0.0,
        box_half_width: float | None = None,
        hbar: float = 1.0,
    ) -> None:
        if box_half_width is not None and box_half_width <= 0:
            raise ValueError("box_half_width must be positive if provided.")
        if m <= 0:
            raise ValueError("m must be positive.")
        if lam <= 0:
            raise ValueError("lam must be positive.")
        if omega < 0:
            raise ValueError("omega must be non-negative.")
        if hbar <= 0:
            raise ValueError("hbar must be positive.")

        self.m = float(m)
        self.omega = float(omega)
        self.lam = float(lam)
        self.center = float(center)
        self.box_half_width = float(box_half_width) if box_half_width is not None else None
        self.hbar = float(hbar)

    def value(self, x: torch.Tensor) -> torch.Tensor:
        shifted = x - self.center
        mass = torch.as_tensor(self.m, device=x.device, dtype=x.dtype)
        omega = torch.as_tensor(self.omega, device=x.device, dtype=x.dtype)
        lam = torch.as_tensor(self.lam, device=x.device, dtype=x.dtype)
        return 0.5 * mass * omega**2 * shifted**2 + lam * shifted**4

    @property
    def domain(self) -> tuple[float, float]:
        if self.box_half_width is not None:
            half_width = self.box_half_width
        elif self.omega > 0:
            oscillator_length = math.sqrt(self.hbar / (self.m * self.omega))
            quartic_turning_scale = math.sqrt(self.m * self.omega**2 / (2.0 * self.lam))
            half_width = max(5.0, 5.0 * oscillator_length, 5.0 * quartic_turning_scale)
        else:
            half_width = max(5.0, 5.0 * (self.hbar / self.lam) ** 0.25)

        return (self.center - half_width, self.center + half_width)


class Coulomb(Potential1D):
    """Soft-core 1D Coulomb attraction."""

    def __init__(
        self,
        Z: float = 1.0,
        alpha: float = 1.0,
        center: float = 0.0,
        box_half_width: float | None = None,
    ) -> None:
        if box_half_width is not None and box_half_width <= 0:
            raise ValueError("box_half_width must be positive if provided.")
        if Z <= 0:
            raise ValueError("Z must be positive.")
        if alpha <= 0:
            raise ValueError("alpha must be positive.")

        self.Z = float(Z)
        self.alpha = float(alpha)
        self.center = float(center)
        self.box_half_width = float(box_half_width) if box_half_width is not None else None

    def value(self, x: torch.Tensor) -> torch.Tensor:
        shifted = x - self.center
        z = torch.as_tensor(self.Z, device=x.device, dtype=x.dtype)
        alpha = torch.as_tensor(self.alpha, device=x.device, dtype=x.dtype)
        return -z / torch.sqrt(shifted.pow(2) + alpha.pow(2))

    @property
    def domain(self) -> tuple[float, float]:
        half_width = (
            self.box_half_width
            if self.box_half_width is not None
            else max(10.0, 10.0 * self.alpha)
        )
        return (self.center - half_width, self.center + half_width)


class DoubleSquareWell(Potential1D):
    """Two finite square wells separated by distance d."""

    def __init__(
        self,
        V0: float,
        w: float,
        d: float,
        center: float = 0.0,
        outside: float = 0.0,
        box_half_width: float | None = None,
    ) -> None:
        if box_half_width is not None and box_half_width <= 0:
            raise ValueError("box_half_width must be positive if provided.")
        if V0 < 0:
            raise ValueError("V0 must be non-negative.")
        if w <= 0:
            raise ValueError("w must be positive.")
        if d <= 0:
            raise ValueError("d must be positive.")

        self.V0 = float(V0)
        self.w = float(w)
        self.d = float(d)
        self.center = float(center)
        self.outside = float(outside)
        self.box_half_width = float(box_half_width) if box_half_width is not None else None

    def value(self, x: torch.Tensor) -> torch.Tensor:
        half_w = 0.5 * self.w
        half_d = 0.5 * self.d
        left_center = self.center - half_d
        right_center = self.center + half_d

        in_left = (x >= left_center - half_w) & (x <= left_center + half_w)
        in_right = (x >= right_center - half_w) & (x <= right_center + half_w)
        inside = in_left | in_right

        well_value = torch.as_tensor(-self.V0, device=x.device, dtype=x.dtype)
        outside_value = torch.as_tensor(self.outside, device=x.device, dtype=x.dtype)
        return torch.where(inside, well_value, outside_value)

    @property
    def domain(self) -> tuple[float, float]:
        half_width = self.box_half_width
        if half_width is None:
            half_width = 0.5 * self.d + 3.0 * self.w
        return (self.center - half_width, self.center + half_width)


class FiniteSquareWell(Potential1D):
    """Finite square well with depth V0 and width L."""

    def __init__(
        self,
        L: float,
        V0: float,
        center: float = 0.0,
        outside: float = 0.0,
        box_half_width: float | None = None,
    ) -> None:
        if box_half_width is not None and box_half_width <= 0:
            raise ValueError("box_half_width must be positive if provided.")
        if L <= 0:
            raise ValueError("L must be positive.")
        if V0 < 0:
            raise ValueError("V0 must be non-negative.")

        self.L = float(L)
        self.V0 = float(V0)
        self.center = float(center)
        self.outside = float(outside)
        self.box_half_width = float(box_half_width) if box_half_width is not None else None

    def value(self, x: torch.Tensor) -> torch.Tensor:
        inside = (x - self.center).abs() < 0.5 * self.L
        well_value = torch.as_tensor(-self.V0, device=x.device, dtype=x.dtype)
        outside_value = torch.as_tensor(self.outside, device=x.device, dtype=x.dtype)
        return torch.where(inside, well_value, outside_value)

    @property
    def domain(self) -> tuple[float, float]:
        half_width = self.box_half_width if self.box_half_width is not None else 3.0 * self.L
        return (self.center - half_width, self.center + half_width)


class HarmonicOscillator(Potential1D):
    """One-dimensional harmonic oscillator potential."""

    def __init__(
        self,
        m: float,
        omega: float,
        box_half_width: float | None = None,
        hbar: float = 1.0,
    ) -> None:
        if box_half_width is not None and box_half_width <= 0:
            raise ValueError("box_half_width must be positive if provided.")
        if m <= 0:
            raise ValueError("m must be positive.")
        if omega <= 0:
            raise ValueError("omega must be positive.")
        if hbar <= 0:
            raise ValueError("hbar must be positive.")

        self.hbar = float(hbar)
        self.m = float(m)
        self.omega = float(omega)
        self.box_half_width = float(box_half_width) if box_half_width is not None else None

    def value(self, x: torch.Tensor) -> torch.Tensor:
        mass = torch.as_tensor(self.m, device=x.device, dtype=x.dtype)
        omega = torch.as_tensor(self.omega, device=x.device, dtype=x.dtype)
        return 0.5 * mass * omega**2 * x**2

    @property
    def domain(self) -> tuple[float, float]:
        if self.box_half_width is not None:
            half_width = self.box_half_width
        else:
            oscillator_length = math.sqrt(self.hbar / (self.m * self.omega))
            half_width = 5.0 * oscillator_length
        return (-half_width, half_width)

    def envelope(self, x: torch.Tensor) -> torch.Tensor:
        return torch.exp(-0.25 * x**2)


class InfiniteSquareWell(Potential1D):
    """Infinite square well represented on its interior domain."""

    def __init__(self, L: float = 1.0) -> None:
        if L <= 0:
            raise ValueError("L must be positive.")
        self.L = float(L)

    def value(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(x)

    @property
    def domain(self) -> tuple[float, float]:
        return (0.0, self.L)

    def envelope(self, x: torch.Tensor) -> torch.Tensor:
        return x * (self.L - x)


class LinearPotential(Potential1D):
    def __init__(
        self,
        F: float,
        center: float = 0.0,
        offset: float = 0.0,
        box_half_width: float | None = None,
    ) -> None:
        if box_half_width is not None and box_half_width <= 0:
            raise ValueError("box_half_width must be positive if provided.")
        self.F = float(F)
        self.center = float(center)
        self.offset = float(offset)
        self.box_half_width = float(box_half_width) if box_half_width is not None else None

    def value(self, x: torch.Tensor) -> torch.Tensor:
        force = torch.as_tensor(self.F, device=x.device, dtype=x.dtype)
        center = torch.as_tensor(self.center, device=x.device, dtype=x.dtype)
        offset = torch.as_tensor(self.offset, device=x.device, dtype=x.dtype)
        return force * (x - center) + offset

    @property
    def domain(self) -> tuple[float, float]:
        half_width = self.box_half_width if self.box_half_width is not None else 10.0
        return (self.center - half_width, self.center + half_width)


class PeriodicCosine(Potential1D):
    def __init__(
        self,
        V0: float,
        k: float | None = None,
        period: float | None = None,
        center: float = 0.0,
        box_half_width: float | None = None,
        n_periods: int = 5,
    ) -> None:
        if box_half_width is not None and box_half_width <= 0:
            raise ValueError("box_half_width must be positive if provided.")
        if (k is None) == (period is None):
            raise ValueError("Provide exactly one of k or period.")
        if period is not None:
            if period <= 0:
                raise ValueError("period must be positive.")
            k = 2.0 * math.pi / float(period)
        elif k is None or k <= 0:
            raise ValueError("k must be positive.")
        if n_periods <= 0:
            raise ValueError("n_periods must be at least 1.")

        self.V0 = float(V0)
        self.k = float(k)
        self.center = float(center)
        self.box_half_width = float(box_half_width) if box_half_width is not None else None
        self.n_periods = int(n_periods)

    def value(self, x: torch.Tensor) -> torch.Tensor:
        amplitude = torch.as_tensor(self.V0, device=x.device, dtype=x.dtype)
        wave_number = torch.as_tensor(self.k, device=x.device, dtype=x.dtype)
        return amplitude * torch.cos(wave_number * (x - self.center))

    @property
    def domain(self) -> tuple[float, float]:
        half_width = self.box_half_width
        if half_width is None:
            half_width = self.n_periods * math.pi / self.k
        return (self.center - half_width, self.center + half_width)


class QuarticDoubleWell(Potential1D):
    def __init__(
        self,
        a: float,
        b: float,
        center: float = 0.0,
        box_half_width: float | None = None,
    ) -> None:
        if box_half_width is not None and box_half_width <= 0:
            raise ValueError("box_half_width must be positive if provided.")
        if a <= 0:
            raise ValueError("a must be positive.")
        if b <= 0:
            raise ValueError("b must be positive.")

        self.a = float(a)
        self.b = float(b)
        self.center = float(center)
        self.box_half_width = float(box_half_width) if box_half_width is not None else None

    def value(self, x: torch.Tensor) -> torch.Tensor:
        shifted = x - self.center
        a = torch.as_tensor(self.a, device=x.device, dtype=x.dtype)
        b = torch.as_tensor(self.b, device=x.device, dtype=x.dtype)
        return a * shifted**4 - b * shifted**2

    @property
    def domain(self) -> tuple[float, float]:
        if self.box_half_width is not None:
            half_width = self.box_half_width
        else:
            well_distance = math.sqrt(self.b / (2.0 * self.a))
            half_width = max(5.0, 5.0 * well_distance)
        return (self.center - half_width, self.center + half_width)


class RectangleBarrier(Potential1D):
    def __init__(
        self,
        V0: float,
        a: float,
        center: float = 0.0,
        outside: float = 0.0,
        box_half_width: float | None = None,
    ) -> None:
        if box_half_width is not None and box_half_width <= 0:
            raise ValueError("box_half_width must be positive if provided.")
        if a <= 0:
            raise ValueError("a must be positive.")

        self.V0 = float(V0)
        self.a = float(a)
        self.center = float(center)
        self.outside = float(outside)
        self.box_half_width = float(box_half_width) if box_half_width is not None else None

    def value(self, x: torch.Tensor) -> torch.Tensor:
        inside = (x - self.center).abs() <= 0.5 * self.a
        barrier_value = torch.as_tensor(self.V0, device=x.device, dtype=x.dtype)
        outside_value = torch.as_tensor(self.outside, device=x.device, dtype=x.dtype)
        return torch.where(inside, barrier_value, outside_value)

    @property
    def domain(self) -> tuple[float, float]:
        half_width = self.box_half_width if self.box_half_width is not None else 5.0 * self.a
        return (self.center - half_width, self.center + half_width)


class SawtoothPotential(Potential1D):
    def __init__(
        self,
        F: float,
        period: float,
        center: float = 0.0,
        offset: float = 0.0,
        box_half_width: float | None = None,
        n_periods: int = 5,
    ) -> None:
        if box_half_width is not None and box_half_width <= 0:
            raise ValueError("box_half_width must be positive if provided.")
        if period <= 0:
            raise ValueError("period must be positive.")
        if n_periods <= 0:
            raise ValueError("n_periods must be at least 1.")

        self.F = float(F)
        self.period = float(period)
        self.center = float(center)
        self.offset = float(offset)
        self.box_half_width = float(box_half_width) if box_half_width is not None else None
        self.n_periods = int(n_periods)

    def value(self, x: torch.Tensor) -> torch.Tensor:
        period = torch.as_tensor(self.period, device=x.device, dtype=x.dtype)
        force = torch.as_tensor(self.F, device=x.device, dtype=x.dtype)
        offset = torch.as_tensor(self.offset, device=x.device, dtype=x.dtype)
        phase = torch.remainder(x - self.center + 0.5 * period, period) - 0.5 * period
        return force * phase + offset

    @property
    def domain(self) -> tuple[float, float]:
        half_width = self.box_half_width
        if half_width is None:
            half_width = 0.5 * self.n_periods * self.period
        return (self.center - half_width, self.center + half_width)


class StepPotential(Potential1D):
    def __init__(
        self,
        x0: float,
        V_left: float = 0.0,
        V_right: float = 1.0,
        box_half_width: float | None = None,
    ) -> None:
        if box_half_width is not None and box_half_width <= 0:
            raise ValueError("box_half_width must be positive if provided.")

        self.x0 = float(x0)
        self.V_left = float(V_left)
        self.V_right = float(V_right)
        self.box_half_width = float(box_half_width) if box_half_width is not None else None

    def value(self, x: torch.Tensor) -> torch.Tensor:
        left_value = torch.as_tensor(self.V_left, device=x.device, dtype=x.dtype)
        right_value = torch.as_tensor(self.V_right, device=x.device, dtype=x.dtype)
        return torch.where(x >= self.x0, right_value, left_value)

    @property
    def domain(self) -> tuple[float, float]:
        half_width = self.box_half_width if self.box_half_width is not None else 10.0
        return (self.x0 - half_width, self.x0 + half_width)
