"""Independent proper priors. Dynesty always receives variance coordinates."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.special import erfinv, gammainccinv, ndtri, stdtrit


@dataclass(frozen=True)
class VariancePrior:
    """One variance. Methods ending in _sd put their distribution on its square root."""

    family: str
    x: float
    y: float = 0.0

    @classmethod
    def half_normal_sd(cls, scale):
        return cls("half_normal_sd", scale)

    @classmethod
    def half_t_sd(cls, df, scale):
        return cls("half_t_sd", df, scale)

    @classmethod
    def lognormal_sd(cls, log_mean, log_sd):
        return cls("lognormal_sd", log_mean, log_sd)

    @classmethod
    def pc_sd(cls, u, alpha):
        """PC prior with P(sqrt(variance) > u) = alpha and base SD zero.

        Use u > 0 and 0 < alpha < 1, as in R-INLA's pc.prec on the
        reciprocal variance. For example, pc_sd(u=2.0, alpha=0.05)
        puts 95% of the prior mass below a variance of 4.0.
        """
        return cls("pc_sd", u, alpha)

    @classmethod
    def inverse_gamma(cls, shape, scale):
        return cls("inverse_gamma", shape, scale)

    @classmethod
    def uniform(cls, low, high):
        return cls("uniform", low, high)

    @classmethod
    def log_uniform(cls, low, high):
        return cls("log_uniform", low, high)

    def __post_init__(self):
        valid = {
            "half_normal_sd": self.x > 0,
            "half_t_sd": self.x > 0 and self.y > 0,
            "lognormal_sd": self.y > 0,
            "pc_sd": self.x > 0 and 0 < self.y < 1,
            "inverse_gamma": self.x > 0 and self.y > 0,
            "uniform": 0 <= self.x < self.y,
            "log_uniform": 0 < self.x < self.y,
        }
        if not (
            math.isfinite(self.x)
            and math.isfinite(self.y)
            and valid.get(self.family, False)
        ):
            raise ValueError(f"Invalid variance prior {self}")

    def quantile(self, u):
        # The sampler can supply exact endpoints. Avoid infinities or zero there.
        u = min(max(float(u), np.finfo(float).eps), 1.0 - np.finfo(float).eps)
        if self.family == "half_normal_sd":
            return 2.0 * (self.x * erfinv(u)) ** 2
        if self.family == "half_t_sd":
            return (self.y * stdtrit(self.x, (1.0 - u) / 2.0)) ** 2
        if self.family == "lognormal_sd":
            return math.exp(2.0 * (self.x + self.y * ndtri(u)))
        if self.family == "pc_sd":
            # x is the SD threshold, y the tail probability, u the unit-cube draw.
            rate = -math.log(self.y) / self.x
            sd = -math.log1p(-u) / rate
            return sd ** 2
        if self.family == "inverse_gamma":
            return self.y / gammainccinv(self.x, u)
        if self.family == "uniform":
            return self.x + (self.y - self.x) * u
        return math.exp((1 - u) * math.log(self.x) + u * math.log(self.y))


@dataclass(frozen=True)
class Priors:
    """beta entries follow model.beta_names. a_bounds applies only on a 2D grid."""

    beta_mean: float | Sequence[float] = 0.0
    beta_sd: float | Sequence[float] = 5.0
    noise: VariancePrior = field(
        default_factory=lambda: VariancePrior.half_normal_sd(1.5)
    )
    smooth: VariancePrior | Mapping[str, VariancePrior] = field(
        default_factory=lambda: VariancePrior.half_normal_sd(3.0)
    )
    spatial: VariancePrior = field(
        default_factory=lambda: VariancePrior.half_normal_sd(3.0)
    )
    a_bounds: tuple[float, float] = (0.01, 1.99)
    a_shape: tuple[float, float] = (1.0, 1.0)

    rho_bounds: tuple[float, float] = (0.0, 0.999)
    rho_shape: tuple[float, float] = (1.0, 1.0)

    def resolve(self, p, nonlinear):
        mean = np.broadcast_to(np.asarray(self.beta_mean, dtype=float), (p,)).copy()
        sd = np.broadcast_to(np.asarray(self.beta_sd, dtype=float), (p,)).copy()
        if not (np.isfinite(mean).all() and np.isfinite(sd).all() and (sd > 0).all()):
            raise ValueError("beta_mean and beta_sd must be finite with positive SDs")
        if isinstance(self.smooth, Mapping):
            if set(self.smooth) != set(nonlinear):
                raise ValueError(f"smooth prior keys must match {nonlinear}")
            smooth = [self.smooth[name] for name in nonlinear]
        else:
            smooth = [self.smooth] * len(nonlinear)
        priors = (self.noise, *smooth, self.spatial)
        if not all(isinstance(t, VariancePrior) for t in priors):
            raise TypeError("Use VariancePrior for noise, smooth and spatial priors")
        lo, hi = self.a_bounds
        if not 0 < lo < hi < 2:
            raise ValueError("a_bounds must satisfy 0 < lower < upper < 2")
        if len(self.a_shape) != 2 or not all(
            math.isfinite(v) and v > 0 for v in self.a_shape
        ):
            raise ValueError("a_shape requires two finite positive beta shapes")
        low, high = self.rho_bounds
        if not 0 <= low < high <= 1:
            raise ValueError("Use 0 <= rho lower < upper <= 1")
        if len(self.rho_shape) != 2 or not all(
            math.isfinite(v) and v > 0 for v in self.rho_shape
        ):
            raise ValueError("rho_shape requires two finite positive beta shapes")
        return mean, sd, priors
