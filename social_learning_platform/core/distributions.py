"""Probability distributions for per-agent values, assigned to groups of agents.

A *distribution plan* splits the agents into groups (rows) and draws the values of every agent
of a group from that group's distributions. What a row defines is the parameter's *layout*:
one or more *components* (one value per agent each, e.g. an initial opinion, or a belief in
the true state and the shares of the other states), and optionally a few *modes* that change
the components. A parameter declares its layout by key (``Parameter.layout``); the default,
``"single"``, is one value on the parameter's range.

Conventions:

- Every distribution is truncated to its component's domain: its density is kept on the
  domain and rescaled to integrate to 1. No value falls outside, and no probability piles up
  on the bounds, as clipping would do. An open domain also excludes the bounds themselves.
- Distributions defined on [0, ∞) (log-normal, exponential) start at the lower end of the
  domain. The beta distribution is rescaled from [0, 1] to the domain.
- Values are drawn by inversion (Devroye 1986, Sect. II.2): agent i gets ``F⁻¹(u_i)``, where
  ``F`` is the truncated distribution function and ``u_i`` is one uniform number per agent,
  drawn in agent order. An agent keeps its ``u_i`` whatever its group, so changing one group
  only redraws the agents of that group.

Reference: Devroye, L. (1986). *Non-Uniform Random Variate Generation*. Springer.
https://doi.org/10.1007/978-1-4613-8643-8
"""

from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any, ClassVar

import numpy as np

from .parameters import CUSTOM, Parameter, required_number
from .registry import Registry

MIN_MASS = 1e-6  # smallest probability a distribution may put on the domain
MAX_AGENT = 99_999  # largest agent number accepted in a group (guards against huge ranges)
CURVE_POINTS = 401  # points of a plotted density

_STANDARD_NORMAL = NormalDist()
_TOKEN = re.compile(r"^(\d+)(?:\s*[-–]\s*(\d+))?$")  # "7" or "3-12" (hyphen or en dash)


@dataclass(frozen=True)
class Domain:
    """Interval that every drawn value lies in: ``[low, high]``, or ``(low, high)`` if not closed."""

    low: float
    high: float
    closed: bool = True

    def __post_init__(self) -> None:
        if not (math.isfinite(self.low) and math.isfinite(self.high) and self.low < self.high):
            raise ValueError(f"A domain needs finite bounds with low < high, not [{self.low}, {self.high}].")

    @property
    def width(self) -> float:
        return self.high - self.low

    @property
    def middle(self) -> float:
        return (self.low + self.high) / 2

    def describe(self) -> str:
        return f"[{self.low:g}, {self.high:g}]" if self.closed else f"({self.low:g}, {self.high:g})"

    def keep_inside(self, x: np.ndarray) -> np.ndarray:
        """Clip ``x`` into the domain; for an open one, to the nearest values inside the bounds."""
        if self.closed:
            return np.clip(x, self.low, self.high)
        return np.clip(x, np.nextafter(self.low, self.high), np.nextafter(self.high, self.low))


def domain_of(parameter: Parameter) -> Domain:
    """Domain of a ``"distribution"`` parameter: its minimum and maximum."""
    return Domain(float(parameter.minimum), float(parameter.maximum))


def _number(key: str, label: str, default: float, low: float, high: float,
            symbol: str = "") -> Parameter:
    """Float parameter of a distribution, rounded so the bounds read well in messages."""
    return Parameter(key, label, "float", round(default, 6), symbol=symbol,
                     minimum=round(low, 6), maximum=round(high, 6), step=None)


# --------------------------------------------------------------------------- distributions


class Distribution(ABC):
    """A family of distributions with its parameters.

    Subclasses give the density ``pdf`` and the distribution function ``cdf`` of the
    untruncated distribution; ``ppf`` (the inverse of ``cdf``) defaults to a safeguarded
    Newton search, and should be overridden when a closed form exists. ``description`` is
    the plain-language summary shown to users.
    """

    key: ClassVar[str]
    label: ClassVar[str]
    description: ClassVar[str]

    @abstractmethod
    def parameters(self, domain: Domain) -> tuple[Parameter, ...]:
        """Parameter specs, with ranges and defaults suited to ``domain``."""

    def check(self, values: Mapping[str, float], domain: Domain) -> None:
        """Raise ``ValueError`` when the parameter values are inconsistent with each other."""

    @abstractmethod
    def pdf(self, x: np.ndarray, values: Mapping[str, float], domain: Domain) -> np.ndarray:
        """Density of the untruncated distribution."""

    @abstractmethod
    def cdf(self, x: np.ndarray, values: Mapping[str, float], domain: Domain) -> np.ndarray:
        """Distribution function of the untruncated distribution."""

    def ppf(self, p: np.ndarray, values: Mapping[str, float], domain: Domain) -> np.ndarray:
        """Smallest x in the domain with ``cdf(x) >= p``, found numerically."""
        return _invert(lambda x: self.cdf(x, values, domain), lambda x: self.pdf(x, values, domain),
                       p, domain)

    def mass(self, values: Mapping[str, float], domain: Domain) -> float:
        """Probability that the untruncated distribution gives to the domain."""
        low, high = self.cdf(np.array([domain.low, domain.high]), values, domain)
        return float(high - low)

    def quantiles(self, u: np.ndarray, values: Mapping[str, float], domain: Domain) -> np.ndarray:
        """Map uniform numbers in [0, 1) to the distribution truncated to the domain."""
        low, high = self.cdf(np.array([domain.low, domain.high]), values, domain)
        # p in (0, 1): inverse functions such as the normal one are undefined at 0 and 1
        p = np.clip(low + np.asarray(u, dtype=float) * (high - low), np.finfo(float).tiny,
                    1.0 - np.finfo(float).epsneg)
        return domain.keep_inside(self.ppf(p, values, domain))

    def density(self, values: Mapping[str, float], domain: Domain,
                points: int = CURVE_POINTS) -> tuple[np.ndarray, np.ndarray]:
        """Truncated density on a grid of the domain; infinite values become NaN."""
        x = np.linspace(domain.low, domain.high, points)
        with np.errstate(divide="ignore", invalid="ignore"):
            y = self.pdf(x, values, domain) / self.mass(values, domain)
        return x, np.where(np.isfinite(y), y, np.nan)

    def describe(self, values: Mapping[str, float], domain: Domain) -> str:
        """Name with its parameter values, e.g. ``Normal (μ = 0.5, σ = 0.15)``."""
        parts = [f"{p.symbol or p.label} = {values[p.key]:g}" for p in self.parameters(domain)]
        return f"{self.label} ({', '.join(parts)})"


def _invert(cdf, pdf, p: np.ndarray, domain: Domain, tolerance: float = 1e-12,
            max_iterations: int = 200, grid_points: int = 257) -> np.ndarray:
    """Solve ``cdf(x) = p`` on the domain by Newton steps kept inside a shrinking bracket.

    The search starts from the grid cell of a tabulated ``cdf`` that contains the solution.
    A Newton step that leaves the bracket, or meets a zero or infinite density, is replaced
    by a bisection step, so the search always converges (the bracket at least halves).
    """
    p = np.asarray(p, dtype=float).ravel()
    grid = np.linspace(domain.low, domain.high, grid_points)
    table = np.maximum.accumulate(cdf(grid))  # guard against rounding making it decrease
    cell = np.clip(np.searchsorted(table, p), 1, grid_points - 1)
    low, high = grid[cell - 1], grid[cell]
    rise = table[cell] - table[cell - 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.where(rise > 0, low + (p - table[cell - 1]) / rise * (high - low), (low + high) / 2)
    x = np.clip(x, low, high)
    active = np.arange(p.size)
    for _ in range(max_iterations):
        error = cdf(x[active]) - p[active]
        below = error < 0
        low[active] = np.where(below, x[active], low[active])
        high[active] = np.where(below, high[active], x[active])
        converged = (np.abs(error) <= tolerance) | (high[active] - low[active] <= tolerance * domain.width)
        active, error = active[~converged], error[~converged]
        if not active.size:
            break
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            newton = x[active] - error / pdf(x[active])
        inside = np.isfinite(newton) & (newton > low[active]) & (newton < high[active])
        x[active] = np.where(inside, newton, (low[active] + high[active]) / 2)
    return x


def _normal_cdf(z: np.ndarray) -> np.ndarray:
    # erfc keeps full relative precision in the lower tail, where cdf values are tiny
    return np.array([0.5 * math.erfc(-v / math.sqrt(2.0)) for v in np.ravel(z)]).reshape(np.shape(z))


def _normal_ppf(p: np.ndarray) -> np.ndarray:
    return np.array([_STANDARD_NORMAL.inv_cdf(v) for v in np.ravel(p)]).reshape(np.shape(p))


def _normal_pdf(z: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * np.square(z)) / math.sqrt(2.0 * math.pi)


class Uniform(Distribution):
    key = "uniform"
    label = "Uniform"
    description = "Every value between the lower and the upper bound is equally likely."

    def parameters(self, domain):
        return (_number("low", "Lower bound", domain.low, domain.low, domain.high, "a"),
                _number("high", "Upper bound", domain.high, domain.low, domain.high, "b"))

    def check(self, values, domain):
        if values["low"] >= values["high"]:
            raise ValueError("The lower bound must be smaller than the upper bound.")

    def pdf(self, x, values, domain):
        a, b = values["low"], values["high"]
        return np.where((x >= a) & (x <= b), 1.0 / (b - a), 0.0)

    def cdf(self, x, values, domain):
        a, b = values["low"], values["high"]
        return np.clip((np.asarray(x, dtype=float) - a) / (b - a), 0.0, 1.0)

    def ppf(self, p, values, domain):
        return values["low"] + p * (values["high"] - values["low"])


class Normal(Distribution):
    key = "normal"
    label = "Normal"
    description = "Bell-shaped around the mean; the standard deviation sets its width."

    def parameters(self, domain):
        return (_number("mean", "Mean", domain.middle, domain.low, domain.high, "μ"),
                _number("sd", "Standard deviation", 0.15 * domain.width, 0.001 * domain.width,
                        domain.width, "σ"))

    def pdf(self, x, values, domain):
        return _normal_pdf((x - values["mean"]) / values["sd"]) / values["sd"]

    def cdf(self, x, values, domain):
        return _normal_cdf((np.asarray(x, dtype=float) - values["mean"]) / values["sd"])

    def ppf(self, p, values, domain):
        return values["mean"] + values["sd"] * _normal_ppf(p)


class LogNormal(Distribution):
    key = "lognormal"
    label = "Log-normal"
    description = ("Skewed to the right: the logarithm of the distance from the lower end of the "
                   "range is normal, with mean μ and standard deviation σ. The median is the "
                   "lower end plus e^μ.")

    def parameters(self, domain):
        return (_number("mu", "Mean of the logarithm", math.log(domain.width) - 1.2,
                        math.log(domain.width) - 8.0, math.log(domain.width) + 3.0, "μ"),
                _number("sigma", "Std. deviation of the logarithm", 0.5, 0.01, 3.0, "σ"))

    def _standardized(self, x, values, domain) -> tuple[np.ndarray, np.ndarray]:
        """Distance from the lower end and its standardized logarithm (−∞ at distance ≤ 0)."""
        shifted = np.asarray(x, dtype=float) - domain.low
        positive = shifted > 0
        z = (np.log(np.where(positive, shifted, 1.0)) - values["mu"]) / values["sigma"]
        return shifted, np.where(positive, z, -np.inf)

    def pdf(self, x, values, domain):
        shifted, z = self._standardized(x, values, domain)
        positive = shifted > 0
        return np.where(positive, _normal_pdf(z) / (values["sigma"] * np.where(positive, shifted, 1.0)),
                        0.0)

    def cdf(self, x, values, domain):
        return _normal_cdf(self._standardized(x, values, domain)[1])

    def ppf(self, p, values, domain):
        return domain.low + np.exp(values["mu"] + values["sigma"] * _normal_ppf(p))


class Exponential(Distribution):
    key = "exponential"
    label = "Exponential"
    description = ("Highest at the lower end of the range and decreasing; a larger rate "
                   "concentrates the values closer to it.")

    def parameters(self, domain):
        return (_number("rate", "Rate", 3.0 / domain.width, 0.01 / domain.width,
                        100.0 / domain.width, "λ"),)

    def pdf(self, x, values, domain):
        shifted = np.asarray(x, dtype=float) - domain.low
        rate = values["rate"]
        return np.where(shifted >= 0, rate * np.exp(-rate * np.maximum(shifted, 0.0)), 0.0)

    def cdf(self, x, values, domain):
        shifted = np.maximum(np.asarray(x, dtype=float) - domain.low, 0.0)
        return -np.expm1(-values["rate"] * shifted)

    def ppf(self, p, values, domain):
        return domain.low - np.log1p(-p) / values["rate"]


class Beta(Distribution):
    key = "beta"
    label = "Beta"
    description = ("Flexible shapes on the whole range: α = β = 1 is uniform, α = β > 1 is "
                   "bell-shaped around the middle, α = β < 1 is U-shaped (two extremes), and "
                   "α ≠ β is skewed. The mean is at the fraction α / (α + β) of the range.")

    def parameters(self, domain):
        return (_number("alpha", "Shape α", 2.0, 0.05, 100.0, "α"),
                _number("beta", "Shape β", 2.0, 0.05, 100.0, "β"))

    def _scaled(self, x, domain):
        return (np.asarray(x, dtype=float) - domain.low) / domain.width

    def pdf(self, x, values, domain):
        a, b = values["alpha"], values["beta"]
        t = self._scaled(x, domain)
        inside = (t >= 0) & (t <= 1)
        t = np.where(inside, t, 0.5)
        with np.errstate(divide="ignore", over="ignore"):
            # an exponent of exactly 0 contributes 1 (0 · log 0 would give NaN at the bounds)
            log_pdf = (((a - 1) * np.log(t) if a != 1 else 0.0)
                       + ((b - 1) * np.log1p(-t) if b != 1 else 0.0) - _log_beta(a, b))
            return np.where(inside, np.exp(log_pdf), 0.0) / domain.width

    def cdf(self, x, values, domain):
        return _regularized_beta(np.clip(self._scaled(x, domain), 0.0, 1.0), values["alpha"],
                                 values["beta"])

    def mass(self, values, domain):
        return 1.0  # the support is the domain


class Triangular(Distribution):
    key = "triangular"
    label = "Triangular"
    description = ("The density rises linearly from the lower bound to the peak and falls "
                   "linearly to the upper bound.")

    def parameters(self, domain):
        return (_number("low", "Lower bound", domain.low, domain.low, domain.high, "a"),
                _number("mode", "Peak", domain.middle, domain.low, domain.high, "c"),
                _number("high", "Upper bound", domain.high, domain.low, domain.high, "b"))

    def check(self, values, domain):
        if not values["low"] <= values["mode"] <= values["high"] or values["low"] == values["high"]:
            raise ValueError("The values must satisfy lower bound ≤ peak ≤ upper bound, with the "
                             "two bounds different.")

    def pdf(self, x, values, domain):
        a, c, b = values["low"], values["mode"], values["high"]
        x = np.asarray(x, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            rising = np.where(c > a, 2 * (x - a) / ((b - a) * (c - a)), 0.0)
            falling = np.where(b > c, 2 * (b - x) / ((b - a) * (b - c)), 0.0)
        y = np.where(x < c, rising, np.where(x > c, falling, 2.0 / (b - a)))
        return np.where((x >= a) & (x <= b), y, 0.0)

    def cdf(self, x, values, domain):
        a, c, b = values["low"], values["mode"], values["high"]
        x = np.clip(np.asarray(x, dtype=float), a, b)
        with np.errstate(divide="ignore", invalid="ignore"):
            lower = np.where(c > a, (x - a) ** 2 / ((b - a) * (c - a)), 0.0)
            upper = np.where(b > c, 1 - (b - x) ** 2 / ((b - a) * (b - c)), 1.0)
        return np.where(x <= c, lower, upper)

    def ppf(self, p, values, domain):
        a, c, b = values["low"], values["mode"], values["high"]
        split = (c - a) / (b - a)  # cdf at the peak
        return np.where(p < split, a + np.sqrt(p * (b - a) * (c - a)),
                        b - np.sqrt((1 - p) * (b - a) * (b - c)))


class Constant(Distribution):
    """Every agent of the group gets the same value (a point mass)."""

    key = "constant"
    label = "Same value"
    description = "Every agent of the group starts at exactly this value."

    def parameters(self, domain):
        return (_number("value", "Value", domain.middle, domain.low, domain.high),)

    def pdf(self, x, values, domain):
        return np.zeros_like(np.asarray(x, dtype=float))  # no density: plotted as a spike

    def cdf(self, x, values, domain):
        return (np.asarray(x, dtype=float) >= values["value"]).astype(float)

    def check(self, values, domain):
        if not domain.closed and values["value"] in (domain.low, domain.high):
            raise ValueError(f"The value must lie strictly between {domain.low:g} and {domain.high:g}.")

    def mass(self, values, domain):
        return 1.0 if domain.low <= values["value"] <= domain.high else 0.0

    def quantiles(self, u, values, domain):
        return np.full(np.shape(u), float(values["value"]))

    def density(self, values, domain, points=CURVE_POINTS):
        return np.array([values["value"]]), np.array([np.nan])

    def describe(self, values, domain):
        return f"{self.label} ({values['value']:g})"


def _log_beta(a: float, b: float) -> float:
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def _regularized_beta(x: np.ndarray, a: float, b: float) -> np.ndarray:
    """Regularized incomplete beta function I_x(a, b) (Press et al. 2007, Sect. 6.4).

    The continued fraction converges fast for x < (a + 1) / (a + b + 2); above that the
    symmetry I_x(a, b) = 1 − I_{1−x}(b, a) is used.

    Reference: Press, W. H., Teukolsky, S. A., Vetterling, W. T., & Flannery, B. P. (2007).
    *Numerical Recipes: The Art of Scientific Computing* (3rd ed.). Cambridge University Press.
    """
    x = np.asarray(x, dtype=float)
    with np.errstate(divide="ignore"):
        front = np.exp(a * np.log(x) + b * np.log1p(-x) - _log_beta(a, b))  # 0 at x = 0 and x = 1
    direct = x < (a + 1) / (a + b + 2)
    result = np.empty_like(x)
    result[direct] = front[direct] * _beta_fraction(x[direct], a, b) / a
    rest = ~direct
    result[rest] = 1.0 - front[rest] * _beta_fraction(1.0 - x[rest], b, a) / b
    return np.clip(result, 0.0, 1.0)


def _beta_fraction(x: np.ndarray, a: float, b: float, max_iterations: int = 500,
                   tolerance: float = 1e-15) -> np.ndarray:
    """Continued fraction of the incomplete beta function, by the modified Lentz method."""
    tiny = 1e-300

    def guard(v: np.ndarray) -> np.ndarray:
        return np.where(np.abs(v) < tiny, tiny, v)

    c = np.ones_like(x)
    d = 1.0 / guard(1.0 - (a + b) * x / (a + 1))
    h = d.copy()
    for m in range(1, max_iterations + 1):
        even = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m))
        d = 1.0 / guard(1.0 + even * d)
        c = guard(1.0 + even / c)
        h *= d * c
        odd = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))
        d = 1.0 / guard(1.0 + odd * d)
        c = guard(1.0 + odd / c)
        delta = d * c
        h *= delta
        if np.all(np.abs(delta - 1.0) < tolerance):
            break
    return h


DISTRIBUTIONS: Registry[Distribution] = Registry("distribution")
for _distribution in (Uniform(), Normal(), Beta(), Triangular(), LogNormal(), Exponential(), Constant()):
    DISTRIBUTIONS.register(_distribution)


# --------------------------------------------------------------------------- agent groups


def parse_agents(text: Any) -> list[int]:
    """Agent numbers listed as ``"0-19, 25, 27-29"`` (sorted, without repeats).

    Entries are separated by commas; each is one agent or an inclusive range. Raises
    ``ValueError`` with a readable reason.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("List the agents of this group, e.g. 0-19, 25.")
    agents: set[int] = set()
    for entry in (part.strip() for part in text.split(",")):
        if not entry:
            continue  # tolerate "0-4, , 7" and a trailing comma
        match = _TOKEN.match(entry)
        if match is None:
            raise ValueError(f"'{entry}' is neither an agent number nor a range such as 3-7.")
        first, last = int(match[1]), int(match[2] or match[1])
        if first > last:
            raise ValueError(f"The range {first}-{last} goes backwards; write {last}-{first}.")
        if last > MAX_AGENT:
            raise ValueError(f"Agent numbers go up to {MAX_AGENT}.")
        agents.update(range(first, last + 1))
    if not agents:
        raise ValueError("List the agents of this group, e.g. 0-19, 25.")
    return sorted(agents)


def format_agents(agents: Iterable[int]) -> str:
    """Compact text for agent numbers, e.g. ``[0, 1, 2, 5]`` → ``"0-2, 5"``."""
    ordered = sorted(set(agents))
    runs: list[str] = []
    start = previous = None
    for agent in [*ordered, None]:
        if agent is not None and previous is not None and agent == previous + 1:
            previous = agent
            continue
        if start is not None:
            runs.append(str(start) if start == previous else f"{start}-{previous}")
        start = previous = agent
    return ", ".join(runs)


def _agent_count(agents: Sequence[int]) -> str:
    return f"agent {agents[0]}" if len(agents) == 1 else f"agents {format_agents(agents)}"


@dataclass(frozen=True)
class Component:
    """One value that every row defines for its agents, e.g. the belief in the true state.

    ``label`` is empty when the parameter has a single, self-explanatory component.
    ``default`` is the distribution of a new row, with the values that differ from its defaults.
    """

    key: str
    label: str
    domain: Domain
    default: tuple[str, Mapping[str, float]] = ("uniform", {})

    def default_part(self) -> dict[str, Any]:
        """Stored form ``{"distribution", "params"}`` of the default distribution."""
        kind, overrides = self.default
        params = {p.key: p.default for p in DISTRIBUTIONS.get(kind).parameters(self.domain)}
        return {"distribution": kind, "params": {**params, **overrides}}


@dataclass(frozen=True)
class Mode:
    """A way of defining the components, offered as an option at the top of the editor."""

    key: str
    label: str
    explanation: str


class Layout:
    """What each row of a ``"distribution"`` parameter defines, and the modes offered for it.

    This default layout has no modes and one component on the parameter's range. Subclasses
    registered in ``LAYOUTS`` may offer modes and several components, which can depend on the
    other parameter values (``context``).

    A layout may also have targets (see ``targets``): each row then picks the one it is for,
    e.g. a state, and every agent must be in exactly one row of each target.
    """

    key: ClassVar[str] = "single"
    modes: ClassVar[tuple[Mode, ...]] = ()
    modes_label: ClassVar[str] = ""  # title of the mode option in the editor
    note: ClassVar[str] = ""  # one sentence shown in the editor under the modes
    target_name: ClassVar[str] = "target"  # what a target is, e.g. "state"

    @property
    def default_mode(self) -> str | None:
        return self.modes[0].key if self.modes else None

    def mode(self, key: Any) -> str | None:
        """Checked mode key (the default when ``key`` is missing); ``ValueError`` if unknown."""
        if not self.modes:
            return None
        if key is None:
            return self.default_mode
        if key not in [m.key for m in self.modes]:
            raise ValueError(f"Unknown option '{key}'. Available: {', '.join(m.key for m in self.modes)}.")
        return key

    def components(self, domain: Domain, mode: str | None,
                   context: Mapping[str, Any]) -> tuple[Component, ...]:
        """Components of each row; ``domain`` is the parameter's range."""
        return (Component("value", "", domain),)

    def targets(self, mode: str | None, context: Mapping[str, Any]) -> tuple[str, ...]:
        """Labels of what a row can be for (a row stores the index); empty if rows do not choose."""
        return ()


LAYOUTS: Registry[Layout] = Registry("layout")
LAYOUTS.register(Layout())


@dataclass(frozen=True)
class Part:
    """The distribution of one component for one group."""

    distribution: Distribution
    values: Mapping[str, float]

    def to_stored(self) -> dict[str, Any]:
        return {"distribution": self.distribution.key, "params": dict(self.values)}


@dataclass(frozen=True)
class AgentGroup:
    """Agents whose components are drawn from the same distributions (``parts``, by component).

    ``target`` is the index of the target the row is for, when the layout has targets.
    """

    agents: tuple[int, ...]
    parts: Mapping[str, Part]
    target: int | None = None

    def to_row(self) -> dict[str, Any]:
        row = {"agents": format_agents(self.agents),
               "values": {key: part.to_stored() for key, part in self.parts.items()}}
        return row if self.target is None else {**row, "target": self.target}


def parse_values(distribution: Distribution, params: Any, domain: Domain) -> dict[str, float]:
    """Validated parameter values of ``distribution``; ``ValueError`` with a readable reason."""
    params = params if isinstance(params, Mapping) else {}
    values = {}
    for spec in distribution.parameters(domain):
        values[spec.key] = float(required_number(params.get(spec.key), spec))
    distribution.check(values, domain)
    if distribution.mass(values, domain) < MIN_MASS:
        raise ValueError(f"This distribution puts almost no probability on {domain.describe()} "
                         "(less than one in a million); move it into that range.")
    return values


def parse_part(stored: Any, component: Component) -> Part:
    """Distribution of one component from its stored form ``{"distribution", "params"}``."""
    try:
        stored = stored if isinstance(stored, Mapping) else {}
        key = stored.get("distribution")
        if key not in DISTRIBUTIONS:
            raise ValueError(f"Unknown distribution '{key}'. Available: "
                             f"{', '.join(DISTRIBUTIONS.keys())}.")
        distribution = DISTRIBUTIONS.get(key)
        return Part(distribution, parse_values(distribution, stored.get("params"), component.domain))
    except ValueError as error:
        if component.label:
            raise ValueError(f"{component.label}. {error}") from None
        raise


def parse_target(value: Any, targets: Sequence[str], name: str = "target") -> int | None:
    """Checked target index of a stored row (``None`` when there are no targets); ``name``
    says what a target is."""
    if not targets:
        if value is not None:
            raise ValueError(f"It is for a specific {name}, which this setting does not use; open "
                             "the editor and accept the rows again.")
        return None
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < len(targets):
        raise ValueError(f"Choose the {name}: one of {', '.join(targets)}.")
    return value


def parse_group(row: Any, components: Sequence[Component], targets: Sequence[str] = (),
                target_name: str = "target") -> AgentGroup:
    """One group from its stored form ``{"agents", "values": {component key: part}}`` (and
    ``"target"``, the index of one of ``targets``, when there are targets)."""
    if not isinstance(row, Mapping) or not isinstance(row.get("values"), Mapping):
        raise ValueError("Expected an object with agents and values.")
    agents = parse_agents(row.get("agents"))
    target = parse_target(row.get("target"), targets, target_name)
    stored = row["values"]
    expected = [c.key for c in components]
    extra = [str(key) for key in stored if key not in expected]
    if extra:
        raise ValueError(f"It has values for {', '.join(extra)}, which this setting does not use; "
                         "open the editor and accept the rows again.")
    missing = [c.label or c.key for c in components if c.key not in stored]
    if missing:
        raise ValueError(f"It has no distribution for {', '.join(missing)}; open the editor and "
                         "accept the rows again.")
    return AgentGroup(tuple(agents), {c.key: parse_part(stored[c.key], c) for c in components}, target)


def coverage_problems(groups: Sequence[Sequence[int]], agents: Iterable[int],
                      numbers: Sequence[int] | None = None) -> list[str]:
    """Why the groups do not put every agent of ``agents`` in exactly one group (empty if they do).

    ``numbers`` are the row numbers shown for the groups (by default 1, 2, ...).
    """
    expected = set(agents)
    owners: dict[int, list[int]] = {}
    for row, members in zip(numbers or range(1, len(groups) + 1), groups, strict=True):
        for agent in members:
            owners.setdefault(agent, []).append(row)
    problems = []
    missing = sorted(expected - owners.keys())
    if missing:
        problems.append(f"{_agent_count(missing).capitalize()} {'is' if len(missing) == 1 else 'are'} "
                        "not in any group.")
    unknown = sorted(owners.keys() - expected)
    if unknown:
        network = f"agents {format_agents(expected)}" if expected else "no agents"
        problems.append(f"{_agent_count(unknown).capitalize()} {'is' if len(unknown) == 1 else 'are'} "
                        f"not on the network (it has {network}).")
    repeated: dict[tuple[int, ...], list[int]] = {}
    for agent, rows in owners.items():
        if len(rows) > 1:
            repeated.setdefault(tuple(rows), []).append(agent)
    for rows, members in sorted(repeated.items()):
        listed = ", ".join(map(str, rows[:-1])) + f" and {rows[-1]}"
        problems.append(f"{_agent_count(sorted(members)).capitalize()} "
                        f"{'is' if len(members) == 1 else 'are'} in more than one group (rows {listed}).")
    return problems


def target_coverage(groups: Sequence[Sequence[int]], chosen: Sequence[int | None],
                    targets: Sequence[str], agents: Iterable[int]) -> list[str]:
    """Coverage problems (see ``coverage_problems``), checked for each target when there are
    targets: every agent must then be in exactly one row of each target.

    ``chosen`` is the target index of each group; rows of each target are numbered as on screen.
    """
    if not targets:
        return coverage_problems(groups, agents)
    agents = list(agents)
    problems = []
    for index, label in enumerate(targets):
        rows = [number for number, t in enumerate(chosen, start=1) if t == index]
        members = [groups[number - 1] for number in rows]
        problems += [f"{label}: {problem}" for problem in coverage_problems(members, agents, rows)]
    return problems


@dataclass(frozen=True)
class DistributionPlan:
    """Groups of agents, each with the distributions its components are drawn from.

    With ``targets``, each group is for one target and the groups of each target cover every
    agent once; ``sample`` then draws one target at a time.
    """

    groups: tuple[AgentGroup, ...]
    components: tuple[Component, ...]
    mode: str | None = None
    targets: tuple[str, ...] = ()

    @classmethod
    def from_value(cls, value: Any, parameter: Parameter, context: Mapping[str, Any]) -> DistributionPlan:
        """Plan from the stored value ``{"mode", "rows"}`` of ``parameter``.

        ``context`` holds the other parameter values, on which the components may depend.
        Raises ``ValueError`` naming the faulty row.
        """
        if not isinstance(value, Mapping) or not isinstance(value.get("rows"), list) or not value["rows"]:
            raise ValueError("Add at least one group of agents.")
        layout = LAYOUTS.get(parameter.layout)
        mode = layout.mode(value.get("mode"))
        components = layout.components(domain_of(parameter), mode, context)
        targets = layout.targets(mode, context)
        groups = []
        for number, row in enumerate(value["rows"], start=1):
            try:
                groups.append(parse_group(row, components, targets, layout.target_name))
            except ValueError as error:
                raise ValueError(f"Row {number}. {error}") from None
        return cls(tuple(groups), components, mode, targets)

    def to_value(self) -> dict[str, Any]:
        return {"mode": self.mode, "rows": [group.to_row() for group in self.groups]}

    def check_agents(self, agents: Iterable[int]) -> None:
        """Raise ``ValueError`` unless every agent of ``agents`` is in exactly one group (of
        each target, when there are targets)."""
        problems = target_coverage([g.agents for g in self.groups], [g.target for g in self.groups],
                                   self.targets, agents)
        if problems:
            raise ValueError(" ".join(problems))

    def relabel(self, index: Mapping[int, int]) -> DistributionPlan:
        """Plan over agent indices, from one over agent labels (``index``: label → index).

        Labels that are not in ``index`` (agents deleted from the network) are dropped, and so
        are the groups left without agents.
        """
        groups = []
        for group in self.groups:
            agents = tuple(sorted(index[a] for a in group.agents if a in index))
            if agents:
                groups.append(AgentGroup(agents, group.parts, group.target))
        return DistributionPlan(tuple(groups), self.components, self.mode, self.targets)

    def sample(self, uniforms: Sequence[np.ndarray], target: int | None = None) -> np.ndarray:
        """Components of agents ``0..n-1``, shape ``(n, number of components)``.

        ``uniforms[k][i]`` is the uniform number that sets component ``k`` of agent ``i``.
        With targets, ``target`` selects the groups to draw from.
        """
        if len(uniforms) != len(self.components):
            raise ValueError(f"Expected {len(self.components)} arrays of uniform numbers.")
        if (target is None) != (not self.targets):
            raise ValueError("Give a target exactly when the plan has targets.")
        n = len(uniforms[0])
        self.check_agents(range(n))
        values = np.empty((n, len(self.components)))
        for group in self.groups:
            if group.target != target:
                continue
            agents = np.array(group.agents, dtype=int)
            for k, component in enumerate(self.components):
                part = group.parts[component.key]
                values[agents, k] = part.distribution.quantiles(np.asarray(uniforms[k])[agents],
                                                                part.values, component.domain)
        return values


def custom_plans(parameters: Iterable[Parameter], values: Mapping[str, Any]) -> dict[str, DistributionPlan]:
    """Parsed plans of the ``"distribution"`` parameters whose owner choice is set to Custom.

    ``values`` are all the parameter values (the components may depend on them). Raises
    ``ValueError`` (naming the parameter) when such a plan is missing or invalid.
    """
    plans = {}
    for param in parameters:
        if param.kind != "distribution" or values.get(param.owner) != CUSTOM:
            continue
        value = values.get(param.key)
        if not value:
            raise ValueError(f"{param.label}: Custom is selected, but no groups of agents are "
                             "defined yet.")
        try:
            plans[param.key] = DistributionPlan.from_value(value, param, values)
        except ValueError as error:
            raise ValueError(f"{param.label}: {error}") from None
    return plans
