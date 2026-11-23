"""Common interface for every opinion / social-learning model.

A model class carries both its dynamics and its teaching material (summary,
LaTeX description, insights, references), so adding a model to the platform
means adding a single module that registers one class.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import numpy as np

from ..parameters import Parameter, resolve
from ..population import Population
from ..randomness import DYNAMICS, Streams
from ..registry import Registry
from ..roles import REGULAR, STUBBORN

ObservableKind = Literal["opinion", "belief"]


@dataclass(frozen=True)
class Family:
    """A family of models: what agents hold and where their information comes from.

    ``private_signals`` separates models where agents only exchange opinions from models
    where, in addition, some agents keep receiving private signals about the world.
    """

    name: str
    information: str  # short label, e.g. for a badge
    description: str
    private_signals: bool


class OpinionModel(ABC):
    """Base class: one instance simulates one run with fixed parameters."""

    key: ClassVar[str]
    name: ClassVar[str]
    family: ClassVar[Family]
    summary: ClassVar[str]
    description: ClassVar[str]
    insights: ClassVar[tuple[str, ...]] = ()
    references: ClassVar[tuple[str, ...]] = ()
    roles: ClassVar[tuple[str, ...]] = (REGULAR, STUBBORN)
    parameters: ClassVar[tuple[Parameter, ...]] = ()
    observable_label: ClassVar[str] = "Opinion"
    observable_kind: ClassVar[ObservableKind] = "opinion"

    def __init__(self, params: Mapping[str, Any] | None = None) -> None:
        self.params = resolve(self.parameters, params)
        self.validate()

    def validate(self) -> None:
        """Raise ``ValueError`` on inconsistent parameter combinations."""

    def setup(self, population: Population, streams: Streams) -> np.ndarray:
        """Bind the model to a population and return the initial state.

        ``self.rng`` draws in-run events (a fixed number of values per step); one-off draws
        use their own stream from ``self.streams``.
        """
        self.population = population
        self.streams = streams
        self.rng = streams.get(DYNAMICS)
        self.weights = population.influence_matrix()
        self.stubborn = population.mask(STUBBORN)
        self.prepare()
        return self.initial_state()

    def prepare(self) -> None:
        """Hook for per-run precomputation (called before ``initial_state``)."""

    @abstractmethod
    def initial_state(self) -> np.ndarray:
        """State at t = 0.

        Every model draws it from its ``initial`` parameter, then applies the values set by
        hand on individual agents (``population.initial_opinions``), which override everything.
        """

    @abstractmethod
    def step(self, state: np.ndarray, t: int) -> np.ndarray:
        """State at time ``t`` given the state at ``t - 1``."""

    def observable(self, states: np.ndarray) -> np.ndarray:
        """Scalar in [0, 1] per agent and frame, shape ``(frames, n_agents)``."""
        return states


MODELS: Registry[type[OpinionModel]] = Registry("model")


def create_model(key: str, params: Mapping[str, Any] | None = None) -> OpinionModel:
    return MODELS.get(key)(params)
