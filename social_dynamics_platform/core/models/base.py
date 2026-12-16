"""Common interface for every opinion / social-learning model.

A model class carries both its dynamics and its teaching material (summary,
LaTeX description, insights, references), so adding a model to the platform
means adding a single module that registers one class.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import numpy as np

from ..channels import OPINIONS, Channel
from ..distributions import DistributionPlan, custom_plans
from ..network import Network
from ..parameters import LocalParameter, Parameter, resolve
from ..population import Population
from ..randomness import DYNAMICS, Streams
from ..registry import Registry
from ..roles import GROUPS, REGULAR, STUBBORN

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
    # What agents exchange; the first channel's stubborn agents have the stubborn role.
    channels: ClassVar[tuple[Channel, ...]] = (OPINIONS,)
    parameters: ClassVar[tuple[Parameter, ...]] = ()
    # Values single agents or ties can hold instead of the scenario's (set in the inspector).
    local_parameters: ClassVar[tuple[LocalParameter, ...]] = ()
    observable_label: ClassVar[str] = "Opinion"
    observable_kind: ClassVar[ObservableKind] = "opinion"

    def __init__(self, params: Mapping[str, Any] | None = None) -> None:
        self.params = resolve(self.parameters, params)
        # Agent groups of every "distribution" parameter in use (its owner choice is Custom).
        self.plans: dict[str, DistributionPlan] = custom_plans(self.parameters, self.params)
        self.validate()

    @classmethod
    def traits(cls) -> tuple[str, ...]:
        """Traits of the agents stubborn in the extra channels."""
        return tuple(channel.stubborn for channel in cls.channels[1:])

    @classmethod
    def group_label(cls, group: str) -> str:
        """Label of a role or trait; with several channels the stubborn role names its channel."""
        if group == STUBBORN and len(cls.channels) > 1:
            return f"Stubborn in {cls.channels[0].label.lower()}"
        return GROUPS[group].label

    @classmethod
    def uses_ties(cls, channel: Channel, params: Mapping[str, Any]) -> bool:
        """Whether ``channel`` is exchanged over the drawn ties, given the model parameters."""
        return True

    @classmethod
    def local_parameters_for(cls, role: str | None) -> tuple[LocalParameter, ...]:
        """Local parameters an agent of ``role`` can hold; ``None``: those of a tie."""
        if role is None:
            return tuple(p for p in cls.local_parameters if p.on_ties)
        return tuple(p for p in cls.local_parameters if role in p.roles)

    @classmethod
    def used_values(cls, values: Mapping[str, Any], role: str | None) -> dict[str, Any]:
        """The entries of ``values`` this model uses for an agent of ``role`` (``None``: a tie)."""
        keys = {p.key for p in cls.local_parameters_for(role)}
        return {key: value for key, value in values.items() if key in keys}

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
        self.weights = self.channel_network(self.channels[0]).influence_matrix()
        self.stubborn = population.mask(STUBBORN)
        # Values of the local parameters this run uses, own or not (shown by the inspector).
        self.values_used: dict[str, np.ndarray] = {}
        self.tie_values_used: dict[str, dict[tuple[int, int], float]] = {}
        self.prepare()
        return self.initial_state()

    def prepare(self) -> None:
        """Hook for per-run precomputation (called before ``initial_state``)."""

    def channel_network(self, channel: Channel) -> Network:
        """Network ``channel`` uses: the drawn ties its stubborn agents do not listen through."""
        return self.population.channel_network(channel)

    def effective_networks(self) -> dict[str, Network]:
        """Unnormalised network each channel uses in this run, keyed by channel."""
        return {channel.key: self.channel_network(channel) for channel in self.channels}

    def export_series(self, states: np.ndarray) -> dict[str, np.ndarray]:
        """Named per-agent series of ``states`` for the trajectory file, shape ``(frames, n)`` each."""
        return {}

    def agent_values(self, key: str, default: Any = None) -> np.ndarray:
        """Value of local parameter ``key`` per agent: ``default`` (the scenario value if
        ``None``) unless the agent holds its own and its role can hold one."""
        population = self.population
        default = self.params[key] if default is None else default
        values = np.array(np.broadcast_to(default, population.n_agents))
        roles = next(p.roles for p in self.local_parameters if p.key == key)
        for agent, local in population.agent_params.items():
            if key in local and population.roles[agent] in roles:
                values[agent] = local[key]
        self.values_used[key] = values
        return values

    def tie_values(self, key: str, ties: np.ndarray) -> np.ndarray:
        """Value of local parameter ``key`` for each tie ``(source, target)`` of ``ties``."""
        local = self.population.tie_params
        values = np.array([local.get((int(u), int(v)), {}).get(key, self.params[key]) for u, v in ties],
                          dtype=float)
        self.record_tie_values(key, ties, values)
        return values

    def record_tie_values(self, key: str, ties: Iterable, values: Iterable[float]) -> None:
        """Keep the value of ``key`` used on each tie ``(source, target)`` of ``ties``."""
        used = self.tie_values_used.setdefault(key, {})
        used.update({(int(u), int(v)): float(w) for (u, v), w in zip(ties, values, strict=True)})

    def custom_values(self, key: str, *stream: str, target: int | None = None) -> np.ndarray:
        """Values per agent from the agent groups of the ``"distribution"`` parameter ``key``.

        Returns shape ``(n_agents, number of components)``. Each component draws one uniform
        number per agent, in agent order: the first from the stream ``stream``, the others
        from ``(*stream, component key)``. When the plan has targets, ``target`` picks the
        groups to draw from, and targets after the first add ``("target", index)`` to the
        stream. Raises ``ValueError`` unless every agent is in exactly one group (of each
        target).
        """
        plan, n = self.plans[key], self.population.n_agents
        if target:
            stream = (*stream, "target", str(target))
        uniforms = [self.streams.get(*stream, *((component.key,) if k else ())).random(n)
                    for k, component in enumerate(plan.components)]
        try:
            return plan.sample(uniforms, target)
        except ValueError as error:
            label = next(p.label for p in self.parameters if p.key == key)
            raise ValueError(f"{label}: {error}") from None

    @abstractmethod
    def initial_state(self) -> np.ndarray:
        """State at t = 0.

        Every model draws it from its ``initial`` parameter, then applies the values set by
        hand on individual agents (``population.initial_opinions``), which override everything.
        """

    @abstractmethod
    def step(self, state: np.ndarray, t: int) -> np.ndarray:
        """State at time ``t`` given the state at ``t - 1``."""

    # A model can expose several observables (learning models: the belief in each state).
    # Index 0 is the default one, the one ``observable_label`` describes.

    def observable_names(self) -> tuple[str, ...]:
        """Short name of each observable, by index."""
        return (self.observable_label,)

    def observable_label_of(self, index: int = 0) -> str:
        """Axis label of observable ``index``."""
        return self.observable_label

    def observable(self, states: np.ndarray, index: int = 0) -> np.ndarray:
        """Observable ``index``, a scalar in [0, 1] per agent and frame, shape ``(frames, n_agents)``."""
        return states

    def observables(self, states: np.ndarray) -> np.ndarray:
        """Every observable at once, shape ``(..., n_agents, len(observable_names()))``."""
        return states[..., None]


MODELS: Registry[type[OpinionModel]] = Registry("model")


def create_model(key: str, params: Mapping[str, Any] | None = None) -> OpinionModel:
    return MODELS.get(key)(params)
