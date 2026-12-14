"""Named random streams derived from one seed (common random numbers, Law 2015, §11.2).

Each source of randomness has its own stream, so changing one setting only redraws what it
controls. Per-agent draws are made in index order (agent i keeps its value when n changes),
and in-run streams consume a fixed number of values per step.
"""

from __future__ import annotations

import zlib

import numpy as np

# Stream names. Changing any of these strings changes every run that uses the stream.
TOPOLOGY = "topology"  # graph structure (passed to the networkx generators)
TRUST = "trust"  # heterogeneous trust weights, one per ordered pair of agents
INTERPRETATION_TRUST = "interpretation_trust"  # random weights of the interpretation network
ROLES = "roles"  # tie-breaking order for role placement, one stream per role
INITIAL = "initial"  # initial opinions / beliefs
ACCURACY = "accuracy"  # heterogeneous signal accuracies, one per agent
ATTACK = "attack"  # wrong states targeted by stubborn and misinformed agents
DYNAMICS = "dynamics"  # random events during the run (signals, meetings)


def _key(name: str) -> int:
    # crc32 is stable across processes, unlike the salted built-in ``hash``.
    return zlib.crc32(name.encode("utf-8"))


class Streams:
    """Independent, reproducible generators keyed by seed and name, e.g. ``get("roles", "stubborn")``."""

    def __init__(self, seed: int) -> None:
        self.seed = int(seed)

    def get(self, *names: str) -> np.random.Generator:
        if not names:
            raise ValueError("A random stream needs a name.")
        return np.random.default_rng([self.seed, *(_key(n) for n in names)])

    def __repr__(self) -> str:
        return f"Streams(seed={self.seed})"
