"""Server-side cache of simulation results.

Trajectories can be large, so the browser only holds a key; the result lives
here. This suits a local, single-user deployment.
"""

from __future__ import annotations

import uuid
from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock

from ..core.simulation import SimulationResult

SESSION_STORE = "session-scenario"
"""Id of the session-wide store (app shell) holding the last playground scenario."""


@dataclass
class CachedRun:
    result: SimulationResult
    node_ids: list[str]


class ResultCache:
    """Bounded least-recently-used store of runs."""

    def __init__(self, capacity: int = 16) -> None:
        self._capacity = capacity
        self._runs: OrderedDict[str, CachedRun] = OrderedDict()
        self._lock = Lock()

    def put(self, run: CachedRun) -> str:
        key = uuid.uuid4().hex
        with self._lock:
            self._runs[key] = run
            while len(self._runs) > self._capacity:
                self._runs.popitem(last=False)
        return key

    def get(self, key: str | None) -> CachedRun | None:
        if not key:
            return None
        with self._lock:
            run = self._runs.get(key)
            if run is not None:
                self._runs.move_to_end(key)
            return run

    def expired(self, key: str | None) -> bool:
        """True if ``key`` names a run that has been evicted (the browser still holds its key)."""
        if not key:
            return False
        with self._lock:
            return key not in self._runs


RESULTS = ResultCache()
