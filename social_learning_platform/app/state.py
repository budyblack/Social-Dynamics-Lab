"""Server-side cache of simulation results.

Trajectories can be large, so the browser only holds a key; the result lives
here. This suits a local, single-user deployment.
"""

from __future__ import annotations

import uuid
from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock

from ..core.ensemble import Ensemble
from ..core.simulation import SimulationResult

SESSION_STORE = "session-scenario"
"""Id of the session-wide store (app shell) holding the last playground scenario."""

MAX_CACHE_BYTES = 1024 * 2**20


@dataclass
class CachedRun:
    """The runs of one Run click (one per seed) and the editor node id of each agent index."""

    ensemble: Ensemble
    node_ids: list[str]

    @property
    def result(self) -> SimulationResult:
        """The run of the first seed, shown by views of a single run (canvas, inspector, theory)."""
        return self.ensemble.reference


class ResultCache:
    """Bounded least-recently-used store of runs (by count and by memory).

    The most recent run is always kept, even if it alone exceeds ``max_bytes``.
    """

    def __init__(self, capacity: int = 16, max_bytes: int = MAX_CACHE_BYTES) -> None:
        self._capacity = capacity
        self._max_bytes = max_bytes
        self._runs: OrderedDict[str, CachedRun] = OrderedDict()
        self._sizes: dict[str, int] = {}
        self._lock = Lock()

    def put(self, run: CachedRun) -> str:
        key = uuid.uuid4().hex
        with self._lock:
            self._runs[key] = run
            self._sizes[key] = run.ensemble.nbytes
            while len(self._runs) > 1 and (len(self._runs) > self._capacity
                                           or sum(self._sizes.values()) > self._max_bytes):
                old, _ = self._runs.popitem(last=False)
                del self._sizes[old]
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
