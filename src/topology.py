import numpy as np
import networkx as nx
import inspect


class NetworkTopology:
    """Build directed binary topology masks with mandatory self-loops.

    Returned matrices are shape (n_agents, n_agents) with entries in {0, 1}.
    A value 1 means edge j -> i is allowed in the social update matrix row i.
    """

    def __init__(self):
        pass

    def _ensure_self_loops(self, matrix):
        np.fill_diagonal(matrix, 1.0)
        return matrix

    def _base_matrix(self, n_agents):
        if n_agents <= 0:
            raise ValueError("n_agents must be positive.")

        matrix = np.zeros((n_agents, n_agents), dtype=float)
        matrix = self._ensure_self_loops(matrix)
        return matrix

    def _build_with_nx(
        self,
        n_agents,
        *,
        nx_func,
        nx_kwargs=None,
        n_transform=None,
        to_directed=True,
        rng=None,
        **kwargs,
    ):
        if n_agents <= 0:
            raise ValueError("n_agents must be positive.")

        nx_callable = getattr(nx, nx_func, None)
        if nx_callable is None:
            raise ValueError(f"Unknown NetworkX function '{nx_func}'.")

        call_kwargs = dict(nx_kwargs or {})
        #call_kwargs.update(kwargs)
        #call_kwargs.pop("rng", None)

        if rng is not None and "seed" not in call_kwargs:
            signature = inspect.signature(nx_callable)
            if "seed" in signature.parameters:
                call_kwargs["seed"] = int(rng.integers(0, np.iinfo(np.int32).max))

        n_param = n_transform(n_agents) if n_transform else n_agents

        graph = nx_callable(n_param, **call_kwargs)
        if to_directed and not graph.is_directed():
            graph = graph.to_directed()

        matrix = nx.to_numpy_array(graph, nodelist=range(n_agents), dtype=float)
        matrix = self._ensure_self_loops(matrix)
        return matrix

    def star_out(self, n_agents, **_):
        matrix = self._base_matrix(n_agents)
        if n_agents > 1:
            matrix[1:, 0] = 1.0
        return matrix

    def star_in(self, n_agents, **_):
        matrix = self._base_matrix(n_agents)
        if n_agents > 1:
            matrix[0, 1:] = 1.0
        return matrix

    def build(self, n_agents, topology_name="complete", **kwargs):
        if topology_name not in TOPOLOGY_BUILDERS:
            available = ", ".join(available_topologies())
            raise ValueError(f"Unknown topology '{topology_name}'. Available topologies: {available}")

        builder = TOPOLOGY_BUILDERS[topology_name]
        kind = builder.get("kind", "nx")

        if kind == "nx":
            rng = kwargs.pop("rng", None)
            matrix = self._build_with_nx(
                int(n_agents),
                nx_func=builder["nx_func"],
                nx_kwargs=builder.get("nx_kwargs", {}),
                n_transform=builder.get("n_transform"),
                to_directed=builder.get("to_directed", True),
                rng=rng,
                **kwargs,
            )
        elif kind == "custom":
            method_name = builder["method"]
            method = getattr(self, method_name)
            matrix = method(int(n_agents), **kwargs)
        else:
            raise ValueError(f"Unknown topology builder kind '{kind}' for topology '{topology_name}'.")

        if np.any(matrix < 0):
            raise ValueError("Topology matrix must be non-negative.")

        return matrix


TOPOLOGY_BUILDERS = {
    "complete": {
        "kind": "nx",
        "nx_func": "complete_graph",
        "nx_kwargs": {"create_using": nx.DiGraph},
    },
    "cycle": {
        "kind": "nx",
        "nx_func": "cycle_graph",
        "nx_kwargs": {"create_using": nx.DiGraph},
    },
    "line": {
        "kind": "nx",
        "nx_func": "path_graph",
        "nx_kwargs": {"create_using": nx.DiGraph},
    },
    "star": {
        "kind": "nx",
        "nx_func": "star_graph",
        "n_transform": lambda n_agents: n_agents - 1,
        "to_directed": True,
    },
    "random": {
        "kind": "nx",
        "nx_func": "erdos_renyi_graph",
        "nx_kwargs": {"p": 0.3, "directed": True},
    },
    "small_world": {
        "kind": "nx",
        "nx_func": "watts_strogatz_graph",
        "nx_kwargs": {"k": 4, "p": 0.1},
        "to_directed": True,
    },
    "barabase_albert":{
        "kind": "nx",
        "nx_func": "barabasi_albert_graph",
        "nx_kwargs": {"m": 2},
        "to_directed": True,
    },
    "scale_free":{
        "kind": "nx",
        "nx_func": "scale_free_graph",
        "nx_kwargs": {"alpha": 0.41, "beta": 0.41, "gamma": 0.18},
        "to_directed": True,
    },
    "star_out": {
        "kind": "custom",
        "method": "star_out",
    },
    "star_in": {
        "kind": "custom",
        "method": "star_in",
    },
}


def available_topologies():
    return list(TOPOLOGY_BUILDERS.keys())


def build_topology_matrix(n_agents, topology_name="complete", **kwargs):
    topology = NetworkTopology()
    return topology.build(int(n_agents), topology_name=topology_name, **kwargs)