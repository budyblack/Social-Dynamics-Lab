import numpy as np

class SparseModel:
    """
    Represents the state of the world and the agents in the Sparse Molavi Model.
    """
    def __init__(
        self,
        adjacency_matrix,
        n_states,
        true_theta,
        initial_beliefs=None,
        adjacency_schedule=None,
    ):
        """
        Initialize the model.

        Args:
            adjacency_matrix (np.ndarray): (n_agents, n_agents) matrix of social weights.
                                           Should be row-stochastic for unanimity.
            n_states (int): Number of possible states.
            true_theta (int): Index of the true state (0 to n_states-1).
            initial_beliefs (np.ndarray, optional): (n_agents, n_states) initial beliefs.
                                                    Defaults to uniform distribution.
        """
        self.adjacency_matrix = np.array(adjacency_matrix, dtype=float)
        if self.adjacency_matrix.ndim != 2 or self.adjacency_matrix.shape[0] != self.adjacency_matrix.shape[1]:
            raise ValueError("adjacency_matrix must be square with shape (n_agents, n_agents).")

        row_sums = self.adjacency_matrix.sum(axis=1, keepdims=True)
        if np.any(row_sums <= 0):
            raise ValueError("Each row in adjacency_matrix must have strictly positive sum.")
        self.adjacency_matrix = self.adjacency_matrix / row_sums

        self.n_agents = self.adjacency_matrix.shape[0]
        self.n_states = n_states
        self.true_theta = true_theta

        self._adjacency_schedule = adjacency_schedule
        self._adjacency_schedule_array = None

        if adjacency_schedule is not None and not callable(adjacency_schedule):
            schedule = np.array(adjacency_schedule, dtype=float)
            if schedule.ndim != 3 or schedule.shape[1:] != (self.n_agents, self.n_agents):
                raise ValueError(
                    "adjacency_schedule must be callable or an array with shape "
                    f"(T, {self.n_agents}, {self.n_agents})."
                )
            row_sums_schedule = schedule.sum(axis=2, keepdims=True)
            if np.any(row_sums_schedule <= 0):
                raise ValueError("Each row in adjacency_schedule must have strictly positive sum.")
            self._adjacency_schedule_array = schedule / row_sums_schedule
        
        if initial_beliefs is None:
            self.beliefs = np.ones((self.n_agents, self.n_states)) / self.n_states
        else:
            self.beliefs = np.array(initial_beliefs)
            if self.beliefs.shape != (self.n_agents, self.n_states):
                raise ValueError(f"initial_beliefs must be shape ({self.n_agents}, {self.n_states})")
            # Normalize to ensure valid probability distribution
            row_sums = self.beliefs.sum(axis=1, keepdims=True)
            self.beliefs = self.beliefs / row_sums

    def get_adjacency_matrix(self, time_step):
        if self._adjacency_schedule is None and self._adjacency_schedule_array is None:
            return self.adjacency_matrix

        if self._adjacency_schedule_array is not None:
            idx = int(np.clip(time_step, 0, len(self._adjacency_schedule_array) - 1))
            return self._adjacency_schedule_array[idx]

        adjacency_t = np.array(self._adjacency_schedule(int(time_step)), dtype=float)
        if adjacency_t.shape != (self.n_agents, self.n_agents):
            raise ValueError(
                "adjacency_schedule callable must return shape "
                f"({self.n_agents}, {self.n_agents}), got {adjacency_t.shape}."
            )

        row_sums = adjacency_t.sum(axis=1, keepdims=True)
        if np.any(row_sums <= 0):
            raise ValueError("Each row returned by adjacency_schedule must have strictly positive sum.")

        return adjacency_t / row_sums
