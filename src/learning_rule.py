from abc import ABC, abstractmethod
import numpy as np

class LearningRule(ABC):
    """
    Abstract base class for social learning rules.
    """
    @abstractmethod
    def update(self, beliefs, adjacency_matrix):
        """
        Compute the interim beliefs based on neighbors' beliefs.

        Args:
            beliefs (np.ndarray): Current beliefs (n_agents, n_states).
            adjacency_matrix (np.ndarray): Social weights (n_agents, n_agents).

        Returns:
            np.ndarray: Interim beliefs (n_agents, n_states).
        """
        pass

class DeGrootRule(LearningRule):
    """
    Standard DeGroot learning: linear averaging of beliefs.
    """
    def update(self, beliefs, adjacency_matrix):
        # beliefs: (n, n_states)
        # adjacency: (n, n)
        # result: (n, n_states)
        return adjacency_matrix @ beliefs

class LogLinearRule(LearningRule):
    """
    Log-Linear learning: linear averaging of log-beliefs (geometric mean of beliefs).
    """
    def update(self, beliefs, adjacency_matrix):
        # Add epsilon to avoid log(0)
        epsilon = 1e-15
        log_beliefs = np.log(np.maximum(beliefs, epsilon))
        
        # Weighted average of log-beliefs
        interim_log = adjacency_matrix @ log_beliefs
        
        # Convert back to probability space
        unnormalized = np.exp(interim_log)
        
        # Normalize
        return unnormalized / unnormalized.sum(axis=1, keepdims=True)
