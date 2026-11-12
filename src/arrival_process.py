from abc import ABC, abstractmethod
import numpy as np

class ArrivalProcess(ABC):
    """
    Abstract base class for signal arrival processes.
    """
    @abstractmethod
    def get_arrivals(self, t: int, n_agents: int) -> np.ndarray:
        """
        Determine which agents receive a signal at time t.

        Args:
            t (int): Current time step.
            n_agents (int): Number of agents.

        Returns:
            np.ndarray: Boolean array of shape (n_agents,) where True indicates signal arrival.
        """
        pass

class BernoulliArrival(ArrivalProcess):
    """
    Signals arrive according to a Bernoulli process (independent across agents and time).
    """
    def __init__(self, p):
        """
        Args:
            p (float or np.ndarray): Probability of signal arrival. 
                                     Can be a scalar or an array of shape (n_agents,).
        """
        self.p = p

    def get_arrivals(self, t: int, n_agents: int) -> np.ndarray:
        return np.random.rand(n_agents) < self.p

class RoundRobinArrival(ArrivalProcess):
    """
    Signals arrive deterministically in a round-robin fashion.
    """
    def __init__(self):
        pass

    def get_arrivals(self, t: int, n_agents: int) -> np.ndarray:
        # Agent (t-1) % n_agents receives the signal at time t (assuming t starts at 1)
        # Or we can just say at time t, agent t % n receives it.
        # Let's assume t starts at 1.
        idx = (t - 1) % n_agents
        arrivals = np.zeros(n_agents, dtype=bool)
        arrivals[idx] = True
        return arrivals

class DeterministicArrival(ArrivalProcess):
    """
    Signals arrive according to a pre-defined schedule.
    """
    def __init__(self, schedule_func):
        """
        Args:
            schedule_func (callable): Function taking (t, n_agents) and returning boolean array.
        """
        self.schedule_func = schedule_func

    def get_arrivals(self, t: int, n_agents: int) -> np.ndarray:
        return self.schedule_func(t, n_agents)
