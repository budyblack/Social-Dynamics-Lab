import numpy as np

class SignalDistribution:
    """
    Manages the generation of private signals based on the state.
    """
    def __init__(self, likelihoods):
        """
        Args:
            likelihoods (np.ndarray): Array of shape (n_agents, n_states, n_signals).
                                      likelihoods[i, theta, s] = P(omega=s | state=theta) for agent i.
                                      Must be row-stochastic (sum over signals = 1).
        """
        self.likelihoods = np.array(likelihoods)
        self.n_agents, self.n_states, self.n_signals = self.likelihoods.shape
        
        # Validate stochasticity
        if not np.allclose(self.likelihoods.sum(axis=2), 1.0):
            raise ValueError("Likelihoods must sum to 1 over the signal dimension.")

    def draw_signals(self, true_theta, arrival_mask, rng, signal_source_states=None):
        """
        Draw signals for agents who receive them.

        Args:
            true_theta (int): The default state index used to draw signals.
            arrival_mask (np.ndarray): Boolean array (n_agents,) indicating who receives a signal.
            signal_source_states (np.ndarray, optional): Integer array of shape (n_agents,)
                specifying the state index used to generate each agent's signal. When None,
                all agents use ``true_theta``.

        Returns:
            np.ndarray: Array of shape (n_agents,) containing signal indices.
                        For agents with False in arrival_mask, the value is undefined (e.g. 0),
                        but should be ignored by the caller.
        """
        active_agents = np.where(arrival_mask)[0]
        n_active = len(active_agents)
        
        signals = np.zeros(len(arrival_mask), dtype=int)
        
        if n_active == 0:
            return signals
            
        if signal_source_states is None:
            source_states = np.full(len(arrival_mask), int(true_theta), dtype=int)
        else:
            source_states = np.asarray(signal_source_states, dtype=int)
            if source_states.shape != (len(arrival_mask),):
                raise ValueError(
                    "signal_source_states must have shape "
                    f"({len(arrival_mask)},), got {source_states.shape}"
                )
            if np.any(source_states < 0) or np.any(source_states >= self.n_states):
                raise ValueError(
                    f"signal_source_states entries must be in [0, {self.n_states - 1}]"
                )

        active_source_states = source_states[active_agents]

        # Probabilities for active agents at their selected source state
        # Shape: (n_active, n_signals)
        probs = self.likelihoods[active_agents, active_source_states, :]
        
        # Vectorized random choice
        # We use cumsum and a random number for each agent
        cum_probs = np.cumsum(probs, axis=1)
        r = rng.random((n_active, 1))
        
        # argmax finds the first index where cum_probs > r
        drawn_signals = (r < cum_probs).argmax(axis=1)
        
        signals[active_agents] = drawn_signals
        
        return signals
