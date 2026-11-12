import numpy as np

class Simulation:
    """
    Orchestrates the simulation of the Sparse Molavi Model.
    """
    def __init__(self, model, learning_rule, arrival_process, signal_distribution):
        """
        Args:
            model (SparseModel): The model state.
            learning_rule (LearningRule): The social learning rule.
            arrival_process (ArrivalProcess): The signal arrival process.
            signal_distribution (SignalDistribution): The signal generation mechanism.
        """
        self.model = model
        self.learning_rule = learning_rule
        self.arrival_process = arrival_process
        self.signal_distribution = signal_distribution
        self.history = []

    def run(self, steps, rng, track_history=True):
        """
        Run the simulation for a specified number of steps.

        Args:
            steps (int): Number of time steps to simulate.
            rng (np.random.Generator): Random number generator.
            track_history (bool): Whether to store the history of beliefs.

        Returns:
            list: A list of belief arrays (if track_history is True), otherwise empty list.
                  The final state is always available in self.model.beliefs.
        """
        if track_history:
            # Store initial state
            self.history.append(self.model.beliefs.copy())
            
        for t in range(1, steps + 1):
            # 1. Social Update (Interim Beliefs)
            # \tilde\mu_{i,t} = f_{i,t}((\mu_{j,t-1})_{j\in N_i})
            if hasattr(self.model, "get_adjacency_matrix"):
                adjacency_matrix = self.model.get_adjacency_matrix(t - 1)
            else:
                adjacency_matrix = self.model.adjacency_matrix

            interim_beliefs = self.learning_rule.update(self.model.beliefs, adjacency_matrix)
            
            # 2. Signal Arrival
            # \iota_{i,t}
            arrivals = self.arrival_process.get_arrivals(t, self.model.n_agents)
            
            # 3. Signal Realization
            # \omega_{i,t}
            # We get signals for everyone, but only valid for arrivals
            signal_source_states = getattr(self.model, "signal_source_states", None)
            signals = self.signal_distribution.draw_signals(
                self.model.true_theta,
                arrivals,
                rng,
                signal_source_states=signal_source_states,
            )
            
            # 4. Bayesian Update
            # \mu_{i,t} = BU(\tilde\mu_{i,t}; \omega_{i,t}) if \iota_{i,t}=1 else \tilde\mu_{i,t}
            
            new_beliefs = interim_beliefs.copy()
            
            active_indices = np.where(arrivals)[0]
            
            if len(active_indices) > 0:
                # Extract relevant data for active agents
                # Shape: (n_active, n_states)
                current_interim = interim_beliefs[active_indices]
                
                # Shape: (n_active,)
                received_signals = signals[active_indices]
                
                # Get likelihoods for the received signals
                # self.signal_distribution.likelihoods: (n_agents, n_states, n_signals)
                # We want likelihoods[i, :, s] for each active agent i and signal s
                # Advanced indexing:
                # dim 0: active_indices
                # dim 1: all states (:)
                # dim 2: received_signals
                
                # Result shape: (n_active, n_states)
                l_matrix = self.signal_distribution.likelihoods[active_indices, :, received_signals]
                
                # Bayesian update: multiply and normalize
                posterior_unnormalized = current_interim * l_matrix
                
                # Normalize
                normalization = posterior_unnormalized.sum(axis=1, keepdims=True)
                
                # Handle potential division by zero (though unlikely with full support)
                # If normalization is 0, it means the signal was impossible under current belief.
                # We can leave it as is or handle it. Assuming full support and non-zero priors.
                
                new_beliefs[active_indices] = posterior_unnormalized / normalization
            
            # Update model state
            self.model.beliefs = new_beliefs
            
            if track_history:
                self.history.append(self.model.beliefs.copy())
                
        return self.history
