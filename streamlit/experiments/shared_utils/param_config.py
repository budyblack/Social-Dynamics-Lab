"""Parameter sweep configuration for the convergence benchmark.

``PARAM_RANGES`` defines the valid (min, max) for every benchmarkable
``build_experiment`` argument.  ``INTEGER_PARAMS`` lists the subset that
must stay integer-valued throughout a sweep.
"""

PARAM_RANGES = {
    # Network composition
    "n_agents":               (10,   1000),
    "n_states":               (2,    6),
    "n_signals":              (2,    6),
    # Agent-type ratios
    "informative_ratio":      (0.0,  1.0),
    "stubborn_ratio":         (0.0,  1.0),
    # Adjacency / topology
    "adjacency_mean":         (0.05, 0.95),
    "adjacency_std":          (0.0,  0.8),
    "decay_exponent":         (0.0,  2.0),
    # Signal informativeness
    "informative_bias":       (0.05, 0.95),
    "stubborn_bias":          (0.05, 0.95),
    # Arrival probabilities
    "normal_arrival_prob":    (0.0,  1.0),
    "informative_arrival_prob": (0.0, 1.0),
    "stubborn_arrival_prob":  (0.0,  1.0),
}

# These parameters must remain integers throughout a sweep grid.
INTEGER_PARAMS = {"n_agents", "n_states", "n_signals"}
