from .heterogenous_distributions import build_experiment as build_heterogenous_experiment
from .heterogenous_distributions import HeterogenousDistributionsExperiment
from .stub_adj_t_invariant import build_experiment as build_adj_invariable_theory_experiment
from .stub_adj_t_invariant import StubAdjTimeInvariant
from .stub_misinf_adj_t_invariant import build_experiment as build_a_inv_malicious_experiment
from .stub_misinf_adj_t_invariant import StubMisinfAdjTimeInvariant
from .log_linear_article import LogLinearArticleExperiment
from .log_linear_article import build_experiment as build_log_linear_experiment
from .shared_utils import PARAM_RANGES, INTEGER_PARAMS

EXPERIMENT_BUILDERS = {
    "Log-linear (baseline)": build_log_linear_experiment,
    "Heterogeneous distributions": build_heterogenous_experiment,
    "stub_adj_t_invariant": build_adj_invariable_theory_experiment,
    "stub_misinf_adj_t_invariant": build_a_inv_malicious_experiment,
}

EXPERIMENT_CLASSES = {
    "Log-linear (baseline)": LogLinearArticleExperiment,
    "Heterogeneous distributions": HeterogenousDistributionsExperiment,
    "stub_adj_t_invariant": StubAdjTimeInvariant,
    "stub_misinf_adj_t_invariant": StubMisinfAdjTimeInvariant,
}


def get_experiment_builder(experiment_name):
    if experiment_name not in EXPERIMENT_BUILDERS:
        available = ", ".join(EXPERIMENT_BUILDERS)
        raise ValueError(f"Unknown experiment '{experiment_name}'. Available experiments: {available}")

    return EXPERIMENT_BUILDERS[experiment_name]


def get_experiment_instance(experiment_name):
    if experiment_name not in EXPERIMENT_CLASSES:
        available = ", ".join(EXPERIMENT_CLASSES)
        raise ValueError(f"Unknown experiment '{experiment_name}'. Available experiments: {available}")

    return EXPERIMENT_CLASSES[experiment_name]()
