"""Static explanatory text of the playground: help paragraphs, notes and tooltips.

Explanations of parameters are not here: each one is the ``help`` (and short
``hint``) of its ``Parameter`` in ``core/`` (scenario, network, roles,
population, models), so the Learn page shows the same text. Short labels (button
names, section titles) stay next to their component in ``layout.py``, and
messages that depend on the current state are written by the callbacks that
produce them.

A ``*_HINT`` is the one line shown in the panel; the note it summarises opens in
an info popover.
"""

from __future__ import annotations

from ....core.network import WEIGHTING_NOTE

# --- Scenario panel -------------------------------------------------------------------------
FILE_NOTE = ("A scenario file (.json) stores the whole configuration: model and parameters, the "
             "network on the canvas (with your edits), agent roles and simulation settings. Ties "
             "that no channel uses, because their listener is stubborn in every channel, are not "
             "saved. The file also lists the network each channel uses (effective_networks).")
GENERATE_HINT = "The network on the canvas is built from these settings and the seed."
GENERATE_NOTE = ("The network on the canvas is built from these settings and the seed "
                 "(Simulation). Once you edit it by hand, the bar above the network shows which "
                 "changes are not applied yet.")
REGULAR_NOTE = "Every agent not assigned below is a regular agent."
REASSIGN_HINT = "Changing shares or placements reassigns the roles."
STUBBORN_IN_HELP = ("An agent stubborn in a channel keeps its value there and listens to nobody, "
                    "but those who listen to it still hear it. That channel's network drops the "
                    "ties the agent listens through; the ties stay drawn and come back if it stops "
                    "being stubborn. Stubborn in beliefs is the stubborn role: a fixed belief and "
                    "no signals. Stubborn in interpretations can go with any role.")
CHANNEL_NOTES = {
    "hidden": "Ties a stubborn agent listens through are not shown: this network does not use them.",
    "unweighted": "Line widths are not to scale here: the inspector shows the weights of this network.",
    "recoloured": "Colours: only agents stubborn in this network are in the stubborn colour; agents "
                  "stubborn in beliefs only are shown as regular here.",
    "none": "Interpretations stay private (A′ = I): this network has no ties.",
}
REASSIGN_NOTE = ("Changing shares or placements reassigns the roles. On a hand-edited network, use "
                 "Apply changes above the network: only the roles you changed are placed again, on "
                 "the network as drawn.")

# --- Network panel: editing modes (icon, label, hint shown while the mode is active) ---------
MODES = {
    "select": ("cursor", "Inspect",
               "Click an agent or a tie to see and edit it. Drag agents to rearrange the picture."),
    "connect": ("arrow-right", "Connect",
                ("Click the agent who speaks, then the agent who listens (click the first agent "
                 "again to cancel). The arrow shows the direction of influence. New ties get trust "
                 "weight 1; change it in Inspect mode.")),
    "paint": ("brush", "Paint role", "Click agents to give them the selected role."),
    "delete": ("eraser", "Delete", "Click an agent or a tie to remove it."),
}

# --- Network panel: tooltips --------------------------------------------------------------
APPLY_SETTINGS_HELP = ("Apply the changed trust, self-confidence and role settings to the network "
                       "as drawn, keeping your other edits.")
REGENERATE_HELP = ("Build a new network from the Scenario settings, discarding the hand edits. A "
                   "network loaded from a guided example or a file is restored as it was loaded, "
                   "unless the topology or the number of agents has changed.")
ADD_AGENT_HELP = ("Add an unconnected agent with the self-confidence set in the Network section "
                  "(in Paint mode, with the selected role).")
LAYOUT_HELP = "Choose a layout, then click ↻ to rearrange the picture"
RELAYOUT_HELP = "Rearrange the picture with the chosen layout"

# --- Inspector ----------------------------------------------------------------------------
INSPECTOR_EMPTY = "Select an agent or a tie in Inspect mode."
WEIGHT_EDIT_HINT = "Editing either value updates the other. Click Apply to save."
# Label of the per-agent initial value, by the model's observable kind.
INITIAL_LABELS = {
    "opinion": "Initial opinion, 0 to 1 (empty = drawn by the model)",
    "belief": ("Initial belief in θ*, strictly between 0 and 1, the rest split equally over the "
               "wrong states (empty = drawn by the model)"),
}
SELF_WEIGHT_HELP = (f"The self-confidence s is unnormalised. {WEIGHTING_NOTE} The normalised "
                    "self-confidence is the share of the agent's attention kept for its own opinion. "
                    "Editing one updates the other, keeping the agent's trust weights fixed (so their "
                    "normalised weights change too). An agent that gives no positive trust weight to "
                    "anyone keeps its own opinion: its normalised self-confidence is 1 whatever s, "
                    "and so does a stubborn agent. Click Apply to save.")
EDGE_WEIGHT_HELP = (f"The trust weight is unnormalised. {WEIGHTING_NOTE} The normalised weight is "
                    "the share of the listener's attention this tie gets. Editing one updates the "
                    "other, keeping the listener's self-confidence and other trust weights fixed "
                    "(so their normalised weights change too). If the listener is stubborn, the "
                    "normalised weight is 0: it listens to nobody. Click Apply to save.")
REVERSE_HELP = ("Make the tie run the other way, keeping its trust weight. On a two-way tie the two "
                "directions swap their trust weights.")
# Own parameter values of the inspected agent or tie, by kind of selection.
LOCAL_TITLES = {"node": "This agent's own values", "edge": "This tie's own values"}
BELIEF_NETWORK_TITLE = "Belief network A"
LOCAL_SHARE_NOTE = ("The normalised value is the share of the listener's attention this weight gets "
                    "in that network: the weight divided by the listener's total weight there, its "
                    "weight on itself included. Editing one updates the other, keeping the "
                    "listener's other weights fixed. It is unknown while some of these weights are "
                    "drawn at random, which happens only when the simulation runs. "
                    "For an agent stubborn in that network it is fixed: 1 on itself, 0 on the ties it "
                    "would listen through.")
LOCAL_HINT = "Empty: the scenario value is used. Click Apply to save."
LOCAL_SCENARIO_OPTION = "As in the scenario"
LOCAL_NOTE = ("A value set here replaces the scenario value for this agent or tie only, and stays when "
              "the scenario settings change. Clear the field to use the scenario value again. Values "
              "the current model or role does not use are kept on the network and apply again if you "
              "switch back, but they are not saved in the scenario file.")

# --- Results panel ------------------------------------------------------------------------
DISTRIBUTION_NOTE = ("Where the opinions of non-stubborn agents concentrate over time (darker = more "
                     "agents). Splitting bands reveal polarisation (two groups) or fragmentation "
                     "(several).")
EXPORT_NOTE = ("Download the simulated trajectories of the last run as a CSV table, one row per "
               "seed, time step and agent. To save the configuration itself, use Save file at the "
               "top of the Scenario panel.")
SEED_MODES = {"single": "Simulation seed", "range": "Range of seeds"}
SEEDS_HINT = "Repeat the run on the same network, once per seed, and summarise across seeds."
SEEDS_NOTE = [
    "With a range, the run is repeated once per seed, from the first to the last, on the network "
    "shown on the canvas. The ties, trust weights and roles stay as drawn (the Simulation seed "
    "still builds the network). Each seed redraws only the initial values not set by hand, the "
    "wrong states targeted by stubborn and misinformed agents, and the random events during the "
    "run (signals, meetings). A model without random events whose initial values are all set by "
    "hand gives the same run for every seed.",
    "Plots show the mean over seeds and a band between two quantiles of the seeds. Metrics are "
    "computed for each run and summarised the same way; a metric that is undefined in a run (for "
    "example a time never reached) is left out of the summary, and the number of runs with a "
    "value is shown. The Distribution tab pools the agents of every run. Theory, the canvas "
    "colouring and the playback show the run of the first seed.",
    "Quantiles use linear interpolation between order statistics (numpy's default, type 7 in "
    "Hyndman & Fan 1996, The American Statistician 50(4), 361-365).",
]
AGENT_HELP = ("Type or pick an agent id (as shown on the network) to plot only that agent. With a "
              "range of seeds, the line is its mean over seeds.")
ALL_AGENTS_LABEL = "All agents (role averages)"
INTERPRETATION_NOTE = ("ℓᵢ,ₜ(ω|θ): the probability agent i expects for signal ω if θ were the true "
                       "state. Dashed lines: fᵢ(ω), the probability of ω in the data agent i "
                       "observes (informed and misinformed agents), which does not depend on θ. "
                       "Signal ωₖ points at the k-th state; signals beyond the d-th point at none.")
STATE_HELP = ("Whose belief the plots, metrics and canvas colours show. θ* is the true state. "
              "The Theory tab always compares θ* with the wrong states.")
