"""Component ids of the playground page (single source of truth)."""

from ....core.roles import GROUP_ORDER
from ...state import SESSION_STORE

# Scenario panel
QUERY = "pg-query"  # ?preset= / ?model= of the page URL
PRESET = "pg-preset"
CUSTOM = "custom"  # value of the preset select once the scenario differs from the example
LESSON = "pg-lesson"
UPLOAD = "pg-upload"
UPLOAD_RESET = "pg-upload-reset"  # dummy output of the clientside input reset
LOADED = "pg-loaded"
NETWORK_SOURCE = "pg-network-source"  # settings the canvas network was built from + edited flag
MODEL = "pg-model"
MODEL_SUMMARY = "pg-model-summary"
MODEL_PARAMS = "pg-model-params"
MODEL_PARAM = "pg-model-param"
# Nonce of the load each parameter panel was last rendered for.
MODEL_PANEL_FOR = "pg-model-panel-for"
TOPOLOGY_PANEL_FOR = "pg-topology-panel-for"
TOPOLOGY = "pg-topology"
TOPOLOGY_INFO = "pg-topology-info"
TOPOLOGY_PARAMS = "pg-topology-params"
TOPOLOGY_PARAM = "pg-topology-param"
N_AGENTS = "pg-n-agents"
WEIGHTING = "pg-weighting"
SELF_WEIGHT = "pg-self-weight"
SEED = "pg-seed"
# Info buttons of section notes (a control's info button is ``controls.info_id(<its id>)``).
GENERATE_INFO = "pg-generate-note-about"
REASSIGN_INFO = "pg-reassign-note-about"
GENERATE = "pg-generate"
APPLY_SETTINGS = "pg-apply-settings"  # apply changed settings to a hand-edited network
APPLY_WRAP = "pg-apply-wrap"
GENERATE_WRAP = "pg-generate-wrap"
NETWORK_STATUS = "pg-network-status"  # status bar above the canvas
NETWORK_MESSAGE = "pg-network-message"  # status text: built / edited / pending, or an error
COMPOSITION_WARNING = "pg-composition-warning"
STEPS = "pg-steps"
AUTO_RUN = "pg-auto-run"
RUN = "pg-run"

# One row per role or trait (share, placement, label, parameters)
SHARE = {group: f"pg-share-{group}" for group in GROUP_ORDER}
PLACE = {group: f"pg-place-{group}" for group in GROUP_ORDER}
ROLE_ROW = {group: f"pg-role-row-{group}" for group in GROUP_ORDER}
ROLE_LABEL = {group: f"pg-role-label-{group}" for group in GROUP_ORDER}
ROLE_PARAMS = {group: f"pg-role-params-{group}" for group in GROUP_ORDER}
NETWORK_MODEL_PARAMS = "pg-network-model-params"
AGENT_MODEL_PARAMS = "pg-agent-model-params"

# Network editor
GRAPH = "pg-graph"
MODE = "pg-mode"
MODE_HINT = "pg-mode-hint"
PAINT_ROLE = "pg-paint-role"
PAINT_WRAP = "pg-paint-wrap"
TWO_WAY = "pg-two-way"
ADD_NODE = "pg-add-node"
LAYOUT = "pg-layout"
RELAYOUT = "pg-relayout"
PENDING = "pg-pending"
VERSION = "pg-version"
NETWORK_INFO = "pg-network-info"
COLOR_BY = "pg-color-by"
CHANNEL = "pg-channel"  # channel whose network the canvas shows
CHANNEL_WRAP = "pg-channel-wrap"  # hidden for models with a single channel
LEGEND = "pg-legend"

# Inspector
SELECTION = "pg-selection"
INSPECTOR_EMPTY = "pg-insp-empty"
NODE_PANEL = "pg-insp-node"
NODE_TITLE = "pg-insp-node-title"
NODE_ROLE = "pg-insp-role"
NODE_STUBBORN = "pg-insp-stubborn"  # channels the agent is stubborn in
NODE_STUBBORN_WRAP = "pg-insp-stubborn-wrap"  # hidden for models with a single channel
NODE_SELF = "pg-insp-self"
NODE_SELF_SHARE = "pg-insp-self-share"
NODE_INITIAL = "pg-insp-initial"
NODE_INITIAL_WRAP = "pg-insp-initial-wrap"
NODE_INITIAL_LABEL = "pg-insp-initial-label"
NODE_INFO = "pg-insp-node-info"
NODE_LOCAL = "pg-insp-node-local"  # the agent's own parameter values (filled by show_local_fields)
NODE_LOCAL_PARAM = "pg-insp-node-local-param"  # one field: {"type": NODE_LOCAL_PARAM, "key": <key>}
NODE_LOCAL_SHARE = "pg-insp-node-local-share"  # normalised value of an agent's own weight
NODE_BELIEF_TITLE = "pg-insp-node-belief-title"  # shown when the model has a second network
EDGE_PANEL = "pg-insp-edge"
EDGE_TITLE = "pg-insp-edge-title"
EDGE_WEIGHT = "pg-insp-weight"
EDGE_SHARE = "pg-insp-share"
EDGE_LOCAL = "pg-insp-edge-local"  # the tie's own parameter values
EDGE_LOCAL_PARAM = "pg-insp-edge-local-param"
EDGE_LOCAL_SHARE = "pg-insp-edge-local-share"  # normalised value of a tie's own weight
EDGE_BELIEF_TITLE = "pg-insp-edge-belief-title"  # shown when the model has a second network
EDGE_NOTE = "pg-insp-edge-note"  # channels that do not use the tie
APPLY = "pg-insp-apply"
DELETE = "pg-insp-delete"
REVERSE = "pg-insp-reverse"
ACTIONS = "pg-insp-actions"
INSPECTOR_MESSAGE = "pg-insp-message"  # errors of Apply / Delete / Reverse

# Playback and results
PLAY = "pg-play"
TICK = "pg-tick"
FRAME = "pg-frame"
TIME_LABEL = "pg-time-label"
RESULT = "pg-result"
STATUS = "pg-status"
SHOW_AGENTS = "pg-show-agents"
# Seeds of the run: the Simulation seed only, or a range repeated on the same network
SEED_MODE = "pg-seed-mode"
SEED_FIRST = "pg-seed-first"
SEED_LAST = "pg-seed-last"
SEEDS_INFO = "pg-seeds-note-about"
SEED_RANGE = "pg-seed-range"  # first/last seed, band and help line (range only)
BAND = "pg-band"  # quantile band drawn across seeds
AGENT = "pg-agent"  # one agent (editor node id) or ALL_AGENTS in the trajectory plot
ALL_AGENTS = "__all__"  # value of AGENT for the role averages
STATE = "pg-state"  # learning models: state whose belief plots, metrics and canvas show
STATE_WRAP = "pg-state-wrap"  # hidden for models with a single observable
RESULT_TABS = "pg-result-tabs"
TRAJECTORIES = "pg-trajectories"
# Interpretations over time (shared-interpretations model)
INTERPRETATION_TAB = "pg-interpretation-tab"
INTERPRETATION_STATE = "pg-interpretation-state"
INTERPRETATION_SIGNAL = "pg-interpretation-signal"
INTERPRETATIONS = "pg-interpretations"
DISTRIBUTION = "pg-distribution"
METRICS = "pg-metrics"
THEORY = "pg-theory"
THEORY_VIEW = "pg-theory-view"  # created inside the Theory tab by show_theory
THEORY_GRAPH = "pg-theory-graph"
RESULT_HEADER = "pg-result-header"
DOWNLOAD_SCENARIO = "pg-download-scenario"
DOWNLOAD_HISTORY = "pg-download-history"
SCENARIO_FILE = "pg-scenario-file"
HISTORY_FILE = "pg-history-file"

# Session-wide store defined in the app shell (also read by the sweep page)
SESSION = SESSION_STORE
