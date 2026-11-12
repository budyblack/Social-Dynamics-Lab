"""Simulation results section.

Renders, in order:
1. Belief evolution line plot.
2. Network GIF export (on demand).
3. Agent-type network graph (on demand).
4. Final per-agent belief table.

Usage::

    from ui.simulation_section import render_simulation_section

    render_simulation_section(config, history_np, groups, generated_dir)
"""

import os

import streamlit as st

from src.visualization import build_agent_type_graph, generate_belief_gif, plot_believe_evolution


def render_simulation_section(config, history_np, groups, generated_dir):
    """Render the full simulation results section.

    Args:
        config: experiment config dict returned by ``build_experiment``.
        history_np: ndarray of shape ``(steps+1, n_agents, n_states)``.
        groups: dict mapping group name -> agent index array.
        generated_dir: directory path for saving exported GIFs.
    """
    # ---- Belief evolution plot ------------------------------------------
    fig = plot_believe_evolution(history_np, config["true_theta"], groups)
    st.subheader("Belief Evolution Plot")
    st.pyplot(fig, width=1000)

    st.divider()

    # ---- Network layout selector (shared by GIF and graph) --------------
    network_layout = st.selectbox(
        "Network graph layout",
        options=["spring", "circular", "kamada_kawai", "planar"],
        index=0,
    )

    # ---- GIF export -----------------------------------------------------
    if st.button("Generate GIF"):
        with st.spinner("Generating GIF..."):
            gif_config = dict(config)
            gif_config["animation_layout"] = network_layout
            gif_path = generate_belief_gif(gif_config, history_np, output_dir=generated_dir)

        st.success("GIF generated.")
        st.image(gif_path)
        with open(gif_path, "rb") as gif_file:
            st.download_button(
                label="Download GIF",
                data=gif_file,
                file_name="belief_network_evolution.gif",
                mime="image/gif",
            )

    # ---- Agent-type network graph ---------------------------------------
    if st.button("Plot Agent Types Graph"):
        graph_fig = build_agent_type_graph(config["adjacency"], groups, layout=network_layout)
        st.pyplot(graph_fig, width=1000)

    # ---- Final beliefs table --------------------------------------------
    final_true_beliefs = history_np[-1, :, config["true_theta"]]
    st.subheader("Final Belief in True State")
    st.write(final_true_beliefs)
