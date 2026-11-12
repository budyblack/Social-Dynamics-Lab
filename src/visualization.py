import numpy as np
import os
import math
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import networkx as nx


def _build_directed_graph_from_adjacency(adjacency_matrix):
    adjacency_matrix = np.asarray(adjacency_matrix)
    n_agents = adjacency_matrix.shape[0]

    G = nx.DiGraph()
    G.add_nodes_from(range(n_agents))

    for i in range(n_agents):
        for j in range(n_agents):
            if adjacency_matrix[i, j] > 0:
                G.add_edge(j, i, weight=adjacency_matrix[i, j])

    return G


def _resolve_graph_layout(G, layout):
    if layout == "spring":
        return nx.spring_layout(G, scale=20, k=3 / np.sqrt(max(1, G.order())), seed=42)
    if layout == "circular":
        return nx.circular_layout(G)
    if layout == "kamada_kawai":
        return nx.kamada_kawai_layout(G)
    if layout == "planar":
        try:
            return nx.planar_layout(G)
        except Exception:
            return nx.spring_layout(G, scale=20, k=3 / np.sqrt(max(1, G.order())), seed=42)

    raise ValueError(f"Unknown layout: {layout}")


def _draw_directed_graph_structure(
    G,
    pos,
    ax,
    *,
    edge_color="gray",
    edge_width=1.0,
    edge_alpha=0.8,
    arrowsize=14,
    connectionstyle="arc3,rad=0.08",
    draw_labels=True,
    label_font_size=8,
):
    nx.draw_networkx_edges(
        G,
        pos,
        ax=ax,
        edge_color=edge_color,
        width=edge_width,
        arrows=True,
        arrowstyle="-|>",
        arrowsize=arrowsize,
        connectionstyle=connectionstyle,
        alpha=edge_alpha,
    )

    if draw_labels:
        nx.draw_networkx_labels(
            G,
            pos,
            ax=ax,
            font_size=label_font_size,
        )


def animate_belief_evolution(adjacency_matrix, belief_history, output_file='belief_animation.mp4',
                            state_index=0, fps=10, figsize=(10, 8),
                            layout='spring', node_size=800, cmap='cividis',
                            iteration_step=100):
    """
    Create an animated visualization of agent beliefs evolving over time on a network graph.
    
    The graph structure is fixed, and node colors change to represent belief values at each
    time step. Nodes are colored based on their belief in a specific state.
    
    Args:
        adjacency_matrix (np.ndarray): 
            Square matrix (n_agents, n_agents) representing agent connections.
            Entry [i,j] represents the influence weight from agent j to agent i.
            
        belief_history (list or np.ndarray):
            Sequence of belief states. Each element should be shape (n_agents, n_states).
            This is typically the output from Simulation.run(track_history=True).
            
        output_file (str):
            Path to save the animation file. Supports formats like '.mp4', '.gif', '.avi'.
            Default is 'belief_animation.mp4'.
            
        state_index (int):
            Which state dimension to visualize (0 to n_states-1).
            Default is 0 (first state).
            
        fps (int):
            Frames per second for the animation. Default is 10.
            
        figsize (tuple):
            Figure size as (width, height). Default is (10, 8).
            
        layout (str):
            Network layout algorithm: 'spring', 'circular', 'kamada_kawai', or 'planar'.
            Default is 'spring'.
            
        node_size (int):
            Size of nodes in the graph. Default is 800.
            
        cmap (str):
            Colormap for node coloring. Default is 'cividis' (colorblind-friendly).
            Examples: 'viridis', 'plasma', 'inferno', 'magma'.

        iteration_step (int):
            Show one animation frame every `iteration_step` simulation iterations.
            Higher values reduce rendering/saving cost. Default is 100.
    
    Returns:
        anim (matplotlib.animation.FuncAnimation):
            The animation object (can be used to save or further manipulate).
    """
    
    # Ensure belief_history is a numpy array
    belief_history = np.array(belief_history)
    n_timesteps, n_agents, n_states = belief_history.shape
    
    # Validate inputs
    assert adjacency_matrix.shape == (n_agents, n_agents), \
        f"Adjacency matrix should be ({n_agents}, {n_agents}), got {adjacency_matrix.shape}"
    assert state_index < n_states, \
        f"state_index {state_index} out of range [0, {n_states-1}]"
    assert iteration_step > 0, "iteration_step must be a positive integer"

    frame_indices = np.arange(0, n_timesteps, iteration_step, dtype=int)
    if frame_indices.size == 0 or frame_indices[-1] != n_timesteps - 1:
        frame_indices = np.append(frame_indices, n_timesteps - 1)
    
    G = _build_directed_graph_from_adjacency(adjacency_matrix)
    pos = _resolve_graph_layout(G, layout)
    
    # Setup figure and axes
    fig, ax = plt.subplots(figsize=figsize)
    
    # Initial drawing setup (fixed graph)
    ax.set_title(f'Agent Belief Evolution in State {state_index}\n(Time: 0)', fontsize=14)
    ax.axis('off')

    _draw_directed_graph_structure(
        G,
        pos,
        ax,
        edge_color="gray",
        edge_width=1.2,
        edge_alpha=0.7,
        arrowsize=14,
        connectionstyle="arc3,rad=0.08",
        draw_labels=True,
        label_font_size=9,
    )

    belief_frames = belief_history[frame_indices, :, state_index]
    initial_beliefs = belief_frames[0]

    nodes_artist = nx.draw_networkx_nodes(
        G,
        pos,
        ax=ax,
        node_color=initial_beliefs,
        cmap=cmap,
        vmin=0,
        vmax=1,
        node_size=node_size,
        edgecolors='black',
        linewidths=2
    )

    cbar = plt.colorbar(nodes_artist, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(f'Belief in State {state_index}', rotation=270, labelpad=15)

    title_artist = ax.title
    
    def update_frame(frame):
        """Update function for animation."""
        t = frame_indices[frame]
        current_beliefs = belief_frames[frame]
        nodes_artist.set_array(current_beliefs)
        
        title_artist.set_text(f'Agent Belief Evolution in State {state_index}\n(Time: {t})')
        return nodes_artist, title_artist
    
    # Create animation
    anim = animation.FuncAnimation(
        fig,
        update_frame,
        frames=len(frame_indices),
        repeat=False,
        interval=max(1, 1000 // fps),
        blit=True,
    )
    
    # Save animation
    print(f"Saving animation to {output_file}...")
    try:
        writer = animation.PillowWriter(fps=fps) if output_file.endswith('.gif') else None
        if writer is None and output_file.endswith('.mp4'):
            writer = animation.FFMpegWriter(fps=fps, bitrate=1800)
        
        if writer:
            anim.save(output_file, writer=writer)
        else:
            anim.save(output_file, fps=fps)
        print(f"Animation saved successfully to {output_file}")
    except Exception as e:
        print(f"Error saving animation: {e}")
        print("Make sure FFmpeg is installed (for .mp4) or Pillow is available (for .gif)")
    
    plt.close()
    return anim


def plot_belief_snapshot(adjacency_matrix, beliefs, state_index=0, title=None,
                        figsize=(10, 8), layout='spring', node_size=800, cmap='cividis'):
    """
    Create a static plot of agent beliefs on a network graph at a single time point.
    
    Args:
        adjacency_matrix (np.ndarray):
            Square matrix (n_agents, n_agents) representing agent connections.
            
        beliefs (np.ndarray):
            Belief state of shape (n_agents, n_states).
            
        state_index (int):
            Which state dimension to visualize. Default is 0.
            
        title (str):
            Title for the plot. If None, uses a default.
            
        figsize (tuple):
            Figure size as (width, height). Default is (10, 8).
            
        layout (str):
            Network layout algorithm: 'spring', 'circular', 'kamada_kawai', or 'planar'.
            
        node_size (int):
            Size of nodes. Default is 800.
            
        cmap (str):
            Colormap for node coloring. Default is 'cividis' (colorblind-friendly).
    
    Returns:
        fig, ax: Matplotlib figure and axes objects.
    """
    n_agents, n_states = beliefs.shape
    
    G = _build_directed_graph_from_adjacency(adjacency_matrix)
    pos = _resolve_graph_layout(G, layout)
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    # Prepare colors
    norm = Normalize(vmin=0, vmax=1)
    sm = ScalarMappable(cmap=cmap, norm=norm)
    
    current_beliefs = beliefs[:, state_index]
    node_colors = [sm.to_rgba(current_beliefs[node]) for node in G.nodes()]
    
    _draw_directed_graph_structure(
        G,
        pos,
        ax,
        edge_color="gray",
        edge_width=1.2,
        edge_alpha=0.7,
        arrowsize=14,
        connectionstyle="arc3,rad=0.08",
        draw_labels=False,
    )
    
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors,
                          node_size=node_size, edgecolors='black', linewidths=2)
    
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=10, font_weight='bold')
    
    # Add colorbar
    cbar = plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(f'Belief in State {state_index}', rotation=270, labelpad=15)
    
    # Set title
    if title is None:
        title = f'Agent Beliefs in State {state_index}'
    ax.set_title(title, fontsize=14)
    ax.axis('off')
    
    return fig, ax


def plot_believe_evolution(history_np, true_theta, groups):
    fig, ax = plt.subplots(figsize=(10, 6))
    time_axis = np.arange(history_np.shape[0])

    plotted_groups = 0
    for group_name, group_indices in groups.items():
        if len(group_indices) == 0:
            continue

        group_series = history_np[:, group_indices, true_theta]
        group_mean = np.mean(group_series, axis=1)
        group_std = np.std(group_series, axis=1)

        line = ax.plot(time_axis, group_mean, label=f"{group_name} (mean)")[0]
        color = line.get_color()
        lower_bound = np.clip(group_mean - group_std, 0.0, 1.0)
        upper_bound = np.clip(group_mean + group_std, 0.0, 1.0)
        ax.plot(time_axis, lower_bound, linestyle="--", color=color, alpha=0.6)
        ax.plot(time_axis, upper_bound, linestyle="--", color=color, alpha=0.6)

        plotted_groups += 1

    if plotted_groups == 0:
        ax.text(0.5, 0.5, "No groups available to plot", ha="center", va="center")

    ax.set_title(f"Belief in True State (Theta={true_theta}) over Time")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Belief")
    ax.set_ylim(0, 1)
    ax.grid(True)
    ax.legend()

    return fig


def generate_belief_gif(config, history_np, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, "belief_network_evolution.gif")

    max_frames = int(config.get("max_gif_frames", 80))
    n_steps = int(config["steps"])
    if max_frames <= 1:
        iteration_step = max(1, n_steps)
    else:
        iteration_step = max(1, math.ceil(max(1, n_steps - 1) / (max_frames - 1)))

    animate_belief_evolution(
        adjacency_matrix=config["adjacency"],
        belief_history=history_np,
        output_file=output_file,
        state_index=config["true_theta"],
        fps=int(config.get("animation_fps", 15)),
        layout=config.get("animation_layout", "circular"),
        iteration_step=iteration_step,
    )

    return output_file


def build_agent_type_graph(adjacency_matrix, groups, layout="spring"):
    G = _build_directed_graph_from_adjacency(adjacency_matrix)
    pos = _resolve_graph_layout(G, layout)

    fig, ax = plt.subplots(figsize=(14, 10))

    informative = set(np.asarray(groups.get("Informative", []), dtype=int).tolist())
    stubborn = set(np.asarray(groups.get("Stubborn", []), dtype=int).tolist())

    node_colors = []
    for node in G.nodes():
        if node in informative:
            node_colors.append("lightblue")
        elif node in stubborn:
            node_colors.append("lightcoral")
        else:
            node_colors.append("lightgrey")

    d = dict(G.degree)
    node_sizes = [max(1, d[k]) * 30 for k in G.nodes()]

    _draw_directed_graph_structure(
        G,
        pos,
        ax,
        edge_color="gray",
        edge_width=1.0,
        edge_alpha=0.8,
        arrowsize=14,
        connectionstyle="arc3,rad=0.08",
        draw_labels=False,
    )
    nx.draw_networkx_nodes(
        G,
        pos,
        ax=ax,
        nodelist=list(G.nodes()),
        node_size=node_sizes,
        node_color=node_colors,
        edgecolors="black",
        linewidths=0.8,
    )
    nx.draw_networkx_labels(
        G,
        pos,
        ax=ax,
        font_size=8,
    )

    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=color,
            markeredgecolor="black",
            markersize=10,
            label=label,
        )
        for label, color in [
            ("Informative", "lightblue"),
            ("Normal", "lightgrey"),
            ("Stubborn", "lightcoral"),
        ]
    ]
    ax.legend(handles=handles, loc="upper right", frameon=True)

    ax.set_title("Agent Types on Communication Graph")
    ax.axis("off")

    return fig
