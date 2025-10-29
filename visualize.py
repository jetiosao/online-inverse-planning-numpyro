import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Circle, Rectangle
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
from PIL import Image
import requests
from io import BytesIO
import tempfile

# Agent image and goal colors
AGENT_IMG_URL = "https://gist.githubusercontent.com/ztangent/9472b4888d3b6a3ca3232d9d841b6169/raw/human.png"
AGENT_IMG = None  # Lazy load

GOAL_COLORS = [
    '#D41159', '#FFC20A', '#1A85FF', '#007D68',
    '#785EF0', '#D55E00', '#56B4E9', '#CC79A7'
]

def load_agent_image():
    """Lazy load agent image from URL."""
    global AGENT_IMG
    if AGENT_IMG is None:
        response = requests.get(AGENT_IMG_URL)
        AGENT_IMG = Image.open(BytesIO(response.content))
    return AGENT_IMG

def render_trace(ax, grid, init_loc, goal_locs, loc_history, t=None):
    """
    Render a trace of the gridworld agent model to an existing axis.
    
    Parameters:
    -----------
    ax : matplotlib axis
        Axis to render to
    grid : Grid object or array
        The gridworld grid
    init_loc : array
        Initial location
    goal_locs : list of tuples
        Goal locations
    loc_history : list
        History of locations
    t : int, optional
        Timestep to render up to (if None, render all)
    """
    ax.clear()
    
    # Get grid array
    grid_array = grid
    rows, cols = grid_array.shape

    # Draw initial location
    start_row, start_col = init_loc[0], init_loc[1]
    agent_img = load_agent_image()
    extent = [start_col, start_col + 1, rows - start_row - 1, rows - start_row]
    ax.imshow(agent_img, extent=extent, zorder=10, alpha=.5)
    
    for i in range(rows):
        for j in range(cols):
            if grid_array[i, j] == 1:  # Wall
                rect = Rectangle((j, rows - i - 1), 1, 1, 
                               facecolor='black', edgecolor='gray', linewidth=2)
            else:  # Free space
                rect = Rectangle((j, rows - i - 1), 1, 1, 
                               facecolor='white', edgecolor='gray', linewidth=1)
            ax.add_patch(rect)

    # Set up grid
    ax.set_xlim(0, cols)
    ax.set_ylim(0, rows)
    ax.set_aspect('equal')
    ax.set_xticks(range(cols + 1))
    ax.set_yticks(range(rows + 1))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.grid(True, linewidth=0.5, color='gray', alpha=0.3)
    
    # Render goal locations as colored diamonds
    for idx, goal_loc in enumerate(goal_locs):
        g_row, g_col = goal_loc
        # Flip y coordinate
        x, y = g_col + 0.5, rows - g_row - 0.5
        color = GOAL_COLORS[idx % len(GOAL_COLORS)]
        
        # Draw diamond
        diamond = patches.RegularPolygon(
            (x, y), 4, radius=0.4, orientation=0,
            facecolor=color, edgecolor='black', linewidth=2, zorder=5
        )
        ax.add_patch(diamond)
    
    # Determine how many steps to render
    T = len(loc_history) - 1
    if t is None:
        t = T
    else:
        t = min(t, T)
    
    # Render agent trajectory (up to timestep t)
    for i in range(1, t + 1):
        loc = loc_history[i]
        loc_row, loc_col = int(loc[0]), int(loc[1])
        x, y = loc_col + 0.5, rows - loc_row - 0.5
        
        # Draw trajectory marker (circle with dot)
        outer = Circle((x, y), 0.15, facecolor='white', 
                      edgecolor='black', linewidth=3, zorder=3)
        inner = Circle((x, y), 0.08, facecolor='black', 
                      edgecolor='black', linewidth=1, zorder=4)
        ax.add_patch(outer)
        ax.add_patch(inner)
    
    # Render current agent location as image
    if t >= 0:
        cur_loc = loc_history[min(t, len(loc_history) - 1)]
        loc_row, loc_col = int(cur_loc[0]), int(cur_loc[1])
        
        # Load and display agent image
        agent_img = load_agent_image()
        extent = [loc_col, loc_col + 1, rows - loc_row - 1, rows - loc_row]
        ax.imshow(agent_img, extent=extent, zorder=10)
    
    return ax

def render_trace_figure(grid, init_loc, goal_locs, loc_history, t=None, 
                        figsize=(8, 8)):
    """
    Render a trace of the gridworld agent model to a new figure.
    
    Returns:
    --------
    fig, ax : matplotlib figure and axis
    """
    fig, ax = plt.subplots(1, 1, figsize=figsize)
    render_trace(ax, grid, init_loc, goal_locs, loc_history, t)
    ax.set_title(f'Gridworld Agent (t={t if t is not None else len(loc_history)-1})', 
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig, ax

def anim_trace(grid, init_loc, goal_locs, loc_history, 
               figsize=(8, 8), fps=2, filename=None):
    """
    Animate a trace of the gridworld agent model over time.
    
    Parameters:
    -----------
    filename : str, optional
        If provided, save animation to this file (e.g., 'animation.gif')
        If None, display animation interactively
    fps : int
        Frames per second
    
    Returns:
    --------
    anim : FuncAnimation object
    """
    T = len(loc_history) - 1
    
    fig, ax = plt.subplots(1, 1, figsize=figsize)
    
    def update(t):
        render_trace(ax, grid, init_loc, goal_locs, loc_history, t)
        ax.set_title(f'Gridworld Agent (t={t}/{T})', 
                    fontsize=14, fontweight='bold')
        return ax.get_children()
    
    anim = FuncAnimation(fig, update, frames=range(T + 1), 
                        interval=1000/fps, blit=False, repeat=True)
    
    if filename:
        if filename.endswith('.gif'):
            writer = PillowWriter(fps=fps)
            anim.save(filename, writer=writer)
            print(f"Animation saved to {filename}")
        elif filename.endswith('.mp4'):
            anim.save(filename, fps=fps, extra_args=['-vcodec', 'libx264'])
            print(f"Animation saved to {filename}")
        else:
            anim.save(filename, fps=fps)
            print(f"Animation saved to {filename}")
    
    return anim

def render_traces(traces_data, figsize=None, n_rows=None, n_cols=None):
    """
    Render a collection of traces as a grid of subplots in a new figure.
    
    Parameters:
    -----------
    traces_data : list of dicts
        Each dict should contain: 'grid', 'init_loc', 'goal_locs', 'loc_history', 't' (optional)
    n_rows, n_cols : int, optional
        Grid dimensions (auto-computed if not provided)
    figsize : tuple, optional
        Figure size (auto-computed if not provided)
    
    Returns:
    --------
    fig : matplotlib figure
    """
    n_traces = len(traces_data)
    
    if n_rows is None or n_cols is None:
        n_cols = int(np.ceil(np.sqrt(n_traces)))
        n_rows = int(np.ceil(n_traces / n_cols))
    
    if figsize is None:
        figsize = (4 * n_cols, 4 * n_rows)
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    
    # Handle single subplot case
    if n_traces == 1:
        axes = np.array([axes])
    axes = axes.flatten()
    
    for idx, trace_data in enumerate(traces_data):
        ax = axes[idx]
        t = trace_data.get('t', None)
        render_trace(ax, trace_data['grid'], trace_data['init_loc'], 
                    trace_data['goal_locs'], trace_data['loc_history'], t)
        ax.set_title(f'Trace {idx + 1}', fontsize=10, fontweight='bold')
    
    # Hide unused subplots
    for idx in range(n_traces, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    return fig

def anim_traces(traces_data, figsize=None, n_rows=None, n_cols=None, 
                fps=2, filename=None):
    """
    Animate a collection of traces over time.
    
    Parameters:
    -----------
    traces_data : list of dicts
        Each dict should contain: 'grid', 'init_loc', 'goal_locs', 'loc_history'
    filename : str, optional
        If provided, save animation to this file
    
    Returns:
    --------
    anim : FuncAnimation object
    """
    n_traces = len(traces_data)
    
    if n_rows is None or n_cols is None:
        n_cols = int(np.ceil(np.sqrt(n_traces)))
        n_rows = int(np.ceil(n_traces / n_cols))
    
    if figsize is None:
        figsize = (4 * n_cols, 4 * n_rows)
    
    # Find maximum timesteps across all traces
    T = max(len(trace['loc_history']) - 1 for trace in traces_data)
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    
    # Handle single subplot case
    if n_traces == 1:
        axes = np.array([axes])
    axes = axes.flatten()
    
    def update(t):
        for idx, trace_data in enumerate(traces_data):
            ax = axes[idx]
            trace_T = len(trace_data['loc_history']) - 1
            trace_t = min(t, trace_T)
            render_trace(ax, trace_data['grid'], trace_data['init_loc'],
                        trace_data['goal_locs'], trace_data['loc_history'], trace_t)
            ax.set_title(f'Trace {idx + 1} (t={trace_t}/{trace_T})', 
                        fontsize=10, fontweight='bold')
        
        # Hide unused subplots
        for idx in range(n_traces, len(axes)):
            axes[idx].axis('off')
        
        return fig.get_children()
    
    anim = FuncAnimation(fig, update, frames=range(T + 1), 
                        interval=1000/fps, blit=False, repeat=True)
    
    if filename:
        if filename.endswith('.gif'):
            writer = PillowWriter(fps=fps)
            anim.save(filename, writer=writer)
            print(f"Animation saved to {filename}")
        elif filename.endswith('.mp4'):
            anim.save(filename, fps=fps, extra_args=['-vcodec', 'libx264'])
            print(f"Animation saved to {filename}")
        else:
            anim.save(filename, fps=fps)
            print(f"Animation saved to {filename}")
    
    return anim

# # Example usage
# if __name__ == "__main__":
#     from numpyro.handlers import seed
#     import jax.random as random
    
#     # Generate a single trace
#     rng_key = random.PRNGKey(42)
#     with seed(rng_seed=42):
#         goal, loc_history, act_history = gridworld_agent_model(
#             T, grid, init_loc, goal_locs, beta
#         )
    
#     print("=== Single Trace Rendering ===")
#     fig, ax = render_trace_figure(grid, init_loc, goal_locs, loc_history)
#     plt.show()
    
#     print("\n=== Single Trace Animation ===")
#     anim = anim_trace(grid, init_loc, goal_locs, loc_history, 
#                      fps=2, filename='trace_animation.gif')
#     plt.show()
    
#     print("\n=== Multiple Traces ===")
#     # Generate multiple traces
#     traces_data = []
#     for seed_val in range(4):
#         with seed(rng_seed=seed_val):
#             goal, loc_history, act_history = gridworld_agent_model(
#                 T, grid, init_loc, goal_locs, beta
#             )
#         traces_data.append({
#             'grid': grid,
#             'init_loc': init_loc,
#             'goal_locs': goal_locs,
#             'loc_history': loc_history
#         })
    
#     fig = render_traces(traces_data)
#     plt.show()
    
#     print("\n=== Multiple Traces Animation ===")
#     anim = anim_traces(traces_data, fps=2, filename='traces_animation.gif')
#     plt.show()