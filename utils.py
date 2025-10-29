import jax.numpy as jnp

def extract_trajectory(init_loc, model_states):
    """Extract location history from scan output."""
    loc_history = [jnp.array(init_loc, dtype=jnp.int32)]
    for i in range(len(model_states['loc'])):
        loc_history.append(model_states['loc'][i])
    return loc_history

def extract_actions(model_states):
    """Extract action history from scan output."""
    act_history = []
    for i in range(len(model_states['act'])):
        act_history.append(model_states['act'][i])  # ✓ Extract 'act', not 'loc'!
    return act_history