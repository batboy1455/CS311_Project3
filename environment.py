"""
environment.py — CS 311 Project 3: RL CartPole Agent
Wraps the Gymnasium CartPole-v1 environment and handles state discretization
required for tabular Q-Learning.

CartPole-v1 State Space (continuous, 4 dimensions):
  [0] Cart position        — range approx [-2.4, 2.4]
  [1] Cart velocity        — unbounded, practically [-3.0, 3.0]
  [2] Pole angle (radians) — range approx [-0.418, 0.418]  (±24°)
  [3] Pole angular velocity — unbounded, practically [-3.5, 3.5]

Action Space: Discrete(2)
  0 = Push cart LEFT
  1 = Push cart RIGHT

Episode ends when:
  - |cart position| > 2.4
  - |pole angle|    > 12°  (0.2094 rad)
  - Episode length  > 500 steps (v1 gives +1 each step, max reward = 500)
"""

import numpy as np
import gymnasium as gym

# State dimension boundaries for discretization
# Values are clipped to these ranges before binning.
BOUNDS_LOW  = np.array([-2.4,  -3.0,  -0.42,  -3.5])
BOUNDS_HIGH = np.array([ 2.4,   3.0,   0.42,   3.5])

# Number of bins per dimension (10^4 = 10,000 states)
N_BINS = 10


def make_env(render_mode: str = None) -> gym.Env:
    """Create and return a CartPole-v1 Gymnasium environment."""
    return gym.make("CartPole-v1", render_mode=render_mode)


def discretize(state: np.ndarray, n_bins: int = N_BINS) -> tuple:
    """
    Convert a continuous CartPole state vector to a discrete tuple index.

    Parameters
    ----------
    state  : np.ndarray — 4-element continuous observation
    n_bins : int        — number of bins per dimension

    Returns
    -------
    tuple of ints — index into the Q-table
    """
    # Clip to expected bounds
    clipped = np.clip(state, BOUNDS_LOW, BOUNDS_HIGH)
    # Scale to [0, n_bins) for each dimension
    scaled = (clipped - BOUNDS_LOW) / (BOUNDS_HIGH - BOUNDS_LOW) * n_bins
    discrete = tuple(np.minimum(scaled.astype(int), n_bins - 1))
    return discrete


def state_shape(n_bins: int = N_BINS) -> tuple:
    """Return the shape of the full Q-table state dimensions."""
    return tuple([n_bins] * 4)  # (10, 10, 10, 10)


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    env = make_env()
    obs, _ = env.reset()
    print(f"Raw initial state : {obs}")
    print(f"Discretized state : {discretize(obs)}")
    print(f"Q-table shape     : {state_shape()} + (2,) actions")
    env.close()
