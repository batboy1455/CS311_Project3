"""
train.py — CS 311 Project 3: RL CartPole Agent
Training loop: runs episodes, collects rewards, and updates the Q-table.
"""

import numpy as np
from collections import deque
from typing import Tuple, List

from environment import make_env, discretize
from agent import QLearningAgent


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(
    agent: QLearningAgent,
    n_episodes: int = 5000,
    log_interval: int = 200,
    solve_threshold: float = 450.0,
    solve_window: int = 100,
) -> Tuple[List[float], List[float]]:
    """
    Train the Q-Learning agent on CartPole-v1.

    Parameters
    ----------
    agent           : QLearningAgent — the agent to train
    n_episodes      : int            — total training episodes
    log_interval    : int            — print progress every N episodes
    solve_threshold : float          — mean reward to consider environment solved
    solve_window    : int            — rolling window for convergence check

    Returns
    -------
    episode_rewards : list[float] — reward per episode
    rolling_means   : list[float] — rolling mean over *solve_window* episodes
    """
    env = make_env()
    episode_rewards = []
    recent_rewards  = deque(maxlen=solve_window)
    rolling_means   = []

    print(f"\n[train] Starting training for {n_episodes} episodes …")
    print(f"        Solve threshold: mean reward ≥ {solve_threshold} over last {solve_window} ep.")
    print()

    for episode in range(1, n_episodes + 1):
        obs, _ = env.reset()
        state_idx = discretize(obs)
        total_reward = 0.0
        done = False

        while not done:
            # Select action
            action = agent.select_action(state_idx, training=True)

            # Step environment
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            next_state_idx = discretize(next_obs)

            # Q-Learning update
            agent.update(state_idx, action, reward, next_state_idx, done)

            state_idx = next_state_idx
            total_reward += reward

        # Post-episode updates
        agent.decay_epsilon()
        episode_rewards.append(total_reward)
        recent_rewards.append(total_reward)
        roll_mean = float(np.mean(recent_rewards))
        rolling_means.append(roll_mean)

        # Logging
        if episode % log_interval == 0:
            print(
                f"  Ep {episode:>5}/{n_episodes}"
                f"  |  Reward: {total_reward:>6.1f}"
                f"  |  Avg-{solve_window}: {roll_mean:>6.1f}"
                f"  |  ε: {agent.epsilon:.4f}"
            )

        # Early stopping
        if len(recent_rewards) == solve_window and roll_mean >= solve_threshold:
            print(f"\n[train] ✔ Environment solved at episode {episode}! "
                  f"Mean reward = {roll_mean:.1f}")
            break

    env.close()
    print(f"\n[train] Training complete. Final ε = {agent.epsilon:.4f}")
    return episode_rewards, rolling_means


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("train.py imported OK")
