"""
evaluate.py — CS 311 Project 3: RL CartPole Agent
Evaluates a trained Q-Learning agent over multiple episodes (no exploration).
"""

import numpy as np
from typing import List

from environment import make_env, discretize
from agent import QLearningAgent


def evaluate(
    agent: QLearningAgent,
    n_eval_episodes: int = 20,
    render: bool = False,
) -> dict:
    """
    Run the trained agent for *n_eval_episodes* with epsilon=0 (greedy only).

    Parameters
    ----------
    agent           : QLearningAgent — trained agent with loaded Q-table
    n_eval_episodes : int            — number of evaluation episodes
    render          : bool           — whether to render the CartPole window

    Returns
    -------
    dict with keys:
      - rewards       : list of per-episode rewards
      - mean_reward   : float
      - std_reward    : float
      - min_reward    : float
      - max_reward    : float
      - success_rate  : float — fraction of episodes with reward >= 475
    """
    render_mode = "human" if render else None
    env = make_env(render_mode=render_mode)
    rewards: List[float] = []

    print(f"\n[evaluate] Running {n_eval_episodes} evaluation episodes (ε=0) …")

    for ep in range(1, n_eval_episodes + 1):
        obs, _ = env.reset()
        state_idx = discretize(obs)
        total_reward = 0.0
        done = False

        while not done:
            action = agent.select_action(state_idx, training=False)  # greedy
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            state_idx = discretize(next_obs)
            total_reward += reward

        rewards.append(total_reward)
        print(f"  Eval episode {ep:>3}: reward = {total_reward:.0f}")

    env.close()

    mean_r    = float(np.mean(rewards))
    std_r     = float(np.std(rewards))
    min_r     = float(np.min(rewards))
    max_r     = float(np.max(rewards))
    success_r = float(np.mean([r >= 475 for r in rewards]))

    print(f"\n[evaluate] ── Results ─────────────────────────────")
    print(f"           Mean reward   : {mean_r:.1f} ± {std_r:.1f}")
    print(f"           Min / Max     : {min_r:.0f} / {max_r:.0f}")
    print(f"           Success rate  : {success_r*100:.1f}%  (reward ≥ 475)")
    print(f"[evaluate] ────────────────────────────────────────\n")

    return {
        "rewards":      rewards,
        "mean_reward":  mean_r,
        "std_reward":   std_r,
        "min_reward":   min_r,
        "max_reward":   max_r,
        "success_rate": success_r,
    }
