"""
agent.py — CS 311 Project 3: RL CartPole Agent
Implements a tabular Q-Learning agent with epsilon-greedy exploration.

Q-Learning update rule:
    Q(s, a) ← Q(s, a) + α [r + γ·max_a'(Q(s', a')) − Q(s, a)]

Where:
    α  = learning rate
    γ  = discount factor
    r  = immediate reward
    s' = next state
"""

import numpy as np
import os

from environment import state_shape, discretize, N_BINS


class QLearningAgent:
    """
    Tabular Q-Learning agent for CartPole-v1.

    Parameters
    ----------
    n_actions     : int   — number of discrete actions (2 for CartPole)
    alpha         : float — learning rate
    gamma         : float — discount factor
    epsilon_start : float — initial exploration probability
    epsilon_min   : float — minimum exploration probability
    epsilon_decay : float — multiplicative decay applied each episode
    n_bins        : int   — bins per state dimension (must match environment.py)
    """

    def __init__(
        self,
        n_actions: int = 2,
        alpha: float = 0.1,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 0.995,
        n_bins: int = N_BINS,
    ):
        self.n_actions     = n_actions
        self.alpha         = alpha
        self.gamma         = gamma
        self.epsilon       = epsilon_start
        self.epsilon_min   = epsilon_min
        self.epsilon_decay = epsilon_decay

        # Q-table: shape (10, 10, 10, 10, 2)
        q_shape = state_shape(n_bins) + (n_actions,)
        self.q_table = np.zeros(q_shape)

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------

    def select_action(self, state_idx: tuple, training: bool = True) -> int:
        """
        Epsilon-greedy action selection.
        During evaluation (training=False) always pick the greedy action.
        """
        if training and np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)    # explore
        return int(np.argmax(self.q_table[state_idx]))  # exploit

    # ------------------------------------------------------------------
    # Learning update
    # ------------------------------------------------------------------

    def update(
        self,
        state_idx: tuple,
        action: int,
        reward: float,
        next_state_idx: tuple,
        done: bool,
    ) -> None:
        """Perform a single Q-Learning update."""
        current_q = self.q_table[state_idx][action]

        if done:
            target = reward   # no future reward after terminal step
        else:
            best_next = np.max(self.q_table[next_state_idx])
            target = reward + self.gamma * best_next

        self.q_table[state_idx][action] += self.alpha * (target - current_q)

    # ------------------------------------------------------------------
    # Exploration decay
    # ------------------------------------------------------------------

    def decay_epsilon(self) -> None:
        """Reduce exploration rate at the end of each episode."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    # ------------------------------------------------------------------
    # Save / Load
    # ------------------------------------------------------------------

    def save(self, path: str = "models/q_table.npy") -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.save(path, self.q_table)
        print(f"[agent] Q-table saved → '{path}'")

    def load(self, path: str = "models/q_table.npy") -> None:
        self.q_table = np.load(path)
        print(f"[agent] Q-table loaded from '{path}'")

    # ------------------------------------------------------------------
    # Info
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"QLearningAgent("
            f"alpha={self.alpha}, gamma={self.gamma}, "
            f"epsilon={self.epsilon:.4f}, "
            f"q_table_shape={self.q_table.shape})"
        )
