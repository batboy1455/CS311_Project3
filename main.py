"""
main.py — CS 311 Project 3: RL CartPole Agent
Orchestrates training, evaluation, visualization, and model persistence.

Usage:
    python main.py            # Train + evaluate + plot
    python main.py --eval     # Load saved model and evaluate only
    python main.py --render   # Evaluate with visual CartPole window
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from agent import QLearningAgent
from train import train
from evaluate import evaluate

PLOTS_DIR  = "plots"
MODELS_DIR = "models"
MODEL_PATH = os.path.join(MODELS_DIR, "q_table.npy")


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_learning_curves(
    episode_rewards: list,
    rolling_means:   list,
    eval_results:    dict,
    save_path:       str = None,
) -> None:
    """
    Three-panel figure:
      Top:    Episode rewards + rolling mean (learning curve)
      Bottom-left:  Reward distribution histogram (training)
      Bottom-right: Evaluation episode rewards bar chart
    """
    fig = plt.figure(figsize=(14, 9))
    fig.suptitle("Q-Learning Agent — CartPole-v1\nCS 311 Project 3", fontsize=13, y=0.98)
    gs = gridspec.GridSpec(2, 2, height_ratios=[2, 1], hspace=0.35, wspace=0.3)

    episodes = np.arange(1, len(episode_rewards) + 1)

    # --- Learning curve ---
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(episodes, episode_rewards, color="#aac4e0", linewidth=0.6,
             alpha=0.6, label="Episode reward")
    ax1.plot(episodes, rolling_means,   color="#1a6bbd", linewidth=2.0,
             label="Rolling mean (100 ep)")
    ax1.axhline(475, color="green", linestyle="--", linewidth=1.2,
                label="Solve threshold (475)")
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Total Reward")
    ax1.set_title("Learning Curve")
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    # Annotation: final rolling mean
    final_mean = rolling_means[-1]
    ax1.annotate(
        f"Final avg: {final_mean:.1f}",
        xy=(episodes[-1], final_mean),
        xytext=(-80, 20), textcoords="offset points",
        arrowprops=dict(arrowstyle="->", color="navy"),
        fontsize=9, color="navy",
    )

    # --- Training reward histogram ---
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.hist(episode_rewards, bins=30, color="#1a6bbd", alpha=0.75, edgecolor="white")
    ax2.axvline(np.mean(episode_rewards), color="orange", linestyle="--",
                linewidth=1.5, label=f"Mean={np.mean(episode_rewards):.1f}")
    ax2.set_xlabel("Episode Reward")
    ax2.set_ylabel("Frequency")
    ax2.set_title("Training Reward Distribution")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    # --- Evaluation bar chart ---
    ax3 = fig.add_subplot(gs[1, 1])
    eval_rewards = eval_results["rewards"]
    colors = ["#2ecc71" if r >= 475 else "#e74c3c" for r in eval_rewards]
    ax3.bar(range(1, len(eval_rewards) + 1), eval_rewards, color=colors, edgecolor="white")
    ax3.axhline(475, color="green", linestyle="--", linewidth=1.2, label="Solve threshold")
    ax3.axhline(eval_results["mean_reward"], color="orange", linestyle="--",
                linewidth=1.2, label=f"Mean={eval_results['mean_reward']:.1f}")
    ax3.set_xlabel("Evaluation Episode")
    ax3.set_ylabel("Total Reward")
    ax3.set_title(f"Eval Rewards  (Success rate: {eval_results['success_rate']*100:.0f}%)")
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3, axis="y")

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[main] Plot saved → '{save_path}'")

    plt.show()


def print_summary(eval_results: dict, n_train_episodes: int) -> None:
    """Print a final performance summary table."""
    print("=" * 55)
    print("  FINAL SUMMARY")
    print("=" * 55)
    print(f"  Algorithm       : Tabular Q-Learning")
    print(f"  Environment     : CartPole-v1 (Gymnasium)")
    print(f"  Training eps    : {n_train_episodes}")
    print(f"  Eval episodes   : {len(eval_results['rewards'])}")
    print(f"  Mean eval reward: {eval_results['mean_reward']:.1f} ± {eval_results['std_reward']:.1f}")
    print(f"  Success rate    : {eval_results['success_rate']*100:.1f}%")
    print("=" * 55)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    eval_only  = "--eval"   in sys.argv
    render_viz = "--render" in sys.argv

    # ── Hyperparameters ────────────────────────────────────────────
    N_EPISODES    = 10_000
    ALPHA         = 0.1
    GAMMA         = 0.99
    EPS_START     = 1.0
    EPS_MIN       = 0.01
    EPS_DECAY     = 0.995
    N_EVAL        = 20

    print("=" * 55)
    print("  CS 311 Project 3 — Q-Learning CartPole Agent")
    print("=" * 55)

    # ── Create agent ────────────────────────────────────────────────
    agent = QLearningAgent(
        alpha=ALPHA,
        gamma=GAMMA,
        epsilon_start=EPS_START,
        epsilon_min=EPS_MIN,
        epsilon_decay=EPS_DECAY,
    )
    print(f"\n[main] {agent}")

    # ── Train or load ────────────────────────────────────────────────
    if eval_only:
        if not os.path.exists(MODEL_PATH):
            print(f"[ERROR] No saved model at '{MODEL_PATH}'. Run without --eval first.")
            sys.exit(1)
        agent.load(MODEL_PATH)
        agent.epsilon = 0.0   # pure exploitation for evaluation
        episode_rewards = []
        rolling_means   = []
        n_trained       = 0
    else:
        episode_rewards, rolling_means = train(
            agent,
            n_episodes=N_EPISODES,
            log_interval=500,
        )
        agent.save(MODEL_PATH)
        n_trained = len(episode_rewards)

    # ── Evaluate ─────────────────────────────────────────────────────
    agent.epsilon = 0.0   # greedy evaluation
    eval_results = evaluate(agent, n_eval_episodes=N_EVAL, render=render_viz)

    # ── Summary ──────────────────────────────────────────────────────
    print_summary(eval_results, n_trained)

    # ── Plot (skip if eval-only and no training data) ────────────────
    if not eval_only:
        plot_path = os.path.join(PLOTS_DIR, "learning_curve.png")
        plot_learning_curves(episode_rewards, rolling_means, eval_results, save_path=plot_path)

    print("[main] Done.")


if __name__ == "__main__":
    main()
