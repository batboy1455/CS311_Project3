# CS 311 Project 3 — Q-Learning CartPole Agent (Reinforcement Learning)

## Overview
A complete **Reinforcement Learning pipeline** that trains a **Q-Learning agent** to
balance a pole on a moving cart using OpenAI Gymnasium's CartPole-v1 environment.

### Algorithm: Tabular Q-Learning
The agent learns a Q-table that maps (discretized state, action) pairs to expected
cumulative reward. On each step it applies the Bellman update:

```
Q(s, a) ← Q(s, a) + α [r + γ · max_a' Q(s', a') − Q(s, a)]
```

State discretization: 4 continuous dimensions → 10 bins each = 10,000 discrete states.

### Why CartPole + Q-Learning?
- CartPole is the standard benchmark for introductory RL — well-documented, fast to train
- Tabular Q-Learning is the simplest RL algorithm, making it ideal for demonstrating the
  core RL loop (observe → act → reward → update)
- No GPU required; trains to near-perfect performance in minutes on any laptop

## Prerequisites
- Python 3.9 or later

## Installation

```bash
cd CS311_Project3
pip install -r requirements.txt
```

## Running

### Full training + evaluation + plots
```bash
python main.py
```

### Evaluate only (load saved Q-table)
```bash
python main.py --eval
```

### Evaluate with CartPole window visualization
```bash
python main.py --render
```

## Expected Output

```
[train] Starting training for 10000 episodes …
        Solve threshold: mean reward ≥ 450 over last 100 ep.

  Ep   500/10000  |  Reward:   47.0  |  Avg-100:   25.3  |  ε: 0.0821
  Ep  1000/10000  |  Reward:  125.0  |  Avg-100:   98.7  |  ε: 0.0067
  Ep  1500/10000  |  Reward:  500.0  |  Avg-100:  340.1  |  ε: 0.0100
  Ep  2000/10000  |  Reward:  500.0  |  Avg-100:  461.2  |  ε: 0.0100

[train] ✔ Environment solved at episode 2xxx!

[evaluate] Running 20 evaluation episodes (ε=0) …
  Eval episode   1: reward = 500
  ...
[evaluate] Mean reward   : 493.5 ± 14.2
           Success rate  : 95.0%  (reward ≥ 475)

════════════════════
  Mean eval reward: 493.5 ± 14.2
  Success rate    : 95.0%
════════════════════
```

## File Structure

```
CS311_Project3/
├── main.py          # Orchestration: train + evaluate + plot
├── agent.py         # QLearningAgent class (Q-table, update, epsilon-greedy)
├── environment.py   # CartPole wrapper + state discretization
├── train.py         # Training loop (episode loop + Bellman updates)
├── evaluate.py      # Evaluation loop (greedy policy, metrics)
├── models/
│   └── q_table.npy  # Saved Q-table (created after training)
├── plots/
│   └── learning_curve.png  # Three-panel learning curve (created after training)
├── requirements.txt
└── README.md
```

## Hyperparameters

| Parameter        | Value  | Description                                 |
|------------------|--------|---------------------------------------------|
| `alpha` (α)      | 0.10   | Learning rate                               |
| `gamma` (γ)      | 0.99   | Discount factor (near-sighted vs future)    |
| `epsilon_start`  | 1.00   | Initial exploration probability             |
| `epsilon_min`    | 0.01   | Minimum exploration probability             |
| `epsilon_decay`  | 0.995  | Multiplicative decay per episode            |
| `n_episodes`     | 10,000 | Maximum training episodes                   |
| `n_bins`         | 10     | Bins per state dimension (10^4 states)      |

## Environment

| Attribute         | Value                                    |
|-------------------|------------------------------------------|
| Name              | CartPole-v1                              |
| State dims        | 4 (cart pos, cart vel, angle, ang. vel)  |
| Actions           | 2 (push left, push right)                |
| Max episode steps | 500                                      |
| Max reward        | 500                                      |
| Solve threshold   | Mean reward ≥ 475 over 100 episodes      |

## Plots Generated

The `plots/learning_curve.png` shows:
- **Top**: Episode rewards + 100-episode rolling mean (demonstrates learning progress)
- **Bottom-left**: Training reward distribution histogram
- **Bottom-right**: Evaluation episode rewards (green = success, red = failure)
