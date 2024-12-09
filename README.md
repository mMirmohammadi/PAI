# Probabilistic Artificial Intelligence — Course Projects

> Solutions for the four graded projects in ETH Zurich's Probabilistic AI course, covering Gaussian Processes, Bayesian optimization, reinforcement learning, and more.

Course: **Probabilistic Artificial Intelligence**, ETH Zurich, Fall 2024

## Projects

### Task 1 — Gaussian Process Regression
Regression with Gaussian Processes on noisy data. Involves kernel selection, hyperparameter optimization, and finding optimal prediction points.

### Task 2 — Bayesian Optimization
Black-box optimization using Bayesian methods with learned surrogate models and acquisition functions. Uses pre-trained weight maps for guided exploration.

### Task 3 — Reinforcement Learning / Planning
Decision-making under uncertainty with probabilistic models.

### Task 4 — Advanced Probabilistic Methods
Extended probabilistic inference and decision-making tasks with supplementary theoretical material.

## Project Structure

```
├── Task1/           # GP regression
│   ├── solution.py  # Main solution
│   └── ...
├── Task2/           # Bayesian optimization
│   ├── solution.py
│   └── ...
├── task3_handout/   # RL / planning
│   ├── solution.py
│   └── ...
└── task4_handout/   # Advanced methods
    ├── solution.py
    └── ...
```

Each task includes a Dockerfile for reproducible evaluation and a checker client for submission validation.

## Tech Stack

- Python (NumPy, SciPy, PyTorch)
- Gaussian Processes, Bayesian Optimization
- Docker for sandboxed evaluation
- ETH Euler cluster support
