# 🤖 Advanced Machine Learning & Reinforcement Learning Suite

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Notebook](https://img.shields.io/badge/notebook-executes%20end%20to%20end-brightgreen.svg)](#running-it)
[![Libraries](https://img.shields.io/badge/Libraries-scikit--learn%20%7C%20NumPy%20%7C%20pandas-orange.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Three parts of the Advanced Machine Learning course (ELE 365) in one executable notebook: a
supervised churn benchmark, tabular Q-learning on a slippery gridworld, and a Deep
Q-Network — all with the numbers measured, not asserted.

Faculty of Engineering, New Ismailia National University (NINU) — **Ammar Abdelfattah & Project Team**.

---

## Contents

- [Running it](#running-it) · [Part I — churn benchmark](#part-i--customer-churn-benchmark-telecom_churncsv-3333-rows) · [Part II — Q-learning](#part-ii--tabular-q-learning-on-frozenlake) · [Part III — DQN](#part-iii--deep-q-network) · [What was broken and is now fixed](#what-was-broken-and-is-now-fixed)

> **Headline results (measured, held-out):** Hist Gradient Boosting wins the churn benchmark (**ROC-AUC 0.9040**, F1 0.816); tabular Q-learning reaches **0.785** greedy success on slippery FrozenLake; the DQN reaches **1.000 on the deterministic grid** — a different, easier environment, as Part III states plainly.

## Running it

```bash
git clone https://github.com/marbdalftah72-spec/Advanced-Machine-Learning-Suite.git
cd Advanced-Machine-Learning-Suite
pip install -r requirements.txt
jupyter notebook Advanced_Machine_Learning_Project.ipynb

# or run it headless and check the outputs:
jupyter nbconvert --to notebook --execute --inplace Advanced_Machine_Learning_Project.ipynb
```

The notebook in this repository is committed **with its outputs**, from a full run on
Python 3.10 with scikit-learn 1.7.2. It takes about 15 seconds on a laptop CPU.

## Part I — Customer churn benchmark (`telecom_churn.csv`, 3333 rows)

A `ColumnTransformer` scales the numeric columns and one-hot encodes the categorical ones,
the split is stratified 75/25, and four classifiers are compared with class weighting for
the minority (churn) class. Measured on the held-out 834-row test split:

| Model | ROC-AUC | Precision (churn) | Recall (churn) | F1 (churn) |
|---|---:|---:|---:|---:|
| Logistic Regression (L2) | 0.7959 | 0.336 | 0.702 | 0.455 |
| Random Forest | 0.8870 | 0.760 | 0.653 | 0.702 |
| **Hist Gradient Boosting** | **0.9040** | **0.892** | **0.752** | **0.816** |
| Multi-Layer Perceptron (MLP) | 0.8628 | 0.657 | 0.554 | 0.601 |

Gradient boosting wins on every metric. Logistic regression is the odd one out: class
weighting pushes its recall to 0.702 at a precision of 0.336, so it flags a lot of false
positives — a useful reminder that a balanced-class model is not automatically a good one.

## Part II — Tabular Q-learning on FrozenLake

A 4×4 gridworld with a `FrozenLakeSimulator` that implements the slippery stochastic
transitions directly, Q-learning with the Bellman update
`Q(s,a) ← Q(s,a) + α[r + γ max Q(s',a') − Q(s,a)]` and ε-greedy exploration with decay,
trained for 4000 episodes.

**Greedy policy success rate over 1000 evaluation episodes: 0.785** on the slippery lake.

The learned Q-table is printed by the notebook. The rows for the four hole states stay at
zero, which is correct: those states are terminal and never bootstrapped from.

## Part III — Deep Q-Network

A linear Q-function over one-hot states, trained with an experience-replay buffer and a
periodically synced target network, for 1200 episodes on the deterministic version of the
grid.

**Greedy success rate over 1000 evaluation episodes: 1.000.**

Read that honestly: the DQN is evaluated on the **deterministic** grid, where the optimal
path is a fixed sequence and a linear function over one-hot states can represent it
exactly. It is not evidence that the DQN beats Q-learning on the hard (slippery) version —
the two agents were not evaluated on the same environment. The notebook says which
environment each number comes from.

## What was broken and is now fixed

The notebook as committed earlier did not execute. Two real bugs were fixed to make this
run reproducible:

1. Three `print("` calls had a raw newline inside the string literal, which is a
   `SyntaxError` in Python — the notebook could not run at all.
2. The preprocessing one-hot encoded the `phone number` column, a per-customer identifier
   with thousands of unique values. On the test split `OneHotEncoder` raised
   `ValueError: Found unknown categories`. The column is now dropped as an identifier and
   the encoder is set to `handle_unknown="ignore"`.

## Repository structure

```text
├── Advanced_Machine_Learning_Project.ipynb  # the whole project, executed with outputs
├── Documentation.md                         # theory: MDP formulation, Bellman, DQN components
├── telecom_churn.csv                        # 3333-row churn dataset
├── requirements.txt
└── README.md
```

## Limitations

- One churn dataset and one gridworld: the point is a reproducible, honestly-measured course suite, not a state-of-the-art claim.
- Part II and Part III are evaluated on different environments (slippery vs deterministic), so their success rates must not be compared head-to-head.
- The DQN uses a linear Q-function over one-hot states; it demonstrates replay + target-network mechanics, not deep function approximation at scale. For hand-written DQN/PPO on a control problem, see [inventory-optimization-rl](https://github.com/marbdalftah72-spec/inventory-optimization-rl).

## Related work

- [inventory-optimization-rl](https://github.com/marbdalftah72-spec/inventory-optimization-rl) — Q-learning / DQN / PPO from scratch in NumPy
- [Neural-Network](https://github.com/marbdalftah72-spec/Neural-Network) — crack-classification architecture benchmark
- [portfolio](https://github.com/marbdalftah72-spec/portfolio) — full project showcase

## Reference

- Mnih et al. (2015), *Human-level control through deep reinforcement learning* — replay
  buffer and target network.
- Sutton & Barto, *Reinforcement Learning: An Introduction* — temporal-difference learning.

## License

MIT.


---

## 📸 Project Snapshot

<p align="center">
  <a href="https://marbdalftah72-spec.github.io/portfolio/">
    <img src="https://capsule-render.vercel.app/api?type=waving&color=0:0f172a,50:1e3a8a,100:2563eb&height=180&section=header&text=Advanced%20ML%20Suite&fontSize=38&fontColor=ffffff&fontAlignY=38&desc=Python%20%7C%20Churn%20%7C%20Q-Learning%20%7C%20DQN&descAlignY=58&descSize=16" alt="Advanced ML Suite project cover" />
  </a>
</p>

<p align="center">
  <a href="https://github.com/marbdalftah72-spec/Advanced-Machine-Learning-Suite">
    <img src="https://github-readme-stats.vercel.app/api/pin/?username=marbdalftah72-spec&repo=Advanced-Machine-Learning-Suite&theme=tokyonight&hide_border=true" alt="Advanced ML Suite repository card" />
  </a>
</p>

<p align="center">
  <a href="https://marbdalftah72-spec.github.io/portfolio/">🌐 Portfolio</a> ·
  <a href="https://github.com/marbdalftah72-spec">🐙 GitHub Profile</a>
</p>
