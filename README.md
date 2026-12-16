# Reinforcement learning for emergency department triage

Daniel Ndayegamiye · Tennessee Tech University · Graduate reinforcement learning project

Can a scheduling policy balance urgency and time spent waiting? I compared a Deep Q-Network (DQN) with two queue rules in a synthetic emergency department. This is a classroom simulation with no clinical validation. It must not be used for patient care.

## What the original experiment found

![Weighted waiting time and cumulative reward for three scheduling policies](results.svg)

The DQN recorded **50.9% lower weighted waiting time** than highest acuity first and **25.0% lower** than longest wait first. Yet longest wait first earned the highest cumulative reward. The reward and the evaluation measure ranked the same policies differently.

| Policy | Weighted wait ↓ | High-acuity threshold breach rate ↓ | Reward ↑ | Mean treated |
|---|---:|---:|---:|---:|
| DQN | 21,533 | 71% | −1,320 | 17.2 |
| Longest wait first | 28,701.17 | 83% | −1,210.71 | 17.3 |
| Highest acuity first | 43,862.35 | 83% | −1,538.70 | 16.5 |

Source: Daniel Ndayegamiye, *Reinforcement Learning for Dynamic Patient Prioritization in Emergency Department Triage*, course report, section 5 and Figure 2. [Reported values](report_results.csv) are transcribed from the report. The relative reduction is (43,862.35 − 21,533) / 43,862.35. Waiting time is weighted by simulated acuity. The breach rate concerns simulated level 1 and 2 cases exceeding the model’s thresholds. These are aggregate scores, not reductions in real patient waiting times.

## Run the revised experiment

Use Python 3.11 or 3.12 in a fresh virtual environment. Only NumPy is required for the baselines and tests.

```sh
python -m pip install numpy
python -m unittest -v
python triage.py
```

For optional training with Gymnasium and Stable-Baselines3, run the following commands. A short run checks the training loop. The default run trains for one million steps and writes dqn.zip and normalization.pkl in the working directory.

```sh
python -m pip install -r requirements.txt
python train.py --steps 2048
python train.py
```

## How the simulation works

- A single server handles an eight-hour shift with six arrivals per hour on average. The simulator uses aggregate parameters from the original Triagegeist-based project and generates new arrivals. No patient records are included.
- Each of 20 slots encodes urgency, elapsed wait and occupancy. The final observation field signals the end of the shift. A decision selects a slot. Invalid selections fall back to highest acuity and are counted.
- The reward penalizes delay and a sigmoid risk proxy among people still waiting. Weighted wait sums the delays of treated cases multiplied by acuity weights of 10, 7, 4, 2 and 1. Monitor the numbers treated, left, and excluded by queue overflow alongside this score. A low score can hide unserved cases.

## Reproducibility limits

This repository is a cleaned reimplementation based on my course scripts. The archived evaluator did not export the report’s weighted wait metric, and its evaluation path omitted observation normalization. No trained checkpoint is included. The revised code samples arrivals in advance, makes decisions when the server is free, tracks overflow and computes waiting metrics explicitly. It preserves normalization for DQN evaluation. The separate Optuna draft used incompatible environment arguments and is excluded.

The revised NumPy baselines averaged **4,665.642** weighted wait for highest acuity first and **5,893.685** for longest wait first across 100 shifts (seeds 123–222). Those scores use a different simulation and accounting method. Compare new DQN runs only with the revised baselines. The original report figures above have not been independently reproduced.
