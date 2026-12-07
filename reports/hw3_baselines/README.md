# HW3 and project baseline results

The frozen HW3 waypoint controller opened the door on all 50 positions in both evaluations. The linear controller opened 40 doors on the original homework positions and 43 on the project validation positions. Each policy tried the same positions within each evaluation. Every episode ran for 200 steps, including steps after first success.

| Evaluation | Position seed | Random successes | Linear successes | Waypoint successes | Episode records |
| --- | ---: | ---: | ---: | ---: | --- |
| HW3 Q4(d) | 2026 | 0/50 | 40/50 | 50/50 | [Homework CSV](hw3_2026_episodes.csv) |
| Project validation | 1546 | 0/50 | 43/50 | 50/50 | [Project CSV](project_1546_episodes.csv) |

The homework CSV indexes positions 0–49 in constructor order. The project CSV identifies each position by its task hash. Both files give total reward, whether the door opened, and the first successful step. A blank opening step denotes a failed attempt. The homework replay reproduced all 150 logged returns, success flags and first-opening steps exactly. [Homework reproduction report](hw3_2026_reproduction.json) · [Project summary](../baseline_validation.json)

To reproduce the project baseline comparison after installing the project, run the following command from the repository root. The evaluator loads both frozen policies, uses the configured random action seed and writes the results to a new directory.

```sh
python -m stat546_rl.evaluate --config configs/evaluation.json --split validation \
  --policy 'HW3 Waypoint=artifacts/baselines/hw3/waypoint' \
  --policy 'HW3 Linear=artifacts/baselines/hw3/linear' \
  --random --output runs/hw3_validation_replay
```

The linear policy archive contains its 160 coefficients and its observation normalization statistics. Each frozen policy has a checksum manifest. [Linear controller](../../artifacts/baselines/hw3/linear) · [Waypoint controller](../../artifacts/baselines/hw3/waypoint) · [Project task identities](../../artifacts/protocol/task_splits.json)
