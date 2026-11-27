# Matched-budget CEM experiment

The primary outcome is undiscounted return on MetaWorld MT1 door-open-v3 under the original reward. The simulator runs for up to 200 transitions and continues after success. Secondary outcomes are success at any point, success by step 150 across all tasks, and first-success time among successful tasks.

| ID | Budget allocation | Monitored tasks | Selection rule |
| --- | --- | --- | --- |
| A | One 30-round search | First ten training tasks | Last round's mean controller |
| B | One 30-round search | First ten validation tasks | Highest mean validation return across rounds |
| C | Three 10-round searches | Same ten validation tasks as B | Highest mean validation return across all restarts and rounds |

All nine runs use the same 13-parameter waypoint controller, 48 candidates per round, four tasks per candidate, ten elites and ten monitoring episodes per round. Each search starts from the HW3 initial distribution. B and A share their candidate histories for the same seed. In C the noise schedule restarts with each 10-round search, so C versus B measures the whole change in search schedule. Seeds are 5461, 5462 and 5463. The fixed HW3 reference is the anchor for A at seed 5461; do not count that duplicate as a fourth training seed.

Each run uses 1,152,000 candidate steps and 60,000 monitor steps. The nine training runs total 10,908,000 steps. Reference pretraining and evaluation steps are reported separately. Wall time refers to elapsed time per run on the Mac while jobs run concurrently and is not a standalone speed benchmark.

Each frozen policy was evaluated on all 50 validation tasks (constructor 1546). Ten of these tasks were used for checkpoint selection by B and C. The training constructor was 546. The main table includes the frozen HW3 reference and all nine checkpoints. B minus A and C minus B compare identical task IDs within each seed. Per-episode SD measures variation over door positions for a fixed policy. The across-seed table measures variation over the three training runs.

## Reproducing the validation results

Use Python 3.12 and install the package from the project root with `python -m pip install -e .`. The results package includes the finished runs. To rebuild the tables and figures from them, run `python scripts/summarize_yan_cem.py --validation-only`. To rerun training and validation from scratch in a separate copy, first move its archived `runs/yan_cem`, `reports/yan_cem/cem_freeze.json` and `reports/yan_cem/validation` into a backup directory, then run the following commands.

```sh
python scripts/run_yan_cem.py
python scripts/evaluate_yan_cem.py validation
python scripts/summarize_yan_cem.py --validation-only
```

The runner validates the first seed against the archived HW3 weights before starting the remaining seeds. Training can resume from the most recently committed whole round. The evaluator requires a new output directory for each split and verifies every policy manifest and the fixed HW3 weights. The stored task IDs and episode-level returns allow paired comparisons without rerunning the simulator.

## Final comparison with SAC

The final set contains 200 other starting positions for the same door-opening task (50 each from constructors 2546 through 2549). Each controller gets one episode of up to 200 steps at each position. Once Junhyung freezes the formal direct and residual SAC checkpoints, run the following from the project root to evaluate the frozen CEM checkpoints and include the final split in the tables and figures. The matching SAC evaluation command is in [Junhyung’s handoff](../../docs/junhyung-sac.md).

```sh
python scripts/evaluate_yan_cem.py test
python scripts/summarize_yan_cem.py
```
