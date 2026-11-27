# Junhyung's SAC experiments

Compare two ways to control the same arm. **Direct SAC** learns the four movement and grip commands from the simulator state. **Residual SAC** starts with Yan’s frozen HW3 waypoint policy and learns a correction to each command. The action applied to the arm is `clip(base_action + 0.25 * correction, -1, 1)`. Both use the original reward and continue to step 200 after success. [SAC trainer](../src/stat546_rl/train_sac.py) · [Frozen base policy](../artifacts/baselines/hw3/waypoint)

## 1. Set up and check both modes

Run the commands from the repository root in a Linux or WSL shell with Python 3.12. For a CUDA system, use a build of PyTorch 2.8.0 compatible with the driver. The following setup uses the CUDA 12.8 wheel. On a CPU-only machine, skip the CUDA wheel line for the two short checks.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[sac]'
python -m stat546_rl.doctor --output runs/preflight_sac.json
python -m stat546_rl.train_sac --config configs/sac_smoke.json --mode direct --seed 17 --output runs/check_direct_17
python -m stat546_rl.train_sac --config configs/sac_smoke.json --mode residual --baseline artifacts/baselines/hw3/waypoint --seed 17 --output runs/check_residual_17
```

Each CPU check trains for 256 steps. In each run’s `training_checks.json`, look for a positive update count, `actor_parameters_changed: true`, and `save_load_actions_identical: true`. Use these checks to confirm installation. For the GPU pilot, check that the preflight file reports both `cuda_available` and `cuda_matmul_pass` as true.

## 2. Run a matched pilot pair

Use seed 1001 for **both** modes on the 4060. The GPU profile uses 100,000 new training steps per policy and monitors ten validation positions every 20,000 steps. The deployable checkpoint is the final model after the last gradient update. Use a fresh output directory for each run. The trainer saves the replay buffer but has no resume command. [4060 profile](../configs/sac_pilot_4060.json) · [Shared GPU profile](../configs/sac_pilot_shared.json)

```bash
python -m stat546_rl.train_sac --config configs/sac_pilot_4060.json --mode direct --seed 1001 --output runs/sac_direct_1001
python -m stat546_rl.train_sac --config configs/sac_pilot_4060.json --mode residual --baseline artifacts/baselines/hw3/waypoint --seed 1001 --output runs/sac_residual_1001
```

For a second matched pair on the shared 3090, use `configs/sac_pilot_shared.json` for both commands, change both seeds to 1002, and use output directories ending in `_1002`. Keep the environment, reward, horizon, and fixed base identical. If you extend the pilot, record the next budget and seeds before training both modes.

## 3. Evaluate and hand off

Evaluate the pair and the HW3 reference on the same 50 validation positions. Use the final checkpoint directories with their manifests intact.

```bash
python -m stat546_rl.evaluate --config configs/evaluation.json --split validation \
  --policy HW3=artifacts/baselines/hw3/waypoint \
  --policy Direct=runs/sac_direct_1001/checkpoints/final \
  --policy Residual=runs/sac_residual_1001/checkpoints/final \
  --output runs/sac_validation_1001
```

| Give Yan | Where to get it |
| --- | --- |
| Frozen models and settings for each seed | The complete `checkpoints/final/` directories, including the residual model’s `base_policy/`, plus the run’s `training_checks.json` |
| Learning curves | Plot `mean_return` and `success_rate` in each run’s `validation.csv` against `train_incremental_steps`. At the final step, use the `final_after_update` row. |
| Paired performance and cost | Supply the evaluator’s `episodes.csv` and `summary.json` plus each model’s `metadata.json`. Report incremental SAC steps, validation steps, and inherited base cost separately. The residual policy inherits 1,224,000 steps from HW3. |
| One rollout for the presentation | Record the frozen policies on the first validation position (constructor 1546, index 0) from camera `corner4`. Use the same start, camera, and 200-step limit for both clips. Label the policy and first-success step or “no success by 200.” [Baseline frames for this exact position](../reports/yan_cem/opening_rollout.png) |

**Joint final evaluation.** Agree with Yan on the final budget, seed list and checkpoint identities using the validation data. Once both sets of policies are frozen, repeat the evaluation command above for each pair with `--split test` and a fresh directory such as `runs/sac_test_1001`. Yan runs the [CEM test command](../reports/yan_cem/protocol.md) on the same 200 positions. Join results by `task_id`, compare HW3 rows across machines, then report return, success rate, success by step 150, and median first-success step among successes. Keep episode variation and variation across training seeds separate. [Shared task IDs](../artifacts/protocol/task_splits.json)
