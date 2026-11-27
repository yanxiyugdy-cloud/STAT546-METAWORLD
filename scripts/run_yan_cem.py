"""Run the three predeclared CEM variants on matched seeds and verify the HW3 anchor."""
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "yan_cem"
VARIANTS = ("original", "validation", "multistart")
SEEDS = (5461, 5462, 5463)

def train(job):
    variant, seed = job
    label = f"{variant}_{seed}"
    out = RUNS / label
    cmd = [sys.executable, "-m", "stat546_rl.train_cem", "--config",
           f"configs/cem_{variant}.json", "--seed", str(seed), "--output", str(out)]
    if (out / "checkpoint.json").exists():
        cmd.append("--resume")
    with (RUNS / "logs" / f"{label}.log").open("a") as log:
        subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                       env={**os.environ, "OPENBLAS_NUM_THREADS":"1", "OMP_NUM_THREADS":"1"}, check=True)
    summary = json.loads((out / "summary.json").read_text())
    if summary["status"] != "complete" or summary["total_steps"] != 1212000:
        raise ValueError(f"Unexpected final budget for {label}")
    print(f"Completed {label}", flush=True)

def main():
    (RUNS / "logs").mkdir(exist_ok=True, parents=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(train, [(v, SEEDS[0]) for v in VARIANTS]))
        with np.load(RUNS / "original_5461/policy/policy.npz") as replay, np.load(
            ROOT / "artifacts/baselines/hw3/waypoint/policy.npz") as frozen:
            np.testing.assert_array_equal(replay["theta"], frozen["theta"])
        print("HW3 seed 5461 reproduced exactly", flush=True)
        list(pool.map(train, [(v,s) for s in SEEDS[1:] for v in VARIANTS]))

if __name__ == "__main__":
    main()
