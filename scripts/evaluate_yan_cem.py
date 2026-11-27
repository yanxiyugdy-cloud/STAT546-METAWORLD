"""Freeze the nine CEM policies, verify the HW3 anchor and evaluate paired tasks."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from stat546_rl.artifacts import sha256_file, verify_manifest
from stat546_rl.evaluate import main as evaluate
from run_yan_cem import ROOT, RUNS, SEEDS, VARIANTS

LETTERS = dict(original="A", validation="B", multistart="C")
REPORT = ROOT / "reports/yan_cem"
BASE = ROOT / "artifacts/baselines/hw3/waypoint"
CONFIG = ROOT / "configs/evaluation.json"
PROTOCOL = ROOT / "artifacts/protocol/task_splits.json"

def checkpoints():
    return {"HW3": BASE, **{
        f"{LETTERS[v]}-{s}": RUNS / f"{v}_{s}" / "policy"
        for v in VARIANTS for s in SEEDS}}

def hashes_before_evaluation():
    policies = checkpoints()
    for directory in policies.values():
        verify_manifest(directory)
    for seed in SEEDS:
        histories = [pd.read_csv(RUNS / f"{v}_{seed}" / "history.csv") for v in VARIANTS]
        for v, history in zip(VARIANTS, histories):
            summary = json.loads((RUNS / f"{v}_{seed}" / "summary.json").read_text())
            assert summary["status"] == "complete" and len(history) == 30
            assert summary["budget"] == dict(candidate_steps=1152000, monitoring_steps=60000, shared_setup_steps=0)
            assert summary["total_steps"] == 1212000
        fields = ["pop_mean", "elite_mean", "candidate_task_ids", "mean_sigma"]
        pd.testing.assert_frame_equal(histories[0][fields], histories[1][fields], check_exact=True)
    with np.load(BASE / "policy.npz") as base, np.load(policies["A-5461"] / "policy.npz") as trained:
        np.testing.assert_array_equal(base["theta"], trained["theta"])
    return dict(config_sha256=sha256_file(CONFIG), protocol_sha256=sha256_file(PROTOCOL),
                policies={k:dict(directory=str(v.relative_to(ROOT)), manifest_sha256=sha256_file(v/"manifest.json"))
                          for k,v in policies.items()})

def run(split):
    batch = hashes_before_evaluation()
    freeze = REPORT / "cem_freeze.json"
    if freeze.exists():
        if json.loads(freeze.read_text())["inputs"] != batch:
            raise RuntimeError("A frozen checkpoint or evaluation protocol has changed.")
    else:
        if split != "validation":
            raise RuntimeError("Validate and freeze all policies before the test.")
        with freeze.open("x") as f:
            json.dump({"frozen_utc":datetime.now(timezone.utc).isoformat(),
                       "scope":"Frozen HW3 waypoint plus every A/B/C checkpoint. No seed selection.",
                       "inputs":batch},f,indent=2)
    if split == "test" and not (REPORT/"validation/episodes.csv").is_file():
        raise RuntimeError("The full validation comparison has not finished.")
    destination = REPORT / split
    args = ["--config", str(CONFIG), "--split", split, "--output", str(destination)]
    for label, path in checkpoints().items():
        args.extend(["--policy", f"{label}={path}"])
    evaluate(args)
    df = pd.read_csv(destination / "episodes.csv")
    expected = {t for b in json.loads(PROTOCOL.read_text())["splits"][split] for t in b["task_ids"]}
    assert len(expected) == (50 if split=="validation" else 200)
    assert set(df.policy) == set(checkpoints()) and df.length.eq(200).all()
    for _,group in df.groupby("policy"):
        assert len(group) == len(expected) and set(group.task_id) == expected
    anchor = df[df.policy=="HW3"].drop(columns="policy").reset_index(drop=True)
    replay = df[df.policy=="A-5461"].drop(columns="policy").reset_index(drop=True)
    pd.testing.assert_frame_equal(anchor,replay,check_exact=True)

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split",choices=["validation","test"])
    run(parser.parse_args().split)
