"""Freeze task identities without evaluating any held-out policy returns."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .envs import assert_disjoint, make_env, package_versions, task_id


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/evaluation.json")
    p.add_argument("--output", default="artifacts/protocol/task_splits.json")
    args = p.parse_args(argv)
    config = json.loads(Path(args.config).read_text())
    out = Path(args.output)
    if out.exists():
        raise FileExistsError(f"Protocol already exists: {out}")
    all_tasks, manifest = {}, {}
    for split in ("train", "validation", "test"):
        all_tasks[split], manifest[split] = [], []
        for seed in config["splits"][f"{split}_seeds"]:
            env, tasks = make_env(config["env"], seed)
            try:
                all_tasks[split].extend(tasks)
                manifest[split].append({"constructor_seed": seed,
                                        "task_ids": [task_id(t) for t in tasks]})
            finally:
                env.close()
        ids = [task_id(t) for t in all_tasks[split]]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate tasks in {split}")
    assert_disjoint(all_tasks)
    protocol = {"schema_version": 1, "env": config["env"], "splits": manifest,
                "versions": package_versions(), "held_out_rollouts_performed": 0}
    protocol["protocol_sha256"] = hashlib.sha256(json.dumps(
        {"env": protocol["env"], "splits": manifest}, sort_keys=True).encode()).hexdigest()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(protocol, indent=2) + "\n")
    print(json.dumps({"output": str(out), "task_counts": {s: len(t) for s, t in all_tasks.items()},
                      "disjoint": True, "held_out_rollouts_performed": 0}, indent=2))


if __name__ == "__main__":
    main()
