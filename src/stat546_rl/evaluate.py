"""Evaluate frozen policies on paired tasks; default to validation, never test."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from .artifacts import load_policy
from .envs import make_env, rollout, task_id


def wilson_interval(successes: int, n: int) -> tuple[float, float]:
    if n < 1 or not 0 <= successes <= n:
        raise ValueError("Expected 0 <= successes <= n and n > 0")
    z = 1.959963984540054
    p = successes / n
    d = 1 + z * z / n
    center = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, center - half), min(1.0, center + half)


def summarize(rows: list[dict]) -> dict:
    rewards = np.asarray([r["return_sum"] for r in rows], dtype=float)
    n = len(rows)
    successes = sum(bool(r["success_any"]) for r in rows)
    first = [r["first_success"] for r in rows if r["success_any"]]
    return {
        "episodes": n, "mean_return": float(rewards.mean()),
        "episode_sd": float(rewards.std(ddof=1)) if n > 1 else None,
        "episode_se": float(rewards.std(ddof=1) / np.sqrt(n)) if n > 1 else None,
        "successes": successes, "success_rate": successes / n,
        "success_wilson_95": wilson_interval(successes, n),
        "median_first_success_conditional_on_success": float(np.median(first)) if first else None,
        "success_by_100": sum(bool(r["success_any"]) and r["first_success"] <= 100 for r in rows) / n,
        "success_by_150": sum(bool(r["success_any"]) and r["first_success"] <= 150 for r in rows) / n,
        "evaluation_steps": sum(r["length"] for r in rows),
    }


def paired_comparison(rows: list[dict], first: str, second: str) -> dict:
    a = {r["task_id"]: r for r in rows if r["policy"] == first}
    b = {r["task_id"]: r for r in rows if r["policy"] == second}
    if not a or a.keys() != b.keys():
        raise ValueError("Paired comparisons require identical nonempty task sets")
    diffs = np.array([b[k]["return_sum"] - a[k]["return_sum"] for k in sorted(a)])
    return {"contrast": f"{second} minus {first}", "n_tasks": len(diffs),
            "mean_return_difference": float(diffs.mean()),
            "paired_se": float(diffs.std(ddof=1) / np.sqrt(len(diffs))) if len(diffs) > 1 else None}


def load_evaluation_policy(path: Path, device: str = "cpu"):
    if (path / "model.zip").is_file():
        from .train_sac import load_sac_policy
        policy, metadata = load_sac_policy(path, device=device)
        if metadata.get("mode") == "residual":
            # Older portable SAC artifacts recorded only incremental SAC tasks.
            # Recover the frozen base's provenance from its verified artifact.
            _, base_metadata = load_policy(path / "base_policy")
            metadata = {**metadata, "base_policy_metadata": base_metadata}
        return policy, metadata
    return load_policy(path)


def _task_ids(value, field: str) -> set[str]:
    if not isinstance(value, list):
        raise ValueError(f"{field} must be a list of task identities")
    identities = set()
    for item in value:
        identity = item.get("task_id") if isinstance(item, dict) else item
        if not isinstance(identity, str) or not identity:
            raise ValueError(f"{field} contains an invalid task identity")
        identities.add(identity)
    return identities


def policy_task_usage(metadata: dict) -> dict[str, set[str]]:
    """Read actual task provenance, including any pretrained residual base.

    Constructor seed declarations alone are not evidence of the tasks used by
    a checkpoint. Monitoring tasks are held out from final test evaluation;
    they remain eligible for validation evaluation and checkpoint selection.
    """
    train, validation, previously_seen = set(), set(), set()
    for field, target in (("train_task_ids", train), ("base_train_task_ids", train),
                          ("validation_task_ids", validation),
                          ("base_validation_task_ids", validation),
                          ("previously_seen_task_ids", previously_seen),
                          ("legacy_evaluation_task_ids", previously_seen)):
        if field in metadata:
            target.update(_task_ids(metadata[field], field))
    manifest = metadata.get("task_manifest", {})
    if not isinstance(manifest, dict):
        raise ValueError("task_manifest must be a mapping")
    for field, target in (("train", train), ("validation", validation), ("monitor", validation)):
        if field in manifest:
            target.update(_task_ids(manifest[field], f"task_manifest.{field}"))
    if not train:
        raise ValueError("Checkpoint lacks verifiable training task identities")
    base = metadata.get("base_policy_metadata")
    if base is not None:
        if not isinstance(base, dict):
            raise ValueError("base_policy_metadata must be a mapping")
        inherited = policy_task_usage(base)
        train.update(inherited["train"])
        validation.update(inherited["validation"])
        previously_seen.update(inherited["previously_seen"])
    return {"train": train, "validation": validation, "previously_seen": previously_seen}


def _validate_environment(metadata: dict, env_config: dict) -> None:
    recorded = metadata.get("env")
    if not isinstance(recorded, dict):
        raise ValueError("Checkpoint lacks its environment protocol")
    for field in ("id", "name", "horizon", "terminate_on_success"):
        if field not in recorded or field not in env_config or recorded[field] != env_config[field]:
            raise ValueError(f"Checkpoint environment mismatch for {field}: "
                             f"{recorded.get(field)!r} vs {env_config.get(field)!r}")
    if metadata.get("base_policy_metadata") is not None:
        _validate_environment(metadata["base_policy_metadata"], env_config)


def validate_policy_protocol(metadata: dict, env_config: dict,
                             evaluation_task_ids: list[str], split: str) -> dict:
    """Reject leakage or incomparable protocols before any policy rollout."""
    if split not in ("validation", "test"):
        raise ValueError("Expected validation or test split")
    _validate_environment(metadata, env_config)
    used = policy_task_usage(metadata)
    current = _task_ids(evaluation_task_ids, "evaluation_task_ids")
    if not current:
        raise ValueError("Evaluation tasks must not be empty")
    forbidden = {"train": used["train"]}
    if split == "test":
        forbidden.update(validation=used["validation"], previously_seen=used["previously_seen"])
    for category, identities in forbidden.items():
        overlap = current.intersection(identities)
        if overlap:
            raise ValueError(f"{split} task leakage from checkpoint {category}: {sorted(overlap)[:3]}")
    return {"environment_matches": True, "task_isolation_passed": True,
            "training_task_count": len(used["train"]),
            "monitoring_or_validation_task_count": len(used["validation"]),
            "previously_seen_task_count": len(used["previously_seen"])}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/evaluation.json")
    p.add_argument("--policy", action="append", default=[], metavar="LABEL=PATH")
    p.add_argument("--random", action="store_true")
    p.add_argument("--split", choices=["validation", "test"], default="validation")
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cpu")
    args = p.parse_args(argv)
    config = json.loads(Path(args.config).read_text())
    seeds = config["splits"][f"{args.split}_seeds"]
    if not seeds:
        raise ValueError("The selected evaluation split must contain constructor seeds")
    for split_name in ("train", "validation", "test"):
        values = config["splits"][f"{split_name}_seeds"]
        if not isinstance(values, list) or any(isinstance(seed, bool) or not isinstance(seed, int)
                                              or seed < 0 for seed in values):
            raise ValueError("Constructor seeds must be lists of nonnegative integers")
        if len(values) != len(set(values)):
            raise ValueError("Constructor seeds must be unique within each split")
    train = set(config["splits"]["train_seeds"])
    val = set(config["splits"]["validation_seeds"])
    test = set(config["splits"]["test_seeds"])
    if train & val or train & test or val & test:
        raise ValueError("Constructor seeds must be disjoint across splits")
    policies, metadata = {}, {}
    for spec in args.policy:
        label, sep, path = spec.partition("=")
        if not sep or not label or label in policies or label == "Random":
            raise ValueError("Each policy must have a unique LABEL=PATH (Random is reserved)")
        policies[label], metadata[label] = load_evaluation_policy(Path(path), args.device)
    if args.random:
        policies["Random"] = None
    if not policies:
        raise ValueError("Provide --policy LABEL=PATH and/or --random")
    out = Path(args.output)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite evaluation: {out}")
    # Validate every requested block first. A bad later block must not cause
    # earlier held-out returns to be observed before the request is rejected.
    expected_ids, seen = [], set()
    for seed in seeds:
        env, tasks = make_env(config["env"], seed)
        try:
            ids = [task_id(task) for task in tasks]
        finally:
            env.close()
        if not ids or len(set(ids)) != len(ids) or seen.intersection(ids):
            raise ValueError("Evaluation tasks must be nonempty and unique across constructor seeds")
        seen.update(ids)
        expected_ids.append(ids)
    all_ids = [identity for block_ids in expected_ids for identity in block_ids]
    protocol_checks = {label: validate_policy_protocol(meta, config["env"], all_ids, args.split)
                       for label, meta in metadata.items()}
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    rows = []
    for block, seed in enumerate(seeds):
        env, tasks = make_env(config["env"], seed)
        try:
            ids = [task_id(task) for task in tasks]
            if ids != expected_ids[block]:
                raise ValueError("Evaluation task identities changed after protocol preflight")
            for label, policy in policies.items():
                env.action_space.seed(config["evaluation"]["random_action_seed"] + block)
                actual = policy if policy is not None else lambda obs: env.action_space.sample()
                for task, ident in zip(tasks, ids):
                    episode = rollout(env, task, actual, horizon=config["env"]["horizon"])
                    rows.append({"policy": label, "constructor_seed": seed, "task_id": ident,
                                 "return_sum": episode.return_sum, "success_any": episode.success_any,
                                 "first_success": episode.first_success, "length": episode.length})
        finally:
            env.close()
    with (out / "episodes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    labels = list(policies)
    summaries = {label: summarize([r for r in rows if r["policy"] == label]) for label in labels}
    result = {"split": args.split, "policies": summaries,
              "paired_comparisons": [paired_comparison(rows, labels[0], label) for label in labels[1:]],
              "policy_metadata": metadata,
              "protocol_checks": protocol_checks,
              "uncertainty_scope": "Episode uncertainty conditional on each fixed checkpoint; not training-seed uncertainty."}
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"split": args.split, "policies": summaries}, indent=2))


if __name__ == "__main__":
    main()
