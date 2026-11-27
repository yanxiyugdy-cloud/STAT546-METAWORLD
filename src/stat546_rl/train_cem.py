"""Reproducible waypoint CEM, with restart and held-out selection variants.

Checkpoints commit complete iterations. An interrupted, uncommitted iteration is
replayed on resume; its partial simulator work is not in the committed counters.
MetaWorld tasks fix the reset configuration, and this policy is deterministic.
Only the CEM generator draws randomness during training.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import io
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .artifacts import load_policy, save_policy
from .envs import assert_disjoint, make_env, rollout, task_id
from .policies import waypoint_policy


INITIAL_MEAN = np.r_[np.zeros(9), 0.10, 0.10, np.log(10.0), 0.0]
INITIAL_SIGMA = np.r_[np.full(9, 0.15), 0.05, 0.05, 1.0, 0.5]
EXTRA_VARIANCE = np.r_[np.full(9, 0.02**2), 0.01**2, 0.01**2, 0.1**2, 0.1**2]
COUNTERS = (
    "candidate_episodes", "candidate_steps", "training_monitor_episodes",
    "training_monitor_steps", "validation_episodes", "validation_steps",
)


@dataclass
class TaskRef:
    env: Any
    task: Any
    seed: int
    index: int
    identity: str


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, indent=2, allow_nan=False, default=_jsonable) + "\n"


def _atomic_text(path: Path, content: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def resolve_config(config: dict, seed: int | None = None) -> dict:
    """Validate and materialize defaults before fingerprinting a run."""
    config = copy.deepcopy(config)
    env = config["env"]
    if not isinstance(env.get("horizon"), int) or isinstance(env["horizon"], bool) or env["horizon"] <= 0:
        raise ValueError("env.horizon must be a positive integer")
    if env.get("terminate_on_success") is not False:
        raise ValueError("CEM comparisons require terminate_on_success=false")
    if env.get("name") != "door-open-v3":
        raise ValueError("The HW3 waypoint policy is designed for door-open-v3")
    splits = config["splits"]
    occupied = set()
    for split in ("train_seeds", "validation_seeds", "test_seeds"):
        values = splits.get(split, [])
        if not isinstance(values, list) or any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in values):
            raise ValueError(f"splits.{split} must be a list of nonnegative integer seeds")
        if len(set(values)) != len(values) or occupied.intersection(values):
            raise ValueError("Task constructor seeds must be distinct within and across splits")
        occupied.update(values)
    if not splits.get("train_seeds"):
        raise ValueError("At least one training task seed is required")
    training = config.setdefault("training", {})
    if seed is not None:
        training["seed"] = seed
    defaults = dict(seed=5461, restarts=1, iterations=30, population=48,
                    elites=10, episodes_per_candidate=4, monitor_episodes=10,
                    monitor_split="train", selection="last",
                    initial_mean=INITIAL_MEAN.tolist(),
                    initial_sigma=INITIAL_SIGMA.tolist(),
                    extra_variance=EXTRA_VARIANCE.tolist())
    for key, value in defaults.items():
        training.setdefault(key, value)
    for key in ("restarts", "iterations", "population", "elites", "episodes_per_candidate", "monitor_episodes"):
        value = training[key]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"training.{key} must be a positive integer")
    if isinstance(training["seed"], bool) or not isinstance(training["seed"], int) or training["seed"] < 0:
        raise ValueError("training.seed must be a nonnegative integer")
    if not 2 <= training["elites"] <= training["population"]:
        raise ValueError("Require 2 <= elites <= population")
    if training["selection"] not in ("last", "validation_best"):
        raise ValueError("selection must be last or validation_best")
    if training["monitor_split"] not in ("train", "validation"):
        raise ValueError("monitor_split must be train or validation")
    if training["selection"] == "validation_best" and training["monitor_split"] != "validation":
        raise ValueError("validation_best must use an independent validation split")
    if training["monitor_split"] == "validation" and not splits.get("validation_seeds"):
        raise ValueError("Validation monitoring needs validation task seeds")
    for key in ("initial_mean", "initial_sigma", "extra_variance"):
        value = np.asarray(training[key], dtype=float)
        if value.shape != (13,) or not np.isfinite(value).all():
            raise ValueError(f"training.{key} must contain 13 finite values")
        if key != "initial_mean" and np.any(value < 0):
            raise ValueError(f"training.{key} must be nonnegative")
        training[key] = value.tolist()
    # Reject NaN or values not representable in the reproducibility manifest.
    _json(config)
    return config


def _fingerprint(config: dict) -> str:
    return hashlib.sha256(_json(config).encode()).hexdigest()


def _make_pool(env_config: dict, seeds: list[int], opened: list) -> list[TaskRef]:
    pool = []
    for seed in seeds:
        env, tasks = make_env(env_config, seed, render=False)
        opened.append(env)
        pool.extend(TaskRef(env, task, seed, index, task_id(task)) for index, task in enumerate(tasks))
    if not pool:
        raise ValueError("An environment returned no tasks")
    return pool


def _manifest(pool: list[TaskRef]) -> list[dict]:
    return [dict(seed=item.seed, index=item.index, task_id=item.identity) for item in pool]


def _write_history(output: Path, history: list[dict]) -> None:
    if not history:
        return
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(history[0]))
    writer.writeheader()
    writer.writerows(history)
    _atomic_text(output / "history.csv", buffer.getvalue())


def _summary(state: dict, config: dict) -> dict:
    counts = state["counters"]
    training = config["training"]
    expected_episodes = training["restarts"] * training["iterations"] * training["population"] * training["episodes_per_candidate"]
    # Canonical, disjoint step categories consumed by downstream residual SAC.
    # This trainer does not collect HW3's random/normalization setup episodes.
    budget = dict(candidate_steps=counts["candidate_steps"],
                  monitoring_steps=counts["training_monitor_steps"] + counts["validation_steps"],
                  shared_setup_steps=0)
    return dict(
        status="complete" if state["completed_iterations"] == training["restarts"] * training["iterations"] else "paused",
        algorithm="cem", seed=training["seed"], selection=training["selection"],
        monitoring_split=training["monitor_split"], completed_iterations=state["completed_iterations"],
        counters=counts, total_episodes=sum(counts[key] for key in COUNTERS if key.endswith("episodes")),
        budget=budget, total_steps=sum(budget.values()),
        candidate_episode_budget=expected_episodes,
        candidate_step_budget_max=expected_episodes * config["env"]["horizon"],
        selected=state["selected"], elapsed_seconds=state["elapsed_seconds"],
        checkpoint_granularity="complete_iteration",
        accounting_note="Counters include committed iterations; interrupted partial iterations are replayed and their discarded work is not counted.",
        config_sha256=state["config_sha256"],
    )


def _commit(output: Path, state: dict, config: dict) -> None:
    # This single atomic file is authoritative; CSV and summary are derived views.
    _atomic_text(output / "checkpoint.json", _json(state))
    _write_history(output, state["history"])
    _atomic_text(output / "summary.json", _json(_summary(state, config)))


def run_training(config: dict, output: str | Path, *, seed: int | None = None,
                 resume: str | Path | bool | None = None,
                 max_new_iterations: int | None = None, verbose: bool = True) -> dict:
    """Run one training seed; ``max_new_iterations`` permits bounded checkpoint tests.

    Fresh runs refuse any existing output directory. Resume is permitted only
    from that directory's checkpoint with exactly the same resolved config.
    """
    config = resolve_config(config, seed)
    training = config["training"]
    output = Path(output).resolve()
    if max_new_iterations is not None and (isinstance(max_new_iterations, bool) or not isinstance(max_new_iterations, int) or max_new_iterations < 0):
        raise ValueError("max_new_iterations must be a nonnegative integer")
    expected = output / "checkpoint.json"
    if resume:
        checkpoint = expected if resume is True or str(resume) == "auto" else Path(resume).resolve()
        if checkpoint.is_dir():
            checkpoint = checkpoint / "checkpoint.json"
        if checkpoint != expected:
            raise ValueError("Resume checkpoint must belong to the specified output directory")
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
        if state.get("schema_version") != 1 or state.get("config_sha256") != _fingerprint(config):
            raise ValueError("Checkpoint schema/config does not match this run; do not change seeds or budgets on resume")
        saved_config = json.loads((output / "config.json").read_text(encoding="utf-8"))
        if _fingerprint(saved_config) != state["config_sha256"]:
            raise ValueError("Saved config no longer matches the checkpoint")
    else:
        output.mkdir(parents=True, exist_ok=False)
        _atomic_text(output / "config.json", _json(config))
        generator = np.random.default_rng(training["seed"])
        state = dict(schema_version=1, config_sha256=_fingerprint(config),
                     rng_state=generator.bit_generator.state, restart=0, iteration=0,
                     completed_iterations=0, mu=training["initial_mean"],
                     sigma=training["initial_sigma"], counters={key: 0 for key in COUNTERS},
                     history=[], selected=None, selected_theta=None,
                     elapsed_seconds=0.0, task_manifest=None)
    total_iterations = training["restarts"] * training["iterations"]
    if state["completed_iterations"] > total_iterations:
        raise ValueError("Checkpoint exceeds the configured iteration budget")
    if (output / "policy").exists():
        if state["completed_iterations"] != total_iterations:
            raise ValueError("An incomplete checkpoint cannot overwrite a saved final policy")
        load_policy(output / "policy")
        return _summary(state, config)

    generator = np.random.default_rng()
    generator.bit_generator.state = state["rng_state"]
    opened = []
    started = time.perf_counter()
    elapsed_before = state["elapsed_seconds"]
    completed_here = 0
    try:
        train_pool = _make_pool(config["env"], config["splits"]["train_seeds"], opened)
        if training["monitor_split"] == "validation":
            monitor_pool = _make_pool(config["env"], config["splits"]["validation_seeds"], opened)
            assert_disjoint({"train": [item.task for item in train_pool],
                             "validation": [item.task for item in monitor_pool]})
        else:
            monitor_pool = train_pool
        if training["episodes_per_candidate"] > len(train_pool) or training["monitor_episodes"] > len(monitor_pool):
            raise ValueError("Requested candidate/monitor task count exceeds available tasks")
        monitor_pool = monitor_pool[:training["monitor_episodes"]]
        manifest = {"train": _manifest(train_pool), "monitor": _manifest(monitor_pool)}
        if state["task_manifest"] is not None and state["task_manifest"] != manifest:
            raise ValueError("Task identities changed since checkpoint creation")
        state["task_manifest"] = manifest
        _commit(output, state, config)
        while state["completed_iterations"] < total_iterations:
            if max_new_iterations is not None and completed_here >= max_new_iterations:
                break
            if state["iteration"] == training["iterations"]:
                state["restart"] += 1
                state["iteration"] = 0
                state["mu"] = training["initial_mean"]
                state["sigma"] = training["initial_sigma"]
            local_iteration = state["iteration"]
            mu = np.asarray(state["mu"], dtype=float)
            sigma = np.asarray(state["sigma"], dtype=float)
            # Preserve HW3 draw order, ranking, population-variance estimate,
            # and the original extra-variance schedule exactly.
            indices = generator.choice(len(train_pool), training["episodes_per_candidate"], replace=False)
            candidates = mu + sigma * generator.standard_normal((training["population"], 13))
            scores = np.empty(training["population"])
            successes = np.empty(training["population"])
            for index, theta in enumerate(candidates):
                policy = waypoint_policy(theta)
                episodes = [rollout(train_pool[j].env, train_pool[j].task, policy,
                                    horizon=config["env"]["horizon"]) for j in indices]
                scores[index] = np.mean([episode.return_sum for episode in episodes])
                successes[index] = np.mean([episode.success_any for episode in episodes])
                state["counters"]["candidate_episodes"] += len(episodes)
                state["counters"]["candidate_steps"] += sum(episode.length for episode in episodes)
            if not np.isfinite(scores).all():
                raise ValueError("Non-finite rollout scores; last committed checkpoint remains resumable")
            elite = candidates[np.argsort(scores)[-training["elites"]:]]
            mu = elite.mean(axis=0)
            sigma = np.sqrt(elite.var(axis=0) + np.asarray(training["extra_variance"]) *
                            max(0.0, 1 - local_iteration / (0.75 * training["iterations"])))
            policy = waypoint_policy(mu)
            monitored = [rollout(item.env, item.task, policy, horizon=config["env"]["horizon"])
                         for item in monitor_pool]
            prefix = "validation" if training["monitor_split"] == "validation" else "training_monitor"
            state["counters"][prefix + "_episodes"] += len(monitored)
            state["counters"][prefix + "_steps"] += sum(episode.length for episode in monitored)
            monitor_return = float(np.mean([episode.return_sum for episode in monitored]))
            monitor_success = float(np.mean([episode.success_any for episode in monitored]))
            if not np.isfinite(monitor_return):
                raise ValueError("Non-finite monitoring returns")
            state["iteration"] += 1
            state["completed_iterations"] += 1
            selected_now = training["selection"] == "last" or state["selected"] is None or monitor_return > state["selected"]["mean_return"]
            if selected_now:
                state["selected_theta"] = mu.tolist()
                state["selected"] = dict(restart=state["restart"] + 1, iteration=state["iteration"],
                                         global_iteration=state["completed_iterations"],
                                         mean_return=monitor_return, success_rate=monitor_success,
                                         split=training["monitor_split"])
            state["mu"], state["sigma"] = mu.tolist(), sigma.tolist()
            state["rng_state"] = generator.bit_generator.state
            state["elapsed_seconds"] = elapsed_before + time.perf_counter() - started
            history = dict(restart=state["restart"] + 1, iteration=state["iteration"],
                           global_iteration=state["completed_iterations"],
                           pop_mean=float(scores.mean()), pop_success=float(successes.mean()),
                           elite_mean=float(np.sort(scores)[-training["elites"]:].mean()),
                           best=float(scores.max()), monitor_split=training["monitor_split"],
                           monitor_return=monitor_return, monitor_success=monitor_success,
                           mean_sigma=float(sigma.mean()), selected_now=selected_now,
                           candidate_task_ids=";".join(train_pool[j].identity for j in indices),
                           seconds=state["elapsed_seconds"], **state["counters"])
            state["history"].append(history)
            _commit(output, state, config)
            completed_here += 1
            if verbose:
                print(f"restart {history['restart']}/{training['restarts']} iteration {history['iteration']}/{training['iterations']} "
                      f"candidate_steps={history['candidate_steps']} "
                      f"{training['monitor_split']}_return={monitor_return:.3f} success={monitor_success:.3f}", flush=True)
        summary = _summary(state, config)
        if summary["status"] == "complete":
            metadata = dict(env=config["env"], splits=config["splits"],
                            training=training, task_manifest=manifest, **summary)
            save_policy(output / "policy", "waypoint", {"theta": np.asarray(state["selected_theta"])}, metadata)
            loaded, loaded_metadata = load_policy(output / "policy")
            if not callable(loaded) or loaded_metadata.get("kind") != "waypoint":
                raise ValueError("Saved policy failed its load check")
        return summary
    finally:
        for env in opened:
            env.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume", nargs="?", const="auto", help="Resume this output directory, optionally naming its checkpoint")
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    summary = run_training(config, args.output, seed=args.seed, resume=args.resume)
    print(_json(summary))


if __name__ == "__main__":
    main()
