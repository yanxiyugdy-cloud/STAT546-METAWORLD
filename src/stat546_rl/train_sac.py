"""Direct and residual SAC with isolated task pools and portable checkpoints.

Only a configuration's explicit step budget is run. Checkpoints include the
replay buffer, but do not claim exact simulator/RNG-state resumption.
"""
from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import time

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor

from .artifacts import load_policy, verify_manifest, write_manifest
from .envs import assert_disjoint, make_env, package_versions, rollout, task_id


def _json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def compose_residual(base_action, residual_action, rho):
    """Return the actual bounded action and fraction of coordinates clipped."""
    base = np.asarray(base_action, dtype=np.float32)
    residual = np.asarray(residual_action, dtype=np.float32)
    if base.shape != residual.shape or not np.isfinite(base).all() or not np.isfinite(residual).all():
        raise ValueError("Base and residual actions must be finite and have equal shapes")
    if not np.isfinite(rho) or rho < 0:
        raise ValueError("rho must be finite and nonnegative")
    proposed = base + float(rho) * residual
    if not np.isfinite(proposed).all():
        raise FloatingPointError("Nonfinite composed action")
    rate = float(np.mean((proposed < -1.0) | (proposed > 1.0)))
    return np.clip(proposed, -1.0, 1.0).astype(np.float32), rate


def _policy(model, mode, rho, base_policy=None):
    def act(obs):
        if not np.isfinite(obs).all():
            raise FloatingPointError("Nonfinite policy observation")
        action, _ = model.predict(obs, deterministic=True)
        if mode == "residual":
            action, _ = compose_residual(base_policy(obs), action, rho)
        else:
            action = np.asarray(action, dtype=np.float32)
        if not np.isfinite(action).all():
            raise FloatingPointError("Nonfinite policy action")
        return action
    return act


def load_sac_policy(directory, device="cpu"):
    """Load a frozen policy returning environment actions, including its base.

    The directory may be a completed run or a portable checkpoint. Files are
    trusted locally produced SB3 artifacts; integrity is checked before load.
    """
    directory = Path(directory)
    verify_manifest(directory)
    metadata = json.loads((directory / "metadata.json").read_text())
    if metadata.get("kind") != "sac" or metadata.get("mode") not in ("direct", "residual"):
        raise ValueError("Not a supported SAC artifact")
    base = None
    if metadata["mode"] == "residual":
        base, _ = load_policy(directory / "base_policy")
    model = SAC.load(directory / "model.zip", device=device)
    return _policy(model, metadata["mode"], metadata["rho"], base), metadata


class TaskSamplingEnv(gym.Env):
    """Uniformly select a train-only constructor/task pair on every reset."""
    metadata = {"render_modes": []}

    def __init__(self, pools, seed):
        super().__init__()
        self.pools = pools
        self.entries = [(env, task, int(task_seed))
                        for env, tasks, task_seed in pools for task in tasks]
        if not self.entries:
            raise ValueError("Empty training task pool")
        self.observation_space = pools[0][0].observation_space
        self.action_space = pools[0][0].action_space
        self.rng = np.random.default_rng(seed)
        self.current = None
        self.task_counts = np.zeros(len(self.entries), dtype=np.int64)
        self.current_index = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.action_space.seed(seed + 1)
        self.current_index = int(self.rng.integers(len(self.entries)))
        self.current, task, task_seed = self.entries[self.current_index]
        self.task_counts[self.current_index] += 1
        self.current.unwrapped.set_task(task)
        obs, info = self.current.reset()
        return obs, {**info, "task_pool_index": self.current_index, "task_seed": task_seed}

    def step(self, action):
        if self.current is None:
            raise RuntimeError("reset() is required before step()")
        return self.current.step(action)

    def close(self):
        for env, _, _ in self.pools:
            env.close()


class ActionCompositionEnv(gym.Wrapper):
    """Keep SAC actions as residuals in replay; compose only at env.step()."""
    def __init__(self, env, base_policy=None, rho=0.0):
        super().__init__(env)
        self.base_policy = base_policy
        self.rho = rho
        self.last_obs = None
        self.total_coordinates = 0
        self.total_clipped_coordinates = 0
        self.success_any = False
        self.episode_steps = 0
        self.episode_clip_sum = 0.0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        if not np.isfinite(obs).all():
            raise FloatingPointError("Nonfinite reset observation")
        self.last_obs = np.array(obs, copy=True)
        self.success_any = False
        self.episode_steps = 0
        self.episode_clip_sum = 0.0
        return obs, info

    def step(self, action):
        if self.last_obs is None:
            raise RuntimeError("reset() is required before step()")
        action = np.asarray(action, dtype=np.float32)
        if action.shape != self.action_space.shape or not np.isfinite(action).all():
            raise ValueError("Nonfinite or incorrectly shaped SAC action")
        if self.base_policy is None:
            actual, rate = compose_residual(np.zeros_like(action), action, 1.0)
        else:
            actual, rate = compose_residual(self.base_policy(self.last_obs), action, self.rho)
        obs, reward, terminated, truncated, info = self.env.step(actual)
        if not np.isfinite(obs).all() or not np.isfinite(reward):
            raise FloatingPointError("Nonfinite simulator observation or reward")
        self.last_obs = np.array(obs, copy=True)
        self.total_coordinates += action.size
        self.total_clipped_coordinates += int(round(rate * action.size))
        self.episode_steps += 1
        self.episode_clip_sum += rate
        self.success_any |= bool(info.get("success", 0))
        info = {**info, "action_clipping_rate": rate, "success_any": self.success_any,
                "episode_clipping_rate": self.episode_clip_sum / self.episode_steps}
        # Preserve termination and truncation separately; SB3's timeout-aware
        # replay buffer then bootstraps at TimeLimit but not at real failure.
        return obs, reward, terminated, truncated, info

    @property
    def clipping_rate(self):
        return self.total_clipped_coordinates / max(1, self.total_coordinates)


def _base_cost(metadata):
    budget = metadata.get("budget", {})
    shared = budget.get("shared_setup_steps", budget.get("shared_random_steps", 0)
                        + budget.get("linear_normalization_steps", 0))
    monitor = budget.get("monitoring_steps", budget.get("monitor_steps", 0))
    return int(budget.get("candidate_steps", 0) + monitor + shared)


def _metadata_task_ids(metadata, split):
    direct = metadata.get(f"{split}_task_ids", [])
    manifest = metadata.get("task_manifest", {}).get(split, [])
    return sorted(set(direct) | {item["task_id"] for item in manifest})


def _check_config(config):
    if config["env"].get("terminate_on_success", False):
        raise ValueError("Protocol requires terminate_on_success=False")
    splits = config["splits"]
    seen = set()
    for key in ("train_seeds", "validation_seeds", "test_seeds"):
        seeds = [int(x) for x in splits.get(key, [])]
        if key != "test_seeds" and not seeds:
            raise ValueError(f"{key} cannot be empty")
        if len(set(seeds)) != len(seeds) or seen.intersection(seeds):
            raise ValueError("Train, validation and test constructor seeds must be distinct")
        seen.update(seeds)
    training = config["training"]
    for key in ("total_timesteps", "eval_freq", "eval_episodes", "batch_size", "buffer_size"):
        if int(training[key]) < 1:
            raise ValueError(f"{key} must be positive")
    if training["total_timesteps"] <= training["learning_starts"]:
        raise ValueError("Budget must exceed learning_starts so SAC actually updates")
    if training["mode"] not in ("direct", "residual"):
        raise ValueError("mode must be direct or residual")
    if not np.isfinite(training.get("rho", 0.25)) or training.get("rho", 0.25) < 0:
        raise ValueError("rho must be finite and nonnegative")
    if str(training.get("device", "cpu")).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was explicitly requested but is unavailable. Use the CPU smoke config or a CUDA host.")


class ValidationCallback(BaseCallback):
    """Evaluate fixed validation tasks and save after transitions enter replay."""
    def __init__(self, output, config, entries, action_env, base, base_metadata,
                 train_task_ids, validation_task_ids):
        super().__init__()
        self.output, self.config, self.entries = output, config, entries
        self.action_env, self.base, self.base_metadata = action_env, base, base_metadata
        self.train_task_ids, self.validation_task_ids = train_task_ids, validation_task_ids
        self.last_eval = 0
        self.validation_steps = 0
        self.validation_rounds = 0
        self.started = time.monotonic()
        self.mode = config["training"]["mode"]
        self.rho = float(config["training"].get("rho", 0.0)) if base else 0.0
        self.rows = []

    def _on_step(self):
        # Checking observations/rewards/actions belongs to the env wrapper.
        return True

    def _check_parameters(self):
        if not all(torch.isfinite(p).all().item() for p in self.model.policy.parameters()):
            raise FloatingPointError("SAC parameters contain NaN/Inf")
        if self.model.log_ent_coef is not None and not torch.isfinite(self.model.log_ent_coef).all():
            raise FloatingPointError("SAC entropy coefficient contains NaN/Inf")

    def _on_rollout_end(self):
        if self.num_timesteps - self.last_eval >= self.config["training"]["eval_freq"]:
            self.evaluate()
            self.save(self.output / "checkpoints" / f"step_{self.num_timesteps:09d}")

    def evaluate(self, stage="periodic"):
        self._check_parameters()
        policy = _policy(self.model, self.mode, self.rho, self.base)
        results = [rollout(env, task, policy, horizon=self.config["env"]["horizon"])
                   for env, task, _ in self.entries]
        self.validation_steps += sum(r.length for r in results)
        self.validation_rounds += 1
        rewards = np.asarray([r.return_sum for r in results])
        first = [r.first_success for r in results if r.first_success is not None]
        row = dict(train_incremental_steps=int(self.num_timesteps),
                   stage=stage,
                   validation_round=self.validation_rounds, episodes=len(results),
                   mean_return=float(rewards.mean()),
                   sd_return=float(rewards.std(ddof=1)) if len(results) > 1 else 0.0,
                   success_rate=float(np.mean([r.success_any for r in results])),
                   mean_length=float(np.mean([r.length for r in results])),
                   median_first_success=float(np.median(first)) if first else "",
                   train_clipping_rate=float(self.action_env.clipping_rate),
                   sac_updates=int(self.model._n_updates),
                   elapsed_seconds=float(time.monotonic() - self.started))
        self.rows.append(row)
        with (self.output / "validation.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row)); writer.writeheader(); writer.writerows(self.rows)
        self.last_eval = self.num_timesteps
        self.model.logger.record("validation/mean_return", row["mean_return"])
        self.model.logger.record("validation/success_rate", row["success_rate"])
        self.model.logger.record("rollout/action_clipping_rate", row["train_clipping_rate"])
        self.model.logger.dump(step=self.num_timesteps)
        print(json.dumps({"event": "validation", **row}), flush=True)

    def metadata(self):
        base_steps = _base_cost(self.base_metadata) if self.base is not None else 0
        steps = int(self.model.num_timesteps)
        base_train = _metadata_task_ids(self.base_metadata, "train")
        base_validation = _metadata_task_ids(self.base_metadata, "validation")
        return {
            "schema_version": 1, "kind": "sac", "mode": self.mode, "rho": self.rho,
            "env": self.config["env"], "seed": self.config["training"]["seed"],
            "selection": "last checkpoint; validation does not select parameters",
            "predict_deterministic": True,
            "base_policy_path": "base_policy" if self.base is not None else None,
            "base_budget": self.base_metadata.get("budget", {}),
            "budget": {"base_pretraining_steps": base_steps,
                       "train_incremental_steps": steps,
                       "train_total_including_base_steps": steps + base_steps,
                       "validation_steps": self.validation_steps,
                       "total_including_validation_steps": steps + base_steps + self.validation_steps},
            "train_incremental_steps": steps, "total_training_steps_including_base": steps + base_steps,
            "train_task_ids": sorted(set(self.train_task_ids) | set(base_train)),
            "validation_task_ids": sorted(set(self.validation_task_ids) | set(base_validation)),
            "sac_train_task_ids": self.train_task_ids,
            "sac_validation_task_ids": self.validation_task_ids,
            "base_train_task_ids": base_train, "base_validation_task_ids": base_validation,
            "previously_seen_task_ids": sorted(set(self.base_metadata.get("previously_seen_task_ids", []))
                | set(self.base_metadata.get("legacy_evaluation_task_ids", []))),
            "splits": self.config["splits"], "sac_updates": int(self.model._n_updates),
            "action_clipping_rate": self.action_env.clipping_rate,
            "residual_initialization": "zero mean head; deterministic initial action equals base; stochastic warmup explores"
                if self.base is not None else None,
            "timeout_bootstrap": True, "render_during_training": False,
            "resume_limitations": "Model and replay saved; simulator, task-sampler and RNG state not restored bitwise",
            "versions": {**package_versions(), "stable-baselines3": version("stable-baselines3"),
                         "torch": torch.__version__},
            "device": str(self.model.device), "created_utc": datetime.now(timezone.utc).isoformat(),
        }

    def save(self, directory, finalize_manifest=True):
        self._check_parameters()
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        if (directory / "manifest.json").exists():
            raise FileExistsError(f"Refusing to overwrite finalized artifact {directory}")
        self.model.save(directory / "model.zip")
        self.model.save_replay_buffer(directory / "replay_buffer.pkl")
        _json(directory / "metadata.json", self.metadata())
        _json(directory / "resolvedconfig.json", self.config)
        if self.base is not None and directory != self.output:
            shutil.copytree(self.output / "base_policy", directory / "base_policy")
        if finalize_manifest:
            write_manifest(directory)

    def _on_training_end(self):
        # Re-evaluate after the last gradient update even if a periodic check
        # occurred on the final transition before that update.
        self.evaluate(stage="final_after_update")
        self.save(self.output / "checkpoints" / "final")


def train(config, output, *, seed=None, mode=None, baseline=None):
    config = copy.deepcopy(config)
    training = config["training"]
    training.setdefault("mode", "direct")
    if seed is not None:
        training["seed"] = int(seed)
    if mode is not None:
        training["mode"] = mode
    _check_config(config)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(int(training.get("torch_threads", 1)))
    base, base_metadata = None, {}
    if training["mode"] == "residual":
        if baseline is None:
            raise ValueError("Residual mode requires --baseline")
        base, base_metadata = load_policy(baseline)
        if base_metadata.get("env") != config["env"]:
            raise ValueError("Residual baseline environment differs from training protocol")
        shutil.copytree(baseline, output / "base_policy")
        # Load the local frozen copy, so subsequent source movement is harmless.
        base, base_metadata = load_policy(output / "base_policy")
    elif baseline is not None:
        raise ValueError("--baseline is meaningful only in residual mode")
    train_pools, val_pools = [], []
    monitor = None
    model = None
    try:
        for task_seed in config["splits"]["train_seeds"]:
            env, tasks = make_env(config["env"], task_seed, render=False)
            train_pools.append((env, tasks, task_seed))
        for task_seed in config["splits"]["validation_seeds"]:
            env, tasks = make_env(config["env"], task_seed, render=False)
            val_pools.append((env, tasks, task_seed))
        train_tasks = [t for _, tasks, _ in train_pools for t in tasks]
        val_tasks = [t for _, tasks, _ in val_pools for t in tasks]
        assert_disjoint({"train": train_tasks, "validation": val_tasks})
        if set(_metadata_task_ids(base_metadata, "train")).intersection(map(task_id, val_tasks)):
            raise ValueError("Residual baseline training tasks overlap validation")
        val_entries = [(env, task, s) for env, tasks, s in val_pools for task in tasks]
        n_eval = int(training["eval_episodes"])
        if n_eval > len(val_entries):
            raise ValueError("eval_episodes exceeds distinct validation tasks")
        val_entries = val_entries[:n_eval]
        task_env = TaskSamplingEnv(train_pools, training["seed"])
        action_env = ActionCompositionEnv(task_env, base, float(training.get("rho", 0.25)))
        monitor = Monitor(action_env, str(output / "train_episodes.csv"),
                          info_keywords=("success_any", "episode_clipping_rate"))
        kwargs = {k: training[k] for k in (
            "learning_rate", "buffer_size", "learning_starts", "batch_size", "tau", "gamma",
            "train_freq", "gradient_steps", "ent_coef", "target_update_interval", "target_entropy"
        ) if k in training}
        model = SAC("MlpPolicy", monitor, seed=training["seed"], device=training.get("device", "cpu"),
                    policy_kwargs={"net_arch": training.get("net_arch", [256, 256])},
                    replay_buffer_kwargs={"handle_timeout_termination": True},
                    verbose=0, **kwargs)
        if base is not None:
            torch.nn.init.zeros_(model.actor.mu.weight)
            torch.nn.init.zeros_(model.actor.mu.bias)
        model.set_logger(configure(str(output), ["csv"]))
        callback = ValidationCallback(output, config, val_entries, action_env, base, base_metadata,
                                      [task_id(t) for t in train_tasks],
                                      [task_id(t) for _, t, _ in val_entries])
        _json(output / "resolvedconfig.json", config)
        initial = {k: v.detach().cpu().clone() for k, v in model.actor.state_dict().items()}
        model.learn(total_timesteps=int(training["total_timesteps"]), callback=callback, progress_bar=False)
        changed = any(not torch.equal(v.detach().cpu(), initial[k]) for k, v in model.actor.state_dict().items())
        if model._n_updates <= 0 or not changed:
            raise RuntimeError("SAC did not perform a real parameter update")
        callback.save(output, finalize_manifest=False)
        # Compare live model inference with a fresh deserialization on exactly
        # the same observations/device, including residual composition.
        probes = [np.array(action_env.last_obs, copy=True)]
        for env, task, _ in val_entries:
            env.unwrapped.set_task(task)
            obs, _ = env.reset()
            probes.append(np.array(obs, copy=True))
        before = _policy(model, training["mode"], callback.rho, base)
        reloaded = SAC.load(output / "model.zip", device=model.device)
        after = _policy(reloaded, training["mode"], callback.rho, base)
        expected_actions = np.stack([before(obs) for obs in probes])
        actual_actions = np.stack([after(obs) for obs in probes])
        np.testing.assert_array_equal(expected_actions, actual_actions)
        np.savez(output / "roundtrip_probes.npz", observations=np.stack(probes), actions=expected_actions)
        _json(output / "training_checks.json", {"updates": model._n_updates,
              "actor_parameters_changed": changed, "finite_parameters": True,
              "save_load_actions_identical": True, "save_load_probe_count": len(probes),
              "sampled_training_task_count": int(np.count_nonzero(task_env.task_counts)),
              "timeout_bootstrap": bool(model.replay_buffer.handle_timeout_termination)})
        model.logger.close()
        monitor.close()
        monitor = None
        write_manifest(output)
        return callback.metadata()
    except Exception as exc:
        _json(output / "failure.json", {"type": type(exc).__name__, "message": str(exc)})
        raise
    finally:
        if model is not None:
            model.logger.close()
        if monitor is not None:
            monitor.close()
        else:
            for env, _, _ in train_pools:
                env.close()
        for env, _, _ in val_pools:
            env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--mode", choices=("direct", "residual"))
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    metadata = train(json.loads(args.config.read_text()), args.output, seed=args.seed,
                     mode=args.mode, baseline=args.baseline)
    print(json.dumps({"output": str(args.output), "mode": metadata["mode"],
                      "budget": metadata["budget"], "updates": metadata["sac_updates"]}), flush=True)


if __name__ == "__main__":
    main()
