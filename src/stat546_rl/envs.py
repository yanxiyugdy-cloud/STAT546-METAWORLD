"""Explicit task selection and shared episode accounting for all methods."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from importlib.metadata import version
import json
import pickle
from typing import Callable

import numpy as np

Policy = Callable[[np.ndarray], np.ndarray]
PINNED_VERSIONS = {"metaworld": "3.1.1", "gymnasium": "1.4.0", "mujoco": "3.3.0"}
DEFAULT_ENV_CONFIG = {
    "id": "Meta-World/MT1", "name": "door-open-v3", "horizon": 200,
    "terminate_on_success": False,
}


@dataclass
class EpisodeResult:
    return_sum: float
    success_any: bool
    first_success: int | None
    length: int
    trace: list[dict] | None = None


def package_versions() -> dict[str, str]:
    return {name: version(name) for name in (*PINNED_VERSIONS, "numpy")}


def make_env(env_config: dict, task_seed: int, render: bool = False):
    """Return one environment and its 50 constructor-seeded, explicit tasks.

    No global NumPy seed is set here. MetaWorld controls task generation from
    its constructor seed; episode reset must not silently choose another task.
    """
    import gymnasium as gym
    import metaworld  # noqa: F401 -- registers Gymnasium environments

    actual = package_versions()
    mismatches = {k: actual[k] for k, v in PINNED_VERSIONS.items() if actual[k] != v}
    if mismatches:
        raise RuntimeError(f"Pinned simulator versions required: {PINNED_VERSIONS}; found {mismatches}")
    cfg = {**DEFAULT_ENV_CONFIG, **env_config}
    if int(cfg["horizon"]) < 1:
        raise ValueError("horizon must be positive")
    if cfg["terminate_on_success"]:
        raise ValueError("Comparison protocol requires terminate_on_success=False")
    extra = dict(render_mode="rgb_array", camera_name="corner4", width=360, height=360) if render else {}
    env = gym.make(cfg["id"], env_name=cfg["name"], seed=int(task_seed),
                   max_episode_steps=int(cfg["horizon"]), terminate_on_success=False,
                   **extra)
    env.get_wrapper_attr("toggle_sample_tasks_on_reset")(False)
    return env, list(env.get_wrapper_attr("tasks"))


def rollout(env, task, policy: Policy, horizon: int = 200,
            action_seed: int | None = None, record_trace: bool = False) -> EpisodeResult:
    """Evaluate fixed policy parameters; success may occur before the final step.

    action_seed, if supplied, seeds only the action space. Leave it None when
    replaying a sequence whose random-policy stream was seeded once beforehand.
    """
    if int(horizon) != horizon or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    if action_seed is not None:
        env.action_space.seed(int(action_seed))
    env.unwrapped.set_task(task)
    obs, _ = env.reset()
    rewards = []
    first_success = None
    trace = [] if record_trace else None
    for step in range(1, int(horizon) + 1):
        action = np.asarray(policy(obs))
        if action.shape != env.action_space.shape or not np.isfinite(action).all():
            raise ValueError("Policy returned a nonfinite action or wrong shape")
        if np.any(action < env.action_space.low) or np.any(action > env.action_space.high):
            raise ValueError("Policy action lies outside the declared action space")
        obs, reward, terminated, truncated, info = env.step(action)
        if not np.isfinite(reward):
            raise ValueError("Simulator returned a nonfinite reward")
        rewards.append(reward)
        success = bool(info.get("success", 0) > 0)
        if success and first_success is None:
            first_success = step
        if trace is not None:
            trace.append({"step": step, "reward": float(reward), "success": success,
                          "observation": np.asarray(obs).tolist(), "action": action.tolist(),
                          "terminated": bool(terminated), "truncated": bool(truncated)})
        if terminated or truncated:
            break
    return EpisodeResult(float(np.sum(rewards)), first_success is not None,
                         first_success, len(rewards), trace)


def _canonical(value):
    if isinstance(value, np.ndarray):
        # Lists normalize native byte order and serialization details.
        return {"shape": list(value.shape), "values": _canonical(value.tolist())}
    if isinstance(value, np.generic):
        return _canonical(value.item())
    if isinstance(value, dict):
        return {str(k): _canonical(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_canonical(v) for v in value]
    if isinstance(value, type):
        return {"class": f"{value.__module__}.{value.__qualname__}"}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported task field: {type(value).__name__}")


def task_id(task) -> str:
    """Semantic fingerprint of a trusted, locally generated MetaWorld Task.

    Task.data is MetaWorld's own pickle; do not pass downloaded/untrusted Tasks.
    JSON canonicalization avoids treating pickle-protocol differences as new tasks.
    """
    payload = {"env_name": task.env_name, "data": _canonical(pickle.loads(task.data))}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def assert_disjoint(splits: dict[str, list]) -> None:
    seen = {}
    for split, tasks in splits.items():
        for task in tasks:
            fingerprint = task_id(task)
            previous = seen.get(fingerprint)
            if previous is not None and previous != split:
                raise ValueError(f"Task leakage between {previous!r} and {split!r}: {fingerprint}")
            seen[fingerprint] = split
