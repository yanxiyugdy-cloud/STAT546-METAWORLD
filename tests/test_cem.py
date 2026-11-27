"""Protocol tests use deterministic cheap environments, not training benchmarks."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from stat546_rl.artifacts import load_policy
from stat546_rl.envs import EpisodeResult
from stat546_rl import train_cem as cem


ROOT = Path(__file__).resolve().parents[1]


class FakeEnv:
    def __init__(self, seed):
        self.seed = seed
        self.closed = False

    def close(self):
        self.closed = True


class CEMProtocolTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.envs = []
        self.monitor_calls = 0
        self.monitor_returns = None
        self.monitor_count = 2
        self.patches = [
            patch.object(cem, "make_env", side_effect=self.make_env),
            patch.object(cem, "task_id", side_effect=lambda task: f"{task[0]}:{task[1]}"),
            patch.object(cem, "assert_disjoint", side_effect=self.assert_disjoint),
            patch.object(cem, "waypoint_policy", side_effect=lambda theta: lambda obs: np.array(theta, copy=True)),
            patch.object(cem, "rollout", side_effect=self.rollout),
        ]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)

    def make_env(self, config, seed, render=False):
        self.assertFalse(render)
        self.assertNotIn(seed, (2546, 2547, 2548, 2549), "Training accessed a test task seed")
        env = FakeEnv(seed)
        self.envs.append(env)
        return env, [(seed, index) for index in range(50)]

    def assert_disjoint(self, splits):
        previous = set()
        for tasks in splits.values():
            current = set(tasks)
            self.assertFalse(previous.intersection(current))
            previous.update(current)

    def rollout(self, env, task, policy, horizon=200, **kwargs):
        self.assertEqual(horizon, 200)
        self.assertEqual(task[0], env.seed)
        theta = policy(np.zeros(39))
        target = cem.INITIAL_MEAN + 0.02 * np.sin(np.arange(13) + task[1])
        score = 100.0 - float(np.sum((theta - target) ** 2))
        if env.seed == 1546 and self.monitor_returns is not None:
            index = self.monitor_calls // self.monitor_count
            score = self.monitor_returns[index]
            self.monitor_calls += 1
        return EpisodeResult(score, score > 99, 7 if score > 99 else None, horizon)

    def config(self):
        return json.loads((ROOT / "configs/cem_smoke.json").read_text())

    def state(self, path):
        return json.loads((path / "checkpoint.json").read_text())

    def test_resume_is_exact_across_restart_boundary(self):
        config = self.config()
        config["training"].update(restarts=2, iterations=2)
        continuous = self.root / "continuous"
        resumed = self.root / "resumed"
        cem.run_training(config, continuous, verbose=False)
        paused = cem.run_training(config, resumed, max_new_iterations=2, verbose=False)
        self.assertEqual(paused["status"], "paused")
        self.assertFalse((resumed / "policy").exists())
        state = self.state(resumed)
        for key in ("rng_state", "mu", "sigma", "restart", "iteration"):
            self.assertIn(key, state)
        self.assertEqual(state["iteration"], 2)
        cem.run_training(config, resumed, resume=resumed / "checkpoint.json", verbose=False)
        a, b = self.state(continuous), self.state(resumed)
        for state in (a, b):
            state.pop("elapsed_seconds")
            for row in state["history"]:
                row.pop("seconds")
        self.assertEqual(a, b)
        with np.load(continuous / "policy/policy.npz") as first, np.load(resumed / "policy/policy.npz") as second:
            np.testing.assert_array_equal(first["theta"], second["theta"])
        self.assertTrue(all(env.closed for env in self.envs))

    def test_actual_counters_and_equal_original_multistart_budgets(self):
        summaries = []
        for name in ("cem_original", "cem_multistart"):
            config = json.loads((ROOT / f"configs/{name}.json").read_text())
            summaries.append(cem.run_training(config, self.root / name, verbose=False))
        for summary in summaries:
            self.assertEqual(summary["counters"]["candidate_episodes"], 5760)
            self.assertEqual(summary["counters"]["candidate_steps"], 1152000)
            self.assertEqual(summary["candidate_episode_budget"], 5760)
            self.assertEqual(summary["total_episodes"], 6060)
            self.assertEqual(summary["total_steps"], 1212000)
            self.assertEqual(summary["budget"], {"candidate_steps": 1152000,
                                                "monitoring_steps": 60000,
                                                "shared_setup_steps": 0})
            self.assertEqual(sum(summary["budget"].values()), summary["total_steps"])
        self.assertEqual(summaries[0]["counters"]["training_monitor_episodes"], 300)
        self.assertEqual(summaries[0]["counters"]["validation_episodes"], 0)
        self.assertEqual(summaries[1]["counters"]["validation_episodes"], 300)
        self.assertEqual(summaries[1]["counters"]["training_monitor_episodes"], 0)
        # Counters measure returned episode lengths, not the configured maximum.
        with patch.object(cem, "rollout", return_value=EpisodeResult(5.0, False, None, 7)):
            short = cem.run_training(self.config(), self.root / "short", verbose=False)
        self.assertEqual(short["counters"]["candidate_steps"], 16 * 7)
        self.assertEqual(short["counters"]["validation_steps"], 4 * 7)
        self.assertEqual(short["budget"], {"candidate_steps": 16 * 7,
                                         "monitoring_steps": 4 * 7,
                                         "shared_setup_steps": 0})

    def test_validation_selection_preserves_best_not_last(self):
        self.monitor_returns = [100.0, 20.0]
        path = self.root / "selection"
        result = cem.run_training(self.config(), path, verbose=False)
        state = self.state(path)
        self.assertEqual(result["selected"]["global_iteration"], 1)
        self.assertEqual(result["selected"]["split"], "validation")
        self.assertNotEqual(state["selected_theta"], state["mu"])
        policy, metadata = load_policy(path / "policy")
        self.assertEqual(policy(np.zeros(39)).shape, (4,))
        self.assertEqual(metadata["selected"]["mean_return"], 100.0)
        self.assertEqual(metadata["budget"], result["budget"])
        self.assertEqual(metadata["budget"]["candidate_steps"], metadata["counters"]["candidate_steps"])
        self.assertEqual(metadata["budget"]["monitoring_steps"],
                         metadata["counters"]["training_monitor_steps"] + metadata["counters"]["validation_steps"])
        with np.load(path / "policy/policy.npz") as arrays:
            np.testing.assert_array_equal(arrays["theta"], state["selected_theta"])

    def test_last_selection_and_training_only_monitoring(self):
        config = self.config()
        config["training"].update(selection="last", monitor_split="train")
        path = self.root / "last"
        result = cem.run_training(config, path, verbose=False)
        state = self.state(path)
        self.assertEqual(result["selected"]["global_iteration"], 2)
        self.assertEqual(state["selected_theta"], state["mu"])
        self.assertEqual({env.seed for env in self.envs}, {546})
        self.assertEqual([item["index"] for item in state["task_manifest"]["monitor"]], [0, 1])

    def test_refuse_overwrite_changed_resume_and_split_leakage(self):
        config = self.config()
        path = self.root / "protected"
        cem.run_training(config, path, max_new_iterations=1, verbose=False)
        before = (path / "checkpoint.json").read_bytes()
        with self.assertRaises(FileExistsError):
            cem.run_training(config, path, verbose=False)
        with self.assertRaisesRegex(ValueError, "config does not match"):
            cem.run_training(config, path, seed=123, resume=True, verbose=False)
        self.assertEqual(before, (path / "checkpoint.json").read_bytes())
        bad = copy.deepcopy(config)
        bad["splits"]["validation_seeds"] = bad["splits"]["train_seeds"]
        with self.assertRaisesRegex(ValueError, "distinct"):
            cem.resolve_config(bad)
        bad = copy.deepcopy(config)
        bad["training"]["monitor_split"] = "train"
        with self.assertRaisesRegex(ValueError, "independent validation"):
            cem.resolve_config(bad)

    def test_completed_resume_is_read_only_and_loadable(self):
        config = self.config()
        path = self.root / "finished"
        original = cem.run_training(config, path, verbose=False)
        original_files = {p.relative_to(path): p.read_bytes() for p in path.rglob("*") if p.is_file()}
        resumed = cem.run_training(config, path, resume=True, verbose=False)
        self.assertEqual(original, resumed)
        self.assertEqual(original_files, {p.relative_to(path): p.read_bytes() for p in path.rglob("*") if p.is_file()})


if __name__ == "__main__":
    unittest.main()
