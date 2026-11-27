"""Behavioral invariants that guard evaluation validity and portable artifacts."""
import json
from pathlib import Path
import pickle
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from stat546_rl.artifacts import load_policy, save_policy, verify_manifest
from stat546_rl.envs import assert_disjoint, rollout, task_id


class FakeEnv:
    def __init__(self, success_steps=(), terminal_step=None, truncate_step=None):
        self.unwrapped = self
        self.action_space = SimpleNamespace(shape=(4,), low=np.full(4, -1), high=np.ones(4))
        self.success_steps = success_steps
        self.terminal_step = terminal_step
        self.truncate_step = truncate_step

    def set_task(self, task):
        self.task = task

    def reset(self):
        self.step_count = 0
        return np.zeros(39), {}

    def step(self, action):
        self.step_count += 1
        return (np.zeros(39), 1.0, self.step_count == self.terminal_step,
                self.step_count == self.truncate_step,
                {"success": float(self.step_count in self.success_steps)})


class EpisodeProtocolTests(unittest.TestCase):
    def test_early_success_counts_even_when_last_step_is_failure(self):
        env = FakeEnv(success_steps=(2,))
        result = rollout(env, "task", lambda obs: np.zeros(4), horizon=5, record_trace=True)
        self.assertTrue(result.success_any)
        self.assertEqual(result.first_success, 2)
        self.assertEqual(result.length, 5)
        self.assertEqual(result.return_sum, 5)
        self.assertFalse(result.trace[-1]["success"])

    def test_hard_cutoff_and_environment_endings(self):
        for kwargs, expected in [({}, 4), ({"terminal_step": 2}, 2), ({"truncate_step": 3}, 3)]:
            with self.subTest(kwargs=kwargs):
                env = FakeEnv(**kwargs)
                result = rollout(env, "task", lambda obs: np.zeros(4), horizon=4)
                self.assertEqual(result.length, expected)
                self.assertIsNone(result.first_success)

    def test_invalid_policy_cannot_silently_contaminate_metrics(self):
        with self.assertRaises(ValueError):
            rollout(FakeEnv(), "task", lambda obs: np.full(4, np.nan))


class SplitTests(unittest.TestCase):
    def test_semantically_equal_tasks_cannot_hide_behind_pickle_protocol(self):
        data = {"rand_vec": np.array([.1, .9, .15]), "partially_observable": False}
        a = SimpleNamespace(env_name="door-open-v3", data=pickle.dumps(data, protocol=4))
        b = SimpleNamespace(env_name="door-open-v3", data=pickle.dumps(data, protocol=5))
        self.assertEqual(task_id(a), task_id(b))
        with self.assertRaisesRegex(ValueError, "Task leakage"):
            assert_disjoint({"train": [a], "test": [b]})
        changed = {**data, "rand_vec": np.array([.2, .9, .15])}
        c = SimpleNamespace(env_name="door-open-v3", data=pickle.dumps(changed))
        assert_disjoint({"train": [a], "test": [c]})


class ArtifactTests(unittest.TestCase):
    def test_linear_round_trip_carries_normalization_and_detects_tampering(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "policy"
            theta = np.zeros(160)
            theta[0] = 1
            save_policy(directory, "linear", {"theta": theta,
                        "obs_mean": np.ones(39), "obs_sd": np.full(39, 2)}, {"seed": 1})
            policy, metadata = load_policy(directory)
            obs = np.ones(39)
            obs[0] = 2
            self.assertEqual(float(policy(obs)[0]), .5)
            self.assertEqual(metadata["kind"], "linear")
            with self.assertRaises(FileExistsError):
                save_policy(directory, "waypoint", {"theta": np.zeros(13)}, {})
            meta_path = directory / "metadata.json"
            altered = json.loads(meta_path.read_text())
            altered["seed"] = 99
            meta_path.write_text(json.dumps(altered))
            with self.assertRaisesRegex(ValueError, "integrity"):
                load_policy(directory)

    def test_untracked_file_also_invalidates_artifact(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "policy"
            save_policy(directory, "waypoint", {"theta": np.zeros(13)}, {})
            (directory / "unexpected.txt").write_text("untracked")
            with self.assertRaises(ValueError):
                verify_manifest(directory)

    def test_linear_without_scaling_is_not_a_complete_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "policy"
            with self.assertRaises(KeyError):
                save_policy(directory, "linear", {"theta": np.zeros(160)}, {})
            self.assertFalse(directory.exists())


if __name__ == "__main__":
    unittest.main()
