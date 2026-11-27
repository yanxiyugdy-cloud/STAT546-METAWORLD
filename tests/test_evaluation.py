import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from stat546_rl.evaluate import (main, paired_comparison, summarize,
                                validate_policy_protocol, wilson_interval)


ENV = {"id": "Meta-World/MT1", "name": "door-open-v3", "horizon": 200,
       "terminate_on_success": False}


class EvaluationTests(unittest.TestCase):
    def test_ceiling_success_has_nonzero_uncertainty(self):
        lo, hi = wilson_interval(50, 50)
        self.assertAlmostEqual(lo, 0.9286524, places=6)
        self.assertAlmostEqual(hi, 1.0)

    def test_pairing_uses_task_identity_not_row_order(self):
        rows = [{"policy": "a", "task_id": "one", "return_sum": 10},
                {"policy": "a", "task_id": "two", "return_sum": 100},
                {"policy": "b", "task_id": "two", "return_sum": 102},
                {"policy": "b", "task_id": "one", "return_sum": 12}]
        result = paired_comparison(rows, "a", "b")
        self.assertEqual(result["mean_return_difference"], 2)
        self.assertEqual(result["paired_se"], 0)
        with self.assertRaises(ValueError):
            paired_comparison(rows[:-1], "a", "b")

    def test_failures_remain_in_speed_denominator(self):
        rows = [{"return_sum": 100, "success_any": True, "first_success": 80, "length": 200},
                {"return_sum": 0, "success_any": False, "first_success": None, "length": 200}]
        self.assertEqual(summarize(rows)["success_by_100"], 0.5)

    def test_checkpoint_training_tasks_override_misleading_config_seeds(self):
        metadata = {"env": ENV, "train_task_ids": ["train-task"],
                    "splits": {"train_seeds": [999]}}
        with self.assertRaisesRegex(ValueError, "leakage.*train"):
            validate_policy_protocol(metadata, ENV, ["train-task"], "validation")
        with self.assertRaisesRegex(ValueError, "training task identities"):
            validate_policy_protocol({"env": ENV, "splits": {"train_seeds": [546]}},
                                     ENV, ["new-task"], "test")

    def test_validation_can_be_reused_for_selection_but_never_as_test(self):
        metadata = {"env": ENV, "task_manifest": {
            "train": [{"task_id": "train-task"}],
            "monitor": [{"task_id": "selection-task"}]}}
        validate_policy_protocol(metadata, ENV, ["selection-task"], "validation")
        with self.assertRaisesRegex(ValueError, "leakage.*validation"):
            validate_policy_protocol(metadata, ENV, ["selection-task"], "test")

    def test_environment_mismatch_is_rejected(self):
        metadata = {"env": ENV, "train_task_ids": ["train-task"]}
        for field, value in (("horizon", 500), ("name", "drawer-open-v3"),
                             ("terminate_on_success", True), ("id", "different")):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "environment mismatch"):
                validate_policy_protocol(metadata, {**ENV, field: value}, ["new"], "test")

    def test_residual_provenance_includes_frozen_pretraining_and_old_evaluation(self):
        metadata = {"env": ENV, "train_task_ids": ["sac-train"],
                    "validation_task_ids": ["sac-val"], "base_policy_metadata": {
                        "env": ENV, "train_task_ids": ["base-train"],
                        "validation_task_ids": ["base-val"],
                        "legacy_evaluation_task_ids": ["old-eval"]}}
        for identity in ("base-train", "base-val", "old-eval", "sac-val"):
            with self.subTest(identity=identity), self.assertRaisesRegex(ValueError, "leakage"):
                validate_policy_protocol(metadata, ENV, [identity], "test")
        validate_policy_protocol(metadata, ENV, ["base-val"], "validation")
        checks = validate_policy_protocol(metadata, ENV, ["fresh-test"], "test")
        self.assertEqual(checks["training_task_count"], 2)

    def test_all_task_blocks_are_checked_before_any_policy_rollout(self):
        config = {"env": ENV, "splits": {"train_seeds": [546], "validation_seeds": [1546],
                                          "test_seeds": [2546, 2547]},
                  "evaluation": {"random_action_seed": 2027}}
        metadata = {"env": ENV, "train_task_ids": ["leaked-later-block"]}
        class FakeEnv:
            def close(self):
                pass
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "config.json"
            cfg.write_text(json.dumps(config))
            output = Path(tmp) / "evaluation"
            with patch("stat546_rl.evaluate.load_evaluation_policy", return_value=(lambda obs: None, metadata)), \
                 patch("stat546_rl.evaluate.make_env", side_effect=[(FakeEnv(), ["fresh-first"]),
                                                                    (FakeEnv(), ["leaked-later-block"])]), \
                 patch("stat546_rl.evaluate.task_id", side_effect=lambda task: task), \
                 patch("stat546_rl.evaluate.rollout") as rollout_mock:
                with self.assertRaisesRegex(ValueError, "leakage"):
                    main(["--config", str(cfg), "--policy", "p=policy", "--split", "test",
                          "--output", str(output)])
                rollout_mock.assert_not_called()
                self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
