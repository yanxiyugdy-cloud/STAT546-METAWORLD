"""Small behavioral checks for residual composition and SAC timeout targets."""
import unittest
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.vec_env import DummyVecEnv

from stat546_rl.train_sac import ActionCompositionEnv, TaskSamplingEnv, compose_residual, _policy, _check_config


class BoundaryEnv(gym.Env):
    def __init__(self, terminate=False):
        self.terminate = terminate
        self.observation_space = gym.spaces.Box(-10, 10, shape=(2,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1, 1, shape=(2,), dtype=np.float32)
        self.selected_task = None
        self.actual_action = None

    def set_task(self, task):
        self.selected_task = task

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(2, dtype=np.float32), {}

    def step(self, action):
        self.actual_action = action.copy()
        return np.ones(2, dtype=np.float32), 1.0, self.terminate, not self.terminate, {"success": 0}


class ResidualTests(unittest.TestCase):
    def test_rho_zero_exactly_restores_base(self):
        base = np.array([-1.0, -0.123456, 0.75, 1.0], dtype=np.float32)
        actual, rate = compose_residual(base, np.array([1, -1, 0.5, -0.2]), 0.0)
        np.testing.assert_array_equal(actual, base)
        self.assertEqual(rate, 0.0)

    def test_residual_is_composed_with_latest_observation(self):
        env = BoundaryEnv()
        wrapped = ActionCompositionEnv(env, lambda obs: np.array([0.9, -0.9]), rho=0.5)
        wrapped.reset()
        _, _, _, _, info = wrapped.step(np.array([0.5, -0.5], dtype=np.float32))
        np.testing.assert_array_equal(env.actual_action, np.array([1, -1], dtype=np.float32))
        self.assertEqual(info["action_clipping_rate"], 1.0)

    def test_nonfinite_actions_rejected(self):
        with self.assertRaises(ValueError):
            compose_residual(np.zeros(2), [np.nan, 0], 0.25)

    def test_zero_mean_actor_initial_deterministic_action_is_base(self):
        model = SAC("MlpPolicy", BoundaryEnv(), device="cpu",
                    policy_kwargs={"net_arch": [8, 8]}, seed=4)
        torch.nn.init.zeros_(model.actor.mu.weight)
        torch.nn.init.zeros_(model.actor.mu.bias)
        base_action = np.array([0.9, -0.4], dtype=np.float32)
        policy = _policy(model, "residual", 0.25, lambda obs: base_action)
        np.testing.assert_array_equal(policy(np.ones(2, dtype=np.float32)), base_action)

    def test_explicit_cuda_does_not_silently_fall_back(self):
        config = {"env": {}, "splits": {"train_seeds": [1], "validation_seeds": [2]},
                  "training": {"mode": "direct", "device": "cuda", "total_timesteps": 256,
                               "eval_freq": 128, "eval_episodes": 2, "batch_size": 32,
                               "buffer_size": 1024, "learning_starts": 64}}
        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA was explicitly requested"):
                _check_config(config)

    def test_resample_tasks_at_every_reset(self):
        e = BoundaryEnv()
        sampler = TaskSamplingEnv([(e, ["a", "b", "c"], 546)], seed=17)
        choices = []
        for _ in range(30):
            sampler.reset()
            choices.append(e.selected_task)
        self.assertEqual(set(choices), {"a", "b", "c"})
        self.assertEqual(int(sampler.task_counts.sum()), 30)

    def test_timeout_bootstraps_but_failure_does_not(self):
        for terminate, expected_terminal_mask in ((False, 0.0), (True, 1.0)):
            with self.subTest(terminate=terminate):
                env = DummyVecEnv([lambda: ActionCompositionEnv(BoundaryEnv(terminate))])
                obs = env.reset()
                action = np.zeros((1, 2), dtype=np.float32)
                _, reward, done, infos = env.step(action)
                self.assertTrue(done[0])
                self.assertEqual(infos[0]["TimeLimit.truncated"], not terminate)
                buffer = ReplayBuffer(4, env.observation_space, env.action_space,
                                      device="cpu", handle_timeout_termination=True)
                terminal = np.array([infos[0]["terminal_observation"]])
                buffer.add(obs, terminal, action, reward, done, infos)
                sample = buffer._get_samples(np.array([0]))
                self.assertEqual(float(sample.dones.item()), expected_terminal_mask)
                np.testing.assert_array_equal(sample.next_observations.numpy(), np.ones((1, 2)))
                env.close()


if __name__ == "__main__":
    unittest.main()
