"""Frozen homework policy representations, with no training side effects."""
from __future__ import annotations

import numpy as np


def _vector(value, size, name):
    value = np.array(value, dtype=float, copy=True)
    if value.shape != (size,) or not np.isfinite(value).all():
        raise ValueError(f"{name} must be a finite vector of length {size}")
    value.setflags(write=False)
    return value


def decode_waypoint(theta):
    theta = _vector(theta, 13, "theta")
    gain = float(np.exp(theta[11]))
    if not np.isfinite(gain) or gain <= 0:
        raise ValueError("Waypoint gain must be finite and positive")
    return dict(d1=theta[0:3], d2=theta[3:6], d3=theta[6:9],
                r1=0.01 + abs(theta[9]), r2=0.01 + abs(theta[10]),
                gain=gain, grip=float(np.clip(theta[12], -1, 1)))


def waypoint_policy(theta):
    p = decode_waypoint(theta)

    def act(obs):
        hand, handle = obs[0:3], obs[4:7]
        w1, w2, w3 = handle + p["d1"], handle + p["d2"], handle + p["d3"]
        if np.linalg.norm(hand[:2] - w2[:2]) > p["r1"]:
            target = w1
        elif abs(hand[2] - w2[2]) > p["r2"]:
            target = w2
        else:
            target = w3
        move = np.clip(p["gain"] * (target - hand), -1, 1)
        return np.append(move, p["grip"]).astype(np.float32)
    return act


def linear_policy(theta, obs_mean, obs_sd):
    theta = _vector(theta, 160, "theta")
    mean = _vector(obs_mean, 39, "obs_mean")
    sd = _vector(obs_sd, 39, "obs_sd")
    if np.any(sd <= 0):
        raise ValueError("obs_sd must be strictly positive")
    W, b = theta[:156].reshape(4, 39), theta[156:]

    def act(obs):
        z = (obs - mean) / sd
        return np.clip(W @ z + b, -1, 1).astype(np.float32)
    return act
