"""Render the frozen HW3 controller on the first archived validation position."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stat546_rl.artifacts import load_policy
from stat546_rl.envs import make_env, task_id

ROOT = Path(__file__).resolve().parents[1]


def main():
    report = ROOT / "reports/yan_cem"
    config = json.loads((ROOT / "configs/evaluation.json").read_text())
    seed = config["splits"]["validation_seeds"][0]
    policy, _ = load_policy(ROOT / "artifacts/baselines/hw3/waypoint")
    env, tasks = make_env(config["env"], seed, render=True)
    try:
        task = tasks[0]
        with (report / "validation/episodes.csv").open(newline="") as handle:
            reference = next(row for row in csv.DictReader(handle)
                             if row["policy"] == "HW3" and row["task_id"] == task_id(task))
        env.unwrapped.set_task(task)
        obs, _ = env.reset()
        frames = [("Start  ·  step 0", env.render().copy())]
        for step in range(1, config["env"]["horizon"] + 1):
            obs, _, ended, truncated, info = env.step(policy(obs))
            if step == 60:
                frames.append(("Approach  ·  step 60", env.render().copy()))
            if info["success"]:
                if step != int(reference["first_success"]):
                    raise ValueError("Rendered episode differs from the archived first-success step")
                frames.append((f"Door open  ·  step {step}", env.render().copy()))
                break
            if ended or truncated:
                break
        if len(frames) != 3:
            raise ValueError("Could not reproduce the three validation frames")
    finally:
        env.close()

    fig, panels = plt.subplots(1, 3, figsize=(10.8, 3.95), layout="constrained")
    for panel, (label, frame) in zip(panels, frames):
        panel.imshow(frame)
        panel.set_axis_off()
        panel.set_title(label, fontweight="bold", fontsize=13, loc="left")
    fig.savefig(report / "opening_rollout.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
