"""Record the seed-1001 SAC policies on the first shared validation position."""
import csv
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from stat546_rl.envs import make_env, task_id
from stat546_rl.evaluate import load_evaluation_policy

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/junhyung_sac"
SIDE = 360
HEADER = 62


def frames(config, constructor, identity, policy, expected):
    env, tasks = make_env(config, constructor)
    try:
        assert task_id(tasks[0]) == identity
        env.unwrapped.set_task(tasks[0])
        obs, _ = env.reset()
        first_success, rewards = None, []
        with mujoco.Renderer(env.unwrapped.model, height=SIDE, width=SIDE) as renderer:
            for step in range(config["horizon"] + 1):
                if step:
                    obs, reward, ended, truncated, info = env.step(policy(obs))
                    rewards.append(reward)
                    if first_success is None and info["success"]:
                        first_success = step
                    assert not (ended or truncated) or step == config["horizon"]
                renderer.update_scene(env.unwrapped.data, camera="corner4")
                yield renderer.render(), first_success
        assert first_success == (int(expected["first_success"]) if expected["first_success"] else None)
        np.testing.assert_allclose(np.sum(rewards), float(expected["return_sum"]), rtol=0, atol=1e-8)
    finally:
        env.close()


def main():
    torch.set_num_threads(1)
    config = json.loads((ROOT / "configs/evaluation.json").read_text())
    constructor = config["splits"]["validation_seeds"][0]
    protocol = json.loads((ROOT / "artifacts/protocol/task_splits.json").read_text())
    identity = protocol["splits"]["validation"][0]["task_ids"][0]
    with (REPORT / "validation/1001/episodes.csv").open(newline="") as handle:
        expected = {row["policy"]: row for row in csv.DictReader(handle) if row["task_id"] == identity}
    labels = ("Direct", "Residual")
    clips = []
    for label in labels:
        policy, _ = load_evaluation_policy(ROOT / "runs" / f"sac_{label.lower()}_1001/checkpoints/final")
        clips.append(frames(config["env"], constructor, identity, policy, expected[label]))

    title = ImageFont.load_default(size=24)
    caption = ImageFont.load_default(size=15)
    width, height = SIDE * 2, SIDE + HEADER
    with TemporaryDirectory(dir=REPORT) as temporary:
        video = Path(temporary) / "door_opening_comparison.mp4"
        command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
                   "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
                   "-framerate", "25", "-i", "-", "-c:v", "libx264", "-crf", "18",
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder, encoder.stdin as stream:
            for step, panels in enumerate(zip(*clips, strict=True)):
                canvas = Image.new("RGB", (width, height), "#132038")
                draw = ImageDraw.Draw(canvas)
                if step == 0:
                    np.testing.assert_array_equal(panels[0][0], panels[1][0])
                    Image.fromarray(panels[0][0]).save(Path(temporary) / "opening_position.png")
                for index, (label, (frame, success_step)) in enumerate(zip(labels, panels, strict=True)):
                    left = index * SIDE
                    canvas.paste(Image.fromarray(frame), (left, HEADER))
                    draw.text((left + 12, 6), f"{label} SAC", font=title, fill="white")
                    if success_step is not None:
                        status = f"First opened at step {success_step}"
                    elif step == config["env"]["horizon"]:
                        status = f"No success by {step}"
                    else:
                        status = "Door not yet open"
                    draw.text((left + 13, 37), f"Step {step:03d} | {status}", font=caption, fill="#E2E9F5")
                draw.line((SIDE, 0, SIDE, height), fill="#B4C4DB", width=2)
                stream.write(canvas.tobytes())
            stream.write(canvas.tobytes() * 25)
        if encoder.returncode:
            raise subprocess.CalledProcessError(encoder.returncode, command)
        for artifact in (video, Path(temporary) / "opening_position.png"):
            artifact.replace(REPORT / artifact.name)


if __name__ == "__main__":
    main()
