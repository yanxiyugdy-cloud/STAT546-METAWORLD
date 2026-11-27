"""Read hardware limits and measure simulator throughput before training."""
from __future__ import annotations

import argparse
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import time

from .envs import DEFAULT_ENV_CONFIG, make_env, rollout


def memory_bytes():
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, ValueError, OSError):
        if platform.system() == "Darwin":
            return int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True))
        return None


def read_limit(path):
    try:
        value = Path(path).read_text().strip()
        return value
    except OSError:
        return None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--render-check", action="store_true")
    args = p.parse_args(argv)
    if args.episodes < 1:
        raise ValueError("episodes must be positive")
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    versions = {}
    for pkg in ("numpy", "gymnasium", "metaworld", "mujoco", "torch", "stable-baselines3"):
        try:
            versions[pkg] = version(pkg)
        except PackageNotFoundError:
            versions[pkg] = None
    result = {"platform": platform.platform(), "python": platform.python_version(),
              "cpu_logical_count": os.cpu_count(), "physical_memory_bytes": memory_bytes(),
              "cgroup_v2_memory_max": read_limit("/sys/fs/cgroup/memory.max"),
              "cgroup_v2_cpu_max": read_limit("/sys/fs/cgroup/cpu.max"),
              "cgroup_v1_memory_limit": read_limit("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
              "versions": versions}
    try:
        import torch
        torch.set_num_threads(1)
        result["torch"] = {"cuda_available": torch.cuda.is_available(), "cuda_build": torch.version.cuda,
                           "mps_available": torch.backends.mps.is_available()}
        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_properties(0)
            result["torch"].update(gpu_name=gpu.name, gpu_total_memory_bytes=gpu.total_memory)
            t = torch.ones((32, 32), device="cuda")
            result["torch"]["cuda_matmul_pass"] = bool(torch.isfinite(t @ t).all().item())
    except ImportError:
        result["torch"] = {"installed": False}
    smi = shutil.which("nvidia-smi")
    if smi:
        completed = subprocess.run([smi, "--query-gpu=name,memory.total,memory.free,utilization.gpu",
                                    "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        result["nvidia_smi"] = completed.stdout.strip() if completed.returncode == 0 else completed.stderr.strip()
    env, tasks = make_env(DEFAULT_ENV_CONFIG, 546)
    try:
        env.action_space.seed(124)
        start = time.perf_counter()
        steps = sum(rollout(env, tasks[i % len(tasks)], lambda obs: env.action_space.sample()).length
                    for i in range(args.episodes))
        elapsed = time.perf_counter() - start
        result["simulator_benchmark"] = {"episodes": args.episodes, "steps": steps,
                                          "seconds": elapsed, "steps_per_second": steps / elapsed,
                                          "rendering_during_benchmark": False,
                                          "scope": "Random-policy simulator throughput; excludes neural network updates."}
    finally:
        env.close()
    if args.render_check:
        env, tasks = make_env(DEFAULT_ENV_CONFIG, 546, render=True)
        try:
            env.unwrapped.set_task(tasks[0])
            env.reset()
            frame = env.render()
            result["render_check"] = {"shape": list(frame.shape), "passed": frame.ndim == 3 and frame.size > 0}
        finally:
            env.close()
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
