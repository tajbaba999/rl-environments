import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from gymnasium.wrappers import RecordVideo

from grpo.agent import create_agent
from grpo.algorithm import evaluate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=Path, default="checkpoints/grpo-LunarLander-v3")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--video", action="store_true")
    args = p.parse_args()
    if args.episodes < 1:
        p.error("--episodes must be positive")

    folder = args.model_dir
    cfg = json.loads((folder / "config.json").read_text())
    agent = create_agent(cfg["obs_dim"], cfg["n_actions"], cfg["hidden_dim"])
    agent.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))

    with gym.make(cfg["env_id"]) as env:
        scores = [evaluate(env, agent, seed=i) for i in range(args.episodes)]
    mean, std = float(np.mean(scores)), float(np.std(scores))
    print(f"mean_reward = {mean:.2f} +/- {std:.2f}")
    results = {"mean_reward": mean, "std_reward": std, "episodes": args.episodes}
    (folder / "results.json").write_text(json.dumps(results, indent=2))

    if args.video:
        env = gym.make(cfg["env_id"], render_mode="rgb_array")
        with RecordVideo(env, video_folder=str(folder / "videos"), name_prefix="replay") as video:
            evaluate(video, agent, seed=0)


if __name__ == "__main__":
    main()
