import argparse, json
import gymnasium as gym
import numpy as np
import torch
from gymnasium.wrappers import RecordVideo

from ppo.model import create_agent
from ppo.algorithm import evaluate

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", default="checkpoints/ppo-LunarLander-v3")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--video", action="store_true")
    args = p.parse_args()

    cfg = json.load(open(f"{args.model_dir}/config.json"))
    agent = create_agent(cfg["obs_dim"], cfg["n_actions"], cfg["hidden_dim"], cfg["dropout"])
    agent.load_state_dict(torch.load(f"{args.model_dir}/model.pt"))

    env = gym.make(cfg["env_id"])
    scores = [evaluate(env, agent, seed=i) for i in range(args.episodes)]
    mean, std = float(np.mean(scores)), float(np.std(scores))
    print(f"mean_reward = {mean:.2f} +/- {std:.2f}")
    json.dump({"mean_reward": mean, "std_reward": std},
              open(f"{args.model_dir}/results.json", "w"), indent=2)


    if args.video:
        venv = RecordVideo(gym.make(cfg["env_id"], render_mode="rgb_array"),
                           video_folder=args.model_dir, name_prefix="replay",
                           episode_trigger=lambda e: True)
        evaluate(venv, agent, seed=0)
        venv.close()  


if __name__ == "__main__":
    main() 