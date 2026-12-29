import argparse
import json
from collections import deque
from copy import deepcopy
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from common.utils import save_reward_plot, set_seed
from grpo.agent import create_agent
from grpo.algorithm import evaluate, forward_pass, update_policy


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--env-id", default="LunarLander-v3")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-episodes", type=int, default=1500)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--epsilon", type=float, default=0.2)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--beta", type=float, default=0.01, help="KL penalty against the initial policy")
    p.add_argument("--grpo-steps", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--reward-threshold", type=float, default=140.0)
    p.add_argument("--window", type=int, default=25)
    p.add_argument("--out-dir")
    args = p.parse_args()
    if min(args.group_size, args.max_episodes) < 2:
        p.error("--group-size and --max-episodes must both be at least 2")
    if min(args.grpo_steps, args.batch_size, args.window) < 1:
        p.error("--grpo-steps, --batch-size and --window must be positive")
    if args.out_dir is None:
        args.out_dir = f"checkpoints/grpo-{args.env_id}"
    return args


def main():
    args = parse_args()
    set_seed(args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_rewards, eval_rewards = [], []
    recent = deque(maxlen=args.window)
    episodes = 0

    with gym.make(args.env_id) as env, gym.make(args.env_id) as eval_env:
        obs_dim = env.observation_space.shape[0]
        n_actions = int(env.action_space.n)
        agent = create_agent(obs_dim, n_actions, args.hidden_dim)
        reference = deepcopy(agent).eval().requires_grad_(False)
        optimizer = torch.optim.Adam(agent.parameters(), lr=args.lr)

        while args.max_episodes - episodes >= 2:
            size = min(args.group_size, args.max_episodes - episodes)
            seed = args.seed + 2 * len(train_rewards)
            scores, *data = forward_pass(env, agent, size, seed)
            loss, kl = update_policy(
                agent, reference, *data, optimizer, args.grpo_steps, args.epsilon,
                args.entropy_coef, args.beta, args.batch_size
            )
            episodes += size
            train_rewards.append(float(np.mean(scores)))
            eval_rewards.append(evaluate(eval_env, agent, seed=seed + 1))
            recent.append(eval_rewards[-1])
            mean_eval = float(np.mean(recent))
            print(f"ep {episodes:4d} | train {train_rewards[-1]:7.1f} | eval {recent[-1]:7.1f} | "
                  f"mean {mean_eval:7.1f} | loss {loss:.4f} | kl {kl:.4f}")
            if len(recent) == args.window and mean_eval >= args.reward_threshold:
                print(f"Solved at episode {episodes} (mean eval {mean_eval:.1f})")
                break

    torch.save(agent.state_dict(), out / "model.pt")
    config = vars(args) | {"obs_dim": obs_dim, "n_actions": n_actions,
                           "episodes_trained": episodes, "final_mean_eval": mean_eval}
    (out / "config.json").write_text(json.dumps(config, indent=2))
    save_reward_plot(train_rewards, eval_rewards, args.reward_threshold,
                     out / "rewards.png", k=args.window, xlabel="Group")
    print("Saved to", out)


if __name__ == "__main__":
    main()
