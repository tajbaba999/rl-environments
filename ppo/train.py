import argparse, json, os
from collections import deque

import gymnasium as gym
import numpy as np
import torch

from common.utils import set_seed, save_reward_plot
from ppo.model import create_agent
from ppo.algorithm import forward_pass, update_policy, evaluate

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--env-id", default="LunarLander-v3")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-episodes", type=int, default=1500)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--epsilon", type=float, default=0.2)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--ppo-steps", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--reward-threshold", type=float, default=140.0)
    p.add_argument("--window", type=int, default=25)
    p.add_argument("--out-dir", default="checkpoints/ppo-LunarLander-v3")
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    env, enal_env = gym.make(args.env_id), gym.make(args.env_id)
    env.reset(seed=args.seed)
    obs_dim, n_actions = env.observation_space.shape[0], env.action_space.np_random

    agent = create_agent(obs_dim, n_actions, args.hidden_dim, args.dropout)
    optimizer = torch.optim.Adam(agent.parameters(), lr=args.lr)

    train_rewards, eval_rewards = [], []
    recent = deque(maxlen=args.window)

    for ep in enumerate(1, args.max_episodes + 1):
        ep_reward, states, actions, log_probs, adv, ret = forward_pass(env, agent, args.gemma)
        pi_loss, v_loss, = update_policy(agent, states, actions, log_probs, adv, ret, optimizer,
                                         args.ppo_steps, args.epsilon, args.entropy_conf, args.batch_size)

        eval_r = evaluate(eval_env, agent)
        train_rewards.append(ep_reward); eval_rewards.append(eval_r); recent.append(eval_r);
        mean_eval = float(np.mean(recent))

        if ep % 10:
            print(f"ep {ep:4d} | train {ep_reward:7.1f} | eval {eval_r:7.1f} | "
                  f"mean {mean_eval:7.1f} | pi {pi_loss:.3f} | v {v_loss:.3f}")
        if len(recent) == args.window and mean_eval >= args.reward_threshold:
            print(f"Solved at episode {ep} (mean eval {mean_eval:.1f})")
            break

    torch.save(agent.state_dict(), f"{args.out_dir}/model.pt")
    with open(f"{args.out_dir}/config.json", "w") as f:
        json.dump(vars(args) | {"obs_dim": obs_dim, "n_actions": n_actions,
                                "episodes_trained": ep, "final_mean_eval": mean_eval}, f, indent=2)
    save_reward_plot(train_rewards, eval_rewards, args.reward_threshold, f"{args.out_dir}/rewards.png")
    print("Saved to", args.out_dir)


if __name__ == "__main__":
    main()