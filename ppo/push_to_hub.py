import json
from huggingface_hub import HfApi

REPO_ID = "tajbaba999/ppo-LunarLander-v3"
MODEL_DIR = "checkpoints/ppo-LunarLander-v3"

def main():
    cfg = json.load(open(f"{MODEL_DIR}/config.json"))
    res = json.load(open(f"{MODEL_DIR}/results.json"))
    card = f"""---
tags:
- reinforcement-learning
- deep-reinforcement-learning
- ppo
- {cfg['env_id']}
model-index:
- name: PPO
  results:
  - task:
      type: reinforcement-learning
    dataset:
      name: {cfg['env_id']}
      type: {cfg['env_id']}
    metrics:
    - type: mean_reward
      value: {res['mean_reward']:.2f} +/- {res['std_reward']:.2f}
---

# PPO on {cfg['env_id']} (from scratch, PyTorch)

Actor-critic PPO with clipped surrogate loss, entropy bonus and smooth-L1 value loss.

- Mean reward (10 greedy episodes): {res['mean_reward']:.2f} +/- {res['std_reward']:.2f}
- Episodes trained: {cfg['episodes_trained']}
- Code: https://github.com/tajbaba999/rl-enviorment/tree/main/ppo

![rewards](rewards.png)
"""
    open(f"{MODEL_DIR}/README.md", "w").write(card)

    api = HfApi()
    api.create_repo(REPO_ID, exist_ok=True)
    api.upload_folder(folder_path=MODEL_DIR, repo_id=REPO_ID,
                      commit_message="Upload PPO LunarLander-v3")
    print(f"https://huggingface.co/{REPO_ID}")


if __name__ == "__main__":
    main()
