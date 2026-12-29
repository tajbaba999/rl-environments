import argparse
import json
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi


def model_card(cfg, results, repo_id, replay):
    env = cfg["env_id"]
    return f"""---
library_name: pytorch
tags:
- reinforcement-learning
- grpo
- gymnasium
- {env}
---

# GRPO on {env}

This PyTorch actor uses Group Relative Policy Optimization. Each group
contains up to {cfg['group_size']} episodes with the same environment seed.
The policy learns from relative episode rewards with a clipped objective,
an entropy bonus and a KL penalty against the initial policy.

## Performance

- Training episodes — {cfg['episodes_trained']}
- Greedy evaluation over {results['episodes']} episodes starting at seed 0 —
  **{results['mean_reward']:.2f} ± {results['std_reward']:.2f}** (mean ± standard deviation)
- Final rolling evaluation mean — {cfg['final_mean_eval']:.2f}
  against a training target of {cfg['reward_threshold']:.2f}

![Training and evaluation rewards](rewards.png)

{f'[Watch the replay]({replay})' if replay else ''}

## Run the policy

Install PyTorch, Gymnasium with the environment dependencies and huggingface_hub.
Download the files with `hf download {repo_id} --local-dir grpo-model`.
Run this code inside the downloaded directory.

```python
import json
from pathlib import Path
import gymnasium as gym
import torch
from agent import create_agent

cfg = json.loads(Path("config.json").read_text())
actor = create_agent(cfg["obs_dim"], cfg["n_actions"], cfg["hidden_dim"])
actor.load_state_dict(torch.load("model.pt", map_location="cpu", weights_only=True))
actor.eval()
with gym.make(cfg["env_id"]) as env, torch.no_grad():
    state, _ = env.reset(seed=0)
    score = 0
    while True:
        action = actor(torch.tensor(state, dtype=torch.float32)).argmax().item()
        state, reward, terminated, truncated, _ = env.step(action)
        score += reward
        if terminated or truncated:
            break
    print(score)
```
"""


def main():
    parser = argparse.ArgumentParser(description="Upload a GRPO checkpoint to Hugging Face")
    parser.add_argument("--model-dir", type=Path, default="checkpoints/grpo-LunarLander-v3")
    parser.add_argument("--repo-id", help="Defaults to the signed-in user's grpo-<env-id>")
    parser.add_argument("--public", action="store_true", help="Create a public repository")
    parser.add_argument("--dry-run", action="store_true", help="Preview locally without uploading")
    args = parser.parse_args()
    folder = args.model_dir
    files = {name: folder / name for name in ("model.pt", "config.json", "results.json", "rewards.png")}
    files["agent.py"] = Path(__file__).with_name("agent.py")
    for path in files.values():
        if not path.is_file() or path.is_symlink():
            parser.error(f"Expected a regular file at {path}")
    cfg = json.loads(files["config.json"].read_text())
    results = json.loads(files["results.json"].read_text())
    if "episodes" not in results or files["results.json"].stat().st_mtime < files["model.pt"].stat().st_mtime:
        parser.error(f"Refresh scores with python -m grpo.evaluate --model-dir {folder} --video")
    replay = "videos/replay-episode-0.mp4"
    video = folder / replay
    if video.is_file() and not video.is_symlink() and video.stat().st_mtime >= files["model.pt"].stat().st_mtime:
        files[replay] = video
    else:
        replay = None

    api = HfApi()
    repo_id = args.repo_id
    if not repo_id:
        owner = "<username>" if args.dry_run else api.whoami()["name"]
        repo_id = f"{owner}/grpo-{cfg['env_id']}"
    card = model_card(cfg, results, repo_id, replay)
    if args.dry_run:
        print(card)
        print("Files:", "README.md", *files)
        return

    operations = [CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card.encode())]
    operations.extend(CommitOperationAdd(path_in_repo=name, path_or_fileobj=path)
                      for name, path in files.items())
    url = api.create_repo(repo_id, private=not args.public, exist_ok=True)
    api.create_commit(repo_id=repo_id, operations=operations,
                      commit_message=f"Upload GRPO policy for {cfg['env_id']}")
    print(url)


if __name__ == "__main__":
    main()
