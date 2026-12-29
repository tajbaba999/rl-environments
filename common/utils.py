import random
import numpy as np
import torch

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_reward_plot(train_rewards, eval_rewards, threshold, path, k=25, xlabel="Episode"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    smooth = np.convolve(eval_rewards, np.ones(k)/ k, mode="valid") if len(eval_rewards) >= k else eval_rewards
    plt.figure(figsize=(9, 4.5))
    plt.plot(train_rewards, alpha=0.25, label="train (raw)")
    plt.plot(smooth, label=f"eval ({k}-ep mean)")
    plt.axhline(threshold, color="red", linestyle="--", label=f"threshold {threshold}")
    plt.xlabel(xlabel); plt.ylabel("Reward"); plt.legend(); plt.tight_layout()
    plt.savefig(path, dpi=120); plt.close()