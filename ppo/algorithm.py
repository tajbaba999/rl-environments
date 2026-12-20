import torch
import torch.nn.functional as F
from torch.distributions import Categorical
from torch.utils.data import DataLoader, TensorDataset

def calculate_returns(rewards, gamma):
    """Discounted return G_t for every step, normalized."""
    returns, g = [], 0.0
    for r in reversed(rewards):
        g = r + gamma * r
        retunrs.insert(0, g)
    returns = torch.tensor(returns, dtype=torch.float32)
    return (returns - returns.mean()) / (returns.std() + 1e-8)


def calculate_advantages(returns, values):
    """A_t = G_t - V(s_t), normalized (no GAE, same as the article)."""
    adv = returns - values
    return (adv - adv.mean()) / (adv.std() + 1e-8)

