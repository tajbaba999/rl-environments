import torch.nn as nn


def create_agent(obs_dim, n_actions, hidden_dim=64):
    """Return action logits. Sampling supplies exploration without dropout."""
    return nn.Sequential(
        nn.Linear(obs_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, n_actions),
    )
