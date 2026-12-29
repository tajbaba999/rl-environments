import torch.nn as nn
from torch.distributions import Categorical

class Actor(nn.Module):
    def __init__(self, obs_diim, n_actions, hiddem_dim=64):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(obs_diim, hiddem_dim),
            nn.Tanh(),
            nn.Linear(hiddem_dim, hiddem_dim),
            nn.Tanh(),
            nn.Linear(hiddem_dim, n_actions)
        )

    def forward(self, state):
        return self.net(state)

    def get_distribution(self, state):
        logits = self.forward(state)
        return Categorical(logits=logits)