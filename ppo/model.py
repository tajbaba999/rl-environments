import torch.nn as nn

class BackBoneNetwork(nn.Module):
    def __init__(self, in_features, hidden_dim, out_features, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim), nn.ReLU(),  nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),  nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_features)
        )

    def forward(self, x):
        return self.net(x)


class ActorCritic(nn.Module):
    def __init__(self, actor, critic):
        super().__init__()
        self.actor = actor
        self.critic = critic

    def forward(self, state):
        return self.actor(state), self.critic(state)


def create_agent(obs_dim, n_actions, hidden_dim=64, dropout=0.0):
    actor = BackBoneNetwork(obs_dim, hidden_dim, n_actions, dropout)
    critic = BackBoneNetwork(obs_dim, hidden_dim, 1, dropout)
    return ActorCritic(actor, critic)