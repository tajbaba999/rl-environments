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


def calculate_surrogate_loss(old_log_probs, new_log_probs, epilsion, advantages):
    ratio = torch.exp(new_log_probs - old_log_probs)
    s1 = ratio * advantages
    s2 = torch.clamp(ratio, 1 - epilsion, 1 + epilsion) * advantages
    return torch.min(s1, s2)

def calculate_loss(surrogate, entropy, entropy_coef, returns, value_pred):
    policy_loss = -(surrogate + entropy_coef * entropy).mean()
    value_loss = F.smooth_l1_loss(value_pred, returns)
    return policy_loss, value_loss


def forward_pass(env, agent, gamma):
    """Play one episode with the current policy and collect the data."""
    states, actions, log_probs, values, rewards = [], [], [], [], []
    state, _ = env.reset()
    agent.train()
    done, ep_reward = False, 0.0

    while not done:
        s = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            logits, value = agent(s)
        dist = Categorical(logits=logits)
        action = dist.sample()

        state, reward, terminated, truncated, _ = env.step(action.item())
        done = terminated or truncated

        states.append(s)
        actions.append(action)
        log_probs.append(dist.log_prob(action))
        values.append(value)
        rewards.append(reward)
        ep_reward += reward

    states = torch.cat(states)
    actions = torch.cat(actions)
    log_probs = torch.cat(log_probs)
    values = torch.cat(values).unsqueeze(-1)

    returns = calculate_returns(rewards, gamma)
    advantages = calculate_advantages(returns, values)
    return ep_reward, states, actions, log_probs, advantages, returns

def update_policy(agent, states, actions, old_log_probs, advantages, returns,
                  optimizer, ppo_steps, epilision, entropy_coef, batch_size, max_grad_norm=0.5):
    loader = DataLoader(TensorDataset(states, actions, old_log_probs, advantages, returns),
                        batch_size=batch_size, shuffle=True)
    for _ in range(ppo_steps):
        for s, a, old_lp, adv, ret in loader:
            logits, value_pred = agent(s)
            dist = Categorical(logits=logits)
            surrogate = calculate_surrogate_loss(old_lp, dist.log_prob(a), epilision, adv)
            policy_loss, value_policy = calculate_loss(surrogate, dist.entropy(), entropy_coef, ret, value_pred.squeeze(-1))
            optimizer.zero_grad()
            (policy_loss + value_loss).backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)
            optimizer.step()
    return policy_loss.item(), value_loss.item()


@torch.no_grad()
def evaluate(env, agent, seed=None):
    """One greedy episode (always takes the best action), dropout off."""
    agent.eval()
    state, _ = env.reset(seed=seed)
    done, total = False, 0.0
    while not done:
        logits, _ = agent(torch.as_tensor(state, dtype=torch.float32).unsqueeze(0))
        state, r, terminated, truncated, _ = env.step(logits.argmax(-1).item())
        done = terminated or truncated
        total += r
    return total