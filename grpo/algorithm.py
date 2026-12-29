import torch
from torch.distributions import Categorical, kl_divergence


def calculate_advantages(scores):
    """Standardize total episode rewards within one group."""
    rewards = torch.as_tensor(scores, dtype=torch.float32)
    return (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-8)


@torch.no_grad()
def rollout(env, agent, seed):
    state, _ = env.reset(seed=seed)
    states, actions, log_probs = [], [], []
    score = 0.0
    while True:
        s = torch.tensor(state, dtype=torch.float32)
        dist = Categorical(logits=agent(s))
        action = dist.sample()
        states.append(s)
        actions.append(action)
        log_probs.append(dist.log_prob(action))
        state, reward, terminated, truncated, _ = env.step(action.item())
        score += reward
        if terminated or truncated:
            return score, torch.stack(states), torch.stack(actions), torch.stack(log_probs)


def forward_pass(env, agent, group_size, seed):
    """Reset the environment identically while sampling fresh actions each time."""
    if group_size < 2:
        raise ValueError("A group needs at least two episodes")
    agent.train()
    episodes = [rollout(env, agent, seed) for _ in range(group_size)]
    scores, states, actions, log_probs = zip(*episodes)
    lengths = torch.tensor([len(a) for a in actions])
    advantages = calculate_advantages(scores).repeat_interleave(lengths)
    # Average over steps within each episode, then over episodes.
    weights = (1.0 / (lengths * group_size)).repeat_interleave(lengths)
    return scores, torch.cat(states), torch.cat(actions), torch.cat(log_probs), advantages, weights


def calculate_surrogate_loss(old_log_probs, new_log_probs, epsilon, advantages):
    ratio = (new_log_probs - old_log_probs).exp()
    clipped = ratio.clamp(1 - epsilon, 1 + epsilon)
    return torch.minimum(ratio * advantages, clipped * advantages)


def update_policy(agent, reference, states, actions, old_log_probs, advantages, weights,
                  optimizer, grpo_steps, epsilon, entropy_coef, beta, batch_size,
                  max_grad_norm=0.5):
    """Accumulate minibatch gradients for one equally weighted group per step."""
    with torch.no_grad():
        reference_logits = reference(states)
    for _ in range(grpo_steps):
        optimizer.zero_grad()
        loss_total = kl_total = 0.0
        for start in range(0, len(states), batch_size):
            idx = slice(start, start + batch_size)
            dist = Categorical(logits=agent(states[idx]))
            surrogate = calculate_surrogate_loss(
                old_log_probs[idx], dist.log_prob(actions[idx]), epsilon, advantages[idx]
            )
            kl = kl_divergence(dist, Categorical(logits=reference_logits[idx]))
            loss = ((beta * kl - surrogate - entropy_coef * dist.entropy()) * weights[idx]).sum()
            loss.backward()
            loss_total += loss.item()
            kl_total += (kl.detach() * weights[idx]).sum().item()
        torch.nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)
        optimizer.step()
    return loss_total, kl_total


@torch.no_grad()
def evaluate(env, agent, seed=None):
    """Run one greedy episode."""
    agent.eval()
    state, _ = env.reset(seed=seed)
    total = 0.0
    while True:
        logits = agent(torch.as_tensor(state, dtype=torch.float32))
        state, reward, terminated, truncated, _ = env.step(logits.argmax().item())
        total += reward
        if terminated or truncated:
            return total
