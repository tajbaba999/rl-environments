import unittest
from copy import deepcopy

import gymnasium as gym
import torch

from grpo.agent import create_agent
from grpo.algorithm import (
    calculate_advantages, calculate_surrogate_loss, forward_pass, update_policy,
)


class GRPOTests(unittest.TestCase):
    def test_relative_rewards_and_ties(self):
        torch.testing.assert_close(calculate_advantages([1, 3]), torch.tensor([-1., 1.]))
        torch.testing.assert_close(calculate_advantages([2, 2]), torch.zeros(2))

    def test_clipping_in_both_directions(self):
        ratios = torch.tensor([2., 0.5, 2., 0.5])
        advantages = torch.tensor([1., -1., -1., 1.])
        result = calculate_surrogate_loss(torch.zeros(4), ratios.log(), 0.2, advantages)
        torch.testing.assert_close(result, torch.tensor([1.2, -0.8, -2., 0.5]))

    def test_group_and_update(self):
        torch.manual_seed(42)
        agent = create_agent(4, 2)
        reference = deepcopy(agent)
        with gym.make("CartPole-v1") as env:
            scores, *data = forward_pass(env, agent, 4, seed=42)
        states, actions, old_probs, advantages, weights = data
        # CartPole awards one point per step.
        lengths = list(map(int, scores))
        starts = torch.stack([s[0] for s in states.split(lengths)])
        torch.testing.assert_close(starts, starts[0].expand_as(starts))
        for w in weights.split(lengths):
            torch.testing.assert_close(w.sum(), torch.tensor(0.25))
        self.assertFalse(old_probs.requires_grad)
        optimizer = torch.optim.Adam(agent.parameters(), lr=0.001)
        update_policy(agent, reference, *data, optimizer, 2, 0.2, 0.01, 0.01, 16)
        self.assertTrue(all(p.grad is None for p in reference.parameters()))
        self.assertTrue(any(not torch.equal(p, q)
                            for p, q in zip(agent.parameters(), reference.parameters())))


if __name__ == "__main__":
    unittest.main()
