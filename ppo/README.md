# PPO — LunarLander

A small, from-scratch [PPO](https://arxiv.org/abs/1707.06347) (Proximal Policy
Optimization) agent that learns to land the ship in Gymnasium's
`LunarLander-v3`.

## How it works

![PPO data flow](dataflow.png)

The agent plays one full episode, remembers what happened, then uses that
experience to improve its policy. Repeat until it lands well.

1. **Environment** gives the agent a state (8 numbers: position, velocity, angle, legs) and a reward.
2. **Actor** (policy network) turns the 8 numbers into 4 action probabilities (do nothing / fire left / main / right engine) and picks one.
3. **Episode buffer** stores every state, action and reward from the episode.
4. After the episode, we compute **returns** `G` (discounted future reward) and **advantages** `A = G − V(s)`, where the **critic** predicts `V(s)`.
5. **PPO loss** compares the new policy to the old one with a clipped ratio (so updates stay small and stable), plus an entropy bonus and the critic's value loss.
6. **Adam** updates the weights over 8 passes in batches of 128, and the improved policy plays the next episode.

Training stops early once the average eval reward over the last 25 episodes
reaches the reward threshold.

## Files

| File | What it does |
|------|--------------|
| `model.py` | The networks. `BackBoneNetwork` is a 2-hidden-layer MLP; actor and critic share the shape. |
| `algorithm.py` | The PPO math: rollout (`forward_pass`), returns/advantages, clipped loss, `update_policy`, and `evaluate`. |
| `train.py` | Training loop + CLI. Saves `model.pt`, `config.json`, and a `rewards.png` plot. |
| `evaluate.py` | Loads a saved model, reports mean ± std reward, and can record a replay video. |

## Run it

Train (defaults: `LunarLander-v3`, 1500 episodes max):

```bash
python3 -m ppo.train
```

Evaluate a saved model, with a replay video:

```bash
python3 -m ppo.evaluate --video
```

Both take `--help` for the full list of options (learning rate, gamma, clip
epsilon, hidden size, etc.).

## Defaults

`gamma 0.99` · `clip epsilon 0.2` · `entropy coef 0.01` · `lr 1e-3` ·
`hidden 64` · `dropout 0.2` · `ppo steps 8` · `batch 128` ·
`solve threshold 140 (25-episode mean)`
