# GRPO on LunarLander

**Group Relative Policy Optimization (GRPO)** trains a policy by comparing
several attempts at the same task. In this project, the lander starts from
the same initial conditions eight times. The policy samples different actions
on each flight, then learns from how each flight scored relative to the group.

The group's average score serves as the baseline. That lets the agent learn
without training a separate network, called a critic, to predict future rewards.

## How a flight becomes a training signal

The **actor** is a PyTorch network with two hidden layers of 64 units each.
It reads eight numbers describing the lander's position, velocity, angle,
angular velocity and leg contacts. It produces a score for each of four
actions — coast, fire the left engine, fire the main engine or fire the right
engine. During training, the agent converts those scores into probabilities
and samples an action at each step.

The agent plays a full group of flights before changing the actor's weights.
It resets the environment with the same seed for every flight in the group
and chooses a new seed for the next group.

### A four-flight example

Suppose four flights earn total rewards of −20, 20, 20 and 60. The group
mean is 20 and the population standard deviation is about 28.28. GRPO
converts each score into an **advantage** measuring how far it falls above
or below the group mean.

$$
A_i = \frac{R_i - \operatorname{mean}(R)}{\operatorname{std}(R) + 10^{-8}}
$$

Here, $R_i$ is the sum of all rewards on flight $i$, and $R$ contains the
scores for the whole group.

| Flight | Total reward | Advantage | Effect of the reward signal |
| --- | ---: | ---: | --- |
| 1 | −20 | −1.41 | Discourage the sampled actions |
| 2 | 20 | 0.00 | No preference |
| 3 | 20 | 0.00 | No preference |
| 4 | 60 | +1.41 | Encourage the sampled actions |

A score of 20 could earn a positive advantage in a weaker group or a negative
one in a stronger group. If every flight ties, all advantages are zero.
The small constant in the denominator prevents division by zero.

Every action on a flight receives the same advantage. This makes the feedback
simple, but it cannot tell the agent which individual maneuver saved a landing.
The code averages over steps within each flight before averaging over flights,
so a long flight carries the same weight as a short one.

## How the policy changes

The update in [algorithm.py](algorithm.py) combines three terms.

- **Clipped policy objective.** For each sampled action, GRPO divides its
  current probability by the probability recorded during the flight.
  With the default clipping setting, a positive advantage stops earning
  extra credit above a ratio of 1.2. A negative advantage stops earning
  extra credit below 0.8.
- **KL penalty.** A frozen copy of the initial actor serves as a reference
  throughout training. The penalty grows as the current action distribution
  moves away from that reference.
- **Entropy bonus.** The bonus encourages the actor to keep exploring
  multiple actions while it learns.

By default, Adam takes eight optimizer steps on each group. Each step
accumulates gradients in batches of 128 transitions across the entire group
before updating the weights.

## Train and evaluate

Run these commands from the repository root in an activated Python environment.

```bash
python -m pip install -r requirements.txt
python -m grpo.train
python -m grpo.evaluate --episodes 10 --video
```

Training runs for up to 1,500 flights. After each group, the agent flies once
on a separate seed, always choosing its most likely action. Training stops
early if the last 25 of these **greedy evaluations** average at least 140.

The training log reports the group's average reward as `train`, the latest
greedy score as `eval` and the rolling evaluation average as `mean`.
The separate evaluation command reports the mean and standard deviation
over ten greedy flights and records the first one.

The default output directory is `checkpoints/grpo-LunarLander-v3/`.
Training writes `model.pt`, `config.json` and `rewards.png`. Evaluation adds
`results.json` and, with `--video`, a replay under `videos/`.

### Try a short run

Use a separate directory to test two groups of four flights without
overwriting the default checkpoint.

```bash
python -m grpo.train --group-size 4 --max-episodes 8 --out-dir checkpoints/grpo-smoke
python -m grpo.evaluate --model-dir checkpoints/grpo-smoke --episodes 2
```

## Training options

| Option | Default | What it controls |
| --- | ---: | --- |
| `--group-size` | 8 | Flights compared under the same seed, with a minimum of two |
| `--grpo-steps` | 8 | Optimizer steps per group |
| `--batch-size` | 128 | Transitions processed at once during gradient accumulation |
| `--epsilon` | 0.2 | Width of the clipping interval on either side of 1 |
| `--beta` | 0.01 | Strength of the KL penalty |
| `--entropy-coef` | 0.01 | Strength of the exploration bonus |
| `--lr` | 0.001 | Adam learning rate |

Run `python -m grpo.train --help` for all options.

## Code guide

- [agent.py](agent.py) defines the actor network.
- [algorithm.py](algorithm.py) collects flights, computes advantages and updates the policy.
- [train.py](train.py) manages groups, evaluation, early stopping and checkpoints.
- [evaluate.py](evaluate.py) loads a checkpoint, scores the policy and records a replay.
- [test_algorithm.py](test_algorithm.py) checks advantages, clipping, group weighting and policy updates. Run it with `python -m unittest grpo.test_algorithm`.
