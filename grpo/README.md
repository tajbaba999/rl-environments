# GRPO for LunarLander

This implementation of Group Relative Policy Optimization trains a discrete
Gymnasium policy using total episode rewards. It defaults to LunarLander-v3.

## Run from the repository root

With the dependencies in `requirements.txt` installed, run

```bash
python -m grpo.train
python -m grpo.evaluate --episodes 10 --video
python -m unittest grpo.test_algorithm
```

Training saves `model.pt`, `config.json` and `rewards.png` under
`checkpoints/grpo-LunarLander-v3/`. Evaluation writes `results.json` and
optionally records the first greedy episode under `videos/`. For a custom
directory, pass the same path to training with `--out-dir` and evaluation
with `--model-dir`.

## How training works

1. The actor in `agent.py` samples actions for eight episodes starting from
   the same environment seed. The seed changes for each group.
2. In `algorithm.py`, each episode gets an advantage equal to its total
   reward minus the group mean, divided by the group standard deviation
   plus a small constant. Tied groups have zero reward advantage. The actor
   uses this signal at every step without a learned critic.
3. The clipped objective compares current action probabilities with those
   recorded during rollout. An entropy bonus encourages exploration and
   `--beta` controls the exact categorical KL penalty against a frozen copy
   of the initial actor. Set it to zero to disable the penalty.
4. Each episode contributes equally. Gradients accumulate in chunks of
   `--batch-size` transitions before each of `--grpo-steps` optimizer steps.
5. After each group, `train.py` evaluates greedily on a separate seed.
   Training stops when the last 25 evaluations average at least 140 or the
   budget of 1500 training episodes runs out. A final group can be smaller
   than `--group-size`. A single leftover episode is skipped.

Use `python -m grpo.train --help` for options. For a quick workflow check,
try `--max-episodes 8 --group-size 4 --out-dir checkpoints/grpo-smoke`.
