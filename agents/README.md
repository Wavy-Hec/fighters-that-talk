# Trained teams

`play.py` uses these 2v2 Doom teams until you have trained your own. Each was trained for 300,000 steps. To film or test them, add `--runs agents`, for example `python versus.py doom-2v2-ping --runs agents`.

## What the words mean

The players in `doom-2v2-talk` came up with these words themselves. This is where they see a rival when they say them, counted over 43,000 moments:

| Word | Where they see a rival |
|---|---|
| `2` | on the left (78%) |
| `6` | in the middle (67%), sometimes on the left (22%) |
| quiet | in the middle (63%), sometimes on the left (16%) |
| `3` | on the right (61%), sometimes nowhere (32%) |
| `4` | nowhere (90%) |
| `1` `5` `7` | nowhere (99%) |

This team got a larger bonus for clear words than usual: `BONUS = 0.3` in [`games/clear_words.py`](../games/clear_words.py) instead of 0.1. That made its words clearer, but the team weaker. [`listen.py`](../listen.py) prints such a dictionary for your own team.

## Small copies

These agents are small copies that can only play: about 4 MB instead of 22. This makes one from an agent you trained, and overwrites the team that is here:

```python
from stable_baselines3 import PPO

agent = PPO.load("runs/doom-2v2-ping/agent.zip")
agent.policy.optimizer.state.clear()  # only needed to train further
agent.policy.half()  # half as many digits for every number in the network
agent._last_obs = agent._last_original_obs = None  # the last pictures it saw
agent.save("agents/doom-2v2-ping/agent.zip")
```
