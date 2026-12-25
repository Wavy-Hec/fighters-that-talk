# Trained teams

`play.py` uses these 2v2 Doom teams until you have trained your own. `doom-2v2-talk` was trained for 1,000,000 steps and the other two for 300,000, so its matches against `doom-2v2` are not a fair comparison. To film or test them, add `--runs agents`, for example `python versus.py doom-2v2-ping --runs agents`.

## What the words mean

The players in `doom-2v2-talk` came up with these words themselves. They use only two of the seven, and are quiet most of the time. This is where they see a rival when they say them, counted over 43,000 moments:

| Word | Where they see a rival |
|---|---|
| `7` | in the middle (69%), sometimes on the left (14%) or nowhere (13%) |
| `5` | on the right (59%), sometimes in the middle (22%) or nowhere (18%) |
| quiet | nowhere (86%) |

When they say something, a rival is in view 87% of the time. And when they see a rival, they say something about three times out of four.

[`listen.py`](../listen.py) prints such a dictionary for your own team.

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
