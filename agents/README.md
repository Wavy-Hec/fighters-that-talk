# Trained teams

`play.py` uses these 2v2 Doom teams until you have trained your own. Each was trained for 300,000 steps. To film or test them, add `--runs agents`, for example `python versus.py doom-2v2-ping --runs agents`.

They are small copies that can only play: about 4 MB instead of 22. This makes one from an agent you trained, and overwrites the team that is here:

```python
from stable_baselines3 import PPO

agent = PPO.load("runs/doom-2v2-ping/agent.zip")
agent.policy.optimizer.state.clear()  # only needed to train further
agent.policy.half()  # half as many digits for every number in the network
agent._last_obs = agent._last_original_obs = None  # the last pictures it saw
agent.save("agents/doom-2v2-ping/agent.zip")
```
