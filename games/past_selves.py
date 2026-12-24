"""Practising against older versions of yourself.

A team that only ever plays its newest self can forget how to beat tricks it used to know. So in one of
every four matches, the rivals are an older version of the agent. These matches all play the same older
version, and another one is picked at random each time one of them ends.
"""
import random

import numpy as np
from stable_baselines3.common.policies import ActorCriticCnnPolicy
from stable_baselines3.common.vec_env import VecEnvWrapper

KEEP = 10  # how many older versions to keep


def remember(policy, steps, folder):
    """Save today's version as a future rival, and forget the oldest one if there are too many."""
    folder.mkdir(parents=True, exist_ok=True)
    policy.save(folder / "new")  # it only gets its real name once it is complete, in case training is stopped now
    (folder / "new").replace(folder / f"{steps}.zip")
    for file in sorted(folder.iterdir(), key=lambda file: int(file.stem))[:-KEEP]:
        file.unlink()


class PastSelves(VecEnvWrapper):
    """Lets an older version play one team in some of the matches, and hides those players from the trainer.

    They have to be hidden, because the trainer can only learn from buttons it pressed itself.
    """

    def __init__(self, games, folder):
        super().__init__(games)
        self.folder, self.old = folder, None
        matches = np.arange(games.num_envs).reshape(-1, 4)
        against_old = matches[len(matches) - len(matches) // 4 :]
        # The older version takes turns: the red team (players 0 and 2) in one match, the blue team in the next.
        self.theirs = np.array([match[n % 2 :: 2] for n, match in enumerate(against_old)], int).reshape(-1)
        self.ours = np.setdiff1d(np.arange(games.num_envs), self.theirs)
        self.num_envs = len(self.ours)

    def _pick_rival(self):
        files = list(self.folder.glob("*.zip"))
        self.old = ActorCriticCnnPolicy.load(random.choice(files)) if files else None

    def reset(self):
        self._pick_rival()
        self.pictures = self.venv.reset()
        return self.pictures[self.ours]

    def step_async(self, buttons):
        # Until there is an older version, the rivals press random buttons.
        everyone = np.array([self.venv.action_space.sample() for _ in range(self.venv.num_envs)])
        everyone[self.ours] = buttons
        if self.old and len(self.theirs):
            everyone[self.theirs] = self.old.predict(self.pictures[self.theirs])[0]
        self.venv.step_async(everyone)

    def step_wait(self):
        self.pictures, points, over, infos = self.venv.step_wait()
        if over[self.theirs].any():
            self._pick_rival()
        return self.pictures[self.ours], points[self.ours], over[self.ours], [infos[player] for player in self.ours]
