"""Training against older versions of the agent.

An agent that only ever plays itself can forget how to beat old tricks. So in one of every four matches, the
rivals are an older version of it. All of these matches use the same version, and each time one of them ends,
a version is picked at random again.
"""
import random

import numpy as np
from stable_baselines3.common.policies import ActorCriticCnnPolicy
from stable_baselines3.common.vec_env import VecEnvWrapper

KEEP = 10  # how many older versions to keep


def remember(policy, steps, folder):
    """Save this version as a future rival, and delete the oldest one if there are too many."""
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
        self.folder = folder
        self.old = None  # the older version that is playing now
        matches = np.arange(games.num_envs).reshape(-1, games.players_per_match)  # the players' numbers, by match
        against_themselves, against_old = np.split(matches, [len(matches) - len(matches) // 4])
        # The older version takes turns: in 2v2, it plays players 0 and 2 in one match, 1 and 3 in the next.
        self.theirs = np.array([match[n % 2 :: 2] for n, match in enumerate(against_old)], int).reshape(-1)
        self.ours = np.setdiff1d(np.arange(games.num_envs), self.theirs)
        self.against_themselves = against_themselves.reshape(-1)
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
        points = getattr(self.venv, "own_points", points)  # in some games, players learn from their own hits
        if over[self.theirs].any():
            self._pick_rival()
        for player in self.against_themselves:  # these scores are always 0 on average, so leave them out
            infos[player].pop("episode", None)
        return self.pictures[self.ours], points[self.ours], over[self.ours], [infos[player] for player in self.ours]
