"""One in four matches is against an older version of the agent, so that it does not forget how to beat old tricks."""
import random

import numpy as np
from stable_baselines3.common.policies import ActorCriticCnnPolicy
from stable_baselines3.common.vec_env import VecEnvWrapper

KEEP = 10  # older versions


def remember(policy, steps, folder):
    """Save this version as a future rival, and only keep the newest ones."""
    folder.mkdir(parents=True, exist_ok=True)
    policy.save(folder / "new")  # renamed once it is complete, in case training is stopped now
    (folder / "new").replace(folder / f"{steps}.zip")
    for file in sorted(folder.glob("*.zip"), key=lambda file: int(file.stem))[:-KEEP]:
        file.unlink()


class PastSelves(VecEnvWrapper):
    """Hides the players of the older version from the trainer, which can only learn from buttons it pressed itself."""

    def __init__(self, games, folder):
        super().__init__(games)
        self.folder = folder
        self.old = None  # the older version that is playing now
        matches = np.arange(games.num_envs).reshape(-1, games.players_per_match)  # one row of players per match
        against_themselves, against_old = np.split(matches, [len(matches) - len(matches) // 4])
        # In 2v2, the older version plays players 0 and 2 in one match, and 1 and 3 in the next.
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
        pressed = np.array([self.venv.action_space.sample() for _ in range(self.venv.num_envs)])
        pressed[self.ours] = buttons
        if self.old and len(self.theirs):
            pressed[self.theirs] = self.old.predict(self.pictures[self.theirs])[0]
        self.venv.step_async(pressed)

    def step_wait(self):
        self.pictures, points, over, infos = self.venv.step_wait()
        points = getattr(self.venv, "own_points", points)  # in some games, players learn from their own hits
        if over[self.theirs].any():
            self._pick_rival()
        for player in self.against_themselves:  # these scores are always 0 on average, so leave them out
            infos[player].pop("episode", None)
        return self.pictures[self.ours], points[self.ours], over[self.ours], [infos[player] for player in self.ours]
