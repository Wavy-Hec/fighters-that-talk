"""Doom levels made for learning agents. The free Freedoom art comes with the vizdoom package."""
import gymnasium as gym
import numpy as np
import vizdoom.gymnasium_wrapper  # noqa: F401 (importing it adds the Doom levels to gymnasium)
from stable_baselines3.common.monitor import Monitor

from .common import PICTURE, shrink

LEVELS = {
    "doom-basic": "VizdoomBasic-v1",
    "doom-defend": "VizdoomDefendCenter-v1",
    "doom-corridor": "VizdoomDeadlyCorridor-v1",
    "doom-health": "VizdoomHealthGathering-v1",
    "doom-deathmatch": "VizdoomDeathmatch-v1",
}
TICS = 4  # each button is held for 4 of Doom's 35 tics per second


class Doom(gym.Wrapper):
    """The agent sees the screen, presses one button at a time, and earns the level's own points."""

    def __init__(self, level, smooth=False):
        # Skipping straight to the 4th tic is fastest. For recordings we draw every tic instead.
        self.repeat = TICS if smooth else 1
        super().__init__(gym.make(level, frame_skip=TICS // self.repeat, render_mode="rgb_array"))
        self.observation_space = PICTURE
        # Deathmatch also has mouse-style controls. We leave the mouse still and use the buttons.
        self.has_mouse = isinstance(self.env.action_space, gym.spaces.Dict)
        if self.has_mouse:
            self.mouse_still = np.zeros(self.env.action_space["continuous"].shape, np.float32)
            self.action_space = self.env.action_space["binary"]
        self.frames = []

    def reset(self, **options):
        seen, info = self.env.reset(**options)
        self.frames = [seen["screen"]]
        self.picture = shrink(seen["screen"])
        return self.picture, info

    def step(self, button):
        if self.has_mouse:
            button = {"binary": button, "continuous": self.mouse_still}
        points, self.frames = 0.0, []
        for _ in range(self.repeat):
            seen, earned, over, out_of_time, info = self.env.step(button)
            points += earned
            if over or out_of_time:
                break  # the screen goes blank once a try has ended, so keep the last real picture
            self.frames.append(seen["screen"])
            self.picture = shrink(seen["screen"])
        # Doom says "over" at the time limit too. Only dying or winning should count as a real
        # ending, or the agent learns that surviving to the end is as bad as being killed.
        return self.picture, points, over and not out_of_time, out_of_time, info


def make(level, smooth=False):
    return Monitor(Doom(level, smooth))
