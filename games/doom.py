"""Doom levels made for learning agents. The free Freedoom art comes with the vizdoom package."""
import signal

import gymnasium as gym
import numpy as np
import vizdoom.gymnasium_wrapper  # importing it adds the Doom levels to gymnasium
from gymnasium.wrappers import TransformAction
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


class MedkitPoints(gym.Wrapper):
    """Adds 1 point for every bit of health picked up. The health level itself pays the same for every moment
    alive, and the agent cannot see its health, so it never found out what medkits are for."""

    def reset(self, **options):
        seen, info = self.env.reset(**options)
        self.health = seen["gamevariables"][0]
        return seen, info

    def step(self, button):
        seen, points, over, out_of_time, info = self.env.step(button)
        before, self.health = self.health, seen["gamevariables"][0]
        return seen, points + max(0, self.health - before), over, out_of_time, info


class Doom(gym.Wrapper):
    """The agent sees the screen, and every step holds one button for 4 tics."""

    observation_space = PICTURE

    def __init__(self, game, repeat):
        super().__init__(game)
        self.repeat = repeat  # how often to press the button, if one press is shorter than a step

    def reset(self, **options):
        seen, info = self.env.reset(**options)
        self.frames = [seen["screen"]]
        self.picture = shrink(seen["screen"])
        return self.picture, info

    def step(self, button):
        points, self.frames = 0.0, []
        for _ in range(self.repeat):
            seen, earned, over, out_of_time, info = self.env.step(button)
            points += earned
            if over or out_of_time:
                break  # the screen goes blank once a try has ended, so keep the last real picture
            self.frames.append(seen["screen"])
            self.picture = shrink(seen["screen"])
        # Doom says "over" at the time limit too. Only dying or winning should count as a real ending, or the agent
        # learns that surviving to the end is as bad as being killed.
        return self.picture, points, over and not out_of_time, out_of_time, info


def make(level, smooth=False):
    """The agent presses one button at a time and earns the level's points."""
    signal.signal(signal.SIGTERM, signal.default_int_handler)  # "kill" works like Ctrl+C, so it also closes Doom
    # Holding a button for 4 tics in one go is fastest, but then Doom only draws the last one. A film needs them all,
    # so then every tic is a press of its own.
    tics, repeat = (1, TICS) if smooth else (TICS, 1)
    game = gym.make(level, frame_skip=tics, max_buttons_pressed=1, render_mode="rgb_array")
    if level == LEVELS["doom-health"]:
        game = MedkitPoints(game)
    if isinstance(game.action_space, gym.spaces.Dict):  # deathmatch also has a mouse, which we leave alone
        buttons, mouse = game.action_space["binary"], np.zeros(game.action_space["continuous"].shape, np.float32)
        game = TransformAction(game, lambda button: {"binary": button, "continuous": mouse}, buttons)
    return Monitor(Doom(game, repeat))
