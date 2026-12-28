"""Atari classics. The game files come with the ale-py package, so there is nothing to download."""
from pathlib import Path

import ale_py
import gymnasium as gym
import multi_agent_ale_py
import numpy as np
from stable_baselines3.common.atari_wrappers import AtariWrapper
from stable_baselines3.common.monitor import Monitor

ale_py.ALEInterface.setLoggerMode(ale_py.LoggerMode.Error)
multi_agent_ale_py.ALEInterface.setLoggerMode("error")
gym.register_envs(ale_py)

TITLES = {
    "pong": "Pong",
    "boxing": "Boxing",
    "breakout": "Breakout",
    "space-invaders": "SpaceInvaders",
    "ms-pacman": "MsPacman",
    "kung-fu-master": "KungFuMaster",
    "donkey-kong": "DonkeyKong",
    "mario-bros": "MarioBros",
    "frogger": "Frogger",
}


class LastTwoFrames(gym.Wrapper):
    """Shows people the last two frames at once, because some games draw things only in every other one. In Frogger you
    would see either the frog or the cars in its lane."""

    def reset(self, **options):
        self.screen, info = self.env.reset(**options)
        self.before = self.screen
        return self.screen, info

    def step(self, button):
        self.before = self.screen
        self.screen, *rest = self.env.step(button)
        return self.screen, *rest

    def render(self):
        """The brighter one of the two for every pixel."""
        brighter = self.before.sum(axis=2, keepdims=True) > self.screen.sum(axis=2, keepdims=True)
        return np.where(brighter, self.before, self.screen)


def make(title):
    """The agent earns the game's own points and picks a button 15 times a second."""
    # In many papers a button sticks 25% of the time (repeat_action_probability). Here it never does.
    game = gym.make(f"ALE/{title}-v5", frameskip=1, repeat_action_probability=0.0, render_mode="rgb_array")
    # The standard Atari setup: wait a random moment before every game, press fire at the start of every life, hold
    # each button for 4 frames, lay the last two frames over each other, shrink the picture, and treat losing a life
    # as the end of a try. Only one part is left out: turning every score into +1 or -1.
    return AtariWrapper(LastTwoFrames(Monitor(game)), clip_reward=False)


def for_several(file, mode):
    """A game for two or four players. The mode is Atari's number for that version of it."""
    game = multi_agent_ale_py.ALEInterface()
    game.setFloat("repeat_action_probability", 0.0)
    game.loadROM(str(Path(ale_py.__file__).parent / "roms" / file))
    game.setMode(mode)
    game.reset_game()
    return game
