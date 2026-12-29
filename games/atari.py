"""The Atari games. Their files come with the ale-py package."""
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
    """Shows people the last two frames at once, because some games draw things only in every other one."""

    def reset(self, **options):
        self.screen, info = self.env.reset(**options)
        self.before = self.screen
        return self.screen, info

    def step(self, button):
        self.before = self.screen
        self.screen, *rest = self.env.step(button)
        return self.screen, *rest

    def render(self):
        # np.maximum would mix the colours of the two frames.
        brighter = self.before.sum(axis=2, keepdims=True) > self.screen.sum(axis=2, keepdims=True)
        return np.where(brighter, self.before, self.screen)


def make(title):
    # By default, a button sticks 25% of the time (repeat_action_probability), as in many papers.
    game = gym.make(f"ALE/{title}-v5", frameskip=1, repeat_action_probability=0.0, render_mode="rgb_array")
    # The usual setup: a step is 4 frames, and a lost life ends a try. clip_reward would turn every score into +1 or -1.
    return AtariWrapper(LastTwoFrames(Monitor(game)), clip_reward=False)


def make_multiplayer(file, mode):
    """A game for two or four players."""
    game = multi_agent_ale_py.ALEInterface()
    game.setFloat("repeat_action_probability", 0.0)
    game.loadROM(str(Path(ale_py.__file__).parent / "roms" / file))
    game.setMode(mode)
    game.reset_game()
    return game
