"""Atari classics. The game files come with the ale-py package, so there is nothing to download."""
import ale_py
import gymnasium as gym
from stable_baselines3.common.atari_wrappers import AtariWrapper
from stable_baselines3.common.monitor import Monitor

ale_py.ALEInterface.setLoggerMode(ale_py.LoggerMode.Error)
gym.register_envs(ale_py)

TITLES = {
    "pong": "Pong",
    "boxing": "Boxing",
    "breakout": "Breakout",
    "space-invaders": "SpaceInvaders",
    "ms-pacman": "MsPacman",
}


def make(title):
    """The agent earns the game's own points and picks a button 15 times a second."""
    # In many papers a button sticks 25% of the time (repeat_action_probability). Here it never does.
    game = gym.make(f"ALE/{title}-v5", frameskip=1, repeat_action_probability=0.0, render_mode="rgb_array")
    # The standard Atari setup: wait a random moment before every game, press fire at the start of every life, hold
    # each button for 4 frames, lay the last two frames over each other, shrink the picture, and treat losing a life
    # as the end of a try. Only one part is left out: turning every score into +1 or -1.
    return AtariWrapper(Monitor(game), clip_reward=False)
