"""What every game shares: the agent only ever sees a small grey picture of the screen."""
import cv2
import gymnasium as gym
import numpy as np
from stable_baselines3.common.vec_env import VecEnv

PICTURE = gym.spaces.Box(0, 255, (84, 84, 1), np.uint8)
WORDS = 8  # what teammates can say: 7 words, plus 0 for staying quiet
SIGHTS = ("nowhere", "on the left", "in the middle", "on the right")  # where a player sees a rival, or Pong's ball


def shrink(screen):
    """Turn a colour screen into the 84x84 grey picture the agent sees."""
    grey = cv2.cvtColor(screen, cv2.COLOR_RGB2GRAY)
    return cv2.resize(grey, (84, 84), interpolation=cv2.INTER_AREA)[:, :, None]


def draw_word(picture, word):
    """Show a word as a white block in a black strip on top. Each word has its own place."""
    picture[:8] = 0
    if word:
        picture[2:7, word * 10 : word * 10 + 8] = 255


def read_word(picture):
    """The word that draw_word put in the newest of an agent's pictures."""
    lit = np.flatnonzero(picture[4, :, -1] > 127)
    return int(lit[0]) // 10 if len(lit) else 0


class TeamGame(VecEnv):
    """Matches of two against two or one against one, where one agent plays all players.

    These are the methods stable-baselines3 asks for. It splits a step in two: step_async takes the choices, and
    step_wait plays them and tells what happened.
    """

    render_mode = "rgb_array"

    def __init__(self, matches, choices, players=4):
        """The choices are how many options a player has in each row of buttons. A word is one more row."""
        super().__init__(matches * players, PICTURE, gym.spaces.MultiDiscrete(choices))
        self.players_per_match = players

    def step_async(self, actions):
        self.actions = np.asarray(actions)

    def get_attr(self, name, indices=None):
        return [getattr(self, name)] * self.num_envs

    def set_attr(self, name, value, indices=None):
        setattr(self, name, value)

    def env_method(self, name, *args, indices=None, **kwargs):
        return [getattr(self, name)(*args, **kwargs)] * self.num_envs

    def env_is_wrapped(self, wrapper, indices=None):
        return [False] * self.num_envs

    def close(self):
        pass
