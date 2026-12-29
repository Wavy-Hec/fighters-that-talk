"""What the games share: the small grey picture that agents see, and the base class for matches."""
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


def teammate_of(player):
    """In every match, players 0 and 2 are one team, and 1 and 3 the other."""
    return player + 2 if player % 4 < 2 else player - 2


class TeamGame(VecEnv):
    """Matches of two against two or one against one, where one agent plays all players."""

    render_mode = "rgb_array"

    def __init__(self, matches, choices, players=4):
        """The choices are how many options a player has in each row of buttons. A word is one more row."""
        super().__init__(matches * players, PICTURE, gym.spaces.MultiDiscrete(choices))
        self.players_per_match = players
        self.words = np.zeros(matches * players, int)  # what every player said last
        self.misled = np.zeros(matches * players, bool)  # these players hear what is meant for the next match

    def listens(self, player):
        """Whether words are meant for this player. In doom-crew-talk, only gunners hear them."""
        return True

    def heard_by(self, player):
        """What this player's teammate said last, unless the player is misled."""
        speaker = teammate_of(player)
        if self.misled[player]:
            speaker = (speaker + 4) % self.num_envs  # the same player in the next match
        return self.words[speaker]

    # Stable-Baselines3 asks for the methods below. Each game adds reset and step_wait, which plays the actions.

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
