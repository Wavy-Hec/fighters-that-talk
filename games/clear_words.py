"""A bonus in training for words that mean something.

Without it nobody earns anything by speaking clearly, and the words stay random. The bonus is about where a player
sees a rival, or the ball in Pong. A word earns points if it tells that better than the usual words at that sight, and
loses points if it tells it worse. So it matters what players say, and hardly where they look. Which word means what
is up to them.
"""
import numpy as np
from stable_baselines3.common.vec_env import VecEnvWrapper

from .common import SIGHTS, WORDS

BONUS = 0.1  # points for every bit that a word tells more. One bit makes the right answer twice as likely.
FADE = 0.998  # with every step, all words from before count this much less, because a word can change its meaning


class ClearWords(VecEnvWrapper):
    """Adds the bonus to the points. The scores were counted before that, so they leave it out."""

    def __init__(self, games):
        super().__init__(games)
        self.counts = np.ones((WORDS, len(SIGHTS)))  # how often each word was said at each sight

    def reset(self):
        return self.venv.reset()

    def step_async(self, choices):
        self.said = np.asarray(choices)[:, -1]
        self.seen = self.venv.unwrapped.sights()  # what they saw when they said it
        self.venv.step_async(choices)

    def step_wait(self):
        pictures, points, over, infos = self.venv.step_wait()
        return pictures, points + self.bonus(self.said, self.seen), over, infos

    def bonus(self, said, seen):
        together = self.counts / self.counts.sum()
        by_chance = together.sum(axis=1, keepdims=True) * together.sum(axis=0, keepdims=True)
        bits = np.log2(together / by_chance).clip(-2, 2)  # what each word tells about each sight
        usual = (bits * self.counts).sum(axis=0) / self.counts.sum(axis=0)  # and what they usually tell about it
        np.add.at(self.counts, (said, seen), 1)
        self.counts = np.maximum(self.counts * FADE, 1e-9)  # never 0, because we divide by it
        return (BONUS * (bits[said, seen] - usual[seen])).astype(np.float32)
