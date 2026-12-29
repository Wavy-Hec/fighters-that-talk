"""Speaking lessons for teams that talk, so that their words mean something.

Points alone do not teach anybody to speak clearly, and the words stay random. So after every 128 steps, the agent
goes through everything it just saw once more. Words that tell best where it saw a rival, or the ball in Pong, become
more likely. Nobody decides which word means what. It starts with words that players happen to say a bit more often at
one sight than at another, and every lesson makes that difference larger.

Lessons only change how the agent chooses its words. Points change everything else: how it sees, moves and shoots, and
what it does when it hears a word. If points changed the words too, or lessons the eyes, each would disturb the other.
"""
import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.distributions import MultiCategoricalDistribution

from .common import SIGHTS, WORDS

LEARNING_RATE = 0.01  # how much a lesson changes: 40 times as much as normal training, but only words can suffer
FADE = 0.998  # with every step, all words from before count 0.2% less, because a word can change its meaning


class OnlyButtons(MultiCategoricalDistribution):
    """What an agent chooses, but for learning from points only the buttons count. The last row is the word."""

    def log_prob(self, actions):
        return sum(row.log_prob(choice) for row, choice in zip(self.distribution[:-1], actions.unbind(dim=1)))

    def entropy(self):
        return sum(row.entropy() for row in self.distribution[:-1])


class SpeakingLessons(BaseCallback):
    """Stable-Baselines3 calls the methods that start with _on while an agent trains."""

    options = WORDS  # what a player can say

    def __init__(self):
        super().__init__()
        self.counts = np.ones((self.options, len(SIGHTS)))  # how often each word was said at each sight
        self.pictures = None

    def _on_training_start(self):
        choices = self.model.policy.action_net  # the last layer: one row for every button, and one for every word
        self.trainer = torch.optim.Adam(choices.parameters(), lr=LEARNING_RATE)
        self.model.policy.action_dist = OnlyButtons(self.model.action_space.nvec.tolist())

    def _on_rollout_start(self):
        if self.pictures is not None:  # after the normal training, because that changes what the agent notices
            self.lesson()
        self.sights = [self._sights()]

    def _on_step(self):
        self.count(self.locals["actions"][:, -1].astype(int), self.sights[-1])
        self.sights.append(self._sights())
        return True

    def _on_rollout_end(self):
        buffer = self.model.rollout_buffer
        self.pictures = buffer.observations.reshape(-1, *buffer.obs_shape)

    def _on_training_end(self):
        self.lesson()  # on the last round
        self.pictures = None

    def _sights(self):
        """What the players see now, without those that an older version plays."""
        return self.training_env.sights()[self.training_env.ours]

    def count(self, said, seen):
        np.add.at(self.counts, (said, seen), 1)
        self.counts = np.maximum(self.counts * FADE, 1e-9)  # never 0, because we divide by it

    def what_words_tell(self):
        """For every word and sight: 1 if the word makes this sight twice as likely, and -1 if half as likely."""
        together = self.counts / self.counts.sum()
        by_chance = together.sum(axis=1, keepdims=True) * together.sum(axis=0, keepdims=True)
        return np.log2(together / by_chance).clip(-2, 2)

    def lesson(self):
        policy = self.model.policy
        seen = np.concatenate(self.sights[:-1])  # the last one belongs to the next round
        tells = torch.as_tensor(self.what_words_tell()[:, seen].T, dtype=torch.float32, device=policy.device)
        for some in torch.randperm(len(self.pictures)).split(self.model.batch_size):
            with torch.no_grad():  # the eyes stay as they are
                pictures = torch.as_tensor(self.pictures[some], device=policy.device)
                noticed = policy.extract_features(pictures, policy.pi_features_extractor)
            chances = policy.action_net(noticed)[:, -self.options :].softmax(dim=1)
            clearness = (chances * tells[some]).sum(dim=1).mean()
            self.trainer.zero_grad()
            (-clearness).backward()
            self.trainer.step()


class PingLessons(SpeakingLessons):
    """Lessons for teams that ping. What a ping means is fixed: there is a rival, on that side. So they only teach when
    to ping. The two cases, with a rival and without, count equally in total, however many pictures there are of each.

    While a team trains, nobody sees the pings. Afterwards players turn to them because they are as white as a rival.
    Teams that saw pings in training hardly did, probably because a crate hides most pinged rivals. So turning to them
    seldom paid off."""

    options = 2  # quiet or ping

    def _on_training_start(self):
        super()._on_training_start()
        self.training_env.set_attr("hide_pings", True)

    def what_words_tell(self):
        nowhere, *somewhere = self.counts.sum(axis=0) / self.counts.sum()  # how often players saw a rival there
        ping = np.array([-1 / nowhere] + [1 / sum(somewhere)] * 3)
        return np.stack([-ping, ping]) / 2


LESSONS = {"talk": SpeakingLessons, "ping": PingLessons}  # for the games that end like this
