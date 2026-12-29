"""Speaking lessons for teams that talk. With points alone, their words stay random.

After every 128 steps, the agent goes through the pictures it just saw once more and learns what to say: nothing if it
saw nobody, and otherwise the word that already stands most clearly for where the rival was, or in Pong the ball. At
first, that is just one that players happen to say there a bit more often, but every lesson makes the difference larger.

Lessons only change how the agent picks its words, and points only change the rest, so neither disturbs the other.
"""
import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.distributions import MultiCategoricalDistribution

from .common import SIGHTS, WORDS

LEARNING_RATE = 0.01  # 40 times as high as in normal training, which is fine because it only changes the words
FADE = 0.998  # older words count 0.2% less with every step, because a word can change its meaning
TEMPERATURE = 3  # for lessons only, so a word that fits twice as often as another is said 2 ** 3 = 8 times as often


class OnlyButtons(MultiCategoricalDistribution):
    """What an agent chooses. The last row is the word, and learning from points leaves it out."""

    def log_prob(self, actions):
        return sum(row.log_prob(choice) for row, choice in zip(self.distribution[:-1], actions.unbind(dim=1)))

    def entropy(self):
        return sum(row.entropy() for row in self.distribution[:-1])


class SpeakingLessons(BaseCallback):
    options = WORDS

    def __init__(self):
        super().__init__()
        self.counts = np.ones((self.options, len(SIGHTS)))  # how often each word was said at each sight
        self.pictures = None

    def _on_training_start(self):
        policy = self.model.policy
        self.optimizer = torch.optim.Adam(policy.action_net.parameters(), lr=LEARNING_RATE)  # only the last layer
        policy.action_dist = OnlyButtons(self.model.action_space.nvec.tolist())

    def _on_rollout_start(self):
        if self.pictures is not None:  # after the normal training, because that changes the features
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
        """What the agent's own players see now. It is -1 for those who never talk."""
        return self.training_env.sights()[self.training_env.ours]

    def count(self, said, seen):
        speakers = seen >= 0
        np.add.at(self.counts, (said[speakers], seen[speakers]), 1)
        self.counts = np.maximum(self.counts * FADE, 1e-9)  # never 0, because we divide by it

    def best_words(self):
        """The word for each sight. All are different: left picks first, then the middle, then the right."""
        shares = self.counts / self.counts.sum(axis=1, keepdims=True)  # what players saw when they said each word
        words = [0]  # quiet, for seeing nobody
        for sight in (1, 2, 3):
            free = [word for word in range(self.options) if word not in words]
            words.append(max(free, key=lambda word: shares[word, sight]))
        return words

    def lesson(self):
        policy, words = self.model.policy, self.best_words()
        self.model.best_words = words  # saved with the agent, to show people what its words mean
        seen = np.concatenate(self.sights[:-1])  # the last one belongs to the next round
        correct = torch.as_tensor(np.array(words)[seen], device=policy.device)
        # Pictures with and without a rival count equally in total, or staying quiet would look best if rivals are rare.
        nobody = self.counts[:, 0].sum() / self.counts.sum()
        weight = np.where(seen == 0, 0.5 / nobody, 0.5 / (1 - nobody))
        weight = torch.as_tensor(weight, dtype=torch.float32, device=policy.device)
        order = np.random.permutation(np.flatnonzero(seen >= 0))  # without players who never talk
        for batch in torch.as_tensor(order).split(self.model.batch_size):
            with torch.no_grad():
                pictures = torch.as_tensor(self.pictures[batch], device=policy.device)
                features = policy.extract_features(pictures, policy.pi_features_extractor)
            logits = policy.action_net(features)[:, -self.options :] / TEMPERATURE  # the last ones are the words
            loss = (torch.nn.functional.cross_entropy(logits, correct[batch], reduction="none") * weight[batch]).mean()
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()


class PingLessons(SpeakingLessons):
    """For teams that ping. A ping always means a rival, so they only learn when to ping.

    Pings are hidden in training. Teams that saw them there hardly learned to turn to them, probably because a crate
    hides most pinged rivals. Players who only see them later do turn to them, because they are as white as a rival."""

    options = 2  # quiet or ping

    def _on_training_start(self):
        super()._on_training_start()
        self.training_env.set_attr("hide_pings", True)

    def best_words(self):
        return [0, 1, 1, 1]


LESSONS = {"talk": SpeakingLessons, "ping": PingLessons}  # by the last part of the game's name
