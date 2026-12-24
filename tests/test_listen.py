"""listen.py: do teammates listen to each other? It swaps a word and sees whether the listener acts differently."""
import numpy as np

from games.common import WORDS, draw_word
from listen import how_much_they_listen


def word_in(picture):
    """Read the word shown in the newest of the four pictures."""
    lit = np.flatnonzero(picture[4, :, -1])
    return lit[0] // 10 if len(lit) else 0


class FakeBrain:
    """Says whatever word is on its mind, and picks its button by a rule."""

    def __init__(self, rule):
        self.rule, self.dice = rule, np.random.default_rng(0)

    def predict(self, pictures):
        return np.stack([np.zeros(len(pictures), int), self.dice.integers(0, WORDS, len(pictures))], axis=1), None

    def button_chances(self, pictures):
        return np.eye(WORDS)[[self.rule(word_in(picture)) for picture in pictures]]


class FakeGame:
    """Four players who only ever see their teammate's last word."""

    num_envs = 4

    def show(self, words):
        pictures = np.full((4, 84, 84, 4), 90, np.uint8)
        for player, picture in enumerate(pictures):
            newest = picture[:, :, -1:].copy()
            draw_word(newest, words[player ^ 2])
            picture[:, :, -1:] = newest
        return pictures

    def reset(self):
        return self.show([0, 0, 0, 0])

    def step(self, actions):
        return self.show(actions[:, 1]), np.zeros(4), np.zeros(4, bool), [{}] * 4


def test_a_player_who_does_what_they_are_told_listens_completely():
    assert how_much_they_listen(FakeGame(), FakeBrain(lambda word: word), moves=50) == 1


def test_a_player_who_ignores_the_words_does_not_listen_at_all():
    assert how_much_they_listen(FakeGame(), FakeBrain(lambda word: 3), moves=50) == 0


def test_a_player_who_only_reacts_to_silence_listens_a_little():
    share = how_much_they_listen(FakeGame(), FakeBrain(lambda word: int(word == 0)), moves=400)
    assert 0.15 < share < 0.35  # with 8 equally common words, 1 in 4 swaps changes silence into a word or back
