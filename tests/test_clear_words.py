"""The bonus in training for words that tell what their speaker sees."""
import numpy as np
import pytest
from stable_baselines3.common.vec_env import VecFrameStack, VecMonitor

from games import clear_words
from games.clear_words import ClearWords
from games.common import SIGHTS, WORDS, TeamGame

NOWHERE, LEFT, MIDDLE, RIGHT = range(len(SIGHTS))


class Looking(TeamGame):
    """Four players who see something new at every step, in a match that never ends."""

    def __init__(self):
        super().__init__(matches=1, choices=[2, WORDS])
        self.now = 0

    def sights(self):
        return np.full(4, self.now % len(SIGHTS))

    def reset(self):
        return np.zeros((4, 84, 84, 1), np.uint8)

    def step_wait(self):
        self.now += 1
        return self.reset(), np.ones(4, np.float32), np.zeros(4, bool), [{} for _ in range(4)]

    def close(self):
        pass


def practise(speak, steps=2000):
    """Let 32 players choose their words with `speak`, and return what they saw, what they said and their bonuses."""
    dice, words, kept = np.random.default_rng(0), ClearWords(Looking()), []
    for step in range(steps):
        sights = dice.choice(len(SIGHTS), 32, p=[0.55, 0.15, 0.2, 0.1])
        said = speak(sights, dice)
        bonus = words.bonus(said, sights)
        if step >= steps // 2:  # until then the counts are still settling
            kept.append((sights, said, bonus))
    return map(np.concatenate, zip(*kept))


@pytest.mark.parametrize("speak", [
    lambda sights, dice: dice.integers(WORDS, size=len(sights)),  # random words
    lambda sights, dice: np.full(len(sights), 3),  # always the same word
])
def test_words_without_a_meaning_earn_nothing(speak):
    _, _, bonus = practise(speak)
    assert abs(bonus).max() < 0.1 and abs(bonus.mean()) < 0.001


def sometimes_clear(sights, dice):
    """Half of the time, word 5 means nowhere, 6 left, 7 middle and 1 right. Otherwise the word is random."""
    clear, random = np.array([5, 6, 7, 1])[sights], dice.integers(WORDS, size=len(sights))
    return np.where(dice.random(len(sights)) < 0.5, clear, random)


def test_clear_words_earn_more_than_others():
    sights, said, bonus = practise(sometimes_clear)
    for sight, word in enumerate([5, 6, 7, 1]):
        saw = sights == sight
        assert bonus[saw & (said == word)].mean() > 0.05
        assert bonus[saw & (said != word)].mean() < -0.05


def test_no_sight_is_better_than_another():
    sights, _, bonus = practise(sometimes_clear)
    for sight in range(len(SIGHTS)):
        assert abs(bonus[sights == sight].mean()) < 0.02


def test_bonus_has_limits():
    """The rules page says so: at most 0.2 points for a clear word, and at most 0.4 off for an unclear one."""
    words, dice = ClearWords(Looking()), np.random.default_rng(0)
    for _ in range(3000):  # word 1 means nowhere. Rare sights have words of their own, but often get word 1 as well.
        seen = dice.choice(len(SIGHTS), 32, p=[0.97, 0.01, 0.01, 0.01])
        words.bonus(np.where(dice.random(32) < 0.9, 1, seen + 1), seen)
    clear, wrong = words.bonus(np.array([2, 2]), np.array([LEFT, NOWHERE]))
    assert 0.1 < clear <= 0.2 and -0.4 <= wrong < -0.1


def test_a_word_can_change_its_meaning():
    words, seen = ClearWords(Looking()), np.arange(32) % 4
    for meanings in ([5, 6, 7, 1], [6, 5, 7, 1]):  # words 5 and 6 swap
        for _ in range(3000):
            words.bonus(np.array(meanings)[seen], seen)
    assert words.counts[6, NOWHERE] > 100 * words.counts[6, LEFT]


def test_words_that_nobody_says_for_a_very_long_time(monkeypatch):
    monkeypatch.setattr(clear_words, "FADE", 0.5)  # so 1,500 steps are like 500,000
    words = ClearWords(Looking())
    for _ in range(1500):
        words.bonus(np.zeros(4, int), np.arange(4))
    for word in (0, 1):
        assert np.isfinite(words.bonus(np.full(4, word), np.arange(4))).all()


def test_bonus_is_for_what_they_saw_when_they_spoke_and_the_score_leaves_it_out(monkeypatch):
    def bonus(said, seen):
        noted.append((said.tolist(), seen.tolist()))
        return np.full(4, 7.0)

    games, noted = ClearWords(VecFrameStack(VecMonitor(Looking()), 4)), []
    monkeypatch.setattr(games, "bonus", bonus)
    games.reset()
    _, points, _, _ = games.step(np.array([[0, 1], [1, 2], [0, 3], [1, 0]]))
    assert noted == [([1, 2, 3, 0], [NOWHERE] * 4)], "after the step they already see something else"
    assert points.tolist() == [8.0] * 4  # 1 from the game and 7 for the word
    assert games.venv.venv.episode_returns.tolist() == [1.0] * 4
