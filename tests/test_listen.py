"""listen.py: do teammates listen to each other? It swaps a word and sees whether the listener acts differently."""
import sys

import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecFrameStack

import listen
from games.common import WORDS, draw_word
from games.team_pong import TeamPong
from listen import Brain, how_much_they_listen, swap_words, watch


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

    def close(self):
        pass


def listening(rule, moves=50):
    brain = FakeBrain(rule)
    return how_much_they_listen(brain, *swap_words(watch(FakeGame(), brain, moves)))


def test_a_player_who_does_what_they_are_told_listens_completely():
    assert listening(lambda word: word) == 1


def test_a_player_who_ignores_the_words_does_not_listen_at_all():
    assert listening(lambda word: 3) == 0


def test_a_player_who_only_reacts_to_silence_listens_a_little():
    # With 8 equally common words, 1 in 4 swaps changes silence into a word or back.
    assert 0.15 < listening(lambda word: int(word == 0), moves=400) < 0.35


def test_a_team_that_never_heard_a_word_is_shown_the_same_pictures(tmp_path, monkeypatch, capsys):
    for game in ("doom-2v2", "doom-2v2-talk"):
        (tmp_path / game).mkdir()
        (tmp_path / game / "agent.zip").touch()
    # The talking team follows every word. The silent team only notices whether there is one, which is 1 swap in 4.
    follows, notices = FakeBrain(lambda word: word), FakeBrain(lambda word: int(word == 0))
    monkeypatch.setattr(listen, "Brain", lambda file: follows if file.parent.name.endswith("-talk") else notices)
    monkeypatch.setattr(listen, "open_games", lambda name, copies: FakeGame())
    monkeypatch.setattr(sys, "argv", ["listen.py", "doom-2v2-talk", "--runs", str(tmp_path)])
    listen.main()
    printed = capsys.readouterr().out.splitlines()
    assert "doom-2v2-talk" in printed[0] and "100.0%" in printed[0]
    assert "doom-2v2 " in printed[1] and 15 < float(printed[1].split()[-1].rstrip("%")) < 35


@pytest.mark.parametrize("talk", [True, False])
def test_a_real_brain_tells_buttons_from_words(talk, tmp_path):
    games = VecFrameStack(TeamPong(matches=1, talk=talk), 4)
    PPO("CnnPolicy", games, n_steps=8, batch_size=8).save(tmp_path / "agent.zip")
    chances = Brain(tmp_path / "agent.zip").button_chances(np.zeros((2, 84, 84, 4), np.uint8))
    assert chances.shape == (2, 3)  # Pong has 3 buttons and 8 words
