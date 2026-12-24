"""listen.py: how often does a different word change the next button?"""
import sys

import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecFrameStack

import listen
from games.common import WORDS, TeamGame, draw_word, read_word
from listen import Agent, reaction, swap_words, watch


class FakeAgent:
    """Says random words, and picks its button by a rule."""

    def __init__(self, rule):
        self.rule, self.dice = rule, np.random.default_rng(0)

    def predict(self, pictures):
        return np.stack([np.zeros(len(pictures), int), self.dice.integers(0, WORDS, len(pictures))], axis=1), None

    def chances(self, pictures):
        return np.eye(WORDS)[[self.rule(read_word(picture)) for picture in pictures]]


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


def listening(rule, steps=50):
    agent = FakeAgent(rule)
    return reaction(agent, *swap_words(watch(FakeGame(), agent, steps)))


def test_always_listening():
    assert listening(lambda word: word) == 1


def test_never_listening():
    assert listening(lambda word: 3) == 0


def test_sometimes_listening():
    # With 8 equally common words, 1 in 4 swaps changes silence into a word or back.
    assert 0.15 < listening(lambda word: int(word == 0), steps=400) < 0.35


def test_comparison_with_the_silent_team(tmp_path, monkeypatch, capsys):
    for game in ("doom-2v2", "doom-2v2-talk"):
        (tmp_path / game).mkdir()
        (tmp_path / game / "agent.zip").touch()
    # The talking team follows every word. The silent team only notices whether there is one, which is 1 swap in 4.
    follows, notices = FakeAgent(lambda word: word), FakeAgent(lambda word: int(word == 0))
    monkeypatch.setattr(listen, "Agent", lambda file: follows if file.parent.name.endswith("-talk") else notices)
    monkeypatch.setattr(listen, "open_games", lambda name, copies: FakeGame())
    monkeypatch.setattr(sys, "argv", ["listen.py", "doom-2v2-talk", "--runs", str(tmp_path)])
    listen.main()
    printed = capsys.readouterr().out.splitlines()
    assert "doom-2v2-talk" in printed[0] and "100.0%" in printed[0]
    assert "doom-2v2, which never heard a word" in printed[1] and 15 < float(printed[1].split()[-1].rstrip("%")) < 35


class SeveralButtons(TeamGame):
    """A game with a row of 3 buttons and a row of 2, like walking and shooting."""

    def __init__(self, talk):
        super().__init__(matches=1, choices=[3, 2], talk=talk)

    def reset(self):
        return np.zeros((4, 84, 84, 1), np.uint8)

    def step_wait(self):
        return self.reset(), np.zeros(4), np.zeros(4, bool), [{}] * 4

    def close(self):
        pass


@pytest.mark.parametrize("folder, talk", [("game-talk", True), ("game", False)])
def test_chances(folder, talk, tmp_path):
    ppo = PPO("CnnPolicy", VecFrameStack(SeveralButtons(talk), 4), n_steps=8, batch_size=8)
    ppo.save(tmp_path / folder / "agent.zip")
    pictures = np.random.default_rng(0).integers(0, 255, (300, 84, 84, 4), np.uint8)
    chances = Agent(tmp_path / folder / "agent.zip").chances(pictures)
    assert chances.shape == (300, 3 * 2)  # every combination of buttons, whatever word it says
    assert chances.sum(axis=1) == pytest.approx(1, abs=1e-5)
    rows = ppo.policy.get_distribution(ppo.policy.obs_to_tensor(pictures[:1])[0]).distribution
    walk, shoot = rows[0].probs[0].tolist(), rows[1].probs[0].tolist()
    assert chances[0] == pytest.approx([a * b for a in walk for b in shoot], abs=1e-5)
