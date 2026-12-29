"""words.py: what players see when they say a word, and what their teammate does then."""
import re
import sys

import numpy as np
import pytest
from PIL import Image

import words
from games.common import WORDS
from words import draw, meaning, reaction, tile, told, watch


class FakeGame:
    """Player 0 sees nobody, player 1 a rival on the left, player 2 one in the middle. Player 3 only hears player 0."""

    num_envs, reactions = 4, {"turns": (0, 1), "shoots": (1, 1)}

    @property
    def unwrapped(self):
        return self

    def sights(self):
        return np.array([0, 1, 2, -1])

    def listens(self, player):
        return player == 3

    def heard_by(self, player):
        return self.words[0]

    def pictures(self):
        pictures = np.full((4, 84, 84, 4), 90, np.uint8)
        pictures[1:, 40:50, 10:20, -1] = 130  # in the newest of the four pictures
        return pictures

    def reset(self):
        self.words = np.zeros(4, int)
        return self.pictures()

    def step(self, choices):
        self.words = choices[:, -1]
        return self.pictures(), np.zeros(4), np.zeros(4, bool), [{}] * 4

    def close(self):
        pass


class FakeAgent:
    """Its players say these words, one row per step. They all shoot in every second step."""

    def __init__(self, rows):
        self.rows, self.steps = iter(rows), 0

    def predict(self, pictures):
        self.steps += 1
        return np.array([[0, self.steps % 2, word] for word in next(self.rows)]), None


def test_watch():
    agent = FakeAgent([[5, 1, 2, 9], [6, 3, 4, 9], [7, 0, 0, 9]])
    seen, sights, said, heard, pressed = watch(FakeGame(), agent, 3)
    assert seen.shape == (9, 84, 84) and [picture[45, 15] for picture in seen] == [90, 130, 130] * 3
    assert sights.tolist() == [0, 1, 2] * 3 and said.tolist() == [5, 1, 2, 6, 3, 4, 7, 0, 0]
    assert heard.tolist() == [0, 5, 6], "player 3 hears a word one step after player 0 says it"
    assert pressed[:, 1].tolist() == [1, 0, 1], "player 3 shoots in every second step"


def test_reaction():
    pressed = np.array([[1, 0, 0], [1, 1, 0], [2, 1, 0], [1, 1, 0]])
    assert reaction(pressed, FakeGame.reactions) == "turns 75%, shoots 75%"


def test_tile():
    seen, said = np.full((200, 84, 84), 100, np.uint8), np.tile([1, 2], 100)
    seen[said == 1, 40:50, 10:20] = 130  # word 1 is said when something light is on the left
    one, two = tile(seen, said, 1), tile(seen, said, 2)
    assert one.shape == (84, 84) and one.dtype == np.uint8
    assert one[45, 15] > 128 > two[45, 15]
    assert one[45, 60] == two[45, 60] == 128, "nothing changes there"


@pytest.mark.parametrize("brightness", [0, 128, 255])
def test_labels_are_readable_on_every_tile(brightness):
    picture = np.asarray(draw([np.full((84, 84), brightness, np.uint8)] * 3, ["quiet", "1", "2"]))
    assert picture.shape == (292, 3 * 252)
    assert picture[:40].max() == 255 and picture[:40].min() == 0 and (picture[40:] == brightness).all()


def test_how_much_words_tell():
    sights, dice = np.tile([0, 0, 0, 1, 2, 3], 1000), np.random.default_rng(0)
    clear, random = np.array([5, 1, 2, 7])[sights], dice.integers(WORDS, size=len(sights))
    assert told(sights, clear) == pytest.approx(1)
    assert 0 <= told(sights, random) < 0.01
    assert told(sights, np.full(len(sights), 3)) == pytest.approx(0)
    assert 0.2 < told(sights, np.where(dice.random(len(sights)) < 0.5, clear, random)) < 0.5
    assert told(np.zeros(9, int), dice.integers(WORDS, size=9)) == 0, "there was nothing to tell"


def test_meaning():
    assert meaning(np.array([0, 0])) == "100% nowhere"
    assert meaning(np.array([1, 1, 3, 1])) == "75% on the left, 25% on the right"


def test_what_it_prints(tmp_path, monkeypatch, capsys):
    file = tmp_path / "doom-crew-talk" / "agent.zip"
    file.parent.mkdir()
    file.touch()
    # Player 0 says 4 half of the time and is quiet otherwise. Player 2 says 7 only once, which is too rare to print.
    agent = FakeAgent([[4, 1, 7, 9]] + [[0, 1, 5, 9], [4, 1, 5, 9]] * 250)
    monkeypatch.setattr(words.PPO, "load", lambda file: agent)
    monkeypatch.setattr(words, "open_games", lambda name, copies: FakeGame())
    monkeypatch.setattr(words, "check_buttons", lambda *_: None)
    monkeypatch.setattr(sys, "argv", ["words.py", "doom-crew-talk", "--runs", str(tmp_path)])
    words.main()
    whose, *printed = capsys.readouterr().out.splitlines()
    assert whose.startswith("This is the agent in") and printed[:5] == [
        "what they say, where they see a rival then, and what their teammate does:",
        "  quiet (17%): 100% nowhere | turns 0%, shoots 100%",
        "  1 (33%): 100% on the left",
        "  4 (17%): 100% nowhere | turns 0%, shoots 0%",
        "  5 (33%): 100% in the middle",
    ]
    assert re.fullmatch(r"a word tells (99|100)% of where they see it", printed[5])
    picture = np.asarray(Image.open(file.with_name("words.png")))
    assert picture.shape == (292, 4 * 252), "one tile for each word in the list"
    assert picture[40 + 3 * 45, 3 * 15] < 128 < picture[40 + 3 * 45, 252 + 3 * 15], "quiet is darker there than 1"
