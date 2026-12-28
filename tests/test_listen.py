"""listen.py: how often does a different word change the next button?"""
import re
import sys

import numpy as np
import pytest
from PIL import Image
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecFrameStack

import listen
from games.common import WORDS, TeamGame, draw_word, read_word
from listen import Agent, dictionary, draw, meaning, reaction, swap_words, told, watch


class FakeAgent:
    """Says random words, and picks its button by a rule."""

    def __init__(self, rule, options=WORDS):
        self.rule, self.options, self.dice = rule, options, np.random.default_rng(0)

    def predict(self, pictures):
        words = self.dice.integers(0, self.options, len(pictures))
        return np.stack([np.zeros(len(pictures), int), words], axis=1), None

    def chances(self, pictures):
        return np.eye(WORDS)[[self.rule(read_word(picture)) for picture in pictures]]


class FakeGame:
    """Four players whose picture only shows their teammate's last word. Player 0 never sees a rival, player 1 always
    sees one on the left, player 2 in the middle and player 3 on the right."""

    num_envs = 4

    @property
    def unwrapped(self):
        return self

    def sights(self):
        return np.arange(4)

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
    seen, _, _ = watch(FakeGame(), agent, steps)
    return reaction(agent, *swap_words(seen))


def test_always_listening():
    assert listening(lambda word: word) == 1


def test_never_listening():
    assert listening(lambda word: 3) == 0


def test_sometimes_listening():
    # With 8 equally common words, 1 in 4 swaps changes silence into a word or back.
    assert 0.15 < listening(lambda word: int(word == 0), steps=400) < 0.35


def test_watch_pairs_pictures_with_words():
    class Echo(FakeAgent):
        def predict(self, pictures):
            words = [(read_word(picture) + 1) % WORDS for picture in pictures]  # always one more than it hears
            return np.stack([np.zeros(4, int), words], axis=1), None

    seen, sights, said = watch(FakeGame(), Echo(None), 20)
    assert len(seen) == len(said) == 4 * 20 and sights.tolist() == [0, 1, 2, 3] * 20
    assert said.tolist() == [(read_word(picture) + 1) % WORDS for picture in seen]


def test_dictionary():
    seen, said = np.full((200, 84, 84, 4), 100, np.uint8), np.tile([1, 2], 100)
    seen[said == 1, 40:50, 10:20, -1] = 130  # word 1 is said when something light is on the left
    tiles = dictionary(seen, said, WORDS)
    assert tiles.shape == (WORDS, 84, 84) and tiles.dtype == np.uint8
    assert tiles[1, 45, 15] > 128 > tiles[2, 45, 15]
    assert (tiles[1:3, 45, 60] == 128).all(), "nothing special happens there"
    assert (tiles[3:] == 128).all(), "nobody said these words"


@pytest.mark.parametrize("brightness", [0, 128, 255])
def test_labels_are_readable_on_every_tile(brightness):
    picture = np.asarray(draw(np.full((4, 84, 84), brightness, np.uint8), ["1 (5%)"] * 4))
    assert picture[:40].max() == 255 and picture[:40].min() == 0 and (picture[40:] == brightness).all()


def test_words_that_are_hardly_ever_said_are_left_out(tmp_path, monkeypatch, capsys):
    file, agent = tmp_path / "doom-2v2-talk" / "agent.zip", FakeAgent(lambda word: word)
    file.parent.mkdir()
    file.touch()
    said = iter([[1, 1, 1, 7]] + [[1, 1, 5, 5]] * 499)
    agent.predict = lambda pictures: (np.stack([np.zeros(4, int), next(said)], axis=1), None)
    monkeypatch.setattr(listen, "Agent", lambda file: agent)
    monkeypatch.setattr(listen, "open_games", lambda name, copies: FakeGame())
    monkeypatch.setattr(sys, "argv", ["listen.py", "doom-2v2-talk", "--runs", str(tmp_path)])
    listen.main()
    printed = capsys.readouterr().out
    assert "  1 (50%): " in printed and "  5 (50%): " in printed and "  7 (0%)" not in printed
    tiles = np.asarray(Image.open(file.with_name("words.png")))
    # Under each label, only the strip with the word ever changes in this game.
    strips = tiles[40 : 40 + 24], tiles[292 + 40 : 292 + 40 + 24]
    assert (strips[0][:, 252 : 2 * 252] != 128).any() and (strips[1][:, 252 : 2 * 252] != 128).any(), "words 1 and 5"
    assert (strips[1][:, 3 * 252 :] == 128).all(), "the tile of word 7 stays empty"


def test_how_much_words_tell():
    sights, dice = np.tile([0, 0, 0, 1, 2, 3], 1000), np.random.default_rng(0)
    clear, random = np.array([5, 1, 2, 7])[sights], dice.integers(WORDS, size=len(sights))
    assert told(sights, clear) == pytest.approx(1)
    assert 0 <= told(sights, random) < 0.01
    assert told(sights, np.full(len(sights), 3)) == pytest.approx(0)
    assert 0.2 < told(sights, np.where(dice.random(len(sights)) < 0.5, clear, random)) < 0.5
    assert told(np.zeros(9, int), dice.integers(WORDS, size=9)) == 0, "there was nothing to tell"


def test_meaning():
    sights, said = np.array([0, 0, 1, 1, 1, 3, 2]), np.array([4, 4, 5, 5, 5, 5, 0])
    assert meaning(sights, said, 4) == "100% nowhere"
    assert meaning(sights, said, 5) == "75% on the left, 25% on the right"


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
    assert Image.open(tmp_path / "doom-2v2-talk" / "words.png").size == (4 * 252, 2 * 292)
    printed = capsys.readouterr().out.splitlines()[1:]  # the first line says which agent this is
    assert "doom-2v2-talk: a different word" in printed[0] and "100.0%" in printed[0]
    assert "doom-2v2, which never" in printed[1] and 15 < float(printed[1].split()[-1].rstrip("%")) < 35
    assert printed[2] == "what they say, and where they see a rival then:"
    words = [re.fullmatch(r"  (\w+) \((\d+)%\): (\d+% [a-z ]+(, )?){1,4}", line) for line in printed[3:11]]
    assert [word[1] for word in words] == ["quiet", *"1234567"] and 95 < sum(int(word[2]) for word in words) < 105
    assert re.fullmatch(r"a word tells [0-3]% of that \(.*\)", printed[11])


def test_pings(tmp_path, monkeypatch, capsys):
    file = tmp_path / "doom-2v2-ping" / "agent.zip"
    file.parent.mkdir()
    file.touch()
    monkeypatch.setattr(listen, "Agent", lambda file: FakeAgent(lambda word: word, options=2))
    monkeypatch.setattr(listen, "open_games", lambda name, copies: FakeGame())
    monkeypatch.setattr(sys, "argv", ["listen.py", "doom-2v2-ping", "--runs", str(tmp_path)])
    listen.main()
    printed = capsys.readouterr().out.splitlines()[1:]
    assert "doom-2v2-ping: a different ping" in printed[0] and "100.0%" in printed[0]
    assert printed[1].endswith("python train.py doom-2v2"), "a team only compares with a silent one from its own folder"
    quiet, ping = [re.match(rf"  {name} \((\d+)%\): ", line)[1] for name, line in zip(["quiet", "ping"], printed[3:])]
    assert 99 <= int(quiet) + int(ping) <= 101 and printed[5].startswith("a ping tells")
    assert Image.open(file.with_name("words.png")).size == (2 * 252, 292)


class SeveralButtons(TeamGame):
    """A game with a row of 3 buttons and a row of 2, like walking and shooting."""

    def __init__(self, says):
        super().__init__(matches=1, choices=[3, 2, *says])

    def reset(self):
        return np.zeros((4, 84, 84, 1), np.uint8)

    def step_wait(self):
        return self.reset(), np.zeros(4), np.zeros(4, bool), [{}] * 4

    def close(self):
        pass


@pytest.mark.parametrize("folder, says", [("game-talk", [WORDS]), ("game-ping", [2]), ("game", [])])
def test_chances(folder, says, tmp_path):
    ppo = PPO("CnnPolicy", VecFrameStack(SeveralButtons(says), 4), n_steps=8, batch_size=8)
    ppo.save(tmp_path / folder / "agent.zip")
    pictures = np.random.default_rng(0).integers(0, 255, (300, 84, 84, 4), np.uint8)
    chances = Agent(tmp_path / folder / "agent.zip").chances(pictures)
    assert chances.shape == (300, 3 * 2)  # every combination of buttons, whatever word it says
    assert chances.sum(axis=1) == pytest.approx(1, abs=1e-5)
    rows = ppo.policy.get_distribution(ppo.policy.obs_to_tensor(pictures[:1])[0]).distribution
    walk, shoot = rows[0].probs[0].tolist(), rows[1].probs[0].tolist()
    assert chances[0] == pytest.approx([a * b for a in walk for b in shoot], abs=1e-5)
