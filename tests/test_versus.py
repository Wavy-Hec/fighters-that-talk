"""versus.py: an agent against random buttons, a team against its muted self and against the silent one."""
import sys

import numpy as np
import pytest

import versus


class OnlyZero:
    """The choices in these games. Random players always pick 0 here, so the results are exact."""

    def __init__(self, rows=1):
        self.shape = (rows,)

    def sample(self):
        return [0] * self.shape[0]


class CountingGame:
    """Two matches, of 5 and 7 steps. Pressing 1 earns your team a point and costs the other team one."""

    num_envs = 8

    def __init__(self, rows=1):
        self.action_space = OnlyZero(rows)

    def reset(self):
        self.steps, self.said, self.scores = 0, [], np.zeros(8)
        return self.pictures()

    def pictures(self):
        return np.full((8, 84, 84, 4), 255, np.uint8)  # there is a word in everybody's picture

    def step(self, choices):
        self.steps += 1
        self.said.append(choices[:, 1:])
        pressed = choices[:, 0].reshape(2, 4)
        lead = pressed[:, 0] + pressed[:, 2] - pressed[:, 1] - pressed[:, 3]
        self.scores += np.stack([lead, -lead, lead, -lead], axis=1).reshape(-1)
        infos = [{} for _ in range(8)]
        for player in range(8):
            if self.steps % (5 if player < 4 else 7) == 0:
                infos[player]["episode"] = {"r": self.scores[player]}
                self.scores[player] = 0
        return self.pictures(), None, None, infos

    def close(self):
        pass


class Agent:
    """Always makes the same choice, and remembers what it saw."""

    def __init__(self, *choice):
        self.choice, self.seen = choice, []

    def predict(self, pictures):
        self.seen.append(pictures)
        return np.tile(self.choice, (len(pictures), 1)), None


@pytest.fixture
def run(tmp_path, monkeypatch, capsys):
    """Run versus.py with pretend agents and games. The first agent is the one to score."""

    def main(games, agents):
        for name in agents:
            (tmp_path / name).mkdir()
            (tmp_path / name / "agent.zip").touch()
        monkeypatch.setattr(versus.PPO, "load", lambda file: agents[file.parent.name])
        monkeypatch.setattr(versus, "open_games", lambda name, copies: games)
        monkeypatch.setattr(sys, "argv", ["versus.py", next(iter(agents)), "--games", "2", "--runs", str(tmp_path)])
        versus.main()
        return capsys.readouterr().out.splitlines()

    return main


def test_agent_plays_both_sides():
    scores = versus.play_against(CountingGame(), Agent(1), rivals=lambda pictures: np.zeros((8, 1), int))
    assert scores.tolist() == [10, 14]  # 2 players x 5 or 7 steps


def test_playing_its_muted_self():
    games, agent = CountingGame(rows=2), Agent(1, 5)
    assert versus.play_against(games, agent, versus.muted(agent)).tolist() == [0, 0], "both sides are equally good"
    # The team that talks has players 0 and 2 in the first match, and 1 and 3 in the second.
    assert (np.array(games.said)[:, :, 0] == [5, 0, 5, 0, 0, 5, 0, 5]).all()


@pytest.mark.parametrize("game, choice", [
    ("doom-2v2-talk", (1, 5)), ("doom-2v2-ping", (1, 1)), ("doom-2v2-told", (1,)),
])
def test_playing_the_silent_team(game, choice, run):
    games, agent, silent = CountingGame(rows=len(choice)), Agent(*choice), Agent(1)
    equal = "0 won, 2 drawn, 0 lost, +0.0 points per match"  # both always press 1
    muted = [] if game == "doom-2v2-told" else [f"{game} against itself, but muted: {equal}"]
    assert run(games, {game: agent, "doom-2v2": silent}) == [
        f"{game} against random buttons: 2 won, 0 drawn, 0 lost, +12.0 points per match",
        *muted,
        f"{game} against the silent team: {equal}",
    ]
    assert all(pictures[:, :8].any() for pictures in agent.seen)
    assert not any(pictures[:, :8].any() for pictures in silent.seen), "the silent team heard a word"
    assert all((pictures[:, 8:] == 255).all() for pictures in silent.seen), "but it has to see everything else"
    if game == "doom-2v2-talk":
        # The talking team has players 0 and 2 in the first match, and 1 and 3 in the second. Only they speak.
        assert (np.array(games.said)[:, :, 0] == [5, 0, 5, 0, 0, 5, 0, 5]).all()


def test_draw():
    class DrawnMatch(CountingGame):
        num_envs = 4

        def step(self, choices):
            # Adding up 0.05 + 0.1 - 0.15 does not give exactly 0 in a computer.
            return self.pictures(), None, None, [{"episode": {"r": 4e-9}}] * 4

    assert versus.play_against(DrawnMatch(), Agent(1), rivals=lambda pictures: np.zeros((4, 1), int)).tolist() == [0]


def test_one_try_per_copy():
    class TwoTries:
        """Two copies of a solo game. The first ends after 1 step and starts over, the second ends after 3."""

        num_envs = 2

        def reset(self):
            self.steps, self.score = 0, [0, 0]
            return np.zeros((2, 1))

        def step(self, buttons):
            self.steps += 1
            infos = [{}, {}]
            for copy, length in enumerate((1, 3)):
                self.score[copy] += buttons[copy]
                if self.steps % length == 0:
                    infos[copy] = {"episode": {"r": self.score[copy]}}
                    self.score[copy] = 0
            return np.full((2, 1), self.steps), None, None, infos

    # The buttons are worth 1, 2 and 3 points in turn. The copy that ends early must not get extra tries.
    assert versus.play(TwoTries(), lambda pictures: pictures[:, 0] + 1).tolist() == [1, 1 + 2 + 3]


def test_random_buttons_start_from_zero(run):
    class LikeAtari:
        """Atari games only start over after a real game over, so reset() can leave the old score standing."""

        num_envs, action_space, score, closed = 2, OnlyZero(), 0, False

        def reset(self):
            self.score = 0 if self.closed else self.score
            return np.zeros((2, 1))

        def step(self, buttons):
            self.score += buttons[0][0]
            return np.zeros((2, 1)), None, None, [{"episode": {"r": self.score}}] * 2

        def close(self):
            self.closed = True

    assert run(LikeAtari(), {"breakout": Agent(1)}) == [
        "breakout: 1.0 points on average over 2 tries, against 0.0 for random buttons"
    ]
