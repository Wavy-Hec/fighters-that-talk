"""versus.py: how good is a 2v2 agent? It plays matches against random buttons."""
import sys

import numpy as np

import versus


class CountingGame:
    """Two matches, of 5 and 7 moves. Pressing 1 earns your team a point and costs the other team one."""

    num_envs = 8

    class action_space:
        sample = staticmethod(lambda: 0)  # "random" players always press 0 here, so the result is exact

    def reset(self):
        self.moves = 0
        return np.zeros((8, 1))

    def step(self, buttons):
        self.moves += 1
        pressed = np.asarray(buttons).reshape(2, 4)
        lead = pressed[:, 0] + pressed[:, 2] - pressed[:, 1] - pressed[:, 3]
        points = np.stack([lead, -lead, lead, -lead], axis=1).reshape(-1)
        return np.zeros((8, 1)), points, np.repeat([self.moves % 5 == 0, self.moves % 7 == 0], 4), [{}] * 8


class AlwaysPressesOne:
    def predict(self, pictures):
        return np.ones(len(pictures), int), None


def test_the_agent_gets_its_own_points_whichever_team_it_plays_for():
    points = versus.play_off(CountingGame(), AlwaysPressesOne(), rivals=lambda pictures: np.zeros(8, int))
    assert points.tolist() == [10, 14]  # 2 players x 5 or 7 moves


class TalkingGame(CountingGame):
    """The same, but every move is a button and a word."""

    class action_space:
        sample = staticmethod(lambda: [0, 0])

    def reset(self):
        self.said = []
        return super().reset()

    def step(self, moves):
        buttons, words = np.asarray(moves).T
        self.said.append(words)
        return super().step(buttons)

    def close(self):
        pass


class SaysFive:
    """A team that talks: always button 1 and word 5."""

    def predict(self, pictures):
        return np.tile([1, 5], (len(pictures), 1)), None


def test_a_talking_team_also_plays_the_team_that_cannot_talk(tmp_path, monkeypatch, capsys):
    for game in ("doom-2v2", "doom-2v2-talk"):
        (tmp_path / game).mkdir()
        (tmp_path / game / "agent.zip").touch()
    games = TalkingGame()
    monkeypatch.setattr(versus.PPO, "load", lambda file: SaysFive() if "talk" in file.parent.name else AlwaysPressesOne())
    monkeypatch.setattr(versus, "open_games", lambda name, copies: games)
    monkeypatch.setattr(sys, "argv", ["versus.py", "doom-2v2-talk", "--games", "2", "--runs", str(tmp_path)])
    versus.main()
    random_rivals, silent_rivals = capsys.readouterr().out.splitlines()
    assert "against random buttons: 2 won, 0 drawn, 0 lost, +12.0 points per match" in random_rivals
    assert "against doom-2v2, which cannot talk: 0 won, 2 drawn, 0 lost" in silent_rivals  # both always press 1
    # The talking team has players 0 and 2 in the first match, and 1 and 3 in the second. Only they speak.
    assert (np.array(games.said) == [5, 0, 5, 0, 0, 5, 0, 5]).all()


class DrawnMatch(CountingGame):
    """Red loses 5 health and then 10, and blue loses 15. That is a draw, but in a computer 0.05 + 0.1 - 0.15 is not 0."""

    num_envs = 4

    def step(self, buttons):
        self.moves += 1
        red = np.float32([-0.05, -0.1, 0.15][self.moves - 1])
        return np.zeros((4, 1)), np.array([red, -red, red, -red]), np.full(4, self.moves == 3), [{}] * 4


def test_a_draw_is_not_a_win():
    assert versus.play_off(DrawnMatch(), AlwaysPressesOne(), rivals=lambda pictures: np.zeros(4, int)).tolist() == [0]


class TwoTries:
    """Two copies of a solo game. The first ends after 1 move and starts over, the second ends after 3."""

    num_envs = 2

    def reset(self):
        self.moves, self.score = 0, [0, 0]
        return np.zeros((2, 1))

    def step(self, buttons):
        self.moves += 1
        infos = [{}, {}]
        for copy, length in enumerate((1, 3)):
            self.score[copy] += buttons[copy]
            if self.moves % length == 0:
                infos[copy] = {"episode": {"r": self.score[copy]}}
                self.score[copy] = 0
        return np.full((2, 1), self.moves), np.zeros(2), np.zeros(2, bool), infos


def test_every_copy_counts_one_full_try():
    # The buttons are worth 1, 2 and 3 points in turn. The copy that ends early must not get extra tries.
    assert versus.one_try_each(TwoTries(), lambda pictures: pictures[:, 0] + 1).tolist() == [1, 1 + 2 + 3]


class LikeAtari:
    """Atari games only start over after a real game over, so reset() can leave the last player's score standing."""

    num_envs, score, action_space = 2, 0, CountingGame.action_space

    def reset(self):
        return np.zeros((2, 1))

    def step(self, buttons):
        self.score += buttons[0]
        return np.zeros((2, 1)), np.zeros(2), np.ones(2, bool), [{"episode": {"r": self.score}}] * 2

    def close(self):
        pass


def test_random_buttons_do_not_start_with_the_points_of_the_agent(tmp_path, monkeypatch, capsys):
    (tmp_path / "breakout").mkdir()
    (tmp_path / "breakout" / "agent.zip").touch()
    monkeypatch.setattr(versus.PPO, "load", lambda file: AlwaysPressesOne())
    monkeypatch.setattr(versus, "open_games", lambda name, copies: LikeAtari())
    monkeypatch.setattr(sys, "argv", ["versus.py", "breakout", "--runs", str(tmp_path)])
    versus.main()
    printed = capsys.readouterr().out
    assert "1.0 points" in printed and "against 0.0 for random buttons" in printed
