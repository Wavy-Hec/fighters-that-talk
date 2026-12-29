"""versus.py: agents against random buttons, against themselves and against other teams."""
import sys

import numpy as np
import pytest

import versus


class OnlyZero:
    """An action space in which random players always pick 0, so the results are exact."""

    def __init__(self, rows=1):
        self.rows = rows

    def sample(self):
        return [0] * self.rows


class CountingGame:
    """Two matches, of 5 and 7 steps. Pressing 1 earns your team a point and costs the other team one."""

    num_envs, players_per_match = 8, 4

    def __init__(self, rows=1):
        self.action_space, self.misled, self.mislead = OnlyZero(rows), np.zeros(8, bool), []

    @property
    def unwrapped(self):
        return self

    def reset(self):
        self.steps, self.said, self.scores = 0, [], np.zeros(8)
        self.mislead.append(self.misled.tolist())
        return self.pictures()

    def pictures(self):
        return np.zeros((8, 84, 84, 4), np.uint8)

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

    def main(games, agents, matches=2, included=tmp_path):
        for name in agents:
            (tmp_path / name).mkdir(parents=True)
            (tmp_path / name / "agent.zip").touch()
        for agent in agents.values():
            agent.action_space = getattr(agent, "action_space", games.action_space)
        monkeypatch.setattr("games.INCLUDED", included)
        monkeypatch.setattr("versus.INCLUDED", included)
        monkeypatch.setattr(versus.PPO, "load", lambda file: agents[str(file.parent.resolve().relative_to(tmp_path))])
        monkeypatch.setattr(versus, "open_games", lambda name, copies: games)
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(sys, "argv", ["versus.py", next(iter(agents)), "--games", str(matches), "--runs", "."])
        versus.main()
        whose, *lines = capsys.readouterr().out.splitlines()
        assert whose.startswith("This is the agent")
        return lines

    return main


def test_agent_plays_both_sides():
    scores = versus.play_against(CountingGame(), Agent(1), rivals=lambda pictures: np.zeros((8, 1), int))
    assert scores.tolist() == [10, 14]  # 2 players x 5 or 7 steps


@pytest.mark.parametrize("game, choice, itself", [
    ("doom-crew-talk", (1, 5), "but misled"), ("pong-2v2-talk", (1, 5), "but misled"),
    ("doom-2v2-ping", (1, 1), "but without pings"),
])
def test_playing_the_silent_team(game, choice, itself, run):
    games, agent, silent = CountingGame(rows=len(choice)), Agent(*choice), Agent(1)
    equal = "0 won, 2 drawn, 0 lost, +0.0 points per match"  # both always press 1
    assert run(games, {game: agent, game.rpartition("-")[0]: silent}) == [
        f"{game} against random buttons: 2 won, 0 drawn, 0 lost, +12.0 points per match",
        f"{game} against itself, {itself}: {equal}",
        f"{game} against the silent team: {equal}",
    ]
    # The agent has players 0 and 2 in the first match, and 1 and 3 in the second. The silent team says nothing.
    assert (np.array(games.said)[:, :, 0] == np.array([1, 0, 1, 0, 0, 1, 0, 1]) * choice[-1]).all()
    others = [False, True, False, True, True, False, True, False]
    assert games.mislead == [[False] * 8, others if itself == "but misled" else [False] * 8, [False] * 8]


def test_only_one_side_pings(run):
    games = CountingGame(rows=2)
    lines = run(games, {"doom-2v2-ping": Agent(1, 1)}, matches=1)
    assert lines[-1].startswith("doom-2v2-ping against itself, but without pings:"), "also with only one match"
    assert (np.array(games.said)[:, :, 0] == [1, 0, 1, 0, 0, 1, 0, 1]).all()


def test_playing_the_included_team(run, tmp_path):
    agents = {"doom-2v2": Agent(1), "included/doom-2v2": Agent(1)}
    lines = run(CountingGame(), agents, included=tmp_path / "included")
    assert lines == [
        "doom-2v2 against random buttons: 2 won, 0 drawn, 0 lost, +12.0 points per match",
        "doom-2v2 against the included agent: 0 won, 2 drawn, 0 lost, +0.0 points per match",
    ]


def test_an_agent_with_other_buttons(run):
    old = Agent(1)
    old.action_space = OnlyZero(rows=3)
    with pytest.raises(SystemExit, match="trained with other buttons"):
        run(CountingGame(), {"doom-corridor": old})


def test_your_team_does_not_play_the_included_silent_team(run, tmp_path):
    """One of them may have trained for much longer."""
    team, silent = Agent(1, 5), Agent(1)
    agents = {"doom-crew-talk": team, "included/doom-crew-talk": team, "included/doom-crew": silent}
    lines = run(CountingGame(rows=2), agents, included=tmp_path / "included")
    assert [line.split(": ")[0] for line in lines] == [
        "doom-crew-talk against random buttons", "doom-crew-talk against the included agent",
        "doom-crew-talk against itself, but misled",
    ]
    assert not silent.seen


def test_a_new_game_has_no_included_agent(run, tmp_path):
    lines = run(CountingGame(), {"doom-2v2": Agent(1)}, included=tmp_path / "included")
    assert len(lines) == 1 and "random buttons" in lines[0]


def test_the_included_team_does_not_play_itself(run):
    lines = run(CountingGame(), {"doom-2v2": Agent(1)})
    assert len(lines) == 1 and "random buttons" in lines[0]


def test_draw():
    class DrawnMatch(CountingGame):
        num_envs = 4

        def step(self, choices):
            return self.pictures(), None, None, [{"episode": {"r": 4e-9}}] * 4  # a rounding error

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


def test_every_score_starts_from_zero(run, tmp_path):
    class LikeAtari:
        """In Atari games, reset() keeps the score until a real game over. Only new copies start from zero."""

        num_envs, action_space, score, closed = 2, OnlyZero(), 0, False

        def reset(self):
            if self.closed:
                self.score, self.closed = 0, False
            return np.zeros((2, 1))

        def step(self, buttons):
            self.score += 1 + buttons[0][0]  # so random buttons get a point too
            return np.zeros((2, 1)), None, None, [{"episode": {"r": self.score}}] * 2

        def close(self):
            self.closed = True

    assert run(LikeAtari(), {"breakout": Agent(1)}) == [
        "breakout: 2.0 points on average over 2 tries, against 1.0 for random buttons"
    ]
    agents = {"pong": Agent(1), "included/pong": Agent(2)}
    assert run(LikeAtari(), agents, included=tmp_path / "included") == [
        "pong: 2.0 points on average over 2 tries, against 1.0 for random buttons and 3.0 for the included agent"
    ]


def test_nobody_is_misled_when_there_is_only_one_match(run):
    lines = run(CountingGame(rows=2), {"doom-crew-talk": Agent(1, 5)}, matches=1)
    assert len(lines) == 1 and "random buttons" in lines[0]


def test_a_silent_team_only_plays_random_buttons(run):
    lines = run(CountingGame(), {"pong-2v2": Agent(1), "pong": Agent(1)})  # solo Pong is a different game
    assert len(lines) == 1 and "random buttons" in lines[0]
