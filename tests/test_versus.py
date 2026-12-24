"""versus.py: how good is a 2v2 agent? It plays matches against random buttons."""
import numpy as np

import versus


class CountingGame:
    """Two matches of 5 moves. Pressing 1 earns your team a point and costs the other team one."""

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
        return np.zeros((8, 1)), points, np.full(8, self.moves % 5 == 0), [{}] * 8


class AlwaysPressesOne:
    def predict(self, pictures):
        return np.ones(len(pictures), int), None


def test_the_agent_gets_its_own_points_whichever_team_it_plays_for():
    assert versus.play_off(CountingGame(), AlwaysPressesOne()).tolist() == [10, 10]  # 2 players x 5 moves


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
